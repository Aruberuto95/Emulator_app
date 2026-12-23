use crate::psg::{
    active_mask, cycles_to_next_edge, frame_sequencer_step, power_off_channels,
    write_channel_register, NoiseChannel, Square1Channel, Square2Channel, WaveChannel,
};

const FIFO_LEN: usize = 32;
const _: () = assert!(FIFO_LEN.is_power_of_two());
const FIFO_MASK: usize = FIFO_LEN - 1;
const SOUNDCNT_H_HI_FIFO_A_RESET: u8 = 0x08;
const SOUNDCNT_H_HI_FIFO_B_RESET: u8 = 0x80;
const SOUNDBIAS_LEVEL_MASK: u16 = 0x03FF;
const SOUNDBIAS_DEFAULT: u16 = 0x0200;
const DS_GAIN: f32 = 0.5;
const PSG_GAIN: f32 = 0.25;

/// Sparse map from GBA PSG register offset (`0x60..=0x7D`) to DMG NRxx offset (`0x10..=0x23`).
const PSG_REG_MAP: [u8; 30] = [
    0x10, 0, 0x11, 0x12, 0x13, 0x14, 0, 0, // 0x60..0x67: SOUND1
    0x16, 0x17, 0, 0, 0x18, 0x19, 0, 0, // 0x68..0x6F: SOUND2
    0x1A, 0, 0x1B, 0x1C, 0x1D, 0x1E, 0, 0, // 0x70..0x77: SOUND3
    0x20, 0x21, 0, 0, 0x22, 0x23, // 0x78..0x7D: SOUND4
];

pub struct SoundFifo {
    pub buffer: [i8; FIFO_LEN],
    pub write_ptr: usize,
    pub read_ptr: usize,
    pub count: usize,
}

impl Default for SoundFifo {
    fn default() -> Self {
        Self::new()
    }
}

impl SoundFifo {
    pub fn new() -> Self {
        Self {
            buffer: [0; FIFO_LEN],
            write_ptr: 0,
            read_ptr: 0,
            count: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, val: i8) {
        if self.count < FIFO_LEN {
            let at = self.write_ptr & FIFO_MASK;
            self.buffer[at] = val;
            self.write_ptr = (at + 1) & FIFO_MASK;
            self.count += 1;
        }
    }

    #[inline]
    pub fn pop(&mut self) -> Option<i8> {
        if self.count > 0 {
            let at = self.read_ptr & FIFO_MASK;
            let val = self.buffer[at];
            self.read_ptr = (at + 1) & FIFO_MASK;
            self.count -= 1;
            Some(val)
        } else {
            None
        }
    }

    pub fn clear(&mut self) {
        self.write_ptr = 0;
        self.read_ptr = 0;
        self.count = 0;
        self.buffer.fill(0);
    }
}

pub struct GbaApu {
    pub fifo_a: SoundFifo,
    pub fifo_b: SoundFifo,
    pub dma_request_a: bool,
    pub dma_request_b: bool,

    pub current_sample_a: i8,
    pub current_sample_b: i8,
    pub prev_sample_a: i8,
    pub prev_sample_b: i8,
    pub cycles_since_overflow_a: u32,
    pub cycles_since_overflow_b: u32,
    pub overflow_period_a: u32,
    pub overflow_period_b: u32,
    inv_period_a: f32,
    inv_period_b: f32,

    pub soundcnt_h: u16,
    pub soundcnt_x: u16,
    pub soundbias: u16,

    pub ch1: Square1Channel,
    pub ch2: Square2Channel,
    pub ch3: WaveChannel,
    pub ch4: NoiseChannel,
    pub nr50: u8,
    pub nr51: u8,
    pub frame_seq_timer: u32,
    pub frame_seq_step: u8,
    pub psg_cycle_acc: u32,

    // GBA dual-bank 64-sample Wave RAM (SOUND3CNT_L bits 5-6).
    wave_ram_banks: [[u8; 16]; 2],
    wave_dim: bool,
    wave_bank: usize,

    /// Suppress float mixing/resampling during fast-forward intermediate frames.
    pub skip_audio_mix: bool,
    last_rate_key: (u32, u64),
    cached_cycles_per_sample: f64,

    pub cycle_accumulator: f64,
    pub resampler: crate::resampler::BoxResampler,
}

impl Default for GbaApu {
    fn default() -> Self {
        Self::new()
    }
}

impl GbaApu {
    pub fn new() -> Self {
        Self {
            fifo_a: SoundFifo::new(),
            fifo_b: SoundFifo::new(),
            dma_request_a: false,
            dma_request_b: false,
            current_sample_a: 0,
            current_sample_b: 0,
            prev_sample_a: 0,
            prev_sample_b: 0,
            cycles_since_overflow_a: 0,
            cycles_since_overflow_b: 0,
            overflow_period_a: 0,
            overflow_period_b: 0,
            inv_period_a: 0.0,
            inv_period_b: 0.0,
            soundcnt_h: 0,
            soundcnt_x: 0x80,
            soundbias: SOUNDBIAS_DEFAULT,
            ch1: Square1Channel::default(),
            ch2: Square2Channel::default(),
            ch3: WaveChannel::default(),
            ch4: NoiseChannel::default(),
            nr50: 0,
            nr51: 0,
            frame_seq_timer: 0,
            frame_seq_step: 0,
            psg_cycle_acc: 0,
            wave_ram_banks: [[0; 16]; 2],
            wave_dim: false,
            wave_bank: 0,
            skip_audio_mix: false,
            last_rate_key: (0, 0),
            cached_cycles_per_sample: 380.43573696,
            cycle_accumulator: 0.0,
            resampler: crate::resampler::BoxResampler::new(),
        }
    }

    pub fn set_skip_audio_mix(&mut self, skip: bool) {
        self.skip_audio_mix = skip;
    }

    #[inline]
    pub fn cycles_per_sample(&mut self, speed: f32) -> f64 {
        let out_hz = self.resampler.output_hz();
        let key = (speed.to_bits(), out_hz.to_bits());
        if self.last_rate_key != key {
            self.cached_cycles_per_sample = (16_777_216.0 * speed as f64) / out_hz;
            self.last_rate_key = key;
        }
        self.cached_cycles_per_sample
    }

    pub fn write_register(&mut self, offset: u32, value: u8) {
        match offset {
            0x82 => self.soundcnt_h = (self.soundcnt_h & 0xFF00) | (value as u16),
            0x83 => {
                let old = self.soundcnt_h;
                let stored = value & !(SOUNDCNT_H_HI_FIFO_A_RESET | SOUNDCNT_H_HI_FIFO_B_RESET);
                self.soundcnt_h = (self.soundcnt_h & 0x00FF) | ((stored as u16) << 8);
                if (old & 0x0400) != (self.soundcnt_h & 0x0400) {
                    self.reset_ds_a_interpolation();
                }
                if (old & 0x4000) != (self.soundcnt_h & 0x4000) {
                    self.reset_ds_b_interpolation();
                }
                if (value & SOUNDCNT_H_HI_FIFO_A_RESET) != 0 {
                    self.fifo_a.clear();
                    self.reset_ds_a_interpolation();
                }
                if (value & SOUNDCNT_H_HI_FIFO_B_RESET) != 0 {
                    self.fifo_b.clear();
                    self.reset_ds_b_interpolation();
                }
            }
            0x84 => {
                let was_on = (self.soundcnt_x & 0x80) != 0;
                let now_on = (value & 0x80) != 0;
                self.soundcnt_x = (self.soundcnt_x & 0xFF00) | (value as u16 & 0x80);
                if was_on && !now_on {
                    power_off_channels(&mut self.ch1, &mut self.ch2, &mut self.ch3, &mut self.ch4);
                    self.nr50 = 0;
                    self.nr51 = 0;
                }
            }
            0x85 => self.soundcnt_x = (self.soundcnt_x & 0x00FF) | ((value as u16) << 8),
            0x88 => self.soundbias = (self.soundbias & 0xFF00) | (value as u16),
            0x89 => self.soundbias = (self.soundbias & 0x00FF) | ((value as u16) << 8),
            _ => {}
        }
    }

    pub fn read_register(&self, offset: u32) -> u8 {
        match offset {
            0x82 => self.soundcnt_h as u8,
            0x83 => (self.soundcnt_h >> 8) as u8,
            0x84 => (self.soundcnt_x as u8 & 0x80) | active_mask(&self.ch1, &self.ch2, &self.ch3, &self.ch4),
            _ => 0,
        }
    }

    /// Read wave RAM from the bank currently selected for CPU access.
    #[inline]
    pub fn read_wave_ram(&self, offset: u32) -> u8 {
        let idx = (offset - 0x90) as usize & 0x0F;
        let cpu_bank = if self.ch3.enabled { self.wave_bank ^ 1 } else { self.wave_bank };
        self.wave_ram_banks[cpu_bank][idx]
    }

    pub fn write_psg_register(&mut self, offset: u32, value: u8) {
        if (0x90..=0x9F).contains(&offset) {
            let idx = (offset - 0x90) as usize;
            let cpu_bank = if self.ch3.enabled { self.wave_bank ^ 1 } else { self.wave_bank };
            self.wave_ram_banks[cpu_bank][idx] = value;
            if cpu_bank == self.wave_bank {
                self.ch3.wave_ram[idx] = value;
            }
            return;
        }
        if (self.soundcnt_x & 0x80) == 0 {
            return; // PSG registers ignore writes while master enable is off
        }
        if offset == 0x70 {
            self.wave_dim = (value & 0x20) != 0;
            self.wave_bank = ((value >> 6) & 1) as usize;
            self.ch3.wave_ram = self.wave_ram_banks[self.wave_bank];
            write_channel_register(&mut self.ch1, &mut self.ch2, &mut self.ch3, &mut self.ch4, 0x1A, value);
            return;
        }
        if offset == 0x80 {
            self.nr50 = value;
            return;
        }
        if offset == 0x81 {
            self.nr51 = value;
            return;
        }
        if let Some(&gbc) = PSG_REG_MAP.get((offset.wrapping_sub(0x60)) as usize) {
            if gbc != 0 {
                write_channel_register(&mut self.ch1, &mut self.ch2, &mut self.ch3, &mut self.ch4, gbc, value);
            }
        }
    }

    #[inline]
    pub fn write_fifo_a(&mut self, value: u32) {
        for s in [0, 8, 16, 24] {
            self.fifo_a.push((value >> s) as i8);
        }
    }

    #[inline]
    pub fn write_fifo_b(&mut self, value: u32) {
        for s in [0, 8, 16, 24] {
            self.fifo_b.push((value >> s) as i8);
        }
    }

    #[inline]
    fn set_overflow_period(period: &mut u32, inv: &mut f32, value: u32) {
        *period = value;
        *inv = if value == 0 { 0.0 } else { 1.0 / value as f32 };
    }

    pub fn on_timer_overflow(&mut self, timer_index: usize) {
        let timer_a = ((self.soundcnt_h & 0x0400) != 0) as usize;
        if timer_index == timer_a {
            Self::set_overflow_period(
                &mut self.overflow_period_a,
                &mut self.inv_period_a,
                self.cycles_since_overflow_a.max(1),
            );
            self.cycles_since_overflow_a = 0;
            self.prev_sample_a = self.current_sample_a;
            if let Some(v) = self.fifo_a.pop() {
                self.current_sample_a = v;
            }
            if self.fifo_a.count <= 16 {
                self.dma_request_a = true;
            }
        }

        let timer_b = ((self.soundcnt_h & 0x4000) != 0) as usize;
        if timer_index == timer_b {
            Self::set_overflow_period(
                &mut self.overflow_period_b,
                &mut self.inv_period_b,
                self.cycles_since_overflow_b.max(1),
            );
            self.cycles_since_overflow_b = 0;
            self.prev_sample_b = self.current_sample_b;
            if let Some(v) = self.fifo_b.pop() {
                self.current_sample_b = v;
            }
            if self.fifo_b.count <= 16 {
                self.dma_request_b = true;
            }
        }
    }

    #[inline]
    fn ds_ramp(prev: i8, cur: i8, age: u32, period: u32) -> f32 {
        if period == 0 {
            return cur as f32;
        }
        let frac = (age as f32 / period as f32).min(1.0);
        let p = prev as f32;
        p + (cur as f32 - p) * frac
    }

    #[inline]
    fn reset_ds_pair(prev: &mut i8, cur: &mut i8, age: &mut u32, period: &mut u32, inv: &mut f32) {
        let frozen = Self::ds_ramp(*prev, *cur, *age, *period)
            .round()
            .clamp(-128.0, 127.0) as i8;
        *prev = frozen;
        *cur = frozen;
        *age = 0;
        Self::set_overflow_period(period, inv, 0);
    }

    pub fn reset_ds_a_interpolation(&mut self) {
        Self::reset_ds_pair(
            &mut self.prev_sample_a,
            &mut self.current_sample_a,
            &mut self.cycles_since_overflow_a,
            &mut self.overflow_period_a,
            &mut self.inv_period_a,
        );
    }

    pub fn reset_ds_b_interpolation(&mut self) {
        Self::reset_ds_pair(
            &mut self.prev_sample_b,
            &mut self.current_sample_b,
            &mut self.cycles_since_overflow_b,
            &mut self.overflow_period_b,
            &mut self.inv_period_b,
        );
    }

    pub fn handle_timer_change(&mut self, timer_idx: usize) {
        let timer_a = ((self.soundcnt_h & 0x0400) != 0) as usize;
        if timer_idx == timer_a {
            self.reset_ds_a_interpolation();
        }
        let timer_b = ((self.soundcnt_h & 0x4000) != 0) as usize;
        if timer_idx == timer_b {
            self.reset_ds_b_interpolation();
        }
    }

    /// GBA cycles until the next 512 Hz frame-sequencer step.
    #[inline]
    pub fn cycles_to_next_frame_seq(&self) -> u32 {
        8192u32
            .saturating_sub(self.frame_seq_timer)
            .max(1)
            .saturating_mul(4)
            .saturating_sub(self.psg_cycle_acc.min(3))
            .max(1)
    }

    pub fn tick(&mut self, cycles: u32, audio_buffer: &mut [i16], audio_offset: usize, speed: f32) {
        if (self.soundcnt_x & 0x80) == 0 {
            self.cycles_since_overflow_a = self.cycles_since_overflow_a.saturating_add(cycles);
            self.cycles_since_overflow_b = self.cycles_since_overflow_b.saturating_add(cycles);
            if !self.skip_audio_mix {
                let cycles_per_sample = self.cycles_per_sample(speed);
                self.resampler
                    .tick(cycles, 0.0, 0.0, cycles_per_sample, audio_buffer, audio_offset);
            }
            return;
        }

        // Fast-forward intermediate frame: advance timers/PSG/frame sequencer without mixing.
        if self.skip_audio_mix {
            self.cycles_since_overflow_a = self.cycles_since_overflow_a.saturating_add(cycles);
            self.cycles_since_overflow_b = self.cycles_since_overflow_b.saturating_add(cycles);
            self.advance_psg(cycles);
            return;
        }

        let cycles_per_sample = self.cycles_per_sample(speed);
        let h = self.soundcnt_h;
        let inv_a = if self.overflow_period_a == 0 {
            0.0
        } else if self.inv_period_a != 0.0 {
            self.inv_period_a
        } else {
            1.0 / self.overflow_period_a as f32
        };
        let inv_b = if self.overflow_period_b == 0 {
            0.0
        } else if self.inv_period_b != 0.0 {
            self.inv_period_b
        } else {
            1.0 / self.overflow_period_b as f32
        };
        let gain_a = (1.0 / 128.0) * if (h & 0x0004) != 0 { DS_GAIN } else { DS_GAIN * 0.5 };
        let gain_b = (1.0 / 128.0) * if (h & 0x0008) != 0 { DS_GAIN } else { DS_GAIN * 0.5 };
        let a_to_l = (h & 0x0200) != 0;
        let a_to_r = (h & 0x0100) != 0;
        let b_to_l = (h & 0x2000) != 0;
        let b_to_r = (h & 0x1000) != 0;
        let psg_ratio = match h & 0x03 {
            0 => 0.25,
            1 => 0.5,
            _ => 1.0,
        } * PSG_GAIN;
        let bias = (self.soundbias & SOUNDBIAS_LEVEL_MASK) as f32;
        let cps = if cycles_per_sample > 0.0 { cycles_per_sample } else { 1.0 };

        let ds_const_a = inv_a == 0.0 || self.prev_sample_a == self.current_sample_a;
        let ds_const_b = inv_b == 0.0 || self.prev_sample_b == self.current_sample_b;
        let sa_cur = self.current_sample_a as f32 * gain_a;
        let sb_cur = self.current_sample_b as f32 * gain_b;
        let sa_prev = self.prev_sample_a as f32 * gain_a;
        let sb_prev = self.prev_sample_b as f32 * gain_b;
        let sa_slope = (sa_cur - sa_prev) * inv_a;
        let sb_slope = (sb_cur - sb_prev) * inv_b;
        let ds_period_a = self.overflow_period_a;
        let ds_period_b = self.overflow_period_b;
        let ds_const_l = (if ds_const_a && a_to_l { sa_cur } else { 0.0 })
            + (if ds_const_b && b_to_l { sb_cur } else { 0.0 });
        let ds_const_r = (if ds_const_a && a_to_r { sa_cur } else { 0.0 })
            + (if ds_const_b && b_to_r { sb_cur } else { 0.0 });

        let psg_lm = (((self.nr50 >> 4) & 0x07) as f32 + 1.0) * (1.0 / 32.0) * psg_ratio;
        let psg_rm = ((self.nr50 & 0x07) as f32 + 1.0) * (1.0 / 32.0) * psg_ratio;
        let nr51 = self.nr51;

        // Cached per-channel amplitudes and periods eliminate `/` and `%` on every PSG edge.
        let mut amp = [
            self.ch1.get_amplitude(),
            self.ch2.get_amplitude(),
            self.ch3.get_amplitude(),
            self.ch4.get_amplitude(),
        ];
        let mut on_mask = (self.ch1.enabled as u8)
            | ((self.ch2.enabled as u8) << 1)
            | (((self.ch3.enabled && self.ch3.dac_enabled) as u8) << 2)
            | ((self.ch4.enabled as u8) << 3);
        let mut psg_l_raw = 0.0f32;
        let mut psg_r_raw = 0.0f32;
        for (i, &a) in amp.iter().enumerate() {
            if (nr51 & (0x10 << i)) != 0 { psg_l_raw += a; }
            if (nr51 & (0x01 << i)) != 0 { psg_r_raw += a; }
        }
        let mut psg_l = psg_l_raw * psg_lm;
        let mut psg_r = psg_r_raw * psg_rm;
        let mut p1 = ((2048 - (self.ch1.period & 0x07FF)) as u32) * 4;
        let mut p2 = ((2048 - (self.ch2.period & 0x07FF)) as u32) * 4;
        let mut p3 = ((2048 - (self.ch3.period & 0x07FF)) as u32) * 2;
        let mut p4 = {
            let d = if self.ch4.divisor == 0 { 8 } else { (self.ch4.divisor as u32) * 16 };
            d << (self.ch4.shift_clock & 0x0F)
        };
        let mut t1 = self.ch1.period_timer as u32;
        let mut t2 = self.ch2.period_timer as u32;
        let mut t3 = self.ch3.period_timer as u32;
        let mut t4 = self.ch4.period_timer;
        let mut age_a = self.cycles_since_overflow_a;
        let mut age_b = self.cycles_since_overflow_b;
        let mut psg_acc = self.psg_cycle_acc;
        let mut fs_timer = self.frame_seq_timer;
        let check_wave_dim = self.wave_dim;

        let mut acc = self.resampler.cycle_accumulator();
        let mut sum_l = 0.0f64;
        let mut sum_r = 0.0f64;
        let mut rem = cycles;
        let mut first_edge = if on_mask == 0 {
            None
        } else {
            cycles_to_next_edge(&self.ch1, &self.ch2, &self.ch3, &self.ch4, fs_timer)
        };
        while rem > 0 {
            let edge_gbc = if let Some(fe) = first_edge.take() {
                Some(fe)
            } else if on_mask == 0 {
                None
            } else {
                let mut m = 8192u32.saturating_sub(fs_timer).max(1);
                if (on_mask & 1) != 0 { m = m.min(t1.max(1)); }
                if (on_mask & 2) != 0 { m = m.min(t2.max(1)); }
                if (on_mask & 4) != 0 { m = m.min(t3.max(1)); }
                if (on_mask & 8) != 0 { m = m.min(t4.max(1)); }
                Some(m)
            };
            let sub = match edge_gbc {
                Some(e) => rem.min((e * 4).saturating_sub(psg_acc)).max(1),
                None => rem,
            };

            let ds_mid = sub >> 1;
            let mut left = ds_const_l + psg_l;
            let mut right = ds_const_r + psg_r;
            if !ds_const_a {
                let am = age_a.saturating_add(ds_mid);
                let sa = if am >= ds_period_a { sa_cur } else { sa_prev + am as f32 * sa_slope };
                if a_to_l { left += sa; }
                if a_to_r { right += sa; }
            }
            if !ds_const_b {
                let bm = age_b.saturating_add(ds_mid);
                let sb = if bm >= ds_period_b { sb_cur } else { sb_prev + bm as f32 * sb_slope };
                if b_to_l { left += sb; }
                if b_to_r { right += sb; }
            }
            let l_out = (((left * 512.0 + bias).clamp(0.0, 1023.0) - bias) * (1.0 / 512.0)) as f64;
            let r_out = (((right * 512.0 + bias).clamp(0.0, 1023.0) - bias) * (1.0 / 512.0)) as f64;

            let sub_f = sub as f64;
            let needed = cps - acc;
            if sub_f < needed {
                sum_l += l_out * sub_f;
                sum_r += r_out * sub_f;
                acc += sub_f;
            } else {
                let mut sub_rem = sub_f;
                while sub_rem > 0.0 {
                    let need = cps - acc;
                    if sub_rem >= need {
                        sum_l += l_out * need;
                        sum_r += r_out * need;
                        self.resampler.emit_weighted_sample(sum_l, sum_r, cps, audio_buffer, audio_offset);
                        sum_l = 0.0;
                        sum_r = 0.0;
                        acc = 0.0;
                        sub_rem -= need;
                    } else {
                        sum_l += l_out * sub_rem;
                        sum_r += r_out * sub_rem;
                        acc += sub_rem;
                        sub_rem = 0.0;
                    }
                }
            }

            age_a = age_a.saturating_add(sub);
            age_b = age_b.saturating_add(sub);
            psg_acc += sub;
            let gbc = psg_acc >> 2;
            psg_acc &= 3;
            if gbc > 0 {
                let mut dirty_psg = false;
                if (on_mask & 1) != 0 {
                    if gbc < t1 {
                        t1 -= gbc;
                    } else if gbc == t1 {
                        self.ch1.duty_pointer = (self.ch1.duty_pointer + 1) & 7;
                        t1 = p1;
                        let na = self.ch1.get_amplitude();
                        if na != amp[0] {
                            let d = na - amp[0];
                            amp[0] = na;
                            if (nr51 & 0x10) != 0 { psg_l_raw += d; }
                            if (nr51 & 0x01) != 0 { psg_r_raw += d; }
                            dirty_psg = true;
                        }
                    } else {
                        self.ch1.period_timer = t1 as u16;
                        self.ch1.tick_period(gbc);
                        t1 = self.ch1.period_timer as u32;
                        let na = self.ch1.get_amplitude();
                        if na != amp[0] {
                            let d = na - amp[0];
                            amp[0] = na;
                            if (nr51 & 0x10) != 0 { psg_l_raw += d; }
                            if (nr51 & 0x01) != 0 { psg_r_raw += d; }
                            dirty_psg = true;
                        }
                    }
                }
                if (on_mask & 2) != 0 {
                    if gbc < t2 {
                        t2 -= gbc;
                    } else if gbc == t2 {
                        self.ch2.duty_pointer = (self.ch2.duty_pointer + 1) & 7;
                        t2 = p2;
                        let na = self.ch2.get_amplitude();
                        if na != amp[1] {
                            let d = na - amp[1];
                            amp[1] = na;
                            if (nr51 & 0x20) != 0 { psg_l_raw += d; }
                            if (nr51 & 0x02) != 0 { psg_r_raw += d; }
                            dirty_psg = true;
                        }
                    } else {
                        self.ch2.period_timer = t2 as u16;
                        self.ch2.tick_period(gbc);
                        t2 = self.ch2.period_timer as u32;
                        let na = self.ch2.get_amplitude();
                        if na != amp[1] {
                            let d = na - amp[1];
                            amp[1] = na;
                            if (nr51 & 0x20) != 0 { psg_l_raw += d; }
                            if (nr51 & 0x02) != 0 { psg_r_raw += d; }
                            dirty_psg = true;
                        }
                    }
                }
                if (on_mask & 4) != 0 {
                    let prev_ptr = self.ch3.sample_pointer;
                    if gbc < t3 {
                        t3 -= gbc;
                    } else if gbc == t3 {
                        self.ch3.sample_pointer = (prev_ptr + 1) & 31;
                        t3 = p3;
                        if check_wave_dim && self.ch3.sample_pointer < prev_ptr {
                            self.wave_bank ^= 1;
                            self.ch3.wave_ram = self.wave_ram_banks[self.wave_bank];
                        }
                        let na = self.ch3.get_amplitude();
                        if na != amp[2] {
                            let d = na - amp[2];
                            amp[2] = na;
                            if (nr51 & 0x40) != 0 { psg_l_raw += d; }
                            if (nr51 & 0x04) != 0 { psg_r_raw += d; }
                            dirty_psg = true;
                        }
                    } else {
                        self.ch3.period_timer = t3 as u16;
                        self.ch3.tick_period(gbc);
                        t3 = self.ch3.period_timer as u32;
                        if check_wave_dim && self.ch3.sample_pointer < prev_ptr {
                            self.wave_bank ^= 1;
                            self.ch3.wave_ram = self.wave_ram_banks[self.wave_bank];
                        }
                        let na = self.ch3.get_amplitude();
                        if na != amp[2] {
                            let d = na - amp[2];
                            amp[2] = na;
                            if (nr51 & 0x40) != 0 { psg_l_raw += d; }
                            if (nr51 & 0x04) != 0 { psg_r_raw += d; }
                            dirty_psg = true;
                        }
                    }
                }
                if (on_mask & 8) != 0 {
                    if gbc < t4 {
                        t4 -= gbc;
                    } else if gbc == t4 {
                        let lfsr = self.ch4.lfsr;
                        let xor = (lfsr ^ (lfsr >> 1)) & 1;
                        let mut next_lfsr = (lfsr >> 1) | (xor << 14);
                        if self.ch4.width_7bit {
                            next_lfsr = (next_lfsr & !(1 << 6)) | (xor << 6);
                        }
                        self.ch4.lfsr = next_lfsr;
                        t4 = p4;
                        let na = self.ch4.get_amplitude();
                        if na != amp[3] {
                            let d = na - amp[3];
                            amp[3] = na;
                            if (nr51 & 0x80) != 0 { psg_l_raw += d; }
                            if (nr51 & 0x08) != 0 { psg_r_raw += d; }
                            dirty_psg = true;
                        }
                    } else {
                        self.ch4.period_timer = t4;
                        self.ch4.tick_period(gbc);
                        t4 = self.ch4.period_timer;
                        let na = self.ch4.get_amplitude();
                        if na != amp[3] {
                            let d = na - amp[3];
                            amp[3] = na;
                            if (nr51 & 0x80) != 0 { psg_l_raw += d; }
                            if (nr51 & 0x08) != 0 { psg_r_raw += d; }
                            dirty_psg = true;
                        }
                    }
                }

                fs_timer += gbc;
                if fs_timer >= 8192 {
                    while fs_timer >= 8192 {
                        fs_timer -= 8192;
                        let step = self.frame_seq_step;
                        self.frame_seq_step = (step + 1) & 7;
                        frame_sequencer_step(step, &mut self.ch1, &mut self.ch2, &mut self.ch3, &mut self.ch4);
                    }
                    amp = [
                        self.ch1.get_amplitude(),
                        self.ch2.get_amplitude(),
                        self.ch3.get_amplitude(),
                        self.ch4.get_amplitude(),
                    ];
                    on_mask = (self.ch1.enabled as u8)
                        | ((self.ch2.enabled as u8) << 1)
                        | (((self.ch3.enabled && self.ch3.dac_enabled) as u8) << 2)
                        | ((self.ch4.enabled as u8) << 3);
                    p1 = ((2048 - (self.ch1.period & 0x07FF)) as u32) * 4;
                    p2 = ((2048 - (self.ch2.period & 0x07FF)) as u32) * 4;
                    p3 = ((2048 - (self.ch3.period & 0x07FF)) as u32) * 2;
                    p4 = {
                        let d = if self.ch4.divisor == 0 { 8 } else { (self.ch4.divisor as u32) * 16 };
                        d << (self.ch4.shift_clock & 0x0F)
                    };
                    psg_l_raw = 0.0;
                    psg_r_raw = 0.0;
                    for (i, &a) in amp.iter().enumerate() {
                        if (nr51 & (0x10 << i)) != 0 { psg_l_raw += a; }
                        if (nr51 & (0x01 << i)) != 0 { psg_r_raw += a; }
                    }
                    dirty_psg = true;
                }
                if dirty_psg {
                    psg_l = psg_l_raw * psg_lm;
                    psg_r = psg_r_raw * psg_rm;
                }
            }

            rem -= sub;
        }
        self.ch1.period_timer = t1 as u16;
        self.ch2.period_timer = t2 as u16;
        self.ch3.period_timer = t3 as u16;
        self.ch4.period_timer = t4;
        self.cycles_since_overflow_a = age_a;
        self.cycles_since_overflow_b = age_b;
        self.psg_cycle_acc = psg_acc;
        self.frame_seq_timer = fs_timer;
        if sum_l != 0.0 || sum_r != 0.0 || acc > self.resampler.cycle_accumulator() {
            self.resampler.add_partial(acc - self.resampler.cycle_accumulator(), sum_l, sum_r);
        }
    }

    #[inline]
    fn advance_psg(&mut self, cycles: u32) {
        self.psg_cycle_acc += cycles;
        let gbc_cycles = self.psg_cycle_acc >> 2;
        self.psg_cycle_acc &= 3;
        if gbc_cycles == 0 {
            return;
        }
        let check_wave_dim = self.wave_dim && self.ch3.enabled;
        let prev_ptr = self.ch3.sample_pointer;
        if self.ch1.enabled {
            self.ch1.tick_period(gbc_cycles);
        }
        if self.ch2.enabled {
            self.ch2.tick_period(gbc_cycles);
        }
        if self.ch3.enabled && self.ch3.dac_enabled {
            self.ch3.tick_period(gbc_cycles);
        }
        if self.ch4.enabled {
            self.ch4.tick_period(gbc_cycles);
        }
        if check_wave_dim && self.ch3.sample_pointer < prev_ptr {
            self.wave_bank ^= 1;
            self.ch3.wave_ram = self.wave_ram_banks[self.wave_bank];
        }

        self.frame_seq_timer += gbc_cycles;
        while self.frame_seq_timer >= 8192 {
            self.frame_seq_timer -= 8192;
            let step = self.frame_seq_step;
            self.frame_seq_step = (step + 1) & 7;
            frame_sequencer_step(step, &mut self.ch1, &mut self.ch2, &mut self.ch3, &mut self.ch4);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_apu_emits_silence_and_large_idle_chunk_never_underflows() {
        let mut apu = GbaApu::new();
        apu.soundcnt_x = 0;
        let mut buf = vec![0i16; 4096];
        apu.tick(280_896, &mut buf, 0, 1.0);
        let n = apu.resampler.sample_count;
        assert!((730..=740).contains(&n));
        assert!(buf[..n * 2].iter().all(|&s| s == 0));

        // Re-enable with all channels idle and feed > 65536 GBA cycles (> 16384 GBC cycles).
        apu.soundcnt_x = 0x80;
        apu.tick(100_000, &mut buf, 0, 4.0);
        assert!(apu.frame_seq_timer < 8192);
        assert!(apu.cycles_to_next_frame_seq() >= 1);
    }

    #[test]
    fn fifo_empty_pop_holds_and_survives_corrupt_cursors() {
        let mut apu = GbaApu::new();
        apu.fifo_a.push(42);
        apu.on_timer_overflow(0);
        assert_eq!(apu.current_sample_a, 42);
        apu.on_timer_overflow(0);
        assert_eq!(apu.current_sample_a, 42);
        assert!(apu.dma_request_a);

        let mut f = SoundFifo::new();
        f.write_ptr = usize::MAX;
        f.read_ptr = 9999;
        f.push(7);
        assert!(f.pop().is_some());
        assert!(f.read_ptr < FIFO_LEN);
    }

    #[test]
    fn ds_interp_and_psg_edge_accuracy() {
        let mut apu = GbaApu::new();
        apu.prev_sample_a = -100;
        apu.current_sample_a = 100;
        apu.overflow_period_a = 256;
        apu.soundcnt_h = 0x0200 | 0x0100 | 0x0004;
        let mut buf = vec![0i16; 8];
        for expected in [-18.75, -25.0, -18.75, 0.0] {
            apu.tick(64, &mut buf, 0, 1.0);
            assert!((apu.resampler.left_sum - expected).abs() < 1e-5);
        }

        let mut psg_apu = GbaApu::new();
        psg_apu.ch2.enabled = true;
        psg_apu.ch2.volume = 15;
        psg_apu.ch2.duty = 2;
        psg_apu.ch2.duty_pointer = 4;
        psg_apu.ch2.period = 2047;
        psg_apu.ch2.period_timer = 1;
        psg_apu.write_psg_register(0x81, 0x22);
        psg_apu.write_psg_register(0x80, 0x77);
        psg_apu.soundcnt_h = 0x0002;
        psg_apu.tick(16, &mut buf, 0, 1.0);
        let expected = (-0.0625 * 4.0) + (0.0625 * 12.0);
        assert!((psg_apu.resampler.left_sum - expected).abs() < 1e-6);
    }

    #[test]
    fn dual_bank_wave_ram_and_register_masks() {
        let mut apu = GbaApu::new();
        apu.write_psg_register(0x70, 0x80); // bank 0
        apu.write_psg_register(0x90, 0x11);
        apu.write_psg_register(0x70, 0xC0 | 0x20); // bank 1, dim=64-sample
        apu.write_psg_register(0x90, 0x22);
        assert_eq!(apu.ch3.wave_ram[0], 0x22);
        assert_eq!(apu.read_wave_ram(0x90), 0x22);
        apu.write_register(0x83, 0xFF);
        assert_eq!(apu.read_register(0x83), 0x77);
        apu.write_register(0x84, 0x8F);
        assert_eq!(apu.read_register(0x84), 0x80);
    }

    #[test]
    fn ds_mix_stays_linear_and_reset_freezes_ramp() {
        let mut apu = GbaApu::new();
        apu.current_sample_a = 64;
        apu.current_sample_b = 64;
        apu.soundcnt_h = 0x0200 | 0x2000 | 0x0004 | 0x0008;
        let mut buf = vec![0i16; 64];
        apu.tick(3200, &mut buf, 0, 1.0);
        assert!((13500..=16500).contains(&buf[14]));
        assert_eq!(buf[15], 0);

        apu.prev_sample_a = -40;
        apu.current_sample_a = 80;
        apu.cycles_since_overflow_a = 100;
        apu.overflow_period_a = 200;
        apu.reset_ds_a_interpolation();
        assert_eq!((apu.prev_sample_a, apu.current_sample_a, apu.overflow_period_a), (20, 20, 0));
    }

    #[test]
    fn incremental_psg_ch4_and_skip_mode_advance_cleanly() {
        let mut apu = GbaApu::new();
        apu.soundcnt_h = 0x0002;
        apu.write_psg_register(0x80, 0x77);
        apu.write_psg_register(0x81, 0x88); // ch4 stereo
        apu.write_psg_register(0x78, 0x00);
        apu.write_psg_register(0x79, 0xF0);
        apu.write_psg_register(0x7C, 0x01); // fast period = 16
        apu.write_psg_register(0x7D, 0x80); // trigger
        let mut buf = vec![0i16; 4096];
        apu.tick(2048, &mut buf, 0, 1.0);
        assert!(apu.resampler.sample_count >= 5);
        assert_ne!(apu.ch4.lfsr, 0x7FFF);

        let lfsr_before = apu.ch4.lfsr;
        apu.set_skip_audio_mix(true);
        apu.tick(1024, &mut buf, 0, 6.0);
        assert_ne!(apu.ch4.lfsr, lfsr_before);
    }
}
