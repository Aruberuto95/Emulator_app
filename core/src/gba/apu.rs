use crate::psg::{
    active_mask, cycles_to_next_edge, frame_sequencer_step, mix_stereo, power_off_channels,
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
        let cycles_per_sample = self.cycles_per_sample(speed);
        if (self.soundcnt_x & 0x80) == 0 {
            self.cycles_since_overflow_a = self.cycles_since_overflow_a.saturating_add(cycles);
            self.cycles_since_overflow_b = self.cycles_since_overflow_b.saturating_add(cycles);
            if !self.skip_audio_mix {
                self.resampler
                    .tick(cycles, 0.0, 0.0, cycles_per_sample, audio_buffer, audio_offset);
            }
            return;
        }

        let mut rem = cycles;
        while rem > 0 {
            let edge = if self.skip_audio_mix {
                None
            } else {
                cycles_to_next_edge(&self.ch1, &self.ch2, &self.ch3, &self.ch4, self.frame_seq_timer)
            };
            let sub = match edge {
                Some(edge_gbc) => rem
                    .min((edge_gbc * 4).saturating_sub(self.psg_cycle_acc))
                    .max(1),
                None => rem,
            };

            if !self.skip_audio_mix {
                let (left, right) = self.current_mix(sub / 2);
                self.resampler.tick(
                    sub,
                    left as f64,
                    right as f64,
                    cycles_per_sample,
                    audio_buffer,
                    audio_offset,
                );
            }
            self.cycles_since_overflow_a = self.cycles_since_overflow_a.saturating_add(sub);
            self.cycles_since_overflow_b = self.cycles_since_overflow_b.saturating_add(sub);

            self.psg_cycle_acc += sub;
            let gbc_cycles = self.psg_cycle_acc >> 2;
            self.psg_cycle_acc &= 3;
            if gbc_cycles > 0 {
                let prev_ptr = self.ch3.sample_pointer;
                self.ch1.tick_period(gbc_cycles);
                self.ch2.tick_period(gbc_cycles);
                self.ch3.tick_period(gbc_cycles);
                self.ch4.tick_period(gbc_cycles);
                if self.wave_dim && self.ch3.enabled && self.ch3.sample_pointer < prev_ptr {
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

            rem -= sub;
        }
    }

    fn current_mix(&self, ds_mid: u32) -> (f32, f32) {
        let h = self.soundcnt_h;
        // Re-sync cached reciprocals only if an external path (e.g., savestate restore)
        // mutated `overflow_period_*` directly without going through `set_overflow_period`.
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

        let ds_val = |prev: i8, cur: i8, age: u32, inv_p: f32, vol_100: bool| -> f32 {
            let raw = if inv_p == 0.0 {
                cur as f32
            } else {
                let frac = (age.saturating_add(ds_mid) as f32 * inv_p).min(1.0);
                let p = prev as f32;
                p + (cur as f32 - p) * frac
            };
            raw * (1.0 / 128.0) * if vol_100 { DS_GAIN } else { DS_GAIN * 0.5 }
        };

        let sa = ds_val(self.prev_sample_a, self.current_sample_a, self.cycles_since_overflow_a, inv_a, (h & 0x0004) != 0);
        let sb = ds_val(self.prev_sample_b, self.current_sample_b, self.cycles_since_overflow_b, inv_b, (h & 0x0008) != 0);

        let mut left = (if (h & 0x0200) != 0 { sa } else { 0.0 }) + (if (h & 0x2000) != 0 { sb } else { 0.0 });
        let mut right = (if (h & 0x0100) != 0 { sa } else { 0.0 }) + (if (h & 0x1000) != 0 { sb } else { 0.0 });

        let (psg_l, psg_r) = mix_stereo(&self.ch1, &self.ch2, &self.ch3, &self.ch4, self.nr50, self.nr51);
        if psg_l != 0.0 || psg_r != 0.0 {
            let psg_ratio = match h & 0x03 {
                0 => 0.25,
                1 => 0.5,
                _ => 1.0,
            } * PSG_GAIN;
            left += psg_l * psg_ratio;
            right += psg_r * psg_ratio;
        }

        let bias = (self.soundbias & SOUNDBIAS_LEVEL_MASK) as f32;
        let apply_bias = |s: f32| ((s * 512.0 + bias).clamp(0.0, 1023.0) - bias) * (1.0 / 512.0);
        (apply_bias(left), apply_bias(right))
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
}
