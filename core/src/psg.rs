//! Shared DMG/CGB Programmable Sound Generator (PSG) channels.
//!
//! Game Boy, Game Boy Color, and Game Boy Advance share the same four PSG
//! channels (two squares, one wave, one noise) plus the 8-step 512 Hz frame
//! sequencer. Only the register map and driving clock differ between APUs.

// Width masks applied at every use (not only on register writes) because all
// fields are `pub` and JSON savestates restore them without range checks.
const PERIOD_MASK: u16 = 0x07FF;
const DUTY_STEP_MASK: u8 = 0x07;
const WAVE_STEP_MASK: u8 = 0x1F;
const NOISE_SHIFT_MASK: u8 = 0x0F;
const SWEEP_SHIFT_MASK: u8 = 0x07;

/// Bit patterns for the four 8-step square duty cycles (bit = step index).
const DUTY_BITS: [u8; 4] = [
    0b1000_0000, // 12.5%
    0b1000_0001, // 25%
    0b1110_0001, // 50%
    0b0111_1110, // 75%
];

/// Advance a square/wave period timer by `cycles`, returning `(new_pointer, new_timer)`.
#[inline]
fn step_period(period: u16, timer: u16, pointer: u8, pointer_mod: u8, mult: u32, cycles: u32) -> (u8, u16) {
    let p = ((2048 - (period & PERIOD_MASK)) as u32) * mult;
    let acc = timer as u32;
    if cycles < acc {
        return (pointer, (acc - cycles) as u16);
    }
    let overflow = cycles - acc;
    let steps = 1 + overflow / p;
    let new_ptr = ((pointer as u32 + steps) % pointer_mod as u32) as u8;
    let new_timer = (p - (overflow % p)) as u16;
    (new_ptr, new_timer)
}

#[inline]
fn tick_length_counter(enabled: &mut bool, length_enabled: bool, counter: &mut u16) {
    if length_enabled && *counter > 0 {
        *counter -= 1;
        if *counter == 0 {
            *enabled = false;
        }
    }
}

#[inline]
fn tick_volume_envelope(
    env_enabled: &mut bool,
    env_period: u8,
    env_timer: &mut u8,
    env_direction: bool,
    volume: &mut u8,
) {
    if !*env_enabled || env_period == 0 {
        return;
    }
    if *env_timer > 0 {
        *env_timer -= 1;
    }
    if *env_timer == 0 {
        *env_timer = env_period;
        if env_direction {
            if *volume < 15 {
                *volume += 1;
            } else {
                *env_enabled = false;
            }
        } else if *volume > 0 {
            *volume -= 1;
        } else {
            *env_enabled = false;
        }
    }
}

/// Shared square-wave channel (channel 1 uses sweep fields; channel 2 ignores them).
#[derive(Clone, Default)]
pub struct SquareChannel {
    pub enabled: bool,
    pub duty: u8,
    pub duty_pointer: u8,
    pub length_enabled: bool,
    pub length_counter: u16,
    pub period: u16,
    pub period_timer: u16,
    pub volume: u8,
    pub env_enabled: bool,
    pub env_period: u8,
    pub env_timer: u8,
    pub env_direction: bool, // true = add, false = sub
    pub env_initial_volume: u8,
    pub sweep_enabled: bool,
    pub sweep_period: u8,
    pub sweep_timer: u8,
    pub sweep_shift: u8,
    pub sweep_direction: bool, // true = sub, false = add
    pub shadow_frequency: u16,
}

/// Backwards-compatible aliases kept for savestate/APU call sites.
pub type Square1Channel = SquareChannel;
pub type Square2Channel = SquareChannel;

impl SquareChannel {
    /// Trigger the channel (non-sweep base behavior shared by ch1 and ch2).
    pub fn trigger(&mut self) {
        self.enabled = true;
        if self.length_counter == 0 {
            self.length_counter = 64;
        }
        self.period_timer = (2048 - (self.period & PERIOD_MASK)) * 4;
        self.env_timer = if self.env_period == 0 { 8 } else { self.env_period };
        self.volume = self.env_initial_volume;
        self.env_enabled = self.env_period > 0;
    }

    /// Compute the next sweep frequency without mutating state.
    #[inline]
    fn calc_sweep_freq(&self) -> u16 {
        let delta = self.shadow_frequency >> (self.sweep_shift & SWEEP_SHIFT_MASK);
        if self.sweep_direction {
            self.shadow_frequency.wrapping_sub(delta)
        } else {
            self.shadow_frequency.wrapping_add(delta)
        }
    }

    /// Trigger channel 1 including hardware sweep init and overflow check.
    pub fn trigger_sweep(&mut self) {
        self.trigger();
        self.shadow_frequency = self.period & PERIOD_MASK;
        self.sweep_timer = if self.sweep_period == 0 { 8 } else { self.sweep_period };
        self.sweep_enabled = self.sweep_period > 0 || self.sweep_shift > 0;
        if self.sweep_shift > 0 && self.calc_sweep_freq() > 2047 {
            self.enabled = false;
            self.sweep_enabled = false;
        }
    }

    /// Advance the duty phase by `cycles` 4 MHz PSG cycles.
    #[inline]
    pub fn tick_period(&mut self, cycles: u32) {
        if !self.enabled {
            return;
        }
        let (ptr, tmr) = step_period(self.period, self.period_timer, self.duty_pointer, 8, 4, cycles);
        self.duty_pointer = ptr;
        self.period_timer = tmr;
    }

    /// Instantaneous bipolar amplitude in `[-1.0, 1.0]`.
    #[inline]
    pub fn get_amplitude(&self) -> f32 {
        if !self.enabled || self.volume == 0 {
            return 0.0;
        }
        let bits = DUTY_BITS[(self.duty & 3) as usize];
        let v = (self.volume as f32) * (1.0 / 15.0);
        if ((bits >> (self.duty_pointer & DUTY_STEP_MASK)) & 1) != 0 {
            v
        } else {
            -v
        }
    }

    #[inline]
    pub fn tick_length(&mut self) {
        tick_length_counter(&mut self.enabled, self.length_enabled, &mut self.length_counter);
    }

    #[inline]
    pub fn tick_envelope(&mut self) {
        tick_volume_envelope(
            &mut self.env_enabled,
            self.env_period,
            &mut self.env_timer,
            self.env_direction,
            &mut self.volume,
        );
    }

    /// Clock channel 1's frequency sweep (hardware maps period 0 to 8).
    pub fn tick_sweep(&mut self) {
        if self.sweep_timer > 0 {
            self.sweep_timer -= 1;
        }
        if self.sweep_timer == 0 {
            self.sweep_timer = if self.sweep_period == 0 { 8 } else { self.sweep_period };
            if self.sweep_enabled && self.sweep_period > 0 {
                let new_freq = self.calc_sweep_freq();
                if new_freq > 2047 {
                    self.enabled = false;
                    self.sweep_enabled = false;
                } else if self.sweep_shift > 0 {
                    self.shadow_frequency = new_freq;
                    self.period = new_freq;
                    // Hardware performs a second overflow check immediately.
                    if self.calc_sweep_freq() > 2047 {
                        self.enabled = false;
                        self.sweep_enabled = false;
                    }
                }
            }
        }
    }
}

/// Channel 3 (wave RAM playback).
#[derive(Clone, Default)]
pub struct WaveChannel {
    pub enabled: bool,
    pub dac_enabled: bool,
    pub length_enabled: bool,
    pub length_counter: u16,
    pub period: u16,
    pub period_timer: u16,
    pub volume_shift: u8,
    pub wave_ram: [u8; 16],
    pub sample_pointer: u8,
}

impl WaveChannel {
    pub fn trigger(&mut self) {
        self.enabled = self.dac_enabled;
        if self.length_counter == 0 {
            self.length_counter = 256;
        }
        self.period_timer = (2048 - (self.period & PERIOD_MASK)) * 2;
        self.sample_pointer = 0;
    }

    #[inline]
    pub fn tick_period(&mut self, cycles: u32) {
        if !self.enabled || !self.dac_enabled {
            return;
        }
        let (ptr, tmr) = step_period(self.period, self.period_timer, self.sample_pointer, 32, 2, cycles);
        self.sample_pointer = ptr;
        self.period_timer = tmr;
    }

    /// Instantaneous centered wave amplitude in `[-1.0, 1.0]`.
    #[inline]
    pub fn get_amplitude(&self) -> f32 {
        if !self.enabled || !self.dac_enabled || self.volume_shift == 0 {
            return 0.0;
        }
        let step = self.sample_pointer & WAVE_STEP_MASK;
        let byte = self.wave_ram[(step >> 1) as usize];
        let sample = if (step & 1) == 0 { byte >> 4 } else { byte & 0x0F } as i32;
        // Center 4-bit code around 7.5 before attenuation so 50%/25% stay bipolar.
        let centered = ((2 * sample - 15) as f32) * (1.0 / 15.0);
        let vol = match self.volume_shift {
            1 => 1.0,
            2 => 0.5,
            3 => 0.25,
            _ => 0.0,
        };
        centered * vol
    }

    #[inline]
    pub fn tick_length(&mut self) {
        tick_length_counter(&mut self.enabled, self.length_enabled, &mut self.length_counter);
    }
}

/// Channel 4 (LFSR noise).
#[derive(Clone, Default)]
pub struct NoiseChannel {
    pub enabled: bool,
    pub length_enabled: bool,
    pub length_counter: u16,
    pub volume: u8,
    pub env_enabled: bool,
    pub env_period: u8,
    pub env_timer: u8,
    pub env_direction: bool,
    pub env_initial_volume: u8,
    pub lfsr: u16,
    pub divisor: u8,
    pub shift_clock: u8,
    pub width_7bit: bool,
    pub period_timer: u32,
}

impl NoiseChannel {
    pub fn trigger(&mut self) {
        self.enabled = true;
        if self.length_counter == 0 {
            self.length_counter = 64;
        }
        self.lfsr = 0x7FFF;
        self.env_timer = if self.env_period == 0 { 8 } else { self.env_period };
        self.volume = self.env_initial_volume;
        self.env_enabled = self.env_period > 0;
        self.period_timer = self.get_period();
    }

    #[inline]
    fn get_period(&self) -> u32 {
        let div = if self.divisor == 0 { 8 } else { (self.divisor as u32) * 16 };
        div << (self.shift_clock & NOISE_SHIFT_MASK)
    }

    #[inline]
    pub fn tick_period(&mut self, cycles: u32) {
        if !self.enabled {
            return;
        }
        let period = self.get_period();
        if cycles < self.period_timer {
            self.period_timer -= cycles;
            return;
        }
        let overflow = cycles - self.period_timer;
        let steps = (1 + overflow / period).min(512);
        for _ in 0..steps {
            let xor = (self.lfsr ^ (self.lfsr >> 1)) & 1;
            self.lfsr = (self.lfsr >> 1) | (xor << 14);
            if self.width_7bit {
                self.lfsr = (self.lfsr & !(1 << 6)) | (xor << 6);
            }
        }
        self.period_timer = period - (overflow % period);
    }

    #[inline]
    pub fn get_amplitude(&self) -> f32 {
        if !self.enabled || self.volume == 0 {
            return 0.0;
        }
        let v = (self.volume as f32) * (1.0 / 15.0);
        if (self.lfsr & 1) == 0 { v } else { -v }
    }

    #[inline]
    pub fn tick_length(&mut self) {
        tick_length_counter(&mut self.enabled, self.length_enabled, &mut self.length_counter);
    }

    #[inline]
    pub fn tick_envelope(&mut self) {
        tick_volume_envelope(
            &mut self.env_enabled,
            self.env_period,
            &mut self.env_timer,
            self.env_direction,
            &mut self.volume,
        );
    }
}

/// One step of the 8-step 512 Hz frame sequencer, shared by both APUs.
pub fn frame_sequencer_step(
    step: u8,
    ch1: &mut SquareChannel,
    ch2: &mut SquareChannel,
    ch3: &mut WaveChannel,
    ch4: &mut NoiseChannel,
) {
    if (step & 1) == 0 {
        ch1.tick_length();
        ch2.tick_length();
        ch3.tick_length();
        ch4.tick_length();
    }
    if step == 2 || step == 6 {
        ch1.tick_sweep();
    }
    if step == 7 {
        ch1.tick_envelope();
        ch2.tick_envelope();
        ch4.tick_envelope();
    }
}

/// GBC cycles until the next audible PSG edge (duty/wave/LFSR) or frame-seq step.
/// Returns `None` when all four channels are idle.
#[inline]
pub fn cycles_to_next_edge(
    ch1: &SquareChannel,
    ch2: &SquareChannel,
    ch3: &WaveChannel,
    ch4: &NoiseChannel,
    frame_seq_timer: u32,
) -> Option<u32> {
    let mut next: Option<u32> = None;
    let mut consider = |on: bool, t: u32| {
        if on {
            let t = t.max(1);
            next = Some(next.map_or(t, |n| n.min(t)));
        }
    };
    consider(ch1.enabled, ch1.period_timer as u32);
    consider(ch2.enabled, ch2.period_timer as u32);
    consider(ch3.enabled && ch3.dac_enabled, ch3.period_timer as u32);
    consider(ch4.enabled, ch4.period_timer);
    next.map(|n| n.min(8192u32.saturating_sub(frame_seq_timer).max(1)))
}

/// Mix the four PSG channels into normalized stereo `(left, right)` in `[-1.0, 1.0]`.
#[inline]
pub fn mix_stereo(
    ch1: &SquareChannel,
    ch2: &SquareChannel,
    ch3: &WaveChannel,
    ch4: &NoiseChannel,
    nr50: u8,
    nr51: u8,
) -> (f32, f32) {
    if !(ch1.enabled || ch2.enabled || ch3.enabled || ch4.enabled) {
        return (0.0, 0.0);
    }
    let amps = [
        ch1.get_amplitude(),
        ch2.get_amplitude(),
        ch3.get_amplitude(),
        ch4.get_amplitude(),
    ];
    let mut left = 0.0f32;
    let mut right = 0.0f32;
    for (i, &a) in amps.iter().enumerate() {
        if (nr51 & (0x10 << i)) != 0 {
            left += a;
        }
        if (nr51 & (0x01 << i)) != 0 {
            right += a;
        }
    }
    // NR50 volume 0 is the quietest audible step (1/8), not silence.
    let left_master = (((nr50 >> 4) & 0x07) as f32 + 1.0) * (1.0 / 32.0);
    let right_master = ((nr50 & 0x07) as f32 + 1.0) * (1.0 / 32.0);
    (left * left_master, right * right_master)
}

/// Clear all four PSG channels when NR52 / SOUNDCNT_X bit 7 is cleared (preserving wave RAM).
pub fn power_off_channels(
    ch1: &mut SquareChannel,
    ch2: &mut SquareChannel,
    ch3: &mut WaveChannel,
    ch4: &mut NoiseChannel,
) {
    let wave_ram = ch3.wave_ram;
    *ch1 = SquareChannel::default();
    *ch2 = SquareChannel::default();
    *ch3 = WaveChannel {
        wave_ram,
        ..WaveChannel::default()
    };
    *ch4 = NoiseChannel::default();
}

/// Compute the live NR52 / SOUNDCNT_X low-nibble channel-active status bits.
#[inline]
pub fn active_mask(
    ch1: &SquareChannel,
    ch2: &SquareChannel,
    ch3: &WaveChannel,
    ch4: &NoiseChannel,
) -> u8 {
    (ch1.enabled as u8)
        | ((ch2.enabled as u8) << 1)
        | ((ch3.enabled as u8) << 2)
        | ((ch4.enabled as u8) << 3)
}

/// Decode a write to a DMG/CGB-numbered sound register (`0x10..=0x3F`).
pub fn write_channel_register(
    ch1: &mut SquareChannel,
    ch2: &mut SquareChannel,
    ch3: &mut WaveChannel,
    ch4: &mut NoiseChannel,
    offset: u8,
    val: u8,
) {
    match offset {
        0x10 => {
            ch1.sweep_period = (val >> 4) & 0x07;
            ch1.sweep_direction = (val & 0x08) != 0;
            ch1.sweep_shift = val & 0x07;
        }
        0x11 => {
            ch1.duty = val >> 6;
            ch1.length_counter = 64 - (val & 0x3F) as u16;
        }
        0x12 => {
            ch1.env_initial_volume = val >> 4;
            ch1.env_direction = (val & 0x08) != 0;
            ch1.env_period = val & 0x07;
            if (val & 0xF8) == 0 {
                ch1.enabled = false;
            }
        }
        0x13 => ch1.period = (ch1.period & 0x0700) | (val as u16),
        0x14 => {
            ch1.period = (ch1.period & 0x00FF) | (((val & 0x07) as u16) << 8);
            ch1.length_enabled = (val & 0x40) != 0;
            if (val & 0x80) != 0 {
                ch1.trigger_sweep();
            }
        }

        0x16 => {
            ch2.duty = val >> 6;
            ch2.length_counter = 64 - (val & 0x3F) as u16;
        }
        0x17 => {
            ch2.env_initial_volume = val >> 4;
            ch2.env_direction = (val & 0x08) != 0;
            ch2.env_period = val & 0x07;
            if (val & 0xF8) == 0 {
                ch2.enabled = false;
            }
        }
        0x18 => ch2.period = (ch2.period & 0x0700) | (val as u16),
        0x19 => {
            ch2.period = (ch2.period & 0x00FF) | (((val & 0x07) as u16) << 8);
            ch2.length_enabled = (val & 0x40) != 0;
            if (val & 0x80) != 0 {
                ch2.trigger();
            }
        }

        0x1A => {
            ch3.dac_enabled = (val & 0x80) != 0;
            if !ch3.dac_enabled {
                ch3.enabled = false;
            }
        }
        0x1B => ch3.length_counter = 256 - val as u16,
        0x1C => ch3.volume_shift = (val >> 5) & 0x03,
        0x1D => ch3.period = (ch3.period & 0x0700) | (val as u16),
        0x1E => {
            ch3.period = (ch3.period & 0x00FF) | (((val & 0x07) as u16) << 8);
            ch3.length_enabled = (val & 0x40) != 0;
            if (val & 0x80) != 0 {
                ch3.trigger();
            }
        }

        0x20 => ch4.length_counter = 64 - (val & 0x3F) as u16,
        0x21 => {
            ch4.env_initial_volume = val >> 4;
            ch4.env_direction = (val & 0x08) != 0;
            ch4.env_period = val & 0x07;
            if (val & 0xF8) == 0 {
                ch4.enabled = false;
            }
        }
        0x22 => {
            ch4.shift_clock = val >> 4;
            ch4.width_7bit = (val & 0x08) != 0;
            ch4.divisor = val & 0x07;
        }
        0x23 => {
            ch4.length_enabled = (val & 0x40) != 0;
            if (val & 0x80) != 0 {
                ch4.trigger();
            }
        }

        0x30..=0x3F => ch3.wave_ram[(offset - 0x30) as usize] = val,
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channels_survive_out_of_range_restored_state() {
        for timer in [0u16, u16::MAX] {
            let mut ch1 = Square1Channel {
                enabled: true,
                volume: 15,
                duty: 2,
                duty_pointer: u8::MAX,
                period: u16::MAX,
                period_timer: timer,
                sweep_shift: u8::MAX,
                ..Default::default()
            };
            ch1.tick_period(4096);
            let _ = ch1.get_amplitude();
            ch1.trigger_sweep();

            let mut ch2 = Square2Channel {
                enabled: true,
                volume: 15,
                duty: 2,
                duty_pointer: u8::MAX,
                period: u16::MAX,
                period_timer: timer,
                ..Default::default()
            };
            ch2.tick_period(4096);
            let _ = ch2.get_amplitude();
            ch2.trigger();

            let mut ch3 = WaveChannel {
                enabled: true,
                dac_enabled: true,
                volume_shift: 1,
                wave_ram: [0xAB; 16],
                sample_pointer: u8::MAX,
                period: u16::MAX,
                period_timer: timer,
                ..Default::default()
            };
            ch3.tick_period(4096);
            let _ = ch3.get_amplitude();
            ch3.trigger();

            let mut ch4 = NoiseChannel {
                enabled: true,
                volume: 15,
                lfsr: u16::MAX,
                divisor: u8::MAX,
                shift_clock: u8::MAX,
                period_timer: u32::from(timer),
                ..Default::default()
            };
            ch4.tick_period(4096);
            let _ = ch4.get_amplitude();
            ch4.trigger();
        }
    }

    #[test]
    fn triggering_square1_produces_signal() {
        let mut ch1 = Square1Channel::default();
        let mut ch2 = Square2Channel::default();
        let mut ch3 = WaveChannel::default();
        let mut ch4 = NoiseChannel::default();
        write_channel_register(&mut ch1, &mut ch2, &mut ch3, &mut ch4, 0x11, 0x80);
        write_channel_register(&mut ch1, &mut ch2, &mut ch3, &mut ch4, 0x12, 0xF0);
        write_channel_register(&mut ch1, &mut ch2, &mut ch3, &mut ch4, 0x13, 0x00);
        write_channel_register(&mut ch1, &mut ch2, &mut ch3, &mut ch4, 0x14, 0x87);
        assert!(ch1.enabled);
        let mut saw_signal = false;
        for _ in 0..16 {
            ch1.tick_period(4096);
            if ch1.get_amplitude().abs() > 0.0 {
                saw_signal = true;
            }
        }
        assert!(saw_signal);
    }

    #[test]
    fn sweep_overflow_on_trigger_disables_ch1() {
        let mut ch1 = Square1Channel::default();
        let mut ch2 = Square2Channel::default();
        let mut ch3 = WaveChannel::default();
        let mut ch4 = NoiseChannel::default();
        write_channel_register(&mut ch1, &mut ch2, &mut ch3, &mut ch4, 0x10, 0x11); // period=1, add, shift=1
        write_channel_register(&mut ch1, &mut ch2, &mut ch3, &mut ch4, 0x12, 0xF0);
        write_channel_register(&mut ch1, &mut ch2, &mut ch3, &mut ch4, 0x13, 0x00);
        write_channel_register(&mut ch1, &mut ch2, &mut ch3, &mut ch4, 0x14, 0x87); // period=0x700 -> +0x380 > 2047
        assert!(!ch1.enabled, "sweep overflow on trigger must disable ch1");
    }

    #[test]
    fn length_counter_disables_channel() {
        let mut ch1 = Square1Channel::default();
        let mut ch2 = Square2Channel::default();
        let mut ch3 = WaveChannel::default();
        let mut ch4 = NoiseChannel::default();
        write_channel_register(&mut ch1, &mut ch2, &mut ch3, &mut ch4, 0x11, 0x3F);
        write_channel_register(&mut ch1, &mut ch2, &mut ch3, &mut ch4, 0x12, 0xF0);
        write_channel_register(&mut ch1, &mut ch2, &mut ch3, &mut ch4, 0x14, 0xC7);
        assert!(ch1.enabled);
        frame_sequencer_step(0, &mut ch1, &mut ch2, &mut ch3, &mut ch4);
        assert!(!ch1.enabled);
    }

    #[test]
    fn wave_full_volume_and_bipolar_low_volume() {
        let mut ch3 = WaveChannel {
            enabled: true,
            dac_enabled: true,
            volume_shift: 1,
            wave_ram: [0xFF; 16],
            ..Default::default()
        };
        assert!((ch3.get_amplitude() - 1.0).abs() < 1e-6);
        ch3.wave_ram = [0x00; 16];
        assert!((ch3.get_amplitude() + 1.0).abs() < 1e-6);

        ch3.volume_shift = 2;
        ch3.wave_ram = [0x0F; 16];
        let (mut pos, mut neg, mut sum) = (false, false, 0.0f32);
        for p in 0..32u8 {
            ch3.sample_pointer = p;
            let a = ch3.get_amplitude();
            pos |= a > 0.0;
            neg |= a < 0.0;
            sum += a;
        }
        assert!(pos && neg && (sum / 32.0).abs() < 1e-6);
    }

    #[test]
    fn duty_bitmask_matches_hardware_tables() {
        let tables = [
            [0, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 1, 1, 1],
            [0, 1, 1, 1, 1, 1, 1, 0],
        ];
        let mut ch = SquareChannel {
            enabled: true,
            volume: 15,
            ..Default::default()
        };
        for (d, tbl) in tables.iter().enumerate() {
            ch.duty = d as u8;
            for (s, &bit) in tbl.iter().enumerate() {
                ch.duty_pointer = s as u8;
                let expected = if bit == 1 { 1.0 } else { -1.0 };
                assert_eq!(ch.get_amplitude(), expected, "duty={d} step={s}");
            }
        }
    }

    #[test]
    fn tick_period_and_noise_lfsr_advance_multiple_steps() {
        let mut ch1 = Square1Channel {
            enabled: true,
            period: 2047,
            period_timer: 4,
            ..Default::default()
        };
        ch1.tick_period(40);
        assert_eq!(ch1.duty_pointer, 2);
        assert!((1..=4).contains(&ch1.period_timer));

        let base = NoiseChannel {
            enabled: true,
            divisor: 1,
            lfsr: 0x7FFF,
            period_timer: 16,
            ..Default::default()
        };
        let p = base.get_period();
        let mut lumped = base.clone();
        lumped.tick_period(5 * p);
        let mut stepped = base.clone();
        for _ in 0..5 {
            stepped.tick_period(p);
        }
        assert_eq!(lumped.lfsr, stepped.lfsr);
        assert_ne!(lumped.lfsr, 0x7FFF);
    }

    #[test]
    fn mix_stereo_and_edge_helpers() {
        let mut ch1 = SquareChannel {
            enabled: true,
            volume: 15,
            duty: 2,
            duty_pointer: 0,
            period_timer: 12,
            ..Default::default()
        };
        let (l, r) = mix_stereo(&ch1, &SquareChannel::default(), &WaveChannel::default(), &NoiseChannel::default(), 0x70, 0x11);
        assert!((l - 0.25).abs() < 1e-6); // left master 8/8 * 1/4
        assert!((r - 0.03125).abs() < 1e-6); // right master 1/8 * 1/4
        assert_eq!(cycles_to_next_edge(&ch1, &SquareChannel::default(), &WaveChannel::default(), &NoiseChannel::default(), 8185), Some(7));
        ch1.enabled = false;
        assert_eq!(cycles_to_next_edge(&ch1, &SquareChannel::default(), &WaveChannel::default(), &NoiseChannel::default(), 0), None);
    }
}
