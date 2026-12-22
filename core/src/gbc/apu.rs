//! Game Boy Color APU. Channel state machines and mixing live in [`crate::psg`].

use crate::psg::{
    active_mask, frame_sequencer_step, mix_stereo, write_channel_register, NoiseChannel,
    Square1Channel, Square2Channel, WaveChannel,
};

/// Game Boy Color Audio Processing Unit (APU) with Resampler.
#[derive(Clone)]
pub struct Apu {
    pub ch1: Square1Channel,
    pub ch2: Square2Channel,
    pub ch3: WaveChannel,
    pub ch4: NoiseChannel,

    pub frame_seq_timer: u32,
    pub frame_seq_step: u8,
    psg_cycle_carry: u32,

    /// Suppress float mixing & resampling during fast-forward intermediate frames
    /// while preserving channel/length/NR52 timing state.
    pub skip_audio_mix: bool,
    last_rate_key: (bool, u32, u64),
    cached_cycles_per_sample: f64,

    pub resampler: crate::resampler::BoxResampler,
}

impl Default for Apu {
    fn default() -> Self {
        Self::new()
    }
}

impl Apu {
    pub fn new() -> Self {
        Self {
            ch1: Square1Channel::default(),
            ch2: Square2Channel::default(),
            ch3: WaveChannel::default(),
            ch4: NoiseChannel::default(),
            frame_seq_timer: 0,
            frame_seq_step: 0,
            psg_cycle_carry: 0,
            skip_audio_mix: false,
            last_rate_key: (false, 0, 0),
            cached_cycles_per_sample: 95.10893424,
            resampler: crate::resampler::BoxResampler::new(),
        }
    }

    pub fn set_skip_audio_mix(&mut self, skip: bool) {
        self.skip_audio_mix = skip;
    }

    pub fn reset(&mut self) {
        self.ch1 = Square1Channel::default();
        self.ch2 = Square2Channel::default();
        self.ch3 = WaveChannel::default();
        self.ch4 = NoiseChannel::default();
        self.frame_seq_timer = 0;
        self.frame_seq_step = 0;
        self.psg_cycle_carry = 0;
        self.resampler.reset();
    }

    #[inline]
    fn cycles_per_sample(&mut self, double_speed: bool, speed: f32) -> f64 {
        let out_hz = self.resampler.output_hz();
        let key = (double_speed, speed.to_bits(), out_hz.to_bits());
        if self.last_rate_key != key {
            let base_rate = if double_speed { 8_388_608.0 } else { 4_194_304.0 };
            self.cached_cycles_per_sample = (base_rate * speed as f64) / out_hz;
            self.last_rate_key = key;
        }
        self.cached_cycles_per_sample
    }

    /// Update channels and resample output into the stereo buffer.
    pub fn tick(
        &mut self,
        cycles: u32,
        io: &mut [u8],
        audio_buffer: &mut [i16],
        audio_offset: usize,
        double_speed: bool,
        speed: f32,
    ) {
        let nr52 = io[0x26];
        if (nr52 & 0x80) == 0 {
            self.ch1.enabled = false;
            self.ch2.enabled = false;
            self.ch3.enabled = false;
            self.ch4.enabled = false;
            if !self.skip_audio_mix {
                let cps = self.cycles_per_sample(double_speed, speed);
                self.resampler
                    .tick(cycles, 0.0, 0.0, cps, audio_buffer, audio_offset);
            }
            return;
        }

        // PSG period timers always clock from 4.194304 MHz even in CGB double-speed.
        let psg_cycles = if double_speed {
            let total = self.psg_cycle_carry + cycles;
            self.psg_cycle_carry = total & 1;
            total >> 1
        } else {
            self.psg_cycle_carry = 0;
            cycles
        };
        self.ch1.tick_period(psg_cycles);
        self.ch2.tick_period(psg_cycles);
        self.ch3.tick_period(psg_cycles);
        self.ch4.tick_period(psg_cycles);

        // 512 Hz frame sequencer (loop handles coarse HALT/FF chunks safely).
        let frame_seq_rate = if double_speed { 16384 } else { 8192 };
        self.frame_seq_timer += cycles;
        while self.frame_seq_timer >= frame_seq_rate {
            self.frame_seq_timer -= frame_seq_rate;
            let step = self.frame_seq_step;
            self.frame_seq_step = (step + 1) & 7;
            frame_sequencer_step(step, &mut self.ch1, &mut self.ch2, &mut self.ch3, &mut self.ch4);
        }

        if !self.skip_audio_mix {
            let (left, right) = mix_stereo(
                &self.ch1,
                &self.ch2,
                &self.ch3,
                &self.ch4,
                io[0x24],
                io[0x25],
            );
            let cps = self.cycles_per_sample(double_speed, speed);
            self.resampler.tick(
                cycles,
                left as f64,
                right as f64,
                cps,
                audio_buffer,
                audio_offset,
            );
        }

        io[0x26] = (nr52 & 0x80) | active_mask(&self.ch1, &self.ch2, &self.ch3, &self.ch4);
    }

    #[inline]
    pub fn write_register(&mut self, offset: u8, val: u8, _io: &mut [u8]) {
        write_channel_register(&mut self.ch1, &mut self.ch2, &mut self.ch3, &mut self.ch4, offset, val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_apu_still_emits_silence_samples() {
        let mut apu = Apu::new();
        let mut io = vec![0u8; 0x100];
        io[0x26] = 0x00;
        let mut buf = vec![0i16; 4096];
        apu.tick(70224, &mut io, &mut buf, 0, false, 1.0);
        let n = apu.resampler.sample_count;
        assert!((730..=740).contains(&n), "got {n}");
        assert!(buf[..n * 2].iter().all(|&s| s == 0));
    }

    #[test]
    fn dc_blocker_removes_offset_on_asymmetric_duty() {
        let mut apu = Apu::new();
        let mut io = vec![0u8; 0x100];
        io[0x26] = 0x80;
        io[0x24] = 0x77;
        io[0x25] = 0x11;
        apu.write_register(0x11, 0x00, &mut io);
        apu.write_register(0x12, 0xF0, &mut io);
        apu.write_register(0x13, 0x00, &mut io);
        apu.write_register(0x14, 0x87, &mut io);

        let mut buf = vec![0i16; 12000];
        while apu.resampler.sample_count < 4000 {
            apu.tick(64, &mut io, &mut buf, 0, false, 1.0);
        }
        let n = apu.resampler.sample_count;
        let start = n / 2;
        let mean = (start..n).map(|i| buf[i * 2] as i64).sum::<i64>() as f64 / (n - start) as f64;
        assert!(mean.abs() < 800.0, "mean={mean}");
    }
}
