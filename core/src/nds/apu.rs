// core/src/nds/apu.rs
//! NDS APU: 16 sound channels (PCM8, PCM16, IMA-ADPCM, PSG wave/noise) mixed to stereo.

use crate::resampler::BoxResampler;
use crate::snapshot::{Snap, Visitor};

/// Real NDS bus-cycle clock rate (33.513982 MHz => 59.8261 Hz at 560,190 cycles/frame).
pub const NDS_CYCLES_PER_SEC: f64 = 33_513_982.0;

const ADPCM_STEPS: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41,
    45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190,
    209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724,
    796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132,
    7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500,
    20350, 22385, 24623, 27086, 29794, 32767,
];

const ADPCM_INDEX_DELTA: [i32; 8] = [-1, -1, -1, -1, 2, 4, 6, 8];
const VOL_DIV_SCALE: [f32; 4] = [1.0, 0.5, 0.25, 0.0625];
const DIV_MUL16: [i64; 4] = [16, 8, 4, 1];
const INV_128: f32 = 1.0 / 128.0;
const INV_32768: f32 = 1.0 / 32768.0;
const MIX_UNIT_SCALE: f64 = 1.0 / (32768.0 * 128.0 * 16.0 * 128.0 * 128.0);

#[derive(Clone, Copy, Default)]
pub struct NdsChannel {
    pub cnt: u32,
    pub sad: u32,
    pub tmr: u16,
    pub pnt: u16,
    pub len: u32,

    pub active: bool,
    /// True after a one-shot ends with SOUNDxCNT bit 15 (Hold) set.
    pub held: bool,
    pub cursor: u32,
    pub timer_acc: u32,
    pub sample: i16,
    pub adpcm_high: bool,
    pub adpcm_val: i32,
    pub adpcm_idx: i32,
    pub adpcm_loop_val: i32,
    pub adpcm_loop_idx: i32,

    pub psg_phase: u8,
    pub noise_lfsr: u16,
    /// Cached `period_cycles()` (non-serialized; refreshed on `tmr` writes and snapshot load).
    pub period: u32,
}

impl NdsChannel {
    #[inline(always)]
    pub fn format(&self) -> u32 {
        (self.cnt >> 29) & 3
    }

    #[inline(always)]
    pub fn repeat_mode(&self) -> u32 {
        (self.cnt >> 27) & 3
    }

    #[inline(always)]
    pub fn total_bytes(&self) -> u32 {
        (u32::from(self.pnt) + self.len) * 4
    }

    #[inline(always)]
    pub fn loop_start_bytes(&self) -> u32 {
        let p = u32::from(self.pnt) * 4;
        if self.format() == 2 { p.max(4) } else { p }
    }

    #[inline(always)]
    pub fn period_cycles(&self) -> u32 {
        2 * (0x1_0000 - u32::from(self.tmr))
    }

    #[inline(always)]
    pub fn refresh_period(&mut self) {
        self.period = self.period_cycles();
    }

    #[inline(always)]
    fn stereo_units(&self, index: usize) -> (i64, i64) {
        if (!self.active && !self.held) || (self.format() == 3 && index < 8) {
            return (0, 0);
        }
        let vol = i64::from(self.cnt & 0x7F);
        let div = DIV_MUL16[((self.cnt >> 8) & 3) as usize];
        let pan = i64::from((self.cnt >> 16) & 0x7F);
        let s = i64::from(self.sample) * vol * div;
        (s * (128 - pan), s * pan)
    }

    #[inline]
    pub fn adpcm_decode(&mut self, nib: u8) {
        self.adpcm_idx = self.adpcm_idx.clamp(0, 88);
        let step = ADPCM_STEPS[self.adpcm_idx as usize];
        let mut diff = step >> 3;
        if nib & 1 != 0 { diff += step >> 2; }
        if nib & 2 != 0 { diff += step >> 1; }
        if nib & 4 != 0 { diff += step; }
        self.adpcm_val = if nib & 8 != 0 {
            (self.adpcm_val - diff).max(-0x7FFF)
        } else {
            (self.adpcm_val + diff).min(0x7FFF)
        };
        self.adpcm_idx = (self.adpcm_idx + ADPCM_INDEX_DELTA[(nib & 7) as usize]).clamp(0, 88);
        self.sample = self.adpcm_val as i16;
    }

    #[inline]
    pub fn psg_step(&mut self, index: usize) {
        if index >= 14 {
            if self.noise_lfsr & 1 != 0 {
                self.noise_lfsr = (self.noise_lfsr >> 1) ^ 0x6000;
                self.sample = -0x7FFF;
            } else {
                self.noise_lfsr >>= 1;
                self.sample = 0x7FFF;
            }
        } else if index >= 8 {
            let duty = ((self.cnt >> 24) & 7) as u8;
            let phase = self.psg_phase;
            self.psg_phase = (phase + 1) & 7;
            self.sample = if duty == 7 || phase < 7 - duty { -0x7FFF } else { 0x7FFF };
        }
    }
}

pub struct NdsApu {
    pub channels: [NdsChannel; 16],
    pub soundcnt: u16,
    pub soundbias: u16,
    pub cap_cnt: [u8; 2],
    pub cap_dad: [u32; 2],
    pub cap_len: [u16; 2],
    pub resampler: BoxResampler,
    // Derived non-serialized mixer/scheduler caches (rebuilt on `new()` and snapshot load).
    ch_l: [i64; 16],
    ch_r: [i64; 16],
    mix_l: i64,
    mix_r: i64,
    pub active_mask: u16,
    pub next_edge: u32,
    master_on: bool,
    master_scale: f64,
}

impl Default for NdsApu {
    fn default() -> Self {
        Self::new()
    }
}

impl NdsApu {
    pub fn new() -> Self {
        let mut apu = Self {
            channels: [NdsChannel::default(); 16],
            soundcnt: 0,
            soundbias: 0,
            cap_cnt: [0; 2],
            cap_dad: [0; 2],
            cap_len: [0; 2],
            resampler: BoxResampler::new(),
            ch_l: [0; 16],
            ch_r: [0; 16],
            mix_l: 0,
            mix_r: 0,
            active_mask: 0,
            next_edge: u32::MAX,
            master_on: false,
            master_scale: 0.0,
        };
        apu.rebuild_caches();
        apu
    }

    /// Refresh cached master enable and volume scale after a `SOUNDCNT` write.
    #[inline(always)]
    pub fn sync_soundcnt(&mut self) {
        self.master_on = (self.soundcnt & 0x8000) != 0;
        self.master_scale = f64::from(self.soundcnt & 0x7F) * MIX_UNIT_SCALE;
    }

    /// Update exact drift-free `i64` stereo contribution for channel `i` without recomputing period.
    #[inline(always)]
    pub fn sync_channel_mix(&mut self, i: usize) {
        let ch = &self.channels[i];
        let (nl, nr) = ch.stereo_units(i);
        self.mix_l += nl - self.ch_l[i];
        self.mix_r += nr - self.ch_r[i];
        self.ch_l[i] = nl;
        self.ch_r[i] = nr;
        let bit = 1u16 << i;
        if ch.active {
            self.active_mask |= bit;
        } else {
            self.active_mask &= !bit;
        }
    }

    /// Sync channel `i` period, active mask, and incremental stereo contribution.
    #[inline(always)]
    pub fn sync_channel(&mut self, i: usize) {
        self.channels[i].refresh_period();
        self.sync_channel_mix(i);
        self.recompute_next_edge();
    }

    /// Recompute bus cycles until the earliest active channel overflow.
    #[inline(always)]
    pub fn recompute_next_edge(&mut self) {
        let mut mask = self.active_mask;
        let mut min_edge = u32::MAX;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let ch = &self.channels[i];
            let rem = ch.period.saturating_sub(ch.timer_acc);
            if rem < min_edge {
                min_edge = rem;
            }
        }
        self.next_edge = min_edge;
    }

    /// Rebuild all derived mixer and scheduler caches (used on init and snapshot load).
    pub fn rebuild_caches(&mut self) {
        self.sync_soundcnt();
        self.mix_l = 0;
        self.mix_r = 0;
        self.active_mask = 0;
        for i in 0..16 {
            self.channels[i].refresh_period();
            let (l, r) = self.channels[i].stereo_units(i);
            self.ch_l[i] = l;
            self.ch_r[i] = r;
            self.mix_l += l;
            self.mix_r += r;
            if self.channels[i].active {
                self.active_mask |= 1u16 << i;
            }
        }
        self.recompute_next_edge();
    }

    /// O(1) cached stereo mix in `[-1, 1]`. Requires callers to keep caches synced via `sync_*`.
    #[inline(always)]
    pub fn mix_cached(&self) -> (f64, f64) {
        if !self.master_on {
            return (0.0, 0.0);
        }
        let s = self.master_scale;
        ((self.mix_l as f64 * s).clamp(-1.0, 1.0), (self.mix_r as f64 * s).clamp(-1.0, 1.0))
    }

    pub fn read_reg(&self, offset: u32) -> u8 {
        match offset {
            0x500 => self.soundcnt as u8,
            0x501 => (self.soundcnt >> 8) as u8,
            0x504 => self.soundbias as u8,
            0x505 => (self.soundbias >> 8) as u8,
            0x508 | 0x509 => self.cap_cnt[(offset - 0x508) as usize],
            0x510..=0x513 => (self.cap_dad[0] >> ((offset - 0x510) * 8)) as u8,
            0x518..=0x51B => (self.cap_dad[1] >> ((offset - 0x518) * 8)) as u8,
            o if (0x400..0x500).contains(&o) => {
                let ch = &self.channels[((o - 0x400) / 16) as usize];
                match o & 0xF {
                    0 => ch.cnt as u8,
                    1 => (ch.cnt >> 8) as u8,
                    2 => (ch.cnt >> 16) as u8,
                    3 => ((ch.cnt >> 24) as u8 & 0x7F) | ((ch.active as u8) << 7),
                    _ => 0,
                }
            }
            _ => 0,
        }
    }

    /// Stereo mix normalized to `[-1, 1]`. Honors master enable, channel volume/divider/pan, and Hold.
    pub fn mix(&self) -> (f64, f64) {
        if (self.soundcnt & 0x8000) == 0 {
            return (0.0, 0.0);
        }
        let mut l = 0.0f32;
        let mut r = 0.0f32;
        for (i, ch) in self.channels.iter().enumerate() {
            if (!ch.active && !ch.held) || (ch.format() == 3 && i < 8) {
                continue;
            }
            let vol = (ch.cnt & 0x7F) as f32 * INV_128;
            let div = VOL_DIV_SCALE[((ch.cnt >> 8) & 3) as usize];
            let pan = ((ch.cnt >> 16) & 0x7F) as f32;
            let s = ch.sample as f32 * INV_32768 * vol * div;
            l += s * ((128.0 - pan) * INV_128);
            r += s * (pan * INV_128);
        }
        let master = (self.soundcnt & 0x7F) as f32 * INV_128;
        ((l * master).clamp(-1.0, 1.0) as f64, (r * master).clamp(-1.0, 1.0) as f64)
    }
}

impl Snap for NdsChannel {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.cnt.snap(v);
        self.sad.snap(v);
        self.tmr.snap(v);
        self.pnt.snap(v);
        self.len.snap(v);
        self.active.snap(v);
        self.held.snap(v);
        self.cursor.snap(v);
        self.timer_acc.snap(v);
        self.sample.snap(v);
        self.adpcm_high.snap(v);
        self.adpcm_val.snap(v);
        self.adpcm_idx.snap(v);
        self.adpcm_loop_val.snap(v);
        self.adpcm_loop_idx.snap(v);
        self.psg_phase.snap(v);
        self.noise_lfsr.snap(v);
    }
}

impl Snap for NdsApu {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.channels.snap(v);
        self.soundcnt.snap(v);
        self.soundbias.snap(v);
        self.cap_cnt.snap(v);
        self.cap_dad.snap(v);
        self.cap_len.snap(v);
        self.resampler.snap(v);
        if v.loading() {
            self.rebuild_caches();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adpcm_decode_reference_vector_and_saturates() {
        let mut ch = NdsChannel::default();
        ch.adpcm_decode(0x7);
        assert_eq!((ch.sample, ch.adpcm_idx), (11, 8));
        ch.adpcm_decode(0x8);
        assert_eq!((ch.sample, ch.adpcm_idx), (9, 7));

        let mut sat = NdsChannel { adpcm_val: 0x7FF0, adpcm_idx: 88, ..Default::default() };
        sat.adpcm_decode(0x7);
        assert_eq!((sat.adpcm_val, sat.adpcm_idx), (0x7FFF, 88));
        sat.adpcm_val = -0x7FF0;
        sat.adpcm_decode(0xF);
        assert_eq!(sat.adpcm_val, -0x7FFF);
        for _ in 0..30 {
            sat.adpcm_decode(0x8);
        }
        assert_eq!(sat.adpcm_idx, 58);
    }

    #[test]
    fn mix_respects_enable_volume_pan_and_hold() {
        let mut apu = NdsApu::new();
        apu.channels[0].active = true;
        apu.channels[0].cnt = 0x007F_007F;
        apu.channels[0].sample = 16384;
        assert_eq!(apu.mix(), (0.0, 0.0));
        apu.soundcnt = 0x807F;
        let (l, r) = apu.mix();
        assert!(r > 0.05 && (r / l - 127.0).abs() < 1e-4);

        let mut centred = NdsApu::new();
        centred.soundcnt = 0x807F;
        centred.channels[0] = NdsChannel {
            active: true,
            cnt: 0x0040_007F,
            sample: 16384,
            ..Default::default()
        };
        let (cl, cr) = centred.mix();
        assert!((cl - cr).abs() < 1e-12);

        // Held channel keeps contributing after one-shot completion.
        centred.channels[0].active = false;
        centred.channels[0].held = true;
        assert!((centred.mix().0 - cl).abs() < 1e-12);

        apu.channels[0].cnt |= 3 << 29;
        assert_eq!(apu.mix(), (0.0, 0.0));
        apu.channels[8] = apu.channels[0];
        apu.channels[0] = NdsChannel::default();
        assert!(apu.mix().1 > 0.05);
    }

    #[test]
    fn psg_duty_and_noise_lfsr() {
        let count_high = |duty: u32| {
            let mut ch = NdsChannel { cnt: duty << 24, ..Default::default() };
            (0..8).filter(|_| { ch.psg_step(8); ch.sample > 0 }).count()
        };
        assert_eq!((count_high(0), count_high(3), count_high(6), count_high(7)), (1, 4, 7, 0));
        let mut ch = NdsChannel { sample: 1234, ..Default::default() };
        ch.psg_step(0);
        assert_eq!(ch.sample, 1234);

        let mut noise = NdsChannel { noise_lfsr: 0x7FFF, ..Default::default() };
        for k in 0..29 {
            noise.psg_step(14);
            assert_eq!(noise.sample < 0, k < 14 || k == 28);
        }
        assert_eq!(noise.noise_lfsr, 0x6000);
    }

    #[test]
    fn read_reg_busy_and_write_only_semantics() {
        let mut apu = NdsApu::new();
        apu.channels[2].cnt = 0xAB00_1234;
        let base = 0x400 + 2 * 16;
        assert_eq!(apu.read_reg(base + 3), 0x2B);
        apu.channels[2].active = true;
        assert_eq!(apu.read_reg(base + 3), 0xAB);
        assert_eq!((apu.read_reg(base + 4), apu.read_reg(base + 8), apu.read_reg(base + 0xC)), (0, 0, 0));
    }
}
