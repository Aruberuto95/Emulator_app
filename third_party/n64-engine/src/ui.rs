//! Host adapter. Emulated peripherals never open files, windows or audio devices.
//! The application owns timing and persistence; this boundary carries typed data.
pub(crate) use crate::storage;
use crate::{bridge::ffi, device};

#[derive(Default)]
pub struct Storage {
    pub saves: storage::Saves,
    pub save_type: Vec<storage::SaveTypes>,
}

pub struct Ui {
    // Drops before the Device's RDRAM. Never serialize GPU handles.
    pub renderer: cxx::UniquePtr<ffi::Renderer>,
    pub game_id: String,
    pub storage: Storage,
    pub controllers: [bool; 4],
    pub input: [u32; 4],
    pub rumble: [std::cell::Cell<u8>; 4],
    pub samples: Vec<i16>,
    pub output_hz: u32,
    pub input_hz: u64,
    pub phase: f64,
    pub previous: [i16; 2],
    pub error: Option<String>,
}

impl Default for Ui {
    fn default() -> Self {
        Self::new()
    }
}

impl Ui {
    pub fn new() -> Self {
        Self {
            renderer: cxx::UniquePtr::null(),
            game_id: String::new(),
            storage: Storage::default(),
            controllers: [true, false, false, false],
            input: [0; 4],
            rumble: std::array::from_fn(|_| std::cell::Cell::new(0)),
            samples: Vec::with_capacity(4096),
            output_hz: 44100,
            input_hz: 33600,
            phase: 0.0,
            previous: [0; 2],
            error: None,
        }
    }
}

pub mod input {
    pub fn get(ui: &super::Ui, channel: usize) -> u32 {
        ui.input[channel]
    }
    pub fn set_rumble(ui: &super::Ui, channel: usize, strength: u8) {
        ui.rumble[channel].set(strength);
    }
}

pub mod video {
    use super::*;
    pub fn set_register(ui: &mut Ui, index: u32, value: u32) {
        if !ui.renderer.is_null() {
            ui.renderer.pin_mut().set_register(index, value);
        }
    }
    pub fn sync_rdp(ui: &mut Ui) {
        if !ui.renderer.is_null() {
            ui.renderer.pin_mut().wait_pending();
        }
    }
    pub fn process_rdp_list(d: &mut device::Device) -> u64 {
        match d
            .ui
            .renderer
            .pin_mut()
            .process(&d.rsp.mem[..4096], &mut d.rdp.regs_dpc)
        {
            Ok(timer) => timer,
            Err(error) => {
                d.ui.error = Some(error.to_string());
                d.cpu.running = false;
                0
            }
        }
    }
}

pub mod audio {
    use super::*;
    const MAX_SAMPLES: usize = 384_000 * 2;
    pub fn init_game_audio(ui: &mut Ui, hz: u64) {
        ui.input_hz = hz.max(1);
    }
    pub fn play_audio(d: &mut device::Device, address: usize, length: u64) {
        if length > 0x40000 || length % 4 != 0 {
            d.ui.error = Some("Invalid N64 audio DMA length".into());
            d.cpu.running = false;
            return;
        }
        let len = length as usize;
        if len == 0 {
            return;
        }
        let ratio = d.ui.input_hz as f64 / d.ui.output_hz as f64;
        let est_out = (((len / 4) as f64 / ratio.max(1e-6)) as usize * 2 + 4).min(16384);
        let mem = &*d.rdram.mem;
        let end = address.saturating_add(len);
        let in_bounds = end <= mem.len();
        let mut phase = d.ui.phase;
        let mut prev_l = f64::from(d.ui.previous[0]);
        let mut prev_r = f64::from(d.ui.previous[1]);
        let mut cur = d.ui.previous;
        d.ui.samples.reserve(est_out);
        for offset in (0..len).step_by(4) {
            let a = address + offset;
            // RDRAM is word-swapped on little-endian hosts.
            let word = if in_bounds {
                &mem[a..a + 4]
            } else {
                mem.get(a..a + 4).unwrap_or(&[0; 4])
            };
            cur = [
                i16::from_le_bytes([word[2], word[3]]),
                i16::from_le_bytes([word[0], word[1]]),
            ];
            let cur_l = f64::from(cur[0]);
            let cur_r = f64::from(cur[1]);
            let dl = cur_l - prev_l;
            let dr = cur_r - prev_r;
            while phase < 1.0 {
                if d.ui.samples.len() >= MAX_SAMPLES {
                    d.ui.error = Some("N64 audio output limit exceeded".into());
                    d.cpu.running = false;
                    d.ui.phase = phase;
                    d.ui.previous = cur;
                    return;
                }
                d.ui.samples
                    .push((prev_l + dl * phase).round().clamp(-32768.0, 32767.0) as i16);
                d.ui.samples
                    .push((prev_r + dr * phase).round().clamp(-32768.0, 32767.0) as i16);
                phase += ratio;
            }
            phase -= 1.0;
            prev_l = cur_l;
            prev_r = cur_r;
        }
        d.ui.phase = phase;
        d.ui.previous = cur;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn stereo_resampling_keeps_phase_across_dma_blocks() {
        let mut d = Box::new(crate::device::Device::new());
        d.rdram.mem = crate::ram::AlignedRam::new(0x400000);
        d.ui.input_hz = 48000;
        d.ui.output_hz = 96000;
        for (i, (left, right)) in [(1000i16, -1000i16), (-1000, 1000)].into_iter().enumerate() {
            let word = ((left as u16 as u32) << 16) | (right as u16 as u32);
            d.rdram.mem[i * 4..i * 4 + 4].copy_from_slice(&word.to_ne_bytes());
        }
        super::audio::play_audio(&mut d, 0, 4);
        super::audio::play_audio(&mut d, 4, 4);
        assert_eq!(d.ui.samples, [0, 0, 500, -500, 1000, -1000, 0, 0]);
        assert_eq!(d.ui.phase, 0.0);
        super::audio::play_audio(&mut d, 0, 0x40004);
        assert!(d.ui.error.is_some(), "oversized DMA must be rejected");
    }
}
