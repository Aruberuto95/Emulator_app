use crate::ffi::ButtonState;
use std::path::Path;

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum EmulatorState {
    Splash,
    Gameplay,
}

/// Allocates a zeroed `Vec<T>` with `len` elements plus padding so that
/// `&vec[offset..]` starts on an `alignment`-byte boundary.
/// Returns `(vec, offset)` where `offset` is in ELEMENTS, not bytes.
fn allocate_aligned<T: Copy + Default>(len: usize, alignment: usize) -> (Vec<T>, usize) {
    let elem_size = std::mem::size_of::<T>();
    debug_assert!(alignment % elem_size == 0);
    let vec = vec![T::default(); len + alignment / elem_size];
    let ptr = vec.as_ptr() as usize;
    let aligned_ptr = (ptr + alignment - 1) & !(alignment - 1);
    let offset = (aligned_ptr - ptr) / elem_size;
    (vec, offset)
}

/// Packs 8-bit RGB into BGR555, the native framebuffer format (splash/mock paths only;
/// the PPUs produce BGR555 directly from palette RAM).
fn bgr555(r: u8, g: u8, b: u8) -> u16 {
    (((b as u16) >> 3) << 10) | (((g as u16) >> 3) << 5) | ((r as u16) >> 3)
}

/// Shared bus cycles per NDS interleave; ARM9 gets two native clocks per bus cycle.
/// Larger slices amortize CPU dispatch, timers, APU and PPU work, and allow
/// longer compiled chains. 2048 bus cycles preserves the previous maximum of
/// 4096 native ARM9 clocks between peripheral updates. Using 4096 bus cycles
/// doubled that interval and could skip complete 2130-cycle scanlines.
///
/// IPCSYNC writes set `NdsMmu::ipc_yield`, ending a CPU slice at an instruction
/// boundary so the partner can respond before a short polling timeout expires.
/// ARM7 receives only time ARM9 actually reached; native-cycle credits preserve
/// instruction overshoot instead of granting the unused part of an early yield.
///
/// Keep `nds_boot_handshake_audio_guard`: a stalled handshake can still draw a
/// plausible frame while producing silence. Width changes also require clock,
/// JIT/interpreter parity and audio checks; timing-derived hashes can change.
/// `EMU_NDS_SLICE` is an experimental override, clamped to 8..=8192 and cached once.
///
/// Historical measurements predate the CPU-clock correction and do not certify
/// current 5x delivery. The [usage guide](../../README.md#medir-rendimiento-nds)
/// describes measurement and validation requirements.
#[inline]
fn nds_interleave_cycles() -> (u32, bool) {
    static CACHE: std::sync::OnceLock<(u32, bool)> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| match std::env::var("EMU_NDS_SLICE").ok().and_then(|s| s.parse::<u32>().ok()) {
        Some(v) => (v.clamp(8, 8192), true),
        None => (2048, false),
    })
}

/// Is the run loop inside the last `frames_from_end` video frames of this tick?
///
/// At `speed > 1` one `tick()` sweeps through several video frames but the
/// frontend only ever looks at the last one, so the pixel work for the others is
/// pure cost. Timing — scanline counters, HBlank/VBlank IRQs, DMA, the APU — is
/// never gated on this; only composition and rasterization are.
///
/// `frames_from_end` is 1 for a renderer whose output is consumed in the same
/// frame it is produced (both 2D compositors) and 2 for one consumed a frame
/// later (the NDS 3D rasterizer, whose back buffer is published at VBlank and
/// sampled by the *next* frame's scanlines).
///
/// At `speed == 1`, `cycle_budget == base_cycles` and the answer is always
/// `true` for any `frames_from_end >= 1`, so normal-speed rendering is
/// unaffected by construction.
#[inline]
fn in_final_frames(
    cycles_run: u32,
    base_cycles: u32,
    cycle_budget: u32,
    frames_from_end: u32,
) -> bool {
    // Saturating so a pathological budget (or a `base_cycles * frames_from_end`
    // wider than the budget) reads as "yes, render" rather than wrapping to
    // "no": dropping a frame is a visible defect, drawing a spare one is not.
    cycles_run.saturating_add(base_cycles.saturating_mul(frames_from_end)) >= cycle_budget
}

pub struct Emulator {
    pub(crate) n64: Option<n64_engine::Engine>,
    pub(crate) runtime_error: String,
    n64_audio: Vec<i16>,
    n64_frame_credit: f64,
    /// Back buffer the PPU draws into. Pixel format is BGR555 (XBGR1555):
    /// R bits 0-4, G bits 5-9, B bits 10-14, bit 15 always 0.
    pub(crate) raw_video_buffer: Vec<u16>,
    /// Front buffer returned by get_video_buffer(). The PPU draws into raw_video_buffer
    /// (back); on the VBlank edge the two buffers (and their offsets) are swapped, so
    /// the frontend never observes a half-rendered frame (no tearing).
    pub(crate) front_video_buffer: Vec<u16>,
    pub(crate) raw_audio_buffer: Vec<i16>,
    pub(crate) video_offset: usize,
    pub(crate) front_offset: usize,
    pub(crate) audio_offset: usize,
    pub(crate) is_playing: bool,
    pub(crate) buttons: ButtonState,
    pub(crate) ticks: u32,
    pub(crate) state: EmulatorState,
    pub(crate) player_x: u8,
    pub(crate) player_y: u8,
    pub(crate) console_type: crate::ffi::ConsoleType,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) speed: f32,
    /// Sample rate the core emits at, mirrored into every APU's resampler.
    /// Set by the frontend from the audio device's real rate; see
    /// [`Emulator::set_audio_sample_rate`].
    pub(crate) output_hz: u32,
    pub(crate) frame_skip: u32,
    pub(crate) cpu_cycles: u64,
    pub(crate) rendered_frames: u32,

    // Real GBC Emulator Components
    pub gbc_cpu: crate::gbc::cpu::Cpu,
    pub gbc_mmu: crate::gbc::mmu::Mmu,
    pub gbc_ppu: crate::gbc::ppu::Ppu,
    pub rom_path: std::path::PathBuf,
    pub base_dir: std::path::PathBuf,
    pub rom_loaded: bool,
    // Cartridge identity and host I/O status are not emulated snapshot state.
    pub(crate) rom_hash: Option<u64>,
    pub(crate) battery_error: String,

    // Real GBA Emulator Components
    pub gba_cpu: crate::gba::cpu::GbaCpu,
    pub gba_mmu: crate::gba::mmu::GbaMmu,
    pub gba_ppu: crate::gba::ppu::GbaPpu,
    pub(crate) extra_fields: Vec<(String, String)>,

    // Real NDS Emulator Components
    pub nds_arm9: crate::nds::cpu::Arm9Cpu,
    pub nds_arm7: crate::nds::cpu::Arm7Cpu,
    pub nds_mmu: crate::nds::mmu::NdsMmu,
    pub nds_ppu: crate::nds::ppu::NdsPpu,
    /// Native CPU cycles already executed beyond the shared peripheral clock.
    /// Kept across ticks so instruction overshoot and half bus cycles are never lost.
    nds_arm9_ahead: u32,
    nds_arm7_ahead: u32,
    // Fast-forward leaves a partial back buffer after its selected VBlank.
    // Keep the last complete front frame while continuous rendering resumes.
    nds_discard_next_frame: bool,
}

impl Emulator {
    pub fn new() -> Self {
        let (raw_video_buffer, video_offset) = allocate_aligned::<u16>(256 * 384, 16);
        let (front_video_buffer, front_offset) = allocate_aligned::<u16>(256 * 384, 16);
        let (raw_audio_buffer, audio_offset) = allocate_aligned::<i16>(1470 * 4, 16);

        Self {
            n64: None,
            runtime_error: String::new(),
            n64_audio: Vec::new(),
            n64_frame_credit: 0.0,
            raw_video_buffer,
            front_video_buffer,
            raw_audio_buffer,
            video_offset,
            front_offset,
            audio_offset,
            is_playing: false,
            buttons: ButtonState {
                up: false,
                down: false,
                left: false,
                right: false,
                a: false,
                b: false,
                start: false,
                select: false,
                l: false,
                r: false,
                x: false,
                y: false,
                nds_touch_x: 0,
                nds_touch_y: 0,
                nds_touch_pressed: false,
            },
            ticks: 0,
            state: EmulatorState::Splash,
            player_x: 80,
            player_y: 72,
            console_type: crate::ffi::ConsoleType::Gbc,
            width: 160,
            height: 144,
            speed: 1.0,
            output_hz: crate::resampler::DEFAULT_OUTPUT_HZ,
            frame_skip: 0,
            cpu_cycles: 0,
            rendered_frames: 0,
            gbc_cpu: crate::gbc::cpu::Cpu::new(),
            gbc_mmu: crate::gbc::mmu::Mmu::new(vec![], None),
            gbc_ppu: crate::gbc::ppu::Ppu::new(),
            rom_path: std::path::PathBuf::new(),
            base_dir: std::path::PathBuf::new(),
            rom_loaded: false,
            rom_hash: None,
            battery_error: String::new(),
            gba_cpu: crate::gba::cpu::GbaCpu::new(),
            gba_mmu: crate::gba::mmu::GbaMmu::new(vec![]),
            gba_ppu: crate::gba::ppu::GbaPpu::new(),
            extra_fields: Vec::new(),
            nds_arm9: crate::nds::cpu::Arm9Cpu::new(),
            nds_arm7: crate::nds::cpu::Arm7Cpu::new(),
            nds_mmu: crate::nds::mmu::NdsMmu::new(),
            nds_ppu: crate::nds::ppu::NdsPpu::new(),
            nds_arm9_ahead: 0,
            nds_arm7_ahead: 0,
            nds_discard_next_frame: false,
        }
    }

    pub fn play(&mut self) {
        self.is_playing = true;
    }

    pub fn pause(&mut self) {
        self.is_playing = false;
    }

    pub fn reset(&mut self) {
        if let Some(engine) = &mut self.n64 {
            self.runtime_error.clear();
            if let Err(error) = engine.reset() { self.runtime_error=error; self.is_playing=false; }
            (self.width,self.height)=engine.dimensions();
            self.buttons=ButtonState::default();
            self.ticks=0; self.cpu_cycles=0; self.rendered_frames=0;
            self.n64_frame_credit=0.0; self.n64_audio.clear();
            return;
        }
        // ponytail: un RESET con ROM cargado reinicia la consola dentro del juego,
        // no al placeholder azul. Splash solo aplica cuando no hay ROM.
        self.state = if self.rom_loaded {
            EmulatorState::Gameplay
        } else {
            EmulatorState::Splash
        };
        self.ticks = 0;
        if self.console_type == crate::ffi::ConsoleType::Gba {
            self.player_x = 120;
            self.player_y = 80;
            self.gba_ppu = crate::gba::ppu::GbaPpu::new();
            self.gba_mmu.apu = crate::gba::apu::GbaApu::new();
            // In-game RESET reboots the cartridge (PC = entry, pipeline primed),
            // not the zeroed BIOS.
            self.gba_cpu.boot(&mut self.gba_mmu);
        } else if self.console_type == crate::ffi::ConsoleType::Nds {
            self.player_x = 128;
            self.player_y = 192;
            self.nds_ppu.reset();
            if self.rom_loaded {
                let rom = std::mem::take(&mut self.nds_mmu.rom);
                let _ = crate::nds::hle::boot_load_rom(
                    &mut self.nds_mmu,
                    &mut self.nds_arm9,
                    &mut self.nds_arm7,
                    &rom,
                );
                self.nds_mmu.rom = rom;
            }
        } else {
            self.player_x = 80;
            self.player_y = 72;
            self.gbc_cpu.reset();
            self.gbc_ppu.reset();
            self.gbc_mmu.apu.reset();
        }
        self.buttons = ButtonState {
            up: false,
            down: false,
            left: false,
            right: false,
            a: false,
            b: false,
            start: false,
            select: false,
            l: false,
            r: false,
            x: false,
            y: false,
            nds_touch_x: 0,
            nds_touch_y: 0,
            nds_touch_pressed: false,
        };
        self.cpu_cycles = 0;
        self.rendered_frames = 0;
        self.nds_arm9_ahead = 0;
        self.nds_arm7_ahead = 0;
        self.nds_discard_next_frame = false;
        self.raw_video_buffer.fill(0);
        self.front_video_buffer.fill(0);
        self.raw_audio_buffer.fill(0);
        // The GBA branch above rebuilt its APU, so restore the host rate.
        self.sync_audio_rate();
    }

    fn reset_on_rom_load(&mut self) {
        self.runtime_error.clear(); self.n64_frame_credit=0.0; self.n64_audio.clear();
        if self.console_type == crate::ffi::ConsoleType::N64 {
            // A cartridge switch must not inherit another console's fast-forward.
            self.speed = self.speed.min(self.max_speed());
            self.ticks=0; self.cpu_cycles=0; self.rendered_frames=0;
            self.state=EmulatorState::Gameplay;
            self.width=320; self.height=240;
            return;
        }
        self.n64=None;
        self.ticks = 0;
        // ponytail: un ROM cargado arranca directo en Gameplay (corre el core real);
        // Splash es solo el placeholder cuando no hay ROM. reset_on_rom_load() solo
        // se llama desde load_rom/load_rom_path, ambas tras rom_loaded = true.
        self.state = EmulatorState::Gameplay;
        self.cpu_cycles = 0;
        self.rendered_frames = 0;
        self.nds_arm9_ahead = 0;
        self.nds_arm7_ahead = 0;
        self.nds_discard_next_frame = false;
        self.raw_video_buffer.fill(0);
        self.front_video_buffer.fill(0);
        self.raw_audio_buffer.fill(0);
        self.gbc_cpu.reset();
        self.gbc_ppu.reset();
        self.gbc_mmu.apu.reset();
        self.gba_ppu = crate::gba::ppu::GbaPpu::new();
        self.gba_mmu.apu = crate::gba::apu::GbaApu::new();
        if self.console_type == crate::ffi::ConsoleType::Nds {
            self.nds_ppu.reset();
            let rom = std::mem::take(&mut self.nds_mmu.rom);
            let _ = crate::nds::hle::boot_load_rom(
                &mut self.nds_mmu,
                &mut self.nds_arm9,
                &mut self.nds_arm7,
                &rom,
            );
            self.nds_mmu.rom = rom;
        } else {
            self.gba_cpu.boot(&mut self.gba_mmu);
        }
        // Both callers (`load_rom`, `load_rom_path`) replace whole MMUs above,
        // and the GBA APU is rebuilt unconditionally here, so the host rate has
        // to be re-applied last — after every construction this path performs.
        self.sync_audio_rate();
    }

    /// Persist battery-backed save RAM to disk immediately (GBC SRAM / GBA and NDS flash).
    /// Idempotent and dirty-gated: no-ops when no ROM is loaded, the path is
    /// empty, or nothing was written. Call before ROM teardown/switch and on app
    /// quit so in-game saves are never lost.
    pub fn flush_battery(&mut self) -> Result<(), String> {
        if !self.rom_loaded || self.rom_path.as_os_str().is_empty() {
            return Ok(());
        }
        let result = (|| {
            match self.console_type {
                crate::ffi::ConsoleType::N64 => {
                    if let Some(engine)=&mut self.n64 {
                        if engine.battery_dirty() {
                            crate::rom::write_battery_file(&self.rom_path,&self.base_dir,&engine.battery_data()?)?;
                            engine.battery_clean();
                        }
                    }
                }
                crate::ffi::ConsoleType::Gbc => {
                    if self.gbc_mmu.mbc.is_dirty {
                        self.gbc_mmu.mbc.save_sram(&self.rom_path, &self.base_dir)?;
                        self.gbc_mmu.mbc.is_dirty = false;
                    }
                }
                crate::ffi::ConsoleType::Gba => {
                    if self.gba_mmu.flash.is_dirty {
                        self.gba_mmu.flash.save_flash_to_disk(&self.rom_path, &self.base_dir)?;
                        self.gba_mmu.flash.is_dirty = false;
                    }
                }
                crate::ffi::ConsoleType::Nds => {
                    if self.nds_mmu.backup.is_dirty() {
                        // save_to_disk clears the dirty flag itself on success, so a
                        // failed write stays pending and the next flush retries.
                        self
                            .nds_mmu
                            .backup
                            .save_to_disk(&self.rom_path, &self.base_dir)?;
                    }
                }
                _ => {}
            }
            Ok(())
        })().map_err(|e: String| format!("BATTERY_SAVE_ERROR {e}"));
        self.battery_error = result.as_ref().err().cloned().unwrap_or_default();
        result
    }

    pub fn tick(&mut self) {
        self.tick_with_video(true);
    }

    /// Advance emulation and audio, optionally omitting an unpresented frame.
    /// NDS callers omit video only at >=2x, where each selected frame is complete.
    pub fn tick_with_video(&mut self, render_video: bool) {
        // Sample count for the placeholder audio fills below (paused silence, splash
        // silence, no-ROM mock beep). Real gameplay audio is produced by the APU
        // resampler and sized by `resampler.sample_count`, not by this.
        //
        // It MUST equal what `get_audio_buffer` reports outside gameplay, which is
        // `audio_frames_per_tick()`. The old `735 * speed` matched neither: at a
        // 48 kHz host it filled 735 frames of a block reported as 800, so the tail
        // handed to the frontend was whatever the previous tick left there — 65
        // stale frames re-emitted every tick, i.e. a buzz locked to the frame rate.
        let placeholder_samples = self.audio_frames_per_tick();
        if !self.is_playing {
            let end = self.audio_offset + placeholder_samples * 2;
            self.raw_audio_buffer[self.audio_offset..end].fill(0);
            return;
        }

        self.ticks += 1;

        // Periodic battery save (~every 600 ticks): dirty-gated, covers GBC SRAM,
        // GBA flash and the NDS cartridge backup chip. Bounds save-data loss to
        // ~10 seconds at 1x on an unexpected exit.
        if self.ticks % 600 == 0 {
            let _ = self.flush_battery(); // Error remains visible; retry next interval.
        }

        // Saturating so the divisor is provably >= 1 even if some future path
        // writes `frame_skip` without going through `set_frame_skip`.
        let is_render_tick = render_video && self.ticks % self.frame_skip.saturating_add(1) == 0;
        if is_render_tick {
            self.rendered_frames += 1;
        }

        if let Some(engine) = &mut self.n64 {
            self.n64_audio.clear();
            self.n64_frame_credit += f64::from(self.speed);
            engine.set_audio_rate((self.output_hz as f32 / self.speed).round() as u32);
            while self.n64_frame_credit >= 1.0 {
                self.n64_frame_credit -= 1.0;
                if let Err(error) = engine.tick(is_render_tick && self.n64_frame_credit < 1.0) {
                    self.runtime_error=error; self.is_playing=false; break;
                }
                self.n64_audio.extend_from_slice(engine.audio());
            }
            (self.width,self.height)=engine.dimensions();
            self.cpu_cycles=engine.cycles();
            return;
        }
        let base_cycles: u32 = match self.console_type {
            crate::ffi::ConsoleType::Gba => 280896,
            crate::ffi::ConsoleType::Gbc => {
                if self.gbc_cpu.double_speed {
                    140448
                } else {
                    70224
                }
            }
            _ => 70224,
        };
        let cycle_budget = Self::cycle_budget(base_cycles, self.speed);

        // Handle splash state transitions and rendering
        if self.state == EmulatorState::Splash {
            self.cpu_cycles = self.cpu_cycles.wrapping_add(cycle_budget as u64);

            if self.buttons.start {
                self.state = EmulatorState::Gameplay;
                if self.console_type == crate::ffi::ConsoleType::Gba {
                    self.player_x = 120;
                    self.player_y = 80;
                } else {
                    self.player_x = 80;
                    self.player_y = 72;
                }

                if is_render_tick {
                    let bg = bgr555(
                        ((self.ticks * 2) % 256) as u8,
                        ((self.ticks * 3) % 256) as u8,
                        ((self.ticks * 5) % 256) as u8,
                    );
                    let active_len = self.width as usize * self.height as usize;
                    let vo = self.video_offset;
                    self.raw_video_buffer[vo..vo + active_len].fill(bg);
                    let offset = (self.player_y as usize * self.width as usize)
                        + self.player_x as usize;
                    if offset < active_len {
                        self.raw_video_buffer[vo + offset] = bgr555(255, 0, 0);
                    }
                    // Present inside the render gate: the swap invariant requires a
                    // fully redrawn back buffer (skipped ticks would flicker 2 frames).
                    self.present_frame();
                }
            } else {
                if is_render_tick {
                    let animated_blue = (255 - (self.ticks % 256)) as u8;
                    let active_len = self.width as usize * self.height as usize;
                    let vo = self.video_offset;
                    self.raw_video_buffer[vo..vo + active_len].fill(bgr555(0, 0, 255));
                    if active_len > 0 {
                        self.raw_video_buffer[vo] = bgr555(0, 0, animated_blue);
                    }
                    self.present_frame();
                }
            }
            let end = self.audio_offset + placeholder_samples * 2;
            self.raw_audio_buffer[self.audio_offset..end].fill(0);
            return;
        }

        // ponytail: the legacy per-frame "player_x/y" mock movement that lived here was dead
        // for real ROMs (nothing renders it) and has been removed. player_x/y now carry only
        // ROM-load defaults + savestate values, which is all the FFI getters/tests rely on.
        if self.console_type == crate::ffi::ConsoleType::Gbc && self.rom_loaded {
            /// Computes a VBlank-aligned `[render_start, render_end)` cycle window within
            /// `cycle_budget` for GBC fast-forward (`speed >= 2.0`), matching the NDS
            /// approach so accumulated CPU overshoot never shifts rendering past `LY = 0`
            /// or drops the VBlank `present_frame()` edge.
            #[inline]
            fn gbc_render_window(
                speed: f32,
                base_cycles: u32,
                cycle_budget: u32,
                ly: u8,
                cycle_accumulator: u32,
                double_speed: bool,
            ) -> (u32, u32) {
                if speed < 2.0 || base_cycles == 0 {
                    return (0, cycle_budget);
                }
                let line_len = if double_speed { 912u32 } else { 456u32 };
                let vblank_phase = 144u32 * line_len;
                let phase = (u32::from(ly)
                    .saturating_mul(line_len)
                    .saturating_add(cycle_accumulator))
                    % base_cycles;
                let first_vblank = (vblank_phase + base_cycles - phase) % base_cycles;
                if cycle_budget < first_vblank.saturating_add(base_cycles) {
                    return (0, cycle_budget);
                }
                let last_vblank =
                    first_vblank + (cycle_budget - first_vblank) / base_cycles * base_cycles;
                (last_vblank - base_cycles, last_vblank)
            }

            #[inline]
            fn gbc_apu_chunk(double_speed: bool, speed: f32) -> u32 {
                // Batch APU ticks up to ~1 output sample (96/192 cycles at 1x, scaled by
                // speed during fast-forward and capped at the frame sequencer period) to cut
                // resampler overhead without drifting past the frame sequencer rate or missing
                // NR50/51/52 edits.
                let base_apu_chunk = if double_speed { 192u32 } else { 96u32 };
                let frame_seq_rate = if double_speed { 16384u32 } else { 8192u32 };
                if speed > 1.0 {
                    (base_apu_chunk as f32 * speed)
                        .round()
                        .clamp(base_apu_chunk as f32, frame_seq_rate as f32) as u32
                } else {
                    base_apu_chunk
                }
            }

            self.gbc_mmu.buttons = self.buttons;
            self.gbc_mmu.apu.resampler.sample_count = 0;

            let mut cycles_run = 0u32;
            let mut instructions_run = 0u32;
            let mut apu_pending = 0u32;
            let mut rtc_cycles_pending = 0u64;
            let mut last_apu_io = [
                self.gbc_mmu.io[0x24],
                self.gbc_mmu.io[0x25],
                self.gbc_mmu.io[0x26],
            ];

            // Buffers are borrowed per call (not hoisted): present_frame() swaps the
            // back/front buffers and their offsets, so any pre-borrowed slice would go stale.
            let audio_off = self.audio_offset;
            let video_len = 160 * 144;
            let mut double_speed = self.gbc_cpu.double_speed;
            let mut gbc_base_cycles = base_cycles;
            let mut gbc_cycle_budget = cycle_budget;
            let mut apu_chunk = gbc_apu_chunk(double_speed, self.speed);
            let mut rendered_this_tick = false;
            let (mut render_start, mut render_end) = gbc_render_window(
                self.speed,
                gbc_base_cycles,
                gbc_cycle_budget,
                self.gbc_mmu.io[0x44],
                self.gbc_ppu.cycle_accumulator,
                double_speed,
            );

            while cycles_run < gbc_cycle_budget {
                if instructions_run >= gbc_cycle_budget {
                    break;
                }

                let prev_cycles = cycles_run;
                let elapsed = self.gbc_cpu.step(&mut self.gbc_mmu);
                cycles_run += elapsed;
                instructions_run += 1;
                apu_pending += elapsed;
                rtc_cycles_pending += u64::from(elapsed);

                // Detect mid-tick CGB KEY1 + STOP speed transitions so PPU, APU, RTC,
                // render alignment, and remaining budget follow the new clock rate.
                if self.gbc_cpu.double_speed != double_speed {
                    let old_double_speed = double_speed;
                    self.gbc_mmu.apu.tick(
                        apu_pending,
                        &mut self.gbc_mmu.io,
                        &mut self.raw_audio_buffer,
                        audio_off,
                        old_double_speed,
                        self.speed,
                    );
                    apu_pending = 0;
                    last_apu_io = [
                        self.gbc_mmu.io[0x24],
                        self.gbc_mmu.io[0x25],
                        self.gbc_mmu.io[0x26],
                    ];
                    self.gbc_mmu
                        .mbc
                        .rtc
                        .tick_cycles(rtc_cycles_pending, old_double_speed);
                    rtc_cycles_pending = 0;

                    double_speed = self.gbc_cpu.double_speed;
                    gbc_base_cycles = if double_speed { 140_448 } else { 70_224 };
                    apu_chunk = gbc_apu_chunk(double_speed, self.speed);
                    let remaining_old = gbc_cycle_budget.saturating_sub(cycles_run);
                    let remaining_new = if old_double_speed && !double_speed {
                        remaining_old / 2
                    } else {
                        remaining_old.saturating_mul(2)
                    };
                    gbc_cycle_budget = cycles_run.saturating_add(remaining_new);
                    if self.speed >= 2.0 && !rendered_this_tick {
                        let (rs, re) = gbc_render_window(
                            self.speed,
                            gbc_base_cycles,
                            remaining_new,
                            self.gbc_mmu.io[0x44],
                            self.gbc_ppu.cycle_accumulator,
                            double_speed,
                        );
                        render_start = cycles_run.saturating_add(rs);
                        render_end = cycles_run.saturating_add(re);
                    }
                }

                let render_pixels = is_render_tick
                    && (self.speed < 2.0
                        || (!rendered_this_tick
                            && prev_cycles >= render_start
                            && prev_cycles < render_end));

                let vo = self.video_offset;
                self.gbc_ppu.tick(
                    elapsed,
                    &mut self.gbc_mmu,
                    &mut self.raw_video_buffer[vo..vo + video_len],
                    render_pixels,
                    double_speed,
                );

                let cur_apu_io = [
                    self.gbc_mmu.io[0x24],
                    self.gbc_mmu.io[0x25],
                    self.gbc_mmu.io[0x26],
                ];
                if apu_pending >= apu_chunk || cur_apu_io != last_apu_io {
                    self.gbc_mmu.apu.tick(
                        apu_pending,
                        &mut self.gbc_mmu.io,
                        &mut self.raw_audio_buffer,
                        audio_off,
                        double_speed,
                        self.speed,
                    );
                    apu_pending = 0;
                    last_apu_io = [
                        self.gbc_mmu.io[0x24],
                        self.gbc_mmu.io[0x25],
                        self.gbc_mmu.io[0x26],
                    ];
                }

                if self.gbc_ppu.frame_completed {
                    self.gbc_ppu.frame_completed = false;
                    if render_pixels {
                        self.present_frame();
                        if self.speed >= 2.0 {
                            rendered_this_tick = true;
                        }
                    }
                }
            }

            if apu_pending > 0 {
                self.gbc_mmu.apu.tick(
                    apu_pending,
                    &mut self.gbc_mmu.io,
                    &mut self.raw_audio_buffer,
                    audio_off,
                    double_speed,
                    self.speed,
                );
            }
            // RTC ticks at 1-second resolution (4.19 MHz), so batching per speed epoch is exact.
            if rtc_cycles_pending > 0 {
                self.gbc_mmu
                    .mbc
                    .rtc
                    .tick_cycles(rtc_cycles_pending, double_speed);
            }

            self.cpu_cycles = self.cpu_cycles.wrapping_add(cycles_run as u64);
        } else if self.console_type == crate::ffi::ConsoleType::Gba && self.rom_loaded {
            self.gba_mmu.apu.resampler.sample_count = 0;
            let mut cycles_run = 0u32;

            // Buffers are borrowed per flush (not hoisted): present_frame() swaps the
            // back/front buffers and their offsets, so any pre-borrowed slice would go stale.
            let audio_off = self.audio_offset;
            let video_len = 240 * 160;
            let is_fast_forward = self.speed >= 2.0;
            // During fast-forward (>= 2x), emit one clean 1.0x-rate audio frame on the
            // final video frame instead of aliasing/mixing all skipped intermediate frames.
            let apu_speed = if is_fast_forward { 1.0 } else { self.speed };
            let audio_start = if is_fast_forward {
                cycle_budget.saturating_sub(base_cycles)
            } else {
                0
            };

            let mut keyinput = 0x03FFu16;
            if self.buttons.a {
                keyinput &= !0x0001;
            }
            if self.buttons.b {
                keyinput &= !0x0002;
            }
            if self.buttons.select {
                keyinput &= !0x0004;
            }
            if self.buttons.start {
                keyinput &= !0x0008;
            }
            if self.buttons.right {
                keyinput &= !0x0010;
            }
            if self.buttons.left {
                keyinput &= !0x0020;
            }
            if self.buttons.up {
                keyinput &= !0x0040;
            }
            if self.buttons.down {
                keyinput &= !0x0080;
            }
            if self.buttons.r {
                keyinput &= !0x0100;
            }
            if self.buttons.l {
                keyinput &= !0x0200;
            }

            self.gba_mmu.write_halfword_safe(0x04000130, keyinput);

            // Batching scheduler: accumulate CPU cycles inside `GbaCpu::run_slice` until
            // the next observable event (PPU boundary, timer overflow, APU event when mixing
            // is active) or an IO register write (`io_dirty`), then flush peripherals.
            let mut is_final_frame = in_final_frames(cycles_run, base_cycles, cycle_budget, 1);
            self.gba_mmu
                .apu
                .set_skip_audio_mix(is_fast_forward && !is_final_frame);
            let mut until_event = self.gba_mmu.cycles_to_next_event(&self.gba_ppu, apu_speed);
            if is_fast_forward && !is_final_frame {
                let to_audio = audio_start.saturating_sub(cycles_run);
                if to_audio > 0 {
                    until_event = until_event.min(to_audio);
                }
            }

            while cycles_run < cycle_budget {
                let budget_rem = cycle_budget - cycles_run;
                if self.gba_cpu.halted {
                    // Jump straight to the next event while halted: IF bits only change
                    // at event boundaries, so this wakes the CPU with the same
                    // granularity as ticking cycle-by-cycle.
                    let chunk = budget_rem.min(until_event).max(1);
                    let render_pixels = is_render_tick && is_final_frame;
                    let batch = self.gba_mmu.pending_cycles + chunk;
                    self.gba_mmu.pending_cycles = 0;
                    let vo = self.video_offset;
                    self.gba_mmu.tick_system_components(
                        batch,
                        &mut self.raw_video_buffer[vo..vo + video_len],
                        &mut self.raw_audio_buffer,
                        audio_off,
                        apu_speed,
                        &mut self.gba_ppu,
                        render_pixels,
                    );
                    self.gba_mmu.io_dirty = false;
                    if self.gba_ppu.frame_completed {
                        self.gba_ppu.frame_completed = false;
                        if render_pixels {
                            self.present_frame();
                        }
                    }
                    cycles_run += chunk;
                    let halt_step = self.gba_cpu.run_slice(&mut self.gba_mmu, 1);
                    cycles_run += halt_step;
                    self.gba_mmu.pending_cycles += halt_step;
                    is_final_frame = in_final_frames(cycles_run, base_cycles, cycle_budget, 1);
                    self.gba_mmu
                        .apu
                        .set_skip_audio_mix(is_fast_forward && !is_final_frame);
                    until_event = self.gba_mmu.cycles_to_next_event(&self.gba_ppu, apu_speed);
                    if is_fast_forward && !is_final_frame {
                        let to_audio = audio_start.saturating_sub(cycles_run);
                        if to_audio > 0 {
                            until_event = until_event.min(to_audio);
                        }
                    }
                    continue;
                }

                let slice_budget = until_event
                    .saturating_sub(self.gba_mmu.pending_cycles)
                    .min(budget_rem)
                    .max(1);
                let elapsed = self.gba_cpu.run_slice(&mut self.gba_mmu, slice_budget);
                if elapsed == 0 {
                    break;
                }
                cycles_run += elapsed;
                self.gba_mmu.pending_cycles += elapsed;

                if self.gba_mmu.pending_cycles >= until_event || self.gba_mmu.io_dirty {
                    let render_pixels = is_render_tick && is_final_frame;
                    let pending = self.gba_mmu.pending_cycles;
                    self.gba_mmu.pending_cycles = 0;
                    let vo = self.video_offset;
                    self.gba_mmu.tick_system_components(
                        pending,
                        &mut self.raw_video_buffer[vo..vo + video_len],
                        &mut self.raw_audio_buffer,
                        audio_off,
                        apu_speed,
                        &mut self.gba_ppu,
                        render_pixels,
                    );
                    // Clear AFTER the flush: IO writes made during the flush itself
                    // (PPU DISPSTAT updates, DMA transfers into IO) need no re-flush.
                    self.gba_mmu.io_dirty = false;
                    // Present only on the VBlank edge (see GBC path) to avoid tearing.
                    if self.gba_ppu.frame_completed {
                        self.gba_ppu.frame_completed = false;
                        if render_pixels {
                            self.present_frame();
                        }
                    }
                    is_final_frame = in_final_frames(cycles_run, base_cycles, cycle_budget, 1);
                    self.gba_mmu
                        .apu
                        .set_skip_audio_mix(is_fast_forward && !is_final_frame);
                    until_event = self.gba_mmu.cycles_to_next_event(&self.gba_ppu, apu_speed);
                    if is_fast_forward && !is_final_frame {
                        let to_audio = audio_start.saturating_sub(cycles_run);
                        if to_audio > 0 {
                            until_event = until_event.min(to_audio);
                        }
                    }
                }
            }

            // Always restore normal audio mixing before draining leftover debt and returning.
            self.gba_mmu.apu.set_skip_audio_mix(false);
            if self.gba_mmu.pending_cycles > 0 {
                let pending = self.gba_mmu.pending_cycles;
                self.gba_mmu.pending_cycles = 0;
                let vo = self.video_offset;
                self.gba_mmu.tick_system_components(
                    pending,
                    &mut self.raw_video_buffer[vo..vo + video_len],
                    &mut self.raw_audio_buffer,
                    audio_off,
                    apu_speed,
                    &mut self.gba_ppu,
                    is_render_tick,
                );
                self.gba_mmu.io_dirty = false;
                if self.gba_ppu.frame_completed {
                    self.gba_ppu.frame_completed = false;
                    if is_render_tick {
                        self.present_frame();
                    }
                }
            }

            self.cpu_cycles = self.cpu_cycles.wrapping_add(cycles_run as u64);
        } else if self.console_type == crate::ffi::ConsoleType::Nds && self.rom_loaded {
            let base_cycles: u32 = 560190;
            let cycle_budget = Self::cycle_budget(base_cycles, self.speed);

            self.poll_nds_touch_penirq();
            // Real APU output this tick: the resampler fills the buffer and
            // get_audio_buffer() reports its sample_count (same contract as GBA).
            self.nds_mmu.apu.resampler.sample_count = 0;
            let audio_off = self.audio_offset;
            let mut bus_cycles_run = 0;

            // Select a whole frame ending at the last VBlank inside this tick.
            // A budget-relative final frame can begin mid-scanout after a load
            // or fractional speed, or omit line zero when a CPU slice straddles it.
            let is_ff = self.speed >= 2.0;
            let (render_start, render_end) = if is_ff {
                let vcount = u16::from_le_bytes([self.nds_mmu.arm9_io[6], self.nds_mmu.arm9_io[7]]);
                let phase = (u32::from(vcount) * 2130
                    + self.nds_ppu.cycle_accumulator % base_cycles) % base_cycles;
                let first_vblank = (2130 * 192 + base_cycles - phase) % base_cycles;
                let last_vblank = first_vblank
                    + (cycle_budget - first_vblank) / base_cycles * base_cycles;
                (last_vblank - base_cycles, last_vblank)
            } else {
                // Below 2x a tick need not contain a complete frame. Keep drawing
                // across ticks so the next VBlank never publishes a partial image.
                (0, cycle_budget)
            };
            self.nds_mmu.gx_raster_enabled = self.speed <= 1.0 && is_render_tick;

            let (base_slice, slice_overridden) = nds_interleave_cycles();
            while bus_cycles_run < cycle_budget {
                // CPU runners return native clocks: ARM9 runs at twice the
                // 33.513982 MHz bus, ARM7 at the bus rate. Credits retain any
                // instruction/block overshoot, including an odd ARM9 half-cycle.
                // IPC yields shorten a run; only time reached by BOTH cores is
                // committed to peripherals, so an early yield cannot lose work.
                // Split at both render boundaries, including the VBlank before
                // line zero. One PPU tick must never mix skipped and visible work.
                let next_boundary = if bus_cycles_run < render_start { render_start }
                    else if bus_cycles_run < render_end { render_end }
                    else { cycle_budget };

                // Skip composition outside the selected frame. VCOUNT, DMA,
                // timers and both display IRQs still advance on every frame.
                let in_render_window = bus_cycles_run >= render_start && bus_cycles_run < render_end;
                let render_pixels = is_render_tick && in_render_window;
                // On skipped fast-forward frames with no HBlank DMA or display IRQs armed,
                // widen slices to 2 scanlines (4260 bus cycles); `NdsPpu::tick` loops per line.
                let d9 = u16::from_le_bytes([self.nds_mmu.arm9_io[4], self.nds_mmu.arm9_io[5]]);
                let d7 = u16::from_le_bytes([self.nds_mmu.arm7_io[4], self.nds_mmu.arm7_io[5]]);
                let max_slice = if !slice_overridden
                    && !in_render_window
                    && self.nds_mmu.hblank_dma_mask == 0
                    && ((d9 | d7) & 0x38) == 0
                {
                    4260
                } else {
                    base_slice
                };
                let slice_bus = max_slice.min(next_boundary - bus_cycles_run);
                let slice_9 = (slice_bus * 2).saturating_sub(self.nds_arm9_ahead);
                // Keep audio/video parity across `tick_with_video(false)` vs `tick()`:
                // gate APU fast-forward skipping on `in_render_window`, not `is_render_tick`.
                let skip_apu_now = is_ff && !in_render_window;
                if skip_apu_now != self.nds_mmu.apu_skip_mix {
                    let prev_speed = if is_ff { 1.0 } else { self.speed };
                    self.nds_mmu.flush_apu(&mut self.raw_audio_buffer, audio_off, prev_speed);
                    self.nds_mmu.apu_skip_mix = skip_apu_now;
                }
                let apu_speed = if is_ff { 1.0 } else { self.speed };
                // Keep every swap's immutable inputs during fast-forward. The
                // PPU resolves the published job only when composing pixels,
                // including games that submit geometry less than once a frame.

                // Clock reads are OFF unless a probe asks for them. This is the
                // innermost loop of the whole emulator — ~8750 iterations per
                // frame at a 64-cycle slice — and an unconditional
                // `Instant::now()` pair here is ~17500 QueryPerformanceCounter
                // calls per frame, paid by every player to serve a measurement
                // nobody is reading. `prof_raster_ns` gets away with the same
                // pattern because it samples once per swap; this one does not.
                let prof_t0 = self.nds_mmu.prof_cpu_on.then(std::time::Instant::now);
                let run_9 = self.nds_arm9.run(&mut self.nds_mmu, slice_9);
                self.nds_arm9_ahead += run_9;
                // The ARM9's share, taken before the ARM7 runs. One extra clock
                // read per slice, and only while the gate is on.
                if let Some(t0) = prof_t0 {
                    self.nds_mmu.prof_cpu9_ns =
                        self.nds_mmu.prof_cpu9_ns.wrapping_add(t0.elapsed().as_nanos() as u64);
                }

                // Give ARM7 only the bus time ARM9 actually reached. Subtract
                // its own credit so a multi-cycle instruction is never charged
                // again, and retain unspent time when ARM7 itself yields.
                let slice_7 = slice_bus.min(self.nds_arm9_ahead / 2)
                    .saturating_sub(self.nds_arm7_ahead);
                let run_7 = self.nds_arm7.run(&mut self.nds_mmu, slice_7);
                self.nds_arm7_ahead += run_7;
                if let Some(t0) = prof_t0 {
                    let prof_cpu = t0.elapsed().as_nanos() as u64;
                    self.nds_mmu.prof_cpu_ns = self.nds_mmu.prof_cpu_ns.wrapping_add(prof_cpu);
                }
                self.nds_mmu.arm7_cycles_run =
                    self.nds_mmu.arm7_cycles_run.wrapping_add(u64::from(run_7));

                let bus_elapsed = slice_bus.min(self.nds_arm9_ahead / 2)
                    .min(self.nds_arm7_ahead);
                self.nds_arm9_ahead -= bus_elapsed * 2;
                self.nds_arm7_ahead -= bus_elapsed;
                bus_cycles_run += bus_elapsed;
                if bus_elapsed == 0 {
                    continue; // An odd ARM9 clock has not completed one bus cycle yet.
                }

                // Timers, audio and PPU keep their original bus clock regardless
                // of CPU speed or instruction overshoot. One frame is 560190 cycles.
                if self.nds_mmu.has_active_timers() {
                    self.nds_mmu.tick_nds_timers(bus_elapsed);
                }
                if self.nds_mmu.apu_skip_mix {
                    self.nds_mmu.add_apu_pending(bus_elapsed);
                } else {
                    self.nds_mmu
                        .tick_apu(bus_elapsed, &mut self.raw_audio_buffer, audio_off, apu_speed);
                }

                let vo = self.video_offset;
                let video_slice = &mut self.raw_video_buffer[vo..vo + 256 * 384];
                self.nds_ppu.tick(
                    bus_elapsed,
                    &mut self.nds_mmu,
                    video_slice,
                    render_pixels,
                );

                if self.nds_ppu.frame_completed {
                    self.nds_ppu.frame_completed = false;
                    let discard = std::mem::take(&mut self.nds_discard_next_frame);
                    // Present only the frame that was actually composited;
                    // presenting a skipped one would publish the previous frame's
                    // pixels a second time.
                    if render_pixels && !discard {
                        self.present_frame();
                    }
                }
            }

            // Close the APU's deferral before `get_audio_buffer` is allowed to
            // see this tick's samples: `tick_apu` holds cycles until the mix can
            // change, so without this the tail of every frame would be missing.
            let flush_speed = if is_ff { 1.0 } else { self.speed };
            self.nds_mmu
                .flush_apu(&mut self.raw_audio_buffer, audio_off, flush_speed);
            self.nds_mmu.apu_skip_mix = false;

            self.cpu_cycles = self.cpu_cycles.wrapping_add(bus_cycles_run as u64);
        } else {
            // Fallback mock logic for GBA mode or GBC mode without ROM loaded
            self.cpu_cycles = self.cpu_cycles.wrapping_add(cycle_budget as u64);

            if is_render_tick {
                let bg = bgr555(
                    ((self.ticks * 2) % 256) as u8,
                    ((self.ticks * 3) % 256) as u8,
                    ((self.ticks * 5) % 256) as u8,
                );
                let active_len = self.width as usize * self.height as usize;
                let vo = self.video_offset;
                self.raw_video_buffer[vo..vo + active_len].fill(bg);

                let offset =
                    (self.player_y as usize * self.width as usize) + self.player_x as usize;
                if offset < active_len {
                    self.raw_video_buffer[vo + offset] = bgr555(255, 0, 0);
                }
                // Present inside the render gate (see splash path): swap needs a
                // fully redrawn back buffer.
                self.present_frame();
            }

            // Audio generation: simple beep while A is held (mock placeholder, no-ROM only)
            let is_jumping = self.buttons.a;
            if is_jumping {
                let frequency = 440.0;
                let amplitude = 10000.0;
                // Follow the host rate, or the phase steps at every tick boundary
                // on a device that is not 44.1 kHz and the "beep" buzzes.
                let sample_rate = f64::from(self.output_hz);
                for i in 0..placeholder_samples {
                    let t = (self.ticks as f64 * placeholder_samples as f64 + i as f64) / sample_rate;
                    let val =
                        (amplitude * (2.0 * std::f64::consts::PI * frequency * t).sin()) as i32;
                    let clamped = val.clamp(-32768, 32767) as i16;
                    self.raw_audio_buffer[self.audio_offset + i * 2] = clamped;
                    self.raw_audio_buffer[self.audio_offset + i * 2 + 1] = clamped;
                }
            } else {
                let end = self.audio_offset + placeholder_samples * 2;
                self.raw_audio_buffer[self.audio_offset..end].fill(0);
            }
        }
    }

    pub fn inject_input(&mut self, buttons: ButtonState) {
        if let Some(engine)=&mut self.n64 {
            let input=crate::n64::input_from_buttons(buttons);
            engine.set_input(0,input.buttons,input.stick_x,input.stick_y,true);
        }
        self.buttons = buttons;
    }

    /// Active framebuffer length in u16 elements (BGR555 pixels) for the current console.
    fn active_video_len(&self) -> usize {
        match self.console_type {
            crate::ffi::ConsoleType::Nds => 256 * 384,
            crate::ffi::ConsoleType::Gba => 240 * 160,
            _ => 160 * 144,
        }
    }

    /// Publishes the completed back frame by swapping back/front buffers and their
    /// alignment offsets (O(1); replaces the previous full-frame memcpy).
    /// Invariant: only call on a tick that fully re-rendered the back buffer —
    /// after the swap the new back buffer holds a two-presents-old image.
    /// Sample the current input state into the NDS MMU: buttons for KEYINPUT/
    /// EXTKEYIN and the stylus for the SPI touchscreen controller. Pen-down
    /// reaches the game through EXTKEYIN bit 6 + TSC conversions, which the
    /// ARM7 driver POLLS every frame (measured: X/Y conversions run exactly
    /// while pressed) — the NDS has no pen IRQ line in IF; the former bit-22
    /// latch here was the "screens unfolding" (hinge) IRQ and risked a fake
    /// lid-open wake during sleep, so it was removed.
    ///
    /// Public so out-of-crate tests can exercise this one step without booting a
    /// cartridge; `tick` calls it once per emulated frame.
    pub fn poll_nds_touch_penirq(&mut self) {
        self.nds_mmu.buttons = self.buttons;
        self.nds_mmu.spi.tsc.touch_x = self.buttons.nds_touch_x;
        self.nds_mmu.spi.tsc.touch_y = self.buttons.nds_touch_y;
        self.nds_mmu.spi.tsc.touch_pressed = self.buttons.nds_touch_pressed;
    }

    fn present_frame(&mut self) {
        std::mem::swap(&mut self.raw_video_buffer, &mut self.front_video_buffer);
        std::mem::swap(&mut self.video_offset, &mut self.front_offset);
    }

    /// Returns the last presented frame as BGR555 (XBGR1555) pixels.
    /// The slice is invalidated by the next `tick()` (buffers may swap);
    /// callers must not hold it across ticks.
    pub fn get_video_buffer(&self) -> &[u16] {
        if self.n64.is_some() { return &[]; }
        let len = self.active_video_len();
        &self.front_video_buffer[self.front_offset..self.front_offset + len]
    }

    /// Nominal stereo frames per tick at the current output rate — one tick is
    /// one emulated frame, counted at a round 60 Hz.
    ///
    /// Both uses want the nominal figure rather than an exact one: sizing
    /// `raw_audio_buffer` (which then adds 4x headroom) and the length of the
    /// placeholder/silence blocks, which `get_audio_buffer` reports verbatim
    /// outside gameplay. Real gameplay blocks are sized by the resampler's
    /// `sample_count` instead, and those follow each console's true refresh —
    /// the NDS lands ~0.29% above this figure at 59.8261 Hz (see
    /// `nds::apu::NDS_CYCLES_PER_SEC`).
    ///
    /// Speed-independent: `cycles_per_sample` scales with `speed` exactly as
    /// the cycle budget does.
    fn audio_frames_per_tick(&self) -> usize {
        (self.output_hz as usize / 60).max(1)
    }

    /// Push `output_hz` back into every console's resampler.
    ///
    /// The rate belongs to the *host device*, but the resamplers live inside
    /// the per-console APUs, and those are reconstructed wholesale by
    /// `reset` / `reset_on_rom_load` / `load_rom*` (`GbaApu::new()`,
    /// `GbaMmu::new()`, `gbc::Mmu::new()`) — each handing back a
    /// `BoxResampler::new()` pinned to [`DEFAULT_OUTPUT_HZ`]. Re-applying here
    /// is what keeps "every resampler runs at `self.output_hz`" an invariant
    /// instead of something each construction site has to remember.
    ///
    /// Without it the core silently reverted to 44.1 kHz on an in-app ROM load
    /// or an in-game RESET (the frontend sets the rate once, at device open)
    /// while the device kept running at its own: 735 stereo frames produced
    /// per tick against 800 consumed on a 48 kHz endpoint — the exact deficit
    /// [`BoxResampler::snap`] documents as audible stutter, plus the ~8.8%
    /// pitch/tempo error that comes with playing 44.1 kHz samples at 48 kHz.
    ///
    /// [`DEFAULT_OUTPUT_HZ`]: crate::resampler::DEFAULT_OUTPUT_HZ
    /// [`BoxResampler::snap`]: crate::resampler::BoxResampler
    fn sync_audio_rate(&mut self) {
        self.gbc_mmu.apu.resampler.set_output_rate(self.output_hz);
        self.gba_mmu.apu.resampler.set_output_rate(self.output_hz);
        self.nds_mmu.apu.resampler.set_output_rate(self.output_hz);
    }

    /// Adopt the host audio device's real sample rate.
    ///
    /// Every console's `cycles_per_sample` divides its bus clock by the
    /// resampler's output rate, so setting it here retargets the whole pipeline.
    /// The frontend must call this with the rate the device actually runs at:
    /// left at 44100 against a 48 kHz endpoint, SDL inserts its own resampler on
    /// every queued block, which is a stage this emulator can neither measure
    /// nor control.
    pub fn set_audio_sample_rate(&mut self, hz: u32) {
        let hz = hz.clamp(8_000, 384_000);
        self.output_hz = hz;
        self.sync_audio_rate();
        // Four ticks of headroom, matching the ~3.7 ticks the fixed 44.1 kHz
        // buffer used to carry. Without this a high-rate device would silently
        // truncate in `BoxResampler::tick`.
        let want = self.audio_frames_per_tick() * 4 * 2 + self.audio_offset;
        if self.raw_audio_buffer.len() < want {
            let (buf, off) = allocate_aligned::<i16>(want, 16);
            self.raw_audio_buffer = buf;
            self.audio_offset = off;
        }
    }

    /// Walk the entire NDS machine for a binary snapshot, in both directions
    /// (see [`crate::snapshot`]).
    ///
    /// Not carried, each for a reason:
    /// * `speed`, `is_playing`, `frame_skip` — frontend-owned session settings.
    ///   Restoring a state must not silently change the speed the player set.
    /// * `width`/`height`, `console_type`, `rom_path` — fixed by the cartridge
    ///   already loaded, and the snapshot header refuses a foreign one.
    /// * the audio buffer and the *back* video buffer — regenerated by the next
    ///   `tick`. The visible front buffer *is* carried, so the restored frame
    ///   appears immediately instead of showing the pre-load image for a frame.
    pub(crate) fn apply_nds_restored_credits(
        &mut self,
        arm9_ahead: u32,
        arm7_ahead: u32,
        discard_next_frame: bool,
    ) {
        self.nds_arm9_ahead = arm9_ahead;
        self.nds_arm7_ahead = arm7_ahead;
        self.nds_discard_next_frame = discard_next_frame;
    }

    pub(crate) fn snap_nds(&mut self, v: &mut dyn crate::snapshot::Visitor) {
        let vo = self.front_offset;
        snap_nds_parts(
            v,
            &mut self.nds_arm9,
            &mut self.nds_arm7,
            &mut self.nds_mmu,
            &mut self.nds_ppu,
            &mut self.ticks,
            &mut self.cpu_cycles,
            &mut self.rendered_frames,
            &mut self.state,
            &mut self.front_video_buffer[vo..vo + 256 * 384],
            &mut self.nds_arm9_ahead,
            &mut self.nds_arm7_ahead,
            &mut self.nds_discard_next_frame,
            self.speed,
        );
    }

    pub fn get_audio_buffer(&self) -> &[i16] {
        if self.n64.is_some() { return if self.is_playing { &self.n64_audio } else { &[] }; }
        // Paused: emit NOTHING rather than a stale block. tick() does not run while
        // paused, so a non-empty return would hand the frontend the same ~16.7 ms of
        // old samples every loop iteration — re-queued forever, it plays as a
        // perfectly periodic "robotic" loop (reachable via the --pause CLI path).
        if !self.is_playing {
            return &[];
        }
        let sample_count = if self.rom_loaded && self.state == EmulatorState::Gameplay && self.is_playing {
            match self.console_type {
                crate::ffi::ConsoleType::Gba => self.gba_mmu.apu.resampler.sample_count,
                crate::ffi::ConsoleType::Nds => self.nds_mmu.apu.resampler.sample_count,
                _ => self.gbc_mmu.apu.resampler.sample_count,
            }
        } else {
            self.audio_frames_per_tick()
        };
        let max_samples = (self.raw_audio_buffer.len() - self.audio_offset) / 2;
        let clamped = std::cmp::min(sample_count, max_samples);
        &self.raw_audio_buffer[self.audio_offset..self.audio_offset + clamped * 2]
    }

    pub fn get_ticks(&self) -> u32 {
        self.ticks
    }

    pub fn is_playing(&self) -> bool {
        self.is_playing
    }

    pub fn get_state_string(&self) -> String {
        match self.state {
            EmulatorState::Splash => "splash".to_string(),
            EmulatorState::Gameplay => "gameplay".to_string(),
        }
    }

    pub fn get_player_x(&self) -> u8 {
        self.player_x
    }

    pub fn get_player_y(&self) -> u8 {
        self.player_y
    }

    pub fn get_button_state(&self) -> ButtonState {
        self.buttons
    }

    pub fn get_console_type(&self) -> crate::ffi::ConsoleType {
        self.console_type
    }

    pub fn get_width(&self) -> u32 {
        self.width
    }

    pub fn get_height(&self) -> u32 {
        self.height
    }

    pub fn get_speed(&self) -> f32 {
        self.speed
    }

    pub fn get_frame_skip(&self) -> u32 {
        self.frame_skip
    }

    pub fn get_cpu_cycles(&self) -> u64 {
        self.cpu_cycles
    }

    pub fn get_rendered_frames(&self) -> u32 {
        self.rendered_frames
    }

    /// Global speed bounds; `max_speed` further limits the active console.
    ///
    /// Bounded at BOTH ends because `speed` scales every console's
    /// `cycles_per_sample`, and `BoxResampler::tick` emits one output sample
    /// per `cycles_per_sample` cycles: as that quantity approaches zero the
    /// loop emits unboundedly many samples for a single slice. The smallest
    /// value that still leaves a non-zero cycle budget (~3.6e-6 on the GBA)
    /// asks for millions of samples per emulated cycle and wedges `tick`.
    /// These resource bounds also constrain CLI and interactive commands.
    /// N64's separate 1x ceiling applies to every entry point, including the UI.
    pub const MIN_SPEED: f32 = 0.05;
    pub const MAX_SPEED: f32 = 6.0;

    /// The active console owns its speed ceiling; every host entry point shares it.
    pub fn max_speed(&self) -> f32 {
        if self.console_type == crate::ffi::ConsoleType::N64 { 1.0 } else { Self::MAX_SPEED }
    }

    /// Cycles one `tick()` may emulate for a console whose video frame is
    /// `base_cycles`, at `speed`.
    ///
    /// The ceiling is derived from [`Self::MAX_SPEED`] rather than being a flat
    /// literal, so it **cannot bind on a speed [`Self::set_speed`] accepts**.
    /// The previous flat `5_000_000` did: the NDS frame is 560190 cycles, so it
    /// silently capped that console at 8.93x while the setter advertised — and
    /// accepted — up to 16x. A request the API takes and the run loop then
    /// quietly ignores is the same defect class as the frontend's old
    /// out-of-range `--speed`, and just as invisible.
    ///
    /// It is still a real clamp, not dead code: `speed` is `pub(crate)`, so a
    /// future path that sets it without going through the setter is bounded
    /// here rather than handing the run loop an unbounded budget.
    fn cycle_budget(base_cycles: u32, speed: f32) -> u32 {
        let raw = (base_cycles as f32 * speed) as u32;
        std::cmp::min(raw, (base_cycles as f32 * Self::MAX_SPEED) as u32)
    }

    /// Set the emulation speed multiplier. Out-of-range, zero, negative and
    /// non-finite requests are ignored, leaving the previous speed in place.
    pub fn set_speed(&mut self, speed: f32) {
        if speed.is_finite() && (Self::MIN_SPEED..=self.max_speed()).contains(&speed) {
            if self.console_type == crate::ffi::ConsoleType::Nds && self.rom_loaded {
                if speed >= 2.0 {
                    self.nds_discard_next_frame = false;
                } else if self.speed >= 2.0 {
                    self.nds_discard_next_frame = true;
                }
            }
            self.speed = speed;
        }
    }

    /// Largest accepted frame skip: render at least one frame in ten.
    ///
    /// Bounded because `tick` derives its render gate from
    /// `ticks % (frame_skip + 1)`. `u32::MAX` makes that add overflow — a panic
    /// in debug, and in release a wrap to zero, which is then a remainder by
    /// zero and panics as well. Rust panics abort across the cxx FFI boundary,
    /// so this took the whole process down, and it was reachable: the frontend
    /// holds `frame_skip` as `int` and passes it to a `u32` parameter, so
    /// `--frame-skip -1` arrived here as `u32::MAX`.
    pub const MAX_FRAME_SKIP: u32 = 9;

    /// Set how many frames are skipped between rendered ones. Out-of-range
    /// requests are ignored, leaving the previous value in place — the same
    /// contract as [`Emulator::set_speed`].
    pub fn set_frame_skip(&mut self, frame_skip: u32) {
        if frame_skip <= Self::MAX_FRAME_SKIP {
            self.frame_skip = frame_skip;
        }
    }

    pub fn load_rom(&mut self, rom_data: &[u8]) -> bool {
        if crate::n64::is_header(rom_data) {
            return match self.prepare_n64(rom_data) {
                Ok((engine,hash)) => {
                    if self.flush_battery().is_err() { return false; }
                    self.rom_hash=Some(hash);
                    self.rom_path.clear(); self.base_dir.clear();
                    self.n64=Some(engine); self.console_type=crate::ffi::ConsoleType::N64;
                    self.rom_loaded=true; self.reset_on_rom_load(); true
                }
                Err(_) => false,
            };
        }
        match crate::rom::validate_and_parse_header(rom_data) {
            Ok(console) => {
                let max_size = crate::rom::rom_limit(console);
                if rom_data.len() > max_size {
                    return false;
                }
                // Commit the outgoing cartridge's battery before its chip is
                // replaced below — the periodic flush runs only every 600 ticks,
                // so up to that much play is otherwise lost on a ROM switch.
                if self.flush_battery().is_err() {
                    return false;
                }
                // A ROM loaded from memory has no file to persist beside. Clear
                // the persistence identity so a later flush cannot write this
                // cartridge's save over the PREVIOUS ROM's .sav.
                self.rom_path = std::path::PathBuf::new();
                self.base_dir = std::path::PathBuf::new();
                self.rom_hash = Some(crate::snapshot::content_hash(rom_data));
                self.console_type = console;
                if console == crate::ffi::ConsoleType::Gba {
                    self.width = 240;
                    self.height = 160;
                    self.player_x = 120;
                    self.player_y = 80;
                    self.gba_mmu = crate::gba::mmu::GbaMmu::new(rom_data.to_vec());
                    self.gba_cpu.reset();
                    self.gba_ppu = crate::gba::ppu::GbaPpu::new();
                    self.rom_loaded = true;
                } else if console == crate::ffi::ConsoleType::Nds {
                    self.width = 256;
                    self.height = 384;
                    self.player_x = 128;
                    self.player_y = 192;
                    self.nds_mmu.rom = rom_data.to_vec();
                    // The cartridge still carries a save chip even when the ROM
                    // came from memory: leaving it absent makes AUXSPI read
                    // 0xFF, whose status byte has WIP set, so the game's
                    // wait-busy loop spins until it times out and never issues
                    // the READ that boot needs. It simply has nowhere to
                    // persist to — `rom_path` is cleared above, and
                    // `flush_battery` early-returns on an empty path, so this
                    // cartridge's contents can never reach another ROM's .sav.
                    self.nds_mmu.backup = crate::nds::backup::NdsBackup::new(
                        rom_data
                            .get(0x0C..0x10)
                            .map(crate::nds::backup::backup_kind_for_gamecode)
                            .unwrap_or_default(),
                    );
                    self.rom_loaded = true;
                } else {
                    self.width = 160;
                    self.height = 144;
                    self.player_x = 80;
                    self.player_y = 72;
                    self.gbc_mmu = crate::gbc::mmu::Mmu::new(rom_data.to_vec(), None);
                    self.gbc_cpu.reset();
                    self.gbc_ppu.reset();
                    self.rom_loaded = true;
                }
                self.reset_on_rom_load();
                true
            }
            Err(_) => false,
        }
    }

    fn prepare_n64(&self, data: &[u8]) -> Result<(n64_engine::Engine, u64), String> {
        let normalized = crate::n64::normalize(data)?;
        let hash = crate::snapshot::content_hash(&normalized);
        let engine = n64_engine::Engine::new(normalized, self.output_hz)?;
        Ok((engine, hash))
    }

    fn n64_snapshot_header(&self) -> crate::snapshot::Header {
        crate::snapshot::Header {
            console: 3,
            gamecode: [0; 4],
            rom_len: self.n64.as_ref().map_or(0, |engine| engine.rom_len()),
            rom_hash: self.rom_hash.unwrap_or(0),
        }
    }

    pub(crate) fn save_n64_state(&mut self) -> Result<Vec<u8>, String> {
        use crate::snapshot::Snap;
        let mut host = crate::n64::HostState {
            version: 1,
            ticks: self.ticks,
            rendered_frames: self.rendered_frames,
            frame_credit: self.n64_frame_credit,
        };
        let mut writer = crate::snapshot::Writer::default();
        host.snap(&mut writer);
        let bytes = self
            .n64
            .as_mut()
            .ok_or("Load an N64 ROM first")?
            .save_state()?;
        writer.out.extend_from_slice(&bytes);
        let file = self.n64_snapshot_header().wrap(&writer.out);
        if file.len() as u64 > crate::snapshot::MAX_FILE_BYTES {
            return Err("N64 state exceeds size limit".into());
        }
        Ok(file)
    }

    pub(crate) fn restore_n64_state(&mut self, bytes: &[u8]) -> Result<(), String> {
        use crate::snapshot::{Snap, Visitor};
        let mut host = None;
        // Probe snapshots contain only the reusable machine. Application slots
        // also preserve scheduler counters using the existing binary container.
        let machine = if bytes.starts_with(&crate::snapshot::MAGIC) {
            let payload =
                crate::snapshot::Header::unwrap_payload(bytes, &self.n64_snapshot_header())
                    .map_err(|e| e.to_string())?;
            let mut state = crate::n64::HostState::default();
            let mut reader = crate::snapshot::Reader::new(payload);
            state.snap(&mut reader);
            if let Some(error) = reader.error() {
                return Err(error.into());
            }
            let offset = reader.position();
            host = Some(state);
            &payload[offset..]
        } else if bytes.starts_with(b"N64STATE") {
            bytes
        } else {
            return Err("not an N64 snapshot file".into());
        };
        let engine = self.n64.as_mut().ok_or("Load an N64 ROM first")?;
        engine.load_state(machine)?;
        let (width, height) = engine.dimensions();
        self.width = width;
        self.height = height;
        self.cpu_cycles = engine.cycles();
        self.runtime_error.clear();
        self.n64_audio.clear();
        self.n64_frame_credit = 0.0;
        if let Some(host) = host {
            self.ticks = host.ticks;
            self.rendered_frames = host.rendered_frames;
            self.n64_frame_credit = host.frame_credit;
        }
        Ok(())
    }

    pub fn load_rom_path(&mut self, rom_path: &str, base_dir: &str) -> String {
        let path = Path::new(rom_path);
        let base = Path::new(base_dir);

        let safe_path = match crate::rom::validate_path_safety(path, base) {
            Ok(p) => p,
            Err(e) => return format!("LOAD_ROM_ERROR {}", e),
        };

        if !safe_path.exists() {
            return "LOAD_ROM_ERROR File not found".to_string();
        }

        if safe_path.is_dir() {
            return "LOAD_ROM_ERROR Not a file".to_string();
        }

        let meta = match std::fs::metadata(&safe_path) {
            Ok(m) => m,
            Err(e) => return format!("LOAD_ROM_ERROR {}", e),
        };

        if meta.len() == 0 {
            return "LOAD_ROM_ERROR Empty ROM file".to_string();
        }

        let ext = safe_path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        let max_size = crate::rom::extension_console(&safe_path).map(crate::rom::rom_limit).unwrap_or(32*1024*1024) as u64;
        if meta.len() > max_size {
            if max_size == crate::n64::MAX_ROM_BYTES as u64 {
                return "LOAD_ROM_ERROR File size exceeds 64MB limit".into();
            }
            if ext == "nds" {
                return "LOAD_ROM_ERROR File size exceeds 128MB limit".to_string();
            } else {
                return "LOAD_ROM_ERROR File size exceeds 32MB limit".to_string();
            }
        }

        let data = match std::fs::File::open(&safe_path).and_then(|file| {
            use std::io::Read;
            let mut bytes=Vec::new();
            file.take(max_size+1).read_to_end(&mut bytes)?;
            Ok(bytes)
        }) {
            Ok(d) => d,
            Err(e) => return format!("LOAD_ROM_ERROR {}", e),
        };

        if data.len() as u64 > max_size { return "LOAD_ROM_ERROR ROM grew beyond size limit".into(); }
        if crate::n64::is_header(&data) {
            let (mut engine,hash)=match self.prepare_n64(&data) {
                Ok(engine)=>engine, Err(error)=>return format!("LOAD_ROM_ERROR {error}"),
            };
            if let Err(error)=self.flush_battery() { return format!("LOAD_ROM_ERROR {error}"); }
            // Flush the outgoing cartridge first: reloading the same ROM must
            // read the battery just written, while load errors preserve the machine.
            if let Err(error)=crate::n64::load_battery(&mut engine,&safe_path,base) {
                return format!("LOAD_ROM_ERROR {error}");
            }
            self.rom_hash=Some(hash);
            self.rom_path=safe_path; self.base_dir=base.to_path_buf();
            self.n64=Some(engine); self.console_type=crate::ffi::ConsoleType::N64;
            self.rom_loaded=true; self.reset_on_rom_load();
            return "LOAD_ROM_OK".into();
        }
        match crate::rom::validate_and_parse_header(&data) {
            Ok(console) => {
                if data.len() > crate::rom::rom_limit(console) {
                    return "LOAD_ROM_ERROR File size exceeds console limit".into();
                }
                // Commit the outgoing cartridge's battery while `rom_path` and
                // `console_type` still identify it; both are overwritten next.
                if let Err(error) = self.flush_battery() {
                    return format!("LOAD_ROM_ERROR {error}");
                }
                let hash = crate::snapshot::content_hash(&data);
                // Move `data` into the incoming console MMU (avoids cloning up to 128 MB).
                if console == crate::ffi::ConsoleType::Gba {
                    let mut mmu = crate::gba::mmu::GbaMmu::new(data);
                    if let Err(error) = mmu.flash.load_flash_from_disk(&safe_path, base) {
                        return format!("LOAD_ROM_ERROR {error}");
                    }
                    self.gba_mmu = mmu;
                    self.gba_ppu = crate::gba::ppu::GbaPpu::new();
                    self.width = 240;
                    self.height = 160;
                    self.player_x = 120;
                    self.player_y = 80;
                } else if console == crate::ffi::ConsoleType::Nds {
                    let kind = data
                        .get(0x0C..0x10)
                        .map(crate::nds::backup::backup_kind_for_gamecode)
                        .unwrap_or_default();
                    let mut backup = crate::nds::backup::NdsBackup::new(kind);
                    if let Err(error) = backup.load_from_disk(&safe_path, base) {
                        return format!("LOAD_ROM_ERROR {error}");
                    }
                    self.nds_mmu.backup = backup;
                    self.nds_mmu.rom = data;
                    self.width = 256;
                    self.height = 384;
                    self.player_x = 128;
                    self.player_y = 192;
                } else {
                    let mut mmu = crate::gbc::mmu::Mmu::new(data, None);
                    if let Err(error) = mmu.mbc.load_sram(&safe_path, base) {
                        return format!("LOAD_ROM_ERROR {error}");
                    }
                    self.gbc_mmu = mmu;
                    self.width = 160;
                    self.height = 144;
                    self.player_x = 80;
                    self.player_y = 72;
                }
                self.console_type = console;
                self.rom_path = safe_path;
                self.base_dir = base.to_path_buf();
                self.rom_hash = Some(hash);
                self.rom_loaded = true;
                self.reset_on_rom_load();
                "LOAD_ROM_OK".to_string()
            }
            Err(e) => {
                if e == "GBC header checksum mismatch" {
                    "LOAD_ROM_ERROR GBC header checksum mismatch".to_string()
                } else if e == "GBA header checksum mismatch" {
                    "LOAD_ROM_ERROR GBA header checksum mismatch".to_string()
                } else {
                    format!("LOAD_ROM_ERROR {}", e)
                }
            }
        }
    }
}

/// Shared NDS snapshot traversal used by both [`Emulator::snap_nds`] and
/// `savestate::NdsScratch`, keeping one field list and enabling single-pass
/// validated restores without allocating a full `Emulator` scratch instance.
#[allow(clippy::too_many_arguments)]
pub(crate) fn snap_nds_parts(
    v: &mut dyn crate::snapshot::Visitor,
    arm9: &mut crate::nds::cpu::Arm9Cpu,
    arm7: &mut crate::nds::cpu::Arm7Cpu,
    mmu: &mut crate::nds::mmu::NdsMmu,
    ppu: &mut crate::nds::ppu::NdsPpu,
    ticks: &mut u32,
    cpu_cycles: &mut u64,
    rendered_frames: &mut u32,
    state: &mut EmulatorState,
    front_video: &mut [u16],
    arm9_ahead: &mut u32,
    arm7_ahead: &mut u32,
    discard_next_frame: &mut bool,
    speed: f32,
) {
    use crate::snapshot::Snap;
    arm9.snap(v);
    arm7.snap(v);
    mmu.snap(v);
    ppu.snap(v);
    ticks.snap(v);
    cpu_cycles.snap(v);
    rendered_frames.snap(v);
    crate::snapshot::snap_enum(
        v,
        state,
        |s| match s {
            EmulatorState::Splash => 0,
            EmulatorState::Gameplay => 1,
        },
        |i| match i {
            0 => Some(EmulatorState::Splash),
            1 => Some(EmulatorState::Gameplay),
            _ => None,
        },
    );
    // Chunked little-endian copy cuts 98,304 virtual calls down to 192 with zero unsafe.
    let mut chunk_bytes = [0u8; 1024];
    for pixels in front_video.chunks_mut(512) {
        let byte_len = pixels.len() * 2;
        if !v.loading() {
            for (dst, &px) in chunk_bytes[..byte_len].chunks_exact_mut(2).zip(pixels.iter()) {
                dst.copy_from_slice(&px.to_le_bytes());
            }
        }
        v.visit_raw(&mut chunk_bytes[..byte_len]);
        if v.loading() {
            for (px, src) in pixels.iter_mut().zip(chunk_bytes[..byte_len].chunks_exact(2)) {
                *px = u16::from_le_bytes([src[0], src[1]]);
            }
        }
    }
    if v.version() >= 3 {
        arm9_ahead.snap(v);
        arm7_ahead.snap(v);
        if v.loading() && (*arm9_ahead > 65_536 || *arm7_ahead > 65_536) {
            v.fail("NDS CPU clock credit exceeds scheduler bounds");
        }
    } else if v.loading() {
        *arm9_ahead = 0;
        *arm7_ahead = 0;
    }
    if v.loading() {
        *discard_next_frame = speed < 2.0;
    }
}

#[cfg(test)]
mod speed_scaling_tests {
    #[test]
    fn n64_speed_ceiling_applies_to_setters_and_cartridge_switches() {
        let mut emu = super::Emulator::new();
        emu.set_speed(6.0);
        assert_eq!(emu.get_speed(), 6.0);
        for rejected in [6.1, 16.0] {
            emu.set_speed(rejected);
            assert_eq!(emu.get_speed(), 6.0);
        }
        emu.console_type = crate::ffi::ConsoleType::N64;
        emu.reset_on_rom_load();
        assert_eq!(emu.get_speed(), 1.0);
        for speed in [1.01, 5.0, 6.0, 6.1, 16.0, f32::INFINITY, f32::NAN, 0.0, -1.0] {
            emu.set_speed(speed);
            assert_eq!(emu.get_speed(), 1.0);
        }
        emu.set_speed(0.5);
        assert_eq!(emu.get_speed(), 0.5);
        emu.set_speed(1.0);
        assert_eq!(emu.get_speed(), 1.0);
        for console in [crate::ffi::ConsoleType::Gbc, crate::ffi::ConsoleType::Gba, crate::ffi::ConsoleType::Nds] {
            emu.console_type = console;
            emu.set_speed(6.0);
            assert_eq!(emu.get_speed(), 6.0);
            for rejected in [6.1, 16.0] {
                emu.set_speed(rejected);
                assert_eq!(emu.get_speed(), 6.0);
            }
        }
    }

    fn mock_cgb_rom(code: &[u8]) -> Vec<u8> {
        let mut rom = vec![0u8; 0x8000];
        rom[0x0104..0x0134].copy_from_slice(&crate::rom::GBC_LOGO);
        rom[0x0134..0x013D].copy_from_slice(b"CBGTEST00");
        rom[0x0143] = 0xC0; // CGB-only cartridge
        rom[0x0147] = 0x00; // ROM ONLY
        rom[0x0148] = 0x00; // 32 KiB
        rom[0x0149] = 0x00; // No RAM
        let mut checksum = 0u8;
        for &byte in &rom[0x0134..=0x014C] {
            checksum = checksum.wrapping_sub(byte).wrapping_sub(1);
        }
        rom[0x014D] = checksum;
        rom[0x0100..0x0103].copy_from_slice(&[0xC3, 0x50, 0x01]); // JP 0x0150
        rom[0x0150..0x0150 + code.len()].copy_from_slice(code);
        rom
    }

    #[test]
    fn gbc_6x_vblank_aligned_render_no_stale_top_lines() {
        // Tight loop at 0x0100: JR -2 (18 FE)
        let rom = mock_cgb_rom(&[0x18, 0xFE]);
        let phases: &[(u8, u32)] = &[
            (0, 0),
            (0, 79),
            (0, 81),
            (10, 37),
            (143, 452),
            (144, 0),
            (153, 455),
        ];
        for &(ly, acc) in phases {
            let mut emu = Emulator::new();
            assert!(emu.load_rom(&rom), "synthetic CGB ROM must load");
            emu.play();
            emu.set_speed(6.0);
            // Enable LCD + BG; set CGB BG palette 0 color 0 to pure green (0x03E0).
            emu.gbc_mmu.io[0x40] = 0x91;
            emu.gbc_mmu.bg_palette_ram[0] = 0xE0;
            emu.gbc_mmu.bg_palette_ram[1] = 0x03;
            emu.gbc_mmu.io[0x44] = ly;
            emu.gbc_ppu.cycle_accumulator = acc;
            emu.raw_video_buffer.fill(0x4210);
            emu.front_video_buffer.fill(0x1234);

            emu.tick();
            let frame = emu.get_video_buffer();
            assert_eq!(frame.len(), 160 * 144);
            assert!(
                frame.iter().all(|&p| p == 0x03E0),
                "stale or missed pixels at phase (ly={ly}, acc={acc})"
            );
            assert!(emu.get_cpu_cycles() >= 6 * 70_224);

            // Second consecutive 6.0x tick must also present a full green frame
            // (repainting to pure red 0x001F confirms the present edge fired again).
            emu.gbc_mmu.bg_palette_ram[0] = 0x1F;
            emu.gbc_mmu.bg_palette_ram[1] = 0x00;
            emu.tick();
            assert!(
                emu.get_video_buffer().iter().all(|&p| p == 0x001F),
                "second 6.0x tick missed present_frame at phase (ly={ly}, acc={acc})"
            );
        }
    }

    #[test]
    fn gbc_mid_tick_key1_double_speed_switch() {
        // Burn a small loop first so KEY1 + STOP executes mid-tick, not at cycle 0.
        // 0x0100: LD B, $40 (06 40); DEC B (05); JR NZ, -3 (20 FD);
        //         LD A, $01 (3E 01); LDH ($4D), A (E0 4D); STOP 0 (10 00); JR -2 (18 FE)
        let code = [
            0x06, 0x40, 0x05, 0x20, 0xFD,
            0x3E, 0x01, 0xE0, 0x4D, 0x10, 0x00, 0x18, 0xFE,
        ];
        let rom = mock_cgb_rom(&code);
        let mut emu = Emulator::new();
        assert!(emu.load_rom(&rom), "synthetic CGB ROM must load");
        emu.play();
        emu.set_speed(6.0);
        emu.gbc_mmu.io[0x40] = 0x91;
        emu.gbc_mmu.bg_palette_ram[0] = 0xE0;
        emu.gbc_mmu.bg_palette_ram[1] = 0x03;
        emu.raw_video_buffer.fill(0x4210);
        emu.front_video_buffer.fill(0x1234);

        emu.tick();
        assert!(emu.gbc_cpu.double_speed, "KEY1 + STOP should engage double-speed");
        assert_eq!(emu.gbc_mmu.io[0x4D] & 0x80, 0x80, "KEY1 bit 7 must reflect double-speed");
        // Budget started at 6 * 70_224 = 421_344 normal cycles; after switching early,
        // the remaining cycles are doubled so total cycles must approach 6 * 140_448.
        assert!(
            emu.get_cpu_cycles() > 800_000,
            "remaining tick budget must rescale to double-speed (got {})",
            emu.get_cpu_cycles()
        );
        assert!(
            emu.get_video_buffer().iter().all(|&p| p == 0x03E0),
            "post-switch 6.0x tick must still present a complete frame"
        );
    }
    use super::*;
    use std::path::Path;

    /// The fast-forward render window, which is what makes speed > 1 cheaper per
    /// emulated frame than speed == 1.
    ///
    /// Regression for the NDS arm, which passed `is_render_tick` (the *frame
    /// skip* flag — `true` on essentially every tick) where the GBA and GBC arms
    /// passed this window, and therefore composited all `speed` frames per tick.
    /// Measured on the player's SoulSilver overworld save, `--speed 4`:
    /// 1.20x -> 1.46x achieved.
    #[test]
    fn fast_forward_renders_only_the_final_frames() {
        // One video frame of budget: `speed == 1`. Every renderer draws, at every
        // point in the tick, whatever its lead — this is what keeps normal-speed
        // output bit-identical.
        for lead in 1..=2 {
            for cycles_run in [0, 1, 280_895] {
                assert!(
                    in_final_frames(cycles_run, 280_896, 280_896, lead),
                    "speed 1 must always render (lead {lead}, at {cycles_run})"
                );
            }
        }

        // Four frames of budget: `speed == 4`. The compositor draws only inside
        // the last frame; the 3D rasterizer, whose output is consumed a frame
        // later, draws inside the last two.
        let budget = 4 * 280_896;
        let frame = |n: u32| n * 280_896;
        assert!(!in_final_frames(frame(0), 280_896, budget, 1));
        assert!(!in_final_frames(frame(2) - 1, 280_896, budget, 1));
        assert!(in_final_frames(frame(3), 280_896, budget, 1));
        assert!(!in_final_frames(frame(1), 280_896, budget, 2));
        assert!(in_final_frames(frame(2), 280_896, budget, 2));

        // Exactly one composited frame and two rasterized frames per tick, no
        // matter how finely the loop slices the budget — the NDS run loop
        // advances in 64-cycle slices, not in whole frames.
        let slice = 64;
        let composited = (0..budget / slice)
            .filter(|i| {
                !in_final_frames(i * slice, 280_896, budget, 1)
                    && in_final_frames((i + 1) * slice, 280_896, budget, 1)
            })
            .count();
        assert_eq!(composited, 1, "exactly one composite window opens per tick");

        // Saturating, not wrapping: a lead wider than the whole budget must read
        // as "render", never wrap to "skip" and drop the frame entirely.
        assert!(in_final_frames(0, u32::MAX, u32::MAX, 2));
    }

    /// Regression for the GBA fast-forward bug: the per-tick instruction guard in
    /// `tick()` must scale with `speed`. The old fixed `200_000` cap throttled GBA
    /// throughput to ~1.4x regardless of the requested multiplier, so "modify frame
    /// speed" did nothing for GBA while GB worked. This drives the real ARM core and
    /// checks that 4x actually advances ~4x the CPU cycles of 1x.
    ///
    /// Uses a generated cartridge with an ADD/branch loop, so every checkout
    /// runs the regression without reading a player's ROM or battery save.
    #[test]
    fn gba_speed_scales_cpu_throughput() {
        let mut rom = vec![0u8; 0x100];
        rom[..4].copy_from_slice(&0xEA00_002Eu32.to_le_bytes()); // B 0x080000C0
        rom[4..0xA0].copy_from_slice(&crate::rom::GBA_LOGO);
        rom[0xA0..0xAC].copy_from_slice(b"SPEED TEST  ");
        rom[0xB2] = 0x96;
        rom[0xBD] = rom[0xA0..0xBD]
            .iter()
            .fold(0u8, |sum, byte| sum.wrapping_sub(*byte))
            .wrapping_sub(0x19);
        rom[0xC0..0xC4].copy_from_slice(&0xE280_0001u32.to_le_bytes()); // ADD r0,r0,#1
        rom[0xC4..0xC8].copy_from_slice(&0xEAFF_FFFDu32.to_le_bytes()); // B 0x080000C0

        let mut emu = Emulator::new();
        assert!(emu.load_rom(&rom), "synthetic GBA cartridge must load");
        assert!(
            emu.get_console_type() == crate::ffi::ConsoleType::Gba,
            "expected GBA console type"
        );
        emu.play();

        // The first tick reaches the steady loop past the cartridge header.
        emu.set_speed(1.0);
        emu.tick();
        assert!(emu.gba_cpu.registers.gpr[0] > 0, "the real ARM loop must execute");

        let window = |emu: &mut Emulator, speed: f32| -> u64 {
            emu.set_speed(speed);
            let start = emu.get_cpu_cycles();
            for _ in 0..4 {
                emu.tick();
            }
            emu.get_cpu_cycles() - start
        };

        // Exercise repeated speed changes against the same deterministic loop.
        let mut cycles_1x: u64 = 0;
        let mut cycles_4x: u64 = 0;
        for _ in 0..2 {
            cycles_1x += window(&mut emu, 1.0);
            cycles_4x += window(&mut emu, 4.0);
        }

        let ratio = cycles_4x as f64 / cycles_1x as f64;
        eprintln!(
            "GBA cpu-cycle throughput: 1x={cycles_1x}  4x={cycles_4x}  ratio={ratio:.2} (ideal 4.0; pre-fix ~1.4)"
        );

        assert!(
            (3.95..=4.05).contains(&ratio),
            "GBA speed did not scale: 4x/1x throughput ratio {ratio:.2} is not near 4 \
             (instruction cap still throttling fast-forward)"
        );
    }


    /// Manual perf probe (run with `cargo test -- --ignored --nocapture`): reports the
    /// core's sustainable WALL-CLOCK throughput, which the cycle-ratio test above cannot.
    /// GBA realtime = 16.78 Mcyc/s; true 4x fast-forward needs ~67 Mcyc/s. On this host the
    /// core tops out around 40-45 Mcyc/s (~2.4-2.7x), so requesting 4x is capped by raw core
    /// speed, not by the (correct) pacing logic — reaching a real 4x needs core optimization.
    /// `#[ignore]` so it doesn't add noise/time to the normal suite.
    #[test]
    #[ignore = "manual perf probe; run explicitly with --ignored --nocapture"]
    fn gba_wall_clock_throughput_probe() {
        use std::time::Instant;
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let rom = repo.join("roms").join("Pokemon - Emerald Version (USA, Europe).gba");
        if !rom.exists() { eprintln!("SKIP probe: ROM absent"); return; }

        let mut emu = Emulator::new();
        emu.load_rom_path(rom.to_str().unwrap(), repo.to_str().unwrap());
        emu.play();
        emu.set_speed(1.0);
        for _ in 0..120 { emu.tick(); }

        // Unthrottled: no frontend limiter here, so ticks run as fast as the core allows.
        let start_cy = emu.get_cpu_cycles();
        let t = Instant::now();
        let mut ticks = 0u64;
        while t.elapsed().as_millis() < 1000 { emu.tick(); ticks += 1; }
        let secs = t.elapsed().as_secs_f64();
        let cyc = emu.get_cpu_cycles() - start_cy;
        let mcyc_s = cyc as f64 / secs / 1.0e6;
        eprintln!(
            "PROBE: {ticks} ticks in {secs:.3}s | {mcyc_s:.1} Mcyc/s | realtime=16.78 | \
             max_speed≈{:.2}x | equiv_fps≈{:.1}",
            mcyc_s / 16.78, ticks as f64 / secs
        );
    }


    struct SpeedTarget {
        label: &'static str,
        rom: &'static str,
        cycles_per_sec: f64,
    }

    /// Each sample starts from a fresh machine; a requested scene must load.
    /// Clear the battery destination only after loading the ROM-specific state:
    /// the benchmark may read a battery, but must never flush gameplay to it.
    fn load_speed_probe_scene(
        rom: &Path,
        base: &Path,
        state_dir: Option<&str>,
        slot: &str,
    ) -> Result<Emulator, String> {
        let mut emu = Emulator::new();
        let res = emu.load_rom_path(
            rom.to_str().ok_or("ROM path is not UTF-8")?,
            base.to_str().ok_or("base path is not UTF-8")?,
        );
        if !res.starts_with("LOAD_ROM_OK") {
            return Err(res);
        }
        if let Some(dir) = state_dir {
            let res = emu.load_state(slot, dir);
            if !res.starts_with("LOAD_STATE_OK") {
                return Err(format!("required scene slot {slot}: {res}"));
            }
        }
        emu.rom_path.clear();
        Ok(emu)
    }

    #[test]
    fn speed_probe_requires_scene_and_restarts_without_battery_writes() {
        let dir = std::env::temp_dir().join(format!("emu_speed_probe_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rom = dir.join("probe.nds");
        std::fs::write(&rom, mock_nds_rom()).unwrap();
        let mut initial = load_speed_probe_scene(&rom, &dir, None, "0").unwrap();
        assert!(initial.rom_path.as_os_str().is_empty(), "probe must not persist a battery");
        initial.ticks = 17;
        // Supply the ROM stem only while creating this synthetic test fixture.
        initial.rom_path = rom.clone();
        assert_eq!(initial.save_state("0", dir.to_str().unwrap()), "SAVE_STATE_OK");
        drop(initial);
        let restored = load_speed_probe_scene(&rom, &dir, dir.to_str(), "0").unwrap();
        assert_eq!(restored.ticks, 17, "load the requested scene, never silently boot");
        assert!(restored.rom_path.as_os_str().is_empty());
        drop(restored);
        assert!(load_speed_probe_scene(&rom, &dir, dir.to_str(), "absent").is_err());
        let rebooted = load_speed_probe_scene(&rom, &dir, None, "0").unwrap();
        assert_eq!(rebooted.ticks, 0, "a boot sample must not inherit the previous window");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Host work controls for manual probes; apply only after restoring a scene.
    fn configure_speed_probe(emu: &mut Emulator) {
        let option = |name: &str, min: u32, max: u32| {
            std::env::var(name).ok().map(|text| {
                let value = text.parse::<u32>()
                    .unwrap_or_else(|_| panic!("{name} must be an integer"));
                assert!((min..=max).contains(&value), "{name} must be between {min} and {max}");
                value
            })
        };
        if let Some(skip) = option("EMU_BENCH_FRAME_SKIP", 0, 9) {
            emu.set_frame_skip(skip);
        }
        let hz = option("EMU_BENCH_AUDIO_HZ", 8_000, 192_000).unwrap_or_else(|| {
            if emu.get_console_type() == crate::ffi::ConsoleType::Nds {
                48_000
            } else {
                emu.output_hz
            }
        });
        emu.set_audio_sample_rate(hz);
        eprintln!("  benchmark config frame_skip={} audio_hz={}", emu.frame_skip, emu.output_hz);
    }

    /// Unthrottled core ceiling: DS/GBA use executed cycles / wall time; GBC
    /// uses an explicitly labelled nominal-tick estimate because its CPU clock changes.
    /// This includes core video/audio work, but no frontend presentation or pacing.
    /// NDS PPU frames independently cross-check the bus-clock measurement.
    ///
    /// EMU_BENCH_ROM selects one NDS ROM (absolute or relative to the repository).
    /// Otherwise the historical three-console sweep is retained; absent default
    /// ROMs are reported as skips. An explicit ROM or state failing to load fails.
    /// EMU_STATE_DIR / EMU_STATE_SLOT select the exact starting scene; without
    /// them each sample starts at boot, which does not certify gameplay speed.
    /// EMU_BENCH_WINDOW_MS (default 1500, max 300000), EMU_BENCH_REPEATS
    /// (default 3, max 20), and EMU_BENCH_SPEEDS (default "1,4,6") control sampling.
    /// EMU_BENCH_FRAME_SKIP (0..=9) overrides the scene setting;
    /// EMU_BENCH_AUDIO_HZ (8000..=192000) overrides audio (NDS default 48000 Hz).
    /// Every sample warms one emulated second at 1x before setting its speed,
    /// so different requested speeds cannot silently warm into different scenes.
    #[test]
    #[ignore = "manual perf probe; run explicitly with --ignored --nocapture"]
    fn wall_clock_speed_ceiling_probe() {
        use std::time::Instant;

        const TARGETS: [SpeedTarget; 3] = [
            SpeedTarget {
                label: "GBC",
                rom: "Pokemon - Crystal Version (UE) (V1.1) [C][!].gbc",
                cycles_per_sec: 4_194_304.0,
            },
            SpeedTarget {
                label: "GBA",
                rom: "Pokemon - Emerald Version (USA, Europe).gba",
                cycles_per_sec: 16_777_216.0,
            },
            SpeedTarget {
                label: "NDS",
                rom: "Pokemon - SoulSilver Version (USA).nds",
                cycles_per_sec: crate::nds::apu::NDS_CYCLES_PER_SEC,
            },
        ];
        let bounded = |name: &str, default: u64, max: u64| {
            let value = std::env::var(name).map_or(default, |s| {
                s.parse::<u64>().unwrap_or_else(|_| panic!("{name} must be an integer"))
            });
            assert!((1..=max).contains(&value), "{name} must be between 1 and {max}");
            value
        };
        let window_ms = bounded("EMU_BENCH_WINDOW_MS", 1500, 300_000);
        let repeats = bounded("EMU_BENCH_REPEATS", 3, 20);
        let speeds: Vec<f32> = std::env::var("EMU_BENCH_SPEEDS")
            .unwrap_or_else(|_| "1,4,6".to_string())
            .split(',')
            .map(|s| s.trim().parse().expect("EMU_BENCH_SPEEDS must be comma-separated speeds"))
            .collect();
        assert!(speeds.iter().all(|s| s.is_finite() && (Emulator::MIN_SPEED..=Emulator::MAX_SPEED).contains(s)),
                "EMU_BENCH_SPEEDS contains an unsupported speed");

        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let custom_rom = std::env::var_os("EMU_BENCH_ROM").map(|p| repo.join(p));
        let state_dir = std::env::var("EMU_STATE_DIR").ok();
        let slot = std::env::var("EMU_STATE_SLOT").unwrap_or_else(|_| "0".to_string());
        let scene = if state_dir.is_some() { "state" } else { "boot" };
        eprintln!(
            "CEILING PROBE (core only; DS/GBA observed cycles, GBC estimated ticks; divided by wall seconds)\n\
             scene={scene} state_dir={state_dir:?} slot={slot} window_ms={window_ms} repeats={repeats}"
        );

        for target in &TARGETS {
            if custom_rom.is_some() && target.label != "NDS" {
                continue;
            }
            let rom = custom_rom.clone().unwrap_or_else(|| repo.join("roms").join(target.rom));
            if !rom.is_file() && custom_rom.is_none() {
                eprintln!("SKIP {}: ROM absent at {}", target.label, rom.display());
                continue;
            }
            eprintln!("  {} rom={}", target.label, rom.display());
            for repeat in 1..=repeats {
                for &speed in &speeds {
                    let mut emu = load_speed_probe_scene(&rom, rom.parent().unwrap_or(repo), state_dir.as_deref(), &slot)
                        .unwrap_or_else(|e| panic!("{}: {e}", target.label));
                    if custom_rom.is_some() {
                        assert_eq!(emu.get_console_type(), crate::ffi::ConsoleType::Nds,
                                   "EMU_BENCH_ROM must select a Nintendo DS ROM");
                    }
                    configure_speed_probe(&mut emu);
                    emu.play();
                    emu.set_speed(1.0);
                    if target.label == "GBC" {
                        // CGB can switch its CPU clock during the warmup.
                        for _ in 0..60 { emu.tick(); }
                    } else {
                        let warmup_start = emu.get_cpu_cycles();
                        while emu.get_cpu_cycles().wrapping_sub(warmup_start) < target.cycles_per_sec as u64 {
                            emu.tick();
                        }
                    }
                    emu.set_speed(speed);
                    assert_eq!(emu.get_speed(), speed, "{}: set_speed rejected", target.label);
                    let cycles_start = emu.get_cpu_cycles();
                    let ppu_start = emu.nds_ppu.frame_count;
                    let mut tick_ms = Vec::with_capacity(512);
                    let window = Instant::now();
                    while window.elapsed().as_millis() < u128::from(window_ms) {
                        let t0 = Instant::now();
                        emu.tick();
                        tick_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    let secs = window.elapsed().as_secs_f64();
                    let cycles = emu.get_cpu_cycles().wrapping_sub(cycles_start);
                    assert!(cycles > 0, "{}: no emulated time advanced", target.label);
                    // CGB CPU cycles change scale in double-speed mode. Retain
                    // its nominal-tick estimate rather than report a false 2x gain.
                    let (emulated_secs, clock) = if target.label == "GBC" {
                        (tick_ms.len() as f64 * f64::from(speed) / (4_194_304.0 / 70_224.0), "estimated_ticks")
                    } else {
                        (cycles as f64 / target.cycles_per_sec, "observed_cycles")
                    };
                    let achieved = emulated_secs / secs;
                    let ppu_frames = emu.nds_ppu.frame_count.wrapping_sub(ppu_start);
                    if target.label == "NDS" {
                        assert!((f64::from(ppu_frames) - cycles as f64 / 560_190.0).abs() < 1.01,
                                "NDS PPU and bus clocks disagree: {ppu_frames} frames / {cycles} cycles");
                    }
                    tick_ms.sort_by(|a, b| a.total_cmp(b));
                    let pct = |p: f64| tick_ms[((tick_ms.len() - 1) as f64 * p) as usize];
                    eprintln!(
                        "  {:<3} scene={scene:<5} repeat={repeat} clock={clock} requested={speed:>4.1}x achieved={achieved:>5.2}x \
                         wall_s={secs:.4} emulated_s={emulated_secs:.4} cycles={cycles} ppu_frames={ppu_frames} \
                         ticks/s={:.1} tick_ms med={:.2} p95={:.2} p99={:.2} max={:.2}",
                        target.label, tick_ms.len() as f64 / secs,
                        pct(0.50), pct(0.95), pct(0.99), tick_ms[tick_ms.len() - 1],
                    );
                }
            }
        }
    }


    type Arm7LockstepState = ([u32; 16], u32, u64, u32, u64);

    fn assert_arm7_lockstep_matches(tick: u32, reference: Arm7LockstepState, jit: Arm7LockstepState) {
        assert_eq!(reference, jit, "ARM7 diverged at tick {tick}");
    }

    #[test]
    fn arm7_lockstep_accepts_matching_state() {
        let state = ([0; 16], 0x1F, 10, 0, 20);
        assert_arm7_lockstep_matches(0, state, state);
    }

    #[test]
    #[should_panic(expected = "ARM7 diverged at tick 7")]
    fn arm7_lockstep_rejects_divergent_state() {
        let reference = ([0; 16], 0x1F, 10, 0, 20);
        let mut jit = reference;
        jit.0[0] = 1;
        assert_arm7_lockstep_matches(7, reference, jit);
    }


    /// `#[ignore]`: a timing probe, and it deliberately runs tens of millions
    /// of instructions.
    #[test]
    #[ignore = "manual perf probe; run explicitly with --ignored --nocapture"]
    fn nds_arm9_synthetic_throughput_probe() {
        use crate::nds::cpu::Cp15Registers;
        use crate::nds::mmu::NdsMmu;
        use std::time::Instant;

        /// Instructions stepped per row. Large enough that `Instant` resolution
        /// and the loop's own setup are noise.
        const STEPS: u32 = 20_000_000;

        /// `(label, base, itcm_on, body)` — body length in instructions.
        ///
        /// The body length is the **guest code working set**, and it is the
        /// dimension that decides the next design. Every removal of front-end
        /// work so far (the TCM window, the fetch/read split, the const-generic
        /// chunks, gating the diagnostic stores, halving the ARM decode
        /// cascade) moved the real workload by 0-7%, which says the real
        /// workload is not front-end bound. A 63-instruction body is 252 bytes
        /// and lives in L1 forever; real code spans megabytes. If ns/instr
        /// climbs with body size, the cost is guest-code locality — and a
        /// predecode cache, which adds a second and larger stream over the same
        /// code, would make that worse rather than better.
        ///
        /// 63 keeps the backward branch's pipeline flush near 1.5% of the row;
        /// the larger bodies branch even less often, so any difference between
        /// rows is footprint, not branch cost.
        const BODIES: [(&str, u32, bool, u32); 4] = [
            ("itcm/252B", 0x0100_0000, true, 63),
            ("main/252B", 0x0200_0000, false, 63),
            ("main/64KB", 0x0200_0000, false, 16_383),
            ("main/1MB", 0x0200_0000, false, 262_143),
        ];

        /// `ADD Rd, Rd, #1`, the cheapest data-processing form: no barrel
        /// shift, no memory, no flag write. Anything slower than this is the
        /// interpreter, not the instruction.
        fn add_imm1(i: u32) -> u32 {
            let reg = 1 + i % 6; // r1..r6; never r0 (load base) or r15
            0xE280_0001 | (reg << 16) | (reg << 12)
        }
        /// `LDR Rd, [r0]`, the cheapest load: no offset, no writeback. Pairs
        /// with `add_imm1` to price the data path against the fetch path.
        fn ldr_r0(i: u32) -> u32 {
            let reg = 1 + i % 6;
            0xE590_0000 | (reg << 12)
        }
        /// `B` back to `base`, taken from the instruction at `at` (R15 leads by
        /// 8 under the pipeline invariant).
        fn branch_back(at: u32, base: u32) -> u32 {
            let offset = ((base as i32 - (at as i32 + 8)) >> 2) & 0x00FF_FFFF;
            0xEA00_0000 | offset as u32
        }

        /// `LDMIA r0, {r1-r8}` — one instruction, eight bus reads.
        ///
        /// LDM/STM is 7.5% of retired instructions on the overworld but moves up
        /// to 16 registers per instruction, so its share of *bus accesses* is
        /// several times its share of the instruction count. A straight-line
        /// `ADD` stream cannot show that at all.
        fn ldm_r0(_i: u32) -> u32 {
            0xE890_01FE
        }

        /// `STMIA r10, {r1-r8}` — one instruction, eight bus writes.
        ///
        /// Write-side twin of [`ldm_r0`]. It stores through **r10**, not r0,
        /// because r0 points at the body: an STM there would overwrite the
        /// instruction stream it is executing.
        fn stm_r10(_i: u32) -> u32 {
            0xE88A_01FE
        }

        /// `B .+4` — a taken branch to the very next instruction.
        ///
        /// Every taken branch sets `pc_modified`, and the next `step` calls
        /// `flush_pipeline`, which is **two** extra bus fetches. Branches are
        /// 13.5% of retired instructions, so this row prices the worst case and
        /// the real cost is a fraction of the gap between it and `alu`.
        fn branch_next(_i: u32) -> u32 {
            0xEAFF_FFFF
        }

        /// A rotating mix of eight encodings spread across the decode cascade's
        /// arms, none of which branch (so the body stays straight-line and the
        /// only difference from the uniform rows is *which* arm each instruction
        /// takes).
        ///
        /// This is the control for the last hypothesis standing. The uniform
        /// rows execute one instruction word forever, so every conditional
        /// branch inside the interpreter's decode predicts perfectly and the
        /// cascade looks nearly free. Real code has a flat class mix
        /// (`GbaCpu::arm_class_hist`: dp_reg 22%, dp_imm 18%, ldr/str 17%,
        /// ldm/stm 7.5%, branch 13.5%), so those same branches mispredict — and
        /// a mispredict is worth several nanoseconds. If `mixed` costs much more
        /// than `alu`, the interpreter's problem is branch prediction in
        /// dispatch, not the amount of work it does.
        fn mixed(i: u32) -> u32 {
            let rd = 1 + i % 6; // r1..r6; never r0 (the load base) or r15
            match i % 8 {
                0 => 0xE280_0001 | (rd << 16) | (rd << 12), // ADD Rd,Rd,#1   dp_imm
                1 => 0xE080_0002 | (rd << 16) | (rd << 12), // ADD Rd,Rd,r2   dp_reg
                2 => 0xE590_0000 | (rd << 12),              // LDR Rd,[r0]    single
                3 => 0xE3A0_0001 | (rd << 12),              // MOV Rd,#1      dp_imm
                4 => 0xE350_0000 | (rd << 16),              // CMP Rd,#0      dp_imm, S
                5 => 0xE380_0001 | (rd << 16) | (rd << 12), // ORR Rd,Rd,#1   dp_imm
                6 => 0xE020_0002 | (rd << 16) | (rd << 12), // EOR Rd,Rd,r2   dp_reg
                _ => 0xE000_0092 | (rd << 16) | (rd << 8),  // MUL Rd,r2,Rd   multiply
            }
        }

        eprintln!("NDS ARM9 SYNTHETIC THROUGHPUT ({STEPS} steps; body = guest code working set)");
        for (label, base, itcm_on, body) in BODIES {
            for (mix, encode) in [
                ("alu", add_imm1 as fn(u32) -> u32),
                ("ldr", ldr_r0 as fn(u32) -> u32),
                ("mixed", mixed as fn(u32) -> u32),
                ("ldm", ldm_r0 as fn(u32) -> u32),
                ("stm", stm_r10 as fn(u32) -> u32),
                ("branch", branch_next as fn(u32) -> u32),
            ] {
                let mut mmu = NdsMmu::new();
                // ITCM: base from `itcm_control`, size 512 << 6 = 32 KB, enable
                // is control bit 18. Left disabled for the main-RAM rows so the
                // window cannot shadow them.
                mmu.set_cp15(Cp15Registers {
                    control: if itcm_on { 1 << 18 } else { 0 },
                    itcm_control: 0x0100_0000 | (6 << 1),
                    dtcm_control: 0,
                });
                for i in 0..body {
                    // `alu`/`ldr` ignore all but the register number; `mixed`
                    // uses the index to rotate through encoding classes.
                    mmu.write_word_arm9(base + i * 4, encode(i));
                }
                mmu.write_word_arm9(base + body * 4, branch_back(base + body * 4, base));

                let mut cpu = crate::nds::cpu::Arm9Cpu::new();
                cpu.cpu.registers.cpsr = 0x1F; // System mode, ARM state
                // The `ldr` body reads `[r0]`, and this is what decides whether
                // it prices the *fast* path or the cold one. Left at 0 it
                // addresses neither the ITCM window (base 0x01000000) nor main
                // RAM, so every load fell through `contiguous_arm9` into the
                // four-byte-read region decode — measuring the fallback that
                // game code essentially never takes.
                cpu.cpu.registers.gpr[0] = base;
                // `stm` stores through r10, far enough into main RAM that it
                // cannot land on the body even at the 1 MB size.
                cpu.cpu.registers.gpr[10] = 0x0230_0000;
                cpu.cpu.registers.gpr[15] = base;
                cpu.flush_pipeline(&mut mmu);
                cpu.cpu.instrs = 0;

                let t0 = Instant::now();
                for _ in 0..STEPS {
                    cpu.step(&mut mmu);
                }
                let step_ns = t0.elapsed().as_nanos() as f64 / f64::from(STEPS);
                assert_eq!(cpu.cpu.instrs, u64::from(STEPS), "{label}/{mix}: steps must retire");

                // The same instruction with `Arm9Cpu::step` taken out of the
                // picture: no pipeline shuffle, no instruction fetch, no IRQ
                // poll, no `arm9_exec_pc`/`_lr` diagnostic stores, no CP15
                // interception — just the decode cascade and the handler. The
                // difference between the two columns is what `step` itself
                // costs, and it is the number that decides whether a faster
                // interpreter means a better decode or a leaner step.
                //
                // Measured in the same process and back to back, because
                // absolutes on this host drift ~25% between runs.
                // Replay the SAME stream the step loop ran, not one fixed
                // word: with a mixed body a single word prices one arm of the
                // cascade and the subtraction below becomes meaningless (it
                // produced a ~0 ns "step overhead", which is impossible).
                let stream: Vec<u32> = (0..body.min(4096)).map(encode).collect();
                let t0 = Instant::now();
                for k in 0..STEPS {
                    let mut bus = crate::nds::cpu::Arm9Bus(&mut mmu);
                    cpu.cpu.execute_arm(stream[k as usize % stream.len()], &mut bus);
                }
                let exec_ns = t0.elapsed().as_nanos() as f64 / f64::from(STEPS);

                eprintln!(
                    "  {label:<10} {mix:<3}  step {step_ns:>5.1} ns  = decode+handler {exec_ns:>5.1} \
                     + step overhead {:>5.1}",
                    step_ns - exec_ns
                );
            }
        }
    }


    /// Smallest ROM image `load_rom` accepts as a Nintendo DS cartridge: a valid
    /// header (title, both binaries' offsets/entries/sizes, the GBA logo the
    /// detector keys on, a correct header CRC) plus four bytes of code per core.
    ///
    /// Shared by the boot test and the savestate test so there is one definition
    /// of "a minimal NDS cartridge".
    fn mock_nds_rom() -> Vec<u8> {
        let mut rom_data = vec![0u8; 528];

        // 1. Title
        let title = b"TESTNDSROM\0\0";
        rom_data[0..12].copy_from_slice(title);

        // 2. Offsets and sizes
        // ARM9 ROM offset = 512 (0x200), RAM address = 0x02000000, size = 4
        rom_data[0x20..0x24].copy_from_slice(&512u32.to_le_bytes());
        rom_data[0x24..0x28].copy_from_slice(&0x02000000u32.to_le_bytes());
        rom_data[0x28..0x2C].copy_from_slice(&0x02000000u32.to_le_bytes());
        rom_data[0x2C..0x30].copy_from_slice(&4u32.to_le_bytes());

        // ARM7 ROM offset = 516 (0x204), RAM address = 0x03800000, size = 4
        rom_data[0x30..0x34].copy_from_slice(&516u32.to_le_bytes());
        rom_data[0x34..0x38].copy_from_slice(&0x03800000u32.to_le_bytes());
        rom_data[0x38..0x3C].copy_from_slice(&0x03800000u32.to_le_bytes());
        rom_data[0x3C..0x40].copy_from_slice(&4u32.to_le_bytes());

        // 3. GBA logo
        rom_data[0x0C0..0x0C0 + 156].copy_from_slice(&crate::rom::GBA_LOGO[..]);

        // 4. Calculate header CRC
        let crc = {
            let mut crc = 0xFFFFu16;
            for i in 0..0x15C {
                crc ^= (rom_data[i] as u16) << 8;
                for _ in 0..8 {
                    if (crc & 0x8000) != 0 {
                        crc = (crc << 1) ^ 0x1021;
                    } else {
                        crc <<= 1;
                    }
                }
            }
            crc
        };
        rom_data[0x15C..0x15E].copy_from_slice(&crc.to_le_bytes());

        // 5. Binary contents (ARM9 code and ARM7 code)
        // At 512: ARM9 code (4 bytes)
        // At 516: ARM7 code (4 bytes)
        rom_data[512..516].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        rom_data[516..520].copy_from_slice(&[0x55, 0x66, 0x77, 0x88]);

        rom_data
    }

    #[test]
    fn test_nds_rom_booting_on_load() {
        let rom_data = mock_nds_rom();

        // Now load the ROM in the Emulator
        let mut emu = Emulator::new();
        let loaded = emu.load_rom(&rom_data);
        assert!(loaded, "Failed to load mock NDS ROM");

        // Verify console type is NDS
        assert_eq!(emu.get_console_type(), crate::ffi::ConsoleType::Nds);

        // Verify PC entry + that the binary copy occurred. gpr[15] reads
        // entry + 8 because boot primes the pipeline (the value real ARM
        // hardware exposes via R15); the entry instruction sits at `entry`.
        assert_eq!(emu.nds_arm9.cpu.registers.gpr[15], 0x02000008);
        assert_eq!(emu.nds_mmu.read_word_arm9(0x02000000), 0x44332211);

        assert_eq!(emu.nds_arm7.cpu.registers.gpr[15], 0x03800008);
        assert_eq!(emu.nds_mmu.read_word_arm7(0x03800000), 0x88776655);
    }

    #[test]
    fn test_nds_touch_sync_reaches_tsc_and_extkeyin_without_irq() {
        // The per-tick input sync must hand the stylus to the SPI TSC and to
        // EXTKEYIN (bit 6 active-low pen-down), and must NOT latch any IRQ:
        // the ARM7 driver polls — IF bit 22 is the hinge (lid-open) line, and
        // a spurious latch there would fake a wake-from-sleep event.
        let mut emu = Emulator::new();
        emu.nds_mmu.arm7_if = 0;
        emu.buttons.nds_touch_x = 215;
        emu.buttons.nds_touch_y = 170;
        emu.buttons.nds_touch_pressed = true;
        emu.poll_nds_touch_penirq();
        assert_eq!(emu.nds_mmu.spi.tsc.touch_x, 215);
        assert_eq!(emu.nds_mmu.spi.tsc.touch_y, 170);
        assert!(emu.nds_mmu.spi.tsc.touch_pressed);
        assert_eq!(emu.nds_mmu.get_extkeyin() & 0x40, 0, "pen-down drives EXTKEYIN bit 6 low");
        assert_eq!(emu.nds_mmu.arm7_if, 0, "touch must not latch any ARM7 IRQ");

        emu.buttons.nds_touch_pressed = false;
        emu.poll_nds_touch_penirq();
        assert!(!emu.nds_mmu.spi.tsc.touch_pressed);
        assert_ne!(emu.nds_mmu.get_extkeyin() & 0x40, 0, "pen-up releases bit 6");
        assert_eq!(emu.nds_mmu.arm7_if, 0);
    }


    /// The host's rate must reach every console's resampler, because each one
    /// derives `cycles_per_sample` from it; a console left behind would emit at
    /// the wrong rate and be resampled by SDL, which is the stage this whole
    /// mechanism exists to eliminate. The buffer must also grow, or a high-rate
    /// device silently truncates in `BoxResampler::tick`.
    #[test]
    fn host_sample_rate_reaches_every_console_and_sizes_the_buffer() {
        let mut emu = Emulator::new();
        assert_eq!(emu.output_hz, crate::resampler::DEFAULT_OUTPUT_HZ);

        emu.set_audio_sample_rate(48_000);
        assert_eq!(emu.output_hz, 48_000);
        for (hz, who) in [
            (emu.gbc_mmu.apu.resampler.output_hz(), "gbc"),
            (emu.gba_mmu.apu.resampler.output_hz(), "gba"),
            (emu.nds_mmu.apu.resampler.output_hz(), "nds"),
        ] {
            assert_eq!(hz, 48_000.0, "{who} resampler kept the old rate");
        }
        assert_eq!(emu.audio_frames_per_tick(), 800, "48000/60 stereo frames per tick");

        // A rate no device offers still must not be able to overrun the buffer.
        emu.set_audio_sample_rate(192_000);
        let need = emu.audio_frames_per_tick() * 2 + emu.audio_offset;
        assert!(
            emu.raw_audio_buffer.len() >= need,
            "buffer {} too small for {need} i16 at 192 kHz",
            emu.raw_audio_buffer.len()
        );

        // Out-of-range requests clamp rather than producing a division by zero
        // in `cycles_per_sample`.
        emu.set_audio_sample_rate(0);
        assert!(emu.output_hz >= 8_000);
    }

    /// `frame_skip` feeds `ticks % (frame_skip + 1)`, so an unvalidated value
    /// near `u32::MAX` either overflows the add (debug) or wraps it to a zero
    /// divisor (release) — a panic either way, and Rust panics abort across the
    /// cxx FFI boundary. It was reachable: the frontend holds `frame_skip` as
    /// `int` and passes it to a `u32` parameter, so `--frame-skip -1` arrived
    /// here as `u32::MAX`.
    #[test]
    fn frame_skip_is_bounded_and_tick_never_divides_by_zero() {
        let mut emu = Emulator::new();
        emu.set_frame_skip(Emulator::MAX_FRAME_SKIP);
        assert_eq!(emu.get_frame_skip(), Emulator::MAX_FRAME_SKIP);

        emu.set_frame_skip(u32::MAX);
        assert_eq!(
            emu.get_frame_skip(),
            Emulator::MAX_FRAME_SKIP,
            "an out-of-range frame skip must be ignored, not stored"
        );

        // And the render gate must hold even if the field is reached directly.
        emu.frame_skip = u32::MAX;
        emu.is_playing = true;
        emu.tick(); // panicked here before the divisor was made saturating
        assert_eq!(emu.get_ticks(), 1, "the tick must have run to completion");
    }

    /// The host rate must SURVIVE the two events that rebuild an APU: loading
    /// a ROM (from the in-app browser, i.e. after the device is already open)
    /// and an in-game RESET.
    ///
    /// The frontend calls `set_audio_sample_rate` exactly once, when it opens
    /// the audio device, so a resampler that falls back to `DEFAULT_OUTPUT_HZ`
    /// here stays there for the whole session: 735 stereo frames produced per
    /// tick into a 48 kHz device that consumes 800 — audible as stutter, with
    /// a ~8.8% pitch/tempo error on top.
    #[test]
    fn host_sample_rate_survives_rom_load_and_reset() {
        let mut emu = Emulator::new();
        emu.set_audio_sample_rate(48_000);

        // `load_rom` -> `reset_on_rom_load`, which rebuilds the GBA APU for
        // every console and replaces whole MMUs on the GBA/GBC branches.
        assert!(emu.load_rom(&mock_nds_rom()), "mock NDS ROM must load");
        for (hz, who) in [
            (emu.gbc_mmu.apu.resampler.output_hz(), "gbc"),
            (emu.gba_mmu.apu.resampler.output_hz(), "gba"),
            (emu.nds_mmu.apu.resampler.output_hz(), "nds"),
        ] {
            assert_eq!(hz, 48_000.0, "{who} resampler reverted on ROM load");
        }

        // In-game RESET: the GBA branch does `apu = GbaApu::new()`.
        emu.console_type = crate::ffi::ConsoleType::Gba;
        emu.reset();
        assert_eq!(
            emu.gba_mmu.apu.resampler.output_hz(),
            48_000.0,
            "gba resampler reverted on RESET"
        );
    }


    /// A snapshot must reproduce the machine byte for byte.
    ///
    /// Saves a seeded state, scribbles over one field of every container kind the
    /// codec supports (byte region, fixed vector, capped vector, enum, option,
    /// nested struct, primitives), restores, and re-saves: the two payloads must
    /// be identical. The scribble is asserted to change the payload first, so the
    /// test cannot pass by comparing two copies of an unchanged state.
    #[test]
    fn nds_snapshot_restores_every_visited_field() {
        use crate::snapshot::{Reader, Writer};
        let mut emu = Emulator::new();

        // Seed: distinctive values across the state.
        emu.nds_mmu.main_ram[0x1234] = 0xA5;
        emu.nds_mmu.vram.banks[0].data[0x40] = 0x5A;
        emu.nds_mmu.vram.banks[0].control = 0x83;
        emu.nds_mmu.ipc.fifo_9to7 = crate::nds::mmu::IpcFifo::from_slice(&[0xDEAD_BEEF, 0x0BAD_F00D]);
        emu.nds_mmu.timers9.counter[2] = 0x1357;
        emu.nds_mmu.apu.channels[5].cnt = 0x8000_0F7F;
        emu.nds_mmu.apu.channels[5].active = true;
        emu.nds_mmu.apu.soundcnt = 0x807F;
        emu.nds_mmu.spi.tsc.touch_x = 123;
        emu.nds_mmu.spi.tsc.state = crate::nds::spi::TscState::ExpectData;
        emu.nds_mmu.gx.engine.fb[42] = 0x7FFF;
        emu.nds_mmu.gx.engine.clear_px = 0x1234;
        emu.nds_arm9.cpu.registers.gpr[7] = 0x0200_1234;
        emu.nds_arm9.cp15.control = 0x0005_2078;
        emu.nds_arm7.cpu.registers.cpsr = 0x1F;
        emu.nds_ppu.frame_count = 99;
        emu.ticks = 4242;

        let mut w = Writer::default();
        emu.snap_nds(&mut w);
        let saved = w.out;

        // Scribble every one of those back to something else.
        emu.nds_mmu.main_ram[0x1234] = 0;
        emu.nds_mmu.vram.banks[0].data[0x40] = 0;
        emu.nds_mmu.vram.banks[0].control = 0;
        emu.nds_mmu.ipc.fifo_9to7.clear();
        emu.nds_mmu.timers9.counter[2] = 0;
        emu.nds_mmu.apu.channels[5] = Default::default();
        emu.nds_mmu.apu.soundcnt = 0;
        emu.nds_mmu.spi.tsc.touch_x = 0;
        emu.nds_mmu.spi.tsc.state = crate::nds::spi::TscState::ExpectControl;
        emu.nds_mmu.gx.engine.fb[42] = 0;
        emu.nds_mmu.gx.engine.clear_px = 0;
        emu.nds_arm9.cpu.registers.gpr[7] = 0;
        emu.nds_arm9.cp15.control = 0;
        emu.nds_arm7.cpu.registers.cpsr = 0x10;
        emu.nds_ppu.frame_count = 0;
        emu.ticks = 0;

        let mut w = Writer::default();
        emu.snap_nds(&mut w);
        assert_ne!(saved, w.out, "the scribble must actually change the state");

        let mut r = Reader::new(&saved);
        emu.snap_nds(&mut r);
        r.finish().expect("restore consumed the payload exactly");

        let mut w = Writer::default();
        emu.snap_nds(&mut w);
        assert_eq!(saved, w.out, "restored state must re-save byte for byte");
        // Spot-check through the public fields too, so a payload that matches
        // for the wrong reason (e.g. both sides zeroed) still fails.
        assert_eq!(emu.nds_mmu.main_ram[0x1234], 0xA5);
        assert_eq!(emu.nds_mmu.ipc.fifo_9to7.to_vec(), vec![0xDEAD_BEEF, 0x0BAD_F00D]);
        assert_eq!(emu.nds_arm9.cpu.registers.gpr[7], 0x0200_1234);
        assert_eq!(emu.nds_mmu.spi.tsc.state, crate::nds::spi::TscState::ExpectData);
        assert_eq!(emu.ticks, 4242);
    }

    /// The path the player actually uses: `save_state` to a slot file, then
    /// `load_state` back — including the file header, the ROM-identity check and
    /// the integrity hash.
    ///
    /// Exercised on a *mock* NDS cartridge so it runs in the normal suite with no
    /// ROM present; [`Self::nds_snapshot_resumes_identically`] covers the real
    /// game.
    #[test]
    fn nds_savestate_file_round_trips_and_rejects_tampering() {
        let dir = std::env::temp_dir().join("emu_nds_state_test");
        let _ = std::fs::create_dir_all(&dir);
        let base = dir.to_str().expect("utf-8 temp dir");
        // Start from a clean slot so a previous run cannot mask a failure.
        for name in ["savestate_0.sav", "savestate_0.tmp"] {
            let _ = std::fs::remove_file(dir.join(name));
        }

        let mut emu = Emulator::new();
        assert!(emu.load_rom(&mock_nds_rom()), "mock NDS ROM must load");
        assert_eq!(emu.get_console_type(), crate::ffi::ConsoleType::Nds);
        emu.is_playing = true;

        // A value that must survive the trip, chosen where nothing else writes.
        emu.nds_mmu.main_ram[0x2000] = 0xC3;
        emu.ticks = 777;
        assert_eq!(emu.save_state("0", base), "SAVE_STATE_OK");

        let slot = dir.join("savestate_0.sav");
        let bytes = std::fs::read(&slot).expect("slot file written");
        assert_eq!(
            &bytes[..crate::snapshot::MAGIC.len()],
            &crate::snapshot::MAGIC,
            "NDS slots must carry the binary container magic, not JSON"
        );

        emu.nds_mmu.main_ram[0x2000] = 0;
        emu.ticks = 0;
        assert_eq!(emu.load_state("0", base), "LOAD_STATE_OK");
        assert_eq!(emu.nds_mmu.main_ram[0x2000], 0xC3, "RAM restored");
        assert_eq!(emu.ticks, 777, "tick counter restored");

        // A corrupted slot must be refused, not applied: flip a payload byte and
        // confirm the live machine is untouched.
        let mut tampered = bytes.clone();
        *tampered.last_mut().expect("non-empty") ^= 0xFF;
        std::fs::write(&slot, &tampered).expect("rewrite slot");
        let reply = emu.load_state("0", base);
        assert!(reply.starts_with("LOAD_STATE_ERROR"), "tampered slot must fail: {reply}");
        assert_eq!(emu.nds_mmu.main_ram[0x2000], 0xC3, "failed load must not corrupt RAM");

        // A state from a different cartridge must be refused too.
        std::fs::write(&slot, &bytes).expect("restore slot");
        let mut other = Emulator::new();
        let mut other_rom = mock_nds_rom();
        other_rom[0x0C..0x10].copy_from_slice(b"ZZZZ"); // different gamecode
        assert!(other.load_rom(&other_rom));
        other.is_playing = true;
        let reply = other.load_state("0", base);
        assert!(
            reply.contains("different ROM"),
            "a foreign cartridge's state must be refused: {reply}"
        );

        let _ = std::fs::remove_file(&slot);
    }


}

#[cfg(test)]
mod nds_clock_tests {
    use super::{Emulator, EmulatorState};

    fn active_cpus(jit: bool) -> Emulator {
        let mut emu = Emulator::new();
        emu.console_type = crate::ffi::ConsoleType::Nds;
        emu.state = EmulatorState::Gameplay;
        emu.rom_loaded = true;
        emu.nds_arm9.set_jit_enabled(jit);
        emu.nds_arm7.set_jit_enabled(jit);
        // ADD r0,r0,#1; B back to ADD. One increment per four native CPU cycles.
        for (i, instruction) in [0xE280_0001u32, 0xEAFF_FFFD].into_iter().enumerate() {
            emu.nds_mmu.write_word_arm9(0x0200_0000 + i as u32 * 4, instruction);
            emu.nds_mmu.write_word_arm7(0x0380_0000 + i as u32 * 4, instruction);
        }
        emu.nds_arm9.cpu.registers.cpsr = 0xDF;
        emu.nds_arm7.cpu.registers.cpsr = 0xDF;
        emu.nds_arm9.cpu.registers.gpr[15] = 0x0200_0000;
        emu.nds_arm7.cpu.registers.gpr[15] = 0x0380_0000;
        emu.nds_arm9.flush_pipeline(&mut emu.nds_mmu);
        emu.nds_arm7.flush_pipeline(&mut emu.nds_mmu);
        emu.nds_mmu.timers9.control[0] = 0x80;
        emu.nds_mmu.timers7.control[0] = 0x80;
        emu.play();
        emu
    }

    #[test]
    fn nds_fast_forward_presents_one_complete_frame_at_any_scanout_phase() {
        const FRAME: u32 = 560_190;
        const VBLANK: u32 = 2130 * 192;
        // Aligned boot, near VBlank, at VBlank, and one cycle before line zero.
        for phase in [0, 2130 * 191 + 1535, VBLANK, FRAME - 1] {
            for speed in [2.0, 2.5, 5.0] {
                let mut emu = active_cpus(false);
                emu.nds_arm9.cpu.halted = true;
                emu.nds_arm7.cpu.halted = true;
                emu.nds_mmu.set_vcount((phase / 2130) as u16);
                emu.nds_ppu.cycle_accumulator = phase % 2130;
                emu.nds_mmu.arm9_io[2] = 1; // graphics mode, all BG layers disabled
                emu.nds_mmu.arm9_io[0x1002] = 1;
                emu.nds_mmu.arm9_io[0x305] = 0x80; // engine A on top
                emu.nds_mmu.palette_ram[..2].copy_from_slice(&0x001Fu16.to_le_bytes());
                emu.nds_mmu.palette_ram[0x400..0x402].copy_from_slice(&0x03E0u16.to_le_bytes());
                emu.raw_video_buffer.fill(0x4210);
                emu.front_video_buffer.fill(0x1234);
                emu.set_speed(speed);
                emu.tick();

                let frame = emu.get_video_buffer();
                assert!(frame[..256 * 192].iter().all(|&p| p == 0x001F),
                    "top scanlines incomplete: phase={phase} speed={speed}");
                assert!(frame[256 * 192..].iter().all(|&p| p == 0x03E0),
                    "bottom scanlines incomplete: phase={phase} speed={speed}");
                // Exactly one complete composition/present: the old front buffer
                // must remain untouched after becoming the back buffer.
                assert!(emu.raw_video_buffer[emu.video_offset..emu.video_offset + 256 * 384]
                    .iter().all(|&p| p == 0x1234),
                    "extra or partial frame drawn: phase={phase} speed={speed}");
                let budget = Emulator::cycle_budget(FRAME, speed);
                assert_eq!(emu.cpu_cycles, u64::from(budget));
                assert_eq!(emu.nds_ppu.frame_count,
                    (phase + budget + FRAME - VBLANK) / FRAME - (phase + FRAME - VBLANK) / FRAME,
                    "render skipping must preserve every VBlank");
            }
        }
    }

    #[test]
    fn nds_leaving_fast_forward_keeps_the_last_complete_frame() {
        for phase in [0, 2130 * 100 + 17] {
            for speed in [1.0, 1.5] {
                let mut emu = active_cpus(false);
                emu.nds_arm9.cpu.halted = true;
                emu.nds_arm7.cpu.halted = true;
                emu.nds_mmu.set_vcount((phase / 2130) as u16);
                emu.nds_ppu.cycle_accumulator = phase % 2130;
                emu.nds_mmu.arm9_io[2] = 1;
                emu.nds_mmu.arm9_io[0x1002] = 1;
                emu.nds_mmu.arm9_io[0x305] = 0x80;
                emu.nds_mmu.palette_ram[..2].copy_from_slice(&0x001Fu16.to_le_bytes());
                emu.nds_mmu.palette_ram[0x400..0x402].copy_from_slice(&0x001Fu16.to_le_bytes());
                emu.raw_video_buffer.fill(0x4210);
                emu.front_video_buffer.fill(0x1234);
                emu.set_speed(5.0);
                emu.tick();
                assert!(emu.get_video_buffer().iter().all(|&p| p == 0x001F));

                emu.nds_mmu.palette_ram[..2].copy_from_slice(&0x03E0u16.to_le_bytes());
                emu.nds_mmu.palette_ram[0x400..0x402].copy_from_slice(&0x03E0u16.to_le_bytes());
                emu.set_speed(speed);
                emu.tick();
                // With 1.5x and this scanout phase, a second (complete) frame
                // may already fit. Either complete image is valid; a mixture is not.
                let first = emu.get_video_buffer()[0];
                assert!(first == 0x001F || first == 0x03E0);
                assert!(emu.get_video_buffer().iter().all(|&p| p == first),
                    "partial frame on speed transition: phase={phase} speed={speed}");
                emu.tick();
                assert!(emu.get_video_buffer().iter().all(|&p| p == 0x03E0),
                    "continuous rendering did not recover: phase={phase} speed={speed}");
            }
        }
    }

    #[test]
    fn nds_arm9_observes_every_vcount_in_one_frame() {
        let mut emu = active_cpus(false);
        emu.nds_arm7.cpu.halted = true;
        // LDRH r0,[r1] (VCOUNT); STRB r3,[r2,r0] (seen[VCOUNT]=1); B back.
        for (i, instruction) in [0xE1D1_00B0u32, 0xE7C2_3000, 0xEAFF_FFFC]
            .into_iter().enumerate()
        {
            emu.nds_mmu.write_word_arm9(0x0200_0000 + i as u32 * 4, instruction);
        }
        emu.nds_arm9.cpu.registers.gpr[1] = 0x0400_0006;
        emu.nds_arm9.cpu.registers.gpr[2] = 0x0200_1000;
        emu.nds_arm9.cpu.registers.gpr[3] = 1;
        emu.nds_arm9.cpu.registers.gpr[15] = 0x0200_0000;
        emu.nds_arm9.flush_pipeline(&mut emu.nds_mmu);
        emu.set_speed(1.0);
        emu.tick();

        let missed: Vec<_> = (0..263)
            .filter(|&line| emu.nds_mmu.main_ram[0x1000 + line] != 1)
            .collect();
        assert!(missed.is_empty(), "peripheral updates skipped observable VCOUNT values: {missed:?}");
        assert_eq!(emu.cpu_cycles, 560_190);
        assert_eq!(emu.nds_ppu.frame_count, 1);
    }

    #[test]
    fn nds_active_cpu_clocks_match_bus_and_speed() {
        for jit in [false, true] {
            let mut emu = active_cpus(jit);
            let mut bus = 0u64;
            // Fractional budgets also exercise odd ARM9 cycles and instruction overshoot.
            for speed in [0.05, 1.0, 5.0, 0.05] {
                emu.set_speed(speed);
                bus += Emulator::cycle_budget(560_190, speed) as u64;
                emu.tick();
                assert_eq!(emu.cpu_cycles, bus, "peripherals must receive the exact budget");
                let clocks9 = bus * 2 + emu.nds_arm9_ahead as u64;
                let clocks7 = bus + emu.nds_arm7_ahead as u64;
                assert_eq!(emu.nds_arm9.cpu.registers.gpr[0] as u64, clocks9.div_ceil(4),
                    "ARM9 must execute at twice the bus clock (JIT={jit}, speed={speed})");
                assert_eq!(emu.nds_arm7.cpu.registers.gpr[0] as u64, clocks7.div_ceil(4),
                    "ARM7 must execute at the bus clock (JIT={jit}, speed={speed})");
                assert_eq!(emu.nds_mmu.arm7_cycles_run, clocks7);
                assert_eq!(emu.nds_mmu.timers9.counter[0], bus as u16);
                assert_eq!(emu.nds_mmu.timers7.counter[0], bus as u16);
                assert_eq!(emu.nds_ppu.cycle_accumulator as u64, bus % 2130);
            }
        }
    }

    #[test]
    fn nds_tick_without_video_preserves_emulation_and_next_complete_frame() {
        const FRAME: u64 = 560_190;
        let (mut skipped, mut control) = (active_cpus(false), active_cpus(false));
        for emu in [&mut skipped, &mut control] {
            // Both CPUs update RAM while the PPU advances, even without pixels.
            for (i, instruction) in [0xE280_0001u32, 0xE581_0000, 0xEAFF_FFFC]
                .into_iter().enumerate()
            {
                emu.nds_mmu.write_word_arm9(0x0200_0000 + i as u32 * 4, instruction);
                emu.nds_mmu.write_word_arm7(0x0380_0000 + i as u32 * 4, instruction);
            }
            emu.nds_arm9.cpu.registers.gpr[1] = 0x0200_0100;
            emu.nds_arm7.cpu.registers.gpr[1] = 0x0380_0100;
            emu.nds_arm9.cpu.registers.gpr[15] = 0x0200_0000;
            emu.nds_arm7.cpu.registers.gpr[15] = 0x0380_0000;
            emu.nds_arm9.flush_pipeline(&mut emu.nds_mmu);
            emu.nds_arm7.flush_pipeline(&mut emu.nds_mmu);
            emu.nds_mmu.arm9_io[2] = 1;
            emu.nds_mmu.arm9_io[0x1002] = 1;
            emu.nds_mmu.arm9_io[0x305] = 0x80;
            emu.nds_mmu.palette_ram[..2].copy_from_slice(&0x001Fu16.to_le_bytes());
            emu.nds_mmu.palette_ram[0x400..0x402].copy_from_slice(&0x03E0u16.to_le_bytes());
            emu.raw_video_buffer.fill(0x4210);
            emu.front_video_buffer.fill(0x1234);
            emu.set_speed(5.0);
        }
        for step in 1..=2 {
            skipped.tick_with_video(step == 2);
            control.tick();
            assert_eq!(skipped.cpu_cycles, step * 5 * FRAME);
            assert_eq!(skipped.cpu_cycles, control.cpu_cycles);
            assert_eq!(skipped.nds_ppu.frame_count as u64, step * 5);
            assert_eq!(skipped.nds_ppu.cycle_accumulator, control.nds_ppu.cycle_accumulator);
            assert_eq!(skipped.nds_arm9.cpu.registers.gpr, control.nds_arm9.cpu.registers.gpr);
            assert_eq!(skipped.nds_arm7.cpu.registers.gpr, control.nds_arm7.cpu.registers.gpr);
            assert_eq!(skipped.nds_mmu.main_ram, control.nds_mmu.main_ram);
            assert_eq!(skipped.nds_mmu.shared_wram, control.nds_mmu.shared_wram);
            assert_eq!(skipped.nds_mmu.arm7_wram, control.nds_mmu.arm7_wram);
            assert_ne!(&skipped.nds_mmu.main_ram[0x100..0x104], &[0; 4]);
            assert_ne!(&skipped.nds_mmu.arm7_wram[0x100..0x104], &[0; 4]);
            assert_eq!(skipped.nds_mmu.timers9.counter, control.nds_mmu.timers9.counter);
            assert_eq!(skipped.nds_mmu.timers7.counter, control.nds_mmu.timers7.counter);
            assert!(!skipped.get_audio_buffer().is_empty());
            assert_eq!(skipped.get_audio_buffer(), control.get_audio_buffer());
            if step == 1 {
                assert_eq!(skipped.rendered_frames, 0);
                assert!(skipped.get_video_buffer().iter().all(|&p| p == 0x1234));
            }
        }
        assert_eq!(skipped.rendered_frames, 1);
        assert_eq!(control.rendered_frames, 2);
        assert_eq!(skipped.get_video_buffer(), control.get_video_buffer());
        assert!(skipped.get_video_buffer()[..256 * 192].iter().all(|&p| p == 0x001F));
        assert!(skipped.get_video_buffer()[256 * 192..].iter().all(|&p| p == 0x03E0));
    }

    #[test]
    fn nds_ipc_yields_conserve_both_cpu_clocks() {
        for jit in [false, true] {
            let mut emu = active_cpus(jit);
            // ADD; STR to IPCSYNC; B. Seven native clocks per increment;
            // both CPUs yield on every store, often between bus clock edges.
            for (i, instruction) in [0xE280_0001u32, 0xE581_0000, 0xEAFF_FFFC]
                .into_iter().enumerate()
            {
                emu.nds_mmu.write_word_arm9(0x0200_0000 + i as u32 * 4, instruction);
                emu.nds_mmu.write_word_arm7(0x0380_0000 + i as u32 * 4, instruction);
            }
            emu.nds_arm9.cpu.registers.gpr[1] = 0x0400_0180;
            emu.nds_arm7.cpu.registers.gpr[1] = 0x0400_0180;
            emu.nds_arm9.cpu.registers.gpr[15] = 0x0200_0000;
            emu.nds_arm7.cpu.registers.gpr[15] = 0x0380_0000;
            emu.nds_arm9.flush_pipeline(&mut emu.nds_mmu);
            emu.nds_arm7.flush_pipeline(&mut emu.nds_mmu);
            emu.set_speed(0.05);
            for _ in 0..3 {
                emu.tick();
                let clocks9 = emu.cpu_cycles * 2 + emu.nds_arm9_ahead as u64;
                let clocks7 = emu.cpu_cycles + emu.nds_arm7_ahead as u64;
                assert_eq!(emu.nds_arm9.cpu.registers.gpr[0] as u64, clocks9.div_ceil(7));
                assert_eq!(emu.nds_arm7.cpu.registers.gpr[0] as u64, clocks7.div_ceil(7));
                assert_eq!(emu.nds_mmu.arm7_cycles_run, clocks7);
            }
        }
    }

    fn snapshot(emu: &mut Emulator) -> Vec<u8> {
        let mut writer = crate::snapshot::Writer::default();
        emu.snap_nds(&mut writer);
        writer.out
    }

    #[test]
    fn nds_snapshot_load_keeps_front_until_back_is_complete() {
        for phase in [0, 2130 * 100 + 17] {
            for speed in [1.0, 1.5, 5.0] {
                let mut emu = active_cpus(false);
                emu.nds_arm9.cpu.halted = true;
                emu.nds_arm7.cpu.halted = true;
                emu.nds_mmu.set_vcount((phase / 2130) as u16);
                emu.nds_ppu.cycle_accumulator = phase % 2130;
                emu.nds_mmu.arm9_io[2] = 1;
                emu.nds_mmu.arm9_io[0x1002] = 1;
                emu.nds_mmu.arm9_io[0x305] = 0x80;
                emu.nds_mmu.palette_ram[..2].copy_from_slice(&0x03E0u16.to_le_bytes());
                emu.nds_mmu.palette_ram[0x400..0x402].copy_from_slice(&0x03E0u16.to_le_bytes());
                emu.front_video_buffer.fill(0x001F);
                let saved = snapshot(&mut emu);

                emu.raw_video_buffer.fill(0x4210);
                emu.front_video_buffer.fill(0x7C00);
                emu.set_speed(speed);
                emu.nds_discard_next_frame = speed >= 2.0;
                let mut reader = crate::snapshot::Reader::new(&saved);
                emu.snap_nds(&mut reader);
                reader.finish().unwrap();
                assert_eq!(emu.nds_discard_next_frame, speed < 2.0,
                    "loading must replace the previous session's discard state");
                assert!(emu.get_video_buffer().iter().all(|&p| p == 0x001F));

                emu.tick();
                let first = emu.get_video_buffer()[0];
                assert!(first == 0x001F || first == 0x03E0);
                assert!(emu.get_video_buffer().iter().all(|&p| p == first),
                    "partial frame after load: phase={phase} speed={speed}");
                emu.tick();
                assert!(emu.get_video_buffer().iter().all(|&p| p == 0x03E0),
                    "scanout did not recover after load: phase={phase} speed={speed}");
            }
        }
    }

    #[test]
    fn nds_clock_credits_survive_snapshot_and_reset() {
        let mut emu = active_cpus(false);
        emu.set_speed(0.05);
        emu.tick();
        let credits = (emu.nds_arm9_ahead, emu.nds_arm7_ahead);
        assert_ne!(credits, (0, 0), "fixture must exercise instruction overshoot");
        let saved = snapshot(&mut emu);
        emu.tick();
        let expected = snapshot(&mut emu);
        let mut reader = crate::snapshot::Reader::new(&saved);
        emu.snap_nds(&mut reader);
        reader.finish().unwrap();
        assert_eq!((emu.nds_arm9_ahead, emu.nds_arm7_ahead), credits);
        emu.tick();
        assert_eq!(snapshot(&mut emu), expected, "replay must preserve the shared clock phase");
        emu.reset();
        assert_eq!((emu.nds_arm9_ahead, emu.nds_arm7_ahead), (0, 0));
    }

    #[test]
    fn nds_version_two_snapshot_loads_without_clock_credits() {
        // Traverse the actual legacy field list, including nested versioned GX
        // state, instead of assuming version 3 only appends bytes at the end.
        #[derive(Default)]
        struct LegacyWriter(crate::snapshot::Writer);
        impl crate::snapshot::Visitor for LegacyWriter {
            fn version(&self) -> u32 { 2 }
            fn visit_raw(&mut self, bytes: &mut [u8]) { self.0.out.extend_from_slice(bytes); }
            fn loading(&self) -> bool { false }
            fn fail(&mut self, _why: &'static str) {}
            fn error(&self) -> Option<&'static str> { None }
        }
        let mut emu = active_cpus(false);
        emu.set_speed(0.05);
        emu.tick();
        let register = emu.nds_arm9.cpu.registers.gpr[0];
        let mut legacy = LegacyWriter::default();
        emu.snap_nds(&mut legacy);
        let header = crate::snapshot::Header { console: 2, gamecode: [0; 4], rom_len: 0, rom_hash: 0 };
        let mut file = header.wrap(&legacy.0.out);
        file.drain(37..45); // v2 has no ROM fingerprint in its header.
        file[8..12].copy_from_slice(&2u32.to_le_bytes());
        let payload = crate::snapshot::Header::unwrap_payload(&file, &header).unwrap();
        emu.tick();
        let mut reader = crate::snapshot::Reader::with_version(payload, 2);
        emu.snap_nds(&mut reader);
        reader.finish().unwrap();
        assert_eq!(emu.nds_arm9.cpu.registers.gpr[0], register);
        assert_eq!((emu.nds_arm9_ahead, emu.nds_arm7_ahead), (0, 0));
    }
}
