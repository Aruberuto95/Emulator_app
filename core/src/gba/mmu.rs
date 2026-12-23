use crate::cpu_bus::CpuBus;
use crate::gba::apu::GbaApu;
use crate::gba::dma::GbaDma;
use crate::gba::flash::{Flash128, SaveKind};

/// Hardware 128 KB VRAM mirror: `0x18000..=0x1FFFF` mirrors `0x10000..=0x17FFF`.
#[inline]
pub fn vram_offset(off: u32) -> usize {
    let o = (off & 0x1_FFFF) as usize;
    if o >= 0x1_8000 { o - 0x8000 } else { o }
}

#[inline]
fn mirrored_pow2(buf: &[u8], off: u32, mask: u32, n: u32) -> Option<&[u8]> {
    let o = (off & mask) as usize;
    let end = o + n as usize;
    if end <= (mask as usize + 1) { buf.get(o..end) } else { None }
}

#[inline]
fn mirrored_pow2_mut(buf: &mut [u8], off: u32, mask: u32, n: u32) -> Option<&mut [u8]> {
    let o = (off & mask) as usize;
    let end = o + n as usize;
    if end <= (mask as usize + 1) { buf.get_mut(o..end) } else { None }
}

/// Out-of-bounds ROM open-bus halfword value (`addr >> 1`).
#[inline]
fn rom_open_bus_byte(addr: u32) -> u8 {
    let hw = (addr >> 1) as u16;
    ((hw >> ((addr & 1) * 8)) & 0xFF) as u8
}

#[inline]
fn io_write_is_timing_dirty(offset: u32) -> bool {
    matches!(
        offset,
        0x04..=0x05 | 0x60..=0xA7 | 0xB0..=0xDF | 0x100..=0x10F | 0x200..=0x20B | 0x301
    )
}

/// Timer prescaler right-shifts indexed by `TMxCNT_H & 3` (1, 64, 256, 1024).
const TIMER_PRESCALER_SHIFTS: [u32; 4] = [0, 6, 8, 10];

/// Hardware ROM non-sequential waitstates selected by `WAITCNT` bits (4, 3, 2, 1).
const WS_N_TABLE: [u8; 4] = [4, 3, 2, 8];

/// Compute the 16-entry region waitstate tables `(n16, s16, n32, s32)` from `WAITCNT`.
///
/// Entries are indexed by `(addr >> 24) & 0x0F`, matching GBATEK Memory Access
/// Timing (including `0x08..=0x0D` WS0/WS1/WS2 and `0x0E..=0x0F` SRAM).
pub fn compute_waitstate_tables(waitcnt: u16) -> ([u8; 16], [u8; 16], [u8; 16], [u8; 16]) {
    let mut n16 = [0u8; 16];
    let mut s16 = [0u8; 16];
    let mut n32 = [0u8; 16];
    let mut s32 = [0u8; 16];

    // Fixed internal/video bus waitstates (GBATEK):
    // 0x02 EWRAM (16-bit bus): 2 wait 16-bit, 5 wait 32-bit
    n16[0x02] = 2;
    s16[0x02] = 2;
    n32[0x02] = 5;
    s32[0x02] = 5;
    // 0x05 Palette, 0x06 VRAM (16-bit bus): 0 wait 16-bit, 1 wait 32-bit
    for r in [0x05usize, 0x06] {
        n32[r] = 1;
        s32[r] = 1;
    }

    // Wait State 0 (0x08..=0x09), Wait State 1 (0x0A..=0x0B), Wait State 2 (0x0C..=0x0D)
    let sram_ws = WS_N_TABLE[(waitcnt & 0x03) as usize];
    let ws_cfg = [
        (0x08usize, 0x09usize, WS_N_TABLE[((waitcnt >> 2) & 0x03) as usize], if (waitcnt & 0x0010) != 0 { 1u8 } else { 2u8 }),
        (0x0Ausize, 0x0Busize, WS_N_TABLE[((waitcnt >> 5) & 0x03) as usize], if (waitcnt & 0x0080) != 0 { 1u8 } else { 4u8 }),
        (0x0Cusize, 0x0Dusize, WS_N_TABLE[((waitcnt >> 8) & 0x03) as usize], if (waitcnt & 0x0400) != 0 { 1u8 } else { 8u8 }),
    ];
    for (r0, r1, wn, ws) in ws_cfg {
        // 32-bit Game Pak access = 16-bit N/S + 16-bit S + 1 bus cycle.
        let n32_val = wn + ws + 1;
        let s32_val = ws + ws + 1;
        n16[r0] = wn;
        n16[r1] = wn;
        s16[r0] = ws;
        s16[r1] = ws;
        n32[r0] = n32_val;
        n32[r1] = n32_val;
        s32[r0] = s32_val;
        s32[r1] = s32_val;
    }
    for r in [0x0Eusize, 0x0F] {
        n16[r] = sram_ws;
        s16[r] = sram_ws;
        n32[r] = sram_ws;
        s32[r] = sram_ws;
    }
    (n16, s16, n32, s32)
}

#[derive(Clone)]
pub struct GbaTimer {
    pub counter: u16,
    pub reload: u16,
    pub control: u16,
    pub cycle_accumulator: u32,
    pub overflowed: bool,
}

impl Default for GbaTimer {
    fn default() -> Self {
        Self::new()
    }
}

impl GbaTimer {
    pub fn new() -> Self {
        Self {
            counter: 0,
            reload: 0,
            control: 0,
            cycle_accumulator: 0,
            overflowed: false,
        }
    }

    #[inline]
    pub fn get_prescaler(&self) -> u32 {
        1u32 << TIMER_PRESCALER_SHIFTS[(self.control & 3) as usize]
    }

    #[inline]
    pub fn prescaler_shift(&self) -> u32 {
        TIMER_PRESCALER_SHIFTS[(self.control & 3) as usize]
    }
}

pub struct GbaMmu {
    pub bios: Vec<u8>,
    pub ewram: Vec<u8>,
    pub iwram: Vec<u8>,
    pub palette_ram: [u8; 1024],
    pub vram: Vec<u8>,
    pub oam: [u8; 1024],
    pub rom: Vec<u8>,

    pub flash: Flash128,
    pub apu: GbaApu,
    pub dma: GbaDma,
    pub timers: [GbaTimer; 4],

    pub io: [u8; 1024],
    pub waitcnt: u16,
    cached_waitcnt: u16,
    /// Precomputed 16-entry region waitstate LUTs indexed by `(addr >> 24) & 0x0F`.
    pub wait_n16: [u8; 16],
    pub wait_s16: [u8; 16],
    pub wait_n32: [u8; 16],
    pub wait_s32: [u8; 16],
    pub ie: u16,
    pub r_if: u16,
    pub ime: u32,

    pub bios_protected: bool,
    pub last_bios_read: u32,

    dma_prev_vblank: bool,
    dma_prev_hblank: bool,
    pub dbg_dma_trigger: [u64; 4],
    pub dbg_hblank_dma_vcount_min: u8,
    pub dbg_hblank_dma_vcount_max: u8,
    pub dbg_frames: u64,

    pub pending_cycles: u32,
    pub io_dirty: bool,
    /// Bit 0 = BG2X/Y written, bit 1 = BG3X/Y written (consumed by `GbaPpu`).
    pub bg_affine_dirty: u8,
    /// Monotonic counter bumped on every OAM write (keys `GbaPpu` scanline OAM buckets).
    pub oam_version: u32,

    last_cps_key: (u32, u64),
    cached_cps: u32,

    pub rom_path: std::path::PathBuf,
    pub base_dir: std::path::PathBuf,
}

impl GbaMmu {
    pub fn new(rom_data: Vec<u8>) -> Self {
        let mut bios = vec![0u8; 16384];
        // Canonical BIOS IRQ dispatcher at 0x18 -> game handler at [0x03FFFFFC].
        const IRQ_HANDLER: [u32; 6] = [
            0xE92D_500F, 0xE3A0_0301, 0xE28F_E000, 0xE510_F004, 0xE8BD_500F, 0xE25E_F004,
        ];
        for (i, word) in IRQ_HANDLER.iter().enumerate() {
            bios[0x18 + i * 4..0x18 + i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }

        let mut io = [0u8; 1024];
        io[0] = 0x80; // DISPCNT forced blank at BIOS handoff
        io[0x21] = 0x01; // BG2PA = 1.0
        io[0x27] = 0x01; // BG2PD = 1.0
        io[0x31] = 0x01; // BG3PA = 1.0
        io[0x37] = 0x01; // BG3PD = 1.0
        io[0x88] = 0x00; // SOUNDBIAS = 0x0200
        io[0x89] = 0x02;

        let flash = Flash128::for_rom(&rom_data);
        let (wait_n16, wait_s16, wait_n32, wait_s32) = compute_waitstate_tables(0);
        Self {
            bios,
            ewram: vec![0u8; 256 * 1024],
            iwram: vec![0u8; 32 * 1024],
            palette_ram: [0u8; 1024],
            vram: vec![0u8; 96 * 1024],
            oam: [0u8; 1024],
            rom: rom_data,
            flash,
            apu: GbaApu::new(),
            dma: GbaDma::new(),
            timers: [GbaTimer::new(), GbaTimer::new(), GbaTimer::new(), GbaTimer::new()],
            io,
            waitcnt: 0,
            cached_waitcnt: 0,
            wait_n16,
            wait_s16,
            wait_n32,
            wait_s32,
            ie: 0,
            r_if: 0,
            ime: 0,
            bios_protected: false,
            last_bios_read: 0xE129_F000,
            dma_prev_vblank: false,
            dma_prev_hblank: false,
            dbg_dma_trigger: [0; 4],
            dbg_hblank_dma_vcount_min: 255,
            dbg_hblank_dma_vcount_max: 0,
            dbg_frames: 0,
            pending_cycles: 0,
            io_dirty: false,
            bg_affine_dirty: 0x03,
            oam_version: 1,
            last_cps_key: (0, 0),
            cached_cps: 380,
            rom_path: std::path::PathBuf::new(),
            base_dir: std::path::PathBuf::new(),
        }
    }

    /// Recompute region waitstate tables from `self.waitcnt`.
    #[inline]
    pub fn update_waitstate_tables(&mut self) {
        let (n16, s16, n32, s32) = compute_waitstate_tables(self.waitcnt);
        self.wait_n16 = n16;
        self.wait_s16 = s16;
        self.wait_n32 = n32;
        self.wait_s32 = s32;
        self.cached_waitcnt = self.waitcnt;
    }

    #[inline(always)]
    fn sync_waitstate_tables(&mut self) {
        if self.cached_waitcnt != self.waitcnt {
            self.update_waitstate_tables();
        }
    }

    /// O(1) non-sequential 16-bit waitstate lookup for `addr`.
    #[inline(always)]
    pub fn waitstates_n16(&mut self, addr: u32) -> u8 {
        self.sync_waitstate_tables();
        self.wait_n16[((addr >> 24) & 0x0F) as usize]
    }

    /// O(1) sequential 16-bit waitstate lookup for `addr`.
    #[inline(always)]
    pub fn waitstates_s16(&mut self, addr: u32) -> u8 {
        self.sync_waitstate_tables();
        self.wait_s16[((addr >> 24) & 0x0F) as usize]
    }

    /// O(1) non-sequential 32-bit waitstate lookup for `addr`.
    #[inline(always)]
    pub fn waitstates_n32(&mut self, addr: u32) -> u8 {
        self.sync_waitstate_tables();
        self.wait_n32[((addr >> 24) & 0x0F) as usize]
    }

    /// O(1) sequential 32-bit waitstate lookup for `addr`.
    #[inline(always)]
    pub fn waitstates_s32(&mut self, addr: u32) -> u8 {
        self.sync_waitstate_tables();
        self.wait_s32[((addr >> 24) & 0x0F) as usize]
    }

    #[inline(always)]
    pub fn bump_oam_version(&mut self) {
        self.oam_version = self.oam_version.wrapping_add(1);
    }

    #[inline]
    pub fn trigger_interrupt(&mut self, interrupt_bit: u16) {
        self.r_if |= interrupt_bit;
    }

    #[inline]
    fn timer_cycles_to_overflow(&self, i: usize) -> Option<u32> {
        let t = &self.timers[i];
        if (t.control & 0x0080) == 0 || (t.control & 0x0004) != 0 {
            return None;
        }
        let prescaler = t.get_prescaler();
        let to_next = if prescaler > t.cycle_accumulator {
            prescaler - t.cycle_accumulator
        } else {
            1
        };
        let ticks_to_ovf = 0x10000 - t.counter as u32;
        Some(to_next + (ticks_to_ovf - 1) * prescaler)
    }

    #[inline]
    fn next_timer_overflow(&self) -> Option<u32> {
        if ((self.timers[0].control
            | self.timers[1].control
            | self.timers[2].control
            | self.timers[3].control)
            & 0x0080)
            == 0
        {
            return None;
        }
        let mut min_ovf: Option<u32> = None;
        for i in 0..4 {
            if let Some(c) = self.timer_cycles_to_overflow(i) {
                min_ovf = Some(min_ovf.map_or(c, |m| m.min(c)));
            }
        }
        min_ovf
    }

    pub fn cycles_to_next_event(&self, ppu: &crate::gba::ppu::GbaPpu, speed: f32) -> u32 {
        let mut next = ppu.cycles_to_next_boundary();
        if let Some(c) = self.next_timer_overflow() {
            next = next.min(c);
        }
        // Only clamp batches to APU frame-sequencer/sample boundaries when audio mixing
        // is actually active; during fast-forward skipped frames or powered-off sound,
        // timers and PPU boundaries alone govern observable events.
        if !self.apu.skip_audio_mix && (self.apu.soundcnt_x & 0x80) != 0 {
            next = next.min(self.apu.cycles_to_next_frame_seq());
            let out_hz = self.apu.resampler.output_hz();
            let cps = if self.last_cps_key == (speed.to_bits(), out_hz.to_bits()) {
                self.cached_cps
            } else {
                ((16_777_216.0 * speed as f64) / out_hz) as u32
            };
            next = next.min(cps.max(1));
        }
        next.max(1)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tick_system_components(
        &mut self,
        elapsed: u32,
        video_slice: &mut [u16],
        audio_buf: &mut [i16],
        audio_off: usize,
        speed: f32,
        ppu: &mut crate::gba::ppu::GbaPpu,
        is_render_tick: bool,
    ) {
        let out_hz = self.apu.resampler.output_hz();
        let key = (speed.to_bits(), out_hz.to_bits());
        if self.last_cps_key != key {
            self.cached_cps = ((16_777_216.0 * speed as f64) / out_hz).max(1.0) as u32;
            self.last_cps_key = key;
        }

        let mut remaining = elapsed;
        while remaining > 0 {
            let step = match self.next_timer_overflow() {
                Some(c) => remaining.min(c).max(1),
                None => remaining,
            };

            // APU strictly before timers so overflow pops take effect on the overflow cycle.
            self.apu.tick(step, audio_buf, audio_off, speed);
            self.tick_timers(step);
            ppu.tick(step, self, video_slice, is_render_tick);
            self.process_dmas();

            remaining -= step;
        }
    }

    /// O(1) timer advancement (step is already clamped to the earliest overflow).
    fn tick_timers(&mut self, elapsed: u32) {
        // Fast skip when no timer is enabled.
        if ((self.timers[0].control
            | self.timers[1].control
            | self.timers[2].control
            | self.timers[3].control)
            & 0x0080)
            == 0
        {
            return;
        }
        let mut overflow_signals = [false; 4];
        for i in 0..4 {
            let ctrl = self.timers[i].control;
            if (ctrl & 0x0080) == 0 {
                self.timers[i].overflowed = false;
                continue;
            }
            let ticks = if (ctrl & 0x0004) != 0 {
                (i > 0 && overflow_signals[i - 1]) as u32
            } else {
                let acc = self.timers[i].cycle_accumulator + elapsed;
                let sh = TIMER_PRESCALER_SHIFTS[(ctrl & 3) as usize];
                self.timers[i].cycle_accumulator = acc & ((1u32 << sh) - 1);
                acc >> sh
            };
            if ticks == 0 {
                self.timers[i].overflowed = false;
                continue;
            }
            let sum = self.timers[i].counter as u32 + ticks;
            if sum >= 0x1_0000 {
                let reload = self.timers[i].reload as u32;
                let period = (0x1_0000 - reload).max(1);
                let extra = sum - 0x1_0000;
                self.timers[i].counter = (reload + extra % period) as u16;
                self.timers[i].overflowed = true;
                overflow_signals[i] = true;
                self.apu.on_timer_overflow(i);
                if (ctrl & 0x0040) != 0 {
                    self.trigger_interrupt(1 << (3 + i));
                }
            } else {
                self.timers[i].counter = sum as u16;
                self.timers[i].overflowed = false;
            }
        }
    }

    fn process_dmas(&mut self) {
        let dispstat_lo = self.io[4];
        let vblank = (dispstat_lo & 0x01) != 0;
        let hblank = (dispstat_lo & 0x02) != 0;
        let vblank_edge = vblank && !self.dma_prev_vblank;
        let hblank_edge = hblank && !self.dma_prev_hblank;
        self.dma_prev_vblank = vblank;
        self.dma_prev_hblank = hblank;

        if !self.dma.channels[0].active
            && !self.dma.channels[1].active
            && !self.dma.channels[2].active
            && !self.dma.channels[3].active
            && !self.apu.dma_request_a
            && !self.apu.dma_request_b
        {
            return;
        }

        for ch in 0..4 {
            if !self.dma.channels[ch].active {
                continue;
            }
            let timing = (self.dma.channels[ch].control >> 12) & 3;
            let trigger = match timing {
                0 => true,
                1 => vblank_edge,
                2 => hblank_edge && self.io[6] < 160,
                _ => {
                    if ch == 1 || ch == 2 {
                        match self.dma.channels[ch].dad & !3 {
                            0x0400_00A0 if self.apu.dma_request_a => {
                                self.apu.dma_request_a = false;
                                true
                            }
                            0x0400_00A4 if self.apu.dma_request_b => {
                                self.apu.dma_request_b = false;
                                true
                            }
                            _ => false,
                        }
                    } else {
                        false
                    }
                }
            };

            if trigger {
                self.dbg_dma_trigger[timing as usize] += 1;
                if timing == 2 {
                    let vc = self.io[6];
                    self.dbg_hblank_dma_vcount_min = self.dbg_hblank_dma_vcount_min.min(vc);
                    self.dbg_hblank_dma_vcount_max = self.dbg_hblank_dma_vcount_max.max(vc);
                }
                self.execute_dma_channel(ch);
            }
        }
    }

    #[inline]
    fn is_eeprom_addr(&self, addr: u32) -> bool {
        self.flash.kind == SaveKind::Eeprom
            && (addr >> 24) == 0x0D
            && (self.rom.len() <= 16 * 1024 * 1024 || (addr & 0x00FF_FFFF) >= 0x00FF_FF00)
    }

    fn execute_dma_channel(&mut self, ch: usize) {
        let ctrl = self.dma.channels[ch].control;
        let dest_ctrl = (ctrl >> 5) & 3;
        let src_ctrl = (ctrl >> 7) & 3;
        let repeat = (ctrl & 0x0200) != 0;
        let timing = (ctrl >> 12) & 3;
        let is_fifo = timing == 3 && (ch == 1 || ch == 2);
        let is_32bit = is_fifo || (ctrl & 0x0400) != 0;
        let unit_bytes = if is_32bit { 4u32 } else { 2u32 };
        let count = if is_fifo { 4 } else { self.dma.channels[ch].cur_count };

        // Fast-path: DMA3 EEPROM serial transfer.
        if ch == 3 && !is_fifo && !is_32bit && count <= 96 {
            let src = self.dma.channels[3].cur_src;
            let dst = self.dma.channels[3].cur_dest;
            if self.is_eeprom_addr(dst) {
                let mut bits = [0u16; 96];
                for (i, slot) in bits[..count as usize].iter_mut().enumerate() {
                    *slot = self.read_halfword(src.wrapping_add(i as u32 * 2));
                }
                self.flash.eeprom_dma_write(&bits[..count as usize]);
                self.finish_dma_channel(ch, dest_ctrl, repeat, timing);
                return;
            } else if self.is_eeprom_addr(src) {
                for i in 0..count {
                    let b = self.flash.eeprom_read_bit();
                    self.write_halfword(dst.wrapping_add(i * 2), b);
                }
                self.finish_dma_channel(ch, dest_ctrl, repeat, timing);
                return;
            }
        }

        // Fast-path: direct slice copy for forward DMA between contiguous RAM/ROM/VRAM regions
        // (including same-region non-overlapping bursts via `copy_within`).
        let src0 = self.dma.channels[ch].cur_src;
        let dst0 = self.dma.channels[ch].cur_dest;
        let total_bytes = count.saturating_mul(unit_bytes);
        if !is_fifo
            && src_ctrl == 0
            && (dest_ctrl == 0 || dest_ctrl == 3)
            && self.dma_copy_contiguous(src0, dst0, total_bytes)
        {
            self.dma.channels[ch].cur_src = src0.wrapping_add(total_bytes);
            self.dma.channels[ch].cur_dest = dst0.wrapping_add(total_bytes);
            self.finish_dma_channel(ch, dest_ctrl, repeat, timing);
            return;
        }

        for _ in 0..count {
            let s = self.dma.channels[ch].cur_src;
            let d = self.dma.channels[ch].cur_dest;
            if is_32bit {
                let val = self.read_word(s);
                self.write_word(d, val);
            } else {
                let val = self.read_halfword(s);
                self.write_halfword(d, val);
            }
            match src_ctrl {
                0 => self.dma.channels[ch].cur_src = s.wrapping_add(unit_bytes),
                1 => self.dma.channels[ch].cur_src = s.wrapping_sub(unit_bytes),
                _ => {}
            }
            if !is_fifo {
                match dest_ctrl {
                    0 | 3 => self.dma.channels[ch].cur_dest = d.wrapping_add(unit_bytes),
                    1 => self.dma.channels[ch].cur_dest = d.wrapping_sub(unit_bytes),
                    _ => {}
                }
            }
        }
        self.finish_dma_channel(ch, dest_ctrl, repeat, timing);
    }

    #[inline]
    fn finish_dma_channel(&mut self, ch: usize, dest_ctrl: u16, repeat: bool, timing: u16) {
        if (self.dma.channels[ch].control & 0x4000) != 0 {
            self.trigger_interrupt(1 << (8 + ch));
        }
        if repeat && timing != 0 {
            // Re-apply 0 -> max count rule on repeat reload.
            self.dma.channels[ch].cur_count = self.dma.channels[ch].effective_count(ch);
            if dest_ctrl == 3 {
                let dst_mask = if ch == 3 { 0x0FFF_FFFF } else { 0x07FF_FFFF };
                self.dma.channels[ch].cur_dest = self.dma.channels[ch].dad & dst_mask;
            }
        } else {
            self.dma.channels[ch].control &= !0x8000;
            self.dma.channels[ch].active = false;
        }
    }

    fn dma_copy_contiguous(&mut self, src: u32, dst: u32, bytes: u32) -> bool {
        let s_reg = (src >> 24) & 0x0F;
        let d_reg = (dst >> 24) & 0x0F;
        let s_off = src & 0x00FF_FFFF;
        let d_off = dst & 0x00FF_FFFF;
        let n = bytes as usize;
        if n == 0 {
            return false;
        }
        // Compute (offset, len) bounds safely first, then copy directly between disjoint fields
        // or via `copy_within` for non-overlapping same-region bursts.
        let s_range = match s_reg {
            0x02 => mirrored_pow2(&self.ewram, s_off, 0x3_FFFF, bytes).map(|_| (s_off & 0x3_FFFF) as usize),
            0x03 => mirrored_pow2(&self.iwram, s_off, 0x7FFF, bytes).map(|_| (s_off & 0x7FFF) as usize),
            0x05 => mirrored_pow2(&self.palette_ram, s_off, 0x3FF, bytes).map(|_| (s_off & 0x3FF) as usize),
            0x06 => {
                let o = vram_offset(s_off);
                if o + n <= 0x1_8000 { Some(o) } else { None }
            }
            0x07 => mirrored_pow2(&self.oam, s_off, 0x3FF, bytes).map(|_| (s_off & 0x3FF) as usize),
            0x08..=0x0D if !self.is_eeprom_addr(src) && (s_off as usize).saturating_add(n) <= self.rom.len() => {
                Some(s_off as usize)
            }
            _ => None,
        };
        let Some(so) = s_range else { return false };
        let d_range = match d_reg {
            0x02 => mirrored_pow2(&self.ewram, d_off, 0x3_FFFF, bytes).map(|_| (d_off & 0x3_FFFF) as usize),
            0x03 => mirrored_pow2(&self.iwram, d_off, 0x7FFF, bytes).map(|_| (d_off & 0x7FFF) as usize),
            0x05 => mirrored_pow2(&self.palette_ram, d_off, 0x3FF, bytes).map(|_| (d_off & 0x3FF) as usize),
            0x06 => {
                let o = vram_offset(d_off);
                if o + n <= 0x1_8000 { Some(o) } else { None }
            }
            0x07 => mirrored_pow2(&self.oam, d_off, 0x3FF, bytes).map(|_| (d_off & 0x3FF) as usize),
            _ => None,
        };
        let Some(doff) = d_range else { return false };

        if s_reg == d_reg {
            // Forward `copy_within` is exact when source and destination do not overlap
            // (and when `doff <= so`); overlapping forward `doff > so` requires word-by-word
            // order so later reads observe newly written values.
            if doff > so && doff < so + n {
                return false;
            }
            match s_reg {
                0x02 => self.ewram.copy_within(so..so + n, doff),
                0x03 => self.iwram.copy_within(so..so + n, doff),
                0x05 => self.palette_ram.copy_within(so..so + n, doff),
                0x06 => self.vram.copy_within(so..so + n, doff),
                0x07 => {
                    self.oam.copy_within(so..so + n, doff);
                    self.bump_oam_version();
                }
                _ => return false,
            }
            return true;
        }

        macro_rules! copy_to {
            ($src:expr) => {
                match d_reg {
                    0x02 => { self.ewram[doff..doff + n].copy_from_slice($src); true }
                    0x03 => { self.iwram[doff..doff + n].copy_from_slice($src); true }
                    0x05 => { self.palette_ram[doff..doff + n].copy_from_slice($src); true }
                    0x06 => { self.vram[doff..doff + n].copy_from_slice($src); true }
                    0x07 => {
                        self.oam[doff..doff + n].copy_from_slice($src);
                        self.bump_oam_version();
                        true
                    }
                    _ => false,
                }
            };
        }
        match s_reg {
            0x02 => match d_reg {
                0x03 => { self.iwram[doff..doff + n].copy_from_slice(&self.ewram[so..so + n]); true }
                0x05 => { self.palette_ram[doff..doff + n].copy_from_slice(&self.ewram[so..so + n]); true }
                0x06 => { self.vram[doff..doff + n].copy_from_slice(&self.ewram[so..so + n]); true }
                0x07 => {
                    self.oam[doff..doff + n].copy_from_slice(&self.ewram[so..so + n]);
                    self.bump_oam_version();
                    true
                }
                _ => false,
            },
            0x03 => match d_reg {
                0x02 => { self.ewram[doff..doff + n].copy_from_slice(&self.iwram[so..so + n]); true }
                0x05 => { self.palette_ram[doff..doff + n].copy_from_slice(&self.iwram[so..so + n]); true }
                0x06 => { self.vram[doff..doff + n].copy_from_slice(&self.iwram[so..so + n]); true }
                0x07 => {
                    self.oam[doff..doff + n].copy_from_slice(&self.iwram[so..so + n]);
                    self.bump_oam_version();
                    true
                }
                _ => false,
            },
            0x05 => match d_reg {
                0x02 => { self.ewram[doff..doff + n].copy_from_slice(&self.palette_ram[so..so + n]); true }
                0x03 => { self.iwram[doff..doff + n].copy_from_slice(&self.palette_ram[so..so + n]); true }
                0x06 => { self.vram[doff..doff + n].copy_from_slice(&self.palette_ram[so..so + n]); true }
                0x07 => {
                    self.oam[doff..doff + n].copy_from_slice(&self.palette_ram[so..so + n]);
                    self.bump_oam_version();
                    true
                }
                _ => false,
            },
            0x06 => match d_reg {
                0x02 => { self.ewram[doff..doff + n].copy_from_slice(&self.vram[so..so + n]); true }
                0x03 => { self.iwram[doff..doff + n].copy_from_slice(&self.vram[so..so + n]); true }
                0x05 => { self.palette_ram[doff..doff + n].copy_from_slice(&self.vram[so..so + n]); true }
                0x07 => {
                    self.oam[doff..doff + n].copy_from_slice(&self.vram[so..so + n]);
                    self.bump_oam_version();
                    true
                }
                _ => false,
            },
            0x07 => match d_reg {
                0x02 => { self.ewram[doff..doff + n].copy_from_slice(&self.oam[so..so + n]); true }
                0x03 => { self.iwram[doff..doff + n].copy_from_slice(&self.oam[so..so + n]); true }
                0x05 => { self.palette_ram[doff..doff + n].copy_from_slice(&self.oam[so..so + n]); true }
                0x06 => { self.vram[doff..doff + n].copy_from_slice(&self.oam[so..so + n]); true }
                _ => false,
            },
            0x08..=0x0D => copy_to!(&self.rom[so..so + n]),
            _ => false,
        }
    }

    // --- Memory Read/Write Operations ---

    #[inline]
    pub fn set_vcount(&mut self, vcount: u16) {
        self.io[0x06] = (vcount & 0xFF) as u8;
        self.io[0x07] = ((vcount >> 8) & 0xFF) as u8;
    }

    pub fn read_byte(&self, address: u32) -> u8 {
        let region = (address >> 24) & 0x0F;
        let offset = address & 0x00FF_FFFF;

        match region {
            0x00 => {
                if offset < 16384 {
                    if self.bios_protected {
                        ((self.last_bios_read >> ((address & 3) * 8)) & 0xFF) as u8
                    } else {
                        self.bios[offset as usize]
                    }
                } else {
                    0
                }
            }
            0x02 => self.ewram[(offset & 0x3_FFFF) as usize],
            0x03 => self.iwram[(offset & 0x7FFF) as usize],
            0x04 => {
                if offset < 1024 {
                    match offset {
                        0xA0..=0xA7 => 0,
                        0x82..=0x85 => self.apu.read_register(offset),
                        0x90..=0x9F => self.apu.read_wave_ram(offset),
                        0x100 | 0x101 | 0x104 | 0x105 | 0x108 | 0x109 | 0x10C | 0x10D => {
                            let idx = ((offset - 0x100) / 4) as usize;
                            let shift = (offset & 0x1) * 8;
                            let t = &self.timers[idx];
                            let counter = if (t.control & 0x0080) != 0 && (t.control & 0x0004) == 0 {
                                let ticks = (t.cycle_accumulator + self.pending_cycles) >> t.prescaler_shift();
                                t.counter as u32 + ticks
                            } else {
                                t.counter as u32
                            };
                            ((counter >> shift) & 0xFF) as u8
                        }
                        0x200 => self.ie as u8,
                        0x201 => (self.ie >> 8) as u8,
                        0x202 => self.r_if as u8,
                        0x203 => (self.r_if >> 8) as u8,
                        0x204 => self.waitcnt as u8,
                        0x205 => (self.waitcnt >> 8) as u8,
                        0x208 => self.ime as u8,
                        0x209 => (self.ime >> 8) as u8,
                        0x20A => (self.ime >> 16) as u8,
                        0x20B => (self.ime >> 24) as u8,
                        _ => self.io[offset as usize],
                    }
                } else {
                    0
                }
            }
            0x05 => self.palette_ram[(offset & 0x3FF) as usize],
            0x06 => self.vram[vram_offset(offset)],
            0x07 => self.oam[(offset & 0x3FF) as usize],
            0x08..=0x0D => {
                if self.is_eeprom_addr(address) {
                    1 // Ready status for direct EEPROM reads
                } else if (offset as usize) < self.rom.len() {
                    self.rom[offset as usize]
                } else {
                    rom_open_bus_byte(address)
                }
            }
            0x0E => self.flash.read_byte(address),
            _ => 0,
        }
    }

    pub fn write_byte(&mut self, address: u32, value: u8) {
        let region = (address >> 24) & 0x0F;
        let offset = address & 0x00FF_FFFF;

        match region {
            0x02 => self.ewram[(offset & 0x3_FFFF) as usize] = value,
            0x03 => self.iwram[(offset & 0x7FFF) as usize] = value,
            0x04 => {
                if offset < 1024 && offset != 0x06 && offset != 0x07 {
                    self.io[offset as usize] = value;
                    self.on_io_write_byte(offset, value);
                    if io_write_is_timing_dirty(offset) {
                        self.io_dirty = true;
                    }
                }
            }
            0x05 => {
                let pal = (offset & 0x3FE) as usize;
                self.palette_ram[pal] = value;
                self.palette_ram[pal + 1] = value;
            }
            0x06 => {
                let off = vram_offset(offset);
                if off < 0x1_0000 {
                    let aligned = off & !1;
                    self.vram[aligned] = value;
                    self.vram[aligned + 1] = value;
                }
            }
            0x0E => self.flash.write_byte(address, value),
            _ => {}
        }
    }

    fn on_io_write_byte(&mut self, offset: u32, value: u8) {
        match offset {
            0x28..=0x2F => self.bg_affine_dirty |= 0x01,
            0x38..=0x3F => self.bg_affine_dirty |= 0x02,
            0x60..=0x81 | 0x90..=0x9F => self.apu.write_psg_register(offset, value),
            0x82 | 0x83 | 0x84 | 0x85 | 0x88 | 0x89 => self.apu.write_register(offset, value),
            0xA0..=0xA3 => self.apu.fifo_a.push(value as i8),
            0xA4..=0xA7 => self.apu.fifo_b.push(value as i8),
            0xB0..=0xDF => {
                let ch = ((offset - 0xB0) / 12) as usize;
                let reg = (offset - 0xB0) % 12;
                if ch < 4 {
                    match reg {
                        0..=3 => self.dma.channels[ch].write_sad(reg, value),
                        4..=7 => self.dma.channels[ch].write_dad(reg - 4, value),
                        8 | 9 => self.dma.channels[ch].write_count(reg - 8, value),
                        10 | 11 => self.dma.channels[ch].write_control_for(ch, reg - 10, value),
                        _ => {}
                    }
                }
            }
            0x100..=0x10F => {
                let idx = ((offset - 0x100) / 4) as usize;
                let reg = (offset - 0x100) % 4;
                let t = &mut self.timers[idx];
                match reg {
                    0 | 1 => {
                        let shift = reg * 8;
                        let old = t.reload;
                        t.reload = (old & !(0xFF << shift)) | ((value as u16) << shift);
                        if t.reload != old && idx < 2 {
                            self.apu.handle_timer_change(idx);
                        }
                    }
                    2 => {
                        let was_en = (t.control & 0x0080) != 0;
                        t.control = (t.control & 0xFF00) | value as u16;
                        if (value & 0x80) != 0 && !was_en {
                            t.counter = t.reload;
                            t.cycle_accumulator = 0;
                            if idx < 2 {
                                self.apu.handle_timer_change(idx);
                            }
                        }
                    }
                    _ => t.control = (t.control & 0x00FF) | ((value as u16) << 8),
                }
            }
            0x200 => self.ie = (self.ie & 0xFF00) | value as u16,
            0x201 => self.ie = (self.ie & 0x00FF) | ((value as u16) << 8),
            0x202 => self.r_if &= !(value as u16),
            0x203 => self.r_if &= !((value as u16) << 8),
            0x204 => {
                self.waitcnt = (self.waitcnt & 0xFF00) | value as u16;
                self.update_waitstate_tables();
            }
            0x205 => {
                self.waitcnt = (self.waitcnt & 0x00FF) | ((value as u16) << 8);
                self.update_waitstate_tables();
            }
            0x208..=0x20B => {
                let shift = (offset - 0x208) * 8;
                self.ime = (self.ime & !(0xFF << shift)) | ((value as u32) << shift);
            }
            _ => {}
        }
    }

    #[inline(always)]
    fn contiguous(&self, addr: u32, n: u32) -> Option<&[u8]> {
        let region = (addr >> 24) & 0x0F;
        let off = addr & 0x00FF_FFFF;
        match region {
            0x08..=0x0C => {
                if off > 0xC8 || region != 0x08 || !(addr == 0x0800_00C4 || addr == 0x0800_00C6 || addr == 0x0800_00C8) {
                    let start = off as usize;
                    self.rom.get(start..start + n as usize)
                } else {
                    None
                }
            }
            0x03 => mirrored_pow2(&self.iwram, off, 0x7FFF, n),
            0x02 => mirrored_pow2(&self.ewram, off, 0x3_FFFF, n),
            0x05 => mirrored_pow2(&self.palette_ram, off, 0x3FF, n),
            0x06 => {
                let o = vram_offset(off);
                if o + n as usize <= 0x1_8000 { self.vram.get(o..o + n as usize) } else { None }
            }
            0x07 => mirrored_pow2(&self.oam, off, 0x3FF, n),
            0x0D => self.contiguous_rom_cold(addr, off, n),
            _ => None,
        }
    }

    #[inline(never)]
    fn contiguous_rom_cold(&self, addr: u32, off: u32, n: u32) -> Option<&[u8]> {
        if self.is_eeprom_addr(addr) {
            return None;
        }
        let start = off as usize;
        self.rom.get(start..start + n as usize)
    }

    #[inline(always)]
    fn contiguous_mut(&mut self, addr: u32, n: u32) -> Option<&mut [u8]> {
        let off = addr & 0x00FF_FFFF;
        match (addr >> 24) & 0x0F {
            0x03 => mirrored_pow2_mut(&mut self.iwram, off, 0x7FFF, n),
            0x02 => mirrored_pow2_mut(&mut self.ewram, off, 0x3_FFFF, n),
            0x05 => mirrored_pow2_mut(&mut self.palette_ram, off, 0x3FF, n),
            0x06 => {
                let o = vram_offset(off);
                if o + n as usize <= 0x1_8000 { self.vram.get_mut(o..o + n as usize) } else { None }
            }
            0x07 => {
                self.oam_version = self.oam_version.wrapping_add(1);
                mirrored_pow2_mut(&mut self.oam, off, 0x3FF, n)
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub fn read_halfword(&self, address: u32) -> u16 {
        let aligned = address & !1;
        let val = match self.contiguous(aligned, 2) {
            Some(b) => u16::from_le_bytes([b[0], b[1]]),
            None => self.read_halfword_cold(aligned),
        };
        if (address & 1) != 0 { val.rotate_right(8) } else { val }
    }

    #[inline(never)]
    fn read_halfword_cold(&self, aligned: u32) -> u16 {
        if matches!(aligned, 0x0800_00C4 | 0x0800_00C6 | 0x0800_00C8) && (self.flash.rtc.ctrl & 1) != 0 {
            return self.flash.rtc.read_halfword(aligned);
        }
        let b0 = self.read_byte(aligned) as u16;
        let b1 = self.read_byte(aligned.wrapping_add(1)) as u16;
        b0 | (b1 << 8)
    }

    #[inline(always)]
    pub fn read_word(&self, address: u32) -> u32 {
        let aligned = address & !3;
        let val = match self.contiguous(aligned, 4) {
            Some(b) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            None => self.read_word_cold(aligned),
        };
        let rot = (address & 3) * 8;
        if rot > 0 { val.rotate_right(rot) } else { val }
    }

    #[inline(never)]
    fn read_word_cold(&self, aligned: u32) -> u32 {
        let b0 = self.read_byte(aligned) as u32;
        let b1 = self.read_byte(aligned.wrapping_add(1)) as u32;
        let b2 = self.read_byte(aligned.wrapping_add(2)) as u32;
        let b3 = self.read_byte(aligned.wrapping_add(3)) as u32;
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    }

    pub fn write_halfword(&mut self, address: u32, value: u16) {
        let aligned = address & !1;
        if matches!(aligned, 0x0800_00C4 | 0x0800_00C6 | 0x0800_00C8) {
            self.flash.rtc.write_halfword(aligned, value);
            return;
        }
        let bytes = value.to_le_bytes();
        if let Some(dst) = self.contiguous_mut(aligned, 2) {
            dst.copy_from_slice(&bytes);
            return;
        }
        self.write_byte(aligned, bytes[0]);
        self.write_byte(aligned.wrapping_add(1), bytes[1]);
    }

    pub fn write_word(&mut self, address: u32, value: u32) {
        let aligned = address & !3;
        if aligned == 0x0400_00A0 {
            self.apu.write_fifo_a(value);
            self.io_dirty = true;
            return;
        }
        if aligned == 0x0400_00A4 {
            self.apu.write_fifo_b(value);
            self.io_dirty = true;
            return;
        }
        let bytes = value.to_le_bytes();
        if let Some(dst) = self.contiguous_mut(aligned, 4) {
            dst.copy_from_slice(&bytes);
            return;
        }
        self.write_halfword(aligned, value as u16);
        self.write_halfword(aligned.wrapping_add(2), (value >> 16) as u16);
    }

    // Thin compatibility forwards kept for `emulator.rs` and unit tests.
    #[inline(always)] pub fn read_byte_safe(&self, addr: u32) -> u8 { self.read_byte(addr) }
    #[inline(always)] pub fn read_halfword_safe(&self, addr: u32) -> u16 { self.read_halfword(addr) }
    #[inline(always)] pub fn read_word_safe(&self, addr: u32) -> u32 { self.read_word(addr) }
    #[inline(always)] pub fn write_byte_safe(&mut self, addr: u32, v: u8) { self.write_byte(addr, v); }
    #[inline(always)] pub fn write_halfword_safe(&mut self, addr: u32, v: u16) { self.write_halfword(addr, v); }
    #[inline(always)] pub fn write_word_safe(&mut self, addr: u32, v: u32) { self.write_word(addr, v); }

    #[inline(always)]
    pub fn read_vram_byte(&self, addr: u32) -> u8 {
        self.vram[vram_offset(addr)]
    }

    #[inline(always)]
    pub fn read_vram_halfword(&self, addr: u32) -> u16 {
        let off = vram_offset(addr & !1);
        u16::from_le_bytes([self.vram[off], self.vram[off + 1]])
    }

    #[inline(always)]
    pub fn read_palette_halfword(&self, addr: u32) -> u16 {
        let off = (addr & 0x3FE) as usize;
        u16::from_le_bytes([self.palette_ram[off], self.palette_ram[off + 1]])
    }

    #[inline(always)]
    pub fn read_oam_halfword(&self, addr: u32) -> u16 {
        let off = (addr & 0x3FE) as usize;
        u16::from_le_bytes([self.oam[off], self.oam[off + 1]])
    }

    // --- BIOS RegisterRamReset clears ---
    pub fn clear_ewram(&mut self) { self.ewram.fill(0); }
    pub fn clear_iwram_safe(&mut self) { self.iwram[..0x7E00].fill(0); }
    pub fn clear_palette_ram(&mut self) { self.palette_ram.fill(0); }
    pub fn clear_vram(&mut self) { self.vram.fill(0); }
    pub fn clear_oam(&mut self) {
        self.oam.fill(0);
        self.bump_oam_version();
    }
    pub fn reset_sio_registers(&mut self) { self.io[0x120..0x130].fill(0); }

    pub fn reset_sound_registers(&mut self) {
        self.io[0x60..0xB0].fill(0);
        // Preserve the host output sample rate across BIOS RegisterRamReset (SWI 0x01)
        // so games like Pokemon Emerald do not silently revert 48 kHz back to 44.1 kHz.
        let out_hz = self.apu.resampler.output_hz().round() as u32;
        self.apu = GbaApu::new();
        self.apu.resampler.set_output_rate(out_hz);
        self.last_cps_key = (0, 0);
        self.io[0x88] = 0x00;
        self.io[0x89] = 0x02;
    }

    pub fn reset_other_io_registers(&mut self) {
        self.io[0..0x60].fill(0);
        self.io[0xB0..0x120].fill(0);
        self.io[0x130..0x400].fill(0);
        self.io[0] = 0x80; // Forced blank
        self.io[0x21] = 0x01;
        self.io[0x27] = 0x01;
        self.io[0x31] = 0x01;
        self.io[0x37] = 0x01;
        self.bg_affine_dirty = 0x03;
    }
}

impl CpuBus for GbaMmu {
    #[inline(always)] fn read_byte(&mut self, addr: u32) -> u8 { GbaMmu::read_byte(self, addr) }
    #[inline(always)] fn read_halfword(&mut self, addr: u32) -> u16 { GbaMmu::read_halfword(self, addr) }
    #[inline(always)] fn read_word(&mut self, addr: u32) -> u32 { GbaMmu::read_word(self, addr) }
    #[inline(always)] fn write_byte(&mut self, addr: u32, val: u8) { GbaMmu::write_byte(self, addr, val); }
    #[inline(always)] fn write_halfword(&mut self, addr: u32, val: u16) { GbaMmu::write_halfword(self, addr, val); }
    #[inline(always)] fn write_word(&mut self, addr: u32, val: u32) { GbaMmu::write_word(self, addr, val); }

    #[inline(always)]
    fn fetch_word(&mut self, addr: u32) -> u32 {
        let aligned = addr & !3;
        if let Some(b) = self.contiguous(aligned, 4) {
            return u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        let val = self.read_word_cold(aligned);
        if aligned < 16384 && !self.bios_protected {
            self.last_bios_read = val;
        }
        val
    }

    #[inline(always)]
    fn fetch_halfword(&mut self, addr: u32) -> u16 {
        let aligned = addr & !1;
        if let Some(b) = self.contiguous(aligned, 2) {
            return u16::from_le_bytes([b[0], b[1]]);
        }
        self.read_halfword_cold(aligned)
    }

    #[inline(always)]
    fn on_fetch_pc(&mut self, in_bios: bool) {
        self.bios_protected = !in_bios;
    }

    #[inline]
    fn read_words(&mut self, addr: u32, out: &mut [u32]) {
        let aligned = addr & !3;
        let bytes = (out.len() as u32) * 4;
        if let Some(src) = self.contiguous(aligned, bytes) {
            for (w, b) in out.iter_mut().zip(src.chunks_exact(4)) {
                *w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            return;
        }
        for (i, w) in out.iter_mut().enumerate() {
            *w = GbaMmu::read_word(self, aligned.wrapping_add(i as u32 * 4));
        }
    }

    #[inline]
    fn write_words(&mut self, addr: u32, vals: &[u32]) {
        let aligned = addr & !3;
        let bytes = (vals.len() as u32) * 4;
        if let Some(dst) = self.contiguous_mut(aligned, bytes) {
            for (d, v) in dst.chunks_exact_mut(4).zip(vals) {
                d.copy_from_slice(&v.to_le_bytes());
            }
            return;
        }
        for (i, v) in vals.iter().enumerate() {
            GbaMmu::write_word(self, aligned.wrapping_add(i as u32 * 4), *v);
        }
    }

    #[inline(always)]
    fn irq_pending(&mut self) -> bool {
        (self.ime & 1) != 0 && (self.ie & self.r_if) != 0
    }

    fn clear_iwram_safe(&mut self) { GbaMmu::clear_iwram_safe(self); }
    fn clear_ewram(&mut self) { GbaMmu::clear_ewram(self); }
    fn clear_vram(&mut self) { GbaMmu::clear_vram(self); }
    fn clear_palette_ram(&mut self) { GbaMmu::clear_palette_ram(self); }
    fn clear_oam(&mut self) { GbaMmu::clear_oam(self); }
    fn reset_sound_registers(&mut self) { GbaMmu::reset_sound_registers(self); }
    fn reset_sio_registers(&mut self) { GbaMmu::reset_sio_registers(self); }
    fn reset_other_io_registers(&mut self) { GbaMmu::reset_other_io_registers(self); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_uses_hardware_128k_mirror() {
        let mut mmu = GbaMmu::new(vec![]);
        mmu.write_halfword(0x0601_0000, 0x1234);
        assert_eq!(mmu.read_halfword(0x0601_8000), 0x1234, "0x18000 must mirror 0x10000");
        assert_eq!(mmu.read_vram_halfword(0x18000), 0x1234);
    }

    #[test]
    fn dma3_zero_count_transfers_0x10000_and_repeat_reloads() {
        let mut mmu = GbaMmu::new(vec![]);
        mmu.dma.channels[3].write_sad(2, 0x02);
        mmu.dma.channels[3].write_dad(2, 0x02);
        mmu.dma.channels[3].write_control_for(3, 1, 0x80);
        assert_eq!(mmu.dma.channels[3].cur_count, 0x10000);
    }

    #[test]
    fn hblank_dma_does_not_fire_during_vblank() {
        let mut video = [0u16; 240 * 160];
        let mut audio = [0i16; 4096];
        let mut mmu = GbaMmu::new(vec![]);
        let mut ppu = crate::gba::ppu::GbaPpu::new();

        for (addr, val) in [
            (0x040000B0u32, 0x00u8), (0x040000B1, 0x00), (0x040000B2, 0x00), (0x040000B3, 0x02),
            (0x040000B4, 0x00), (0x040000B5, 0x00), (0x040000B6, 0x00), (0x040000B7, 0x03),
            (0x040000B8, 0x01), (0x040000B9, 0x00),
            (0x040000BA, 0x00), (0x040000BB, 0xA2),
        ] {
            mmu.write_byte(addr, val);
        }
        let mut saw_vblank_hblank = false;
        for _ in 0..228 {
            mmu.tick_system_components(960, &mut video, &mut audio, 0, 1.0, &mut ppu, false);
            if mmu.io[6] >= 160 && (mmu.io[4] & 2) != 0 {
                saw_vblank_hblank = true;
            }
            mmu.tick_system_components(272, &mut video, &mut audio, 0, 1.0, &mut ppu, false);
        }
        assert_eq!(mmu.dbg_dma_trigger[2], 160);
        assert!(mmu.dbg_hblank_dma_vcount_max < 160);
        assert!(saw_vblank_hblank);
    }

    #[test]
    fn next_event_is_exact_and_timer_live_read_matches() {
        let mut video = [0u16; 0];
        let mut audio = [0i16; 0];
        let mut mmu = GbaMmu::new(vec![]);
        let mut ppu = crate::gba::ppu::GbaPpu::new();
        mmu.write_byte(0x04000100, 0x00);
        mmu.write_byte(0x04000101, 0xFF);
        mmu.write_byte(0x04000102, 0xC0);
        let next = mmu.cycles_to_next_event(&ppu, 1.0);
        assert_eq!(next, 256);
        mmu.tick_system_components(next - 1, &mut video, &mut audio, 0, 1.0, &mut ppu, false);
        assert_eq!(mmu.r_if & 8, 0);
        mmu.tick_system_components(1, &mut video, &mut audio, 0, 1.0, &mut ppu, false);
        assert_ne!(mmu.r_if & 8, 0);

        let mut mmu2 = GbaMmu::new(vec![]);
        let mut ppu2 = crate::gba::ppu::GbaPpu::new();
        assert_eq!(mmu2.cycles_to_next_event(&ppu2, 4.0), 960);
        mmu2.tick_system_components(959, &mut video, &mut audio, 0, 4.0, &mut ppu2, false);
        assert_eq!(mmu2.io[4] & 2, 0);
        mmu2.tick_system_components(1, &mut video, &mut audio, 0, 4.0, &mut ppu2, false);
        assert_ne!(mmu2.io[4] & 2, 0);

        mmu2.write_byte(0x04000102, 0x81);
        mmu2.pending_cycles = 130;
        assert_eq!(mmu2.read_byte(0x04000100), 2);
    }

    #[test]
    fn io_dirty_scoped_and_word_fastpaths_match_bytes() {
        let rom: Vec<u8> = (0..4096u32).map(|i| (i ^ (i >> 5)) as u8).collect();
        let mut mmu = GbaMmu::new(rom);
        mmu.write_byte(0x04000010, 0x12); // BG0HOFS — must not force component flush
        assert!(!mmu.io_dirty);
        mmu.write_byte(0x04000102, 0x80); // TM0CNT_H — must flush
        assert!(mmu.io_dirty);

        for (i, b) in mmu.ewram.iter_mut().enumerate() { *b = (i * 7 + 1) as u8; }
        for (i, b) in mmu.iwram.iter_mut().enumerate() { *b = (i * 11 + 2) as u8; }
        for (i, b) in mmu.vram.iter_mut().enumerate() { *b = (i * 13 + 3) as u8; }
        for base in [0x0200_0000u32, 0x0203_FFFE, 0x0300_7FFE, 0x0601_7FFE, 0x0601_8000, 0x0800_0000, 0x0800_1000] {
            for d in 0..4u32 {
                let addr = base + d;
                let al = addr & !3;
                let want = (0..4u32).fold(0u32, |a, i| a | (u32::from(mmu.read_byte(al + i)) << (i * 8))).rotate_right((addr & 3) * 8);
                assert_eq!(mmu.read_word(addr), want, "addr={addr:#X}");
            }
        }
    }

    #[test]
    fn fifo_dma_fixed_dest_and_destination_routing() {
        let mut mmu = GbaMmu::new(vec![]);
        for i in 0..16u8 { mmu.ewram[i as usize] = i + 1; }
        mmu.dma.channels[1].sad = 0x0200_0000;
        mmu.dma.channels[1].dad = 0x0400_00A4; // FIFO B on DMA1
        mmu.dma.channels[1].write_control_for(1, 1, 0xB6);
        mmu.apu.dma_request_a = true;
        mmu.process_dmas();
        assert!(mmu.apu.dma_request_a);
        assert_eq!(mmu.apu.fifo_b.count, 0);

        mmu.apu.dma_request_a = false;
        mmu.apu.dma_request_b = true;
        mmu.process_dmas();
        assert!(!mmu.apu.dma_request_b);
        assert_eq!(mmu.dma.channels[1].cur_dest, 0x0400_00A4);
        assert_eq!(mmu.apu.fifo_b.count, 16);
        for e in 1..=16i8 { assert_eq!(mmu.apu.fifo_b.pop(), Some(e)); }
    }

    #[test]
    fn bios_protection_blocks_reads_outside_bios() {
        let mut mmu = GbaMmu::new(vec![]);
        let raw = mmu.read_word(0x0000_0018);
        assert_ne!(raw, 0);
        mmu.last_bios_read = 0xE129_F000;
        mmu.on_fetch_pc(false);
        assert_eq!(mmu.read_word(0x0000_0018), 0xE129_F000);
        mmu.on_fetch_pc(true);
        assert_eq!(mmu.read_word(0x0000_0018), raw);
    }

    #[test]
    fn ram_reset_and_timer_enable_edge_invariants() {
        let mut mmu = GbaMmu::new(vec![]);
        assert_eq!(mmu.io[0] & 0x80, 0x80);
        mmu.io[0] = 0;
        mmu.reset_other_io_registers();
        assert_eq!(mmu.io[0] & 0x80, 0x80);

        mmu.iwram[0x0100] = 0xAB;
        mmu.iwram[0x7FFC] = 0xCD;
        mmu.clear_iwram_safe();
        assert_eq!((mmu.iwram[0x0100], mmu.iwram[0x7FFC]), (0, 0xCD));

        mmu.write_byte(0x04000100, 0x00);
        mmu.write_byte(0x04000101, 0x10);
        mmu.write_byte(0x04000102, 0x80);
        assert_eq!(mmu.timers[0].counter, 0x1000);
        mmu.timers[0].counter = 0x1234;
        mmu.write_byte(0x04000102, 0xC0);
        assert_eq!(mmu.timers[0].counter, 0x1234);
    }

    #[test]
    fn reset_sound_registers_preserves_output_sample_rate() {
        let mut mmu = GbaMmu::new(vec![]);
        mmu.apu.resampler.set_output_rate(48_000);
        mmu.last_cps_key = (1.0f32.to_bits(), 48_000.0f64.to_bits());
        mmu.reset_sound_registers();
        assert_eq!(mmu.apu.resampler.output_hz(), 48_000.0);
        assert_eq!(mmu.last_cps_key, (0, 0));
    }

    #[test]
    fn waitstate_luts_dma_same_region_and_oam_version() {
        let mut mmu = GbaMmu::new(vec![]);
        // WS0 N=2 (bits 3..2=2), S=1 (bit 4=1), SRAM=3 (bits 1..0=1)
        mmu.write_halfword(0x0400_0204, 0x0019);
        assert_eq!(mmu.waitstates_n16(0x0800_0000), 2);
        assert_eq!(mmu.waitstates_s16(0x0800_0000), 1);
        assert_eq!(mmu.waitstates_n32(0x0800_0000), 4);
        assert_eq!(mmu.waitstates_s32(0x0800_0000), 3);
        assert_eq!(mmu.waitstates_n16(0x0E00_0000), 3);
        // External mutation (e.g. savestate restore) auto-resyncs LUTs.
        mmu.waitcnt = 0x0003;
        assert_eq!(mmu.waitstates_n16(0x0E00_0000), 8);
        assert_eq!(mmu.waitstates_n16(0x0800_0000), 4);

        // Same-region non-overlapping DMA burst via copy_within.
        for i in 0..16u8 {
            mmu.ewram[i as usize] = 0x40 + i;
        }
        assert!(mmu.dma_copy_contiguous(0x0200_0000, 0x0200_0100, 16));
        assert_eq!(&mmu.ewram[0x100..0x110], &mmu.ewram[0x00..0x10]);
        // Overlapping forward DMA falls back safely to word-by-word copy.
        assert!(!mmu.dma_copy_contiguous(0x0200_0000, 0x0200_0004, 16));

        // OAM version bumps on CPU write, DMA copy, and clear.
        let v0 = mmu.oam_version;
        mmu.write_halfword(0x0700_0000, 0x1234);
        assert_ne!(mmu.oam_version, v0);
        let v1 = mmu.oam_version;
        assert!(mmu.dma_copy_contiguous(0x0200_0000, 0x0700_0000, 8));
        assert_ne!(mmu.oam_version, v1);
        let v2 = mmu.oam_version;
        mmu.clear_oam();
        assert_ne!(mmu.oam_version, v2);
    }
}
