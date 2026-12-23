// core/src/nds/ppu.rs
//
// Dual-engine NDS 2D PPU with resolved per-scanline VRAM views, OAM scanline bucketing
// keyed by `oam_version`, 8px tile-span text BGs, cached affine/extended BGs,
// regular/affine/bitmap/semi-transparent/OBJ-window sprites, windows, mosaic,
// BLDCNT, MASTER_BRIGHT, 3D BG0 alpha compositing, and zero-copy output.

use crate::nds::mmu::{NdsMmu, VramSlotView};
use crate::snapshot::{Snap, Visitor};

const OBJ_SIZES: [(u32, u32); 12] = [
    (8, 8), (16, 16), (32, 32), (64, 64),
    (16, 8), (32, 8), (32, 16), (64, 32),
    (8, 16), (8, 32), (16, 32), (32, 64),
];

#[inline(always)]
fn vcount_setting(dispstat: u16) -> u16 {
    ((dispstat >> 8) & 0xFF) | (((dispstat >> 7) & 1) << 8)
}

#[inline(always)]
fn rd16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline(always)]
fn rd32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline(always)]
fn sign_ext_28(v: u32) -> i32 {
    ((v & 0x0FFF_FFFF) as i32) << 4 >> 4
}

#[derive(Clone, Copy, Default)]
struct OamEntry {
    active: bool,
    y0: u32,
    x0: i32,
    w: u32,
    h: u32,
    aw: u32,
    ah: u32,
    sx_start: u32,
    sx_end: u32,
    mode: u16,
    rotscale: bool,
    color256: bool,
    tile: u32,
    oprio: u8,
    pal16: usize,
    hflip: bool,
    vflip: bool,
    pa: i32,
    pb: i32,
    pc: i32,
    pd: i32,
}

impl OamEntry {
    #[inline]
    fn decode(oam: &[u8], oam_base: usize, idx: usize) -> Self {
        let at = oam_base + idx * 8;
        let a0 = rd16(oam, at);
        let rotscale = a0 & 0x100 != 0;
        if !rotscale && a0 & 0x200 != 0 {
            return Self::default();
        }
        let a1 = rd16(oam, at + 2);
        let shape = ((a0 >> 14) & 3) as usize;
        if shape == 3 {
            return Self::default();
        }
        let (w, h) = OBJ_SIZES[shape * 4 + ((a1 >> 14) & 3) as usize];
        let (aw, ah) = if rotscale && a0 & 0x200 != 0 { (w * 2, h * 2) } else { (w, h) };
        let x0 = {
            let x = (a1 & 0x1FF) as i32;
            if x >= 256 { x - 512 } else { x }
        };
        if x0 >= 256 || x0 + aw as i32 <= 0 {
            return Self::default();
        }
        let (pa, pb, pc, pd) = if rotscale {
            let g = oam_base + (((a1 >> 9) & 0x1F) as usize) * 32;
            let p = |o: usize| i16::from_le_bytes([oam[g + o], oam[g + o + 1]]) as i32;
            (p(6), p(14), p(22), p(30))
        } else {
            (0x100, 0, 0, 0x100)
        };
        let a2 = rd16(oam, at + 4);
        Self {
            active: true,
            y0: u32::from(a0 & 0xFF),
            x0,
            w,
            h,
            aw,
            ah,
            sx_start: if x0 < 0 { (-x0) as u32 } else { 0 },
            sx_end: aw.min((256 - x0) as u32),
            mode: (a0 >> 10) & 3,
            rotscale,
            color256: a0 & 0x2000 != 0,
            tile: u32::from(a2 & 0x3FF),
            oprio: ((a2 >> 10) & 3) as u8,
            pal16: ((a2 >> 12) & 0xF) as usize,
            hflip: !rotscale && a1 & 0x1000 != 0,
            vflip: !rotscale && a1 & 0x2000 != 0,
            pa,
            pb,
            pc,
            pd,
        }
    }
}

/// Non-serialized per-engine scanline bucket table rebuilt whenever `oam_version` changes.
struct OamEngineCache {
    oam_version: u32,
    entries: [OamEntry; 128],
    starts: [u16; 192],
    counts: [u8; 192],
    buckets: Vec<u8>,
}

impl Default for OamEngineCache {
    fn default() -> Self {
        Self {
            oam_version: 0,
            entries: [OamEntry::default(); 128],
            starts: [0; 192],
            counts: [0; 192],
            buckets: Vec::new(),
        }
    }
}

impl OamEngineCache {
    fn invalidate(&mut self) {
        self.oam_version = 0;
    }

    fn ensure_fresh(&mut self, engine_b: bool, oam: &[u8], version: u32) {
        if self.oam_version == version {
            return;
        }
        self.oam_version = version;
        let oam_base = if engine_b { 0x400usize } else { 0 };
        let mut line_counts = [0u8; 192];

        for (i, slot) in self.entries.iter_mut().enumerate() {
            let e = OamEntry::decode(oam, oam_base, i);
            *slot = e;
            if !e.active {
                continue;
            }
            for y in 0..192u32 {
                if y.wrapping_sub(e.y0) & 0xFF < e.ah {
                    line_counts[y as usize] = line_counts[y as usize].saturating_add(1);
                }
            }
        }

        let mut total = 0usize;
        for y in 0..192usize {
            self.starts[y] = total as u16;
            self.counts[y] = line_counts[y];
            total += line_counts[y] as usize;
        }
        self.buckets.resize(total, 0);
        let mut cursors = self.starts;
        for (i, e) in self.entries.iter().enumerate() {
            if !e.active {
                continue;
            }
            for y in 0..192u32 {
                if y.wrapping_sub(e.y0) & 0xFF < e.ah {
                    let yi = y as usize;
                    let pos = cursors[yi] as usize;
                    if pos < self.buckets.len() {
                        self.buckets[pos] = i as u8;
                        cursors[yi] += 1;
                    }
                }
            }
        }
    }
}

struct ObjLine {
    color: [u16; 256],
    prio: [u8; 256],
    semi: [bool; 256],
    objwin: [bool; 256],
    prio_mask: u8,
    min_x: usize,
    max_x: usize,
    has_semi: bool,
    has_objwin: bool,
}

impl ObjLine {
    #[inline]
    fn empty() -> Self {
        Self {
            color: [0; 256],
            prio: [0xFF; 256],
            semi: [false; 256],
            objwin: [false; 256],
            prio_mask: 0,
            min_x: 256,
            max_x: 0,
            has_semi: false,
            has_objwin: false,
        }
    }

    #[inline(always)]
    fn record_px(&mut self, x: usize, color: u16, oprio: u8, semi: bool) {
        self.color[x] = color;
        self.prio[x] = oprio;
        self.semi[x] = semi;
        self.prio_mask |= 1 << oprio;
        if semi {
            self.has_semi = true;
        }
        if x < self.min_x {
            self.min_x = x;
        }
        if x > self.max_x {
            self.max_x = x;
        }
    }
}

pub struct NdsPpu {
    pub cycle_accumulator: u32,
    pub frame_completed: bool,
    pub frame_count: u32,
    pub prof_render_ns: u64,
    oam_cache: [OamEngineCache; 2],
}

impl Default for NdsPpu {
    fn default() -> Self {
        Self::new()
    }
}

impl NdsPpu {
    pub fn new() -> Self {
        Self {
            cycle_accumulator: 0,
            frame_completed: false,
            frame_count: 0,
            prof_render_ns: 0,
            oam_cache: [OamEngineCache::default(), OamEngineCache::default()],
        }
    }

    pub fn reset(&mut self) {
        self.cycle_accumulator = 0;
        self.frame_completed = false;
        self.frame_count = 0;
        self.oam_cache[0].invalidate();
        self.oam_cache[1].invalidate();
    }

    /// Advance both 2D engines by `cycles` 33.513982 MHz bus cycles.
    pub fn tick(
        &mut self,
        cycles: u32,
        mmu: &mut NdsMmu,
        video_buffer: &mut [u16],
        render_pixels: bool,
    ) {
        let mut vcount = rd16(&mmu.arm9_io, 6);
        self.cycle_accumulator += cycles;

        loop {
            let dispstat_val = rd16(&mmu.arm9_io, 4);
            let hblank_set = (dispstat_val & (1 << 1)) != 0;

            if !hblank_set && self.cycle_accumulator >= 1536 {
                let d9 = rd16(&mmu.arm9_io, 4) | (1 << 1);
                let d7 = rd16(&mmu.arm7_io, 4) | (1 << 1);
                if (d9 & (1 << 4)) != 0 { mmu.trigger_interrupt_arm9(1 << 1); }
                if (d7 & (1 << 4)) != 0 { mmu.trigger_interrupt_arm7(1 << 1); }
                mmu.arm9_io[4..6].copy_from_slice(&d9.to_le_bytes());
                mmu.arm7_io[4..6].copy_from_slice(&d7.to_le_bytes());
                if vcount < 192 {
                    mmu.trigger_hblank_dma();
                }
                continue;
            }

            if self.cycle_accumulator >= 2130 {
                self.cycle_accumulator -= 2130;
                vcount = (vcount + 1) % 263;
                mmu.set_vcount(vcount);

                let mut d9 = rd16(&mmu.arm9_io, 4) & !(1 << 1);
                let mut d7 = rd16(&mmu.arm7_io, 4) & !(1 << 1);

                if vcount == 192 {
                    self.frame_completed = true;
                    self.frame_count = self.frame_count.wrapping_add(1);
                    d9 |= 1;
                    d7 |= 1;
                    if (d9 & (1 << 3)) != 0 { mmu.trigger_interrupt_arm9(1 << 0); }
                    if (d7 & (1 << 3)) != 0 { mmu.trigger_interrupt_arm7(1 << 0); }
                    mmu.has_3d_activity = false;
                    mmu.gx.engine.present();
                    mmu.trigger_vblank_dma();
                } else if vcount == 0 {
                    d9 &= !1;
                    d7 &= !1;
                }

                for (d, is_arm9) in [(&mut d9, true), (&mut d7, false)] {
                    if vcount == vcount_setting(*d) {
                        *d |= 1 << 2;
                        if (*d & (1 << 5)) != 0 {
                            if is_arm9 { mmu.trigger_interrupt_arm9(1 << 2); }
                            else { mmu.trigger_interrupt_arm7(1 << 2); }
                        }
                    } else {
                        *d &= !(1 << 2);
                    }
                }

                mmu.arm9_io[4..6].copy_from_slice(&d9.to_le_bytes());
                mmu.arm7_io[4..6].copy_from_slice(&d7.to_le_bytes());

                if render_pixels && vcount < 192 {
                    mmu.gx.engine.prepare_front();
                    let prof_t0 = mmu.prof_cpu_on.then(std::time::Instant::now);
                    self.render_scanline_cached(vcount, mmu, video_buffer);
                    if let Some(t0) = prof_t0 {
                        self.prof_render_ns =
                            self.prof_render_ns.wrapping_add(t0.elapsed().as_nanos() as u64);
                    }
                }
                continue;
            }
            break;
        }
    }

    /// Render a single scanline without mutating the internal OAM bucket cache.
    pub fn render_scanline(&self, ly: u16, mmu: &NdsMmu, video_buffer: &mut [u16]) {
        Self::render_scanline_inner(ly, mmu, video_buffer, None);
    }

    /// Render a single scanline using the `oam_version`-keyed per-scanline bucket cache.
    pub fn render_scanline_cached(&mut self, ly: u16, mmu: &NdsMmu, video_buffer: &mut [u16]) {
        Self::render_scanline_inner(ly, mmu, video_buffer, Some(&mut self.oam_cache));
    }

    fn render_scanline_inner(
        ly: u16,
        mmu: &NdsMmu,
        video_buffer: &mut [u16],
        oam_cache: Option<&mut [OamEngineCache; 2]>,
    ) {
        if ly >= 192 || video_buffer.len() < 256 * 384 {
            return;
        }
        let a_on_top = (mmu.arm9_io[0x305] & 0x80) != 0;
        let line_off = ly as usize * 256;
        let (top_half, bottom_half) = video_buffer.split_at_mut(192 * 256);
        let top_slice: &mut [u16; 256] = (&mut top_half[line_off..line_off + 256])
            .try_into()
            .expect("top scanline width");
        let bot_slice: &mut [u16; 256] = (&mut bottom_half[line_off..line_off + 256])
            .try_into()
            .expect("bottom scanline width");

        let (cache_a, cache_b) = match oam_cache {
            Some([a, b]) => (Some(a), Some(b)),
            None => (None, None),
        };
        if a_on_top {
            Self::render_engine_line(false, ly, mmu, cache_a, top_slice);
            Self::render_engine_line(true, ly, mmu, cache_b, bot_slice);
        } else {
            Self::render_engine_line(true, ly, mmu, cache_b, top_slice);
            Self::render_engine_line(false, ly, mmu, cache_a, bot_slice);
        }

        if mmu.buttons.nds_touch_pressed {
            let tx = mmu.buttons.nds_touch_x as usize;
            let ty = mmu.buttons.nds_touch_y as usize;
            if (ly as usize == ty || ly as usize == ty + 1) && ty < 192 && tx < 256 {
                bot_slice[tx] = 0x03FF;
                if tx + 1 < 256 {
                    bot_slice[tx + 1] = 0x03FF;
                }
            }
        }
    }

    fn render_engine_line(
        engine_b: bool,
        ly: u16,
        mmu: &NdsMmu,
        oam_cache: Option<&mut OamEngineCache>,
        line: &mut [u16; 256],
    ) {
        let io = if engine_b { 0x1000usize } else { 0 };
        let dispcnt = rd32(&mmu.arm9_io, io);
        let pal_base = if engine_b { 0x400usize } else { 0 };
        let backdrop = rd16(&mmu.palette_ram, pal_base) & 0x7FFF;

        match (dispcnt >> 16) & 3 {
            0 => line.fill(0x7FFF),
            1 => {
                line.fill(backdrop);
                let objs = if dispcnt & 0x1000 != 0 {
                    Self::draw_objs(engine_b, ly, dispcnt, mmu, oam_cache)
                } else {
                    None
                };

                let has_win = (dispcnt >> 13) & 7 != 0;
                let wmask = if has_win {
                    Self::build_window_mask(io, ly, dispcnt, mmu, objs.as_ref())
                } else {
                    [0x3F; 256]
                };

                let bldcnt = rd16(&mmu.arm9_io, io + 0x50);
                let effect = (bldcnt >> 6) & 3;
                let has_semi = objs.as_ref().is_some_and(|o| o.has_semi);
                let has_3d_enabled = !engine_b && (dispcnt & 0x8) != 0;
                let needs_under = effect != 0 || has_semi || has_3d_enabled;

                let mut layer = [5u8; 256];
                let mut under = [backdrop; 256];
                let mut under_layer = [5u8; 256];
                let mut top_alpha = [31u8; 256];
                let mut obj_semi = [false; 256];
                let mut has_3d_trans = false;

                let bg_view = if engine_b { mmu.vram.bg_b_view() } else { mmu.vram.bg_a_view() };
                let bg_mode = (dispcnt & 7) as usize;
                let mosaic = rd16(&mmu.arm9_io, io + 0x4C);
                let bg_mos_h = (mosaic as usize & 0xF) + 1;
                let bg_mos_v = ((mosaic >> 4) as usize & 0xF) + 1;

                // BG kind table: 0=text, 1=affine(8bpp), 2=extended, 3=large bitmap
                const BG_KIND: [[u8; 4]; 8] = [
                    [0, 0, 0, 0], // mode 0
                    [0, 0, 0, 1], // mode 1
                    [0, 0, 1, 1], // mode 2
                    [0, 0, 0, 2], // mode 3
                    [0, 0, 1, 2], // mode 4
                    [0, 0, 2, 2], // mode 5
                    [0, 0, 3, 0], // mode 6 (BG2 large bitmap; BG0=3D)
                    [0, 0, 0, 0], // mode 7
                ];

                for prio in (0..4u32).rev() {
                    for bg in (0..4usize).rev() {
                        if (dispcnt >> (8 + bg)) & 1 == 0 {
                            continue;
                        }
                        if bg_mode == 6 && bg != 0 && bg != 2 {
                            continue;
                        }
                        let is_3d = !engine_b && bg == 0 && (dispcnt & 0x8) != 0;
                        let bgcnt = rd16(&mmu.arm9_io, io + 8 + bg * 2);
                        if (bgcnt & 3) as u32 != prio {
                            continue;
                        }
                        if is_3d {
                            let base = ly as usize * 256;
                            let fb_row = &mmu.gx.engine.fb[base..base + 256];
                            let fa_row = &mmu.gx.engine.fb_alpha[base..base + 256];
                            if has_win {
                                for x in 0..256usize {
                                    if wmask[x] & 1 == 0 {
                                        continue;
                                    }
                                    let px = fb_row[x];
                                    if px & 0x8000 != 0 {
                                        let a = fa_row[x];
                                        if a < 31 {
                                            has_3d_trans = true;
                                        }
                                        under[x] = line[x];
                                        under_layer[x] = layer[x];
                                        layer[x] = 0;
                                        line[x] = px & 0x7FFF;
                                        top_alpha[x] = a;
                                    }
                                }
                            } else {
                                for x in 0..256usize {
                                    let px = fb_row[x];
                                    if px & 0x8000 != 0 {
                                        let a = fa_row[x];
                                        if a < 31 {
                                            has_3d_trans = true;
                                        }
                                        under[x] = line[x];
                                        under_layer[x] = layer[x];
                                        layer[x] = 0;
                                        line[x] = px & 0x7FFF;
                                        top_alpha[x] = a;
                                    }
                                }
                            }
                            continue;
                        }
                        let use_ly = if bgcnt & 0x40 != 0 && bg_mos_v > 1 {
                            (ly as usize / bg_mos_v * bg_mos_v) as u16
                        } else {
                            ly
                        };
                        match BG_KIND[bg_mode.min(7)][bg] {
                            0 => Self::draw_text_bg(
                                engine_b, bg, dispcnt, bgcnt, use_ly, mmu, &bg_view,
                                has_win, &wmask, needs_under, bg_mos_h,
                                line, &mut layer, &mut under, &mut under_layer,
                            ),
                            1 => Self::draw_affine_bg(
                                io, bg, bgcnt, use_ly, mmu, &bg_view, pal_base,
                                has_win, &wmask, needs_under,
                                line, &mut layer, &mut under, &mut under_layer,
                            ),
                            2 => Self::draw_ext_bg(
                                io, bg, bgcnt, use_ly, mmu, &bg_view, pal_base,
                                has_win, &wmask, needs_under,
                                line, &mut layer, &mut under, &mut under_layer,
                            ),
                            3 => Self::draw_large_bitmap(
                                bgcnt, use_ly, mmu, &bg_view, pal_base,
                                has_win, &wmask, needs_under,
                                line, &mut layer, &mut under, &mut under_layer,
                            ),
                            _ => {}
                        }
                    }

                    if let Some(o) = &objs {
                        if o.prio_mask & (1 << prio) != 0 && o.min_x <= o.max_x {
                            let prio_u8 = prio as u8;
                            if needs_under {
                                for x in o.min_x..=o.max_x {
                                    if o.prio[x] == prio_u8 && (!has_win || wmask[x] & 0x10 != 0) {
                                        under[x] = line[x];
                                        under_layer[x] = layer[x];
                                        layer[x] = 4;
                                        line[x] = o.color[x];
                                        obj_semi[x] = o.semi[x];
                                        top_alpha[x] = 31;
                                    }
                                }
                            } else {
                                for x in o.min_x..=o.max_x {
                                    if o.prio[x] == prio_u8 && (!has_win || wmask[x] & 0x10 != 0) {
                                        line[x] = o.color[x];
                                    }
                                }
                            }
                        }
                    }
                }

                // BLDCNT color effects + forced semi-transparent OBJ + translucent 3D alpha.
                if effect != 0 || has_semi || has_3d_trans {
                    let first = bldcnt as u32 & 0x3F;
                    let second = (bldcnt as u32 >> 8) & 0x3F;
                    let bldalpha = rd16(&mmu.arm9_io, io + 0x52);
                    let eva = (bldalpha as u32 & 0x1F).min(16);
                    let evb = ((bldalpha as u32 >> 8) & 0x1F).min(16);
                    let evy = (mmu.arm9_io[io + 0x54] as u32 & 0x1F).min(16);

                    for x in 0..256usize {
                        if layer[x] == 0 && top_alpha[x] < 31 && (!has_win || wmask[x] & 0x20 != 0) {
                            let a = u32::from(top_alpha[x]);
                            line[x] = Self::alpha_blend_31(line[x], under[x], a, 31 - a);
                            continue;
                        }
                        if layer[x] == 4 && obj_semi[x] && (second >> under_layer[x]) & 1 != 0 {
                            line[x] = Self::alpha_blend(line[x], under[x], eva, evb);
                            continue;
                        }
                        if effect == 0
                            || (first >> layer[x]) & 1 == 0
                            || (has_win && wmask[x] & 0x20 == 0)
                        {
                            continue;
                        }
                        line[x] = match effect {
                            1 if (second >> under_layer[x]) & 1 != 0 => {
                                Self::alpha_blend(line[x], under[x], eva, evb)
                            }
                            2 => Self::brighten(line[x], evy),
                            3 => Self::darken(line[x], evy),
                            _ => line[x],
                        };
                    }
                }
            }
            2 => {
                let bank = (dispcnt >> 18) & 3;
                let base = (bank * 0x20000 + u32::from(ly) * 512) as usize;
                let view = mmu.vram.lcdc_view();
                if let Some(src) = view.row_slice(base, 512) {
                    for (px, b) in line.iter_mut().zip(src.chunks_exact(2)) {
                        *px = u16::from_le_bytes([b[0], b[1]]) & 0x7FFF;
                    }
                } else {
                    for (x, px) in line.iter_mut().enumerate() {
                        *px = view.read_u16(base + x * 2) & 0x7FFF;
                    }
                }
            }
            _ => line.fill(backdrop),
        }

        let bright = rd16(&mmu.arm9_io, io + 0x6C);
        let f = (bright as u32 & 0x1F).min(16);
        if f > 0 {
            match (bright >> 14) & 3 {
                1 => line.iter_mut().for_each(|p| *p = Self::brighten(*p, f)),
                2 => line.iter_mut().for_each(|p| *p = Self::darken(*p, f)),
                _ => {}
            }
        }
    }

    fn build_window_mask(
        io: usize,
        ly: u16,
        dispcnt: u32,
        mmu: &NdsMmu,
        objs: Option<&ObjLine>,
    ) -> [u8; 256] {
        let win_enable = (dispcnt >> 13) & 7;
        if win_enable == 0 {
            return [0x3F; 256];
        }
        let winin = rd16(&mmu.arm9_io, io + 0x48);
        let winout = rd16(&mmu.arm9_io, io + 0x4A);
        let mut m = [(winout & 0x3F) as u8; 256];

        if (win_enable & 4) != 0 {
            if let Some(o) = objs {
                if o.has_objwin {
                    let objw = ((winout >> 8) & 0x3F) as u8;
                    for x in 0..256 {
                        if o.objwin[x] {
                            m[x] = objw;
                        }
                    }
                }
            }
        }
        for w in [1usize, 0] {
            if (win_enable >> w) & 1 == 0 {
                continue;
            }
            let h = rd16(&mmu.arm9_io, io + 0x40 + w * 2);
            let v = rd16(&mmu.arm9_io, io + 0x44 + w * 2);
            let (y1, y2) = (v >> 8, v & 0xFF);
            let in_y = if y1 <= y2 { ly >= y1 && ly < y2 } else { ly >= y1 || ly < y2 };
            if !in_y {
                continue;
            }
            let bits = (if w == 0 { winin } else { winin >> 8 }) as u8 & 0x3F;
            let (x1, x2) = ((h >> 8) as usize, (h & 0xFF) as usize);
            if x1 <= x2 {
                m[x1..x2.min(256)].fill(bits);
            } else {
                m[x1.min(256)..].fill(bits);
                m[..x2.min(256)].fill(bits);
            }
        }
        m
    }

    #[inline(always)]
    fn brighten(c: u16, f: u32) -> u16 {
        let ch = |v: u32| v + (31 - v) * f / 16;
        (ch(c as u32 & 31) | (ch((c as u32 >> 5) & 31) << 5) | (ch((c as u32 >> 10) & 31) << 10))
            as u16
    }

    #[inline(always)]
    fn darken(c: u16, f: u32) -> u16 {
        let ch = |v: u32| v - v * f / 16;
        (ch(c as u32 & 31) | (ch((c as u32 >> 5) & 31) << 5) | (ch((c as u32 >> 10) & 31) << 10))
            as u16
    }

    #[inline(always)]
    fn alpha_blend(top: u16, under: u16, eva: u32, evb: u32) -> u16 {
        let ch = |t: u32, u: u32| ((t * eva + u * evb) / 16).min(31);
        (ch(top as u32 & 31, under as u32 & 31)
            | (ch((top as u32 >> 5) & 31, (under as u32 >> 5) & 31) << 5)
            | (ch((top as u32 >> 10) & 31, (under as u32 >> 10) & 31) << 10)) as u16
    }

    #[inline(always)]
    fn alpha_blend_31(top: u16, under: u16, a: u32, b: u32) -> u16 {
        let ch = |t: u32, u: u32| ((t * a + u * b) / 31).min(31);
        (ch(top as u32 & 31, under as u32 & 31)
            | (ch((top as u32 >> 5) & 31, (under as u32 >> 5) & 31) << 5)
            | (ch((top as u32 >> 10) & 31, (under as u32 >> 10) & 31) << 10)) as u16
    }

    fn draw_objs(
        engine_b: bool,
        ly: u16,
        dispcnt: u32,
        mmu: &NdsMmu,
        oam_cache: Option<&mut OamEngineCache>,
    ) -> Option<ObjLine> {
        let oam_base = if engine_b { 0x400usize } else { 0 };
        let map_1d = dispcnt & 0x10 != 0;
        let boundary = (dispcnt >> 20) & 3;
        let bmp_1d = dispcnt & 0x40 != 0;
        let bmp_bound = (dispcnt >> 22) & 1;
        let pal_base = if engine_b { 0x600usize } else { 0x200 };
        let view = if engine_b { mmu.vram.obj_b_view() } else { mmu.vram.obj_a_view() };
        let ly_u32 = u32::from(ly);

        if let Some(cache) = oam_cache {
            cache.ensure_fresh(engine_b, &mmu.oam, mmu.oam_version);
            let count = cache.counts[ly as usize] as usize;
            if count == 0 {
                return None;
            }
            let start = cache.starts[ly as usize] as usize;
            let mut out = ObjLine::empty();
            for &idx in &cache.buckets[start..start + count] {
                let e = &cache.entries[idx as usize];
                let row = ly_u32.wrapping_sub(e.y0) & 0xFF;
                Self::draw_single_obj(
                    e, row, map_1d, boundary, bmp_1d, bmp_bound, pal_base, mmu, &view, &mut out,
                );
            }
            return Some(out);
        }

        let mut out: Option<ObjLine> = None;
        for i in 0..128usize {
            let e = OamEntry::decode(&mmu.oam, oam_base, i);
            if !e.active {
                continue;
            }
            let row = ly_u32.wrapping_sub(e.y0) & 0xFF;
            if row >= e.ah {
                continue;
            }
            let dst = out.get_or_insert_with(ObjLine::empty);
            Self::draw_single_obj(
                &e, row, map_1d, boundary, bmp_1d, bmp_bound, pal_base, mmu, &view, dst,
            );
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_single_obj(
        e: &OamEntry,
        row: u32,
        map_1d: bool,
        boundary: u32,
        bmp_1d: bool,
        bmp_bound: u32,
        pal_base: usize,
        mmu: &NdsMmu,
        view: &VramSlotView<'_>,
        out: &mut ObjLine,
    ) {
        if e.mode == 3 {
            // Bitmap OBJ (16bpp direct BGR555).
            let stride = if bmp_1d { e.w } else if bmp_bound != 0 { 256 } else { 128 };
            let base = if bmp_1d {
                e.tile * (128 << bmp_bound)
            } else {
                let mask_x = if bmp_bound != 0 { 0x1F } else { 0x0F };
                ((e.tile & mask_x) * 16) + ((e.tile & !mask_x) * 128)
            };
            if e.rotscale {
                let dx0 = e.sx_start as i32 - (e.aw / 2) as i32;
                let dy = row as i32 - (e.ah / 2) as i32;
                let mut rx = e.pa * dx0 + e.pb * dy + (((e.w / 2) as i32) << 8);
                let mut ry = e.pc * dx0 + e.pd * dy + (((e.h / 2) as i32) << 8);
                for sx in e.sx_start..e.sx_end {
                    let tx = rx >> 8;
                    let ty = ry >> 8;
                    rx = rx.wrapping_add(e.pa);
                    ry = ry.wrapping_add(e.pc);
                    let x = (e.x0 + sx as i32) as usize;
                    if e.oprio >= out.prio[x] {
                        continue;
                    }
                    if tx < 0 || ty < 0 || tx >= e.w as i32 || ty >= e.h as i32 {
                        continue;
                    }
                    let off = (base + (ty as u32 * stride + tx as u32) * 2) as usize;
                    let col = view.read_u16(off);
                    if col & 0x8000 != 0 {
                        out.record_px(x, col & 0x7FFF, e.oprio, false);
                    }
                }
            } else {
                let py = if e.vflip { e.h - 1 - row } else { row };
                let row_off = base + py * stride * 2;
                for sx in e.sx_start..e.sx_end {
                    let x = (e.x0 + sx as i32) as usize;
                    if e.oprio >= out.prio[x] {
                        continue;
                    }
                    let px = if e.hflip { e.w - 1 - sx } else { sx };
                    let col = view.read_u16((row_off + px * 2) as usize);
                    if col & 0x8000 != 0 {
                        out.record_px(x, col & 0x7FFF, e.oprio, false);
                    }
                }
            }
            return;
        }

        let is_objwin = e.mode == 2;
        let is_semi = e.mode == 1;
        let tiles_per_row = e.w / 8;

        if e.rotscale {
            let dx0 = e.sx_start as i32 - (e.aw / 2) as i32;
            let dy = row as i32 - (e.ah / 2) as i32;
            let mut rx = e.pa * dx0 + e.pb * dy + (((e.w / 2) as i32) << 8);
            let mut ry = e.pc * dx0 + e.pd * dy + (((e.h / 2) as i32) << 8);
            let base_1d = e.tile * (32 << boundary);
            for sx in e.sx_start..e.sx_end {
                let tx_px = rx >> 8;
                let ty_px = ry >> 8;
                rx = rx.wrapping_add(e.pa);
                ry = ry.wrapping_add(e.pc);
                let x = (e.x0 + sx as i32) as usize;
                if !is_objwin && e.oprio >= out.prio[x] {
                    continue;
                }
                if tx_px < 0 || ty_px < 0 || tx_px >= e.w as i32 || ty_px >= e.h as i32 {
                    continue;
                }
                let (px, py) = (tx_px as u32, ty_px as u32);
                let (tx, ty, ipx, ipy) = (px / 8, py / 8, px & 7, py & 7);
                let ci = if e.color256 {
                    let t = if map_1d {
                        base_1d + (ty * tiles_per_row + tx) * 64
                    } else {
                        (e.tile + ty * 32 + tx * 2) * 32
                    };
                    view.read((t + ipy * 8 + ipx) as usize) as usize
                } else {
                    let t = if map_1d {
                        base_1d + (ty * tiles_per_row + tx) * 32
                    } else {
                        (e.tile + ty * 32 + tx) * 32
                    };
                    let raw = view.read((t + ipy * 4 + ipx / 2) as usize);
                    (if ipx & 1 != 0 { raw >> 4 } else { raw & 0xF }) as usize
                };
                if ci == 0 {
                    continue;
                }
                if is_objwin {
                    out.objwin[x] = true;
                    out.has_objwin = true;
                } else {
                    let pi = if e.color256 { ci } else { e.pal16 * 16 + ci };
                    let col = rd16(&mmu.palette_ram, pal_base + pi * 2) & 0x7FFF;
                    out.record_px(x, col, e.oprio, is_semi);
                }
            }
            return;
        }

        // Non-rotscale tiled OBJ with 8px tile-row caching.
        let py = if e.vflip { e.h - 1 - row } else { row };
        let ty = py / 8;
        let ipy = py & 7;
        let base_1d = e.tile * (32 << boundary);
        let mut cached_tx = u32::MAX;
        let mut row_base = 0usize;
        let mut row_u32 = 0u32;

        if e.color256 {
            for sx in e.sx_start..e.sx_end {
                let x = (e.x0 + sx as i32) as usize;
                if !is_objwin && e.oprio >= out.prio[x] {
                    continue;
                }
                let px = if e.hflip { e.w - 1 - sx } else { sx };
                let tx = px / 8;
                if tx != cached_tx {
                    cached_tx = tx;
                    let t = if map_1d {
                        base_1d + (ty * tiles_per_row + tx) * 64
                    } else {
                        (e.tile + ty * 32 + tx * 2) * 32
                    };
                    row_base = (t + ipy * 8) as usize;
                }
                let ci = view.read(row_base + (px & 7) as usize) as usize;
                if ci == 0 {
                    continue;
                }
                if is_objwin {
                    out.objwin[x] = true;
                    out.has_objwin = true;
                } else {
                    let col = rd16(&mmu.palette_ram, pal_base + ci * 2) & 0x7FFF;
                    out.record_px(x, col, e.oprio, is_semi);
                }
            }
        } else {
            let obj_pal = pal_base + e.pal16 * 32;
            for sx in e.sx_start..e.sx_end {
                let x = (e.x0 + sx as i32) as usize;
                if !is_objwin && e.oprio >= out.prio[x] {
                    continue;
                }
                let px = if e.hflip { e.w - 1 - sx } else { sx };
                let tx = px / 8;
                if tx != cached_tx {
                    cached_tx = tx;
                    let t = if map_1d {
                        base_1d + (ty * tiles_per_row + tx) * 32
                    } else {
                        (e.tile + ty * 32 + tx) * 32
                    };
                    row_u32 = view.read_u32((t + ipy * 4) as usize);
                }
                let ci = ((row_u32 >> ((px & 7) * 4)) & 0xF) as usize;
                if ci == 0 {
                    continue;
                }
                if is_objwin {
                    out.objwin[x] = true;
                    out.has_objwin = true;
                } else {
                    let col = rd16(&mmu.palette_ram, obj_pal + ci * 2) & 0x7FFF;
                    out.record_px(x, col, e.oprio, is_semi);
                }
            }
        }
    }

    /// Text BG using aligned 8-pixel tile spans with `read_u16`/`read_u32`/`row8` fast paths.
    #[allow(clippy::too_many_arguments)]
    fn draw_text_bg(
        engine_b: bool,
        bg: usize,
        dispcnt: u32,
        bgcnt: u16,
        ly: u16,
        mmu: &NdsMmu,
        view: &VramSlotView<'_>,
        has_win: bool,
        wmask: &[u8; 256],
        needs_under: bool,
        mos_h: usize,
        line: &mut [u16; 256],
        layer: &mut [u8; 256],
        under: &mut [u16; 256],
        under_layer: &mut [u8; 256],
    ) {
        let io = if engine_b { 0x1000usize } else { 0 };
        let (gchar, gscreen) = if engine_b {
            (0usize, 0usize)
        } else {
            (
                (((dispcnt >> 24) & 7) * 0x1_0000) as usize,
                (((dispcnt >> 27) & 7) * 0x1_0000) as usize,
            )
        };
        let char_base = gchar + ((bgcnt as usize >> 2) & 0xF) * 0x4000;
        let screen_base = gscreen + ((bgcnt as usize >> 8) & 0x1F) * 0x800;
        let color256 = (bgcnt & 0x80) != 0;
        let size = (bgcnt >> 14) & 3;
        let (w_mask, h_mask) = match size {
            0 => (255u32, 255u32),
            1 => (511, 255),
            2 => (255, 511),
            _ => (511, 511),
        };
        let hofs = u32::from(rd16(&mmu.arm9_io, io + 0x10 + bg * 4) & 0x1FF);
        let vofs = u32::from(rd16(&mmu.arm9_io, io + 0x12 + bg * 4) & 0x1FF);
        let pal_base = if engine_b { 0x400usize } else { 0 };
        let use_mos = (bgcnt & 0x40 != 0) && mos_h > 1;
        let y = (u32::from(ly) + vofs) & h_mask;
        let tile_y = (y >> 3) & 31;
        let sbb_y = match size {
            2 => y >> 8,
            3 => (y >> 8) << 1,
            _ => 0,
        };
        let win_bit = 1u8 << bg;
        let bg_u8 = bg as u8;

        if !use_mos {
            let mut xi = 0usize;
            while xi < 256 {
                let xx0 = (xi as u32 + hofs) & w_mask;
                let sub_x = (xx0 & 7) as usize;
                let span_len = (8 - sub_x).min(256 - xi);
                let sbb = match size {
                    1 => xx0 >> 8,
                    3 => (xx0 >> 8) | sbb_y,
                    _ => sbb_y,
                };
                let map_off = screen_base + (sbb * 0x800 + (tile_y * 32 + ((xx0 >> 3) & 31)) * 2) as usize;
                let entry = view.read_u16(map_off);
                let tile = (entry & 0x3FF) as usize;
                let py = if entry & 0x800 != 0 { 7 - (y & 7) } else { y & 7 } as usize;
                let hflip = entry & 0x400 != 0;

                if color256 {
                    let row_base = char_base + tile * 64 + py * 8;
                    if let Some(row8) = view.row8(row_base) {
                        if u64::from_le_bytes(row8.try_into().expect("row8 len")) == 0 {
                            xi += span_len;
                            continue;
                        }
                        for k in 0..span_len {
                            let x = xi + k;
                            if has_win && wmask[x] & win_bit == 0 {
                                continue;
                            }
                            let px = if hflip { 7 - (sub_x + k) } else { sub_x + k };
                            let ci = row8[px] as usize;
                            if ci == 0 {
                                continue;
                            }
                            if needs_under {
                                under[x] = line[x];
                                under_layer[x] = layer[x];
                                layer[x] = bg_u8;
                            }
                            line[x] = rd16(&mmu.palette_ram, pal_base + ci * 2) & 0x7FFF;
                        }
                    } else {
                        for k in 0..span_len {
                            let x = xi + k;
                            if has_win && wmask[x] & win_bit == 0 {
                                continue;
                            }
                            let px = if hflip { 7 - (sub_x + k) } else { sub_x + k };
                            let ci = view.read(row_base + px) as usize;
                            if ci == 0 {
                                continue;
                            }
                            if needs_under {
                                under[x] = line[x];
                                under_layer[x] = layer[x];
                                layer[x] = bg_u8;
                            }
                            line[x] = rd16(&mmu.palette_ram, pal_base + ci * 2) & 0x7FFF;
                        }
                    }
                } else {
                    let row_u32 = view.read_u32(char_base + tile * 32 + py * 4);
                    if row_u32 == 0 {
                        xi += span_len;
                        continue;
                    }
                    let pal_off = pal_base + ((entry >> 12) & 0xF) as usize * 32;
                    for k in 0..span_len {
                        let x = xi + k;
                        if has_win && wmask[x] & win_bit == 0 {
                            continue;
                        }
                        let px = if hflip { 7 - (sub_x + k) } else { sub_x + k };
                        let ci = ((row_u32 >> (px * 4)) & 0xF) as usize;
                        if ci == 0 {
                            continue;
                        }
                        if needs_under {
                            under[x] = line[x];
                            under_layer[x] = layer[x];
                            layer[x] = bg_u8;
                        }
                        line[x] = rd16(&mmu.palette_ram, pal_off + ci * 2) & 0x7FFF;
                    }
                }
                xi += span_len;
            }
            return;
        }

        // Mosaic horizontal path.
        let mut cached_map_off = usize::MAX;
        let mut row_base = 0usize;
        let mut hflip = false;
        let mut pal_bank = 0usize;
        for xi in 0..256usize {
            let sx = (xi / mos_h * mos_h) as u32;
            let xx = (sx + hofs) & w_mask;
            let sbb = match size {
                1 => xx >> 8,
                3 => (xx >> 8) | sbb_y,
                _ => sbb_y,
            };
            let map_off = screen_base + (sbb * 0x800 + (tile_y * 32 + ((xx >> 3) & 31)) * 2) as usize;
            if map_off != cached_map_off {
                cached_map_off = map_off;
                let entry = view.read_u16(map_off);
                let tile = (entry & 0x3FF) as usize;
                let py = if entry & 0x800 != 0 { 7 - (y & 7) } else { y & 7 } as usize;
                hflip = entry & 0x400 != 0;
                row_base = if color256 {
                    char_base + tile * 64 + py * 8
                } else {
                    char_base + tile * 32 + py * 4
                };
                pal_bank = ((entry >> 12) & 0xF) as usize * 16;
            }
            if has_win && wmask[xi] & win_bit == 0 {
                continue;
            }
            let px = if hflip { 7 - (xx & 7) } else { xx & 7 } as usize;
            let color_idx = if color256 {
                view.read(row_base + px) as usize
            } else {
                let b = view.read(row_base + px / 2);
                (if px & 1 != 0 { b >> 4 } else { b & 0xF }) as usize
            };
            if color_idx == 0 {
                continue;
            }
            let pal_idx = if color256 { color_idx } else { pal_bank + color_idx };
            if needs_under {
                under[xi] = line[xi];
                under_layer[xi] = layer[xi];
                layer[xi] = bg_u8;
            }
            line[xi] = rd16(&mmu.palette_ram, pal_base + pal_idx * 2) & 0x7FFF;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_affine_bg(
        io: usize,
        bg: usize,
        bgcnt: u16,
        ly: u16,
        mmu: &NdsMmu,
        view: &VramSlotView<'_>,
        pal_base: usize,
        has_win: bool,
        wmask: &[u8; 256],
        needs_under: bool,
        line: &mut [u16; 256],
        layer: &mut [u8; 256],
        under: &mut [u16; 256],
        under_layer: &mut [u8; 256],
    ) {
        let reg = io + if bg == 2 { 0x20usize } else { 0x30usize };
        let pa = rd16(&mmu.arm9_io, reg) as i16 as i32;
        let pb = rd16(&mmu.arm9_io, reg + 2) as i16 as i32;
        let pc = rd16(&mmu.arm9_io, reg + 4) as i16 as i32;
        let pd = rd16(&mmu.arm9_io, reg + 6) as i16 as i32;
        let mut rx = sign_ext_28(rd32(&mmu.arm9_io, reg + 8)).wrapping_add(pb * i32::from(ly));
        let mut ry = sign_ext_28(rd32(&mmu.arm9_io, reg + 12)).wrapping_add(pd * i32::from(ly));
        let size_px = 128i32 << ((bgcnt >> 14) & 3);
        let size_mask = size_px - 1;
        let tiles_per_row = (size_px / 8) as usize;
        let wrap = (bgcnt & (1 << 13)) != 0;
        let char_base = ((bgcnt as usize >> 2) & 0xF) * 0x4000;
        let screen_base = ((bgcnt as usize >> 8) & 0x1F) * 0x800;
        let win_bit = 1u8 << bg;
        let bg_u8 = bg as u8;

        // Identity / pure-translate fast path: `ty` constant across the entire scanline.
        if pb == 0 && pc == 0 && pa == 0x100 {
            let mut tx = rx >> 8;
            let mut ty = ry >> 8;
            if wrap {
                ty &= size_mask;
            } else if ty < 0 || ty >= size_px {
                return;
            }
            let row_map = screen_base + (ty as usize / 8) * tiles_per_row;
            let py = ty as usize & 7;
            let mut cached_tx_tile = usize::MAX;
            let mut row_base = 0usize;
            for x in 0..256usize {
                let mut cur_tx = tx;
                tx = tx.wrapping_add(1);
                if has_win && wmask[x] & win_bit == 0 {
                    continue;
                }
                if wrap {
                    cur_tx &= size_mask;
                } else if cur_tx < 0 || cur_tx >= size_px {
                    continue;
                }
                let tx_tile = cur_tx as usize / 8;
                if tx_tile != cached_tx_tile {
                    cached_tx_tile = tx_tile;
                    let tile = view.read(row_map + tx_tile) as usize;
                    row_base = char_base + tile * 64 + py * 8;
                }
                let ci = view.read(row_base + (cur_tx as usize & 7)) as usize;
                if ci == 0 {
                    continue;
                }
                if needs_under {
                    under[x] = line[x];
                    under_layer[x] = layer[x];
                    layer[x] = bg_u8;
                }
                line[x] = rd16(&mmu.palette_ram, pal_base + ci * 2) & 0x7FFF;
            }
            return;
        }

        let mut cached_tile_key = usize::MAX;
        let mut tile_char_base = 0usize;
        for x in 0..256usize {
            let (mut tx, mut ty) = (rx >> 8, ry >> 8);
            rx = rx.wrapping_add(pa);
            ry = ry.wrapping_add(pc);
            if has_win && wmask[x] & win_bit == 0 {
                continue;
            }
            if wrap {
                tx &= size_mask;
                ty &= size_mask;
            } else if tx < 0 || ty < 0 || tx >= size_px || ty >= size_px {
                continue;
            }
            let tile_key = (ty as usize / 8) * tiles_per_row + (tx as usize / 8);
            if tile_key != cached_tile_key {
                cached_tile_key = tile_key;
                let tile = view.read(screen_base + tile_key) as usize;
                tile_char_base = char_base + tile * 64;
            }
            let ci = view.read(tile_char_base + (ty as usize & 7) * 8 + (tx as usize & 7)) as usize;
            if ci == 0 {
                continue;
            }
            if needs_under {
                under[x] = line[x];
                under_layer[x] = layer[x];
                layer[x] = bg_u8;
            }
            line[x] = rd16(&mmu.palette_ram, pal_base + ci * 2) & 0x7FFF;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_ext_bg(
        io: usize,
        bg: usize,
        bgcnt: u16,
        ly: u16,
        mmu: &NdsMmu,
        view: &VramSlotView<'_>,
        pal_base: usize,
        has_win: bool,
        wmask: &[u8; 256],
        needs_under: bool,
        line: &mut [u16; 256],
        layer: &mut [u8; 256],
        under: &mut [u16; 256],
        under_layer: &mut [u8; 256],
    ) {
        let reg = io + if bg == 2 { 0x20usize } else { 0x30usize };
        let pa = rd16(&mmu.arm9_io, reg) as i16 as i32;
        let pb = rd16(&mmu.arm9_io, reg + 2) as i16 as i32;
        let pc = rd16(&mmu.arm9_io, reg + 4) as i16 as i32;
        let pd = rd16(&mmu.arm9_io, reg + 6) as i16 as i32;
        let mut rx = sign_ext_28(rd32(&mmu.arm9_io, reg + 8)).wrapping_add(pb * i32::from(ly));
        let mut ry = sign_ext_28(rd32(&mmu.arm9_io, reg + 12)).wrapping_add(pd * i32::from(ly));
        let wrap = (bgcnt & (1 << 13)) != 0;
        let size_idx = ((bgcnt >> 14) & 3) as usize;
        let is_bitmap = (bgcnt & 0x80) != 0;
        let is_direct = (bgcnt & 0x04) != 0;
        let win_bit = 1u8 << bg;
        let bg_u8 = bg as u8;

        if is_bitmap {
            const DIMS: [(i32, i32); 4] = [(128, 128), (256, 256), (512, 256), (512, 512)];
            let (w, h) = DIMS[size_idx];
            let (w_mask, h_mask) = (w - 1, h - 1);
            let base = ((bgcnt as usize >> 8) & 0x1F) * 0x4000;
            if is_direct {
                for x in 0..256usize {
                    let (mut tx, mut ty) = (rx >> 8, ry >> 8);
                    rx = rx.wrapping_add(pa);
                    ry = ry.wrapping_add(pc);
                    if has_win && wmask[x] & win_bit == 0 {
                        continue;
                    }
                    if wrap {
                        tx &= w_mask;
                        ty &= h_mask;
                    } else if tx < 0 || ty < 0 || tx >= w || ty >= h {
                        continue;
                    }
                    let c = view.read_u16(base + (ty as usize * w as usize + tx as usize) * 2);
                    if c & 0x8000 == 0 {
                        continue;
                    }
                    if needs_under {
                        under[x] = line[x];
                        under_layer[x] = layer[x];
                        layer[x] = bg_u8;
                    }
                    line[x] = c & 0x7FFF;
                }
            } else {
                for x in 0..256usize {
                    let (mut tx, mut ty) = (rx >> 8, ry >> 8);
                    rx = rx.wrapping_add(pa);
                    ry = ry.wrapping_add(pc);
                    if has_win && wmask[x] & win_bit == 0 {
                        continue;
                    }
                    if wrap {
                        tx &= w_mask;
                        ty &= h_mask;
                    } else if tx < 0 || ty < 0 || tx >= w || ty >= h {
                        continue;
                    }
                    let ci = view.read(base + ty as usize * w as usize + tx as usize) as usize;
                    if ci == 0 {
                        continue;
                    }
                    if needs_under {
                        under[x] = line[x];
                        under_layer[x] = layer[x];
                        layer[x] = bg_u8;
                    }
                    line[x] = rd16(&mmu.palette_ram, pal_base + ci * 2) & 0x7FFF;
                }
            }
            return;
        }

        // Extended 16-bit rotscale text map (tile, H/V flip) with tile lookup caching.
        let size_px = 128i32 << size_idx;
        let size_mask = size_px - 1;
        let tiles_per_row = (size_px / 8) as usize;
        let char_base = ((bgcnt as usize >> 2) & 0xF) * 0x4000;
        let screen_base = ((bgcnt as usize >> 8) & 0x1F) * 0x800;

        if pb == 0 && pc == 0 && pa == 0x100 {
            let mut tx = rx >> 8;
            let mut ty = ry >> 8;
            if wrap {
                ty &= size_mask;
            } else if ty < 0 || ty >= size_px {
                return;
            }
            let row_map = screen_base + (ty as usize / 8) * tiles_per_row * 2;
            let ty7 = ty as usize & 7;
            let mut cached_tx_tile = usize::MAX;
            let mut row_base = 0usize;
            let mut hflip = false;
            for x in 0..256usize {
                let mut cur_tx = tx;
                tx = tx.wrapping_add(1);
                if has_win && wmask[x] & win_bit == 0 {
                    continue;
                }
                if wrap {
                    cur_tx &= size_mask;
                } else if cur_tx < 0 || cur_tx >= size_px {
                    continue;
                }
                let tx_tile = cur_tx as usize / 8;
                if tx_tile != cached_tx_tile {
                    cached_tx_tile = tx_tile;
                    let entry = view.read_u16(row_map + tx_tile * 2);
                    let tile = (entry & 0x3FF) as usize;
                    hflip = entry & 0x400 != 0;
                    let py = if entry & 0x800 != 0 { 7 - ty7 } else { ty7 };
                    row_base = char_base + tile * 64 + py * 8;
                }
                let px = if hflip { 7 - (cur_tx as usize & 7) } else { cur_tx as usize & 7 };
                let ci = view.read(row_base + px) as usize;
                if ci == 0 {
                    continue;
                }
                if needs_under {
                    under[x] = line[x];
                    under_layer[x] = layer[x];
                    layer[x] = bg_u8;
                }
                line[x] = rd16(&mmu.palette_ram, pal_base + ci * 2) & 0x7FFF;
            }
            return;
        }

        let mut cached_tile_key = usize::MAX;
        let mut tile_char_base = 0usize;
        let mut hflip = false;
        let mut vflip = false;
        for x in 0..256usize {
            let (mut tx, mut ty) = (rx >> 8, ry >> 8);
            rx = rx.wrapping_add(pa);
            ry = ry.wrapping_add(pc);
            if has_win && wmask[x] & win_bit == 0 {
                continue;
            }
            if wrap {
                tx &= size_mask;
                ty &= size_mask;
            } else if tx < 0 || ty < 0 || tx >= size_px || ty >= size_px {
                continue;
            }
            let tile_key = (ty as usize / 8) * tiles_per_row + (tx as usize / 8);
            if tile_key != cached_tile_key {
                cached_tile_key = tile_key;
                let entry = view.read_u16(screen_base + tile_key * 2);
                tile_char_base = char_base + (entry & 0x3FF) as usize * 64;
                hflip = entry & 0x400 != 0;
                vflip = entry & 0x800 != 0;
            }
            let px = if hflip { 7 - (tx as usize & 7) } else { tx as usize & 7 };
            let py = if vflip { 7 - (ty as usize & 7) } else { ty as usize & 7 };
            let ci = view.read(tile_char_base + py * 8 + px) as usize;
            if ci == 0 {
                continue;
            }
            if needs_under {
                under[x] = line[x];
                under_layer[x] = layer[x];
                layer[x] = bg_u8;
            }
            line[x] = rd16(&mmu.palette_ram, pal_base + ci * 2) & 0x7FFF;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_large_bitmap(
        bgcnt: u16,
        ly: u16,
        mmu: &NdsMmu,
        view: &VramSlotView<'_>,
        pal_base: usize,
        has_win: bool,
        wmask: &[u8; 256],
        needs_under: bool,
        line: &mut [u16; 256],
        layer: &mut [u8; 256],
        under: &mut [u16; 256],
        under_layer: &mut [u8; 256],
    ) {
        let pa = rd16(&mmu.arm9_io, 0x20) as i16 as i32;
        let pb = rd16(&mmu.arm9_io, 0x22) as i16 as i32;
        let pc = rd16(&mmu.arm9_io, 0x24) as i16 as i32;
        let pd = rd16(&mmu.arm9_io, 0x26) as i16 as i32;
        let mut rx = sign_ext_28(rd32(&mmu.arm9_io, 0x28)).wrapping_add(pb * i32::from(ly));
        let mut ry = sign_ext_28(rd32(&mmu.arm9_io, 0x2C)).wrapping_add(pd * i32::from(ly));
        let (w, h) = if (bgcnt >> 14) & 1 != 0 { (1024i32, 512i32) } else { (512i32, 1024i32) };
        let (w_mask, h_mask) = (w - 1, h - 1);
        let wrap = (bgcnt & (1 << 13)) != 0;
        for x in 0..256usize {
            let (mut tx, mut ty) = (rx >> 8, ry >> 8);
            rx = rx.wrapping_add(pa);
            ry = ry.wrapping_add(pc);
            if has_win && wmask[x] & 4 == 0 {
                continue;
            }
            if wrap {
                tx &= w_mask;
                ty &= h_mask;
            } else if tx < 0 || ty < 0 || tx >= w || ty >= h {
                continue;
            }
            let ci = view.read(ty as usize * w as usize + tx as usize) as usize;
            if ci == 0 {
                continue;
            }
            if needs_under {
                under[x] = line[x];
                under_layer[x] = layer[x];
                layer[x] = 2;
            }
            line[x] = rd16(&mmu.palette_ram, pal_base + ci * 2) & 0x7FFF;
        }
    }
}

impl Snap for NdsPpu {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.cycle_accumulator.snap(v);
        self.frame_completed.snap(v);
        self.frame_count.snap(v);
        if v.loading() {
            self.oam_cache[0].invalidate();
            self.oam_cache[1].invalidate();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferred_gx_resolves_only_when_a_visible_scanline_is_composed() {
        let mut mmu = NdsMmu::new();
        let mut ppu = NdsPpu::new();
        let mut video = vec![0; 256 * 384];
        mmu.gx.engine.clear_px = 0x9234;
        mmu.gx.engine.swap_buffers(&mmu.vram, false);
        ppu.tick(2130 * 192, &mut mmu, &mut video, false);
        assert_eq!(mmu.gx.engine.fb[0], 0);
        mmu.gx.engine.clear_px = 0xFFFF;
        ppu.tick(2130 * 71, &mut mmu, &mut video, true);
        assert_eq!(mmu.gx.engine.fb[0], 0x9234);
    }

    #[test]
    fn dispstat_vcount_setting_decodes_the_split_field() {
        assert_eq!(vcount_setting(0x6400), 100);
        assert_eq!(vcount_setting(0xC800), 200);
        assert_eq!(vcount_setting(0x0080), 256);
        assert_eq!(vcount_setting(0x0680), 262);
        assert_eq!(vcount_setting(0x643F), 100);
    }

    #[test]
    fn obj_sprite_flips_clips_affine_and_priority() {
        let mut mmu = NdsMmu::new();
        mmu.arm9_io[0] = 0x10;
        mmu.arm9_io[1] = 0x11;
        mmu.arm9_io[2] = 0x01;
        mmu.arm9_io[0x305] = 0x80;
        mmu.vram.banks[5].control = 0x82;
        let f = &mut mmu.vram.banks[5].data;
        f[32] = 0x01;
        f[35] = 0x20;
        f[36..64].fill(0x33);
        for (idx, col) in [(1usize, 0x001Fu16), (2, 0x03E0), (3, 0x7C00)] {
            mmu.palette_ram[0x200 + idx * 2..0x200 + idx * 2 + 2].copy_from_slice(&col.to_le_bytes());
        }
        let x = (-4i32 & 0x1FF) as u16;
        mmu.oam[0..2].copy_from_slice(&20u16.to_le_bytes());
        mmu.oam[2..4].copy_from_slice(&x.to_le_bytes());
        mmu.oam[4..6].copy_from_slice(&1u16.to_le_bytes());
        let ppu = NdsPpu::new();
        let mut fb = vec![0u16; 256 * 384];
        ppu.render_scanline(20, &mmu, &mut fb);
        assert_eq!((fb[20 * 256 + 3], fb[20 * 256]), (0x03E0, 0));
        mmu.oam[2..4].copy_from_slice(&(x | 0x1000).to_le_bytes());
        ppu.render_scanline(20, &mmu, &mut fb);
        assert_eq!(fb[20 * 256 + 3], 0x001F);

        // Affine + double-size.
        mmu.oam[0..2].copy_from_slice(&(20u16 | 0x300).to_le_bytes());
        mmu.oam[2..4].copy_from_slice(&100u16.to_le_bytes());
        mmu.oam[6..8].copy_from_slice(&0x0100u16.to_le_bytes());
        mmu.oam[30..32].copy_from_slice(&0x0100u16.to_le_bytes());
        ppu.render_scanline(29, &mmu, &mut fb);
        assert_eq!((fb[29 * 256 + 104], fb[29 * 256 + 102]), (0x7C00, 0));
    }

    #[test]
    fn obj_overlap_win0_blend_master_bright_and_bg0_3d() {
        let mut mmu = NdsMmu::new();
        mmu.arm9_io[0] = 0x10;
        mmu.arm9_io[1] = 0x31;
        mmu.arm9_io[2] = 0x01;
        mmu.arm9_io[0x305] = 0x80;
        mmu.vram.banks[5].control = 0x82;
        mmu.vram.banks[5].data[32..64].fill(0x11);
        mmu.vram.banks[5].data[64..96].fill(0x22);
        mmu.palette_ram[0x202..0x204].copy_from_slice(&0x001Fu16.to_le_bytes());
        mmu.palette_ram[0x204..0x206].copy_from_slice(&0x03E0u16.to_le_bytes());
        mmu.oam[0..6].copy_from_slice(&[20, 0, 50, 0, 1, 0x04]); // prio 1
        mmu.oam[8..14].copy_from_slice(&[20, 0, 50, 0, 2, 0x00]); // prio 0
        mmu.arm9_io[0x40] = 54;
        mmu.arm9_io[0x41] = 50;
        mmu.arm9_io[0x44] = 192;
        mmu.arm9_io[0x48] = 0x10;
        let ppu = NdsPpu::new();
        let mut fb = vec![0u16; 256 * 384];
        ppu.render_scanline(20, &mmu, &mut fb);
        assert_eq!((fb[20 * 256 + 49], fb[20 * 256 + 50]), (0, 0x03E0));

        // Semi-transparent OBJ blend + MASTER_BRIGHT math.
        assert_eq!(NdsPpu::alpha_blend(0x7FFF, 0, 0, 16), 0);
        assert_eq!(NdsPpu::alpha_blend(0x7FFF, 0, 8, 8), 15 | (15 << 5) | (15 << 10));
        assert_eq!(NdsPpu::alpha_blend(0x7FFF, 0x7FFF, 16, 16), 0x7FFF);

        // BG0 3D output.
        mmu.arm9_io[0] = 0x08;
        mmu.arm9_io[1] = 0x01;
        mmu.gx.engine.fb[7 * 256 + 5] = 0x8000 | 0x001F;
        ppu.render_scanline(7, &mmu, &mut fb);
        assert_eq!((fb[7 * 256 + 5], fb[7 * 256 + 6]), (0x001F, 0));

        // MASTER_BRIGHT fade-down.
        mmu.arm9_io[2] = 0;
        mmu.arm9_io[0x6C] = 0x08;
        mmu.arm9_io[0x6D] = 0x80;
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!(fb[0], 16 | (16 << 5) | (16 << 10));
    }

    #[test]
    fn oam_bucketing_matches_direct_scan_and_rebuilds_on_midframe_write() {
        let mut mmu = NdsMmu::new();
        mmu.arm9_io[0] = 0x10;
        mmu.arm9_io[1] = 0x31; // OBJ + WIN0
        mmu.arm9_io[2] = 0x01;
        mmu.arm9_io[0x305] = 0x80;
        mmu.arm9_io[0x40] = 200;
        mmu.arm9_io[0x41] = 0;
        mmu.arm9_io[0x44] = 192;
        mmu.arm9_io[0x48] = 0x3F;
        mmu.arm9_io[0x4A] = 0x3F;
        mmu.vram.banks[5].control = 0x82;
        mmu.vram.banks[5].data[32..64].fill(0x21);
        mmu.vram.banks[5].data[64..96].fill(0x33);
        mmu.palette_ram[0x202..0x204].copy_from_slice(&0x001Fu16.to_le_bytes());
        mmu.palette_ram[0x204..0x206].copy_from_slice(&0x03E0u16.to_le_bytes());
        mmu.palette_ram[0x206..0x208].copy_from_slice(&0x7C00u16.to_le_bytes());

        // Sprite 0: regular flipped at y=10, x=12, prio=1
        mmu.write_halfword_arm9(0x0700_0000, 10);
        mmu.write_halfword_arm9(0x0700_0002, 12 | 0x3000);
        mmu.write_halfword_arm9(0x0700_0004, 1 | (1 << 10));
        // Sprite 1: semi-transparent at y=10, x=14, prio=0
        mmu.write_halfword_arm9(0x0700_0008, 10 | 0x400);
        mmu.write_halfword_arm9(0x0700_000A, 14);
        mmu.write_halfword_arm9(0x0700_000C, 2);

        let mut ppu = NdsPpu::new();
        let mut fb_cached = vec![0u16; 256 * 384];
        let mut fb_direct = vec![0u16; 256 * 384];
        for ly in 0..32u16 {
            ppu.render_scanline_cached(ly, &mmu, &mut fb_cached);
            ppu.render_scanline(ly, &mmu, &mut fb_direct);
        }
        assert_eq!(fb_cached, fb_direct);
        assert_eq!(fb_cached[10 * 256 + 15], 0x7C00);

        // Mid-frame HBlank OAM mutation moves sprite 1 to x=40.
        mmu.write_halfword_arm9(0x0700_000A, 40);
        ppu.render_scanline_cached(10, &mmu, &mut fb_cached);
        ppu.render_scanline(10, &mmu, &mut fb_direct);
        assert_eq!(fb_cached[10 * 256..11 * 256], fb_direct[10 * 256..11 * 256]);
        assert_eq!(fb_cached[10 * 256 + 40], 0x7C00);
    }

    #[test]
    fn text_bg_tile_spans_match_4bpp_8bpp_flip_scroll_and_mosaic() {
        let mut mmu = NdsMmu::new();
        mmu.arm9_io[2] = 0x01; // Engine A normal display
        mmu.arm9_io[1] = 0x01; // BG0 enabled
        mmu.arm9_io[0x305] = 0x80; // A on top
        mmu.vram.banks[0].control = 0x81; // BG-A slot 0
        // Tile 0: empty (zero-skip path). Tile 1: 4bpp row 0 = [1,2,3,4,0,0,0,0].
        mmu.vram.banks[0].data[32..36].copy_from_slice(&[0x21, 0x43, 0x00, 0x00]);
        // Screen map at 0x4000 (sbb 8): tile 1 normal, tile 1 hflip.
        mmu.vram.banks[0].data[0x4000..0x4002].copy_from_slice(&1u16.to_le_bytes());
        mmu.vram.banks[0].data[0x4002..0x4004].copy_from_slice(&(1u16 | 0x400).to_le_bytes());
        for (i, c) in [(1usize, 0x001Fu16), (2, 0x03E0), (3, 0x7C00), (4, 0x7FFF)] {
            mmu.palette_ram[i * 2..i * 2 + 2].copy_from_slice(&c.to_le_bytes());
        }
        // BG0CNT: screen base 8, char base 0, 4bpp.
        mmu.arm9_io[8..10].copy_from_slice(&((8u16 << 8)).to_le_bytes());
        mmu.arm9_io[0x10..0x12].copy_from_slice(&2u16.to_le_bytes()); // hofs = 2 (partial first span!)
        let ppu = NdsPpu::new();
        let mut fb = vec![0u16; 256 * 384];
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!(fb[0], 0x7C00); // xx=2 -> idx 3
        assert_eq!(fb[1], 0x7FFF); // xx=3 -> idx 4
        assert_eq!(fb[2], 0x0000); // xx=4 -> transparent
        assert_eq!(fb[13], 0x001F); // tile 1 hflip right edge (xx=15 -> px=0)

        // 8bpp tile 1 with hflip + empty tile 0 skip.
        mmu.vram.banks[0].data[64..72].copy_from_slice(&[1, 2, 0, 0, 0, 0, 0, 4]);
        mmu.arm9_io[8..10].copy_from_slice(&((8u16 << 8) | 0x80).to_le_bytes());
        mmu.arm9_io[0x10..0x12].copy_from_slice(&0u16.to_le_bytes());
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!((fb[0], fb[1], fb[7], fb[8], fb[15]), (0x001F, 0x03E0, 0x7FFF, 0x7FFF, 0x001F));
    }

    #[test]
    fn translucent_3d_blends_only_when_unoccluded() {
        let mut mmu = NdsMmu::new();
        // Engine A mode 0, BG0=3D (prio 1), BG1=text (prio 0, covers x=0..8), backdrop=red.
        mmu.arm9_io[0] = 0x08;
        mmu.arm9_io[1] = 0x03; // BG0 + BG1
        mmu.arm9_io[2] = 0x01;
        mmu.arm9_io[0x305] = 0x80;
        mmu.arm9_io[8..10].copy_from_slice(&1u16.to_le_bytes()); // BG0 prio 1
        mmu.arm9_io[10..12].copy_from_slice(&((8u16 << 8)).to_le_bytes()); // BG1 prio 0
        mmu.palette_ram[0..2].copy_from_slice(&0x001Fu16.to_le_bytes()); // backdrop red
        mmu.palette_ram[2..4].copy_from_slice(&0x7C00u16.to_le_bytes()); // BG1 blue
        mmu.vram.banks[0].control = 0x81;
        mmu.vram.banks[0].data[32..36].fill(0x11);
        mmu.vram.banks[0].data[0x4000..0x4002].copy_from_slice(&1u16.to_le_bytes());

        // 3D green at alpha=16 across x=0..16.
        for x in 0..16usize {
            mmu.gx.engine.fb[x] = 0x8000 | 0x03E0;
            mmu.gx.engine.fb_alpha[x] = 16;
        }
        let ppu = NdsPpu::new();
        let mut fb = vec![0u16; 256 * 384];
        ppu.render_scanline(0, &mmu, &mut fb);
        // x=0 occluded by higher-priority BG1 -> pure blue (no 3D blend).
        assert_eq!(fb[0], 0x7C00);
        // x=10 unoccluded -> green (a=16) over red backdrop (b=15).
        assert_eq!(fb[10], 15 | (16 << 5));
    }

    #[test]
    fn affine_identity_and_lcdc_mode2_and_powcnt_swap() {
        let mut mmu = NdsMmu::new();
        // Engine A mode 2 (affine BG2), identity matrix, A on BOTTOM.
        mmu.arm9_io[0] = 0x02;
        mmu.arm9_io[1] = 0x04; // BG2
        mmu.arm9_io[2] = 0x01;
        mmu.arm9_io[0x305] = 0x00; // A on bottom!
        mmu.arm9_io[12..14].copy_from_slice(&((2u16 << 8)).to_le_bytes()); // screen base 2 (0x1000)
        mmu.arm9_io[0x20..0x22].copy_from_slice(&0x0100u16.to_le_bytes()); // pa = 1.0
        mmu.arm9_io[0x26..0x28].copy_from_slice(&0x0100u16.to_le_bytes()); // pd = 1.0
        mmu.vram.banks[0].control = 0x81;
        mmu.vram.banks[0].data[0x1000] = 1;
        mmu.vram.banks[0].data[64..128].fill(2);
        mmu.palette_ram[4..6].copy_from_slice(&0x03E0u16.to_le_bytes());
        let ppu = NdsPpu::new();
        let mut fb = vec![0u16; 256 * 384];
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!(fb[0], 0x7FFF); // top screen (Engine B, display mode 0) forced white
        assert_eq!(fb[192 * 256], 0x03E0); // bottom screen (Engine A) green

        // Non-identity affine rotation (90 deg swap: pa=0, pb=1, pc=1, pd=0) hits tile 1 at (0,0) -> (0,0) or (1,0) -> y=8.
        mmu.arm9_io[0x20..0x22].copy_from_slice(&0x0000u16.to_le_bytes()); // pa = 0
        mmu.arm9_io[0x22..0x24].copy_from_slice(&0x0100u16.to_le_bytes()); // pb = 1
        mmu.arm9_io[0x24..0x26].copy_from_slice(&0x0100u16.to_le_bytes()); // pc = 1
        mmu.arm9_io[0x26..0x28].copy_from_slice(&0x0000u16.to_le_bytes()); // pd = 0
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!(fb[192 * 256], 0x03E0);

        // LCDC display mode 2 (bank A).
        mmu.vram.banks[0].control = 0x80;
        mmu.vram.banks[0].data[0..2].copy_from_slice(&0x7C1Fu16.to_le_bytes());
        mmu.arm9_io[2] = 0x02;
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!(fb[192 * 256], 0x7C1F);
    }
}
