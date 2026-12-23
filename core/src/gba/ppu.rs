use crate::gba::mmu::{vram_offset, GbaMmu};

const WIN_OBJ_BIT: u8 = 1 << 4;
const WIN_EFFECT_BIT: u8 = 1 << 5;

/// Sprite dimensions indexed by `(shape << 2) | size`.
const SPRITE_SIZES: [(u16, u16); 12] = [
    (8, 8), (16, 16), (32, 32), (64, 64),   // square
    (16, 8), (32, 8), (32, 16), (64, 32),   // horizontal
    (8, 16), (8, 32), (16, 32), (32, 64),   // vertical
];

const SPR_FLAG_ROTSCALE: u8 = 1 << 0;
const SPR_FLAG_8BPP: u8 = 1 << 1;
const SPR_FLAG_HFLIP: u8 = 1 << 2;
const SPR_FLAG_VFLIP: u8 = 1 << 3;
const SPR_FLAG_MOSAIC: u8 = 1 << 4;
const SPR_FLAG_DOUBLE: u8 = 1 << 5;

#[inline(always)]
fn io_u16(io: &[u8; 1024], off: usize) -> u16 {
    u16::from_le_bytes([io[off], io[off + 1]])
}

#[inline(always)]
fn io_u32(io: &[u8; 1024], off: usize) -> u32 {
    u32::from_le_bytes([io[off], io[off + 1], io[off + 2], io[off + 3]])
}

#[inline(always)]
fn pal_u16(pal: &[u8; 1024], off: usize) -> u16 {
    let o = off & 0x3FE;
    u16::from_le_bytes([pal[o], pal[o + 1]])
}

#[inline(always)]
fn oam_u16(oam: &[u8; 1024], off: usize) -> u16 {
    let o = off & 0x3FE;
    u16::from_le_bytes([oam[o], oam[o + 1]])
}

#[inline(always)]
fn sign_extend_28(v: u32) -> i32 {
    ((v << 4) as i32) >> 4
}

#[derive(Clone, Copy, Default)]
struct AffineMat {
    pa: i32,
    pb: i32,
    pc: i32,
    pd: i32,
}

#[derive(Clone, Copy, Default)]
struct CachedSprite {
    mode: u8,
    flags: u8,
    pal_idx: u8,
    affine_idx: u8,
    w: u16,
    h: u16,
    bw: u16,
    bh: u16,
    y: i16,
    x: i16,
    ix_start: i16,
    ix_end: i16,
    tile_start: u16,
}

/// Per-scanline OAM bucket cache keyed by `GbaMmu::oam_version`.
///
/// Pre-decodes all 128 OAM entries and affine matrices once per OAM update so
/// scanline rendering touches only the sprites that actually intersect `ly`
/// (in priority order `0..=3`, lowest OAM index first).
struct OamScanCache {
    valid: bool,
    version: u32,
    has_any_obj: bool,
    has_any_win: bool,
    sprites: [CachedSprite; 128],
    mats: [AffineMat; 32],
    line_obj_prio: [[u128; 4]; 160],
    line_win_mask: [u128; 160],
    line_has_semi: [bool; 160],
    oam_snapshot: [u8; 1024],
}

impl OamScanCache {
    fn new() -> Self {
        Self {
            valid: false,
            version: 0,
            has_any_obj: false,
            has_any_win: false,
            sprites: [CachedSprite::default(); 128],
            mats: [AffineMat::default(); 32],
            line_obj_prio: [[0; 4]; 160],
            line_win_mask: [0; 160],
            line_has_semi: [false; 160],
            oam_snapshot: [0; 1024],
        }
    }

    #[inline(always)]
    fn ensure_fresh(&mut self, mmu: &GbaMmu, deep_check: bool) {
        if self.valid && self.version == mmu.oam_version && (!deep_check || self.oam_snapshot == mmu.oam) {
            return;
        }
        self.rebuild(mmu);
    }

    fn rebuild(&mut self, mmu: &GbaMmu) {
        self.version = mmu.oam_version;
        self.oam_snapshot = mmu.oam;
        self.valid = true;
        self.has_any_obj = false;
        self.has_any_win = false;
        self.line_obj_prio = [[0; 4]; 160];
        self.line_win_mask = [0; 160];
        self.line_has_semi = [false; 160];

        let mut mats_used = 0u32;
        for idx in 0..128usize {
            let base = idx * 8;
            let attr0 = oam_u16(&mmu.oam, base);
            let rotscale = (attr0 & 0x0100) != 0;
            let double_or_hide = (attr0 & 0x0200) != 0;
            if !rotscale && double_or_hide {
                continue;
            }
            let shape = ((attr0 >> 14) & 3) as usize;
            if shape >= 3 {
                continue;
            }
            let attr1 = oam_u16(&mmu.oam, base + 2);
            let (w, h) = SPRITE_SIZES[shape * 4 + ((attr1 >> 14) & 3) as usize];
            let bw = if rotscale && double_or_hide { w * 2 } else { w };
            let bh = if rotscale && double_or_hide { h * 2 } else { h };

            let mut y = (attr0 & 0x00FF) as i16;
            if y >= 160 {
                y -= 256;
            }
            let y0 = y.max(0) as usize;
            let y1 = (y + bh as i16).min(160).max(0) as usize;
            if y0 >= y1 {
                continue;
            }

            let mut x = (attr1 & 0x01FF) as i16;
            if x >= 256 {
                x -= 512;
            }
            let ix_start = (-x).max(0);
            let ix_end = (240 - x).min(bw as i16);
            if ix_start >= ix_end {
                continue;
            }

            let attr2 = oam_u16(&mmu.oam, base + 4);
            let mode = ((attr0 >> 10) & 3) as u8;
            let priority = ((attr2 >> 10) & 3) as u8;
            let mut flags = 0u8;
            if rotscale {
                flags |= SPR_FLAG_ROTSCALE;
            }
            if double_or_hide {
                flags |= SPR_FLAG_DOUBLE;
            }
            if (attr0 & 0x2000) != 0 {
                flags |= SPR_FLAG_8BPP;
            }
            if (attr0 & 0x1000) != 0 {
                flags |= SPR_FLAG_MOSAIC;
            }
            if !rotscale {
                if (attr1 & 0x1000) != 0 {
                    flags |= SPR_FLAG_HFLIP;
                }
                if (attr1 & 0x2000) != 0 {
                    flags |= SPR_FLAG_VFLIP;
                }
            }
            let affine_idx = ((attr1 >> 9) & 0x1F) as u8;
            if rotscale {
                mats_used |= 1u32 << affine_idx;
            }

            self.sprites[idx] = CachedSprite {
                mode,
                flags,
                pal_idx: ((attr2 >> 12) & 0x0F) as u8,
                affine_idx,
                w,
                h,
                bw,
                bh,
                y,
                x,
                ix_start,
                ix_end,
                tile_start: attr2 & 0x03FF,
            };

            let bit = 1u128 << idx;
            if mode == 2 {
                self.has_any_win = true;
                for line in &mut self.line_win_mask[y0..y1] {
                    *line |= bit;
                }
            } else {
                self.has_any_obj = true;
                let p = priority as usize;
                for line in &mut self.line_obj_prio[y0..y1] {
                    line[p] |= bit;
                }
                if mode == 1 {
                    self.line_has_semi[y0..y1].fill(true);
                }
            }
        }

        while mats_used != 0 {
            let m = mats_used.trailing_zeros() as usize;
            mats_used &= mats_used - 1;
            let base = m * 32;
            self.mats[m] = AffineMat {
                pa: oam_u16(&mmu.oam, base + 0x06) as i16 as i32,
                pb: oam_u16(&mmu.oam, base + 0x0E) as i16 as i32,
                pc: oam_u16(&mmu.oam, base + 0x16) as i16 as i32,
                pd: oam_u16(&mmu.oam, base + 0x1E) as i16 as i32,
            };
        }
    }
}

pub struct GbaPpu {
    pub cycle_accumulator: u32,
    pub frame_completed: bool,
    // Internal latched affine reference points (hardware increments by PB/PD per scanline).
    bg2_x: i32,
    bg2_y: i32,
    bg3_x: i32,
    bg3_y: i32,
    affine_seeded: bool,
    oam_cache: OamScanCache,
}

impl Default for GbaPpu {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
struct CompositorPixel {
    top_color: u16,
    top_z: u16,
    top_source: u8,
    top_obj_semi: bool,
    snd_color: u16,
    snd_z: u16,
    snd_source: u8,
}

impl CompositorPixel {
    #[inline(always)]
    fn insert(&mut self, color: u16, z: u16, source: u8, obj_semi: bool) {
        if z < self.top_z {
            self.snd_color = self.top_color;
            self.snd_z = self.top_z;
            self.snd_source = self.top_source;
            self.top_color = color;
            self.top_z = z;
            self.top_source = source;
            self.top_obj_semi = obj_semi;
        } else if z < self.snd_z {
            self.snd_color = color;
            self.snd_z = z;
            self.snd_source = source;
        }
    }
}

/// Abstract scanline pixel sink so fast zero-copy (`line` + `zbuf`) and full
/// blended (`CompositorPixel`) paths share BG/affine/bitmap/sprite logic with
/// zero runtime branching after monomorphization.
trait PixelSink {
    fn insert(&mut self, x: usize, color: u16, z: u8, source: u8, obj_semi: bool);
    fn would_win(&self, x: usize, z: u8) -> bool;
}

struct FastLineSink<'a> {
    line: &'a mut [u16],
    zbuf: [u8; 240],
}

impl<'a> FastLineSink<'a> {
    #[inline(always)]
    fn new(line: &'a mut [u16], backdrop: u16) -> Self {
        line.fill(backdrop);
        Self {
            line,
            zbuf: [0xFF; 240],
        }
    }
}

impl PixelSink for FastLineSink<'_> {
    #[inline(always)]
    fn insert(&mut self, x: usize, color: u16, z: u8, _source: u8, _obj_semi: bool) {
        if z < self.zbuf[x] {
            self.zbuf[x] = z;
            self.line[x] = color & 0x7FFF;
        }
    }

    #[inline(always)]
    fn would_win(&self, x: usize, z: u8) -> bool {
        z < self.zbuf[x]
    }
}

struct BlendSink<'a> {
    pixels: &'a mut [CompositorPixel; 240],
}

impl PixelSink for BlendSink<'_> {
    #[inline(always)]
    fn insert(&mut self, x: usize, color: u16, z: u8, source: u8, obj_semi: bool) {
        self.pixels[x].insert(color, z as u16, source, obj_semi);
    }

    #[inline(always)]
    fn would_win(&self, x: usize, z: u8) -> bool {
        (z as u16) < self.pixels[x].snd_z
    }
}

struct ScanCtx {
    win: [u8; 240],
    win_active: bool,
    bg_mos_h: u16,
    bg_mos_v: u16,
    obj_mos_h: u16,
    obj_mos_v: u16,
    min_obj_tile: u16,
}

impl GbaPpu {
    pub fn new() -> Self {
        Self {
            cycle_accumulator: 0,
            frame_completed: false,
            bg2_x: 0,
            bg2_y: 0,
            bg3_x: 0,
            bg3_y: 0,
            affine_seeded: false,
            oam_cache: OamScanCache::new(),
        }
    }

    #[inline]
    pub fn cycles_to_next_boundary(&self) -> u32 {
        let target = if self.cycle_accumulator < 960 { 960 } else { 1232 };
        target - self.cycle_accumulator
    }

    #[inline]
    fn sync_affine_latches(&mut self, mmu: &mut GbaMmu, reload_all: bool) {
        let dirty = if reload_all || !self.affine_seeded { 0x03 } else { mmu.bg_affine_dirty };
        if (dirty & 0x01) != 0 {
            self.bg2_x = sign_extend_28(io_u32(&mmu.io, 0x28));
            self.bg2_y = sign_extend_28(io_u32(&mmu.io, 0x2C));
        }
        if (dirty & 0x02) != 0 {
            self.bg3_x = sign_extend_28(io_u32(&mmu.io, 0x38));
            self.bg3_y = sign_extend_28(io_u32(&mmu.io, 0x3C));
        }
        mmu.bg_affine_dirty = 0;
        self.affine_seeded = true;
    }

    pub fn tick(
        &mut self,
        cycles: u32,
        mmu: &mut GbaMmu,
        video_buffer: &mut [u16],
        is_render_tick: bool,
    ) {
        let next_boundary = if self.cycle_accumulator < 960 { 960 } else { 1232 };
        if self.cycle_accumulator + cycles < next_boundary {
            self.cycle_accumulator += cycles;
            return;
        }

        let mut remaining = cycles;
        while remaining > 0 {
            let target = if self.cycle_accumulator < 960 { 960 } else { 1232 };
            let step = (target - self.cycle_accumulator).min(remaining);
            self.cycle_accumulator += step;
            remaining -= step;

            if self.cycle_accumulator == 960 {
                let mut dispstat = io_u16(&mmu.io, 0x04);
                let was_hblank = (dispstat & 0x0002) != 0;
                dispstat |= 0x0002;
                if !was_hblank && (dispstat & 0x0010) != 0 {
                    mmu.trigger_interrupt(0x0002);
                }
                let bytes = dispstat.to_le_bytes();
                mmu.io[0x04] = bytes[0];
                mmu.io[0x05] = bytes[1];
            }

            if self.cycle_accumulator >= 1232 {
                self.cycle_accumulator = 0;
                let mut dispstat = io_u16(&mmu.io, 0x04);
                let vcount = (io_u16(&mmu.io, 0x06) + 1) % 228;

                if vcount == 160 {
                    self.frame_completed = true;
                }
                if vcount >= 160 {
                    let was_vblank = (dispstat & 0x0001) != 0;
                    dispstat |= 0x0001;
                    if !was_vblank && (dispstat & 0x0008) != 0 {
                        mmu.trigger_interrupt(0x0001);
                    }
                } else {
                    dispstat &= !0x0001;
                }

                // Rising-edge VCounter match IRQ.
                let was_match = (dispstat & 0x0004) != 0;
                if vcount == ((dispstat >> 8) & 0xFF) {
                    dispstat |= 0x0004;
                    if !was_match && (dispstat & 0x0020) != 0 {
                        mmu.trigger_interrupt(0x0004);
                    }
                } else {
                    dispstat &= !0x0004;
                }

                dispstat &= !0x0002;
                let bytes = dispstat.to_le_bytes();
                mmu.io[0x04] = bytes[0];
                mmu.io[0x05] = bytes[1];
                mmu.set_vcount(vcount);

                self.sync_affine_latches(mmu, vcount == 0);
                if vcount < 160 {
                    if is_render_tick {
                        self.render_scanline_cached(vcount, mmu, video_buffer);
                    }
                    // Step internal affine reference points once per visible scanline.
                    self.bg2_x = self.bg2_x.wrapping_add(io_u16(&mmu.io, 0x22) as i16 as i32);
                    self.bg2_y = self.bg2_y.wrapping_add(io_u16(&mmu.io, 0x26) as i16 as i32);
                    self.bg3_x = self.bg3_x.wrapping_add(io_u16(&mmu.io, 0x32) as i16 as i32);
                    self.bg3_y = self.bg3_y.wrapping_add(io_u16(&mmu.io, 0x36) as i16 as i32);
                }
            }
        }
    }

    #[inline]
    fn affine_origin(&self, mmu: &GbaMmu, bg: usize, ly: u16) -> (i32, i32) {
        if self.affine_seeded {
            if bg == 2 { (self.bg2_x, self.bg2_y) } else { (self.bg3_x, self.bg3_y) }
        } else {
            let base = if bg == 2 { 0x20 } else { 0x30 };
            let pb = io_u16(&mmu.io, base + 2) as i16 as i32;
            let pd = io_u16(&mmu.io, base + 6) as i16 as i32;
            (
                sign_extend_28(io_u32(&mmu.io, base + 8)).wrapping_add(pb * ly as i32),
                sign_extend_28(io_u32(&mmu.io, base + 12)).wrapping_add(pd * ly as i32),
            )
        }
    }

    /// Public/test entry point that renders one scanline without requiring `&mut self`.
    pub fn render_scanline(&self, ly: u16, mmu: &GbaMmu, video_buffer: &mut [u16]) {
        let dispcnt = io_u16(&mmu.io, 0x00);
        if (dispcnt & 0x0080) != 0 {
            let line = &mut video_buffer[ly as usize * 240..ly as usize * 240 + 240];
            line.fill(0x7FFF);
            return;
        }
        if self.oam_cache.valid && self.oam_cache.version == mmu.oam_version {
            self.render_scanline_with_oam(ly, mmu, video_buffer, dispcnt, &self.oam_cache);
            return;
        }
        if (dispcnt & 0x9000) != 0 {
            let mut tmp = OamScanCache::new();
            tmp.rebuild(mmu);
            self.render_scanline_with_oam(ly, mmu, video_buffer, dispcnt, &tmp);
        } else {
            self.render_scanline_with_oam(ly, mmu, video_buffer, dispcnt, &self.oam_cache);
        }
    }

    #[inline]
    fn render_scanline_cached(&mut self, ly: u16, mmu: &GbaMmu, video_buffer: &mut [u16]) {
        let dispcnt = io_u16(&mmu.io, 0x00);
        if (dispcnt & 0x0080) != 0 {
            let line = &mut video_buffer[ly as usize * 240..ly as usize * 240 + 240];
            line.fill(0x7FFF);
            return;
        }
        if (dispcnt & 0x9000) != 0 {
            self.oam_cache.ensure_fresh(mmu, ly == 0);
        }
        self.render_scanline_with_oam(ly, mmu, video_buffer, dispcnt, &self.oam_cache);
    }

    fn render_scanline_with_oam(
        &self,
        ly: u16,
        mmu: &GbaMmu,
        video_buffer: &mut [u16],
        dispcnt: u16,
        oam_cache: &OamScanCache,
    ) {
        let line = &mut video_buffer[ly as usize * 240..ly as usize * 240 + 240];
        let mode = dispcnt & 7;
        let mosaic = io_u16(&mmu.io, 0x4C);
        let (win, win_active) = self.build_window_mask(ly, mmu, dispcnt, oam_cache);
        let ctx = ScanCtx {
            win,
            win_active,
            bg_mos_h: (mosaic & 0xF) + 1,
            bg_mos_v: ((mosaic >> 4) & 0xF) + 1,
            obj_mos_h: ((mosaic >> 8) & 0xF) + 1,
            obj_mos_v: ((mosaic >> 12) & 0xF) + 1,
            min_obj_tile: if mode >= 3 { 512 } else { 0 },
        };

        let bldcnt = io_u16(&mmu.io, 0x50);
        let effect_mode = ((bldcnt >> 6) & 3) as u8;
        let obj_en = (dispcnt & 0x1000) != 0 && oam_cache.has_any_obj;
        let line_semi = obj_en && oam_cache.line_has_semi[ly as usize];
        let backdrop = pal_u16(&mmu.palette_ram, 0) & 0x7FFF;

        // Fast zero-copy path: skip `CompositorPixel` and `snd_*` tracking completely when
        // no color effects and no semi-transparent sprites exist on this scanline.
        if effect_mode == 0 && !line_semi {
            let mut sink = FastLineSink::new(line, backdrop);
            self.render_layers(mode, ly, dispcnt, mmu, &ctx, oam_cache, obj_en, &mut sink);
            return;
        }

        let bldalpha = io_u16(&mmu.io, 0x52);
        let eva = (bldalpha & 0x1F).min(16) as u32;
        let evb = ((bldalpha >> 8) & 0x1F).min(16) as u32;
        let evy = (io_u16(&mmu.io, 0x54) & 0x1F).min(16) as u32;
        let mut scanline = [CompositorPixel {
            top_color: backdrop,
            top_z: 0xFFFF,
            top_source: 0,
            top_obj_semi: false,
            snd_color: backdrop,
            snd_z: 0xFFFF,
            snd_source: 0,
        }; 240];
        {
            let mut sink = BlendSink { pixels: &mut scanline };
            self.render_layers(mode, ly, dispcnt, mmu, &ctx, oam_cache, obj_en, &mut sink);
        }
        for (x, out) in line.iter_mut().enumerate() {
            let px = &scanline[x];
            let fx = !ctx.win_active || (ctx.win[x] & WIN_EFFECT_BIT) != 0;
            *out = apply_effect(px, bldcnt, effect_mode, eva, evb, evy, fx) & 0x7FFF;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn render_layers<S: PixelSink>(
        &self,
        mode: u16,
        ly: u16,
        dispcnt: u16,
        mmu: &GbaMmu,
        ctx: &ScanCtx,
        oam_cache: &OamScanCache,
        obj_en: bool,
        sink: &mut S,
    ) {
        match mode {
            0 => {
                for bg in 0..4 {
                    if (dispcnt & (1 << (8 + bg))) != 0 {
                        self.render_bg_layer(bg, ly, sink, mmu, ctx);
                    }
                }
            }
            1 => {
                for bg in 0..2 {
                    if (dispcnt & (1 << (8 + bg))) != 0 {
                        self.render_bg_layer(bg, ly, sink, mmu, ctx);
                    }
                }
                if (dispcnt & (1 << 10)) != 0 {
                    self.render_affine_bg(2, ly, sink, mmu, ctx);
                }
            }
            2 => {
                for bg in [2usize, 3] {
                    if (dispcnt & (1 << (8 + bg))) != 0 {
                        self.render_affine_bg(bg, ly, sink, mmu, ctx);
                    }
                }
            }
            3..=5 => self.render_bitmap_mode(mode, ly, sink, mmu, dispcnt, ctx),
            _ => {}
        }
        if obj_en {
            self.render_sprites_layer(ly, sink, mmu, dispcnt, ctx, oam_cache);
        }
    }

    fn build_window_mask(
        &self,
        ly: u16,
        mmu: &GbaMmu,
        dispcnt: u16,
        oam_cache: &OamScanCache,
    ) -> ([u8; 240], bool) {
        let win0_en = (dispcnt & 0x2000) != 0;
        let win1_en = (dispcnt & 0x4000) != 0;
        let objwin_en = (dispcnt & 0x8000) != 0;
        if !(win0_en || win1_en || objwin_en) {
            return ([0x3F; 240], false);
        }

        let winin = io_u16(&mmu.io, 0x48);
        let winout = io_u16(&mmu.io, 0x4A);
        let win0_ctrl = (winin & 0x3F) as u8;

        // Fast-path: WIN0 spans the full scanline, shadowing WIN1/OBJWIN/WINOUT completely.
        if win0_en {
            let v0 = io_u16(&mmu.io, 0x44);
            if in_range_1d(ly as u32, (v0 >> 8) as u32, (v0 & 0xFF) as u32) {
                let h0 = io_u16(&mmu.io, 0x40);
                let hi = (h0 >> 8) as usize;
                let lo = (h0 & 0xFF) as usize;
                if hi == 0 && lo >= 240 {
                    return ([win0_ctrl; 240], win0_ctrl != 0x3F);
                }
            }
        }

        let out_ctrl = (winout & 0x3F) as u8;
        let mut mask = [out_ctrl; 240];

        if objwin_en && oam_cache.has_any_win {
            let mut win_bits = oam_cache.line_win_mask[ly as usize];
            if win_bits != 0 {
                let objwin_ctrl = ((winout >> 8) & 0x3F) as u8;
                let min_tile = if (dispcnt & 7) >= 3 { 512 } else { 0 };
                let is_1d = (dispcnt & 0x0040) != 0;
                while win_bits != 0 {
                    let idx = win_bits.trailing_zeros() as usize;
                    win_bits &= win_bits - 1;
                    let spr = &oam_cache.sprites[idx];
                    if spr.tile_start < min_tile {
                        continue;
                    }
                    self.for_each_cached_sprite_pixel(mmu, oam_cache, spr, ly, is_1d, 1, 1, |x, _| {
                        mask[x] = objwin_ctrl;
                    });
                }
            }
        }

        let paint_win = |mask: &mut [u8; 240], v_off: usize, h_off: usize, ctrl: u8| {
            let v = io_u16(&mmu.io, v_off);
            if !in_range_1d(ly as u32, (v >> 8) as u32, (v & 0xFF) as u32) {
                return;
            }
            let h = io_u16(&mmu.io, h_off);
            let (x1, x2) = (((h >> 8) as usize).min(240), ((h & 0xFF) as usize).min(240));
            if (h >> 8) <= (h & 0xFF) {
                mask[x1..x2].fill(ctrl);
            } else {
                mask[x1..240].fill(ctrl);
                mask[0..x2].fill(ctrl);
            }
        };
        if win1_en {
            paint_win(&mut mask, 0x46, 0x42, ((winin >> 8) & 0x3F) as u8);
        }
        if win0_en {
            paint_win(&mut mask, 0x44, 0x40, win0_ctrl);
        }
        (mask, true)
    }

    /// Text BG scanline renderer with 8-pixel tile-span caching and empty-row skipping.
    fn render_bg_layer<S: PixelSink>(
        &self,
        bg: usize,
        ly: u16,
        sink: &mut S,
        mmu: &GbaMmu,
        ctx: &ScanCtx,
    ) {
        let control = io_u16(&mmu.io, 0x08 + bg * 2);
        let priority = (control & 3) as u8;
        let char_base = ((control >> 2) & 3) as usize * 16384;
        let screen_base = ((control >> 8) & 31) as usize * 2048;
        let is_8bpp = (control & 0x0080) != 0;
        let size = (control >> 14) & 3;
        let hofs = io_u16(&mmu.io, 0x10 + bg * 4) as usize;
        let vofs = io_u16(&mmu.io, 0x12 + bg * 4) as usize;

        let win_bit = 1u8 << bg;
        let source = (bg + 1) as u8;
        let z = layer_z(priority, source);
        let (mh, mv) = if (control & 0x40) != 0 { (ctx.bg_mos_h as usize, ctx.bg_mos_v as usize) } else { (1, 1) };

        let map_w_mask = if (size & 1) != 0 { 511 } else { 255 };
        let map_h_mask = if (size & 2) != 0 { 511 } else { 255 };
        let ly_eff = (ly as usize) - (ly as usize % mv);
        let y_map = (ly_eff + vofs) & map_h_mask;
        let tile_y = y_map >> 3;
        let py = y_map & 7;
        let row_y_block = if (size == 2 || size == 3) && tile_y >= 32 {
            if size == 3 { 4096 } else { 2048 }
        } else {
            0
        };
        let row_off = (tile_y & 31) * 64 + row_y_block;
        let vram = &mmu.vram[..0x1_8000];
        let pal = &mmu.palette_ram;
        let right_half_base = if (size & 1) != 0 { 2048 } else { 0 };

        // Fast non-mosaic 8-pixel tile-span path.
        if mh == 1 {
            let mut x = 0usize;
            while x < 240 {
                let x_map = (x + hofs) & map_w_mask;
                let tile_x = x_map >> 3;
                let block_off = if tile_x >= 32 {
                    right_half_base + (tile_x - 32) * 2
                } else {
                    tile_x * 2
                };
                // Max screen_base (0xF800) + row_off (0x17C0) + block_off (0x83E) = 0x1_17FE < 0x1_8000.
                let map_addr = screen_base + row_off + block_off;
                let entry = u16::from_le_bytes([vram[map_addr], vram[map_addr + 1]]);
                let tile_idx = (entry & 0x03FF) as usize;
                let hflip = (entry & 0x0400) != 0;
                let vflip = (entry & 0x0800) != 0;
                let pal_base = ((entry >> 12) & 0x0F) as usize * 32;
                let final_py = if vflip { 7 - py } else { py };
                let start_px = x_map & 7;
                let run = (8 - start_px).min(240 - x);

                if !is_8bpp {
                    let raw_row = (char_base + tile_idx * 32 + final_py * 4) & 0x1_FFFF;
                    let row_addr = if raw_row >= 0x1_8000 { raw_row - 0x8000 } else { raw_row };
                    // Skip completely transparent 8-pixel 4bpp tile row in one load.
                    let row_u32 = u32::from_le_bytes([
                        vram[row_addr],
                        vram[row_addr + 1],
                        vram[row_addr + 2],
                        vram[row_addr + 3],
                    ]);
                    if row_u32 == 0 {
                        x += run;
                        continue;
                    }
                    if !ctx.win_active && !hflip {
                        let mut bits = row_u32 >> (start_px * 4);
                        for i in 0..run {
                            let idx = (bits & 0x0F) as usize;
                            bits >>= 4;
                            if idx != 0 {
                                let sx = x + i;
                                if sink.would_win(sx, z) {
                                    sink.insert(sx, pal_u16(pal, pal_base + idx * 2), z, source, false);
                                }
                            }
                        }
                    } else if !ctx.win_active {
                        for i in 0..run {
                            let fpx = 7 - (start_px + i);
                            let idx = ((row_u32 >> (fpx * 4)) & 0x0F) as usize;
                            if idx != 0 {
                                let sx = x + i;
                                if sink.would_win(sx, z) {
                                    sink.insert(sx, pal_u16(pal, pal_base + idx * 2), z, source, false);
                                }
                            }
                        }
                    } else {
                        for i in 0..run {
                            let sx = x + i;
                            if (ctx.win[sx] & win_bit) == 0 {
                                continue;
                            }
                            let fpx = if hflip { 7 - (start_px + i) } else { start_px + i };
                            let idx = ((row_u32 >> (fpx * 4)) & 0x0F) as usize;
                            if idx != 0 && sink.would_win(sx, z) {
                                sink.insert(sx, pal_u16(pal, pal_base + idx * 2), z, source, false);
                            }
                        }
                    }
                } else {
                    let row_addr = vram_offset((char_base + tile_idx * 64 + final_py * 8) as u32);
                    for i in 0..run {
                        let sx = x + i;
                        if ctx.win_active && (ctx.win[sx] & win_bit) == 0 {
                            continue;
                        }
                        let fpx = if hflip { 7 - (start_px + i) } else { start_px + i };
                        let idx = vram[row_addr + fpx] as usize;
                        if idx != 0 && sink.would_win(sx, z) {
                            sink.insert(sx, pal_u16(pal, idx * 2), z, source, false);
                        }
                    }
                }
                x += run;
            }
            return;
        }

        // Mosaic horizontal path.
        for x in 0..240usize {
            if ctx.win_active && (ctx.win[x] & win_bit) == 0 {
                continue;
            }
            let x_eff = x - (x % mh);
            let x_map = (x_eff + hofs) & map_w_mask;
            let tile_x = x_map >> 3;
            let px = x_map & 7;
            let block_off = if tile_x >= 32 {
                right_half_base + (tile_x - 32) * 2
            } else {
                tile_x * 2
            };
            let map_addr = vram_offset((screen_base + row_off + block_off) as u32);
            let entry = u16::from_le_bytes([vram[map_addr], vram[map_addr + 1]]);
            let tile_idx = (entry & 0x03FF) as usize;
            let fpx = if (entry & 0x0400) != 0 { 7 - px } else { px };
            let fpy = if (entry & 0x0800) != 0 { 7 - py } else { py };
            let idx = if is_8bpp {
                vram[vram_offset((char_base + tile_idx * 64 + fpy * 8 + fpx) as u32)] as usize
            } else {
                let b = vram[vram_offset((char_base + tile_idx * 32 + fpy * 4 + (fpx >> 1)) as u32)];
                (if (fpx & 1) == 0 { b & 0x0F } else { b >> 4 }) as usize
            };
            if idx != 0 && sink.would_win(x, z) {
                let p_off = if is_8bpp {
                    idx * 2
                } else {
                    ((entry >> 12) & 0x0F) as usize * 32 + idx * 2
                };
                sink.insert(x, pal_u16(pal, p_off), z, source, false);
            }
        }
    }

    /// Affine BG renderer with hoisted VRAM/palette slices and specialized wrap/window loops.
    fn render_affine_bg<S: PixelSink>(
        &self,
        bg: usize,
        ly: u16,
        sink: &mut S,
        mmu: &GbaMmu,
        ctx: &ScanCtx,
    ) {
        let control = io_u16(&mmu.io, 0x08 + bg * 2);
        let priority = (control & 3) as u8;
        let char_base = ((control >> 2) & 3) as usize * 16384;
        let screen_base = ((control >> 8) & 31) as usize * 2048;
        let wrap = (control & 0x2000) != 0;
        let size_px: i32 = 128 << ((control >> 14) & 3);
        let size_mask = size_px - 1;
        let tile_shift = (4 + ((control >> 14) & 3)) as usize; // log2(tiles_per_row): 4,5,6,7

        let win_bit = 1u8 << bg;
        let source = (bg + 1) as u8;
        let z = layer_z(priority, source);
        let mh = if (control & 0x40) != 0 { ctx.bg_mos_h as i32 } else { 1 };

        let base = if bg == 2 { 0x20 } else { 0x30 };
        let pa = io_u16(&mmu.io, base) as i16 as i32;
        let pc = io_u16(&mmu.io, base + 4) as i16 as i32;
        let (mut cur_x, mut cur_y) = self.affine_origin(mmu, bg, ly);

        let vram = &mmu.vram[..0x1_8000];
        let pal = &mmu.palette_ram;
        // Max screen_base (0xF800) + 128*128 (0x4000) = 0x1_3800 < 0x1_8000,
        // max char_base (0xC000) + 255*64 + 63 = 0xFFFF < 0x1_8000: no mirror branch needed.
        let screen = &vram[screen_base..];
        let chars = &vram[char_base..];

        if mh == 1 {
            if wrap && !ctx.win_active {
                for x in 0..240usize {
                    let tx = (cur_x >> 8) & size_mask;
                    let ty = (cur_y >> 8) & size_mask;
                    cur_x = cur_x.wrapping_add(pa);
                    cur_y = cur_y.wrapping_add(pc);
                    let map_idx = ((ty as usize >> 3) << tile_shift) | (tx as usize >> 3);
                    let tile_idx = screen[map_idx] as usize;
                    let color_idx = chars[(tile_idx << 6) | ((ty as usize & 7) << 3) | (tx as usize & 7)] as usize;
                    if color_idx != 0 && sink.would_win(x, z) {
                        sink.insert(x, pal_u16(pal, color_idx * 2), z, source, false);
                    }
                }
            } else if wrap {
                for x in 0..240usize {
                    let tx = (cur_x >> 8) & size_mask;
                    let ty = (cur_y >> 8) & size_mask;
                    cur_x = cur_x.wrapping_add(pa);
                    cur_y = cur_y.wrapping_add(pc);
                    if (ctx.win[x] & win_bit) == 0 {
                        continue;
                    }
                    let map_idx = ((ty as usize >> 3) << tile_shift) | (tx as usize >> 3);
                    let tile_idx = screen[map_idx] as usize;
                    let color_idx = chars[(tile_idx << 6) | ((ty as usize & 7) << 3) | (tx as usize & 7)] as usize;
                    if color_idx != 0 && sink.would_win(x, z) {
                        sink.insert(x, pal_u16(pal, color_idx * 2), z, source, false);
                    }
                }
            } else {
                for x in 0..240usize {
                    let tx = cur_x >> 8;
                    let ty = cur_y >> 8;
                    cur_x = cur_x.wrapping_add(pa);
                    cur_y = cur_y.wrapping_add(pc);
                    if (tx | ty) < 0 || tx >= size_px || ty >= size_px {
                        continue;
                    }
                    if ctx.win_active && (ctx.win[x] & win_bit) == 0 {
                        continue;
                    }
                    let map_idx = ((ty as usize >> 3) << tile_shift) | (tx as usize >> 3);
                    let tile_idx = screen[map_idx] as usize;
                    let color_idx = chars[(tile_idx << 6) | ((ty as usize & 7) << 3) | (tx as usize & 7)] as usize;
                    if color_idx != 0 && sink.would_win(x, z) {
                        sink.insert(x, pal_u16(pal, color_idx * 2), z, source, false);
                    }
                }
            }
            return;
        }

        // Mosaic horizontal path.
        for x in 0..240usize {
            if ctx.win_active && (ctx.win[x] & win_bit) == 0 {
                continue;
            }
            let x_eff = (x as i32) - (x as i32 % mh);
            let mut tx = cur_x.wrapping_add(pa * x_eff) >> 8;
            let mut ty = cur_y.wrapping_add(pc * x_eff) >> 8;
            if (tx | ty) < 0 || tx >= size_px || ty >= size_px {
                if wrap {
                    tx &= size_mask;
                    ty &= size_mask;
                } else {
                    continue;
                }
            }
            let map_idx = ((ty as usize >> 3) << tile_shift) | (tx as usize >> 3);
            let tile_idx = screen[map_idx] as usize;
            let color_idx = chars[(tile_idx << 6) | ((ty as usize & 7) << 3) | (tx as usize & 7)] as usize;
            if color_idx != 0 && sink.would_win(x, z) {
                sink.insert(x, pal_u16(pal, color_idx * 2), z, source, false);
            }
        }
    }

    /// Unified bitmap renderer for Modes 3 (240x160 16bpp), 4 (240x160 8bpp), and 5 (160x128 16bpp),
    /// supporting BG2 affine transforms with a fast identity-blit path.
    fn render_bitmap_mode<S: PixelSink>(
        &self,
        mode: u16,
        ly: u16,
        sink: &mut S,
        mmu: &GbaMmu,
        dispcnt: u16,
        ctx: &ScanCtx,
    ) {
        if (dispcnt & (1 << 10)) == 0 {
            return;
        }
        let priority = (io_u16(&mmu.io, 0x0C) & 3) as u8;
        let z = layer_z(priority, 3);
        let page: usize = if mode != 3 && (dispcnt & 0x10) != 0 { 0xA000 } else { 0 };
        let (bw, bh) = if mode == 5 { (160i32, 128i32) } else { (240i32, 160i32) };

        let pa = io_u16(&mmu.io, 0x20) as i16 as i32;
        let pc = io_u16(&mmu.io, 0x24) as i16 as i32;
        let (ref_x, ref_y) = self.affine_origin(mmu, 2, ly);
        let pb = io_u16(&mmu.io, 0x22) as i16 as i32;
        let pd = io_u16(&mmu.io, 0x26) as i16 as i32;
        let is_identity = (pa == 0x100 && pb == 0 && pc == 0 && pd == 0x100 && ref_x == 0 && ref_y == (ly as i32) << 8)
            || (pa == 0 && pb == 0 && pc == 0 && pd == 0 && ref_x == 0 && ref_y == 0);

        if is_identity {
            if ly as i32 >= bh {
                return;
            }
            let row = ly as usize * bw as usize;
            let width = bw as usize;
            match mode {
                4 => {
                    let src = &mmu.vram[page + row..page + row + width];
                    for (x, &idx) in src.iter().enumerate() {
                        if idx != 0 && (!ctx.win_active || (ctx.win[x] & 0x04) != 0) && sink.would_win(x, z) {
                            sink.insert(x, pal_u16(&mmu.palette_ram, idx as usize * 2), z, 3, false);
                        }
                    }
                }
                _ => {
                    let base = page + row * 2;
                    let src = &mmu.vram[base..base + width * 2];
                    for (x, chunk) in src.chunks_exact(2).enumerate() {
                        if (!ctx.win_active || (ctx.win[x] & 0x04) != 0) && sink.would_win(x, z) {
                            sink.insert(x, u16::from_le_bytes([chunk[0], chunk[1]]), z, 3, false);
                        }
                    }
                }
            }
            return;
        }

        let (mut cur_x, mut cur_y) = (ref_x, ref_y);
        for x in 0..240usize {
            let (tx, ty) = (cur_x >> 8, cur_y >> 8);
            cur_x = cur_x.wrapping_add(pa);
            cur_y = cur_y.wrapping_add(pc);
            if (ctx.win_active && (ctx.win[x] & 0x04) == 0) || tx < 0 || ty < 0 || tx >= bw || ty >= bh {
                continue;
            }
            let off = ty as usize * bw as usize + tx as usize;
            if mode == 4 {
                let idx = mmu.vram[page + off];
                if idx != 0 && sink.would_win(x, z) {
                    sink.insert(x, pal_u16(&mmu.palette_ram, idx as usize * 2), z, 3, false);
                }
            } else if sink.would_win(x, z) {
                let base = page + off * 2;
                let c = u16::from_le_bytes([mmu.vram[base], mmu.vram[base + 1]]);
                sink.insert(x, c, z, 3, false);
            }
        }
    }

    /// Bucketed sprite renderer iterating priority `0..=3` (lowest OAM index first)
    /// with a 240-bit coverage mask and early exit once all pixels are covered.
    fn render_sprites_layer<S: PixelSink>(
        &self,
        ly: u16,
        sink: &mut S,
        mmu: &GbaMmu,
        dispcnt: u16,
        ctx: &ScanCtx,
        oam_cache: &OamScanCache,
    ) {
        let prio_masks = &oam_cache.line_obj_prio[ly as usize];
        if (prio_masks[0] | prio_masks[1] | prio_masks[2] | prio_masks[3]) == 0 {
            return;
        }
        let is_1d = (dispcnt & 0x0040) != 0;
        let obj_vram = &mmu.vram[0x1_0000..0x1_8000];
        let pal = &mmu.palette_ram;
        let mut obj_written = [0u64; 4];
        let mut remaining = 240u32;

        for (prio, &orig_mask) in prio_masks.iter().enumerate() {
            let mut mask = orig_mask;
            if mask == 0 {
                continue;
            }
            let z = layer_z(prio as u8, 5);
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let spr = &oam_cache.sprites[idx];
                if spr.tile_start < ctx.min_obj_tile {
                    continue;
                }
                let semi = spr.mode == 1;
                let (mh, mv) = if (spr.flags & SPR_FLAG_MOSAIC) != 0 {
                    (ctx.obj_mos_h, ctx.obj_mos_v)
                } else {
                    (1, 1)
                };
                self.for_each_cached_sprite_pixel_raw(
                    obj_vram,
                    pal,
                    oam_cache,
                    spr,
                    ly,
                    is_1d,
                    mh,
                    mv,
                    |x, color| {
                        let w = x >> 6;
                        let bit = 1u64 << (x & 63);
                        if (obj_written[w] & bit) == 0 {
                            obj_written[w] |= bit;
                            remaining -= 1;
                            if !ctx.win_active || (ctx.win[x] & WIN_OBJ_BIT) != 0 {
                                sink.insert(x, color, z, 5, semi);
                            }
                        }
                    },
                );
                if remaining == 0 {
                    return;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn for_each_cached_sprite_pixel(
        &self,
        mmu: &GbaMmu,
        oam_cache: &OamScanCache,
        spr: &CachedSprite,
        ly: u16,
        is_1d: bool,
        mos_h: u16,
        mos_v: u16,
        plot: impl FnMut(usize, u16),
    ) {
        self.for_each_cached_sprite_pixel_raw(
            &mmu.vram[0x1_0000..0x1_8000],
            &mmu.palette_ram,
            oam_cache,
            spr,
            ly,
            is_1d,
            mos_h,
            mos_v,
            plot,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn for_each_cached_sprite_pixel_raw(
        &self,
        obj_vram: &[u8],
        pal: &[u8; 1024],
        oam_cache: &OamScanCache,
        spr: &CachedSprite,
        ly: u16,
        is_1d: bool,
        mos_h: u16,
        mos_v: u16,
        mut plot: impl FnMut(usize, u16),
    ) {
        let is_8bpp = (spr.flags & SPR_FLAG_8BPP) != 0;
        let row_stride = if is_1d { (spr.w >> 3) as usize } else { 32usize };
        let tile_start = spr.tile_start as usize;
        let pal_base = if is_8bpp { 0x200usize } else { 0x200usize + spr.pal_idx as usize * 32 };
        let ix_start = spr.ix_start as i32;
        let ix_end = spr.ix_end as i32;
        let x_pos = spr.x as i32;

        if (spr.flags & SPR_FLAG_ROTSCALE) != 0 {
            let mat = oam_cache.mats[spr.affine_idx as usize];
            let iy = (ly as i16 - spr.y) as i32;
            let (hw, hh) = ((spr.w >> 1) as i32, (spr.h >> 1) as i32);
            let (cx, cy) = ((spr.bw >> 1) as i32, (spr.bh >> 1) as i32);
            let dy = (iy - iy % mos_v as i32) - cy;
            let w_i = spr.w as i32;
            let h_i = spr.h as i32;
            if mos_h == 1 {
                let mut tx_fp = mat.pa * (ix_start - cx) + mat.pb * dy + (hw << 8);
                let mut ty_fp = mat.pc * (ix_start - cx) + mat.pd * dy + (hh << 8);
                // Specialize `(is_8bpp, is_1d)` outside the pixel loop.
                match (is_8bpp, is_1d) {
                    (false, true) | (false, false) => {
                        for ix in ix_start..ix_end {
                            let tx = tx_fp >> 8;
                            let ty = ty_fp >> 8;
                            tx_fp = tx_fp.wrapping_add(mat.pa);
                            ty_fp = ty_fp.wrapping_add(mat.pc);
                            if (tx | ty) < 0 || tx >= w_i || ty >= h_i {
                                continue;
                            }
                            let ux = tx as usize;
                            let uy = ty as usize;
                            let cur_tile = tile_start + (uy >> 3) * row_stride + (ux >> 3);
                            let byte = obj_vram[(cur_tile * 32 + (uy & 7) * 4 + ((ux & 7) >> 1)) & 0x7FFF];
                            let px_idx = (if (ux & 1) == 0 { byte & 0x0F } else { byte >> 4 }) as usize;
                            if px_idx != 0 {
                                plot((x_pos + ix) as usize, pal_u16(pal, pal_base + px_idx * 2));
                            }
                        }
                    }
                    (true, true) => {
                        for ix in ix_start..ix_end {
                            let tx = tx_fp >> 8;
                            let ty = ty_fp >> 8;
                            tx_fp = tx_fp.wrapping_add(mat.pa);
                            ty_fp = ty_fp.wrapping_add(mat.pc);
                            if (tx | ty) < 0 || tx >= w_i || ty >= h_i {
                                continue;
                            }
                            let ux = tx as usize;
                            let uy = ty as usize;
                            let cur_tile = tile_start + (uy >> 3) * row_stride * 2 + (ux >> 3) * 2;
                            let px_idx = obj_vram[(cur_tile * 32 + (uy & 7) * 8 + (ux & 7)) & 0x7FFF] as usize;
                            if px_idx != 0 {
                                plot((x_pos + ix) as usize, pal_u16(pal, pal_base + px_idx * 2));
                            }
                        }
                    }
                    (true, false) => {
                        for ix in ix_start..ix_end {
                            let tx = tx_fp >> 8;
                            let ty = ty_fp >> 8;
                            tx_fp = tx_fp.wrapping_add(mat.pa);
                            ty_fp = ty_fp.wrapping_add(mat.pc);
                            if (tx | ty) < 0 || tx >= w_i || ty >= h_i {
                                continue;
                            }
                            let ux = tx as usize;
                            let uy = ty as usize;
                            let cur_tile = tile_start + (uy >> 3) * row_stride + (ux >> 3) * 2;
                            let px_idx = obj_vram[(cur_tile * 32 + (uy & 7) * 8 + (ux & 7)) & 0x7FFF] as usize;
                            if px_idx != 0 {
                                plot((x_pos + ix) as usize, pal_u16(pal, pal_base + px_idx * 2));
                            }
                        }
                    }
                }
            } else {
                for ix in ix_start..ix_end {
                    let dx = (ix - ix % mos_h as i32) - cx;
                    let tx = ((mat.pa * dx + mat.pb * dy) >> 8) + hw;
                    let ty = ((mat.pc * dx + mat.pd * dy) >> 8) + hh;
                    if (tx | ty) < 0 || tx >= w_i || ty >= h_i {
                        continue;
                    }
                    let px_idx = sample_obj_texel_idx(obj_vram, tile_start, row_stride, is_8bpp, is_1d, tx as usize, ty as usize);
                    if px_idx != 0 {
                        plot((x_pos + ix) as usize, pal_u16(pal, pal_base + px_idx * 2));
                    }
                }
            }
            return;
        }

        let py_raw = (ly as i16 - spr.y) as u16;
        let py_s = if mos_v == 1 { py_raw } else { py_raw - py_raw % mos_v };
        let final_py = (if (spr.flags & SPR_FLAG_VFLIP) != 0 { spr.h - 1 - py_s } else { py_s }) as usize;
        let hflip = (spr.flags & SPR_FLAG_HFLIP) != 0;
        let grid_y = final_py >> 3;
        let py = final_py & 7;

        // Fast non-mosaic path with direct row slicing and empty 4bpp tile-row skipping.
        if mos_h == 1 {
            if !is_8bpp {
                let row_tile_base = tile_start + grid_y * row_stride;
                let w_tiles_m1 = (spr.w as usize - 1) >> 3;
                let mut ix = ix_start as usize;
                let end = ix_end as usize;
                while ix < end {
                    let tile_col = ix >> 3;
                    let run = (8 - (ix & 7)).min(end - ix);
                    let src_col = if hflip { w_tiles_m1 - tile_col } else { tile_col };
                    let row_off = ((row_tile_base + src_col) * 32 + py * 4) & 0x7FFF;
                    let row_u32 = u32::from_le_bytes([
                        obj_vram[row_off],
                        obj_vram[(row_off + 1) & 0x7FFF],
                        obj_vram[(row_off + 2) & 0x7FFF],
                        obj_vram[(row_off + 3) & 0x7FFF],
                    ]);
                    if row_u32 == 0 {
                        ix += run;
                        continue;
                    }
                    let start_px = ix & 7;
                    if !hflip {
                        let mut bits = row_u32 >> (start_px * 4);
                        for i in 0..run {
                            let idx = (bits & 0x0F) as usize;
                            bits >>= 4;
                            if idx != 0 {
                                plot((x_pos + (ix + i) as i32) as usize, pal_u16(pal, pal_base + idx * 2));
                            }
                        }
                    } else {
                        for i in 0..run {
                            let fpx = 7 - (start_px + i);
                            let idx = ((row_u32 >> (fpx * 4)) & 0x0F) as usize;
                            if idx != 0 {
                                plot((x_pos + (ix + i) as i32) as usize, pal_u16(pal, pal_base + idx * 2));
                            }
                        }
                    }
                    ix += run;
                }
            } else {
                let row_tile_base = tile_start + if is_1d { grid_y * row_stride * 2 } else { grid_y * row_stride };
                let w_m1 = (spr.w - 1) as usize;
                for ix in ix_start..ix_end {
                    let final_px = if hflip { w_m1 - ix as usize } else { ix as usize };
                    let addr = ((row_tile_base + (final_px >> 3) * 2) * 32 + py * 8 + (final_px & 7)) & 0x7FFF;
                    let idx = obj_vram[addr] as usize;
                    if idx != 0 {
                        plot((x_pos + ix) as usize, pal_u16(pal, pal_base + idx * 2));
                    }
                }
            }
            return;
        }

        // Mosaic horizontal path.
        for ix in ix_start..ix_end {
            let px = ix as u16;
            let px_s = px - px % mos_h;
            let final_px = (if hflip { spr.w - 1 - px_s } else { px_s }) as usize;
            let idx = sample_obj_texel_idx(obj_vram, tile_start, row_stride, is_8bpp, is_1d, final_px, final_py);
            if idx != 0 {
                plot((x_pos + ix) as usize, pal_u16(pal, pal_base + idx * 2));
            }
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn sample_sprite_texel(
        &self,
        mmu: &GbaMmu,
        tile_start: u16,
        w: u16,
        is_8bpp: bool,
        is_1d_mapping: bool,
        palette_idx: u8,
        tex_x: u16,
        tex_y: u16,
    ) -> Option<u16> {
        let row_stride = if is_1d_mapping { (w >> 3) as usize } else { 32 };
        let idx = sample_obj_texel_idx(
            &mmu.vram[0x1_0000..0x1_8000],
            tile_start as usize,
            row_stride,
            is_8bpp,
            is_1d_mapping,
            tex_x as usize,
            tex_y as usize,
        );
        if idx == 0 {
            return None;
        }
        let p_off = if is_8bpp {
            0x200 + idx * 2
        } else {
            0x200 + (palette_idx as usize * 16 + idx) * 2
        };
        Some(pal_u16(&mmu.palette_ram, p_off))
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn for_each_sprite_pixel(
        &self,
        mmu: &GbaMmu,
        ly: u16,
        oam_addr: usize,
        dispcnt: u16,
        mos_h: u16,
        mos_v: u16,
        min_obj_tile: u16,
        plot: impl FnMut(usize, u16),
    ) {
        let mut cache = OamScanCache::new();
        cache.rebuild(mmu);
        let idx = oam_addr / 8;
        let spr = &cache.sprites[idx];
        if spr.w == 0 || spr.tile_start < min_obj_tile {
            return;
        }
        let y0 = spr.y.max(0) as u16;
        let y1 = (spr.y + spr.bh as i16).min(160).max(0) as u16;
        if ly < y0 || ly >= y1 {
            return;
        }
        self.for_each_cached_sprite_pixel(mmu, &cache, spr, ly, (dispcnt & 0x0040) != 0, mos_h, mos_v, plot);
    }
}

#[inline(always)]
fn sample_obj_texel_idx(
    obj_vram: &[u8],
    tile_start: usize,
    row_stride: usize,
    is_8bpp: bool,
    is_1d: bool,
    tex_x: usize,
    tex_y: usize,
) -> usize {
    let grid_x = tex_x >> 3;
    let grid_y = tex_y >> 3;
    let tile_off = if is_1d && is_8bpp {
        grid_y * row_stride * 2 + grid_x * 2
    } else if is_8bpp {
        grid_y * row_stride + grid_x * 2
    } else {
        grid_y * row_stride + grid_x
    };
    let cur_tile = tile_start + tile_off;
    let px = tex_x & 7;
    let py = tex_y & 7;
    if is_8bpp {
        obj_vram[(cur_tile * 32 + py * 8 + px) & 0x7FFF] as usize
    } else {
        let byte = obj_vram[(cur_tile * 32 + py * 4 + (px >> 1)) & 0x7FFF];
        (if (px & 1) == 0 { byte & 0x0F } else { byte >> 4 }) as usize
    }
}

#[inline(always)]
fn layer_z(priority: u8, source: u8) -> u8 {
    priority * 8 + if source == 5 { 0 } else { source }
}

#[inline(always)]
fn bldcnt_target_bit(source: u8) -> u16 {
    match source {
        0 => 1 << 5,
        5 => 1 << 4,
        s => 1 << (s - 1),
    }
}

#[inline(always)]
fn map_rgb555(a: u16, mut f: impl FnMut(u32) -> u32) -> u16 {
    let r = f((a & 0x1F) as u32) as u16;
    let g = f(((a >> 5) & 0x1F) as u32) as u16;
    let b = f(((a >> 10) & 0x1F) as u32) as u16;
    r | (g << 5) | (b << 10)
}

#[inline(always)]
fn blend_alpha(a: u16, b: u16, eva: u32, evb: u32) -> u16 {
    let rb = ((a as u32 & 0x7C1F) * eva + (b as u32 & 0x7C1F) * evb) >> 4;
    let r = (rb & 0x3F).min(31);
    let bl = ((rb >> 10) & 0x3F).min(31);
    let g = ((((a as u32 & 0x03E0) * eva + (b as u32 & 0x03E0) * evb) >> 9) & 0x3F).min(31);
    (r | (g << 5) | (bl << 10)) as u16
}

#[inline(always)]
fn blend_brighten(a: u16, evy: u32) -> u16 {
    map_rgb555(a, |c| c + (((31 - c) * evy) >> 4))
}

#[inline(always)]
fn blend_darken(a: u16, evy: u32) -> u16 {
    map_rgb555(a, |c| c - ((c * evy) >> 4))
}

#[inline(always)]
fn in_range_1d(coord: u32, c1: u32, c2: u32) -> bool {
    if c1 <= c2 { coord >= c1 && coord < c2 } else { coord >= c1 || coord < c2 }
}

#[inline(always)]
fn apply_effect(px: &CompositorPixel, bldcnt: u16, mode: u8, eva: u32, evb: u32, evy: u32, fx: bool) -> u16 {
    let b_hit = ((bldcnt >> 8) & bldcnt_target_bit(px.snd_source)) != 0;
    if px.top_obj_semi {
        return if fx && b_hit { blend_alpha(px.top_color, px.snd_color, eva, evb) } else { px.top_color };
    }
    if !fx || mode == 0 || (bldcnt & bldcnt_target_bit(px.top_source)) == 0 {
        return px.top_color;
    }
    match mode {
        1 if b_hit => blend_alpha(px.top_color, px.snd_color, eva, evb),
        2 => blend_brighten(px.top_color, evy),
        3 => blend_darken(px.top_color, evy),
        _ => px.top_color,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode3_renders_pixel_and_vblank_irq_edges_once() {
        let mut mmu = GbaMmu::new(vec![]);
        mmu.write_halfword_safe(0x04000000, 0x0403);
        mmu.write_halfword_safe(0x06000000, 0x001F);
        let ppu = GbaPpu::new();
        let mut buf = vec![0u16; 240 * 160];
        ppu.render_scanline(0, &mmu, &mut buf);
        assert_eq!(buf[0], 0x001F);

        let mut mmu2 = GbaMmu::new(vec![]);
        mmu2.write_halfword_safe(0x04000004, 0x0008);
        let mut ppu2 = GbaPpu::new();
        let mut edges = 0u32;
        for _ in 0..(228 * 2) {
            ppu2.tick(1232, &mut mmu2, &mut buf, false);
            if (mmu2.r_if & 1) != 0 {
                edges += 1;
                mmu2.r_if &= !1;
            }
        }
        assert_eq!(edges, 2);
    }

    #[test]
    fn affine_ref_registers_latch_and_step_per_scanline() {
        let mut mmu = GbaMmu::new(vec![]);
        mmu.io[0x22] = 0x80; // PB = 0.5
        mmu.io[0x26] = 0x00;
        mmu.io[0x27] = 0x01; // PD = 1.0
        mmu.io[0x29] = 0x02; // BG2X = 2.0
        mmu.bg_affine_dirty = 0x01;
        let mut ppu = GbaPpu::new();
        let mut buf = vec![0u16; 240 * 160];
        mmu.io[0x06] = 227;
        ppu.tick(1232, &mut mmu, &mut buf, false); // wraps to line 0, latches then steps
        assert_eq!(ppu.bg2_x, 0x0200 + 0x0080);
        assert_eq!(ppu.bg2_y, 0x0100);
    }

    #[test]
    fn blend_window_and_layer_order() {
        assert_eq!(sign_extend_28(0x0FFF_FFFF), -1);
        assert!(layer_z(0, 5) < layer_z(0, 1) && layer_z(0, 1) < layer_z(0, 2));
        assert_eq!(blend_alpha(0x001F, 0x001F, 16, 16) & 0x1F, 31);
        assert_eq!(blend_brighten(0x0000, 16), 0x7FFF);
        assert_eq!(blend_darken(0x7FFF, 16), 0x0000);
        assert!(in_range_1d(2, 240, 5) && !in_range_1d(100, 240, 5));
    }

    #[test]
    fn bitmap_modes_gate_obj_tiles_below_512() {
        let mut mmu = GbaMmu::new(vec![]);
        mmu.write_halfword_safe(0x0500_0202, 0x7C00);
        mmu.write_halfword_safe(0x0601_0000, 0x0011);
        mmu.write_halfword_safe(0x0700_0004, 0x0000); // tile 0
        let ppu = GbaPpu::new();
        let mut hits = 0;
        ppu.for_each_sprite_pixel(&mmu, 0, 0, 0x0043, 1, 1, 512, |_, _| hits += 1);
        assert_eq!(hits, 0);
    }

    #[test]
    fn affine_sprites_and_2d_8bpp_stride() {
        let ppu = GbaPpu::new();
        let mut mmu = GbaMmu::new(vec![]);
        for idx in 1u32..16 {
            mmu.write_halfword_safe(0x0500_0200 + idx * 2, 0x8000 | idx as u16);
        }
        mmu.write_halfword_safe(0x0601_0000 + 32 * 0x20, 7);
        assert_eq!(ppu.sample_sprite_texel(&mmu, 0, 16, true, false, 0, 0, 8), Some(0x8007));

        // 180-degree matrix reflects (3,1) -> (5,7) without reading ATTR1 bit13 as vflip.
        mmu.write_halfword_safe(0x0601_0004, 0x5000); // row 1 byte 1 high nibble = texel (3,1) = idx 5
        mmu.write_halfword_safe(0x0700_0000, 0x0100);
        mmu.write_halfword_safe(0x0700_0002, 0x0000);
        mmu.write_halfword_safe(0x0700_0004, 0x0000);
        mmu.write_halfword_safe(0x0700_0006, 0xFF00);
        mmu.write_halfword_safe(0x0700_001E, 0xFF00);
        let mut out = Vec::new();
        ppu.for_each_sprite_pixel(&mmu, 7, 0, 0x0040, 1, 1, 0, |x, c| out.push((x, c)));
        assert_eq!(out, vec![(5, 0x8005)]);
    }

    #[test]
    fn oam_bucket_cache_rebuilds_on_midframe_hblank_write() {
        let mut mmu = GbaMmu::new(vec![]);
        mmu.write_halfword(0x0400_0000, 0x1040); // Mode 0, OBJ on, 1D
        mmu.write_halfword(0x0500_0202, 0x001F); // OBJ color 1 = red
        mmu.write_halfword(0x0500_0204, 0x03E0); // OBJ color 2 = green
        mmu.vram[0x1_0000..0x1_0020].fill(0x11); // tile 0 = color 1
        mmu.vram[0x1_0020..0x1_0040].fill(0x22); // tile 1 = color 2
        // Sprite 0 at (0,0), 8x8, tile 0
        mmu.write_halfword(0x0700_0000, 0x0000);
        mmu.write_halfword(0x0700_0002, 0x0000);
        mmu.write_halfword(0x0700_0004, 0x0000);

        let mut ppu = GbaPpu::new();
        let mut buf = vec![0u16; 240 * 160];
        ppu.render_scanline_cached(0, &mmu, &mut buf);
        assert_eq!(buf[0], 0x001F);

        // Mid-frame HBlank OAM mutation swaps sprite 0 to tile 1 on line 1.
        mmu.write_halfword(0x0700_0004, 0x0001);
        ppu.render_scanline_cached(1, &mmu, &mut buf);
        assert_eq!(buf[240], 0x03E0);
    }

    #[test]
    fn blend_alpha_clamps_without_wrapping() {
        assert_eq!(blend_alpha(0x7FFF, 0x7FFF, 16, 16), 0x7FFF);
        assert_eq!(blend_alpha(0x001F, 0x001F, 16, 16), 0x001F);
        assert_eq!(blend_alpha(0x03E0, 0x03E0, 16, 16), 0x03E0);
        assert_eq!(blend_alpha(0x7C00, 0x7C00, 16, 16), 0x7C00);
        assert_eq!(blend_alpha(0x001F, 0x7C00, 8, 8), 0x3C0F);
        assert_eq!(blend_alpha(0x7FFF, 0x0000, 16, 0), 0x7FFF);
        assert_eq!(blend_alpha(0x0000, 0x7FFF, 0, 16), 0x7FFF);
    }

    #[test]
    fn mode2_affine_wrap_and_128_obj_early_out() {
        let mut mmu = GbaMmu::new(vec![]);
        // Mode 2, BG2 + OBJ on, 1D mapping
        mmu.write_halfword(0x0400_0000, 0x0002 | 0x0400 | 0x1000 | 0x0040);
        mmu.write_halfword(0x0400_000C, 0x2002 | (16 << 8)); // wrap, 128x128, prio 2, screen 16
        mmu.write_halfword(0x0400_0020, 0x0100); // PA = 1
        mmu.write_halfword(0x0400_0026, 0x0100); // PD = 1
        mmu.write_halfword(0x0500_0002, 0x001F); // BG color 1 = red
        mmu.write_halfword(0x0500_0202, 0x03E0); // OBJ color 1 = green
        mmu.write_halfword(0x0500_0204, 0x7C00); // OBJ color 2 = blue
        mmu.vram[16 * 2048] = 1; // tile 1 at (0,0)
        mmu.vram[64..128].fill(1); // affine tile 1 solid red
        mmu.vram[0x1_0000..0x1_0200].fill(0x11); // OBJ tile 0..15 solid green
        mmu.vram[0x1_0200..0x1_0400].fill(0x22); // OBJ tile 16..31 solid blue

        // Cover scanline 0 with sprite 0 (prio 1, green) and sprite 1 (prio 0, blue) at x=0..64.
        mmu.write_halfword(0x0700_0000, 0x0000);
        mmu.write_halfword(0x0700_0002, 0xC000); // 64x64
        mmu.write_halfword(0x0700_0004, 0x0400); // prio 1, tile 0 (green)
        mmu.write_halfword(0x0700_0008, 0x0000);
        mmu.write_halfword(0x0700_000A, 0xC000 | 16); // x=16, 64x64
        mmu.write_halfword(0x0700_000C, 0x0010); // prio 0, tile 16 (blue)

        let mut ppu = GbaPpu::new();
        let mut buf = vec![0u16; 240 * 160];
        ppu.render_scanline_cached(0, &mmu, &mut buf);
        assert_eq!(buf[0], 0x03E0, "prio 1 green sprite visible at x=0");
        assert_eq!(buf[20], 0x7C00, "prio 0 blue sprite wins over prio 1 green at x=20");
        assert_eq!(buf[100], 0x0000, "uncovered pixel falls back to backdrop");
    }
}
