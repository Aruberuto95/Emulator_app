use crate::gba::mmu::{vram_offset, GbaMmu};

const WIN_OBJ_BIT: u8 = 1 << 4;
const WIN_EFFECT_BIT: u8 = 1 << 5;

/// Sprite dimensions indexed by `(shape << 2) | size`.
const SPRITE_SIZES: [(u16, u16); 12] = [
    (8, 8), (16, 16), (32, 32), (64, 64),   // square
    (16, 8), (32, 8), (32, 16), (64, 32),   // horizontal
    (8, 16), (8, 32), (16, 32), (32, 64),   // vertical
];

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
fn vram_u16(vram: &[u8], off: u32) -> u16 {
    let o = vram_offset(off & !1);
    u16::from_le_bytes([vram[o], vram[o + 1]])
}

#[inline(always)]
fn sign_extend_28(v: u32) -> i32 {
    ((v << 4) as i32) >> 4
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

#[derive(Clone, Copy, Default)]
struct ObjPixel {
    color: u16,
    priority: u8,
    semi: bool,
    present: bool,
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
                        self.render_scanline(vcount, mmu, video_buffer);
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

    fn render_scanline(&self, ly: u16, mmu: &GbaMmu, video_buffer: &mut [u16]) {
        let dispcnt = io_u16(&mmu.io, 0x00);
        let line = &mut video_buffer[ly as usize * 240..ly as usize * 240 + 240];
        if (dispcnt & 0x0080) != 0 {
            line.fill(0x7FFF);
            return;
        }

        let mode = dispcnt & 7;
        let mosaic = io_u16(&mmu.io, 0x4C);
        let ctx = ScanCtx {
            win: self.build_window_mask(ly, mmu, dispcnt),
            win_active: (dispcnt & 0xE000) != 0,
            bg_mos_h: (mosaic & 0xF) + 1,
            bg_mos_v: ((mosaic >> 4) & 0xF) + 1,
            obj_mos_h: ((mosaic >> 8) & 0xF) + 1,
            obj_mos_v: ((mosaic >> 12) & 0xF) + 1,
            min_obj_tile: if mode >= 3 { 512 } else { 0 },
        };

        let bldcnt = io_u16(&mmu.io, 0x50);
        let effect_mode = ((bldcnt >> 6) & 3) as u8;
        let bldalpha = io_u16(&mmu.io, 0x52);
        let eva = (bldalpha & 0x1F).min(16) as u32;
        let evb = ((bldalpha >> 8) & 0x1F).min(16) as u32;
        let evy = (io_u16(&mmu.io, 0x54) & 0x1F).min(16) as u32;

        let backdrop = pal_u16(&mmu.palette_ram, 0) & 0x7FFF;
        let mut scanline = [CompositorPixel {
            top_color: backdrop,
            top_z: 0xFFFF,
            top_source: 0,
            top_obj_semi: false,
            snd_color: backdrop,
            snd_z: 0xFFFF,
            snd_source: 0,
        }; 240];

        match mode {
            0 => {
                for bg in 0..4 {
                    if (dispcnt & (1 << (8 + bg))) != 0 {
                        self.render_bg_layer(bg, ly, &mut scanline, mmu, &ctx);
                    }
                }
            }
            1 => {
                for bg in 0..2 {
                    if (dispcnt & (1 << (8 + bg))) != 0 {
                        self.render_bg_layer(bg, ly, &mut scanline, mmu, &ctx);
                    }
                }
                if (dispcnt & (1 << 10)) != 0 {
                    self.render_affine_bg(2, ly, &mut scanline, mmu, &ctx);
                }
            }
            2 => {
                for bg in [2usize, 3] {
                    if (dispcnt & (1 << (8 + bg))) != 0 {
                        self.render_affine_bg(bg, ly, &mut scanline, mmu, &ctx);
                    }
                }
            }
            3..=5 => self.render_bitmap_mode(mode, ly, &mut scanline, mmu, dispcnt, &ctx),
            _ => {}
        }

        let mut has_semi_obj = false;
        if (dispcnt & 0x1000) != 0 {
            has_semi_obj = self.render_sprites_layer(ly, &mut scanline, mmu, dispcnt, &ctx);
        }

        // Fast 1-layer path when no color effects and no semi-transparent sprites exist.
        if effect_mode == 0 && !has_semi_obj {
            for (x, out) in line.iter_mut().enumerate() {
                *out = scanline[x].top_color & 0x7FFF;
            }
        } else {
            for (x, out) in line.iter_mut().enumerate() {
                let px = &scanline[x];
                let fx = (ctx.win[x] & WIN_EFFECT_BIT) != 0;
                *out = apply_effect(px, bldcnt, effect_mode, eva, evb, evy, fx) & 0x7FFF;
            }
        }
    }

    fn build_window_mask(&self, ly: u16, mmu: &GbaMmu, dispcnt: u16) -> [u8; 240] {
        let win0_en = (dispcnt & 0x2000) != 0;
        let win1_en = (dispcnt & 0x4000) != 0;
        let objwin_en = (dispcnt & 0x8000) != 0;
        if !(win0_en || win1_en || objwin_en) {
            return [0x3F; 240];
        }

        let winin = io_u16(&mmu.io, 0x48);
        let winout = io_u16(&mmu.io, 0x4A);
        let out_ctrl = (winout & 0x3F) as u8;
        let mut mask = [out_ctrl; 240];

        if objwin_en {
            let objwin_ctrl = ((winout >> 8) & 0x3F) as u8;
            let min_tile = if (dispcnt & 7) >= 3 { 512 } else { 0 };
            for idx in (0..128usize).rev() {
                let oam_addr = idx * 8;
                let attr0 = oam_u16(&mmu.oam, oam_addr);
                if ((attr0 >> 10) & 3) != 2 {
                    continue;
                }
                self.for_each_sprite_pixel(mmu, ly, oam_addr, dispcnt, 1, 1, min_tile, |x, _| {
                    mask[x] = objwin_ctrl;
                });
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
            paint_win(&mut mask, 0x44, 0x40, (winin & 0x3F) as u8);
        }
        mask
    }

    /// Text BG scanline renderer with 8-pixel tile-span caching (zero per-pixel map decode).
    fn render_bg_layer(
        &self,
        bg: usize,
        ly: u16,
        scanline: &mut [CompositorPixel; 240],
        mmu: &GbaMmu,
        ctx: &ScanCtx,
    ) {
        let control = io_u16(&mmu.io, 0x08 + bg * 2);
        let priority = (control & 3) as u8;
        let char_base = ((control >> 2) & 3) as usize * 16384;
        let screen_base = ((control >> 8) & 31) as u32 * 2048;
        let is_8bpp = (control & 0x0080) != 0;
        let size = (control >> 14) & 3;
        let hofs = io_u16(&mmu.io, 0x10 + bg * 4) as usize;
        let vofs = io_u16(&mmu.io, 0x12 + bg * 4) as usize;

        let win_bit = 1u8 << bg;
        let z = layer_z(priority, (bg + 1) as u8);
        let source = (bg + 1) as u8;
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
        let row_off = ((tile_y & 31) * 64 + row_y_block) as u32;

        // Fast non-mosaic 8-pixel tile-span path.
        if mh == 1 {
            let mut x = 0usize;
            while x < 240 {
                let x_map = (x + hofs) & map_w_mask;
                let tile_x = x_map >> 3;
                let block_off = if (size & 1) != 0 && tile_x >= 32 {
                    2048 + (tile_x - 32) * 2
                } else {
                    (tile_x & 31) * 2
                } as u32;
                let entry = vram_u16(&mmu.vram, screen_base + row_off + block_off);
                let tile_idx = (entry & 0x03FF) as usize;
                let hflip = (entry & 0x0400) != 0;
                let vflip = (entry & 0x0800) != 0;
                let pal_base = ((entry >> 12) & 0x0F) as usize * 32;
                let final_py = if vflip { 7 - py } else { py };
                let start_px = x_map & 7;
                let run = (8 - start_px).min(240 - x);

                let row_addr = if is_8bpp {
                    vram_offset((char_base + tile_idx * 64 + final_py * 8) as u32)
                } else {
                    vram_offset((char_base + tile_idx * 32 + final_py * 4) as u32)
                };
                if !ctx.win_active && !is_8bpp && !hflip {
                    for i in 0..run {
                        let px = start_px + i;
                        let b = mmu.vram[row_addr + (px >> 1)];
                        let idx = if (px & 1) == 0 { b & 0x0F } else { b >> 4 };
                        if idx != 0 {
                            scanline[x + i].insert(
                                pal_u16(&mmu.palette_ram, pal_base + idx as usize * 2),
                                z,
                                source,
                                false,
                            );
                        }
                    }
                } else {
                    for i in 0..run {
                        let sx = x + i;
                        if ctx.win_active && (ctx.win[sx] & win_bit) == 0 {
                            continue;
                        }
                        let fpx = if hflip { 7 - (start_px + i) } else { start_px + i };
                        let idx = if is_8bpp {
                            mmu.vram[row_addr + fpx]
                        } else {
                            let b = mmu.vram[row_addr + (fpx >> 1)];
                            if (fpx & 1) == 0 { b & 0x0F } else { b >> 4 }
                        };
                        if idx != 0 {
                            let p_off = if is_8bpp { idx as usize * 2 } else { pal_base + idx as usize * 2 };
                            scanline[sx].insert(pal_u16(&mmu.palette_ram, p_off), z, source, false);
                        }
                    }
                }
                x += run;
            }
            return;
        }

        // Mosaic horizontal path.
        for x in 0..240usize {
            if (ctx.win[x] & win_bit) == 0 {
                continue;
            }
            let x_eff = x - (x % mh);
            let x_map = (x_eff + hofs) & map_w_mask;
            let tile_x = x_map >> 3;
            let px = x_map & 7;
            let block_off = if (size & 1) != 0 && tile_x >= 32 {
                2048 + (tile_x - 32) * 2
            } else {
                (tile_x & 31) * 2
            } as u32;
            let entry = vram_u16(&mmu.vram, screen_base + row_off + block_off);
            let tile_idx = (entry & 0x03FF) as usize;
            let fpx = if (entry & 0x0400) != 0 { 7 - px } else { px };
            let fpy = if (entry & 0x0800) != 0 { 7 - py } else { py };
            let idx = if is_8bpp {
                mmu.vram[vram_offset((char_base + tile_idx * 64 + fpy * 8 + fpx) as u32)]
            } else {
                let b = mmu.vram[vram_offset((char_base + tile_idx * 32 + fpy * 4 + (fpx >> 1)) as u32)];
                if (fpx & 1) == 0 { b & 0x0F } else { b >> 4 }
            };
            if idx != 0 {
                let p_off = if is_8bpp {
                    idx as usize * 2
                } else {
                    ((entry >> 12) & 0x0F) as usize * 32 + idx as usize * 2
                };
                scanline[x].insert(pal_u16(&mmu.palette_ram, p_off), z, source, false);
            }
        }
    }

    /// Affine BG renderer using internal latched reference points and incremental stepping.
    fn render_affine_bg(
        &self,
        bg: usize,
        ly: u16,
        scanline: &mut [CompositorPixel; 240],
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
        let tiles_per_row = (size_px >> 3) as usize;

        let win_bit = 1u8 << bg;
        let z = layer_z(priority, (bg + 1) as u8);
        let source = (bg + 1) as u8;
        let mh = if (control & 0x40) != 0 { ctx.bg_mos_h as i32 } else { 1 };

        let base = if bg == 2 { 0x20 } else { 0x30 };
        let pa = io_u16(&mmu.io, base) as i16 as i32;
        let pc = io_u16(&mmu.io, base + 4) as i16 as i32;
        let (mut cur_x, mut cur_y) = self.affine_origin(mmu, bg, ly);

        for x in 0..240usize {
            let (tx_fp, ty_fp) = if mh == 1 {
                let pair = (cur_x, cur_y);
                cur_x = cur_x.wrapping_add(pa);
                cur_y = cur_y.wrapping_add(pc);
                pair
            } else {
                let x_eff = (x as i32) - (x as i32 % mh);
                (cur_x.wrapping_add(pa * x_eff), cur_y.wrapping_add(pc * x_eff))
            };
            if (ctx.win[x] & win_bit) == 0 {
                continue;
            }
            let mut tx = tx_fp >> 8;
            let mut ty = ty_fp >> 8;
            if (tx | ty) < 0 || tx >= size_px || ty >= size_px {
                if wrap {
                    tx &= size_mask;
                    ty &= size_mask;
                } else {
                    continue;
                }
            }
            let tile_idx = mmu.vram[vram_offset((screen_base + (ty as usize >> 3) * tiles_per_row + (tx as usize >> 3)) as u32)] as usize;
            let color_idx = mmu.vram[vram_offset((char_base + tile_idx * 64 + (ty as usize & 7) * 8 + (tx as usize & 7)) as u32)];
            if color_idx != 0 {
                scanline[x].insert(pal_u16(&mmu.palette_ram, color_idx as usize * 2), z, source, false);
            }
        }
    }

    /// Unified bitmap renderer for Modes 3 (240x160 16bpp), 4 (240x160 8bpp), and 5 (160x128 16bpp),
    /// supporting BG2 affine transforms with a fast identity-blit path.
    fn render_bitmap_mode(
        &self,
        mode: u16,
        ly: u16,
        scanline: &mut [CompositorPixel; 240],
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
                        if idx != 0 && (ctx.win[x] & 0x04) != 0 {
                            scanline[x].insert(pal_u16(&mmu.palette_ram, idx as usize * 2), z, 3, false);
                        }
                    }
                }
                _ => {
                    let base = page + row * 2;
                    for x in 0..width {
                        if (ctx.win[x] & 0x04) != 0 {
                            let c = u16::from_le_bytes([mmu.vram[base + x * 2], mmu.vram[base + x * 2 + 1]]);
                            scanline[x].insert(c, z, 3, false);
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
            if (ctx.win[x] & 0x04) == 0 || tx < 0 || ty < 0 || tx >= bw || ty >= bh {
                continue;
            }
            let off = ty as usize * bw as usize + tx as usize;
            if mode == 4 {
                let idx = mmu.vram[page + off];
                if idx != 0 {
                    scanline[x].insert(pal_u16(&mmu.palette_ram, idx as usize * 2), z, 3, false);
                }
            } else {
                let base = page + off * 2;
                let c = u16::from_le_bytes([mmu.vram[base], mmu.vram[base + 1]]);
                scanline[x].insert(c, z, 3, false);
            }
        }
    }

    fn render_sprites_layer(
        &self,
        ly: u16,
        scanline: &mut [CompositorPixel; 240],
        mmu: &GbaMmu,
        dispcnt: u16,
        ctx: &ScanCtx,
    ) -> bool {
        let mut obj = [ObjPixel::default(); 240];
        let mut has_semi = false;
        let mut any_obj = false;
        for idx in (0..128usize).rev() {
            let oam_addr = idx * 8;
            let attr0 = oam_u16(&mmu.oam, oam_addr);
            let mode = (attr0 >> 10) & 3;
            // Skip window-mode sprites and non-rotscale disabled sprites before reading attr1/attr2.
            if mode == 2 || (attr0 & 0x0300) == 0x0200 {
                continue;
            }
            let attr2 = oam_u16(&mmu.oam, oam_addr + 4);
            let priority = ((attr2 >> 10) & 3) as u8;
            let semi = mode == 1;
            let (mh, mv) = if (attr0 & 0x1000) != 0 { (ctx.obj_mos_h, ctx.obj_mos_v) } else { (1, 1) };
            self.for_each_sprite_pixel(mmu, ly, oam_addr, dispcnt, mh, mv, ctx.min_obj_tile, |x, color| {
                let p = &mut obj[x];
                if !p.present || priority <= p.priority {
                    p.present = true;
                    p.color = color;
                    p.priority = priority;
                    p.semi = semi;
                    has_semi |= semi;
                    any_obj = true;
                }
            });
        }
        if !any_obj {
            return false;
        }
        if ctx.win_active {
            for x in 0..240 {
                let p = &obj[x];
                if p.present && (ctx.win[x] & WIN_OBJ_BIT) != 0 {
                    scanline[x].insert(p.color, layer_z(p.priority, 5), 5, p.semi);
                }
            }
        } else {
            for x in 0..240 {
                let p = &obj[x];
                if p.present {
                    scanline[x].insert(p.color, layer_z(p.priority, 5), 5, p.semi);
                }
            }
        }
        has_semi
    }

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
        let grid_x = tex_x >> 3;
        let grid_y = tex_y >> 3;
        let row_stride = if is_1d_mapping { w >> 3 } else { 32 };
        let tile_off = if is_1d_mapping && is_8bpp {
            grid_y * row_stride * 2 + grid_x * 2
        } else if is_8bpp {
            grid_y * row_stride + grid_x * 2
        } else {
            grid_y * row_stride + grid_x
        } as u32;
        let cur_tile = tile_start as u32 + tile_off;
        let px = (tex_x & 7) as u32;
        let py = (tex_y & 7) as u32;
        let pixel_idx = if is_8bpp {
            mmu.vram[vram_offset(0x1_0000 + cur_tile * 32 + py * 8 + px)]
        } else {
            let byte = mmu.vram[vram_offset(0x1_0000 + cur_tile * 32 + py * 4 + (px >> 1))];
            if (px & 1) == 0 { byte & 0x0F } else { byte >> 4 }
        };
        if pixel_idx == 0 {
            return None;
        }
        let p_off = if is_8bpp {
            0x200 + pixel_idx as usize * 2
        } else {
            0x200 + (palette_idx as usize * 16 + pixel_idx as usize) * 2
        };
        Some(pal_u16(&mmu.palette_ram, p_off))
    }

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
        mut plot: impl FnMut(usize, u16),
    ) {
        let attr0 = oam_u16(&mmu.oam, oam_addr);
        let rotscale = (attr0 & 0x0100) != 0;
        if !rotscale && (attr0 & 0x0200) != 0 {
            return;
        }
        let attr1 = oam_u16(&mmu.oam, oam_addr + 2);
        let shape = ((attr0 >> 14) & 3) as usize;
        if shape >= 3 {
            return;
        }
        let (w, h) = SPRITE_SIZES[shape * 4 + ((attr1 >> 14) & 3) as usize];
        let mut y = (attr0 & 0x00FF) as i16;
        if y >= 160 { y -= 256; }
        let ly_i = ly as i16;
        let bh = if rotscale && (attr0 & 0x0200) != 0 { h * 2 } else { h };
        if ly_i < y || ly_i >= y + bh as i16 {
            return;
        }
        let attr2 = oam_u16(&mmu.oam, oam_addr + 4);
        let tile_start = attr2 & 0x03FF;
        if tile_start < min_obj_tile {
            return; // OBJ tiles 0..511 overlap bitmap VRAM in modes 3-5
        }
        let mut x_pos = (attr1 & 0x01FF) as i16;
        if x_pos >= 256 { x_pos -= 512; }
        let bw = if rotscale && (attr0 & 0x0200) != 0 { w * 2 } else { w };
        let ix_start = (-x_pos).max(0) as i32;
        let ix_end = (240 - x_pos).min(bw as i16) as i32;
        if ix_start >= ix_end {
            return;
        }

        let is_8bpp = (attr0 & 0x2000) != 0;
        let palette_idx = ((attr2 >> 12) & 0x0F) as u8;
        let is_1d = (dispcnt & 0x0040) != 0;

        if rotscale {
            let iy = (ly_i - y) as i32;
            let base = ((attr1 >> 9) & 0x1F) as usize * 32;
            let pa = oam_u16(&mmu.oam, base + 0x06) as i16 as i32;
            let pb = oam_u16(&mmu.oam, base + 0x0E) as i16 as i32;
            let pc = oam_u16(&mmu.oam, base + 0x16) as i16 as i32;
            let pd = oam_u16(&mmu.oam, base + 0x1E) as i16 as i32;
            let (hw, hh) = ((w / 2) as i32, (h / 2) as i32);
            let (cx, cy) = ((bw / 2) as i32, (bh / 2) as i32);
            let dy = (iy - iy % mos_v as i32) - cy;
            for ix in ix_start..ix_end {
                let dx = (ix - ix % mos_h as i32) - cx;
                let tx = ((pa * dx + pb * dy) >> 8) + hw;
                let ty = ((pc * dx + pd * dy) >> 8) + hh;
                if tx < 0 || tx >= w as i32 || ty < 0 || ty >= h as i32 {
                    continue;
                }
                if let Some(c) = self.sample_sprite_texel(mmu, tile_start, w, is_8bpp, is_1d, palette_idx, tx as u16, ty as u16) {
                    plot((x_pos as i32 + ix) as usize, c);
                }
            }
            return;
        }

        let py = (ly_i - y) as u16;
        let py_s = py - py % mos_v;
        let final_py = if (attr1 & 0x2000) != 0 { h - 1 - py_s } else { py_s };
        let hflip = (attr1 & 0x1000) != 0;
        for ix in ix_start..ix_end {
            let px = ix as u16;
            let px_s = px - px % mos_h;
            let final_px = if hflip { w - 1 - px_s } else { px_s };
            if let Some(c) = self.sample_sprite_texel(mmu, tile_start, w, is_8bpp, is_1d, palette_idx, final_px, final_py) {
                plot((x_pos as i32 + ix) as usize, c);
            }
        }
    }
}

#[inline(always)]
fn layer_z(priority: u8, source: u8) -> u16 {
    (priority as u16) * 8 + if source == 5 { 0 } else { source as u16 }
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
    let r = ((((a & 0x1F) as u32 * eva + (b & 0x1F) as u32 * evb) >> 4).min(31)) as u16;
    let g = (((((a >> 5) & 0x1F) as u32 * eva + ((b >> 5) & 0x1F) as u32 * evb) >> 4).min(31)) as u16;
    let bl = (((((a >> 10) & 0x1F) as u32 * eva + ((b >> 10) & 0x1F) as u32 * evb) >> 4).min(31)) as u16;
    r | (g << 5) | (bl << 10)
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
}
