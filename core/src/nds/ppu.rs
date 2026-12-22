// core/src/nds/ppu.rs
//
// Dual-engine NDS 2D PPU with resolved per-scanline VRAM views, 8px tile-row caching,
// affine/extended BGs, regular/affine/bitmap/semi-transparent/OBJ-window sprites,
// windows, mosaic, BLDCNT, MASTER_BRIGHT, and 3D BG0 alpha compositing.

use crate::nds::mmu::{NdsMmu, VramSlotView};
use crate::snapshot::{Snap, Visitor};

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

pub struct NdsPpu {
    pub cycle_accumulator: u32,
    pub frame_completed: bool,
    pub frame_count: u32,
    pub prof_render_ns: u64,
}

impl Default for NdsPpu {
    fn default() -> Self {
        Self::new()
    }
}

struct ObjLine {
    color: [u16; 256],
    prio: [u8; 256],
    semi: [bool; 256],
    objwin: [bool; 256],
    has_objwin: bool,
}

impl NdsPpu {
    pub fn new() -> Self {
        Self { cycle_accumulator: 0, frame_completed: false, frame_count: 0, prof_render_ns: 0 }
    }

    pub fn reset(&mut self) {
        self.cycle_accumulator = 0;
        self.frame_completed = false;
        self.frame_count = 0;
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
                    self.render_scanline(vcount, mmu, video_buffer);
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

    pub fn render_scanline(&self, ly: u16, mmu: &NdsMmu, video_buffer: &mut [u16]) {
        if ly >= 192 {
            return;
        }
        let line_a = Self::render_engine_line(false, ly, mmu);
        let line_b = Self::render_engine_line(true, ly, mmu);
        let a_on_top = (mmu.arm9_io[0x305] & 0x80) != 0;
        let top_offset = ly as usize * 256;
        let bottom_offset = (192 + ly) as usize * 256;
        if a_on_top {
            video_buffer[top_offset..top_offset + 256].copy_from_slice(&line_a);
            video_buffer[bottom_offset..bottom_offset + 256].copy_from_slice(&line_b);
        } else {
            video_buffer[top_offset..top_offset + 256].copy_from_slice(&line_b);
            video_buffer[bottom_offset..bottom_offset + 256].copy_from_slice(&line_a);
        }
        if mmu.buttons.nds_touch_pressed {
            let tx = mmu.buttons.nds_touch_x as usize;
            let ty = mmu.buttons.nds_touch_y as usize;
            if (ly as usize == ty || ly as usize == ty + 1) && ty < 192 && tx < 256 {
                video_buffer[bottom_offset + tx] = 0x03FF;
                if tx + 1 < 256 {
                    video_buffer[bottom_offset + tx + 1] = 0x03FF;
                }
            }
        }
    }

    fn render_engine_line(engine_b: bool, ly: u16, mmu: &NdsMmu) -> [u16; 256] {
        let io = if engine_b { 0x1000usize } else { 0 };
        let dispcnt = rd32(&mmu.arm9_io, io);
        let pal_base = if engine_b { 0x400usize } else { 0 };
        let backdrop = rd16(&mmu.palette_ram, pal_base) & 0x7FFF;
        let mut line = [backdrop; 256];

        match (dispcnt >> 16) & 3 {
            0 => line = [0x7FFF; 256],
            1 => {
                let mut layer = [5u8; 256];
                let mut under = [backdrop; 256];
                let mut under_layer = [5u8; 256];
                let mut top_alpha = [31u8; 256];
                let mut obj_semi = [false; 256];

                let objs = if dispcnt & 0x1000 != 0 {
                    Some(Self::draw_objs(engine_b, ly, dispcnt, mmu))
                } else {
                    None
                };

                let wmask = Self::build_window_mask(io, ly, dispcnt, mmu, objs.as_ref());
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
                            for x in 0..256usize {
                                if wmask[x] & 1 == 0 {
                                    continue;
                                }
                                let px = mmu.gx.engine.fb[base + x];
                                if px & 0x8000 != 0 {
                                    under[x] = line[x];
                                    under_layer[x] = layer[x];
                                    layer[x] = 0;
                                    line[x] = px & 0x7FFF;
                                    top_alpha[x] = mmu.gx.engine.fb_alpha[base + x];
                                }
                            }
                            continue;
                        }
                        let use_ly = if bgcnt & 0x40 != 0 && bg_mos_v > 1 {
                            (ly as usize / bg_mos_v * bg_mos_v) as u16
                        } else {
                            ly
                        };
                        let kind = BG_KIND[bg_mode.min(7)][bg];
                        match kind {
                            0 => Self::draw_text_bg(
                                engine_b, bg, dispcnt, bgcnt, use_ly, mmu, &bg_view, &wmask,
                                bg_mos_h, &mut line, &mut layer, &mut under, &mut under_layer,
                            ),
                            1 => Self::draw_affine_bg(
                                io, bg, bgcnt, use_ly, mmu, &bg_view, pal_base, &wmask,
                                &mut line, &mut layer, &mut under, &mut under_layer,
                            ),
                            2 => Self::draw_ext_bg(
                                io, bg, bgcnt, use_ly, mmu, &bg_view, pal_base, &wmask,
                                &mut line, &mut layer, &mut under, &mut under_layer,
                            ),
                            3 => Self::draw_large_bitmap(
                                bgcnt, use_ly, mmu, &bg_view, pal_base, &wmask,
                                &mut line, &mut layer, &mut under, &mut under_layer,
                            ),
                            _ => {}
                        }
                    }
                    if let Some(o) = &objs {
                        for x in 0..256usize {
                            if o.prio[x] == prio as u8 && wmask[x] & 0x10 != 0 {
                                under[x] = line[x];
                                under_layer[x] = layer[x];
                                layer[x] = 4;
                                line[x] = o.color[x];
                                obj_semi[x] = o.semi[x];
                                top_alpha[x] = 31;
                            }
                        }
                    }
                }

                // BLDCNT color effects + forced semi-transparent OBJ + 3D alpha.
                let bldcnt = rd16(&mmu.arm9_io, io + 0x50);
                let effect = (bldcnt >> 6) & 3;
                let first = bldcnt as u32 & 0x3F;
                let second = (bldcnt as u32 >> 8) & 0x3F;
                let bldalpha = rd16(&mmu.arm9_io, io + 0x52);
                let eva = (bldalpha as u32 & 0x1F).min(16);
                let evb = ((bldalpha as u32 >> 8) & 0x1F).min(16);
                let evy = (mmu.arm9_io[io + 0x54] as u32 & 0x1F).min(16);

                if effect != 0 || objs.is_some() || (!engine_b && dispcnt & 0x8 != 0) {
                    for x in 0..256usize {
                        if layer[x] == 0 && top_alpha[x] < 31 && wmask[x] & 0x20 != 0 {
                            let a = u32::from(top_alpha[x]);
                            line[x] = Self::alpha_blend_31(line[x], under[x], a, 31 - a);
                            continue;
                        }
                        if layer[x] == 4 && obj_semi[x] && (second >> under_layer[x]) & 1 != 0 {
                            line[x] = Self::alpha_blend(line[x], under[x], eva, evb);
                            continue;
                        }
                        if effect == 0 || (first >> layer[x]) & 1 == 0 || wmask[x] & 0x20 == 0 {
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
                for (x, px) in line.iter_mut().enumerate() {
                    let off = base + x * 2;
                    *px = u16::from_le_bytes([view.read(off), view.read(off + 1)]) & 0x7FFF;
                }
            }
            _ => {}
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
        line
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

    fn draw_objs(engine_b: bool, ly: u16, dispcnt: u32, mmu: &NdsMmu) -> ObjLine {
        let mut out = ObjLine {
            color: [0; 256],
            prio: [0xFF; 256],
            semi: [false; 256],
            objwin: [false; 256],
            has_objwin: false,
        };
        let oam_base = if engine_b { 0x400usize } else { 0 };
        let map_1d = dispcnt & 0x10 != 0;
        let boundary = (dispcnt >> 20) & 3;
        let bmp_1d = dispcnt & 0x40 != 0;
        let bmp_bound = (dispcnt >> 22) & 1;
        let pal_base = if engine_b { 0x600usize } else { 0x200 };
        let view = if engine_b { mmu.vram.obj_b_view() } else { mmu.vram.obj_a_view() };

        const SIZES: [(u32, u32); 12] = [
            (8, 8), (16, 16), (32, 32), (64, 64),
            (16, 8), (32, 8), (32, 16), (64, 32),
            (8, 16), (8, 32), (16, 32), (32, 64),
        ];

        for i in 0..128usize {
            let at = oam_base + i * 8;
            let a0 = rd16(&mmu.oam, at);
            let rotscale = a0 & 0x100 != 0;
            if !rotscale && a0 & 0x200 != 0 {
                continue;
            }
            let mode = (a0 >> 10) & 3;
            let a1 = rd16(&mmu.oam, at + 2);
            let shape = ((a0 >> 14) & 3) as usize;
            if shape == 3 {
                continue;
            }
            let (w, h) = SIZES[shape * 4 + ((a1 >> 14) & 3) as usize];
            let (aw, ah) = if rotscale && a0 & 0x200 != 0 { (w * 2, h * 2) } else { (w, h) };
            let row = u32::from(ly).wrapping_sub(u32::from(a0 & 0xFF)) & 0xFF;
            if row >= ah {
                continue;
            }
            let a2 = rd16(&mmu.oam, at + 4);
            let x0 = {
                let x = (a1 & 0x1FF) as i32;
                if x >= 256 { x - 512 } else { x }
            };
            if x0 >= 256 || x0 + aw as i32 <= 0 {
                continue;
            }
            let (pa, pb, pc, pd) = if rotscale {
                let g = oam_base + (((a1 >> 9) & 0x1F) as usize) * 32;
                let p = |o: usize| i16::from_le_bytes([mmu.oam[g + o], mmu.oam[g + o + 1]]) as i32;
                (p(6), p(14), p(22), p(30))
            } else {
                (0x100, 0, 0, 0x100)
            };
            let color256 = a0 & 0x2000 != 0;
            let tile = u32::from(a2 & 0x3FF);
            let oprio = ((a2 >> 10) & 3) as u8;
            let pal16 = ((a2 >> 12) & 0xF) as usize;
            let py_flip = if !rotscale && a1 & 0x2000 != 0 { h - 1 - row } else { row };
            let hflip = !rotscale && a1 & 0x1000 != 0;
            let sx_start = if x0 < 0 { (-x0) as u32 } else { 0 };
            let sx_end = aw.min((256 - x0) as u32);

            for sx in sx_start..sx_end {
                let x = (x0 + sx as i32) as usize;
                if mode != 2 && oprio >= out.prio[x] {
                    continue;
                }
                let (px, py) = if rotscale {
                    let dx = sx as i32 - (aw / 2) as i32;
                    let dy = row as i32 - (ah / 2) as i32;
                    let tx = ((pa * dx + pb * dy) >> 8) + (w / 2) as i32;
                    let ty = ((pc * dx + pd * dy) >> 8) + (h / 2) as i32;
                    if !(0..w as i32).contains(&tx) || !(0..h as i32).contains(&ty) {
                        continue;
                    }
                    (tx as u32, ty as u32)
                } else {
                    (if hflip { w - 1 - sx } else { sx }, py_flip)
                };

                if mode == 3 {
                    // Bitmap OBJ (16bpp direct BGR555, alpha in a2[12..15]).
                    let stride = if bmp_1d { w } else if bmp_bound != 0 { 256 } else { 128 };
                    let base = if bmp_1d {
                        tile * (128 << bmp_bound)
                    } else {
                        let mask_x = if bmp_bound != 0 { 0x1F } else { 0x0F };
                        ((tile & mask_x) * 16) + ((tile & !mask_x) * 128)
                    };
                    let off = (base + (py * stride + px) * 2) as usize;
                    let col = u16::from_le_bytes([view.read(off), view.read(off + 1)]);
                    if col & 0x8000 != 0 {
                        out.color[x] = col & 0x7FFF;
                        out.prio[x] = oprio;
                        out.semi[x] = false;
                    }
                    continue;
                }

                let (tx, ty, ipx, ipy) = (px / 8, py / 8, px & 7, py & 7);
                let off = if color256 {
                    let t = if map_1d {
                        tile * (32 << boundary) + (ty * (w / 8) + tx) * 64
                    } else {
                        (tile + ty * 32 + tx * 2) * 32
                    };
                    (t + ipy * 8 + ipx) as usize
                } else {
                    let t = if map_1d {
                        tile * (32 << boundary) + (ty * (w / 8) + tx) * 32
                    } else {
                        (tile + ty * 32 + tx) * 32
                    };
                    (t + ipy * 4 + ipx / 2) as usize
                };
                let raw = view.read(off);
                let ci = if color256 {
                    raw as usize
                } else if ipx & 1 != 0 {
                    (raw >> 4) as usize
                } else {
                    (raw & 0xF) as usize
                };
                if ci == 0 {
                    continue;
                }
                if mode == 2 {
                    out.objwin[x] = true;
                    out.has_objwin = true;
                    continue;
                }
                let pi = if color256 { ci } else { pal16 * 16 + ci };
                out.color[x] = rd16(&mmu.palette_ram, pal_base + pi * 2) & 0x7FFF;
                out.prio[x] = oprio;
                out.semi[x] = mode == 1;
            }
        }
        out
    }

    /// Text BG with 8-pixel tile-row caching (reads map entry once per tile instead of per pixel).
    #[allow(clippy::too_many_arguments)]
    fn draw_text_bg(
        engine_b: bool,
        bg: usize,
        dispcnt: u32,
        bgcnt: u16,
        ly: u16,
        mmu: &NdsMmu,
        view: &VramSlotView<'_>,
        wmask: &[u8; 256],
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
            ((((dispcnt >> 24) & 7) * 0x1_0000) as usize, (((dispcnt >> 27) & 7) * 0x1_0000) as usize)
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
        let mut cached_map_off = usize::MAX;
        let mut row_base = 0usize;
        let mut hflip = false;
        let mut pal_bank = 0usize;

        for xi in 0..256usize {
            let sx = if use_mos { (xi / mos_h * mos_h) as u32 } else { xi as u32 };
            let xx = (sx + hofs) & w_mask;
            let sbb = match size {
                1 => xx >> 8,
                3 => (xx >> 8) | sbb_y,
                _ => sbb_y,
            };
            let map_off = screen_base + (sbb * 0x800 + (tile_y * 32 + ((xx >> 3) & 31)) * 2) as usize;
            if map_off != cached_map_off {
                cached_map_off = map_off;
                let entry = u16::from_le_bytes([view.read(map_off), view.read(map_off + 1)]);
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
            if (wmask[xi] >> bg) & 1 == 0 {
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
            under[xi] = line[xi];
            under_layer[xi] = layer[xi];
            layer[xi] = bg as u8;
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
        wmask: &[u8; 256],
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
        let tiles_per_row = (size_px / 8) as usize;
        let wrap = (bgcnt & (1 << 13)) != 0;
        let char_base = ((bgcnt as usize >> 2) & 0xF) * 0x4000;
        let screen_base = ((bgcnt as usize >> 8) & 0x1F) * 0x800;

        for x in 0..256usize {
            let (mut tx, mut ty) = (rx >> 8, ry >> 8);
            rx = rx.wrapping_add(pa);
            ry = ry.wrapping_add(pc);
            if (wmask[x] >> bg) & 1 == 0 {
                continue;
            }
            if wrap {
                tx &= size_px - 1;
                ty &= size_px - 1;
            } else if tx < 0 || ty < 0 || tx >= size_px || ty >= size_px {
                continue;
            }
            let tile = view.read(screen_base + (ty as usize / 8) * tiles_per_row + (tx as usize / 8)) as usize;
            let ci = view.read(char_base + tile * 64 + (ty as usize & 7) * 8 + (tx as usize & 7)) as usize;
            if ci == 0 {
                continue;
            }
            under[x] = line[x];
            under_layer[x] = layer[x];
            layer[x] = bg as u8;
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
        wmask: &[u8; 256],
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

        if is_bitmap {
            const DIMS: [(i32, i32); 4] = [(128, 128), (256, 256), (512, 256), (512, 512)];
            let (w, h) = DIMS[size_idx];
            let base = ((bgcnt as usize >> 8) & 0x1F) * 0x4000;
            for x in 0..256usize {
                let (mut tx, mut ty) = (rx >> 8, ry >> 8);
                rx = rx.wrapping_add(pa);
                ry = ry.wrapping_add(pc);
                if (wmask[x] >> bg) & 1 == 0 {
                    continue;
                }
                if wrap {
                    tx &= w - 1;
                    ty &= h - 1;
                } else if tx < 0 || ty < 0 || tx >= w || ty >= h {
                    continue;
                }
                let pix_idx = ty as usize * w as usize + tx as usize;
                let color = if is_direct {
                    let c = u16::from_le_bytes([view.read(base + pix_idx * 2), view.read(base + pix_idx * 2 + 1)]);
                    if c & 0x8000 == 0 { continue; }
                    c & 0x7FFF
                } else {
                    let ci = view.read(base + pix_idx) as usize;
                    if ci == 0 { continue; }
                    rd16(&mmu.palette_ram, pal_base + ci * 2) & 0x7FFF
                };
                under[x] = line[x];
                under_layer[x] = layer[x];
                layer[x] = bg as u8;
                line[x] = color;
            }
        } else {
            // Extended 16-bit rotscale text map (tile, H/V flip, 4-bit palette bank).
            let size_px = 128i32 << size_idx;
            let tiles_per_row = (size_px / 8) as usize;
            let char_base = ((bgcnt as usize >> 2) & 0xF) * 0x4000;
            let screen_base = ((bgcnt as usize >> 8) & 0x1F) * 0x800;
            for x in 0..256usize {
                let (mut tx, mut ty) = (rx >> 8, ry >> 8);
                rx = rx.wrapping_add(pa);
                ry = ry.wrapping_add(pc);
                if (wmask[x] >> bg) & 1 == 0 {
                    continue;
                }
                if wrap {
                    tx &= size_px - 1;
                    ty &= size_px - 1;
                } else if tx < 0 || ty < 0 || tx >= size_px || ty >= size_px {
                    continue;
                }
                let map_off = screen_base + ((ty as usize / 8) * tiles_per_row + (tx as usize / 8)) * 2;
                let entry = u16::from_le_bytes([view.read(map_off), view.read(map_off + 1)]);
                let tile = (entry & 0x3FF) as usize;
                let px = if entry & 0x400 != 0 { 7 - (tx as usize & 7) } else { tx as usize & 7 };
                let py = if entry & 0x800 != 0 { 7 - (ty as usize & 7) } else { ty as usize & 7 };
                let ci = view.read(char_base + tile * 64 + py * 8 + px) as usize;
                if ci == 0 {
                    continue;
                }
                under[x] = line[x];
                under_layer[x] = layer[x];
                layer[x] = bg as u8;
                line[x] = rd16(&mmu.palette_ram, pal_base + ci * 2) & 0x7FFF;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_large_bitmap(
        bgcnt: u16,
        ly: u16,
        mmu: &NdsMmu,
        view: &VramSlotView<'_>,
        pal_base: usize,
        wmask: &[u8; 256],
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
        let wrap = (bgcnt & (1 << 13)) != 0;
        for x in 0..256usize {
            let (mut tx, mut ty) = (rx >> 8, ry >> 8);
            rx = rx.wrapping_add(pa);
            ry = ry.wrapping_add(pc);
            if (wmask[x] >> 2) & 1 == 0 {
                continue;
            }
            if wrap {
                tx &= w - 1;
                ty &= h - 1;
            } else if tx < 0 || ty < 0 || tx >= w || ty >= h {
                continue;
            }
            let ci = view.read(ty as usize * w as usize + tx as usize) as usize;
            if ci == 0 {
                continue;
            }
            under[x] = line[x];
            under_layer[x] = layer[x];
            layer[x] = 2;
            line[x] = rd16(&mmu.palette_ram, pal_base + ci * 2) & 0x7FFF;
        }
    }
}

impl Snap for NdsPpu {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.cycle_accumulator.snap(v);
        self.frame_completed.snap(v);
        self.frame_count.snap(v);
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
}
