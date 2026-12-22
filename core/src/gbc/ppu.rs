use crate::gbc::mmu::Mmu;

/// Classic 4-shade DMG palette mapped to native BGR555.
const DMG_SHADES: [u16; 4] = [0x7FFF, 0x56B5, 0x294A, 0x0000];

#[inline]
fn palette_color(lo: u8, hi: u8) -> u16 {
    u16::from_le_bytes([lo, hi]) & 0x7FFF
}

#[inline]
fn dmg_color(reg: u8, idx: u8) -> u16 {
    DMG_SHADES[((reg >> (idx * 2)) & 0x03) as usize]
}

/// Game Boy / Game Boy Color Picture Processing Unit (event-driven).
pub struct Ppu {
    pub cycle_accumulator: u32,
    pub window_y_internal: u8,
    pub lcd_was_off: bool,
    pub frame_completed: bool,
    pub dbg_stat_mode0_irq: u32,
    pub dbg_stat_reentrant: u32,
    stat_irq_line: bool,
}

impl Default for Ppu {
    fn default() -> Self {
        Self::new()
    }
}

impl Ppu {
    pub fn new() -> Self {
        Self {
            cycle_accumulator: 0,
            window_y_internal: 0,
            lcd_was_off: false,
            frame_completed: false,
            dbg_stat_mode0_irq: 0,
            dbg_stat_reentrant: 0,
            stat_irq_line: false,
        }
    }

    pub fn reset(&mut self) {
        self.cycle_accumulator = 0;
        self.window_y_internal = 0;
        self.lcd_was_off = false;
        self.frame_completed = false;
        self.stat_irq_line = false;
    }

    /// Re-evaluate the OR'd STAT interrupt line and raise IF bit 1 on 0 -> 1 edge only.
    #[inline]
    fn update_stat_irq(&mut self, mmu: &mut Mmu, stat: u8) {
        let mode = stat & 0x03;
        let lyc_hit = (stat & 0x04) != 0 && (stat & 0x40) != 0;
        let mode_hit = (mode == 0 && (stat & 0x08) != 0)
            || (mode == 1 && (stat & 0x10) != 0)
            || (mode == 2 && (stat & 0x20) != 0);
        let line = lyc_hit || mode_hit;
        if line && !self.stat_irq_line {
            if mode == 0 && (stat & 0x08) != 0 {
                self.dbg_stat_mode0_irq += 1;
                if (mmu.io[0x0F] & 0x02) != 0 {
                    self.dbg_stat_reentrant += 1;
                }
            }
            mmu.io[0x0F] |= 0x02;
        }
        self.stat_irq_line = line;
    }

    /// Event-driven PPU tick: jumps straight to mode/scanline boundaries instead of
    /// looping once per T-cycle.
    pub fn tick(
        &mut self,
        cycles: u32,
        mmu: &mut Mmu,
        video_buffer: &mut [u16],
        is_render_tick: bool,
        double_speed: bool,
    ) {
        let lcdc = mmu.io[0x40];
        if (lcdc & 0x80) == 0 {
            if !self.lcd_was_off && is_render_tick {
                video_buffer.fill(0x7FFF);
                self.frame_completed = true;
                self.lcd_was_off = true;
            }
            mmu.io[0x44] = 0;
            mmu.io[0x41] &= 0xFC;
            self.cycle_accumulator = 0;
            self.window_y_internal = 0;
            self.stat_irq_line = false;
            mmu.next_ppu_cycles = if double_speed { 912 } else { 456 };
            return;
        }
        self.lcd_was_off = false;

        let (m2_end, m3_end, line_len) = if double_speed {
            (160u32, 578u32, 912u32)
        } else {
            (80u32, 289u32, 456u32)
        };

        let mut remaining = cycles;
        while remaining > 0 {
            let ly = mmu.io[0x44];
            let next_boundary = if ly >= 144 {
                line_len
            } else if self.cycle_accumulator < m2_end {
                m2_end
            } else if self.cycle_accumulator < m3_end {
                m3_end
            } else {
                line_len
            };

            let dist = next_boundary.saturating_sub(self.cycle_accumulator).max(1);
            let step = dist.min(remaining);
            self.cycle_accumulator += step;
            remaining -= step;

            if self.cycle_accumulator < next_boundary {
                break;
            }

            if ly < 144 && self.cycle_accumulator == m2_end {
                // Entering Mode 3 (Pixel Transfer): render line & always advance window Y.
                let stat = (mmu.io[0x41] & 0xFC) | 0x03;
                mmu.io[0x41] = stat;
                self.update_stat_irq(mmu, stat);
                if is_render_tick {
                    self.render_scanline(ly, mmu, video_buffer);
                } else {
                    self.advance_window_counter(ly, mmu);
                }
            } else if ly < 144 && self.cycle_accumulator == m3_end {
                // Entering Mode 0 (H-Blank): step HDMA and raise edge-gated STAT IRQ.
                let stat = mmu.io[0x41] & 0xFC;
                mmu.io[0x41] = stat;
                mmu.hdma_step();
                self.update_stat_irq(mmu, stat);
            } else if self.cycle_accumulator >= line_len {
                self.cycle_accumulator = 0;
                let new_ly = if ly + 1 >= 154 { 0 } else { ly + 1 };
                mmu.io[0x44] = new_ly;

                let mut stat = mmu.io[0x41];
                if new_ly == mmu.io[0x45] {
                    stat |= 0x04;
                } else {
                    stat &= !0x04;
                }

                if new_ly == 144 {
                    stat = (stat & 0xFC) | 0x01;
                    mmu.io[0x0F] |= 0x01; // VBlank IRQ
                    self.window_y_internal = 0;
                    self.frame_completed = true;
                } else if new_ly > 144 {
                    stat = (stat & 0xFC) | 0x01;
                } else {
                    stat = (stat & 0xFC) | 0x02; // Mode 2 (OAM Search)
                }
                mmu.io[0x41] = stat;
                self.update_stat_irq(mmu, stat);
            }
        }

        let ly = mmu.io[0x44];
        let next = if ly >= 144 {
            line_len
        } else if self.cycle_accumulator < m2_end {
            m2_end
        } else if self.cycle_accumulator < m3_end {
            m3_end
        } else {
            line_len
        };
        mmu.next_ppu_cycles = next.saturating_sub(self.cycle_accumulator).max(1);
    }

    /// Advance `window_y_internal` independently of frame-skip so skipped frames never
    /// desynchronize window position on the next rendered frame.
    #[inline]
    fn advance_window_counter(&mut self, ly: u8, mmu: &Mmu) {
        let lcdc = mmu.io[0x40];
        if (lcdc & 0x20) != 0 && ly >= mmu.io[0x4A] && mmu.io[0x4B] <= 166 {
            if !mmu.is_dmg || (lcdc & 0x01) != 0 {
                self.window_y_internal = self.window_y_internal.wrapping_add(1);
            }
        }
    }

    /// Fetch the two bitplane bytes and attributes for one 8-pixel BG/Window tile row.
    #[inline]
    fn fetch_tile_row(mmu: &Mmu, lcdc: u8, map_base: usize, tile_col: usize, tile_row: usize, row_y: usize) -> (u8, u8, u8) {
        let map_off = map_base + (tile_row & 31) * 32 + (tile_col & 31);
        let tile_index = mmu.vram[map_off];
        let attr = if mmu.is_dmg { 0 } else { mmu.vram[0x2000 + map_off] };
        let bank_off = ((attr >> 3) & 1) as usize * 0x2000;
        let py = if (attr & 0x40) != 0 { 7 - (row_y & 7) } else { row_y & 7 };
        let addr = if (lcdc & 0x10) != 0 {
            tile_index as usize * 16 + py * 2
        } else {
            (0x1000isize + (tile_index as i8 as isize) * 16 + (py as isize) * 2) as usize
        };
        (mmu.vram[bank_off + addr], mmu.vram[bank_off + addr + 1], attr)
    }

    #[inline]
    fn resolve_bg_pixel(mmu: &Mmu, attr: u8, color_idx: u8) -> u16 {
        if mmu.is_dmg {
            dmg_color(mmu.io[0x47], color_idx)
        } else {
            let off = ((attr & 0x07) as usize) * 8 + (color_idx as usize) * 2;
            palette_color(mmu.bg_palette_ram[off], mmu.bg_palette_ram[off + 1])
        }
    }

    /// Draw a horizontal span of BG or Window pixels fetching VRAM once per 8-pixel tile.
    #[allow(clippy::too_many_arguments)]
    fn draw_tile_span(
        mmu: &Mmu,
        lcdc: u8,
        map_base: usize,
        start_x: usize,
        scroll_x: usize,
        map_y: usize,
        line: &mut [u16],
        bg_indices: &mut [u8; 160],
        bg_prio: &mut [bool; 160],
    ) {
        let tile_row = (map_y >> 3) & 31;
        let row_y = map_y & 7;
        let mut x = start_x;
        while x < 160 {
            let mx = (x + scroll_x) & 0xFF;
            let (b0, b1, attr) = Self::fetch_tile_row(mmu, lcdc, map_base, mx >> 3, tile_row, row_y);
            let hflip = (attr & 0x20) != 0;
            let prio = (attr & 0x80) != 0;
            let start_px = mx & 7;
            let run = (8 - start_px).min(160 - x);
            for i in 0..run {
                let pcol = if hflip { start_px + i } else { 7 - (start_px + i) };
                let color_idx = ((b0 >> pcol) & 1) | (((b1 >> pcol) & 1) << 1);
                let sx = x + i;
                bg_indices[sx] = color_idx;
                bg_prio[sx] = prio;
                line[sx] = Self::resolve_bg_pixel(mmu, attr, color_idx);
            }
            x += run;
        }
    }

    fn render_scanline(&mut self, ly: u8, mmu: &Mmu, video_buffer: &mut [u16]) {
        let line = &mut video_buffer[ly as usize * 160..ly as usize * 160 + 160];
        let lcdc = mmu.io[0x40];
        let bg_win_enable = (lcdc & 0x01) != 0;

        let mut bg_indices = [0u8; 160];
        let mut bg_prio = [false; 160];

        if mmu.is_dmg && !bg_win_enable {
            line.fill(DMG_SHADES[0]);
        } else {
            let scy = mmu.io[0x42] as usize;
            let scx = mmu.io[0x43] as usize;
            let bg_map = if (lcdc & 0x08) != 0 { 0x1C00 } else { 0x1800 };
            Self::draw_tile_span(
                mmu,
                lcdc,
                bg_map,
                0,
                scx,
                (ly as usize + scy) & 0xFF,
                line,
                &mut bg_indices,
                &mut bg_prio,
            );

            let wy = mmu.io[0x4A];
            let wx = mmu.io[0x4B];
            if (lcdc & 0x20) != 0 && ly >= wy && wx <= 166 {
                let win_map = if (lcdc & 0x40) != 0 { 0x1C00 } else { 0x1800 };
                let start_x = wx.saturating_sub(7) as usize;
                let scroll_x = if wx < 7 { (7 - wx) as usize } else { (256 - start_x) & 0xFF };
                Self::draw_tile_span(
                    mmu,
                    lcdc,
                    win_map,
                    start_x,
                    scroll_x,
                    self.window_y_internal as usize,
                    line,
                    &mut bg_indices,
                    &mut bg_prio,
                );
                self.window_y_internal = self.window_y_internal.wrapping_add(1);
            }
        }

        if (lcdc & 0x02) != 0 {
            self.render_sprites(ly, lcdc, bg_win_enable, mmu, &bg_indices, &bg_prio, line);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_sprites(
        &self,
        ly: u8,
        lcdc: u8,
        bg_win_enable: bool,
        mmu: &Mmu,
        bg_indices: &[u8; 160],
        bg_prio: &[bool; 160],
        line: &mut [u16],
    ) {
        let sprite_h = if (lcdc & 0x04) != 0 { 16u16 } else { 8u16 };
        let row = ly as u16 + 16;
        let mut active = [(0u8, 0u8, 0u8, 0u8, 0u8); 10];
        let mut count = 0usize;
        for i in 0..40usize {
            let off = i * 4;
            let sy = mmu.oam[off];
            if row >= sy as u16 && row < sy as u16 + sprite_h {
                active[count] = (sy, mmu.oam[off + 1], mmu.oam[off + 2], mmu.oam[off + 3], i as u8);
                count += 1;
                if count == 10 {
                    break;
                }
            }
        }
        let slice = &mut active[..count];
        if mmu.is_dmg {
            // DMG priority: lower X wins, ties broken by lower OAM index.
            // Sort descending so later writes overwrite with higher-priority sprites.
            slice.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.4.cmp(&a.4)));
        } else {
            // CGB priority: lower OAM index wins.
            slice.reverse();
        }

        for &(sy, sx, mut tile_idx, attr, _) in slice.iter() {
            if sx == 0 || sx >= 168 {
                continue;
            }
            let hflip = (attr & 0x20) != 0;
            let vflip = (attr & 0x40) != 0;
            let behind_bg = (attr & 0x80) != 0;
            let mut ty = row - sy as u16;
            if vflip {
                ty = (sprite_h - 1) - ty;
            }
            if sprite_h == 16 {
                tile_idx &= 0xFE;
            }
            let bank_off = if mmu.is_dmg { 0 } else { ((attr >> 3) & 1) as usize * 0x2000 };
            let addr = bank_off + tile_idx as usize * 16 + ty as usize * 2;
            let b0 = mmu.vram[addr];
            let b1 = mmu.vram[addr + 1];
            let start = sx as i32 - 8;
            let px_begin = (-start).max(0) as usize;
            let px_end = (160 - start).min(8) as usize;
            for px in px_begin..px_end {
                let pcol = if hflip { px } else { 7 - px };
                let color_idx = ((b0 >> pcol) & 1) | (((b1 >> pcol) & 1) << 1);
                if color_idx == 0 {
                    continue;
                }
                let tx = (start + px as i32) as usize;
                if bg_win_enable && bg_indices[tx] != 0 && (bg_prio[tx] || behind_bg) {
                    continue;
                }
                line[tx] = if mmu.is_dmg {
                    let pal = if (attr & 0x10) != 0 { mmu.io[0x49] } else { mmu.io[0x48] };
                    dmg_color(pal, color_idx)
                } else {
                    let off = ((attr & 0x07) as usize) * 8 + (color_idx as usize) * 2;
                    palette_color(mmu.obj_palette_ram[off], mmu.obj_palette_ram[off + 1])
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_counter_advances_during_frameskip() {
        let mut mmu = Mmu::new(vec![0u8; 0x8000], None);
        mmu.io[0x40] = 0xE1; // LCD on, win on, BG on
        mmu.io[0x44] = 0;
        mmu.io[0x4A] = 0; // WY=0
        mmu.io[0x4B] = 7; // WX=7
        let mut ppu = Ppu::new();
        let mut buf = vec![0u16; 160 * 144];
        ppu.tick(456 * 10, &mut mmu, &mut buf, false, false);
        assert_eq!(ppu.window_y_internal, 10);
    }

    #[test]
    fn stat_irq_is_edge_triggered() {
        let mut mmu = Mmu::new(vec![0u8; 0x8000], None);
        mmu.io[0x40] = 0x91;
        mmu.io[0x44] = 0;
        mmu.io[0x45] = 0;
        mmu.io[0x41] = 0x48; // LYC + Mode 0 enabled
        mmu.io[0x0F] = 0xE0;
        let mut ppu = Ppu::new();
        let mut buf = vec![0u16; 160 * 144];
        // LY=0 hits LYC and enters Mode 0 in one line; only one rising edge fires until line clears.
        ppu.tick(300, &mut mmu, &mut buf, false, false);
        assert_eq!(mmu.io[0x0F] & 0x02, 0x02);
        mmu.io[0x0F] = 0xE0;
        ppu.tick(100, &mut mmu, &mut buf, false, false);
        assert_eq!(mmu.io[0x0F] & 0x02, 0x00, "staying in mode 0 must not re-fire STAT");
    }

    #[test]
    fn dmg_renders_with_bgp_palette() {
        let mut rom = vec![0u8; 0x8000];
        rom[0x0143] = 0x00; // DMG-only
        let mut mmu = Mmu::new(rom, None);
        assert!(mmu.is_dmg);
        mmu.io[0x40] = 0x91; // LCD on, BG on, unsigned tile data
        mmu.io[0x47] = 0xE4; // 0->0, 1->1, 2->2, 3->3
        mmu.vram[0] = 0xFF; // tile 0 row 0 = color index 3
        mmu.vram[1] = 0xFF;
        let mut ppu = Ppu::new();
        let mut buf = vec![0u16; 160 * 144];
        ppu.render_scanline(0, &mmu, &mut buf);
        assert_eq!(buf[0], DMG_SHADES[3]);
    }
}
