use crate::ffi::ButtonState;
use crate::gbc::apu::Apu;
use crate::gbc::mbc3::Mbc3;

pub struct Mmu {
    pub mbc: Mbc3,
    pub vram: Vec<u8>,   // 16KB VRAM (2 banks of 8KB)
    pub wram: Vec<u8>,   // 32KB WRAM (8 banks of 4KB)
    pub oam: [u8; 160],  // 160 bytes Object Attribute Memory
    pub io: [u8; 128],   // 128 bytes I/O registers
    pub hram: [u8; 127], // 127 bytes HRAM
    pub ie: u8,          // Interrupt Enable register
    pub buttons: ButtonState,

    pub apu: Apu,

    // GBC Color Palette memory
    pub bg_palette_ram: [u8; 64],
    pub obj_palette_ram: [u8; 64],
    pub bcps: u8,
    pub ocps: u8,

    // H-Blank DMA (HDMA, FF51-FF55)
    pub hdma_active: bool,
    pub hdma_src: u16,
    pub hdma_dst: u16,
    pub hdma_blocks: u8,

    /// True for DMG-only cartridges (header `0x0143` bit 7 clear).
    pub is_dmg: bool,
    /// Signals `Cpu::update_timers` that software wrote `0xFF04` (DIV).
    pub div_reset_pending: bool,
    /// Previous TAC value when software wrote `0xFF07` (falling-edge glitch check).
    pub pending_tac_change: Option<u8>,
    /// Internal serial transfer state (`FF02` bit 7 + bit 0).
    pub serial_active: bool,
    pub serial_cycles: u32,
    /// CPU stall cycles accrued by GDMA/HDMA transfers.
    pub dma_stall_cycles: u32,
    /// Cached distance to the next PPU boundary for HALT fast-jumping.
    pub next_ppu_cycles: u32,
    /// Previous low nibble of JOYP for falling-edge joypad IRQ detection.
    pub prev_joyp_nibble: u8,
}

impl Mmu {
    pub fn new(rom: Vec<u8>, initial_ram: Option<Vec<u8>>) -> Self {
        let is_dmg = rom.len() >= 0x144 && (rom[0x0143] & 0x80) == 0;
        let mbc = Mbc3::new(rom, initial_ram);
        let mut io = [0u8; 128];
        io[0x00] = 0xFF; // Joypad
        io[0x0F] = 0xE1; // IF
        io[0x26] = 0xF1; // NR52
        io[0x40] = 0x91; // LCDC
        io[0x41] = 0x85; // STAT
        io[0x44] = 0x90; // LY
        io[0x47] = 0xFC; // BGP default DMG palette

        Self {
            mbc,
            vram: vec![0u8; 16 * 1024],
            wram: vec![0u8; 32 * 1024],
            oam: [0u8; 160],
            io,
            hram: [0u8; 127],
            ie: 0,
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
            apu: Apu::new(),
            bg_palette_ram: [0xFF; 64],
            obj_palette_ram: [0xFF; 64],
            bcps: 0,
            ocps: 0,
            hdma_active: false,
            hdma_src: 0,
            hdma_dst: 0,
            hdma_blocks: 0,
            is_dmg,
            div_reset_pending: false,
            pending_tac_change: None,
            serial_active: false,
            serial_cycles: 0,
            dma_stall_cycles: 0,
            next_ppu_cycles: 80,
            prev_joyp_nibble: 0x0F,
        }
    }

    #[inline]
    pub fn read_io(&self, offset: u8) -> u8 {
        self.io[offset as usize]
    }

    #[inline]
    pub fn write_io(&mut self, offset: u8, value: u8) {
        self.io[offset as usize] = value;
    }

    /// Compute the active-low JOYP nibble for the current select bits.
    #[inline]
    pub fn joyp_nibble(&self, joyp: u8) -> u8 {
        let mut nibble = 0x0F;
        if (joyp & 0x20) == 0 {
            nibble &= !(self.buttons.a as u8
                | ((self.buttons.b as u8) << 1)
                | ((self.buttons.select as u8) << 2)
                | ((self.buttons.start as u8) << 3));
        }
        if (joyp & 0x10) == 0 {
            nibble &= !(self.buttons.right as u8
                | ((self.buttons.left as u8) << 1)
                | ((self.buttons.up as u8) << 2)
                | ((self.buttons.down as u8) << 3));
        }
        nibble
    }

    /// Raise IF bit 4 when any selected joypad line transitions high -> low.
    #[inline]
    pub fn poll_joypad_irq(&mut self) {
        let nibble = self.joyp_nibble(self.io[0x00]);
        if (self.prev_joyp_nibble & !nibble) != 0 {
            self.io[0x0F] |= 0x10;
        }
        self.prev_joyp_nibble = nibble;
    }

    #[inline]
    fn vram_bank(&self) -> usize {
        if self.is_dmg { 0 } else { (self.io[0x4F] & 0x01) as usize }
    }

    #[inline]
    fn wram_bank(&self) -> usize {
        if self.is_dmg {
            1
        } else {
            (self.io[0x70] & 0x07).max(1) as usize
        }
    }

    /// Copy `len` bytes from `src` into VRAM at `dst` (stopping cleanly at `0xA000`).
    fn dma_copy_to_vram(&mut self, src: u16, dst: u16, len: usize) {
        let vram_off = (dst as usize).saturating_sub(0x8000);
        if vram_off >= 0x2000 {
            return;
        }
        let copy_len = len.min(0x2000 - vram_off);
        let base = self.vram_bank() * 0x2000 + vram_off;
        let wram_bank = self.wram_bank();
        let src_slice = match src {
            0x0000..=0x7FFF => self.mbc.rom_slice(src, copy_len),
            0xC000..=0xCFFF => {
                let off = src as usize - 0xC000;
                if off + copy_len <= 0x1000 { self.wram.get(off..off + copy_len) } else { None }
            }
            0xD000..=0xDFFF => {
                let off = src as usize - 0xD000;
                let wb = wram_bank * 0x1000;
                if off + copy_len <= 0x1000 { self.wram.get(wb + off..wb + off + copy_len) } else { None }
            }
            _ => None,
        };
        if let Some(s) = src_slice {
            self.vram[base..base + copy_len].copy_from_slice(s);
            return;
        }
        for i in 0..copy_len {
            let b = self.read_byte(src.wrapping_add(i as u16));
            self.vram[base + i] = b;
        }
    }

    #[inline]
    pub fn read_byte(&self, address: u16) -> u8 {
        match address {
            0x0000..=0x7FFF => self.mbc.read_rom(address),
            0x8000..=0x9FFF => self.vram[self.vram_bank() * 0x2000 + (address as usize - 0x8000)],
            0xA000..=0xBFFF => self.mbc.read_ram_or_rtc(address),
            0xC000..=0xCFFF => self.wram[address as usize - 0xC000],
            0xD000..=0xDFFF => self.wram[self.wram_bank() * 0x1000 + (address as usize - 0xD000)],
            0xE000..=0xFDFF => self.read_byte(address - 0x2000),
            0xFE00..=0xFE9F => self.oam[address as usize - 0xFE00],
            0xFEA0..=0xFEFF => 0xFF,
            0xFF00..=0xFF7F => {
                let offset = (address - 0xFF00) as usize;
                match offset {
                    0x00 => ((self.io[0] | 0xC0) & 0xF0) | self.joyp_nibble(self.io[0]),
                    0x0F => self.io[0x0F] | 0xE0,
                    0x4D => if self.is_dmg { 0xFF } else { self.io[0x4D] | 0x7E },
                    0x68 => self.bcps,
                    0x69 => self.bg_palette_ram[(self.bcps & 0x3F) as usize],
                    0x6A => self.ocps,
                    0x6B => self.obj_palette_ram[(self.ocps & 0x3F) as usize],
                    _ => self.io[offset],
                }
            }
            0xFF80..=0xFFFE => self.hram[address as usize - 0xFF80],
            0xFFFF => self.ie,
        }
    }

    pub fn write_byte(&mut self, address: u16, value: u8) {
        match address {
            0x0000..=0x7FFF => self.mbc.write_rom(address, value),
            0x8000..=0x9FFF => {
                let idx = self.vram_bank() * 0x2000 + (address as usize - 0x8000);
                self.vram[idx] = value;
            }
            0xA000..=0xBFFF => self.mbc.write_ram_or_rtc(address, value),
            0xC000..=0xCFFF => self.wram[address as usize - 0xC000] = value,
            0xD000..=0xDFFF => {
                let idx = self.wram_bank() * 0x1000 + (address as usize - 0xD000);
                self.wram[idx] = value;
            }
            0xE000..=0xFDFF => self.write_byte(address - 0x2000, value),
            0xFE00..=0xFE9F => self.oam[address as usize - 0xFE00] = value,
            0xFEA0..=0xFEFF => {}
            0xFF00..=0xFF7F => {
                let offset = (address - 0xFF00) as usize;
                match offset {
                    0x02 => {
                        self.io[0x02] = value;
                        // Internal-clock serial transfer completes in 8 * 512 = 4096 T-cycles.
                        if (value & 0x81) == 0x81 {
                            self.serial_active = true;
                            self.serial_cycles = 4096;
                        }
                    }
                    0x04 => {
                        self.io[0x04] = 0;
                        self.div_reset_pending = true;
                    }
                    0x07 => {
                        let old = self.io[0x07];
                        self.io[0x07] = value & 0x07;
                        if old != self.io[0x07] {
                            self.pending_tac_change = Some(old);
                        }
                    }
                    0x0F => self.io[0x0F] = (value & 0x1F) | 0xE0,
                    0x10..=0x25 | 0x30..=0x3F => {
                        if (self.io[0x26] & 0x80) != 0 || (0x30..=0x3F).contains(&offset) {
                            self.apu.write_register(offset as u8, value, &mut self.io);
                            self.io[offset] = value;
                        }
                    }
                    0x26 => {
                        let was_on = (self.io[0x26] & 0x80) != 0;
                        let now_on = (value & 0x80) != 0;
                        if was_on && !now_on {
                            crate::psg::power_off_channels(
                                &mut self.apu.ch1,
                                &mut self.apu.ch2,
                                &mut self.apu.ch3,
                                &mut self.apu.ch4,
                            );
                            self.io[0x10..=0x25].fill(0);
                            self.io[0x26] = 0x70;
                        } else {
                            self.io[0x26] = (value & 0x80) | (self.io[0x26] & 0x0F) | 0x70;
                        }
                    }
                    0x46 => {
                        let src = (value as u16) << 8;
                        let wram_bank = self.wram_bank();
                        let src_slice = match src {
                            0x0000..=0x7FFF => self.mbc.rom_slice(src, 160),
                            0xC000..=0xCFFF => {
                                let off = src as usize - 0xC000;
                                if off + 160 <= 0x1000 { self.wram.get(off..off + 160) } else { None }
                            }
                            0xD000..=0xDFFF => {
                                let off = src as usize - 0xD000;
                                let wb = wram_bank * 0x1000;
                                if off + 160 <= 0x1000 { self.wram.get(wb + off..wb + off + 160) } else { None }
                            }
                            _ => None,
                        };
                        if let Some(s) = src_slice {
                            self.oam.copy_from_slice(s);
                        } else {
                            for i in 0..160u16 {
                                let b = self.read_byte(src.wrapping_add(i));
                                self.oam[i as usize] = b;
                            }
                        }
                        self.io[0x46] = value;
                    }
                    0x4D => {
                        if !self.is_dmg {
                            self.io[0x4D] = (self.io[0x4D] & 0x80) | (value & 0x01);
                        }
                    }
                    0x55 => {
                        if self.is_dmg {
                            self.io[0x55] = value;
                            return;
                        }
                        let src = ((self.io[0x51] as u16) << 8) | (self.io[0x52] & 0xF0) as u16;
                        let dst = 0x8000
                            | (((self.io[0x53] & 0x1F) as u16) << 8)
                            | (self.io[0x54] & 0xF0) as u16;
                        if (value & 0x80) == 0 {
                            if self.hdma_active {
                                self.hdma_active = false;
                                self.io[0x55] = self.hdma_blocks.wrapping_sub(1) | 0x80;
                            } else {
                                let blocks = (value & 0x7F) as usize + 1;
                                self.dma_copy_to_vram(src, dst, blocks * 16);
                                self.dma_stall_cycles =
                                    self.dma_stall_cycles.saturating_add(blocks as u32 * 32);
                                self.io[0x55] = 0xFF;
                            }
                        } else {
                            self.hdma_src = src;
                            self.hdma_dst = dst;
                            self.hdma_blocks = (value & 0x7F) + 1;
                            self.hdma_active = true;
                            self.io[0x55] = value & 0x7F;
                            // CGB transfers one 16-byte block immediately if LCD is off.
                            if (self.io[0x40] & 0x80) == 0 {
                                self.hdma_step();
                            }
                        }
                    }
                    0x68 => self.bcps = value,
                    0x69 => {
                        self.bg_palette_ram[(self.bcps & 0x3F) as usize] = value;
                        if (self.bcps & 0x80) != 0 {
                            self.bcps = 0x80 | ((self.bcps + 1) & 0x3F);
                        }
                    }
                    0x6A => self.ocps = value,
                    0x6B => {
                        self.obj_palette_ram[(self.ocps & 0x3F) as usize] = value;
                        if (self.ocps & 0x80) != 0 {
                            self.ocps = 0x80 | ((self.ocps + 1) & 0x3F);
                        }
                    }
                    _ => self.io[offset] = value,
                }
            }
            0xFF80..=0xFFFE => self.hram[address as usize - 0xFF80] = value,
            0xFFFF => self.ie = value,
        }
    }

    /// Transfer one 16-byte HDMA block (once per visible H-Blank, or immediately on LCD-off start).
    pub fn hdma_step(&mut self) {
        if !self.hdma_active {
            return;
        }
        self.dma_copy_to_vram(self.hdma_src, self.hdma_dst, 16);
        self.dma_stall_cycles = self.dma_stall_cycles.saturating_add(32);
        self.hdma_src = self.hdma_src.wrapping_add(16);
        self.hdma_dst = self.hdma_dst.wrapping_add(16);
        self.hdma_blocks = self.hdma_blocks.saturating_sub(1);
        if self.hdma_blocks == 0 || self.hdma_dst >= 0xA000 {
            self.hdma_active = false;
            self.io[0x55] = 0xFF;
        } else {
            self.io[0x55] = self.hdma_blocks - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdma_streams_blocks_per_hblank() {
        let mut rom = vec![0u8; 0x8000];
        rom[0x0143] = 0x80; // CGB-compatible cartridge
        let mut mmu = Mmu::new(rom, None);
        for i in 0..32u16 {
            mmu.write_byte(0xC000 + i, (i + 1) as u8);
        }
        mmu.write_byte(0xFF51, 0xC0);
        mmu.write_byte(0xFF52, 0x00);
        mmu.write_byte(0xFF53, 0x00);
        mmu.write_byte(0xFF54, 0x00);
        mmu.write_byte(0xFF55, 0x81);
        assert!(mmu.hdma_active);
        assert_eq!(mmu.read_byte(0xFF55), 0x01);

        mmu.hdma_step();
        assert!(mmu.hdma_active);
        assert_eq!(mmu.read_byte(0xFF55), 0x00);

        mmu.hdma_step();
        assert!(!mmu.hdma_active);
        assert_eq!(mmu.read_byte(0xFF55), 0xFF);
        for i in 0..32usize {
            assert_eq!(mmu.vram[i], (i + 1) as u8);
        }
        mmu.hdma_step();
        assert_eq!(mmu.read_byte(0xFF55), 0xFF);
    }

    #[test]
    fn div_write_sets_reset_flag_and_nr52_power_off_clears_regs() {
        let mut mmu = Mmu::new(vec![0u8; 0x8000], None);
        mmu.io[0x04] = 0x55;
        mmu.write_byte(0xFF04, 0x99);
        assert_eq!(mmu.io[0x04], 0);
        assert!(mmu.div_reset_pending);

        mmu.write_byte(0xFF26, 0x80);
        mmu.write_byte(0xFF12, 0xF0);
        mmu.write_byte(0xFF14, 0x87);
        mmu.write_byte(0xFF26, 0x00);
        assert_eq!(mmu.io[0x12], 0);
        assert!(!mmu.apu.ch1.enabled);
    }
}
