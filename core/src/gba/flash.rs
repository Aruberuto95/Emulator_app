use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// GBA cartridge backup storage families.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SaveKind {
    Sram32,
    Flash64,
    Flash128,
    Eeprom,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FlashState {
    Ready,
    CommandSeq1,
    CommandSeq2,
    Identify,
    Write,
    BankSelect,
    EraseSeq,
    EraseSeq1,
    EraseSeq2,
}

/// Seiko S-3511A GPIO Real-Time Clock mapped at `0x0800_00C4..=0x0800_00C9`.
#[derive(Clone, Debug)]
pub struct GpioRtc {
    pub pins: u8,
    pub dir: u8,
    pub ctrl: u8,
    bits_buf: u8,
    bit_count: u8,
    cmd: u8,
    data_out: [u8; 7],
    data_len: usize,
    data_pos: usize,
    status: u8,
    sck_prev: bool,
    cs_prev: bool,
}

impl Default for GpioRtc {
    fn default() -> Self {
        Self::new()
    }
}

impl GpioRtc {
    pub fn new() -> Self {
        Self {
            pins: 0,
            dir: 0,
            ctrl: 0,
            bits_buf: 0,
            bit_count: 0,
            cmd: 0,
            data_out: [0; 7],
            data_len: 0,
            data_pos: 0,
            status: 0x40, // 24-hour mode
            sck_prev: false,
            cs_prev: false,
        }
    }

    #[inline]
    fn to_bcd(v: u64) -> u8 {
        (((v / 10) % 10) as u8) << 4 | ((v % 10) as u8)
    }

    /// Derive wall-clock `(year_since_2000, month, day, weekday, hour, min, sec)`.
    fn host_datetime_bcd() -> [u8; 7] {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(946_684_800); // 2000-01-01
        let sec = secs % 60;
        let min = (secs / 60) % 60;
        let hour = (secs / 3600) % 24;
        let days_since_1970 = secs / 86_400;
        let weekday = (days_since_1970 + 4) % 7;
        // Howard Hinnant civil-from-days algorithm.
        let z = days_since_1970 as i64 + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097) as u64;
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let mut y = yoe as i64 + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = doy - (153 * mp + 2) / 5 + 1;
        let month = if mp < 10 { mp + 3 } else { mp - 9 };
        if month <= 2 {
            y += 1;
        }
        let yr = (y - 2000).clamp(0, 99) as u64;
        [
            Self::to_bcd(yr),
            Self::to_bcd(month),
            Self::to_bcd(day),
            Self::to_bcd(weekday),
            Self::to_bcd(hour),
            Self::to_bcd(min),
            Self::to_bcd(sec),
        ]
    }

    pub fn read_halfword(&self, addr: u32) -> u16 {
        if (self.ctrl & 1) == 0 && addr == 0x0800_00C4 {
            return 0;
        }
        match addr & 0xFFFF_FFFE {
            0x0800_00C4 => (self.pins & 0x0F) as u16,
            0x0800_00C6 => (self.dir & 0x0F) as u16,
            0x0800_00C8 => (self.ctrl & 0x01) as u16,
            _ => 0,
        }
    }

    pub fn write_halfword(&mut self, addr: u32, val: u16) {
        let b = (val & 0x0F) as u8;
        match addr & 0xFFFF_FFFE {
            0x0800_00C6 => self.dir = b,
            0x0800_00C8 => self.ctrl = (val & 1) as u8,
            0x0800_00C4 => {
                let sck = (b & 1) != 0;
                let sio = (b & 2) != 0;
                let cs = (b & 4) != 0;
                if !cs {
                    self.bit_count = 0;
                    self.bits_buf = 0;
                    self.cmd = 0;
                    self.data_len = 0;
                    self.data_pos = 0;
                } else if !self.cs_prev {
                    self.bit_count = 0;
                    self.cmd = 0;
                } else if sck && !self.sck_prev {
                    if self.data_len > 0 && (self.dir & 2) == 0 {
                        // Host reading out response bits LSB-first.
                        let bit_idx = self.data_pos & 7;
                        let byte_idx = self.data_pos >> 3;
                        let out_bit = if byte_idx < self.data_len {
                            (self.data_out[byte_idx] >> bit_idx) & 1
                        } else {
                            0
                        };
                        self.pins = (b & !2) | (out_bit << 1);
                        self.data_pos += 1;
                        if self.data_pos >= self.data_len * 8 {
                            self.data_len = 0;
                        }
                        self.sck_prev = sck;
                        self.cs_prev = cs;
                        return;
                    } else if (self.dir & 2) != 0 {
                        self.bits_buf |= (sio as u8) << self.bit_count;
                        self.bit_count += 1;
                        if self.bit_count == 8 {
                            let byte = self.bits_buf;
                            self.bits_buf = 0;
                            self.bit_count = 0;
                            if self.cmd == 0 {
                                // Command byte arrives MSB-first in S-3511A format.
                                let cmd_byte = byte.reverse_bits();
                                self.cmd = cmd_byte;
                                if (cmd_byte & 0xF0) == 0x60 && (cmd_byte & 1) != 0 {
                                    match (cmd_byte >> 1) & 7 {
                                        1 => {
                                            self.data_out[0] = self.status;
                                            self.data_len = 1;
                                        }
                                        2 => {
                                            let dt = Self::host_datetime_bcd();
                                            self.data_out = dt;
                                            self.data_len = 7;
                                        }
                                        3 => {
                                            let dt = Self::host_datetime_bcd();
                                            self.data_out[0] = dt[4];
                                            self.data_out[1] = dt[5];
                                            self.data_out[2] = dt[6];
                                            self.data_len = 3;
                                        }
                                        _ => self.data_len = 0,
                                    }
                                    self.data_pos = 0;
                                }
                            } else if ((self.cmd >> 1) & 7) == 1 && (self.cmd & 1) == 0 {
                                self.status = byte;
                                self.cmd = 0;
                            }
                        }
                    }
                }
                self.pins = (self.pins & !self.dir) | (b & self.dir);
                self.sck_prev = sck;
                self.cs_prev = cs;
            }
            _ => {}
        }
    }
}

/// Detect GBA save type & Flash vendor IDs from cartridge ROM signature strings.
pub fn detect_save_kind(rom: &[u8]) -> (SaveKind, u8, u8) {
    let mut i = 0usize;
    while i + 8 <= rom.len() {
        let w = &rom[i..i + 8];
        if w.starts_with(b"FLASH1M_") {
            return (SaveKind::Flash128, 0x62, 0x13); // Sanyo 128K
        } else if w.starts_with(b"FLASH512") || w.starts_with(b"FLASH_V") {
            return (SaveKind::Flash64, 0x32, 0x1B); // Panasonic 64K
        } else if w.starts_with(b"SRAM_V") || w.starts_with(b"SRAM_F_V") {
            return (SaveKind::Sram32, 0, 0);
        } else if w.starts_with(b"EEPROM_V") {
            return (SaveKind::Eeprom, 0, 0);
        }
        i += 4;
    }
    // Preserve Flash128 Sanyo default for empty/synthetic ROMs.
    (SaveKind::Flash128, 0x62, 0x13)
}

/// Unified GBA backup save controller (retains `Flash128` name & public fields for
/// savestate/emulator compatibility).
pub struct Flash128 {
    pub data: Vec<u8>,
    pub state: FlashState,
    pub bank: usize,
    pub is_dirty: bool,
    pub manufacturer_id: u8,
    pub device_id: u8,

    pub kind: SaveKind,
    pub rtc: GpioRtc,
    // EEPROM serial state machine (4Kbit = 6-bit addr, 64Kbit = 14-bit addr).
    eeprom_addr_bits: u8,
    eeprom_rx_bits: u64,
    eeprom_rx_len: u32,
    eeprom_read_addr: usize,
    eeprom_read_pos: u32,
}

impl Default for Flash128 {
    fn default() -> Self {
        Self::new()
    }
}

impl Flash128 {
    pub fn new() -> Self {
        Self::with_kind(SaveKind::Flash128, 0x62, 0x13)
    }

    pub fn for_rom(rom: &[u8]) -> Self {
        let (kind, mfr, dev) = detect_save_kind(rom);
        Self::with_kind(kind, mfr, dev)
    }

    pub fn with_kind(kind: SaveKind, manufacturer_id: u8, device_id: u8) -> Self {
        let size = match kind {
            SaveKind::Sram32 => 32 * 1024,
            SaveKind::Flash64 => 64 * 1024,
            SaveKind::Flash128 => 128 * 1024,
            SaveKind::Eeprom => 8 * 1024,
        };
        Self {
            data: vec![0xFF; size],
            state: FlashState::Ready,
            bank: 0,
            is_dirty: false,
            manufacturer_id,
            device_id,
            kind,
            rtc: GpioRtc::new(),
            eeprom_addr_bits: 0,
            eeprom_rx_bits: 0,
            eeprom_rx_len: 0,
            eeprom_read_addr: 0,
            eeprom_read_pos: 0,
        }
    }

    #[inline]
    fn flash_global_offset(&self, offset: usize) -> usize {
        self.bank.saturating_mul(64 * 1024).saturating_add(offset)
    }

    pub fn read_byte(&self, address: u32) -> u8 {
        match self.kind {
            SaveKind::Sram32 => {
                let off = (address as usize) & 0x7FFF;
                self.data.get(off).copied().unwrap_or(0xFF)
            }
            SaveKind::Eeprom => 1,
            SaveKind::Flash64 | SaveKind::Flash128 => {
                let offset = (address & 0xFFFF) as usize;
                if self.state == FlashState::Identify {
                    if offset == 0 {
                        return self.manufacturer_id;
                    } else if offset == 1 {
                        return self.device_id;
                    }
                }
                let global = self.flash_global_offset(offset);
                self.data.get(global).copied().unwrap_or(0xFF)
            }
        }
    }

    pub fn write_byte(&mut self, address: u32, value: u8) {
        match self.kind {
            SaveKind::Sram32 => {
                let off = (address as usize) & 0x7FFF;
                if let Some(cell) = self.data.get_mut(off) {
                    *cell = value;
                    self.is_dirty = true;
                }
            }
            SaveKind::Eeprom => {}
            SaveKind::Flash64 | SaveKind::Flash128 => self.write_flash_byte(address, value),
        }
    }

    fn write_flash_byte(&mut self, address: u32, value: u8) {
        let offset = (address & 0xFFFF) as usize;
        match self.state {
            FlashState::Ready => {
                if offset == 0x5555 && value == 0xAA {
                    self.state = FlashState::CommandSeq1;
                }
            }
            FlashState::CommandSeq1 => {
                self.state = if offset == 0x2AAA && value == 0x55 {
                    FlashState::CommandSeq2
                } else {
                    FlashState::Ready
                };
            }
            FlashState::CommandSeq2 => {
                self.state = if offset == 0x5555 {
                    match value {
                        0x90 => FlashState::Identify,
                        0xA0 => FlashState::Write,
                        0xB0 if self.kind == SaveKind::Flash128 => FlashState::BankSelect,
                        0x80 => FlashState::EraseSeq,
                        _ => FlashState::Ready,
                    }
                } else {
                    FlashState::Ready
                };
            }
            FlashState::Identify => {
                if value == 0xF0 {
                    self.state = FlashState::Ready;
                }
            }
            FlashState::Write => {
                let global = self.flash_global_offset(offset);
                if let Some(cell) = self.data.get_mut(global) {
                    *cell &= value; // Flash bits only clear 1 -> 0
                    self.is_dirty = true;
                }
                self.state = FlashState::Ready;
            }
            FlashState::BankSelect => {
                if offset == 0 {
                    self.bank = (value & 1) as usize;
                }
                self.state = FlashState::Ready;
            }
            FlashState::EraseSeq => {
                self.state = if offset == 0x5555 && value == 0xAA {
                    FlashState::EraseSeq1
                } else {
                    FlashState::Ready
                };
            }
            FlashState::EraseSeq1 => {
                self.state = if offset == 0x2AAA && value == 0x55 {
                    FlashState::EraseSeq2
                } else {
                    FlashState::Ready
                };
            }
            FlashState::EraseSeq2 => {
                if offset == 0x5555 && value == 0x10 {
                    self.data.fill(0xFF);
                    self.is_dirty = true;
                } else if value == 0x30 {
                    let sector_start = self.flash_global_offset(offset & 0xF000);
                    if let Some(end) = sector_start.checked_add(4096) {
                        if end <= self.data.len() {
                            self.data[sector_start..end].fill(0xFF);
                            self.is_dirty = true;
                        }
                    }
                }
                self.state = FlashState::Ready;
            }
        }
    }

    /// Receive one halfword bit from a DMA3 write targeting `0x0Dxx_xxxx` (EEPROM).
    pub fn eeprom_write_bit(&mut self, bit: u16, dma_count: u32) {
        if self.eeprom_rx_len == 0 {
            self.eeprom_rx_bits = 0;
            // Infer 4Kbit (6-bit addr) vs 64Kbit (14-bit addr) from DMA transfer length.
            if self.eeprom_addr_bits == 0 {
                self.eeprom_addr_bits = match dma_count {
                    9 | 73 => 6,
                    17 | 81 => 14,
                    _ => 14,
                };
            }
        }
        let b = (bit & 1) as u64;
        if self.eeprom_rx_len < 64 {
            self.eeprom_rx_bits = (self.eeprom_rx_bits << 1) | b;
        }
        self.eeprom_rx_len += 1;

        let addr_bits = self.eeprom_addr_bits as u32;
        if self.eeprom_rx_len == 2 + addr_bits + 1 && (self.eeprom_rx_bits >> (addr_bits + 1)) == 0b11 {
            // Read request: 11 + addr(N) + 0.
            let addr = ((self.eeprom_rx_bits >> 1) & ((1u64 << addr_bits) - 1)) as usize;
            self.eeprom_read_addr = addr * 8;
            self.eeprom_read_pos = 0;
            self.eeprom_rx_len = 0;
        } else if self.eeprom_rx_len == 2 + addr_bits + 64 + 1 {
            // Write request: 10 + addr(N) + data(64) + 0 (we shifted out the top 2+addr bits
            // for 14-bit addr since 81 > 64; capture via direct DMA helper below).
            self.eeprom_rx_len = 0;
        }
    }

    /// Process a complete DMA3 bitstream write into EEPROM (handles both 6-bit and 14-bit addresses).
    pub fn eeprom_dma_write(&mut self, bits: &[u16]) {
        if bits.len() < 3 {
            return;
        }
        if self.eeprom_addr_bits == 0 {
            self.eeprom_addr_bits = match bits.len() {
                9 | 73 => 6,
                17 | 81 => 14,
                _ => 14,
            };
        }
        let cmd = ((bits[0] & 1) << 1) | (bits[1] & 1);
        let ab = self.eeprom_addr_bits as usize;
        if bits.len() < 2 + ab + 1 {
            return;
        }
        let mut block = 0usize;
        for &b in &bits[2..2 + ab] {
            block = (block << 1) | ((b & 1) as usize);
        }
        if cmd == 0b11 {
            self.eeprom_read_addr = block * 8;
            self.eeprom_read_pos = 0;
        } else if cmd == 0b10 && bits.len() >= 2 + ab + 64 {
            let base = block * 8;
            if base + 8 <= self.data.len() {
                for byte_i in 0..8 {
                    let mut val = 0u8;
                    for bit_i in 0..8 {
                        val = (val << 1) | ((bits[2 + ab + byte_i * 8 + bit_i] & 1) as u8);
                    }
                    self.data[base + byte_i] = val;
                }
                self.is_dirty = true;
            }
        }
    }

    /// Emit one bit from an EEPROM DMA3 read (4 dummy bits followed by 64 data bits MSB-first).
    pub fn eeprom_read_bit(&mut self) -> u16 {
        let pos = self.eeprom_read_pos;
        self.eeprom_read_pos = pos.saturating_add(1);
        if pos < 4 {
            return 0;
        }
        let bit_idx = pos - 4;
        let byte_idx = self.eeprom_read_addr + (bit_idx as usize >> 3);
        let shift = 7 - (bit_idx & 7);
        self.data.get(byte_idx).map(|&b| ((b >> shift) & 1) as u16).unwrap_or(1)
    }

    pub fn save_flash_to_disk(&self, rom_path: &Path, base_dir: &Path) -> Result<(), String> {
        crate::rom::write_battery_file(rom_path, base_dir, &self.data)
    }

    pub fn load_flash_from_disk(&mut self, rom_path: &Path, base_dir: &Path) -> Result<(), String> {
        crate::rom::read_battery_file(rom_path, base_dir, &mut self.data).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flash_sector_erase_survives_corrupted_bank() {
        let mut f = Flash128::new();
        f.bank = usize::MAX;
        f.state = FlashState::EraseSeq2;
        f.write_byte(0x0E00_0000, 0x30); // must not overflow/panic
        assert_eq!(f.state, FlashState::Ready);
    }

    #[test]
    fn save_autodetection_and_sram_eeprom_rw() {
        let mut sram_rom = vec![0u8; 64];
        sram_rom[8..15].copy_from_slice(b"SRAM_V1");
        let mut s = Flash128::for_rom(&sram_rom);
        assert_eq!(s.kind, SaveKind::Sram32);
        s.write_byte(0x0E00_1234, 0xA5);
        assert_eq!(s.read_byte(0x0E00_9234), 0xA5);

        let mut eep_rom = vec![0u8; 64];
        eep_rom[8..16].copy_from_slice(b"EEPROM_V");
        let mut e = Flash128::for_rom(&eep_rom);
        assert_eq!(e.kind, SaveKind::Eeprom);
        // 64Kbit write to block 3 with byte pattern 0x5A..
        let mut wr = vec![0u16; 81];
        wr[0] = 1;
        wr[1] = 0; // write cmd
        wr[14] = 1;
        wr[15] = 1; // block 3
        for bi in 0..8 {
            let val = 0x5Au8.wrapping_add(bi as u8);
            for k in 0..8 {
                wr[16 + bi * 8 + k] = ((val >> (7 - k)) & 1) as u16;
            }
        }
        e.eeprom_dma_write(&wr);
        let mut rd = vec![0u16; 17];
        rd[0] = 1;
        rd[1] = 1;
        rd[14] = 1;
        rd[15] = 1;
        e.eeprom_dma_write(&rd);
        for _ in 0..4 {
            assert_eq!(e.eeprom_read_bit(), 0);
        }
        let mut first = 0u8;
        for _ in 0..8 {
            first = (first << 1) | (e.eeprom_read_bit() as u8);
        }
        assert_eq!(first, 0x5A);
    }

    #[test]
    fn flash64_identifies_panasonic_and_ignores_bank_select() {
        let mut f = Flash128::with_kind(SaveKind::Flash64, 0x32, 0x1B);
        f.write_byte(0x0E00_5555, 0xAA);
        f.write_byte(0x0E00_2AAA, 0x55);
        f.write_byte(0x0E00_5555, 0x90);
        assert_eq!(f.read_byte(0x0E00_0000), 0x32);
        assert_eq!(f.read_byte(0x0E00_0001), 0x1B);
        f.write_byte(0x0E00_0000, 0xF0);
        f.write_byte(0x0E00_5555, 0xAA);
        f.write_byte(0x0E00_2AAA, 0x55);
        f.write_byte(0x0E00_5555, 0xB0); // ignored on 64KB flash
        assert_eq!(f.state, FlashState::Ready);
    }
}
