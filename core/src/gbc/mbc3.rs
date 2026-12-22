use std::path::Path;
use std::time::SystemTime;

/// Cartridge mapper families supported by the Game Boy / GBC core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapperKind {
    RomOnly,
    Mbc1,
    Mbc2,
    Mbc3,
    Mbc5,
}

/// Real-Time Clock state container for MBC3.
#[derive(Clone)]
pub struct RealTimeClock {
    pub seconds: u8,
    pub minutes: u8,
    pub hours: u8,
    pub days: u16,
    pub halt: bool,
    pub day_overflow: bool,

    pub latched_seconds: u8,
    pub latched_minutes: u8,
    pub latched_hours: u8,
    pub latched_days_low: u8,
    pub latched_days_high: u8,

    pub cycle_accumulator: u64,
}

impl Default for RealTimeClock {
    fn default() -> Self {
        Self::new()
    }
}

impl RealTimeClock {
    pub fn new() -> Self {
        Self {
            seconds: 0,
            minutes: 0,
            hours: 0,
            days: 0,
            halt: false,
            day_overflow: false,
            latched_seconds: 0,
            latched_minutes: 0,
            latched_hours: 0,
            latched_days_low: 0,
            latched_days_high: 0,
            cycle_accumulator: 0,
        }
    }

    /// Advance the RTC in O(1) using division/modulo instead of a per-second loop.
    #[inline]
    pub fn tick_cycles(&mut self, cycles: u64, double_speed: bool) {
        if self.halt {
            return;
        }
        let normalized = if double_speed { cycles >> 1 } else { cycles };
        self.cycle_accumulator = self.cycle_accumulator.saturating_add(normalized);
        if self.cycle_accumulator >= 4_194_304 {
            let secs = self.cycle_accumulator / 4_194_304;
            self.cycle_accumulator %= 4_194_304;
            self.advance_seconds(secs);
        }
    }

    pub fn increment_second(&mut self) {
        self.advance_seconds(1);
    }

    /// Carry each RTC counter directly (handles register values >= limit identically
    /// to incrementing second-by-second).
    fn advance_seconds(&mut self, elapsed: u64) {
        if self.halt || elapsed == 0 {
            return;
        }
        fn advance(value: u64, limit: u64, ticks: u64) -> (u64, u64) {
            let until_carry = limit.saturating_sub(value).max(1);
            if ticks < until_carry {
                return (value + ticks, 0);
            }
            let remaining = ticks - until_carry;
            (remaining % limit, 1 + remaining / limit)
        }
        let (seconds, minutes) = advance(self.seconds as u64, 60, elapsed);
        let (minutes, hours) = advance(self.minutes as u64, 60, minutes);
        let (hours, days) = advance(self.hours as u64, 24, hours);
        let (days, wraps) = advance(self.days as u64, 512, days);
        self.seconds = seconds as u8;
        self.minutes = minutes as u8;
        self.hours = hours as u8;
        self.days = days as u16;
        self.day_overflow |= wraps != 0;
    }

    pub fn latch(&mut self) {
        self.latched_seconds = self.seconds;
        self.latched_minutes = self.minutes;
        self.latched_hours = self.hours;
        self.latched_days_low = (self.days & 0xFF) as u8;
        self.latched_days_high = ((self.days > 255) as u8)
            | ((self.halt as u8) << 6)
            | ((self.day_overflow as u8) << 7);
    }

    pub fn write_register(&mut self, reg: u8, val: u8) {
        match reg {
            0x08 => self.seconds = val & 0x3F,
            0x09 => self.minutes = val & 0x3F,
            0x0A => self.hours = val & 0x1F,
            0x0B => self.days = (self.days & 0x100) | (val as u16),
            0x0C => {
                self.days = (self.days & 0x0FF) | (((val & 0x01) as u16) << 8);
                self.halt = (val & 0x40) != 0;
                self.day_overflow = (val & 0x80) != 0;
            }
            _ => {}
        }
    }

    pub fn read_register(&self, reg: u8) -> u8 {
        match reg {
            0x08 => self.latched_seconds,
            0x09 => self.latched_minutes,
            0x0A => self.latched_hours,
            0x0B => self.latched_days_low,
            0x0C => self.latched_days_high,
            _ => 0xFF,
        }
    }
}

fn header_ram_size(code: u8) -> usize {
    match code {
        0x01 => 2 * 1024,
        0x02 => 8 * 1024,
        0x03 => 32 * 1024,
        0x04 => 128 * 1024,
        0x05 => 64 * 1024,
        _ => 0,
    }
}

fn detect_mapper(rom: &[u8]) -> (MapperKind, bool, bool, usize) {
    if rom.len() < 0x150 {
        // Legacy default for short/empty synthetic test ROMs.
        return (MapperKind::Mbc3, true, true, 32 * 1024);
    }
    let cart_type = rom[0x0147];
    let ram_bytes = header_ram_size(rom[0x0149]);
    match cart_type {
        0x00 | 0x08 | 0x09 => (MapperKind::RomOnly, false, cart_type == 0x09, ram_bytes),
        0x01..=0x03 => (MapperKind::Mbc1, false, cart_type == 0x03, ram_bytes),
        0x05 | 0x06 => (MapperKind::Mbc2, false, cart_type == 0x06, 512),
        0x0F..=0x13 => {
            let has_rtc = matches!(cart_type, 0x0F | 0x10);
            let has_bat = matches!(cart_type, 0x0F | 0x10 | 0x13);
            let size = if ram_bytes == 0 && matches!(cart_type, 0x10 | 0x12 | 0x13) {
                32 * 1024
            } else {
                ram_bytes
            };
            (MapperKind::Mbc3, has_rtc, has_bat, size)
        }
        0x19..=0x1E => {
            let has_bat = matches!(cart_type, 0x1B | 0x1E);
            (MapperKind::Mbc5, false, has_bat, ram_bytes)
        }
        // Fallback to MBC3 without dropping saves for unrecognized rare mappers.
        _ => (MapperKind::Mbc3, false, ram_bytes > 0, ram_bytes.max(32 * 1024)),
    }
}

/// Multi-mapper Game Boy / GBC cartridge controller (retains the `Mbc3` name
/// and public fields for savestate/emulator API compatibility).
#[derive(Clone)]
pub struct Mbc3 {
    pub rom: Vec<u8>,
    pub ram: Vec<u8>,
    pub rom_bank: u8,
    pub ram_bank_or_rtc_reg: u8,
    pub ram_rtc_enabled: bool,
    pub rtc: RealTimeClock,
    pub latch_state: u8,
    pub is_dirty: bool,

    pub mapper: MapperKind,
    pub has_rtc: bool,
    pub has_battery: bool,
    pub mbc1_mode: u8,
    pub rom_bank_hi: u8,
}

impl Mbc3 {
    pub fn new(rom: Vec<u8>, initial_ram: Option<Vec<u8>>) -> Self {
        let (mapper, has_rtc, has_battery, detected_ram) = detect_mapper(&rom);
        let ram = initial_ram.unwrap_or_else(|| vec![0u8; detected_ram]);
        let initial_bank = if mapper == MapperKind::Mbc5 { 1 } else { 1 };
        Self {
            rom,
            ram,
            rom_bank: initial_bank,
            ram_bank_or_rtc_reg: 0,
            ram_rtc_enabled: false,
            rtc: RealTimeClock::new(),
            latch_state: 0xFF,
            is_dirty: false,
            mapper,
            has_rtc,
            has_battery,
            mbc1_mode: 0,
            rom_bank_hi: 0,
        }
    }

    #[inline]
    fn rom_bank_low_and_high(&self) -> (usize, usize) {
        match self.mapper {
            MapperKind::RomOnly => (0, 1),
            MapperKind::Mbc1 => {
                let hi = (self.rom_bank_hi as usize & 0x03) << 5;
                let lo = (self.rom_bank as usize & 0x1F).max(1);
                let bank0 = if self.mbc1_mode == 1 { hi } else { 0 };
                let bank_hi = hi | lo;
                (bank0, bank_hi)
            }
            MapperKind::Mbc2 => (0, (self.rom_bank as usize & 0x0F).max(1)),
            MapperKind::Mbc3 => {
                let mask = if self.ram.len() > 32 * 1024 || self.rom.len() > 2 * 1024 * 1024 {
                    0xFF
                } else {
                    0x7F
                };
                let bank = (self.rom_bank as usize & mask).max(1);
                (0, bank)
            }
            MapperKind::Mbc5 => {
                let bank = ((self.rom_bank_hi as usize & 0x01) << 8) | self.rom_bank as usize;
                (0, bank)
            }
        }
    }

    #[inline]
    pub fn read_rom(&self, address: u16) -> u8 {
        let (bank0, bank_hi) = self.rom_bank_low_and_high();
        let bank = if address < 0x4000 { bank0 } else { bank_hi };
        let offset = (bank * 0x4000) + (address as usize & 0x3FFF);
        self.rom.get(offset).copied().unwrap_or(0xFF)
    }

    /// Borrow a contiguous slice of ROM bytes starting at `address` within the current bank.
    #[inline]
    pub fn rom_slice(&self, address: u16, len: usize) -> Option<&[u8]> {
        let (bank0, bank_hi) = self.rom_bank_low_and_high();
        let bank = if address < 0x4000 { bank0 } else { bank_hi };
        let bank_off = address as usize & 0x3FFF;
        if bank_off + len > 0x4000 {
            return None;
        }
        let offset = bank * 0x4000 + bank_off;
        self.rom.get(offset..offset + len)
    }

    pub fn write_rom(&mut self, address: u16, value: u8) {
        match self.mapper {
            MapperKind::RomOnly => {}
            MapperKind::Mbc1 => match address {
                0x0000..=0x1FFF => self.ram_rtc_enabled = (value & 0x0F) == 0x0A,
                0x2000..=0x3FFF => {
                    let bank = value & 0x1F;
                    self.rom_bank = if bank == 0 { 1 } else { bank };
                }
                0x4000..=0x5FFF => {
                    self.rom_bank_hi = value & 0x03;
                    self.ram_bank_or_rtc_reg = value & 0x03;
                }
                _ => self.mbc1_mode = value & 0x01,
            },
            MapperKind::Mbc2 => {
                if address < 0x4000 {
                    if (address & 0x0100) == 0 {
                        self.ram_rtc_enabled = (value & 0x0F) == 0x0A;
                    } else {
                        let bank = value & 0x0F;
                        self.rom_bank = if bank == 0 { 1 } else { bank };
                    }
                }
            }
            MapperKind::Mbc3 => match address {
                0x0000..=0x1FFF => self.ram_rtc_enabled = (value & 0x0F) == 0x0A,
                0x2000..=0x3FFF => {
                    let mask = if self.ram.len() > 32 * 1024 || self.rom.len() > 2 * 1024 * 1024 {
                        0xFF
                    } else {
                        0x7F
                    };
                    let bank = value & mask;
                    self.rom_bank = if bank == 0 { 1 } else { bank };
                }
                0x4000..=0x5FFF => self.ram_bank_or_rtc_reg = value,
                _ => {
                    if self.latch_state == 0x00 && value == 0x01 {
                        self.rtc.latch();
                    }
                    self.latch_state = value;
                }
            },
            MapperKind::Mbc5 => match address {
                0x0000..=0x1FFF => self.ram_rtc_enabled = (value & 0x0F) == 0x0A,
                0x2000..=0x2FFF => self.rom_bank = value,
                0x3000..=0x3FFF => self.rom_bank_hi = value & 0x01,
                0x4000..=0x5FFF => self.ram_bank_or_rtc_reg = value & 0x0F,
                _ => {}
            },
        }
    }

    pub fn read_ram_or_rtc(&self, address: u16) -> u8 {
        match self.mapper {
            MapperKind::RomOnly => {
                let off = address as usize - 0xA000;
                self.ram.get(off).copied().unwrap_or(0xFF)
            }
            MapperKind::Mbc2 => {
                if !self.ram_rtc_enabled {
                    return 0xFF;
                }
                let off = (address as usize) & 0x01FF;
                self.ram.get(off).map(|&b| b | 0xF0).unwrap_or(0xFF)
            }
            MapperKind::Mbc1 => {
                if !self.ram_rtc_enabled || self.ram.is_empty() {
                    return 0xFF;
                }
                let bank = if self.mbc1_mode == 1 {
                    self.ram_bank_or_rtc_reg as usize & 0x03
                } else {
                    0
                };
                let off = (bank * 0x2000) + (address as usize - 0xA000);
                self.ram.get(off).copied().unwrap_or(0xFF)
            }
            MapperKind::Mbc5 => {
                if !self.ram_rtc_enabled {
                    return 0xFF;
                }
                let bank = self.ram_bank_or_rtc_reg as usize & 0x0F;
                let off = (bank * 0x2000) + (address as usize - 0xA000);
                self.ram.get(off).copied().unwrap_or(0xFF)
            }
            MapperKind::Mbc3 => {
                if !self.ram_rtc_enabled {
                    return 0xFF;
                }
                let reg = self.ram_bank_or_rtc_reg;
                let max_bank = if self.ram.len() > 32 * 1024 { 0x07 } else { 0x03 };
                if reg <= max_bank {
                    let off = (reg as usize * 0x2000) + (address as usize - 0xA000);
                    self.ram.get(off).copied().unwrap_or(0xFF)
                } else if self.has_rtc && (0x08..=0x0C).contains(&reg) {
                    self.rtc.read_register(reg)
                } else {
                    0xFF
                }
            }
        }
    }

    pub fn write_ram_or_rtc(&mut self, address: u16, value: u8) {
        match self.mapper {
            MapperKind::RomOnly => {
                let off = address as usize - 0xA000;
                if let Some(cell) = self.ram.get_mut(off) {
                    *cell = value;
                    self.is_dirty = true;
                }
            }
            MapperKind::Mbc2 => {
                if !self.ram_rtc_enabled {
                    return;
                }
                let off = (address as usize) & 0x01FF;
                if let Some(cell) = self.ram.get_mut(off) {
                    *cell = value & 0x0F;
                    self.is_dirty = true;
                }
            }
            MapperKind::Mbc1 => {
                if !self.ram_rtc_enabled {
                    return;
                }
                let bank = if self.mbc1_mode == 1 {
                    self.ram_bank_or_rtc_reg as usize & 0x03
                } else {
                    0
                };
                let off = (bank * 0x2000) + (address as usize - 0xA000);
                if let Some(cell) = self.ram.get_mut(off) {
                    *cell = value;
                    self.is_dirty = true;
                }
            }
            MapperKind::Mbc5 => {
                if !self.ram_rtc_enabled {
                    return;
                }
                let bank = self.ram_bank_or_rtc_reg as usize & 0x0F;
                let off = (bank * 0x2000) + (address as usize - 0xA000);
                if let Some(cell) = self.ram.get_mut(off) {
                    *cell = value;
                    self.is_dirty = true;
                }
            }
            MapperKind::Mbc3 => {
                if !self.ram_rtc_enabled {
                    return;
                }
                let reg = self.ram_bank_or_rtc_reg;
                let max_bank = if self.ram.len() > 32 * 1024 { 0x07 } else { 0x03 };
                if reg <= max_bank {
                    let off = (reg as usize * 0x2000) + (address as usize - 0xA000);
                    if let Some(cell) = self.ram.get_mut(off) {
                        *cell = value;
                        self.is_dirty = true;
                    }
                } else if self.has_rtc && (0x08..=0x0C).contains(&reg) {
                    self.rtc.write_register(reg, value);
                    self.is_dirty = true;
                }
            }
        }
    }

    pub fn save_sram(&self, rom_path: &Path, base_dir: &Path) -> Result<(), String> {
        let footer_len = if self.has_rtc { 28 } else { 0 };
        let mut save_data = Vec::with_capacity(self.ram.len() + footer_len);
        save_data.extend_from_slice(&self.ram);
        if self.has_rtc {
            save_data.extend_from_slice(&(self.rtc.seconds as u32).to_le_bytes());
            save_data.extend_from_slice(&(self.rtc.minutes as u32).to_le_bytes());
            save_data.extend_from_slice(&(self.rtc.hours as u32).to_le_bytes());
            save_data.extend_from_slice(&(self.rtc.days as u32).to_le_bytes());
            let flags = (self.rtc.halt as u32) | ((self.rtc.day_overflow as u32) << 1);
            save_data.extend_from_slice(&flags.to_le_bytes());
            let now = SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            save_data.extend_from_slice(&now.to_le_bytes());
        }
        crate::rom::write_battery_file(rom_path, base_dir, &save_data)
    }

    pub fn load_sram(&mut self, rom_path: &Path, base_dir: &Path) -> Result<bool, String> {
        use std::io::Read;
        let safe_save_path = crate::rom::battery_path(rom_path, base_dir)?;
        if !safe_save_path.exists() {
            return Ok(false);
        }
        let expected_ram = self.ram.len();
        let file = std::fs::File::open(&safe_save_path)
            .map_err(|e| format!("Failed to read GBC battery: {e}"))?;
        let max_len = expected_ram.saturating_add(28) as u64;
        let mut save_data = Vec::with_capacity(max_len as usize);
        file.take(max_len)
            .read_to_end(&mut save_data)
            .map_err(|e| format!("Failed to read GBC battery: {e}"))?;
        if save_data.len() < expected_ram {
            return Err("Truncated GBC battery save".to_string());
        }

        self.ram = save_data[..expected_ram].to_vec();

        if self.has_rtc && save_data.len() >= expected_ram + 28 {
            let footer = &save_data[expected_ram..];
            let read_u32 = |off: usize| -> u32 {
                u32::from_le_bytes([footer[off], footer[off + 1], footer[off + 2], footer[off + 3]])
            };
            self.rtc.seconds = read_u32(0) as u8;
            self.rtc.minutes = read_u32(4) as u8;
            self.rtc.hours = read_u32(8) as u8;
            self.rtc.days = read_u32(12) as u16;
            let flags = read_u32(16);
            let saved_timestamp = u64::from_le_bytes([
                footer[20], footer[21], footer[22], footer[23],
                footer[24], footer[25], footer[26], footer[27],
            ]);
            self.rtc.halt = (flags & 0x01) != 0;
            self.rtc.day_overflow = (flags & 0x02) != 0;

            if !self.rtc.halt && saved_timestamp > 0 {
                let now = SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                if now > saved_timestamp {
                    self.rtc.advance_seconds(now - saved_timestamp);
                }
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rtc_fields(rtc: &RealTimeClock) -> (u8, u8, u8, u16, bool) {
        (rtc.seconds, rtc.minutes, rtc.hours, rtc.days, rtc.day_overflow)
    }

    fn rom_with_header(banks: usize, cart_type: u8, ram_code: u8) -> Vec<u8> {
        let mut rom = vec![0u8; banks * 0x4000];
        for b in 0..banks {
            rom[b * 0x4000] = b as u8;
        }
        rom[0x0147] = cart_type;
        rom[0x0149] = ram_code;
        rom
    }

    #[test]
    fn mapper_mbc1_mbc2_mbc5_and_rom_only() {
        let rom_only = Mbc3::new(rom_with_header(2, 0x00, 0x00), None);
        assert_eq!(rom_only.mapper, MapperKind::RomOnly);
        assert_eq!(rom_only.read_rom(0x0000), 0);
        assert_eq!(rom_only.read_rom(0x4000), 1);

        let mut mbc1 = Mbc3::new(rom_with_header(64, 0x03, 0x03), None);
        assert_eq!(mbc1.mapper, MapperKind::Mbc1);
        mbc1.write_rom(0x2000, 0x00); // 0 -> 1 quirk
        assert_eq!(mbc1.read_rom(0x4000), 1);
        mbc1.write_rom(0x4000, 0x01); // hi bits = 1 -> bank 0x21
        assert_eq!(mbc1.read_rom(0x4000), 0x21);
        mbc1.write_rom(0x6000, 0x01); // mode 1 switches bank 0 slot to 0x20
        assert_eq!(mbc1.read_rom(0x0000), 0x20);
        mbc1.write_rom(0x0000, 0x0A);
        mbc1.write_ram_or_rtc(0xA000, 0x5A);
        assert_eq!(mbc1.read_ram_or_rtc(0xA000), 0x5A);

        let mut mbc2 = Mbc3::new(rom_with_header(8, 0x06, 0x00), None);
        assert_eq!(mbc2.mapper, MapperKind::Mbc2);
        mbc2.write_rom(0x0000, 0x0A); // bit 8 = 0 enables RAM
        mbc2.write_rom(0x0100, 0x03); // bit 8 = 1 selects ROM bank
        assert_eq!(mbc2.read_rom(0x4000), 3);
        mbc2.write_ram_or_rtc(0xA000, 0xAB);
        assert_eq!(mbc2.read_ram_or_rtc(0xA200), 0xFB); // mirrored 4-bit + 0xF0

        let mut mbc5 = Mbc3::new(rom_with_header(300, 0x1B, 0x04), None);
        assert_eq!(mbc5.mapper, MapperKind::Mbc5);
        assert_eq!(mbc5.ram.len(), 128 * 1024);
        mbc5.write_rom(0x2000, 0x00); // bank 0 allowed in MBC5!
        mbc5.write_rom(0x3000, 0x00);
        assert_eq!(mbc5.read_rom(0x4000), 0);
        mbc5.write_rom(0x2000, 0x05);
        mbc5.write_rom(0x3000, 0x01); // bank 0x105 = 261
        assert_eq!(mbc5.read_rom(0x4000), 261usize as u8);
        mbc5.write_rom(0x0000, 0x0A);
        mbc5.write_rom(0x4000, 0x0F); // bank 15
        mbc5.write_ram_or_rtc(0xA000, 0x77);
        assert_eq!(mbc5.read_ram_or_rtc(0xA000), 0x77);
    }

    #[test]
    fn rtc_bulk_and_cycle_advance() {
        let mut rtc = RealTimeClock::new();
        rtc.tick_cycles(4_194_304 * 65, false);
        assert_eq!(rtc_fields(&rtc), (5, 1, 0, 0, false));
        rtc.halt = true;
        let before = rtc_fields(&rtc);
        rtc.advance_seconds(u64::MAX);
        assert_eq!(rtc_fields(&rtc), before);
        rtc.halt = false;
        rtc.advance_seconds(u64::MAX);
        assert!(rtc.seconds < 60 && rtc.minutes < 60 && rtc.hours < 24 && rtc.days < 512 && rtc.day_overflow);
    }

    struct BatteryFixture(std::path::PathBuf);
    impl BatteryFixture {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path = std::env::temp_dir().join(format!("emu_gbc_bat_{label}_{}_{nonce}", std::process::id()));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for BatteryFixture {
        fn drop(&mut self) {
            if self.0.parent() == Some(std::env::temp_dir().as_path()) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }

    #[test]
    fn battery_roundtrip_32k_rtc_and_8k_no_rtc() {
        let dir = BatteryFixture::new("roundtrip");
        let rom = dir.0.join("game.gbc");
        let mut original = Mbc3::new(vec![], None);
        original.ram[0] = 0x73;
        original.ram[32767] = 0xC9;
        original.rtc.seconds = 37;
        original.rtc.days = 400;
        original.rtc.halt = true;
        original.rtc.day_overflow = true;
        original.save_sram(&rom, &dir.0).unwrap();
        let mut loaded = Mbc3::new(vec![], None);
        assert!(loaded.load_sram(&rom, &dir.0).unwrap());
        assert_eq!(loaded.ram, original.ram);
        assert_eq!(rtc_fields(&loaded.rtc), rtc_fields(&original.rtc));

        let rom8 = dir.0.join("small.gb");
        let mut mbc8 = Mbc3::new(rom_with_header(4, 0x03, 0x02), None);
        assert_eq!(mbc8.ram.len(), 8192);
        mbc8.ram[10] = 0x42;
        mbc8.save_sram(&rom8, &dir.0).unwrap();
        assert_eq!(std::fs::metadata(rom8.with_extension("sav")).unwrap().len(), 8192);
        let mut mbc8_in = Mbc3::new(rom_with_header(4, 0x03, 0x02), None);
        assert!(mbc8_in.load_sram(&rom8, &dir.0).unwrap());
        assert_eq!(mbc8_in.ram[10], 0x42);
    }

    #[test]
    fn read_rom_and_ram_out_of_range_open_bus() {
        let mut rom = vec![0u8; 0x8000];
        rom[0x0147] = 0x13; // MBC3+RAM+BATTERY
        rom[0x0000] = 0xAA;
        rom[0x4000] = 0xBB;
        let mut mbc = Mbc3::new(rom, Some(vec![0u8; 8 * 1024]));
        mbc.rom_bank = 1;
        assert_eq!(mbc.read_rom(0x4000), 0xBB);
        assert_eq!(mbc.read_rom(0x0000), 0xAA);
        mbc.rom_bank = 0x40;
        assert_eq!(mbc.read_rom(0x4000), 0xFF);

        mbc.ram_rtc_enabled = true;
        mbc.ram_bank_or_rtc_reg = 0x01;
        mbc.write_ram_or_rtc(0xA000, 0x55);
        assert_eq!(mbc.read_ram_or_rtc(0xA000), 0xFF);
        mbc.ram_bank_or_rtc_reg = 0x00;
        assert_eq!(mbc.read_ram_or_rtc(0xA000), 0x00);
    }
}
