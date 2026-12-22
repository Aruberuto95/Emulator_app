// core/src/nds/hle.rs

use crate::nds::cpu::{Arm7Cpu, Arm9Cpu};
use crate::nds::mmu::NdsMmu;

/// Parsed NDS cartridge header fields needed for HLE boot.
pub struct NdsHeader {
    #[allow(dead_code)]
    pub game_title: String,
    #[allow(dead_code)]
    pub game_code: [u8; 4],
    pub arm9_rom_offset: u32,
    pub arm9_entry_address: u32,
    pub arm9_ram_address: u32,
    pub arm9_size: u32,
    pub arm7_rom_offset: u32,
    pub arm7_entry_address: u32,
    pub arm7_ram_address: u32,
    pub arm7_size: u32,
    pub arm9_autoload_info: u32,
    pub arm7_autoload_info: u32,
}

#[inline]
fn read_le_u32(data: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let bytes: [u8; 4] = data.get(off..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

impl NdsHeader {
    pub fn parse(rom_data: &[u8]) -> Result<Self, &'static str> {
        if rom_data.len() < 0x200 {
            return Err("NDS ROM truncated");
        }
        let mut title = String::with_capacity(12);
        for &b in &rom_data[0..12] {
            if b == 0 {
                break;
            }
            title.push(if (32..=126).contains(&b) { b as char } else { '?' });
        }
        let mut game_code = [0; 4];
        game_code.copy_from_slice(&rom_data[0x0C..0x10]);

        Ok(Self {
            game_title: title.trim().to_string(),
            game_code,
            arm9_rom_offset: read_le_u32(rom_data, 0x20).unwrap_or(0),
            arm9_entry_address: read_le_u32(rom_data, 0x24).unwrap_or(0),
            arm9_ram_address: read_le_u32(rom_data, 0x28).unwrap_or(0),
            arm9_size: read_le_u32(rom_data, 0x2C).unwrap_or(0),
            arm7_rom_offset: read_le_u32(rom_data, 0x30).unwrap_or(0),
            arm7_entry_address: read_le_u32(rom_data, 0x34).unwrap_or(0),
            arm7_ram_address: read_le_u32(rom_data, 0x38).unwrap_or(0),
            arm7_size: read_le_u32(rom_data, 0x3C).unwrap_or(0),
            arm9_autoload_info: read_le_u32(rom_data, 0x074).unwrap_or(0),
            arm7_autoload_info: read_le_u32(rom_data, 0x078).unwrap_or(0),
        })
    }
}

/// Cap total `.bss` zero-fill per autoload table (DoS guard for malformed ROMs).
const BSS_TOTAL_CAP: u64 = 8 * 1024 * 1024;

fn load_autoload_sections(
    mmu: &mut NdsMmu,
    rom_data: &[u8],
    bin_bytes: &[u8],
    autoload_info: u32,
    ram_addr: u32,
    rom_offset: u32,
    bin_size: u32,
    arm9: bool,
) {
    if autoload_info == 0 {
        return;
    }
    let Some(offset_in_binary) = autoload_info.checked_sub(ram_addr) else {
        return;
    };
    let Some(mut current_rom_src) = rom_offset.checked_add(bin_size) else {
        return;
    };
    let mut bss_total: u64 = 0;
    let mut entry_idx = 0usize;
    loop {
        let Some(entry_offset) =
            (offset_in_binary as usize).checked_add(entry_idx.saturating_mul(12))
        else {
            break;
        };
        let Some(entry_end) = entry_offset.checked_add(12) else {
            break;
        };
        if entry_end > bin_bytes.len() {
            break;
        }
        let dest_addr = read_le_u32(bin_bytes, entry_offset).unwrap_or(0);
        let size = read_le_u32(bin_bytes, entry_offset + 4).unwrap_or(0);
        let bss_size = read_le_u32(bin_bytes, entry_offset + 8).unwrap_or(0);
        if dest_addr == 0 {
            break;
        }
        if size > 0 {
            if let Some(end_src) = current_rom_src.checked_add(size) {
                if (end_src as usize) <= rom_data.len() {
                    let section = &rom_data[current_rom_src as usize..end_src as usize];
                    for (i, &b) in section.iter().enumerate() {
                        let a = dest_addr.wrapping_add(i as u32);
                        if arm9 { mmu.write_byte_arm9(a, b); } else { mmu.write_byte_arm7(a, b); }
                    }
                    current_rom_src = end_src;
                }
            }
        }
        bss_total = bss_total.saturating_add(u64::from(bss_size));
        if bss_total >= BSS_TOTAL_CAP {
            break;
        }
        let bss_base = dest_addr.wrapping_add(size);
        for i in 0..bss_size {
            let a = bss_base.wrapping_add(i);
            if arm9 { mmu.write_byte_arm9(a, 0); } else { mmu.write_byte_arm7(a, 0); }
        }
        entry_idx += 1;
    }
}

pub fn boot_load_rom(
    mmu: &mut NdsMmu,
    arm9: &mut Arm9Cpu,
    arm7: &mut Arm7Cpu,
    rom_data: &[u8],
) -> Result<(), &'static str> {
    mmu.reset();
    arm9.reset(mmu);
    arm7.reset();

    // Enable ITCM (0x01000000, 32 KB, N=6) and DTCM (0x0B000000, 16 KB, N=5).
    arm9.cp15.control |= (1 << 18) | (1 << 16);
    arm9.cp15.itcm_control = 0x0100_0000 | (6 << 1);
    arm9.cp15.dtcm_control = 0x0B00_0000 | (5 << 1);
    mmu.set_cp15(arm9.cp15);

    // Map shared WRAM to ARM7 (WRAMCNT = 3) as firmware boot IPC establishes.
    mmu.wram_control = 3;

    let header = NdsHeader::parse(rom_data)?;

    let arm9_start = header.arm9_rom_offset as usize;
    let arm9_end = arm9_start
        .checked_add(header.arm9_size as usize)
        .filter(|&e| e <= rom_data.len())
        .ok_or("ARM9 binary offset/size out of ROM bounds")?;
    let arm9_bytes = &rom_data[arm9_start..arm9_end];
    for (i, &b) in arm9_bytes.iter().enumerate() {
        mmu.write_byte_arm9(header.arm9_ram_address.wrapping_add(i as u32), b);
    }

    let arm7_start = header.arm7_rom_offset as usize;
    let arm7_end = arm7_start
        .checked_add(header.arm7_size as usize)
        .filter(|&e| e <= rom_data.len())
        .ok_or("ARM7 binary offset/size out of ROM bounds")?;
    let arm7_bytes = &rom_data[arm7_start..arm7_end];
    for (i, &b) in arm7_bytes.iter().enumerate() {
        mmu.write_byte_arm7(header.arm7_ram_address.wrapping_add(i as u32), b);
    }

    // Copy ROM header to 0x027FFE00.
    let header_len = rom_data.len().min(0x160);
    for (i, &b) in rom_data[..header_len].iter().enumerate() {
        mmu.write_byte_arm9(0x027F_FE00 + i as u32, b);
    }

    load_autoload_sections(
        mmu,
        rom_data,
        arm9_bytes,
        header.arm9_autoload_info,
        header.arm9_ram_address,
        header.arm9_rom_offset,
        header.arm9_size,
        true,
    );
    load_autoload_sections(
        mmu,
        rom_data,
        arm7_bytes,
        header.arm7_autoload_info,
        header.arm7_ram_address,
        header.arm7_rom_offset,
        header.arm7_size,
        false,
    );

    arm9.cpu.registers.cpsr = 0x1F;
    arm9.cpu.registers.gpr[13] = 0x0300_2F00;
    arm9.cpu.registers.gpr[15] = header.arm9_entry_address;
    arm9.flush_pipeline(mmu);

    arm7.cpu.registers.cpsr = 0x1F;
    arm7.cpu.registers.gpr[13] = 0x0380_FFFC;
    arm7.cpu.registers.gpr[15] = header.arm7_entry_address;
    arm7.flush_pipeline(mmu);

    // Boot indicator flags and user settings.
    mmu.write_byte_arm9(0x027F_FFC0, 0x66);
    mmu.write_byte_arm7(0x027F_FFC4, 0x66);
    mmu.write_byte_arm9(0x027F_FFC8, 0);
    mmu.write_byte_arm9(0x027F_FFCC, 0);
    write_user_settings(mmu);

    let chip_id = NdsMmu::gamecard_chip_id_for_len(rom_data.len());
    for slot in [0x027F_F800u32, 0x027F_F804, 0x027F_FC00, 0x027F_FC04, 0x027F_FC10] {
        mmu.write_word_arm9(slot, chip_id);
    }
    // Additional firmware boot-info CRCs (header CRC16 at 0x027FF808/C08, normal boot flag).
    let header_crc = crc16(&rom_data[..0x15E.min(rom_data.len())]);
    mmu.write_halfword_arm9(0x027F_F808, header_crc);
    mmu.write_halfword_arm9(0x027F_FC08, header_crc);
    mmu.write_halfword_arm9(0x027F_FC40, 0x0001);

    Ok(())
}

/// Build the 512-byte firmware user-settings page (shared with SPI firmware flash).
pub(crate) fn build_user_settings() -> Vec<u8> {
    let mut settings = vec![0u8; 512];
    settings[0x00] = 0x05; // version
    settings[0x02] = 0;    // favourite colour
    settings[0x03] = 1;    // birthday month
    settings[0x04] = 1;    // birthday day
    settings[0x64] = 1;    // language = English

    // Touch calibration: inverse of SpiController::calculate_result (15 / 20 counts per px).
    let (adc_x1, adc_y1, scr_x1, scr_y1) = (608u16, 608u16, 32u8, 24u8);
    let (adc_x2, adc_y2, scr_x2, scr_y2) = (3488u16, 3488u16, 224u8, 168u8);
    settings[0x58..0x5A].copy_from_slice(&adc_x1.to_le_bytes());
    settings[0x5A..0x5C].copy_from_slice(&adc_y1.to_le_bytes());
    settings[0x5C] = scr_x1;
    settings[0x5D] = scr_y1;
    settings[0x5E..0x60].copy_from_slice(&adc_x2.to_le_bytes());
    settings[0x60..0x62].copy_from_slice(&adc_y2.to_le_bytes());
    settings[0x62] = scr_x2;
    settings[0x63] = scr_y2;

    // 0x70 = update counter (0), 0x72 = CRC16-MODBUS over bytes 0x00..0x70.
    let crc = crc16(&settings[0..0x70]);
    settings[0x72..0x74].copy_from_slice(&crc.to_le_bytes());
    settings
}

fn write_user_settings(mmu: &mut NdsMmu) {
    let settings = build_user_settings();
    for (i, &b) in settings[..0x74].iter().enumerate() {
        mmu.write_byte_arm9(0x027F_FC80 + i as u32, b);
    }
}

pub(crate) fn crc16(data: &[u8]) -> u16 {
    let mut crc = 0xFFFFu16;
    for &byte in data {
        crc ^= u16::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xA001 } else { crc >> 1 };
        }
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc16_modbus_canonical_vector() {
        assert_eq!(crc16(b"123456789"), 0x4B37);
    }

    #[test]
    fn arm7_autoload_caps_total_bss() {
        let mut rom = vec![0u8; 0x1000];
        // ARM7 binary: offset 0x200, ram 0x03800000, size 24, autoload at 0x03800000.
        rom[0x30..0x34].copy_from_slice(&0x200u32.to_le_bytes());
        rom[0x34..0x38].copy_from_slice(&0x0380_0000u32.to_le_bytes());
        rom[0x38..0x3C].copy_from_slice(&0x0380_0000u32.to_le_bytes());
        rom[0x3C..0x40].copy_from_slice(&24u32.to_le_bytes());
        rom[0x78..0x7C].copy_from_slice(&0x0380_0000u32.to_le_bytes());
        // Entry 0: dest 0x02000000, size 0, bss 0x7FFFFF (would wrap/hang without cap across 2 entries).
        for e in 0..2 {
            let off = 0x200 + e * 12;
            rom[off..off + 4].copy_from_slice(&0x0200_0000u32.to_le_bytes());
            rom[off + 8..off + 12].copy_from_slice(&0x007F_FFFFu32.to_le_bytes());
        }
        let mut mmu = NdsMmu::new();
        let mut arm9 = Arm9Cpu::new();
        let mut arm7 = Arm7Cpu::new();
        assert!(boot_load_rom(&mut mmu, &mut arm9, &mut arm7, &rom).is_ok());
    }
}
