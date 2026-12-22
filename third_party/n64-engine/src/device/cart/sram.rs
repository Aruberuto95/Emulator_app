use crate::{device, ui};

const SRAM_MASK: usize = 0x7FFF;
pub const SRAM_SIZE: usize = 0x8000;
pub const FLASHRAM_SIZE: usize = 0x20000;
pub const FLASHRAM_TYPE_ID: u32 = 0x1111_8001;
pub const MX29L1100_ID: u32 = 0x00c2_001e;
const MX29L0000_ID: u32 = 0x00c2_0000;
const MX29L0001_ID: u32 = 0x00c2_0001;

#[derive(PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FlashramMode {
    ReadArray,
    ReadSiliconId,
    Status,
    SectorErase,
    ChipErase,
    PageProgram,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Flashram {
    pub status: u32,
    pub mode: FlashramMode,
    pub erase_page: u16,
    #[serde(with = "serde_big_array::BigArray")]
    pub page_buf: [u8; 128],
    pub silicon_id: [u32; 2],
}

fn format_sram(device: &mut device::Device) {
    if device.ui.storage.saves.sram.data.len() < SRAM_SIZE {
        device.ui.storage.saves.sram.data.resize(SRAM_SIZE, 0xFF);
    }
}

fn format_flash(device: &mut device::Device) {
    if device.ui.storage.saves.flash.data.len() < FLASHRAM_SIZE {
        device.ui.storage.saves.flash.data.resize(FLASHRAM_SIZE, 0xFF);
    }
}

#[inline]
fn use_sram(device: &device::Device, address: u64) -> bool {
    let types = &device.ui.storage.save_type;
    types.contains(&ui::storage::SaveTypes::Sram)
        && !(types.contains(&ui::storage::SaveTypes::Flash) && (address & 0x1_FFFF) == 0x1_0000)
}

pub fn read_mem(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    let cycles = device::pi::calculate_cycles(device, 2, 4);
    device::cop0::add_cycles(device, cycles);
    if use_sram(device, address) {
        let a = address as usize & SRAM_MASK & !3;
        format_sram(device);
        let sram = &device.ui.storage.saves.sram.data;
        u32::from_be_bytes([sram[a], sram[a + 1], sram[a + 2], sram[a + 3]])
    } else if (address & 0x1_FFFF) == 0 && device.cart.flashram.mode == FlashramMode::Status {
        device.cart.flashram.status
    } else {
        0
    }
}

pub fn write_mem(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    if use_sram(device, address) {
        let a = address as usize & SRAM_MASK & !3;
        format_sram(device);
        let sram = &mut device.ui.storage.saves.sram.data;
        let mut data = u32::from_be_bytes([sram[a], sram[a + 1], sram[a + 2], sram[a + 3]]);
        device::memory::masked_write_32(&mut data, value, mask);
        sram[a..a + 4].copy_from_slice(&data.to_be_bytes());
        device.ui.storage.saves.sram.written = true;
    } else if (address & 0x1_FFFF) == 0 && device.cart.flashram.mode == FlashramMode::Status {
        device.cart.flashram.status = (value & mask) & 0xFF;
    } else if (address & 0x1_FFFF) == 0x1_0000 {
        format_flash(device);
        flashram_command(device, value & mask);
    }
    device.pi.regs[device::pi::PI_STATUS_REG] |= device::pi::PI_STATUS_IO_BUSY;
    let cycles = device::pi::calculate_cycles(device, 2, 4);
    device::events::create_event(device, device::events::EVENT_TYPE_PI, cycles);
}

pub fn dma_read(device: &mut device::Device, cart_addr: u32, dram_addr: u32, length: u32) -> u64 {
    let dram = dram_addr as usize & device::rdram::RDRAM_MASK;
    if use_sram(device, cart_addr as u64) {
        let cart = cart_addr as usize & SRAM_MASK;
        format_sram(device);
        let sram = &mut device.ui.storage.saves.sram.data;
        let mem = &device.rdram.mem;
        let swap = device.byte_swap;
        for i in 0..length as usize {
            if let Some(dst) = sram.get_mut(cart + i) {
                *dst = mem.get((dram + i) ^ swap).copied().unwrap_or(0);
            }
        }
        device.ui.storage.saves.sram.written = true;
    } else {
        format_flash(device);
        if (cart_addr & 0x1_FFFF) == 0
            && length == 128
            && device.cart.flashram.mode == FlashramMode::PageProgram
        {
            let mem = &device.rdram.mem;
            let swap = device.byte_swap;
            for (i, dst) in device.cart.flashram.page_buf.iter_mut().enumerate() {
                *dst = mem.get((dram + i) ^ swap).copied().unwrap_or(0);
            }
        }
    }
    device::pi::calculate_cycles(device, 2, length)
}

pub fn dma_write(device: &mut device::Device, cart_addr: u32, dram_addr: u32, length: u32) -> u64 {
    let dram = dram_addr as usize & device::rdram::RDRAM_MASK;
    let swap = device.byte_swap;
    if use_sram(device, cart_addr as u64) {
        let cart = cart_addr as usize & SRAM_MASK;
        format_sram(device);
        let sram = &device.ui.storage.saves.sram.data;
        let mem = &mut device.rdram.mem;
        for i in 0..length as usize {
            if let Some(dst) = mem.get_mut((dram + i) ^ swap) {
                *dst = sram.get(cart + i).copied().unwrap_or(0);
            }
        }
    } else if (cart_addr & 0x1_FFFF) == 0
        && length == 8
        && device.cart.flashram.mode == FlashramMode::ReadSiliconId
    {
        if let Some(dst) = device.rdram.mem.get_mut(dram..dram + 4) {
            dst.copy_from_slice(&device.cart.flashram.silicon_id[0].to_ne_bytes());
        }
        if let Some(dst) = device.rdram.mem.get_mut(dram + 4..dram + 8) {
            dst.copy_from_slice(&device.cart.flashram.silicon_id[1].to_ne_bytes());
        }
    } else if (cart_addr & 0x1_FFFF) < 0x1_0000
        && device.cart.flashram.mode == FlashramMode::ReadArray
    {
        format_flash(device);
        let adjusted = if matches!(
            device.cart.flashram.silicon_id[1],
            MX29L1100_ID | MX29L0000_ID | MX29L0001_ID
        ) {
            (cart_addr as usize & 0xFFFF) * 2
        } else {
            cart_addr as usize & 0xFFFF
        };
        let flash = &device.ui.storage.saves.flash.data;
        let mem = &mut device.rdram.mem;
        for i in 0..length as usize {
            if let Some(dst) = mem.get_mut((dram + i) ^ swap) {
                *dst = flash.get(adjusted + i).copied().unwrap_or(0xFF);
            }
        }
    }
    device::pi::calculate_cycles(device, 2, length)
}

fn flashram_command(device: &mut device::Device, command: u32) {
    let fr = &mut device.cart.flashram;
    match command & 0xFF00_0000 {
        0x3C00_0000 => fr.mode = FlashramMode::ChipErase,
        0x4B00_0000 => {
            fr.mode = FlashramMode::SectorErase;
            fr.erase_page = command as u16;
        }
        0x7800_0000 => {
            fr.status |= 0x02;
            match fr.mode {
                FlashramMode::SectorErase => {
                    let offset = (fr.erase_page & 0xFF80) as usize * 128;
                    if let Some(sector) = device
                        .ui
                        .storage
                        .saves
                        .flash
                        .data
                        .get_mut(offset..offset + 128 * 128)
                    {
                        sector.fill(0xFF);
                        device.ui.storage.saves.flash.written = true;
                    }
                }
                FlashramMode::ChipErase => {
                    device.ui.storage.saves.flash.data.fill(0xFF);
                    device.ui.storage.saves.flash.written = true;
                }
                _ => {}
            }
            fr.status = (fr.status & !0x02) | 0x08;
            fr.mode = FlashramMode::Status;
        }
        0xA500_0000 => {
            fr.status |= 0x01;
            let offset = (command & 0xFFFF) as usize * 128;
            if let Some(page) = device.ui.storage.saves.flash.data.get_mut(offset..offset + 128) {
                page.copy_from_slice(&fr.page_buf);
                device.ui.storage.saves.flash.written = true;
            }
            fr.status = (fr.status & !0x01) | 0x04;
            fr.mode = FlashramMode::Status;
        }
        0xB400_0000 => fr.mode = FlashramMode::PageProgram,
        0xD200_0000 => fr.mode = FlashramMode::Status,
        0xE100_0000 => {
            fr.mode = FlashramMode::ReadSiliconId;
            fr.status |= 0x01; // Needed for Pokemon Puzzle League
        }
        0xF000_0000 => fr.mode = FlashramMode::ReadArray,
        _ => {}
    }
}
