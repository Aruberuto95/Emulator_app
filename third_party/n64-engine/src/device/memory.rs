use crate::{device, savestates};

const MM_RDRAM_DRAM: usize = 0x00000000;
const MM_RDRAM_REGS: usize = 0x03f00000;
const MM_RSP_MEM: usize = 0x04000000;
const MM_RSP_REGS: usize = 0x04040000;
const MM_RSP_REGS_PC: usize = 0x04080000;
const MM_DPC_REGS: usize = 0x04100000;
const MM_DPS_REGS: usize = 0x04200000;
const MM_MI_REGS: usize = 0x04300000;
const MM_VI_REGS: usize = 0x04400000;
const MM_AI_REGS: usize = 0x04500000;
const MM_PI_REGS: usize = 0x04600000;
const MM_RI_REGS: usize = 0x04700000;
const MM_SI_REGS: usize = 0x04800000;
pub const MM_DOM2_ADDR2: usize = 0x08000000;
pub const MM_CART_ROM: usize = 0x10000000;
pub const MM_PIF_MEM: usize = 0x1fc00000;

#[derive(PartialEq, Copy, Clone)]
pub enum AccessType {
    Write,
    Read,
}

#[derive(Copy, Clone, Default)]
pub enum AccessSize {
    #[default]
    None = 0,
    Word = 4,
    Dword = 8,
    Dcache = 16,
    Icache = 32,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Memory {
    #[serde(skip, default = "savestates::default_memory_read_fast")]
    pub fast_read: Box<[fn(&device::Device, u64, AccessSize) -> u32; 0x2000]>,
    #[serde(skip, default = "savestates::default_memory_read")]
    pub memory_map_read: Box<[fn(&mut device::Device, u64, AccessSize) -> u32; 0x2000]>,
    #[serde(skip, default = "savestates::default_memory_write")]
    pub memory_map_write: Box<[fn(&mut device::Device, u64, u32, u32); 0x2000]>,
    pub icache: Vec<device::cache::ICache>,
    pub dcache: Vec<device::cache::DCache>,
}

#[inline]
pub fn masked_write_32(dst: &mut u32, value: u32, mask: u32) {
    *dst = (*dst & !mask) | (value & mask);
}

#[inline]
pub fn masked_write_64(dst: &mut u64, value: u64, mask: u64) {
    *dst = (*dst & !mask) | (value & mask);
}

#[inline]
pub fn translate_address(
    device: &mut device::Device,
    address: u64,
    access_type: AccessType,
) -> (u64, bool, bool) {
    if (address & 0xc000_0000) != 0x8000_0000 {
        return device::tlb::get_physical_address(device, address, access_type);
    }
    (address & 0x1FFF_FFFF, address & 0x2000_0000 == 0, false)
}

#[inline]
pub fn data_read(
    device: &mut device::Device,
    phys_address: u64,
    access_size: AccessSize,
    cached: bool,
) -> u32 {
    if cached {
        device::cache::dcache_read(device, phys_address)
    } else {
        let idx = ((phys_address >> 16) as usize) & 0x1FFF;
        device.memory.memory_map_read[idx](device, phys_address, access_size)
    }
}

#[inline]
pub fn data_write(
    device: &mut device::Device,
    phys_address: u64,
    value: u32,
    mask: u32,
    cached: bool,
) {
    if cached {
        device::cache::dcache_write(device, phys_address, value, mask)
    } else {
        let idx = ((phys_address >> 16) as usize) & 0x1FFF;
        device.memory.memory_map_write[idx](device, phys_address, value, mask)
    }
}

/// Fast 64-bit aligned read (single dcache line or two words).
#[inline]
pub fn data_read_64(device: &mut device::Device, phys_address: u64, cached: bool) -> u64 {
    let hi = data_read(device, phys_address, AccessSize::Dword, cached);
    let lo = data_read(device, phys_address + 4, AccessSize::Dword, cached);
    ((hi as u64) << 32) | lo as u64
}

/// Fast 64-bit aligned write.
#[inline]
pub fn data_write_64(
    device: &mut device::Device,
    phys_address: u64,
    value: u64,
    mask: u64,
    cached: bool,
) {
    data_write(device, phys_address, (value >> 32) as u32, (mask >> 32) as u32, cached);
    data_write(device, phys_address + 4, value as u32, mask as u32, cached);
}

pub fn init(device: &mut device::Device) {
    let mem = &mut device.memory;
    for i in 0..0x2000 {
        let (fr, rd, wr): (
            fn(&device::Device, u64, AccessSize) -> u32,
            fn(&mut device::Device, u64, AccessSize) -> u32,
            fn(&mut device::Device, u64, u32, u32),
        ) = match i {
            a if (MM_RDRAM_DRAM >> 16..=(MM_RDRAM_DRAM + 0x03EF_FFFF) >> 16).contains(&a) => (
                device::rdram::read_mem_fast,
                device::rdram::read_mem,
                device::rdram::write_mem,
            ),
            a if (MM_RDRAM_REGS >> 16..=(MM_RDRAM_REGS + 0xF_FFFF) >> 16).contains(&a) => (
                device::unmapped::read_mem_fast,
                device::rdram::read_regs,
                device::rdram::write_regs,
            ),
            a if (MM_RSP_MEM >> 16..=(MM_RSP_MEM + 0x3_FFFF) >> 16).contains(&a) => (
                device::rsp_interface::read_mem_fast,
                device::rsp_interface::read_mem,
                device::rsp_interface::write_mem,
            ),
            a if a == MM_RSP_REGS >> 16 => (
                device::unmapped::read_mem_fast,
                device::rsp_interface::read_regs,
                device::rsp_interface::write_regs,
            ),
            a if a == MM_RSP_REGS_PC >> 16 => (
                device::unmapped::read_mem_fast,
                device::rsp_interface::read_regs2,
                device::rsp_interface::write_regs2,
            ),
            a if a == MM_DPC_REGS >> 16 => (
                device::unmapped::read_mem_fast,
                device::rdp::read_regs_dpc,
                device::rdp::write_regs_dpc,
            ),
            a if a == MM_DPS_REGS >> 16 => (
                device::unmapped::read_mem_fast,
                device::rdp::read_regs_dps,
                device::rdp::write_regs_dps,
            ),
            a if a == MM_MI_REGS >> 16 => (
                device::unmapped::read_mem_fast,
                device::mi::read_regs,
                device::mi::write_regs,
            ),
            a if a == MM_VI_REGS >> 16 => (
                device::unmapped::read_mem_fast,
                device::vi::read_regs,
                device::vi::write_regs,
            ),
            a if a == MM_AI_REGS >> 16 => (
                device::unmapped::read_mem_fast,
                device::ai::read_regs,
                device::ai::write_regs,
            ),
            a if a == MM_PI_REGS >> 16 => (
                device::unmapped::read_mem_fast,
                device::pi::read_regs,
                device::pi::write_regs,
            ),
            a if a == MM_RI_REGS >> 16 => (
                device::unmapped::read_mem_fast,
                device::ri::read_regs,
                device::ri::write_regs,
            ),
            a if a == MM_SI_REGS >> 16 => (
                device::unmapped::read_mem_fast,
                device::si::read_regs,
                device::si::write_regs,
            ),
            a if (MM_DOM2_ADDR2 >> 16..=(MM_DOM2_ADDR2 + 0x1_FFFF) >> 16).contains(&a) => (
                device::unmapped::read_mem_fast,
                device::cart::sram::read_mem,
                device::cart::sram::write_mem,
            ),
            a if (MM_CART_ROM >> 16..=(MM_CART_ROM + 0x0FBF_FFFF) >> 16).contains(&a) => (
                device::cart::rom::read_mem_fast,
                device::cart::rom::read_mem,
                device::cart::rom::write_mem,
            ),
            a if a == MM_PIF_MEM >> 16 => (
                device::unmapped::read_mem_fast,
                device::pif::read_mem,
                device::pif::write_mem,
            ),
            _ => (
                device::unmapped::read_mem_fast,
                device::unmapped::read_mem,
                device::unmapped::write_mem,
            ),
        };
        mem.fast_read[i] = fr;
        mem.memory_map_read[i] = rd;
        mem.memory_map_write[i] = wr;
    }
}
