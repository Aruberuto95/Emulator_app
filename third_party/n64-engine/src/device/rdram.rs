use crate::device;

const RDRAM_MODE_REG: usize = 3;
pub const RDRAM_REGS_COUNT: usize = 10;
pub const RDRAM_MASK: usize = 0xFF_FFFF;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Rdram {
    pub mem: crate::ram::AlignedRam,
    pub size: u32,
    pub regs: [[u32; RDRAM_REGS_COUNT]; 4],
}

#[inline]
pub fn read_mem_fast(
    device: &device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    let a = address as usize & RDRAM_MASK;
    device
        .rdram
        .mem
        .get(a..a + 4)
        .map_or(0, |b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
pub fn read_mem(
    device: &mut device::Device,
    address: u64,
    access_size: device::memory::AccessSize,
) -> u32 {
    let sz = access_size as u64;
    if sz >= 4 {
        device::cop0::add_cycles(device, rdram_calculate_cycles(sz) / (sz / 4));
    }
    read_mem_fast(device, address, access_size)
}

#[inline]
pub fn write_mem(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let a = address as usize & RDRAM_MASK;
    let Some(dst) = device.rdram.mem.get_mut(a..a + 4) else {
        return;
    };
    let word = if mask == u32::MAX {
        value
    } else {
        let mut data = u32::from_ne_bytes([dst[0], dst[1], dst[2], dst[3]]);
        device::memory::masked_write_32(&mut data, value, mask);
        data
    };
    dst.copy_from_slice(&word.to_ne_bytes());
}

pub fn read_regs(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    device::cop0::add_cycles(device, 20);
    let chip_id = ((address >> 13) & 3) as usize;
    let reg = ((address & 0x3FF) >> 2) as usize;
    match reg {
        RDRAM_MODE_REG => device.rdram.regs[chip_id][reg] ^ 0xc0c0_c0c0,
        0x80 => 0, // Row, needed for libdragon
        r if r < RDRAM_REGS_COUNT => device.rdram.regs[chip_id][r],
        _ => 0,
    }
}

pub fn write_regs(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let chip_id = ((address >> 13) & 3) as usize;
    let reg = ((address & 0x3FF) >> 2) as usize;
    if reg < RDRAM_REGS_COUNT {
        device::memory::masked_write_32(&mut device.rdram.regs[chip_id][reg], value, mask);
    }
}

pub fn init(device: &mut device::Device) {
    device.rdram.mem = crate::ram::AlignedRam::new(device.rdram.size as usize);
    let size_bytes = device.rdram.size.to_ne_bytes();
    if let Some(dst) = device.rdram.mem.get_mut(0x318..0x31C) {
        dst.copy_from_slice(&size_bytes);
    }
    if let Some(dst) = device.rdram.mem.get_mut(0x3f0..0x3f4) {
        dst.copy_from_slice(&size_bytes);
    }
    device.ri.regs[device::ri::RI_MODE_REG] = 0x0e;
    device.ri.regs[device::ri::RI_CONFIG_REG] = 0x40;
}

#[inline]
pub fn rdram_calculate_cycles(length: u64) -> u64 {
    31 + (length / 3)
}
