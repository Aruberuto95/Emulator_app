use crate::device;
use sha2::{Digest, Sha256};
use std::sync::Arc;

const CART_MASK: usize = 0xFFF_FFFF;

#[inline]
fn read_cart_word(rom: &[u8], address: usize) -> u32 {
    rom.get(address..address + 4)
        .map_or_else(
            || {
                let mut data = [0u8; 4];
                for (i, b) in data.iter_mut().enumerate() {
                    if let Some(&v) = rom.get(address + i) {
                        *b = v;
                    }
                }
                u32::from_be_bytes(data)
            },
            |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
        )
}

pub fn read_mem_fast(
    device: &device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    read_cart_word(&device.cart.rom, address as usize & CART_MASK)
}

pub fn read_mem(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    let cycles = device::pi::calculate_cycles(device, 1, 4);
    device::cop0::add_cycles(device, cycles);
    if device.pi.regs[device::pi::PI_STATUS_REG] & device::pi::PI_STATUS_IO_BUSY != 0 {
        device.cart.latch
    } else {
        read_cart_word(&device.cart.rom, address as usize & CART_MASK)
    }
}

pub fn write_mem(device: &mut device::Device, _address: u64, value: u32, mask: u32) {
    device.cart.latch = value & mask;
    device.pi.regs[device::pi::PI_STATUS_REG] |= device::pi::PI_STATUS_IO_BUSY;
    let cycles = device::pi::calculate_cycles(device, 1, 4);
    device::events::create_event(device, device::events::EVENT_TYPE_PI, cycles);
}

pub fn dma_read(
    device: &mut device::Device,
    _cart_addr: u32,
    _dram_addr: u32,
    length: u32,
) -> u64 {
    device::pi::calculate_cycles(device, 1, length)
}

// Cart ROM is big-endian; RDRAM is native-endian word-swapped on little-endian hosts.
pub fn dma_write(
    device: &mut device::Device,
    cart_addr: u32,
    dram_addr: u32,
    length: u32,
) -> u64 {
    let dram = dram_addr as usize & device::rdram::RDRAM_MASK;
    let cart = cart_addr as usize & CART_MASK;
    let len = length as usize;
    let rom = &*device.cart.rom;
    let mem = &mut *device.rdram.mem;

    if (dram & 3) == 0
        && (len & 3) == 0
        && dram.saturating_add(len) <= mem.len()
        && cart.saturating_add(len) <= rom.len()
    {
        for (dst, src) in mem[dram..dram + len]
            .chunks_exact_mut(4)
            .zip(rom[cart..cart + len].chunks_exact(4))
        {
            let word = u32::from_be_bytes([src[0], src[1], src[2], src[3]]);
            dst.copy_from_slice(&word.to_ne_bytes());
        }
    } else {
        let swap = device.byte_swap;
        for i in 0..len {
            if let Some(dst) = mem.get_mut((dram + i) ^ swap) {
                *dst = rom.get(cart + i).copied().unwrap_or(0);
            }
        }
    }
    device::pi::calculate_cycles(device, 1, length)
}

pub fn init(device: &mut device::Device, rom_file: Arc<[u8]>) {
    let now: chrono::DateTime<chrono::Local> = chrono::Local::now();
    device.cart.rtc_timestamp = now.naive_local().and_utc().timestamp();
    device.cart.pal = matches!(
        rom_file[0x3E],
        b'D' | b'F' | b'H' | b'I' | b'L' | b'P' | b'S' | b'U' | b'W' | b'X' | b'Y'
    );
    device.cart.rom = rom_file;
    set_cic(device);
    let mut id = String::from_utf8_lossy(&device.cart.rom[0x3B..0x3E]).into_owned();
    if id.contains('\0') {
        id = String::from("UNK");
    }
    device.ui.game_id = id;
}

fn set_cic(device: &mut device::Device) {
    let digest: [u8; 32] = Sha256::digest(&device.cart.rom[0x40..0x1000]).into();
    // CIC-NUS-6101, 6102, 6103, 6105, 6106, 5167 (defaults to 6102).
    const CIC_6103: [u8; 32] = [
        0xbf, 0x36, 0x20, 0xd3, 0x08, 0x17, 0x00, 0x70, 0x91, 0xeb, 0xe9, 0xbd, 0xdd, 0x1b, 0x88,
        0xc2, 0x3b, 0x8a, 0x00, 0x52, 0x17, 0x0b, 0x33, 0x09, 0xcd, 0xe5, 0xb6, 0xb4, 0x23, 0x8e,
        0x45, 0xe7,
    ];
    const CIC_6105: [u8; 32] = [
        0x04, 0xb7, 0xbc, 0x67, 0x17, 0xa9, 0xf0, 0xeb, 0x72, 0x4c, 0xf9, 0x27, 0xe7, 0x4a, 0xd3,
        0x87, 0x6c, 0x38, 0x1c, 0xbb, 0x28, 0x0d, 0x84, 0x17, 0x36, 0xfc, 0x5e, 0x55, 0x58, 0x0b,
        0x75, 0x6b,
    ];
    const CIC_6106: [u8; 32] = [
        0x36, 0xad, 0xc4, 0x01, 0x48, 0xaf, 0x56, 0xf0, 0xd7, 0x8c, 0xd5, 0x05, 0xeb, 0x6a, 0x90,
        0x11, 0x7d, 0x1f, 0xd6, 0xf1, 0x1c, 0x63, 0x09, 0xe5, 0x2e, 0xd3, 0x6b, 0xc4, 0xc6, 0xba,
        0x34, 0x0e,
    ];
    const CIC_5167: [u8; 32] = [
        0x53, 0xc0, 0x08, 0x8f, 0xb7, 0x77, 0x87, 0x0d, 0x0a, 0xf3, 0x2f, 0x02, 0x51, 0xe9, 0x64,
        0x03, 0x0e, 0x2e, 0x8b, 0x72, 0xe8, 0x30, 0xc2, 0x60, 0x42, 0xfd, 0x19, 0x11, 0x69, 0x50,
        0x8c, 0x05,
    ];
    device.cart.cic_seed = match digest {
        CIC_6103 => 0x78,
        CIC_6105 => 0x91,
        CIC_6106 => 0x85,
        CIC_5167 => 0xDD,
        _ => 0x3F,
    };
}
