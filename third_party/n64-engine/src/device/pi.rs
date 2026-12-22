use crate::device;

const PI_DRAM_ADDR_REG: usize = 0;
const PI_CART_ADDR_REG: usize = 1;
const PI_RD_LEN_REG: usize = 2;
const PI_WR_LEN_REG: usize = 3;
pub const PI_STATUS_REG: usize = 4;
const PI_BSD_DOM1_LAT_REG: usize = 5;
const PI_BSD_DOM1_PWD_REG: usize = 6;
const PI_BSD_DOM1_PGS_REG: usize = 7;
const PI_BSD_DOM1_RLS_REG: usize = 8;
const PI_BSD_DOM2_LAT_REG: usize = 9;
const PI_BSD_DOM2_PWD_REG: usize = 10;
const PI_BSD_DOM2_PGS_REG: usize = 11;
const PI_BSD_DOM2_RLS_REG: usize = 12;
pub const PI_REGS_COUNT: usize = 14;

const PI_STATUS_DMA_BUSY: u32 = 1 << 0;
pub const PI_STATUS_IO_BUSY: u32 = 1 << 1;
const PI_STATUS_INTERRUPT: u32 = 1 << 3;
const PI_STATUS_RESET: u32 = 1 << 0;
const PI_STATUS_CLR_INTR: u32 = 1 << 1;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Pi {
    pub regs: [u32; PI_REGS_COUNT],
}

pub fn read_regs(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    device::cop0::add_cycles(device, 20);
    let reg = ((address & 0xFFFF) >> 2) as usize;
    match reg {
        PI_WR_LEN_REG | PI_RD_LEN_REG => 0x7F,
        PI_CART_ADDR_REG => device.pi.regs[reg] & 0xFFFF_FFFE,
        PI_DRAM_ADDR_REG => device.pi.regs[reg] & 0xFF_FFFE,
        r if r < PI_REGS_COUNT => device.pi.regs[r],
        _ => 0,
    }
}

fn do_dma(device: &mut device::Device, is_write: bool) {
    let cart_addr = device.pi.regs[PI_CART_ADDR_REG] & !1;
    let dram_addr = device.pi.regs[PI_DRAM_ADDR_REG] & 0xFF_FFFE;
    let len_reg = if is_write { PI_WR_LEN_REG } else { PI_RD_LEN_REG };
    let mut length = (device.pi.regs[len_reg] & 0xFF_FFFF) + 1;

    // PI treats transfers <= 128 bytes specially (unaligned DMA quirk).
    if length >= 0x7F && (length & 1) != 0 {
        length += 1;
    }
    if is_write && length <= 0x80 {
        length = length.saturating_sub(dram_addr & 7);
    }

    let cycles = if (device::memory::MM_CART_ROM as u32..device::memory::MM_PIF_MEM as u32)
        .contains(&cart_addr)
    {
        if is_write {
            device::cart::rom::dma_write(device, cart_addr, dram_addr, length)
        } else {
            device::cart::rom::dma_read(device, cart_addr, dram_addr, length)
        }
    } else if (device::memory::MM_DOM2_ADDR2 as u32..device::memory::MM_CART_ROM as u32)
        .contains(&cart_addr)
    {
        if is_write {
            device::cart::sram::dma_write(device, cart_addr, dram_addr, length)
        } else {
            device::cart::sram::dma_read(device, cart_addr, dram_addr, length)
        }
    } else if is_write {
        unknown_dma_write(device, dram_addr, length)
    } else {
        calculate_cycles(device, 1, length)
    };

    device::events::create_event(device, device::events::EVENT_TYPE_PI, cycles);
    device.pi.regs[PI_DRAM_ADDR_REG] = device.pi.regs[PI_DRAM_ADDR_REG].wrapping_add(length + 7) & !7;
    device.pi.regs[PI_CART_ADDR_REG] = device.pi.regs[PI_CART_ADDR_REG].wrapping_add(length + 1) & !1;
    device.pi.regs[PI_STATUS_REG] |= PI_STATUS_DMA_BUSY;
}

pub fn write_regs(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let reg = ((address & 0xFFFF) >> 2) as usize;
    match reg {
        PI_RD_LEN_REG => {
            device::memory::masked_write_32(&mut device.pi.regs[reg], value, mask);
            do_dma(device, false);
        }
        PI_WR_LEN_REG => {
            device::memory::masked_write_32(&mut device.pi.regs[reg], value, mask);
            do_dma(device, true);
        }
        PI_STATUS_REG => {
            if value & mask & PI_STATUS_CLR_INTR != 0 {
                device.pi.regs[reg] &= !PI_STATUS_INTERRUPT;
                device::mi::clear_rcp_interrupt(device, device::mi::MI_INTR_PI);
            }
            if value & mask & PI_STATUS_RESET != 0 {
                device.pi.regs[PI_STATUS_REG] = 0;
            }
        }
        PI_BSD_DOM1_LAT_REG | PI_BSD_DOM1_PWD_REG | PI_BSD_DOM2_LAT_REG | PI_BSD_DOM2_PWD_REG => {
            device::memory::masked_write_32(&mut device.pi.regs[reg], value & 0xFF, mask);
        }
        PI_BSD_DOM1_PGS_REG | PI_BSD_DOM2_PGS_REG => {
            device::memory::masked_write_32(&mut device.pi.regs[reg], value & 0xF, mask);
        }
        PI_BSD_DOM1_RLS_REG | PI_BSD_DOM2_RLS_REG => {
            device::memory::masked_write_32(&mut device.pi.regs[reg], value & 0x3, mask);
        }
        r if r < PI_REGS_COUNT => {
            device::memory::masked_write_32(&mut device.pi.regs[r], value, mask);
        }
        _ => {}
    }
}

pub fn calculate_cycles(device: &mut device::Device, domain: i32, length: u32) -> u64 {
    let (lat_r, pwd_r, pgs_r, rls_r) = if domain == 2 {
        (PI_BSD_DOM2_LAT_REG, PI_BSD_DOM2_PWD_REG, PI_BSD_DOM2_PGS_REG, PI_BSD_DOM2_RLS_REG)
    } else {
        (PI_BSD_DOM1_LAT_REG, PI_BSD_DOM1_PWD_REG, PI_BSD_DOM1_PGS_REG, PI_BSD_DOM1_RLS_REG)
    };
    let latency = device.pi.regs[lat_r] as u64 + 1;
    let pulse_width = device.pi.regs[pwd_r] as u64 + 1;
    let release = device.pi.regs[rls_r] as u64 + 1;
    let page_shift = (device.pi.regs[pgs_r] & 0xF) + 2;
    let page_size = 1u64 << page_shift;
    let len = length as u64;
    let pages = len.saturating_add(page_size - 1) >> page_shift;
    let rcp_cycles = (19 + latency).saturating_mul(pages)
        + (pulse_width + release).saturating_mul(len) / 2
        + (device::next_rng(&mut device.rng) & 0xF);
    // Convert RCP clock to CPU clock (1.5x).
    rcp_cycles + (rcp_cycles >> 1)
}

pub fn dma_event(device: &mut device::Device) {
    device.pi.regs[PI_STATUS_REG] &= !(PI_STATUS_DMA_BUSY | PI_STATUS_IO_BUSY);
    device.pi.regs[PI_STATUS_REG] |= PI_STATUS_INTERRUPT;
    device::mi::set_rcp_interrupt(device, device::mi::MI_INTR_PI);
}

fn unknown_dma_write(device: &mut device::Device, dram_addr: u32, length: u32) -> u64 {
    let start = dram_addr as usize & device::rdram::RDRAM_MASK;
    for i in 0..length as usize {
        if let Some(b) = device.rdram.mem.get_mut((start + i) ^ device.byte_swap) {
            *b = 0;
        }
    }
    calculate_cycles(device, 1, length)
}
