use crate::device;

const SI_DRAM_ADDR_REG: usize = 0;
const SI_PIF_ADDR_RD64B_REG: usize = 1;
const SI_PIF_ADDR_WR64B_REG: usize = 4;
pub const SI_STATUS_REG: usize = 6;
pub const SI_REGS_COUNT: usize = 7;

pub const SI_STATUS_DMA_BUSY: u32 = 1 << 0;
pub const SI_STATUS_IO_BUSY: u32 = 1 << 1;
const SI_STATUS_INTERRUPT: u32 = 1 << 12;

#[derive(PartialEq, serde::Serialize, serde::Deserialize)]
pub enum DmaDir {
    None,
    Write,
    Read,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Si {
    pub regs: [u32; SI_REGS_COUNT],
    pub dma_dir: DmaDir,
}

pub fn read_regs(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    device::cop0::add_cycles(device, 20);
    let reg = ((address & 0xFFFF) >> 2) as usize;
    device.si.regs.get(reg).copied().unwrap_or(0)
}

fn dma_read(device: &mut device::Device) {
    device.si.dma_dir = DmaDir::Read;
    let duration = device::pif::update_pif_ram(device);
    device.si.regs[SI_STATUS_REG] |= SI_STATUS_DMA_BUSY;
    let length = duration + (device::next_rng(&mut device.rng) & 0xFF);
    device::events::create_event(device, device::events::EVENT_TYPE_SI, length);
}

fn dma_write(device: &mut device::Device) {
    device.si.dma_dir = DmaDir::Write;
    copy_pif_rdram(device);
    device.si.regs[SI_STATUS_REG] |= SI_STATUS_DMA_BUSY;
    let length = 6000 + (device::next_rng(&mut device.rng) & 0xFF);
    device::events::create_event(device, device::events::EVENT_TYPE_SI, length);
}

pub fn write_regs(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let reg = ((address & 0xFFFF) >> 2) as usize;
    match reg {
        SI_STATUS_REG => {
            device.si.regs[reg] &= !SI_STATUS_INTERRUPT;
            device::mi::clear_rcp_interrupt(device, device::mi::MI_INTR_SI);
        }
        SI_PIF_ADDR_RD64B_REG => dma_read(device),
        SI_PIF_ADDR_WR64B_REG => dma_write(device),
        r if r < SI_REGS_COUNT => {
            device::memory::masked_write_32(&mut device.si.regs[r], value, mask);
        }
        _ => {}
    }
}

// RDRAM is in native-endian word format; PIF memory is big-endian.
fn copy_pif_rdram(device: &mut device::Device) {
    let dram_addr = device.si.regs[SI_DRAM_ADDR_REG] as usize & device::rdram::RDRAM_MASK;
    match device.si.dma_dir {
        DmaDir::Write => {
            for i in (0..device::pif::PIF_RAM_SIZE).step_by(4) {
                let data = device
                    .rdram
                    .mem
                    .get(dram_addr + i..dram_addr + i + 4)
                    .map_or(0, |b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]));
                device.pif.ram[i..i + 4].copy_from_slice(&data.to_be_bytes());
            }
        }
        DmaDir::Read => {
            for i in (0..device::pif::PIF_RAM_SIZE).step_by(4) {
                let data = u32::from_be_bytes([
                    device.pif.ram[i],
                    device.pif.ram[i + 1],
                    device.pif.ram[i + 2],
                    device.pif.ram[i + 3],
                ]);
                if let Some(dst) = device.rdram.mem.get_mut(dram_addr + i..dram_addr + i + 4) {
                    dst.copy_from_slice(&data.to_ne_bytes());
                }
            }
        }
        DmaDir::None => {}
    }
}

pub fn dma_event(device: &mut device::Device) {
    match device.si.dma_dir {
        DmaDir::Write => device::pif::process_ram(device),
        DmaDir::Read => copy_pif_rdram(device),
        DmaDir::None => return,
    }
    device.si.dma_dir = DmaDir::None;
    device.si.regs[SI_STATUS_REG] &= !(SI_STATUS_DMA_BUSY | SI_STATUS_IO_BUSY);
    device.si.regs[SI_STATUS_REG] |= SI_STATUS_INTERRUPT;
    device::mi::set_rcp_interrupt(device, device::mi::MI_INTR_SI);
}
