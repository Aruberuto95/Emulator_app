use crate::device;

const SP_MEM_ADDR_REG: usize = 0;
const SP_DRAM_ADDR_REG: usize = 1;
const SP_RD_LEN_REG: usize = 2;
const SP_WR_LEN_REG: usize = 3;
pub const SP_STATUS_REG: usize = 4;
const SP_DMA_FULL_REG: usize = 5;
const SP_DMA_BUSY_REG: usize = 6;
const SP_SEMAPHORE_REG: usize = 7;
pub const SP_REGS_COUNT: usize = 8;

pub const SP_PC_REG: usize = 0;
pub const SP_REGS2_COUNT: usize = 2;

pub const SP_STATUS_HALT: u32 = 1 << 0;
const SP_STATUS_BROKE: u32 = 1 << 1;
const SP_STATUS_DMA_BUSY: u32 = 1 << 2;
const SP_STATUS_DMA_FULL: u32 = 1 << 3;
const SP_STATUS_SSTEP: u32 = 1 << 5;
const SP_STATUS_INTR_BREAK: u32 = 1 << 6;

const SP_CLR_HALT: u32 = 1 << 0;
pub const SP_SET_HALT: u32 = 1 << 1;
const SP_CLR_BROKE: u32 = 1 << 2;
const SP_CLR_INTR: u32 = 1 << 3;
const SP_SET_INTR: u32 = 1 << 4;

const RSP_MEM_MASK: usize = 0x1FFF;

#[derive(PartialEq, Copy, Clone, Default, serde::Serialize, serde::Deserialize)]
pub enum DmaDir {
    #[default]
    None,
    Write,
    Read,
}

#[derive(Copy, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct RspDma {
    pub dir: DmaDir,
    pub length: u32,
    pub memaddr: u32,
    pub dramaddr: u32,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Rsp {
    pub cpu: device::rsp_cpu::Cpu,
    pub regs: [u32; SP_REGS_COUNT],
    pub regs2: [u32; SP_REGS2_COUNT],
    #[serde(with = "serde_big_array::BigArray")]
    pub mem: [u8; 0x2000],
    pub fifo: [RspDma; 2],
    pub last_status_value: u32,
    pub run_after_dma: bool,
}

#[inline]
pub fn read_mem_fast(
    device: &device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    let a = address as usize & RSP_MEM_MASK;
    let m = &device.rsp.mem;
    u32::from_be_bytes([m[a], m[(a + 1) & RSP_MEM_MASK], m[(a + 2) & RSP_MEM_MASK], m[(a + 3) & RSP_MEM_MASK]])
}

pub fn read_mem(
    device: &mut device::Device,
    address: u64,
    access_size: device::memory::AccessSize,
) -> u32 {
    device::cop0::add_cycles(device, (access_size as u64 / 4).max(1));
    read_mem_fast(device, address, access_size)
}

pub fn write_mem(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let a = address as usize & RSP_MEM_MASK;
    let m = &mut device.rsp.mem;
    let mut data = u32::from_be_bytes([m[a], m[(a + 1) & RSP_MEM_MASK], m[(a + 2) & RSP_MEM_MASK], m[(a + 3) & RSP_MEM_MASK]]);
    device::memory::masked_write_32(&mut data, value, mask);
    let bytes = data.to_be_bytes();
    for i in 0..4 {
        m[(a + i) & RSP_MEM_MASK] = bytes[i];
    }
    if a & 0x1000 != 0 {
        let entry = device::rsp_cpu::decode_entry(device, data);
        device.rsp.cpu.instructions[(a & 0xFFF) / 4] = entry;
    }
}

fn do_dma(device: &mut device::Device, dma: RspDma) {
    let l = dma.length;
    let length = ((l & 0xFFF) | 7) + 1;
    let count = ((l >> 12) & 0xFF) + 1;
    let skip = (l >> 20) & 0xFF8;
    let mut mem_addr = dma.memaddr & 0xFF8;
    let mut dram_addr = dma.dramaddr & 0xFF_FFF8;
    let offset = (dma.memaddr & 0x1000) as usize;
    let rdram_mask = device::rdram::RDRAM_MASK as u32;

    for _ in 0..count {
        for _ in (0..length).step_by(4) {
            let m_off = offset + (mem_addr & 0xFFF) as usize;
            let d_off = (dram_addr & rdram_mask) as usize;
            if dma.dir == DmaDir::Read {
                let data = u32::from_be_bytes([
                    device.rsp.mem[m_off],
                    device.rsp.mem[m_off + 1],
                    device.rsp.mem[m_off + 2],
                    device.rsp.mem[m_off + 3],
                ]);
                if let Some(dst) = device.rdram.mem.get_mut(d_off..d_off + 4) {
                    dst.copy_from_slice(&data.to_ne_bytes());
                }
            } else {
                let data = device
                    .rdram
                    .mem
                    .get(d_off..d_off + 4)
                    .map_or(0, |b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]));
                device.rsp.mem[m_off..m_off + 4].copy_from_slice(&data.to_be_bytes());
                if offset != 0 {
                    let entry = device::rsp_cpu::decode_entry(device, data);
                    device.rsp.cpu.instructions[((mem_addr & 0xFFF) / 4) as usize] = entry;
                }
            }
            mem_addr = mem_addr.wrapping_add(4);
            dram_addr = dram_addr.wrapping_add(4);
        }
        dram_addr = dram_addr.wrapping_add(skip);
    }

    device.rsp.regs[SP_MEM_ADDR_REG] = (mem_addr & 0xFFF) + (dma.memaddr & 0x1000);
    device.rsp.regs[SP_DRAM_ADDR_REG] = dram_addr & rdram_mask;
    device.rsp.regs[SP_RD_LEN_REG] = 0xFF8;
    device.rsp.regs[SP_WR_LEN_REG] = 0xFF8;
    device::events::create_event(
        device,
        device::events::EVENT_TYPE_SPDMA,
        device::rdram::rdram_calculate_cycles((count * length) as u64) + 9,
    );
}

fn fifo_push(device: &mut device::Device, dir: DmaDir) {
    if device.rsp.regs[SP_DMA_FULL_REG] != 0 {
        return; // Hardware ignores writes when DMA FIFO is full.
    }
    let len_reg = if dir == DmaDir::Read {
        SP_WR_LEN_REG
    } else {
        SP_RD_LEN_REG
    };
    let entry = RspDma {
        dir,
        length: device.rsp.regs[len_reg],
        memaddr: device.rsp.regs[SP_MEM_ADDR_REG],
        dramaddr: device.rsp.regs[SP_DRAM_ADDR_REG],
    };
    if device.rsp.regs[SP_DMA_BUSY_REG] != 0 {
        device.rsp.fifo[1] = entry;
        device.rsp.regs[SP_DMA_FULL_REG] = 1;
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_DMA_FULL;
    } else {
        device.rsp.fifo[0] = entry;
        device.rsp.regs[SP_DMA_BUSY_REG] = 1;
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_DMA_BUSY;
        do_dma(device, entry);
    }
}

pub fn fifo_pop(device: &mut device::Device) {
    if device.rsp.regs[SP_DMA_FULL_REG] != 0 {
        let next = device.rsp.fifo[1];
        device.rsp.fifo[0] = next;
        device.rsp.regs[SP_DMA_FULL_REG] = 0;
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_DMA_FULL;
        do_dma(device, next);
    } else {
        device.rsp.regs[SP_DMA_BUSY_REG] = 0;
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_DMA_BUSY;
        if device.rsp.run_after_dma {
            device.rsp.run_after_dma = false;
            do_task(device);
        }
    }
}

pub fn read_regs(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    if !device.rsp.cpu.running {
        device::cop0::add_cycles(device, 20);
    }
    let reg = ((address & 0xFFFF) >> 2) as usize;
    match reg {
        SP_DMA_BUSY_REG | SP_DMA_FULL_REG => {
            if device.rsp.regs[reg] != 0 {
                device.rsp.cpu.sync_point = true;
            }
            device.rsp.regs[reg]
        }
        SP_STATUS_REG => {
            let value = device.rsp.regs[reg]
                & !(SP_STATUS_HALT | SP_STATUS_BROKE | SP_STATUS_INTR_BREAK);
            if (value == device.rsp.last_status_value && value != 0)
                || (value & (SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL) != 0)
            {
                device.rsp.cpu.sync_point = true;
            }
            device.rsp.last_status_value = value;
            device.rsp.regs[reg]
        }
        SP_SEMAPHORE_REG => {
            let value = device.rsp.regs[reg];
            if value == 1 {
                device.rsp.cpu.sync_point = true;
            }
            device.rsp.regs[reg] = 1;
            value
        }
        r if r < SP_REGS_COUNT => device.rsp.regs[r],
        _ => 0,
    }
}

pub fn write_regs(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let reg = ((address & 0xFFFF) >> 2) as usize;
    match reg {
        SP_STATUS_REG => update_sp_status(device, value),
        SP_RD_LEN_REG => {
            device::memory::masked_write_32(&mut device.rsp.regs[reg], value, mask);
            fifo_push(device, DmaDir::Write);
        }
        SP_WR_LEN_REG => {
            device::memory::masked_write_32(&mut device.rsp.regs[reg], value, mask);
            fifo_push(device, DmaDir::Read);
        }
        SP_SEMAPHORE_REG => device::memory::masked_write_32(&mut device.rsp.regs[reg], 0, mask),
        r if r < SP_REGS_COUNT => {
            device::memory::masked_write_32(&mut device.rsp.regs[r], value, mask);
        }
        _ => {}
    }
}

pub fn read_regs2(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    device::cop0::add_cycles(device, 20);
    let reg = ((address & 0xFFFF) >> 2) as usize;
    device.rsp.regs2.get(reg).copied().unwrap_or(0)
}

pub fn write_regs2(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let reg = ((address & 0xFFFF) >> 2) as usize;
    match reg {
        SP_PC_REG => {
            device::memory::masked_write_32(&mut device.rsp.regs2[reg], value & 0xFFC, mask);
        }
        r if r < SP_REGS2_COUNT => {
            device::memory::masked_write_32(&mut device.rsp.regs2[r], value, mask);
        }
        _ => {}
    }
}

fn update_sp_status(device: &mut device::Device, w: u32) {
    let was_halted = device.rsp.regs[SP_STATUS_REG] & SP_STATUS_HALT != 0;
    if w & SP_CLR_HALT != 0 && w & SP_SET_HALT == 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_HALT;
    }
    if w & SP_SET_HALT != 0 && w & SP_CLR_HALT == 0 {
        device::events::remove_event(device, device::events::EVENT_TYPE_SP);
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_HALT;
    }
    if w & SP_CLR_BROKE != 0 {
        device.rsp.regs[SP_STATUS_REG] &= !SP_STATUS_BROKE;
    }
    if w & SP_CLR_INTR != 0 && w & SP_SET_INTR == 0 {
        device::mi::clear_rcp_interrupt(device, device::mi::MI_INTR_SP);
    }
    if w & SP_SET_INTR != 0 && w & SP_CLR_INTR == 0 {
        device::mi::set_rcp_interrupt(device, device::mi::MI_INTR_SP);
    }
    // Single-step, intr-on-break, and signals 0..7 map to consecutive (clr, set) bit pairs.
    let status = &mut device.rsp.regs[SP_STATUS_REG];
    for i in 0..10u32 {
        let clr = 1u32 << (5 + i * 2);
        let set = clr << 1;
        let bit = if i == 0 {
            SP_STATUS_SSTEP
        } else {
            1u32 << (5 + i)
        };
        if w & clr != 0 && w & set == 0 {
            *status &= !bit;
        }
        if w & set != 0 && w & clr == 0 {
            *status |= bit;
        }
    }
    if *status & SP_STATUS_HALT == 0 && was_halted {
        device.rsp.cpu.broken = false;
        device.rsp.cpu.halted = false;
        do_task(device);
    }
}

fn do_task(device: &mut device::Device) {
    device.rsp.cpu.sync_point = false;
    device.rsp.last_status_value = 0;
    if device.rsp.regs[SP_DMA_BUSY_REG] == 1 {
        device.rsp.run_after_dma = true;
    } else {
        let timer = device::rsp_cpu::run(device);
        device::events::create_event(device, device::events::EVENT_TYPE_SP, timer);
    }
}

pub fn rsp_event(device: &mut device::Device) {
    if device.rsp.cpu.broken {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_HALT | SP_STATUS_BROKE;
        if device.rsp.regs[SP_STATUS_REG] & SP_STATUS_INTR_BREAK != 0 {
            device::mi::set_rcp_interrupt(device, device::mi::MI_INTR_SP);
        }
        return;
    }
    if device.rsp.cpu.halted {
        device.rsp.regs[SP_STATUS_REG] |= SP_STATUS_HALT;
        return;
    }
    do_task(device);
}

pub fn init(device: &mut device::Device) {
    device.rsp.regs[SP_STATUS_REG] = 1;
    device::rsp_cpu::init(device);
}
