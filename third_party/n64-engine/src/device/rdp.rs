use crate::{device, ui};

pub const DPC_START_REG: usize = 0;
pub const DPC_END_REG: usize = 1;
pub const DPC_CURRENT_REG: usize = 2;
pub const DPC_STATUS_REG: usize = 3;
const DPC_CLOCK_REG: usize = 4;
const DPC_BUFBUSY_REG: usize = 5;
const DPC_PIPEBUSY_REG: usize = 6;
const DPC_TMEM_REG: usize = 7;
pub const DPC_REGS_COUNT: usize = 8;
pub const DPS_REGS_COUNT: usize = 4;

const DPC_STATUS_XBUS_DMEM_DMA: u32 = 1 << 0;
const DPC_STATUS_FREEZE: u32 = 1 << 1;
const DPC_STATUS_FLUSH: u32 = 1 << 2;
const DPC_STATUS_START_GCLK: u32 = 1 << 3;
const DPC_STATUS_TMEM_BUSY: u32 = 1 << 4;
const DPC_STATUS_PIPE_BUSY: u32 = 1 << 5;
const DPC_STATUS_CMD_BUSY: u32 = 1 << 6;
const DPC_STATUS_CBUF_READY: u32 = 1 << 7;
const DPC_STATUS_START_VALID: u32 = 1 << 10;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Rdp {
    pub regs_dpc: [u32; DPC_REGS_COUNT],
    pub regs_dps: [u32; DPS_REGS_COUNT],
    pub wait_frozen: bool,
    pub last_status_value: u32,
}

pub fn read_regs_dpc(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    if !device.rsp.cpu.running {
        device::cop0::add_cycles(device, 20);
    }
    let reg = ((address & 0xFFFF) >> 2) as usize;
    match reg {
        DPC_STATUS_REG => {
            let value = device.rdp.regs_dpc[reg] & (DPC_STATUS_PIPE_BUSY | DPC_STATUS_CMD_BUSY);
            if value == device.rdp.last_status_value && value != 0 {
                device.rsp.cpu.sync_point = true;
            }
            device.rdp.last_status_value = value;
            device.rdp.regs_dpc[reg]
        }
        DPC_CLOCK_REG => 0xFF_FFFF, // Needed for JFG
        DPC_CURRENT_REG => {
            if device.rdp.wait_frozen {
                device.rsp.cpu.sync_point = true;
            }
            device.rdp.regs_dpc[reg]
        }
        r if r < DPC_REGS_COUNT => device.rdp.regs_dpc[r],
        _ => 0,
    }
}

pub fn write_regs_dpc(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let reg = ((address & 0xFFFF) >> 2) as usize;
    match reg {
        DPC_CURRENT_REG | DPC_CLOCK_REG | DPC_BUFBUSY_REG | DPC_PIPEBUSY_REG | DPC_TMEM_REG => {}
        DPC_STATUS_REG => update_dpc_status(device, value & mask),
        DPC_START_REG => {
            if (device.rdp.regs_dpc[DPC_STATUS_REG] & DPC_STATUS_START_VALID) == 0 {
                device::memory::masked_write_32(
                    &mut device.rdp.regs_dpc[reg],
                    value & 0xFF_FFF8,
                    mask,
                );
            }
            device.rdp.regs_dpc[DPC_STATUS_REG] |= DPC_STATUS_START_VALID;
        }
        DPC_END_REG => {
            device::memory::masked_write_32(&mut device.rdp.regs_dpc[reg], value & 0xFF_FFF8, mask);
            if (device.rdp.regs_dpc[DPC_STATUS_REG] & DPC_STATUS_START_VALID) != 0 {
                device.rdp.regs_dpc[DPC_CURRENT_REG] = device.rdp.regs_dpc[DPC_START_REG];
                device.rdp.regs_dpc[DPC_STATUS_REG] &= !DPC_STATUS_START_VALID;
            }
            if device.rdp.regs_dpc[DPC_STATUS_REG] & DPC_STATUS_FREEZE == 0 {
                run_rdp(device);
            } else {
                device.rdp.wait_frozen = true;
            }
        }
        r if r < DPC_REGS_COUNT => {
            device::memory::masked_write_32(&mut device.rdp.regs_dpc[r], value, mask);
        }
        _ => {}
    }
}

fn run_rdp(device: &mut device::Device) {
    let timer = ui::video::process_rdp_list(device);
    device.rdp.regs_dpc[DPC_STATUS_REG] |=
        DPC_STATUS_START_GCLK | DPC_STATUS_PIPE_BUSY | DPC_STATUS_CMD_BUSY;
    device.rdp.regs_dpc[DPC_PIPEBUSY_REG] = 0xFF_FFFF;
    if timer != 0 {
        device::events::create_event(device, device::events::EVENT_TYPE_DP, timer);
    }
}

pub fn read_regs_dps(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    device::cop0::add_cycles(device, 20);
    let reg = ((address & 0xFFFF) >> 2) as usize;
    device.rdp.regs_dps.get(reg).copied().unwrap_or(0)
}

pub fn write_regs_dps(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let reg = ((address & 0xFFFF) >> 2) as usize;
    if reg < DPS_REGS_COUNT {
        device::memory::masked_write_32(&mut device.rdp.regs_dps[reg], value, mask);
    }
}

fn update_dpc_status(device: &mut device::Device, w: u32) {
    let regs = &mut device.rdp.regs_dpc;
    for (clr, set, flag) in [
        (1 << 0, 1 << 1, DPC_STATUS_XBUS_DMEM_DMA),
        (1 << 2, 1 << 3, DPC_STATUS_FREEZE),
        (1 << 4, 1 << 5, DPC_STATUS_FLUSH),
    ] {
        if w & clr != 0 {
            regs[DPC_STATUS_REG] &= !flag;
        }
        if w & set != 0 {
            regs[DPC_STATUS_REG] |= flag;
        }
    }
    if w & (1 << 6) != 0 {
        regs[DPC_STATUS_REG] &= !DPC_STATUS_TMEM_BUSY;
        regs[DPC_TMEM_REG] = 0;
    }
    if w & (1 << 7) != 0 {
        regs[DPC_STATUS_REG] &= !DPC_STATUS_PIPE_BUSY;
        regs[DPC_PIPEBUSY_REG] = 0;
    }
    if w & (1 << 8) != 0 {
        regs[DPC_STATUS_REG] &= !DPC_STATUS_CMD_BUSY;
        regs[DPC_BUFBUSY_REG] = 0;
    }
    if w & (1 << 9) != 0 {
        regs[DPC_CLOCK_REG] = 0;
    }
    if (w & (1 << 2) != 0) && (regs[DPC_STATUS_REG] & DPC_STATUS_FREEZE == 0) && device.rdp.wait_frozen {
        device.rdp.wait_frozen = false;
        run_rdp(device);
    }
}

pub fn init(device: &mut device::Device) {
    device.rdp.regs_dpc[DPC_STATUS_REG] |=
        DPC_STATUS_START_GCLK | DPC_STATUS_PIPE_BUSY | DPC_STATUS_CBUF_READY;
    device.rdp.regs_dpc[DPC_PIPEBUSY_REG] = 0xFF_FFFF;
}

pub fn rdp_interrupt_event(device: &mut device::Device) {
    // Ensure queued GPU writes reach RDRAM before DP interrupt exposes them.
    ui::video::sync_rdp(&mut device.ui);
    device.rdp.regs_dpc[DPC_STATUS_REG] &=
        !(DPC_STATUS_START_GCLK | DPC_STATUS_PIPE_BUSY | DPC_STATUS_CMD_BUSY);
    device::mi::set_rcp_interrupt(device, device::mi::MI_INTR_DP);
}
