use crate::device;

pub const RI_MODE_REG: usize = 0;
pub const RI_CONFIG_REG: usize = 1;
pub const RI_SELECT_REG: usize = 3;
pub const RI_REFRESH_REG: usize = 4;
pub const RI_REGS_COUNT: usize = 8;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Ri {
    pub regs: [u32; RI_REGS_COUNT],
    pub ram_init: bool,
}

pub fn read_regs(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    device::cop0::add_cycles(device, 20);
    let reg = ((address & 0xFFFF) >> 2) as usize;
    match reg {
        RI_SELECT_REG => {
            if !device.ri.ram_init {
                device::cop0::add_cycles(device, device.cpu.clock_rate / 2);
                device.ri.ram_init = true;
            }
            0x14
        }
        RI_REFRESH_REG => 0x0006_3634,
        r if r < RI_REGS_COUNT => device.ri.regs[r],
        _ => 0,
    }
}

pub fn write_regs(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let reg = ((address & 0xFFFF) >> 2) as usize;
    if reg >= RI_REGS_COUNT {
        return;
    }
    if reg == RI_SELECT_REG {
        device.ri.ram_init = false;
    }
    device::memory::masked_write_32(&mut device.ri.regs[reg], value, mask);
}
