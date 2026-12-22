use crate::device;

const MI_INIT_MODE_REG: usize = 0;
const MI_VERSION_REG: usize = 1;
pub const MI_INTR_REG: usize = 2;
pub const MI_INTR_MASK_REG: usize = 3;
pub const MI_REGS_COUNT: usize = 4;

pub const MI_INTR_SP: u32 = 1 << 0;
pub const MI_INTR_SI: u32 = 1 << 1;
pub const MI_INTR_AI: u32 = 1 << 2;
pub const MI_INTR_VI: u32 = 1 << 3;
pub const MI_INTR_PI: u32 = 1 << 4;
pub const MI_INTR_DP: u32 = 1 << 5;

const MI_INIT_LENGTH_MASK: u32 = 0x7F;
const MI_CLR_DP_INTR: u32 = 1 << 11;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Mi {
    pub regs: [u32; MI_REGS_COUNT],
}

#[inline]
fn apply_bit_pairs(dst: &mut u32, w: u32, pairs: &[(u32, u32, u32)]) {
    for &(clr, set, flag) in pairs {
        if w & clr != 0 {
            *dst &= !flag;
        }
        if w & set != 0 {
            *dst |= flag;
        }
    }
}

pub fn read_regs(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    device::cop0::add_cycles(device, 20);
    let reg = ((address & 0xFFFF) >> 2) as usize;
    device.mi.regs.get(reg).copied().unwrap_or(0)
}

pub fn write_regs(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let reg = ((address & 0xFFFF) >> 2) as usize;
    match reg {
        MI_INIT_MODE_REG => {
            let mode = &mut device.mi.regs[MI_INIT_MODE_REG];
            *mode = (*mode & !MI_INIT_LENGTH_MASK) | (value & MI_INIT_LENGTH_MASK);
            apply_bit_pairs(
                mode,
                value,
                &[
                    (1 << 7, 1 << 8, 1 << 7),   // init mode
                    (1 << 9, 1 << 10, 1 << 8),  // ebus mode
                    (1 << 12, 1 << 13, 1 << 9), // rdram mode
                ],
            );
            if value & MI_CLR_DP_INTR != 0 {
                clear_rcp_interrupt(device, MI_INTR_DP);
            }
        }
        MI_INTR_MASK_REG => {
            apply_bit_pairs(
                &mut device.mi.regs[MI_INTR_MASK_REG],
                value,
                &[
                    (1 << 0, 1 << 1, MI_INTR_SP),
                    (1 << 2, 1 << 3, MI_INTR_SI),
                    (1 << 4, 1 << 5, MI_INTR_AI),
                    (1 << 6, 1 << 7, MI_INTR_VI),
                    (1 << 8, 1 << 9, MI_INTR_PI),
                    (1 << 10, 1 << 11, MI_INTR_DP),
                ],
            );
        }
        r if r < MI_REGS_COUNT => {
            device::memory::masked_write_32(&mut device.mi.regs[r], value, mask);
        }
        _ => return,
    }
    if device.mi.regs[MI_INTR_REG] & device.mi.regs[MI_INTR_MASK_REG] == 0 {
        device.cpu.cop0.regs[device::cop0::COP0_CAUSE_REG] &= !device::cop0::COP0_CAUSE_IP2;
    }
    device::exceptions::check_pending_interrupts(device);
}

pub fn clear_rcp_interrupt(device: &mut device::Device, interrupt: u32) {
    device.mi.regs[MI_INTR_REG] &= !interrupt;
    if device.mi.regs[MI_INTR_REG] & device.mi.regs[MI_INTR_MASK_REG] == 0 {
        device.cpu.cop0.regs[device::cop0::COP0_CAUSE_REG] &= !device::cop0::COP0_CAUSE_IP2;
    }
}

pub fn set_rcp_interrupt(device: &mut device::Device, interrupt: u32) {
    device.mi.regs[MI_INTR_REG] |= interrupt;
    device::exceptions::check_pending_interrupts(device);
}

pub fn init(device: &mut device::Device) {
    device.mi.regs[MI_VERSION_REG] = 0x0202_0102;
}
