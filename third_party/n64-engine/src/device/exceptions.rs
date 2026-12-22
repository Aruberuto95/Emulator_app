use crate::device;

pub fn check_pending_interrupts(device: &mut device::Device) {
    let status = device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG];
    if (status
        & (device::cop0::COP0_STATUS_IE
            | device::cop0::COP0_STATUS_EXL
            | device::cop0::COP0_STATUS_ERL))
        != device::cop0::COP0_STATUS_IE
    {
        return;
    }
    let cause = &mut device.cpu.cop0.regs[device::cop0::COP0_CAUSE_REG];
    if device.mi.regs[device::mi::MI_INTR_REG] & device.mi.regs[device::mi::MI_INTR_MASK_REG] != 0 {
        *cause |= device::cop0::COP0_CAUSE_IP2;
    } else {
        *cause &= !device::cop0::COP0_CAUSE_IP2;
    }
    if device.cpu.cop0.pending_compare_interrupt {
        *cause |= device::cop0::COP0_CAUSE_IP7;
        device.cpu.cop0.pending_compare_interrupt = false;
    }
    if (status & *cause & device::cop0::COP0_CAUSE_IP_MASK) == 0 {
        return;
    }
    if device.cpu.cop0.is_event {
        interrupt_exception(device);
    } else {
        device::events::create_event(device, device::events::EVENT_TYPE_INT, 0);
    }
}

#[inline]
fn set_cause_exc(device: &mut device::Device, code: u64) {
    let cause = &mut device.cpu.cop0.regs[device::cop0::COP0_CAUSE_REG];
    *cause = (*cause & device::cop0::COP0_CAUSE_IP_MASK) | code;
}

pub fn interrupt_exception(device: &mut device::Device) {
    exception_general(device, 0x180);
}
pub fn floating_point_exception(device: &mut device::Device) {
    set_cause_exc(device, device::cop0::COP0_CAUSE_EXCCODE_FPE);
    exception_general(device, 0x180);
}
pub fn trap_exception(device: &mut device::Device) {
    set_cause_exc(device, device::cop0::COP0_CAUSE_EXCCODE_TR);
    exception_general(device, 0x180);
}
pub fn syscall_exception(device: &mut device::Device) {
    set_cause_exc(device, device::cop0::COP0_CAUSE_EXCCODE_SYS);
    exception_general(device, 0x180);
}
pub fn break_exception(device: &mut device::Device) {
    set_cause_exc(device, device::cop0::COP0_CAUSE_EXCCODE_BP);
    exception_general(device, 0x180);
}
pub fn reserved_exception(device: &mut device::Device, cop: u64) {
    set_cause_exc(device, device::cop0::COP0_CAUSE_EXCCODE_RI | cop);
    exception_general(device, 0x180);
}
pub fn cop_unusable_exception(device: &mut device::Device, cop: u64) {
    set_cause_exc(device, device::cop0::COP0_CAUSE_EXCCODE_CPU | cop);
    exception_general(device, 0x180);
}

pub fn tlb_miss_exception(
    device: &mut device::Device,
    address: u64,
    access_type: device::memory::AccessType,
) {
    let code = if access_type == device::memory::AccessType::Read {
        device::cop0::COP0_CAUSE_EXCCODE_TLBL
    } else {
        device::cop0::COP0_CAUSE_EXCCODE_TLBS
    };
    set_cause_exc(device, code);
    let current_asid = device.cpu.cop0.regs[device::cop0::COP0_ENTRYHI_REG] as u8;
    let region = (address >> 62) as u8;
    let addr32 = address & 0xFFFF_FFFF;
    let aligned = addr32 & !3;

    device.cpu.cop0.regs[device::cop0::COP0_BADVADDR_REG] = address;
    device::memory::masked_write_64(
        &mut device.cpu.cop0.regs[device::cop0::COP0_CONTEXT_REG],
        address >> 9,
        device::cop0::COP0_CONTEXT_BADVPN2_MASK,
    );
    device::memory::masked_write_64(
        &mut device.cpu.cop0.regs[device::cop0::COP0_XCONTEXT_REG],
        address >> 9,
        device::cop0::COP0_XCONTEXT_BADVPN2_MASK,
    );
    device::memory::masked_write_64(
        &mut device.cpu.cop0.regs[device::cop0::COP0_XCONTEXT_REG],
        address >> 31,
        device::cop0::COP0_XCONTEXT_REGION_MASK,
    );
    device::memory::masked_write_64(
        &mut device.cpu.cop0.regs[device::cop0::COP0_ENTRYHI_REG],
        address,
        0xFFFFE000,
    );

    let mut vector_offset = 0x180;
    let mut valid = true;
    for entry in &device.cpu.cop0.tlb_entries {
        if entry.region != region || (entry.g == 0 && entry.asid != current_asid) {
            continue;
        }
        if aligned >= entry.start_even && aligned <= entry.end_even {
            valid = entry.v_even != 0;
            if valid && access_type == device::memory::AccessType::Write && entry.d_even == 0 {
                set_cause_exc(device, device::cop0::COP0_CAUSE_EXCCODE_MOD);
                valid = false;
            }
            break;
        }
        if aligned >= entry.start_odd && aligned <= entry.end_odd {
            valid = entry.v_odd != 0;
            if valid && access_type == device::memory::AccessType::Write && entry.d_odd == 0 {
                set_cause_exc(device, device::cop0::COP0_CAUSE_EXCCODE_MOD);
                valid = false;
            }
            break;
        }
    }

    if device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] & device::cop0::COP0_STATUS_EXL == 0
        && valid
    {
        vector_offset = 0;
    }
    exception_general(device, vector_offset);
}

fn exception_general(device: &mut device::Device, vector_offset: u32) {
    if device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] & device::cop0::COP0_STATUS_EXL == 0 {
        device.cpu.cop0.regs[device::cop0::COP0_EPC_REG] = device.cpu.pc;
        if device::cpu::in_delay_slot(device) {
            device.cpu.cop0.regs[device::cop0::COP0_CAUSE_REG] |= device::cop0::COP0_CAUSE_BD;
            device.cpu.cop0.regs[device::cop0::COP0_EPC_REG] =
                device.cpu.cop0.regs[device::cop0::COP0_EPC_REG].wrapping_sub(4);
        } else {
            device.cpu.cop0.regs[device::cop0::COP0_CAUSE_REG] &= !device::cop0::COP0_CAUSE_BD;
        }
    }
    device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] |= device::cop0::COP0_STATUS_EXL;
    let base = if device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] & device::cop0::COP0_STATUS_BEV
        == 0
    {
        0x8000_0000
    } else {
        0xBFC0_0200
    };
    device.cpu.pc = device::cpu_instructions::se32((base + vector_offset) as i32);
    device.cpu.branch_state.state = device::cpu::State::Exception;
    device::cop0::add_cycles(device, 2);
}
