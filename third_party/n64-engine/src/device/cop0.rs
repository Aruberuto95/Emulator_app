use crate::{device, savestates};

pub const COP0_INDEX_REG: usize = 0;
const COP0_RANDOM_REG: usize = 1;
pub const COP0_ENTRYLO0_REG: usize = 2;
pub const COP0_ENTRYLO1_REG: usize = 3;
pub const COP0_CONTEXT_REG: usize = 4;
pub const COP0_PAGEMASK_REG: usize = 5;
const COP0_WIRED_REG: usize = 6;
pub const COP0_BADVADDR_REG: usize = 8;
pub const COP0_COUNT_REG: usize = 9;
pub const COP0_ENTRYHI_REG: usize = 10;
const COP0_COMPARE_REG: usize = 11;
pub const COP0_STATUS_REG: usize = 12;
pub const COP0_CAUSE_REG: usize = 13;
pub const COP0_EPC_REG: usize = 14;
const COP0_PREVID_REG: usize = 15;
const COP0_CONFIG_REG: usize = 16;
pub const COP0_LLADDR_REG: usize = 17;
pub const COP0_XCONTEXT_REG: usize = 20;
pub const COP0_TAGLO_REG: usize = 28;
const COP0_ERROREPC_REG: usize = 30;
pub const COP0_REGS_COUNT: usize = 32;

pub const COP0_STATUS_IE: u64 = 1 << 0;
pub const COP0_STATUS_EXL: u64 = 1 << 1;
pub const COP0_STATUS_ERL: u64 = 1 << 2;
pub const COP0_STATUS_BEV: u64 = 1 << 22;
pub const COP0_STATUS_FR: u64 = 1 << 26;
pub const COP0_STATUS_CU1: u64 = 1 << 29;
pub const COP0_STATUS_CU2: u64 = 1 << 30;

pub const COP0_CAUSE_EXCCODE_MOD: u64 = 1 << 2;
pub const COP0_CAUSE_EXCCODE_TLBL: u64 = 2 << 2;
pub const COP0_CAUSE_EXCCODE_TLBS: u64 = 3 << 2;
pub const COP0_CAUSE_EXCCODE_SYS: u64 = 8 << 2;
pub const COP0_CAUSE_EXCCODE_BP: u64 = 9 << 2;
pub const COP0_CAUSE_EXCCODE_RI: u64 = 10 << 2;
pub const COP0_CAUSE_EXCCODE_CPU: u64 = 11 << 2;
pub const COP0_CAUSE_EXCCODE_TR: u64 = 13 << 2;
pub const COP0_CAUSE_EXCCODE_FPE: u64 = 15 << 2;
pub const COP0_CAUSE_IP2: u64 = 1 << 10;
pub const COP0_CAUSE_IP7: u64 = 1 << 15;
pub const COP0_CAUSE_BD: u64 = 1 << 31;
pub const COP0_CAUSE_CE1: u64 = 1 << 28;
pub const COP0_CAUSE_CE2: u64 = 1 << 29;
pub const COP0_CAUSE_IP_MASK: u64 = 0xFF00;
pub const COP0_CONTEXT_BADVPN2_MASK: u64 = 0x007F_FFF0;
pub const COP0_XCONTEXT_BADVPN2_MASK: u64 = 0x7FFF_FFF0;
pub const COP0_XCONTEXT_REGION_MASK: u64 = 0x1_8000_0000;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Cop0 {
    pub reg_latch: u64,
    pub regs: [u64; COP0_REGS_COUNT],
    pub reg_write_masks: [u64; COP0_REGS_COUNT],
    #[serde(skip, default = "savestates::default_instructions")]
    pub instrs: [fn(&mut device::Device, u32); 32],
    #[serde(skip, default = "savestates::default_instructions")]
    pub instrs2: [fn(&mut device::Device, u32); 32],
    #[serde(skip, default = "savestates::default_tlb_lut")]
    pub tlb_lut_r: Box<[device::tlb::TlbLut; 0x100000]>,
    #[serde(skip, default = "savestates::default_tlb_lut")]
    pub tlb_lut_w: Box<[device::tlb::TlbLut; 0x100000]>,
    pub tlb_entries: [device::tlb::TlbEntry; 32],
    pub is_event: bool,
    pub pending_compare_interrupt: bool,
}

fn mfc0(device: &mut device::Device, opcode: u32) {
    device.cpu.gpr[device::cpu_instructions::rt(opcode)] =
        device::cpu_instructions::se32(get_reg(device, device::cpu_instructions::rd(opcode)) as i32);
}
fn dmfc0(device: &mut device::Device, opcode: u32) {
    device.cpu.gpr[device::cpu_instructions::rt(opcode)] =
        get_reg(device, device::cpu_instructions::rd(opcode));
}
fn mtc0(device: &mut device::Device, opcode: u32) {
    set_reg(
        device,
        device::cpu_instructions::rd(opcode),
        device::cpu_instructions::se32(device.cpu.gpr[device::cpu_instructions::rt(opcode)] as i32),
    );
}
fn dmtc0(device: &mut device::Device, opcode: u32) {
    set_reg(
        device,
        device::cpu_instructions::rd(opcode),
        device.cpu.gpr[device::cpu_instructions::rt(opcode)],
    );
}
fn tlbr(device: &mut device::Device, _op: u32) {
    device::tlb::read(device, device.cpu.cop0.regs[COP0_INDEX_REG]);
}
fn tlbwi(device: &mut device::Device, _op: u32) {
    device::tlb::write(device, device.cpu.cop0.regs[COP0_INDEX_REG]);
}
fn tlbwr(device: &mut device::Device, _op: u32) {
    let random = get_random(device);
    device::tlb::write(device, random);
}
fn tlbp(device: &mut device::Device, _op: u32) {
    device::tlb::probe(device);
}
fn eret(device: &mut device::Device, _op: u32) {
    let status = device.cpu.cop0.regs[COP0_STATUS_REG];
    if status & COP0_STATUS_ERL != 0 {
        device.cpu.pc = device.cpu.cop0.regs[COP0_ERROREPC_REG];
        device.cpu.cop0.regs[COP0_STATUS_REG] = status & !COP0_STATUS_ERL;
    } else {
        device.cpu.pc = device.cpu.cop0.regs[COP0_EPC_REG];
        device.cpu.cop0.regs[COP0_STATUS_REG] = status & !COP0_STATUS_EXL;
    }
    device.cpu.branch_state.state = device::cpu::State::Exception;
    device.cpu.llbit = false;
    device::exceptions::check_pending_interrupts(device);
}
fn execute_cp0(device: &mut device::Device, opcode: u32) {
    device.cpu.cop0.instrs2[(opcode & 0x1F) as usize](device, opcode);
}
pub fn syscall(device: &mut device::Device, _op: u32) {
    device::exceptions::syscall_exception(device);
}
pub fn break_(device: &mut device::Device, _op: u32) {
    device::exceptions::break_exception(device);
}
pub fn reserved(device: &mut device::Device, _op: u32) {
    device::exceptions::reserved_exception(device, 0);
}

fn get_reg(device: &device::Device, index: usize) -> u64 {
    match index {
        COP0_COUNT_REG => device.cpu.cop0.regs[index] >> 1,
        COP0_RANDOM_REG => get_random(device),
        7 | 21..=25 | 31 => device.cpu.cop0.reg_latch,
        _ => device.cpu.cop0.regs[index],
    }
}

fn set_reg(device: &mut device::Device, index: usize, mut data: u64) {
    device.cpu.cop0.reg_latch = data;
    match index {
        COP0_COUNT_REG => {
            data = (data & 0xFFFF_FFFF) << 1;
            let old = device.cpu.cop0.regs[COP0_COUNT_REG];
            device::events::translate_events(device, old, data);
            device.cpu.cop0.regs[COP0_COUNT_REG] = data;
            return;
        }
        COP0_WIRED_REG => device.cpu.cop0.regs[COP0_RANDOM_REG] = 31,
        COP0_COMPARE_REG => {
            let current = (device.cpu.cop0.regs[COP0_COUNT_REG] >> 1) as u32;
            let diff = (data as u32).wrapping_sub(current);
            let delta = if diff == 0 {
                1u64 << 33
            } else {
                (diff as u64) << 1
            };
            device::events::create_event(device, device::events::EVENT_TYPE_COMPARE, delta);
            device.cpu.cop0.regs[COP0_CAUSE_REG] &= !COP0_CAUSE_IP7;
            device.cpu.cop0.pending_compare_interrupt = false;
        }
        COP0_STATUS_REG => {
            if data & COP0_STATUS_FR != device.cpu.cop0.regs[index] & COP0_STATUS_FR {
                device::cop1::set_fgr_registers(device, data);
            }
        }
        COP0_ENTRYHI_REG => {
            let old_asid = device.cpu.cop0.regs[COP0_ENTRYHI_REG] as u8;
            device::memory::masked_write_64(
                &mut device.cpu.cop0.regs[index],
                data,
                device.cpu.cop0.reg_write_masks[index],
            );
            let new_asid = device.cpu.cop0.regs[COP0_ENTRYHI_REG] as u8;
            device::tlb::on_asid_change(device, old_asid, new_asid);
            device::exceptions::check_pending_interrupts(device);
            return;
        }
        _ => {}
    }
    device::memory::masked_write_64(
        &mut device.cpu.cop0.regs[index],
        data,
        device.cpu.cop0.reg_write_masks[index],
    );
    device::exceptions::check_pending_interrupts(device);
}

pub fn compare_event(device: &mut device::Device) {
    device.cpu.cop0.pending_compare_interrupt = true;
    device::events::create_event_at(
        device,
        device::events::EVENT_TYPE_COMPARE,
        device.cpu.next_event_count.saturating_add(1u64 << 33),
    );
    device::exceptions::check_pending_interrupts(device);
}

#[inline]
fn get_random(device: &device::Device) -> u64 {
    let wired = device.cpu.cop0.regs[COP0_WIRED_REG];
    let count = device.cpu.cop0.regs[COP0_COUNT_REG];
    if wired > 31 {
        (u64::MAX - count) & 0x3F
    } else {
        (u64::MAX - count) % (32 - wired) + wired
    }
}

#[inline]
pub fn add_cycles(device: &mut device::Device, cycles: u64) {
    device.cpu.cop0.regs[COP0_COUNT_REG] =
        device.cpu.cop0.regs[COP0_COUNT_REG].wrapping_add(cycles);
}

pub fn map_instructions(device: &mut device::Device) {
    let mut instrs = [reserved as fn(&mut device::Device, u32); 32];
    for &(i, f) in &[
        (0, mfc0 as fn(&mut device::Device, u32)),
        (1, dmfc0),
        (4, mtc0),
        (5, dmtc0),
        (16, execute_cp0),
    ] {
        instrs[i] = f;
    }
    let mut instrs2 = [reserved as fn(&mut device::Device, u32); 32];
    for &(i, f) in &[
        (1, tlbr as fn(&mut device::Device, u32)),
        (2, tlbwi),
        (6, tlbwr),
        (8, tlbp),
        (24, eret),
    ] {
        instrs2[i] = f;
    }
    device.cpu.cop0.instrs = instrs;
    device.cpu.cop0.instrs2 = instrs2;
}

pub fn init(device: &mut device::Device) {
    device.cpu.cop0.reg_write_masks = [
        0x8000_003F, 0, 0x3FFF_FFFF, 0x3FFF_FFFF,
        0xFFFF_FFFF_FF80_0000, 0x01FF_E000, 0x3F, 0,
        0, u32::MAX as u64, 0xC000_00FF_FFFF_E0FF, u32::MAX as u64,
        0xFF57_FFFF, 0x0300, u64::MAX, 0,
        0x0F00_800F, 0xFFFF_FFFF, 0xFFFF_FFFB, 0x0F,
        0xFFFF_FFFE_0000_0000, 0, 0, 0,
        0, 0, 0xFF, 0,
        0x0FFF_FFC0, 0, u64::MAX, 0,
    ];
    map_instructions(device);
    let r = &mut device.cpu.cop0.regs;
    r[COP0_RANDOM_REG] = 0x1F;
    r[COP0_CONFIG_REG] = 0x7006_E460;
    r[COP0_STATUS_REG] = 0x0040_0004;
    r[COP0_PREVID_REG] = 0x0000_0B22;
    r[COP0_EPC_REG] = 0xFFFF_FFFF;
    r[COP0_ERROREPC_REG] = 0xFFFF_FFFF;
    r[COP0_BADVADDR_REG] = 0xFFFF_FFFF;
    r[COP0_CONTEXT_REG] = 0x007F_FFF0;
    device::events::create_event(device, device::events::EVENT_TYPE_COMPARE, 1u64 << 33);
}
