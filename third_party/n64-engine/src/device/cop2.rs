use crate::{device, savestates};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Cop2 {
    #[serde(skip, default = "savestates::default_instructions")]
    pub instrs: [fn(&mut device::Device, u32); 32],
    pub reg_latch: u64,
}

macro_rules! cu2_guard {
    ($device:expr) => {
        if $device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] & device::cop0::COP0_STATUS_CU2 == 0
        {
            return device::exceptions::cop_unusable_exception($device, device::cop0::COP0_CAUSE_CE2);
        }
    };
}

fn read32(device: &mut device::Device, opcode: u32) {
    cu2_guard!(device);
    device.cpu.gpr[device::cpu_instructions::rt(opcode)] =
        device::cpu_instructions::se32(device.cpu.cop2.reg_latch as i32);
}
fn read64(device: &mut device::Device, opcode: u32) {
    cu2_guard!(device);
    device.cpu.gpr[device::cpu_instructions::rt(opcode)] = device.cpu.cop2.reg_latch;
}
fn write_latch(device: &mut device::Device, opcode: u32) {
    cu2_guard!(device);
    device.cpu.cop2.reg_latch = device.cpu.gpr[device::cpu_instructions::rt(opcode)];
}
pub fn reserved(device: &mut device::Device, _opcode: u32) {
    cu2_guard!(device);
    device::exceptions::reserved_exception(device, device::cop0::COP0_CAUSE_CE2);
}

pub fn map_instructions(device: &mut device::Device) {
    let mut instrs = [reserved as fn(&mut device::Device, u32); 32];
    instrs[0] = read32;
    instrs[1] = read64;
    instrs[2] = read32;
    instrs[4] = write_latch;
    instrs[5] = write_latch;
    instrs[6] = write_latch;
    device.cpu.cop2.instrs = instrs;
}

pub fn init(device: &mut device::Device) {
    map_instructions(device);
}
