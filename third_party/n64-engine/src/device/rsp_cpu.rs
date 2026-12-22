use crate::{device, savestates};
use std::arch::x86_64::*;

#[repr(C, align(16))]
pub struct AlignedShuffle(pub [u8; 16]);

pub const SHUFFLE: [AlignedShuffle; 16] = [
    AlignedShuffle([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),
    AlignedShuffle([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),
    AlignedShuffle([2, 3, 2, 3, 6, 7, 6, 7, 10, 11, 10, 11, 14, 15, 14, 15]),
    AlignedShuffle([0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13]),
    AlignedShuffle([6, 7, 6, 7, 6, 7, 6, 7, 14, 15, 14, 15, 14, 15, 14, 15]),
    AlignedShuffle([4, 5, 4, 5, 4, 5, 4, 5, 12, 13, 12, 13, 12, 13, 12, 13]),
    AlignedShuffle([2, 3, 2, 3, 2, 3, 2, 3, 10, 11, 10, 11, 10, 11, 10, 11]),
    AlignedShuffle([0, 1, 0, 1, 0, 1, 0, 1, 8, 9, 8, 9, 8, 9, 8, 9]),
    AlignedShuffle([14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15]),
    AlignedShuffle([12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13]),
    AlignedShuffle([10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11]),
    AlignedShuffle([8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9]),
    AlignedShuffle([6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7]),
    AlignedShuffle([4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5]),
    AlignedShuffle([2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3]),
    AlignedShuffle([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]),
];

pub const RECIPROCALS: [u16; 512] = {
    let mut table = [0u16; 512];
    table[0] = u16::MAX;
    let mut i = 1;
    while i < 512 {
        let b = (1u64 << 34) / (i + 512) as u64;
        table[i] = ((b + 1) >> 8) as u16;
        i += 1;
    }
    table
};

pub const INVERSE_SQUARE_ROOTS: [u16; 512] = {
    let mut table = [0u16; 512];
    let mut i = 0;
    while i < 512 {
        let shift = i & 1;
        let a = ((i + 512) >> shift) as u128;
        let mut b = (((1u128 << 44) - 1) / a).isqrt();
        while a * (b + 1) * (b + 1) < (1u128 << 44) {
            b += 1;
        }
        table[i] = (b >> 1) as u16;
        i += 1;
    }
    table
};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct BranchState {
    pub state: device::cpu::State,
    pub pc: u32,
}

#[derive(Copy, Clone)]
pub struct Instructions {
    pub func: unsafe fn(&mut device::Device, u32),
    pub opcode: u32,
    pub is_vu: bool,
}

#[derive(PartialEq, Copy, Clone, serde::Serialize, serde::Deserialize)]
pub enum InstructionType {
    Su,
    Vu,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Cpu {
    #[serde(skip, default = "savestates::default_rsp_instructions")]
    pub instructions: [Instructions; 0x1000 / 4],
    pub last_instruction_type: InstructionType,
    pub instruction_type: InstructionType,
    pub pipeline_full: bool,
    pub branch_state: BranchState,
    pub broken: bool,
    pub running: bool,
    pub halted: bool,
    pub sync_point: bool,
    pub cycle_counter: u64,
    pub gpr: [u32; 32],
    #[serde(
        serialize_with = "savestates::serialize_m128i_array",
        deserialize_with = "savestates::deserialize_m128i_array"
    )]
    pub vpr: [__m128i; 32],
    #[serde(serialize_with = "savestates::serialize_m128i", deserialize_with = "savestates::deserialize_m128i")]
    pub vcol: __m128i,
    #[serde(serialize_with = "savestates::serialize_m128i", deserialize_with = "savestates::deserialize_m128i")]
    pub vcoh: __m128i,
    #[serde(serialize_with = "savestates::serialize_m128i", deserialize_with = "savestates::deserialize_m128i")]
    pub vccl: __m128i,
    #[serde(serialize_with = "savestates::serialize_m128i", deserialize_with = "savestates::deserialize_m128i")]
    pub vcch: __m128i,
    #[serde(serialize_with = "savestates::serialize_m128i", deserialize_with = "savestates::deserialize_m128i")]
    pub vce: __m128i,
    #[serde(serialize_with = "savestates::serialize_m128i", deserialize_with = "savestates::deserialize_m128i")]
    pub accl: __m128i,
    #[serde(serialize_with = "savestates::serialize_m128i", deserialize_with = "savestates::deserialize_m128i")]
    pub accm: __m128i,
    #[serde(serialize_with = "savestates::serialize_m128i", deserialize_with = "savestates::deserialize_m128i")]
    pub acch: __m128i,
    pub divdp: bool,
    pub divin: i16,
    pub divout: i16,
    #[serde(skip, default = "savestates::default_rsp_instructions_fn")]
    pub special_instrs: [unsafe fn(&mut device::Device, u32); 64],
    #[serde(skip, default = "savestates::default_rsp_regimm_fn")]
    pub regimm_instrs: [unsafe fn(&mut device::Device, u32); 32],
    #[serde(skip, default = "savestates::default_rsp_regimm_fn")]
    pub cop0_instrs: [unsafe fn(&mut device::Device, u32); 32],
    #[serde(skip, default = "savestates::default_rsp_regimm_fn")]
    pub cop2_instrs: [unsafe fn(&mut device::Device, u32); 32],
    #[serde(skip, default = "savestates::default_rsp_regimm_fn")]
    pub lwc2_instrs: [unsafe fn(&mut device::Device, u32); 32],
    #[serde(skip, default = "savestates::default_rsp_regimm_fn")]
    pub swc2_instrs: [unsafe fn(&mut device::Device, u32); 32],
    #[serde(skip, default = "savestates::default_rsp_instructions_fn")]
    pub instrs: [unsafe fn(&mut device::Device, u32); 64],
    #[serde(skip, default = "savestates::default_rsp_instructions_fn")]
    pub vec_instrs: [unsafe fn(&mut device::Device, u32); 64],
}

#[inline]
pub fn in_delay_slot(device: &device::Device) -> bool {
    matches!(
        device.rsp.cpu.branch_state.state,
        device::cpu::State::DelaySlotTaken | device::cpu::State::DelaySlotNotTaken
    )
}

#[inline]
pub fn in_delay_slot_taken(device: &device::Device) -> bool {
    device.rsp.cpu.branch_state.state == device::cpu::State::DelaySlotTaken
}

pub fn run(device: &mut device::Device) -> u64 {
    device.rsp.cpu.broken = false;
    device.rsp.cpu.cycle_counter = 0;
    device.rsp.cpu.running = true;
    while !device.rsp.cpu.sync_point {
        device.rsp.cpu.gpr[0] = 0;
        let pc = device.rsp.regs2[device::rsp_interface::SP_PC_REG];
        let instruction = device.rsp.cpu.instructions[(pc as usize >> 2) & 0x3FF];
        device.rsp.cpu.instruction_type = if instruction.is_vu {
            InstructionType::Vu
        } else {
            InstructionType::Su
        };
        // SAFETY: Engine checks SSSE3/SSE4.1 before any RSP instruction runs.
        unsafe {
            (instruction.func)(device, instruction.opcode);
        }

        let sp_pc = &mut device.rsp.regs2[device::rsp_interface::SP_PC_REG];
        let mut check_budget = false;
        match device.rsp.cpu.branch_state.state {
            device::cpu::State::Step => {
                *sp_pc = (*sp_pc + 4) & 0xFFC;
                if device.rsp.cpu.broken {
                    break;
                }
            }
            device::cpu::State::Take => {
                *sp_pc = (*sp_pc + 4) & 0xFFC;
                device.rsp.cpu.branch_state.state = device::cpu::State::DelaySlotTaken;
            }
            device::cpu::State::NotTaken => {
                *sp_pc = (*sp_pc + 4) & 0xFFC;
                device.rsp.cpu.branch_state.state = device::cpu::State::DelaySlotNotTaken;
            }
            device::cpu::State::DelaySlotTaken => {
                let target = device.rsp.cpu.branch_state.pc & 0xFFC;
                check_budget = target <= *sp_pc;
                *sp_pc = target;
                device.rsp.cpu.branch_state.state = device::cpu::State::Step;
                if device.rsp.cpu.broken {
                    break;
                }
            }
            device::cpu::State::DelaySlotNotTaken => {
                *sp_pc = (*sp_pc + 4) & 0xFFC;
                device.rsp.cpu.branch_state.state = device::cpu::State::Step;
                if device.rsp.cpu.broken {
                    break;
                }
            }
            device::cpu::State::Discard => {
                *sp_pc = (*sp_pc + 8) & 0xFFC;
                device.rsp.cpu.branch_state.state = device::cpu::State::Step;
            }
            device::cpu::State::Exception => {
                device.rsp.cpu.branch_state.state = device::cpu::State::Step;
            }
        }

        let c = &mut device.rsp.cpu;
        if c.instruction_type == c.last_instruction_type {
            c.cycle_counter += 1;
            c.pipeline_full = false;
        } else {
            c.last_instruction_type = c.instruction_type;
            if c.pipeline_full {
                c.cycle_counter += 1;
                c.pipeline_full = false;
            } else {
                c.pipeline_full = true;
            }
        }
        if (check_budget || (c.cycle_counter & 0x3FF) == 0) && c.cycle_counter > 10_000_000 {
            device.ui.error = Some("RSP task exceeded execution budget".into());
            device.cpu.running = false;
            break;
        }
    }
    device.rsp.cpu.running = false;
    let cycles = device.rsp.cpu.cycle_counter;
    cycles + (cycles >> 1) // Convert RCP clock to CPU clock (1.5x).
}

#[inline]
pub fn decode_entry(device: &device::Device, opcode: u32) -> Instructions {
    let op = opcode >> 26;
    if op == 18 && ((opcode >> 21) & 0x1F) >= 16 {
        return Instructions {
            func: device.rsp.cpu.vec_instrs[(opcode & 0x3F) as usize],
            opcode,
            is_vu: true,
        };
    }
    let func = match op {
        0 => device.rsp.cpu.special_instrs[(opcode & 0x3F) as usize],
        1 => device.rsp.cpu.regimm_instrs[((opcode >> 16) & 0x1F) as usize],
        16 => device.rsp.cpu.cop0_instrs[((opcode >> 21) & 0x1F) as usize],
        18 => device.rsp.cpu.cop2_instrs[((opcode >> 21) & 0x1F) as usize],
        50 => device.rsp.cpu.lwc2_instrs[((opcode >> 11) & 0x1F) as usize],
        58 => device.rsp.cpu.swc2_instrs[((opcode >> 11) & 0x1F) as usize],
        _ => device.rsp.cpu.instrs[op as usize],
    };
    Instructions {
        func,
        opcode,
        is_vu: false,
    }
}

pub fn map_instructions(device: &mut device::Device) {
    use device::rsp_su_instructions as s;
    use device::rsp_vu_instructions as v;
    type Op = unsafe fn(&mut device::Device, u32);
    let c = &mut device.rsp.cpu;

    c.instrs = [s::reserved; 64];
    for &(i, f) in &[
        (2, s::j as Op), (3, s::jal), (4, s::beq), (5, s::bne), (6, s::blez), (7, s::bgtz),
        (8, s::addi), (9, s::addiu), (10, s::slti), (11, s::sltiu), (12, s::andi), (13, s::ori),
        (14, s::xori), (15, s::lui), (32, s::lb), (33, s::lh), (35, s::lw), (36, s::lbu),
        (37, s::lhu), (39, s::lwu), (40, s::sb), (41, s::sh), (43, s::sw),
    ] {
        c.instrs[i] = f;
    }

    c.special_instrs = [s::special_reserved; 64];
    for &(i, f) in &[
        (0, s::sll as Op), (2, s::srl), (3, s::sra), (4, s::sllv), (6, s::srlv), (7, s::srav),
        (8, s::jr), (9, s::jalr), (13, s::break_), (32, s::add), (33, s::addu), (34, s::sub),
        (35, s::subu), (36, s::and), (37, s::or), (38, s::xor), (39, s::nor), (42, s::slt),
        (43, s::sltu),
    ] {
        c.special_instrs[i] = f;
    }

    c.regimm_instrs = [s::reserved; 32];
    c.regimm_instrs[0] = s::bltz;
    c.regimm_instrs[1] = s::bgez;
    c.regimm_instrs[16] = s::bltzal;
    c.regimm_instrs[17] = s::bgezal;

    c.cop0_instrs = [s::reserved; 32];
    c.cop0_instrs[0] = s::mfc0;
    c.cop0_instrs[4] = s::mtc0;

    c.cop2_instrs = [s::reserved; 32];
    c.cop2_instrs[0] = s::mfc2;
    c.cop2_instrs[2] = s::cfc2;
    c.cop2_instrs[4] = s::mtc2;
    c.cop2_instrs[6] = s::ctc2;

    c.lwc2_instrs = [s::reserved; 32];
    let lwc2: [Op; 12] = [
        s::lbv, s::lsv, s::llv, s::ldv, s::lqv, s::lrv,
        s::lpv, s::luv, s::lhv, s::lfv, s::lwv, s::ltv,
    ];
    c.lwc2_instrs[..12].copy_from_slice(&lwc2);

    c.swc2_instrs = [s::reserved; 32];
    let swc2: [Op; 12] = [
        s::sbv, s::ssv, s::slv, s::sdv, s::sqv, s::srv,
        s::spv, s::suv, s::shv, s::sfv, s::swv, s::stv,
    ];
    c.swc2_instrs[..12].copy_from_slice(&swc2);

    c.vec_instrs = [v::vzero; 64];
    let mul: [Op; 16] = [
        v::vmulf, v::vmulu, v::vrndp, v::vmulq, v::vmudl, v::vmudm, v::vmudn, v::vmudh,
        v::vmacf, v::vmacu, v::vrndn, v::vmacq, v::vmadl, v::vmadm, v::vmadn, v::vmadh,
    ];
    c.vec_instrs[..16].copy_from_slice(&mul);
    for &(i, f) in &[
        (16, v::vadd as Op), (17, v::vsub), (19, v::vabs), (20, v::vaddc), (21, v::vsubc),
        (29, v::vsar), (32, v::vlt), (33, v::veq), (34, v::vne), (35, v::vge), (36, v::vcl),
        (37, v::vch), (38, v::vcr), (39, v::vmrg), (40, v::vand), (41, v::vnand), (42, v::vor),
        (43, v::vnor), (44, v::vxor), (45, v::vnxor), (48, v::vrcp), (49, v::vrcpl),
        (50, v::vrcph), (51, v::vmov), (52, v::vrsq), (53, v::vrsql), (54, v::vrsqh),
        (55, v::vnop), (63, v::vnop),
    ] {
        c.vec_instrs[i] = f;
    }
}

pub fn init(device: &mut device::Device) {
    map_instructions(device);
}
