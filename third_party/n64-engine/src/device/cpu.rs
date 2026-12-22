use crate::{device, savestates};

#[derive(PartialEq, Copy, Clone, serde::Serialize, serde::Deserialize)]
pub enum State {
    Step,
    Take,
    NotTaken,
    DelaySlotTaken,
    DelaySlotNotTaken,
    Discard,
    Exception,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct BranchState {
    pub state: State,
    pub pc: u64,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Cpu {
    pub cop0: device::cop0::Cop0,
    pub cop1: device::cop1::Cop1,
    pub cop2: device::cop2::Cop2,
    pub branch_state: BranchState,
    pub gpr: [u64; 32],
    pub pc: u64,
    pub pc_phys: u64,
    pub lo: u64,
    pub hi: u64,
    pub running: bool,
    pub llbit: bool,
    pub clock_rate: u64,
    #[serde(skip, default = "savestates::default_instructions")]
    pub instrs: [fn(&mut device::Device, u32); 64],
    #[serde(skip, default = "savestates::default_instructions")]
    pub special_instrs: [fn(&mut device::Device, u32); 64],
    #[serde(skip, default = "savestates::default_instructions")]
    pub regimm_instrs: [fn(&mut device::Device, u32); 32],
    pub events: [device::events::Event; device::events::EVENT_TYPE_COUNT],
    pub next_event_count: u64,
    pub next_event: usize,
}

#[inline]
pub fn decode_opcode(device: &device::Device, opcode: u32) -> fn(&mut device::Device, u32) {
    match opcode >> 26 {
        0 => device.cpu.special_instrs[(opcode & 0x3F) as usize],
        1 => device.cpu.regimm_instrs[((opcode >> 16) & 0x1F) as usize],
        16 => device.cpu.cop0.instrs[((opcode >> 21) & 0x1F) as usize],
        17 => device.cpu.cop1.instrs[((opcode >> 21) & 0x1F) as usize],
        18 => device.cpu.cop2.instrs[((opcode >> 21) & 0x1F) as usize],
        op => device.cpu.instrs[op as usize],
    }
}

pub fn map_instructions(device: &mut device::Device) {
    use device::cpu_instructions as i;
    type Op = fn(&mut device::Device, u32);
    let mut main = [device::cop0::reserved as Op; 64];
    for &(idx, f) in &[
        (2, i::j as Op), (3, i::jal), (4, i::beq), (5, i::bne), (6, i::blez), (7, i::bgtz),
        (8, i::addi), (9, i::addiu), (10, i::slti), (11, i::sltiu), (12, i::andi), (13, i::ori),
        (14, i::xori), (15, i::lui), (20, i::beql), (21, i::bnel), (22, i::blezl), (23, i::bgtzl),
        (24, i::daddi), (25, i::daddiu), (26, i::ldl), (27, i::ldr),
        (32, i::lb), (33, i::lh), (34, i::lwl), (35, i::lw), (36, i::lbu), (37, i::lhu),
        (38, i::lwr), (39, i::lwu), (40, i::sb), (41, i::sh), (42, i::swl), (43, i::sw),
        (44, i::sdl), (45, i::sdr), (46, i::swr), (47, i::cache), (48, i::ll),
        (49, device::cop1::lwc1), (52, i::lld), (53, device::cop1::ldc1), (55, i::ld),
        (56, i::sc), (57, device::cop1::swc1), (60, i::scd), (61, device::cop1::sdc1), (63, i::sd),
    ] {
        main[idx] = f;
    }
    let mut special = [device::cop0::reserved as Op; 64];
    for &(idx, f) in &[
        (0, i::sll as Op), (2, i::srl), (3, i::sra), (4, i::sllv), (6, i::srlv), (7, i::srav),
        (8, i::jr), (9, i::jalr), (12, device::cop0::syscall), (13, device::cop0::break_),
        (15, i::sync), (16, i::mfhi), (17, i::mthi), (18, i::mflo), (19, i::mtlo),
        (20, i::dsllv), (22, i::dsrlv), (23, i::dsrav), (24, i::mult), (25, i::multu),
        (26, i::div), (27, i::divu), (28, i::dmult), (29, i::dmultu), (30, i::ddiv), (31, i::ddivu),
        (32, i::add), (33, i::addu), (34, i::sub), (35, i::subu), (36, i::and), (37, i::or),
        (38, i::xor), (39, i::nor), (42, i::slt), (43, i::sltu), (44, i::dadd), (45, i::daddu),
        (46, i::dsub), (47, i::dsubu), (48, i::tge), (49, i::tgeu), (50, i::tlt), (51, i::tltu),
        (52, i::teq), (54, i::tne), (56, i::dsll), (58, i::dsrl), (59, i::dsra),
        (60, i::dsll32), (62, i::dsrl32), (63, i::dsra32),
    ] {
        special[idx] = f;
    }
    let mut regimm = [device::cop0::reserved as Op; 32];
    for &(idx, f) in &[
        (0, i::bltz as Op), (1, i::bgez), (2, i::bltzl), (3, i::bgezl),
        (8, i::tgei), (9, i::tgeiu), (10, i::tlti), (11, i::tltiu), (12, i::teqi), (14, i::tnei),
        (16, i::bltzal), (17, i::bgezal), (18, i::bltzall), (19, i::bgezall),
    ] {
        regimm[idx] = f;
    }
    device.cpu.instrs = main;
    device.cpu.special_instrs = special;
    device.cpu.regimm_instrs = regimm;
}

pub fn init(device: &mut device::Device) {
    device.cpu.clock_rate = 93_750_000;
    map_instructions(device);
    device::cop0::init(device);
    device::cop1::init(device);
    device::cop2::init(device);
}

#[inline]
pub fn in_delay_slot(device: &device::Device) -> bool {
    matches!(
        device.cpu.branch_state.state,
        State::DelaySlotTaken | State::DelaySlotNotTaken
    )
}

#[inline]
pub fn in_delay_slot_taken(device: &device::Device) -> bool {
    device.cpu.branch_state.state == State::DelaySlotTaken
}

pub fn run_until(device: &mut device::Device, deadline: u64, vi_limit: u64) {
    device.cpu.running = true;
    while device.cpu.running
        && device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] < deadline
        && device.vi.vi_counter < vi_limit
    {
        device.cpu.gpr[0] = 0;
        let (pc_phys, cached, err) = device::memory::translate_address(
            device,
            device.cpu.pc,
            device::memory::AccessType::Read,
        );
        device.cpu.pc_phys = pc_phys;
        if err {
            device::cop0::add_cycles(device, 1);
            continue;
        }

        if cached {
            let line_index = ((pc_phys >> 5) & 0x1FF) as usize;
            if !device::cache::icache_hit(device, line_index, pc_phys) {
                device::cache::icache_fill(device, line_index, pc_phys);
            }
            // Fast-path straight-line execution within the current 32-byte icache line.
            let mut slot = ((pc_phys >> 2) & 7) as usize;
            while slot < 8 {
                let line = &device.memory.icache[line_index];
                if !line.valid {
                    break;
                }
                let func = line.instruction[slot];
                let word = line.words[slot];
                device.cpu.pc_phys = (pc_phys & !0x1F) | ((slot as u64) << 2);
                func(device, word);
                if device.cpu.branch_state.state != State::Step {
                    advance_branch_state(device);
                    device::cop0::add_cycles(device, 1);
                    break;
                }
                device.cpu.pc = device.cpu.pc.wrapping_add(4);
                device.cpu.gpr[0] = 0;
                device::cop0::add_cycles(device, 1);
                let count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
                if count > device.cpu.next_event_count {
                    device::events::trigger_event(device);
                    break;
                }
                if !device.cpu.running || count >= deadline || device.vi.vi_counter >= vi_limit {
                    break;
                }
                slot += 1;
            }
        } else {
            let idx = ((pc_phys >> 16) as usize) & 0x1FFF;
            let opcode =
                device.memory.memory_map_read[idx](device, pc_phys, device::memory::AccessSize::Word);
            decode_opcode(device, opcode)(device, opcode);
            advance_branch_state(device);
            device::cop0::add_cycles(device, 1);
        }

        if device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] > device.cpu.next_event_count {
            device::events::trigger_event(device);
        }
    }
}

#[inline]
fn advance_branch_state(device: &mut device::Device) {
    let bs = &mut device.cpu.branch_state;
    match bs.state {
        State::Step => device.cpu.pc = device.cpu.pc.wrapping_add(4),
        State::Take => {
            device.cpu.pc = device.cpu.pc.wrapping_add(4);
            bs.state = State::DelaySlotTaken;
        }
        State::NotTaken => {
            device.cpu.pc = device.cpu.pc.wrapping_add(4);
            bs.state = State::DelaySlotNotTaken;
        }
        State::DelaySlotTaken => {
            device.cpu.pc = bs.pc;
            bs.state = State::Step;
        }
        State::DelaySlotNotTaken => {
            device.cpu.pc = device.cpu.pc.wrapping_add(4);
            bs.state = State::Step;
        }
        State::Discard => {
            device.cpu.pc = device.cpu.pc.wrapping_add(8);
            bs.state = State::Step;
        }
        State::Exception => bs.state = State::Step,
    }
}
