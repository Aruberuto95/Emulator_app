use crate::device;

#[inline]
pub fn rd(opcode: u32) -> usize {
    ((opcode >> 11) & 0x1F) as usize
}
#[inline]
pub fn rs(opcode: u32) -> usize {
    ((opcode >> 21) & 0x1F) as usize
}
#[inline]
pub fn rt(opcode: u32) -> usize {
    ((opcode >> 16) & 0x1F) as usize
}
#[inline]
fn sa(opcode: u32) -> u32 {
    (opcode >> 6) & 0x1F
}
#[inline]
pub fn imm(opcode: u32) -> u16 {
    opcode as u16
}
#[inline]
pub fn se32(value: i32) -> u64 {
    value as i64 as u64
}
#[inline]
pub fn se16(value: i16) -> u64 {
    value as i64 as u64
}
#[inline]
fn se8(value: i8) -> u64 {
    value as i64 as u64
}
#[inline]
fn bshift(address: u64) -> u64 {
    ((address & 3) ^ 3) << 3
}
#[inline]
fn hshift(address: u64) -> u64 {
    ((address & 2) ^ 2) << 3
}
#[inline]
fn bits_below_mask(x: u64) -> u64 {
    (1u64 << x) - 1
}
#[inline]
fn bits_above_mask(x: u64) -> u64 {
    !bits_below_mask(x)
}
#[inline]
fn eff_addr(device: &device::Device, opcode: u32) -> u64 {
    device.cpu.gpr[rs(opcode)].wrapping_add(se16(imm(opcode) as i16))
}
#[inline]
fn branch_target(device: &device::Device, opcode: u32) -> u64 {
    device
        .cpu
        .pc
        .wrapping_add(se16(imm(opcode) as i16) << 2)
        .wrapping_add(4)
}
#[inline]
fn skip_if_delay_nop(device: &mut device::Device) {
    let pc_phys = device.cpu.pc_phys;
    let count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    if (pc_phys & 0xFFF) < 0xFFC && device.cpu.next_event_count > count {
        let idx = ((pc_phys >> 16) as usize) & 0x1FFF;
        if device.memory.fast_read[idx](device, pc_phys + 4, device::memory::AccessSize::Word) == 0
        {
            device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG] = device.cpu.next_event_count;
        }
    }
}
pub fn check_relative_idle_loop(device: &mut device::Device, opcode: u32) {
    if imm(opcode) as i16 == -1 {
        skip_if_delay_nop(device);
    }
}
fn check_absolute_idle_loop(device: &mut device::Device, target: u64) {
    if device.cpu.pc == target {
        skip_if_delay_nop(device);
    }
}

macro_rules! branch_op {
    ($name:ident, $miss:ident, |$d:ident, $op:ident| $cond:expr) => {
        pub fn $name($d: &mut device::Device, $op: u32) {
            if $cond {
                check_relative_idle_loop($d, $op);
                $d.cpu.branch_state.state = device::cpu::State::Take;
                $d.cpu.branch_state.pc = branch_target($d, $op);
            } else {
                $d.cpu.branch_state.state = device::cpu::State::$miss;
            }
        }
    };
}
macro_rules! branch_link_op {
    ($name:ident, $miss:ident, $check_ds:expr, |$d:ident, $op:ident| $cond:expr) => {
        pub fn $name($d: &mut device::Device, $op: u32) {
            let in_ds = $check_ds && device::cpu::in_delay_slot($d);
            if $cond {
                check_relative_idle_loop($d, $op);
                $d.cpu.branch_state.state = device::cpu::State::Take;
                $d.cpu.branch_state.pc = branch_target($d, $op);
            } else {
                $d.cpu.branch_state.state = device::cpu::State::$miss;
            }
            $d.cpu.gpr[31] = if in_ds {
                $d.cpu.branch_state.pc.wrapping_add(4)
            } else {
                $d.cpu.pc.wrapping_add(8)
            };
        }
    };
}
macro_rules! r_op {
    ($name:ident, |$a:ident, $b:ident| $body:expr) => {
        pub fn $name(device: &mut device::Device, opcode: u32) {
            let $a = device.cpu.gpr[rs(opcode)];
            let $b = device.cpu.gpr[rt(opcode)];
            device.cpu.gpr[rd(opcode)] = $body;
        }
    };
}
macro_rules! i_op {
    ($name:ident, |$a:ident, $imm:ident| $body:expr) => {
        pub fn $name(device: &mut device::Device, opcode: u32) {
            let $a = device.cpu.gpr[rs(opcode)];
            let $imm = imm(opcode);
            device.cpu.gpr[rt(opcode)] = $body;
        }
    };
}
macro_rules! shift_imm_op {
    ($name:ident, |$v:ident, $sh:ident| $body:expr) => {
        pub fn $name(device: &mut device::Device, opcode: u32) {
            let $v = device.cpu.gpr[rt(opcode)];
            let $sh = sa(opcode);
            device.cpu.gpr[rd(opcode)] = $body;
        }
    };
}
macro_rules! trap_op {
    ($name:ident, |$d:ident, $op:ident| $cond:expr) => {
        pub fn $name($d: &mut device::Device, $op: u32) {
            if $cond {
                device::exceptions::trap_exception($d);
            }
        }
    };
}

// Jumps
pub fn j(device: &mut device::Device, opcode: u32) {
    if device::cpu::in_delay_slot_taken(device) {
        return;
    }
    let target = (device.cpu.pc.wrapping_add(4) & 0xFFFF_FFFF_F000_0000)
        | ((opcode & 0x03FF_FFFF) << 2) as u64;
    check_absolute_idle_loop(device, target);
    device.cpu.branch_state.state = device::cpu::State::Take;
    device.cpu.branch_state.pc = target;
}
pub fn jal(device: &mut device::Device, opcode: u32) {
    let taken_ds = device::cpu::in_delay_slot_taken(device);
    device.cpu.gpr[31] = if taken_ds {
        device.cpu.branch_state.pc.wrapping_add(4)
    } else {
        device.cpu.pc.wrapping_add(8)
    };
    if !taken_ds {
        let target = (device.cpu.pc.wrapping_add(4) & 0xFFFF_FFFF_F000_0000)
            | ((opcode & 0x03FF_FFFF) << 2) as u64;
        check_absolute_idle_loop(device, target);
        device.cpu.branch_state.state = device::cpu::State::Take;
        device.cpu.branch_state.pc = target;
    } else if !device::cpu::in_delay_slot(device) {
        device.cpu.branch_state.state = device::cpu::State::NotTaken;
    }
}
pub fn jr(device: &mut device::Device, opcode: u32) {
    if !device::cpu::in_delay_slot_taken(device) {
        device.cpu.branch_state.state = device::cpu::State::Take;
        device.cpu.branch_state.pc = device.cpu.gpr[rs(opcode)];
    } else if !device::cpu::in_delay_slot(device) {
        device.cpu.branch_state.state = device::cpu::State::NotTaken;
    }
}
pub fn jalr(device: &mut device::Device, opcode: u32) {
    let taken_ds = device::cpu::in_delay_slot_taken(device);
    if !taken_ds {
        device.cpu.branch_state.state = device::cpu::State::Take;
        device.cpu.branch_state.pc = device.cpu.gpr[rs(opcode)];
    } else if !device::cpu::in_delay_slot(device) {
        device.cpu.branch_state.state = device::cpu::State::NotTaken;
    }
    device.cpu.gpr[rd(opcode)] = if taken_ds {
        device.cpu.branch_state.pc.wrapping_add(4)
    } else {
        device.cpu.pc.wrapping_add(8)
    };
}

// Branches & branch-likely
branch_op!(beq, NotTaken, |d, op| d.cpu.gpr[rs(op)] == d.cpu.gpr[rt(op)]);
branch_op!(bne, NotTaken, |d, op| d.cpu.gpr[rs(op)] != d.cpu.gpr[rt(op)]);
branch_op!(blez, NotTaken, |d, op| (d.cpu.gpr[rs(op)] as i64) <= 0);
branch_op!(bgtz, NotTaken, |d, op| (d.cpu.gpr[rs(op)] as i64) > 0);
branch_op!(bltz, NotTaken, |d, op| (d.cpu.gpr[rs(op)] as i64) < 0);
branch_op!(bgez, NotTaken, |d, op| (d.cpu.gpr[rs(op)] as i64) >= 0);
branch_op!(beql, Discard, |d, op| d.cpu.gpr[rs(op)] == d.cpu.gpr[rt(op)]);
branch_op!(bnel, Discard, |d, op| d.cpu.gpr[rs(op)] != d.cpu.gpr[rt(op)]);
branch_op!(blezl, Discard, |d, op| (d.cpu.gpr[rs(op)] as i64) <= 0);
branch_op!(bgtzl, Discard, |d, op| (d.cpu.gpr[rs(op)] as i64) > 0);
branch_op!(bltzl, Discard, |d, op| (d.cpu.gpr[rs(op)] as i64) < 0);
branch_op!(bgezl, Discard, |d, op| (d.cpu.gpr[rs(op)] as i64) >= 0);
branch_link_op!(bltzal, NotTaken, false, |d, op| (d.cpu.gpr[rs(op)] as i64) < 0);
branch_link_op!(bgezal, NotTaken, true, |d, op| (d.cpu.gpr[rs(op)] as i64) >= 0);
branch_link_op!(bltzall, Discard, false, |d, op| (d.cpu.gpr[rs(op)] as i64) < 0);
branch_link_op!(bgezall, Discard, false, |d, op| (d.cpu.gpr[rs(op)] as i64) >= 0);

// Immediate ALU
i_op!(addi, |a, imm| se32(a as i32).wrapping_add(se16(imm as i16)));
i_op!(addiu, |a, imm| se32(a as i32).wrapping_add(se16(imm as i16)));
i_op!(daddi, |a, imm| a.wrapping_add(se16(imm as i16)));
i_op!(daddiu, |a, imm| a.wrapping_add(se16(imm as i16)));
i_op!(slti, |a, imm| ((a as i64) < (imm as i16 as i64)) as u64);
i_op!(sltiu, |a, imm| (a < se16(imm as i16)) as u64);
i_op!(andi, |a, imm| a & imm as u64);
i_op!(ori, |a, imm| a | imm as u64);
i_op!(xori, |a, imm| a ^ imm as u64);
pub fn lui(device: &mut device::Device, opcode: u32) {
    device.cpu.gpr[rt(opcode)] = se32(((imm(opcode) as u32) << 16) as i32);
}

// Register ALU
r_op!(add, |a, b| se32((a as u32).wrapping_add(b as u32) as i32));
r_op!(addu, |a, b| se32((a as u32).wrapping_add(b as u32) as i32));
r_op!(sub, |a, b| se32((a as u32).wrapping_sub(b as u32) as i32));
r_op!(subu, |a, b| se32((a as u32).wrapping_sub(b as u32) as i32));
r_op!(dadd, |a, b| a.wrapping_add(b));
r_op!(daddu, |a, b| a.wrapping_add(b));
r_op!(dsub, |a, b| a.wrapping_sub(b));
r_op!(dsubu, |a, b| a.wrapping_sub(b));
r_op!(and, |a, b| a & b);
r_op!(or, |a, b| a | b);
r_op!(xor, |a, b| a ^ b);
r_op!(nor, |a, b| !(a | b));
r_op!(slt, |a, b| ((a as i64) < (b as i64)) as u64);
r_op!(sltu, |a, b| (a < b) as u64);

// Shifts
shift_imm_op!(sll, |v, sh| se32(((v as u32) << sh) as i32));
shift_imm_op!(srl, |v, sh| se32(((v as u32) >> sh) as i32));
shift_imm_op!(sra, |v, sh| se32(((v as i64) >> sh) as i32));
shift_imm_op!(dsll, |v, sh| v << sh);
shift_imm_op!(dsrl, |v, sh| v >> sh);
shift_imm_op!(dsra, |v, sh| ((v as i64) >> sh) as u64);
shift_imm_op!(dsll32, |v, sh| v << (32 + sh));
shift_imm_op!(dsrl32, |v, sh| v >> (32 + sh));
shift_imm_op!(dsra32, |v, sh| ((v as i64) >> (32 + sh)) as u64);
r_op!(sllv, |a, b| se32(((b as u32) << (a as u32 & 31)) as i32));
r_op!(srlv, |a, b| se32(((b as u32) >> (a as u32 & 31)) as i32));
r_op!(srav, |a, b| se32(((b as i64) >> (a & 31)) as i32));
r_op!(dsllv, |a, b| b << (a & 63));
r_op!(dsrlv, |a, b| b >> (a & 63));
r_op!(dsrav, |a, b| ((b as i64) >> (a & 63)) as u64);

// Traps
trap_op!(tge, |d, op| (d.cpu.gpr[rs(op)] as i64) >= (d.cpu.gpr[rt(op)] as i64));
trap_op!(tgeu, |d, op| d.cpu.gpr[rs(op)] >= d.cpu.gpr[rt(op)]);
trap_op!(tlt, |d, op| (d.cpu.gpr[rs(op)] as i64) < (d.cpu.gpr[rt(op)] as i64));
trap_op!(tltu, |d, op| d.cpu.gpr[rs(op)] < d.cpu.gpr[rt(op)]);
trap_op!(teq, |d, op| d.cpu.gpr[rs(op)] == d.cpu.gpr[rt(op)]);
trap_op!(tne, |d, op| d.cpu.gpr[rs(op)] != d.cpu.gpr[rt(op)]);
trap_op!(tgei, |d, op| (d.cpu.gpr[rs(op)] as i64) >= (imm(op) as i16 as i64));
trap_op!(tgeiu, |d, op| d.cpu.gpr[rs(op)] >= se16(imm(op) as i16));
trap_op!(tlti, |d, op| (d.cpu.gpr[rs(op)] as i64) < (imm(op) as i16 as i64));
trap_op!(tltiu, |d, op| d.cpu.gpr[rs(op)] < se16(imm(op) as i16));
trap_op!(teqi, |d, op| (d.cpu.gpr[rs(op)] as i64) == (imm(op) as i16 as i64));
trap_op!(tnei, |d, op| (d.cpu.gpr[rs(op)] as i64) != (imm(op) as i16 as i64));

// Multiply / Divide / HI / LO
pub fn sync(_device: &mut device::Device, _opcode: u32) {}
pub fn mfhi(device: &mut device::Device, opcode: u32) {
    device.cpu.gpr[rd(opcode)] = device.cpu.hi;
}
pub fn mthi(device: &mut device::Device, opcode: u32) {
    device.cpu.hi = device.cpu.gpr[rs(opcode)];
}
pub fn mflo(device: &mut device::Device, opcode: u32) {
    device.cpu.gpr[rd(opcode)] = device.cpu.lo;
}
pub fn mtlo(device: &mut device::Device, opcode: u32) {
    device.cpu.lo = device.cpu.gpr[rs(opcode)];
}
pub fn mult(device: &mut device::Device, opcode: u32) {
    let r = (device.cpu.gpr[rs(opcode)] as i32 as i64)
        .wrapping_mul(device.cpu.gpr[rt(opcode)] as i32 as i64);
    device.cpu.lo = se32(r as i32);
    device.cpu.hi = se32((r >> 32) as i32);
    device::cop0::add_cycles(device, 4);
}
pub fn multu(device: &mut device::Device, opcode: u32) {
    let r = (device.cpu.gpr[rs(opcode)] as u32 as u64)
        .wrapping_mul(device.cpu.gpr[rt(opcode)] as u32 as u64);
    device.cpu.lo = se32(r as i32);
    device.cpu.hi = se32((r >> 32) as i32);
    device::cop0::add_cycles(device, 4);
}
pub fn div(device: &mut device::Device, opcode: u32) {
    let (a, b) = (device.cpu.gpr[rs(opcode)] as i32, device.cpu.gpr[rt(opcode)] as i32);
    if b != 0 {
        device.cpu.lo = se32(a.wrapping_div(b));
        device.cpu.hi = se32(a.wrapping_rem(b));
    } else {
        device.cpu.lo = if a < 0 { 1 } else { u64::MAX };
        device.cpu.hi = se32(a);
    }
    device::cop0::add_cycles(device, 36);
}
pub fn divu(device: &mut device::Device, opcode: u32) {
    let (a, b) = (device.cpu.gpr[rs(opcode)] as u32, device.cpu.gpr[rt(opcode)] as u32);
    if b != 0 {
        device.cpu.lo = se32((a / b) as i32);
        device.cpu.hi = se32((a % b) as i32);
    } else {
        device.cpu.lo = u64::MAX;
        device.cpu.hi = se32(a as i32);
    }
    device::cop0::add_cycles(device, 36);
}
pub fn dmult(device: &mut device::Device, opcode: u32) {
    let r = ((device.cpu.gpr[rs(opcode)] as i64 as i128)
        .wrapping_mul(device.cpu.gpr[rt(opcode)] as i64 as i128)) as u128;
    device.cpu.lo = r as u64;
    device.cpu.hi = (r >> 64) as u64;
    device::cop0::add_cycles(device, 7);
}
pub fn dmultu(device: &mut device::Device, opcode: u32) {
    let r = (device.cpu.gpr[rs(opcode)] as u128).wrapping_mul(device.cpu.gpr[rt(opcode)] as u128);
    device.cpu.lo = r as u64;
    device.cpu.hi = (r >> 64) as u64;
    device::cop0::add_cycles(device, 7);
}
pub fn ddiv(device: &mut device::Device, opcode: u32) {
    let (a, b) = (device.cpu.gpr[rs(opcode)] as i64, device.cpu.gpr[rt(opcode)] as i64);
    if b != 0 {
        device.cpu.lo = (a as i128).wrapping_div(b as i128) as u64;
        device.cpu.hi = (a as i128).wrapping_rem(b as i128) as u64;
    } else {
        device.cpu.lo = if a < 0 { 1 } else { u64::MAX };
        device.cpu.hi = a as u64;
    }
    device::cop0::add_cycles(device, 68);
}
pub fn ddivu(device: &mut device::Device, opcode: u32) {
    let (a, b) = (device.cpu.gpr[rs(opcode)], device.cpu.gpr[rt(opcode)]);
    if b != 0 {
        device.cpu.lo = a / b;
        device.cpu.hi = a % b;
    } else {
        device.cpu.lo = u64::MAX;
        device.cpu.hi = a;
    }
    device::cop0::add_cycles(device, 68);
}

// Loads & Stores
#[inline]
fn load_x(device: &mut device::Device, opcode: u32, access: device::memory::AccessType) -> Option<(u64, u64, bool)> {
    let addr = eff_addr(device, opcode);
    let (phys, cached, err) = device::memory::translate_address(device, addr, access);
    (!err).then_some((addr, phys, cached))
}

pub fn lb(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        let v = device::memory::data_read(device, phys & !3, device::memory::AccessSize::Word, cached);
        device.cpu.gpr[rt(opcode)] = se8((v >> bshift(phys)) as u8 as i8);
    }
}
pub fn lbu(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        let v = device::memory::data_read(device, phys & !3, device::memory::AccessSize::Word, cached);
        device.cpu.gpr[rt(opcode)] = (v >> bshift(phys)) as u8 as u64;
    }
}
pub fn lh(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        let v = device::memory::data_read(device, phys & !3, device::memory::AccessSize::Word, cached);
        device.cpu.gpr[rt(opcode)] = se16((v >> hshift(phys)) as u16 as i16);
    }
}
pub fn lhu(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        let v = device::memory::data_read(device, phys & !3, device::memory::AccessSize::Word, cached);
        device.cpu.gpr[rt(opcode)] = (v >> hshift(phys)) as u16 as u64;
    }
}
pub fn lw(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        let v = device::memory::data_read(device, phys, device::memory::AccessSize::Word, cached);
        device.cpu.gpr[rt(opcode)] = se32(v as i32);
    }
}
pub fn lwu(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        device.cpu.gpr[rt(opcode)] =
            device::memory::data_read(device, phys, device::memory::AccessSize::Word, cached) as u64;
    }
}
pub fn ld(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        device.cpu.gpr[rt(opcode)] = device::memory::data_read_64(device, phys, cached);
    }
}
pub fn ll(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        let v = device::memory::data_read(device, phys, device::memory::AccessSize::Word, cached);
        device.cpu.gpr[rt(opcode)] = se32(v as i32);
        device.cpu.llbit = true;
        device.cpu.cop0.regs[device::cop0::COP0_LLADDR_REG] = phys >> 4;
    }
}
pub fn lld(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        device.cpu.gpr[rt(opcode)] = device::memory::data_read_64(device, phys, cached);
        device.cpu.llbit = true;
        device.cpu.cop0.regs[device::cop0::COP0_LLADDR_REG] = phys >> 4;
    }
}
pub fn lwl(device: &mut device::Device, opcode: u32) {
    if let Some((addr, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        let n = addr & 3;
        let mask = bits_below_mask(8 * n) as u32;
        let w = device::memory::data_read(device, phys & !3, device::memory::AccessSize::Word, cached);
        device.cpu.gpr[rt(opcode)] =
            se32(((device.cpu.gpr[rt(opcode)] as u32 & mask) | (w << (8 * n))) as i32);
    }
}
pub fn lwr(device: &mut device::Device, opcode: u32) {
    if let Some((addr, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        let n = addr & 3;
        let mask = if n == 3 { 0 } else { bits_above_mask(8 * (n + 1)) as u32 };
        let w = device::memory::data_read(device, phys & !3, device::memory::AccessSize::Word, cached);
        device.cpu.gpr[rt(opcode)] =
            se32(((device.cpu.gpr[rt(opcode)] as u32 & mask) | (w >> (8 * (3 - n)))) as i32);
    }
}
pub fn ldl(device: &mut device::Device, opcode: u32) {
    if let Some((addr, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        let n = addr & 7;
        let mask = bits_below_mask(8 * n);
        let w = device::memory::data_read_64(device, phys & !7, cached);
        device.cpu.gpr[rt(opcode)] = (device.cpu.gpr[rt(opcode)] & mask) | (w << (8 * n));
    }
}
pub fn ldr(device: &mut device::Device, opcode: u32) {
    if let Some((addr, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Read) {
        let n = addr & 7;
        let mask = if n == 7 { 0 } else { bits_above_mask(8 * (n + 1)) };
        let w = device::memory::data_read_64(device, phys & !7, cached);
        device.cpu.gpr[rt(opcode)] = (device.cpu.gpr[rt(opcode)] & mask) | (w >> (8 * (7 - n)));
    }
}

pub fn sb(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Write) {
        let sh = bshift(phys);
        device::memory::data_write(device, phys & !3, (device.cpu.gpr[rt(opcode)] as u32) << sh, 0xFF << sh, cached);
    }
}
pub fn sh(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Write) {
        let sh = hshift(phys);
        device::memory::data_write(device, phys & !3, (device.cpu.gpr[rt(opcode)] as u32) << sh, 0xFFFF << sh, cached);
    }
}
pub fn sw(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Write) {
        device::memory::data_write(device, phys, device.cpu.gpr[rt(opcode)] as u32, u32::MAX, cached);
    }
}
pub fn sd(device: &mut device::Device, opcode: u32) {
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Write) {
        device::memory::data_write_64(device, phys, device.cpu.gpr[rt(opcode)], u64::MAX, cached);
    }
}
pub fn sc(device: &mut device::Device, opcode: u32) {
    if !device.cpu.llbit {
        device.cpu.gpr[rt(opcode)] = 0;
        return;
    }
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Write) {
        device.cpu.llbit = false;
        device::memory::data_write(device, phys, device.cpu.gpr[rt(opcode)] as u32, u32::MAX, cached);
        device.cpu.gpr[rt(opcode)] = 1;
    }
}
pub fn scd(device: &mut device::Device, opcode: u32) {
    if !device.cpu.llbit {
        device.cpu.gpr[rt(opcode)] = 0;
        return;
    }
    if let Some((_, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Write) {
        device.cpu.llbit = false;
        device::memory::data_write_64(device, phys, device.cpu.gpr[rt(opcode)], u64::MAX, cached);
        device.cpu.gpr[rt(opcode)] = 1;
    }
}
pub fn swl(device: &mut device::Device, opcode: u32) {
    if let Some((addr, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Write) {
        let n = addr & 3;
        let mask = if n == 0 { u32::MAX } else { bits_below_mask(8 * (4 - n)) as u32 };
        device::memory::data_write(device, phys & !3, (device.cpu.gpr[rt(opcode)] >> (8 * n)) as u32, mask, cached);
    }
}
pub fn swr(device: &mut device::Device, opcode: u32) {
    if let Some((addr, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Write) {
        let n = addr & 3;
        let sh = 8 * (3 - n);
        device::memory::data_write(device, phys & !3, (device.cpu.gpr[rt(opcode)] << sh) as u32, bits_above_mask(sh) as u32, cached);
    }
}
pub fn sdl(device: &mut device::Device, opcode: u32) {
    if let Some((addr, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Write) {
        let n = addr & 7;
        let mask = if n == 0 { u64::MAX } else { bits_below_mask(8 * (8 - n)) };
        device::memory::data_write_64(device, phys & !7, device.cpu.gpr[rt(opcode)] >> (8 * n), mask, cached);
    }
}
pub fn sdr(device: &mut device::Device, opcode: u32) {
    if let Some((addr, phys, cached)) = load_x(device, opcode, device::memory::AccessType::Write) {
        let sh = 8 * (7 - (addr & 7));
        device::memory::data_write_64(device, phys & !7, device.cpu.gpr[rt(opcode)] << sh, bits_above_mask(sh), cached);
    }
}

pub fn cache(device: &mut device::Device, opcode: u32) {
    let Some((_, phys, _)) = load_x(device, opcode, device::memory::AccessType::Read) else {
        return;
    };
    let dline = ((phys >> 4) & 0x1FF) as usize;
    let iline = ((phys >> 5) & 0x1FF) as usize;
    let taglo = device.cpu.cop0.regs[device::cop0::COP0_TAGLO_REG];
    match rt(opcode) {
        0x00 => device.memory.icache[iline].valid = false,
        0x04 => {
            let ic = device.memory.icache[iline];
            let reg = &mut device.cpu.cop0.regs[device::cop0::COP0_TAGLO_REG];
            device::memory::masked_write_64(reg, u64::from(ic.valid) << 7, 0x80);
            device::memory::masked_write_64(reg, 0, 0x40);
            device::memory::masked_write_64(reg, (ic.tag >> 4) as u64, 0x0FFF_FF00);
        }
        0x08 => {
            let ic = &mut device.memory.icache[iline];
            ic.valid = (taglo & 0x80) != 0;
            ic.tag = ((taglo & 0x0FFF_FF00) << 4) as u32;
        }
        0x10 => {
            if device::cache::icache_hit(device, iline, phys) {
                device.memory.icache[iline].valid = false;
            }
        }
        0x14 => device::cache::icache_fill(device, iline, phys),
        0x18 => {
            if device::cache::icache_hit(device, iline, phys) {
                device::cache::icache_writeback(device, iline);
            }
        }
        0x01 => {
            if device.memory.dcache[dline].dirty && device.memory.dcache[dline].valid {
                device::cache::dcache_writeback(device, dline);
            }
            device.memory.dcache[dline].valid = false;
        }
        0x05 => {
            let dc = device.memory.dcache[dline];
            let reg = &mut device.cpu.cop0.regs[device::cop0::COP0_TAGLO_REG];
            device::memory::masked_write_64(reg, u64::from(dc.valid) << 7, 0x80);
            device::memory::masked_write_64(reg, u64::from(dc.dirty) << 6, 0x40);
            device::memory::masked_write_64(reg, (dc.tag >> 4) as u64, 0x0FFF_FF00);
        }
        0x09 => {
            let dc = &mut device.memory.dcache[dline];
            dc.valid = (taglo & 0x80) != 0;
            dc.dirty = (taglo & 0x40) != 0;
            dc.tag = ((taglo & 0x0FFF_FF00) << 4) as u32;
        }
        0x0D => {
            if !device::cache::dcache_hit(device, dline, phys) && device.memory.dcache[dline].dirty {
                device::cache::dcache_writeback(device, dline);
            }
            let dc = &mut device.memory.dcache[dline];
            dc.tag = (phys & !0xFFF) as u32;
            dc.valid = true;
            dc.dirty = true;
        }
        0x11 => {
            if device::cache::dcache_hit(device, dline, phys) {
                device.memory.dcache[dline].valid = false;
                device.memory.dcache[dline].dirty = false;
            }
        }
        0x15 => {
            if device::cache::dcache_hit(device, dline, phys) {
                if device.memory.dcache[dline].dirty {
                    device::cache::dcache_writeback(device, dline);
                }
                device.memory.dcache[dline].valid = false;
            }
        }
        0x19 => {
            if device::cache::dcache_hit(device, dline, phys) && device.memory.dcache[dline].dirty {
                device::cache::dcache_writeback(device, dline);
            }
        }
        _ => {}
    }
}
