// Keep upstream intrinsic safety blocks visible when comparing engine updates.
#![allow(unused_unsafe)]
use crate::device;
use std::arch::x86_64::*;

#[inline]
fn rd(op: u32) -> usize {
    ((op >> 11) & 0x1F) as usize
}
#[inline]
fn rs(op: u32) -> usize {
    ((op >> 21) & 0x1F) as usize
}
#[inline]
fn rt(op: u32) -> usize {
    ((op >> 16) & 0x1F) as usize
}
#[inline]
fn sa(op: u32) -> u32 {
    (op >> 6) & 0x1F
}
#[inline]
fn imm(op: u32) -> u16 {
    op as u16
}
#[inline]
fn se16(v: i16) -> u32 {
    v as i32 as u32
}
#[inline]
fn voffset(op: u32) -> u8 {
    (op & 0x7F) as u8
}
#[inline]
fn velement(op: u32) -> u8 {
    ((op >> 7) & 0xF) as u8
}
#[inline]
fn vaddr(device: &device::Device, op: u32, shift: u32) -> u32 {
    let off = voffset(op);
    let soff = (((off << 1) & 0x80) | off) as i8;
    device.rsp.cpu.gpr[rs(op)].wrapping_add((soff as i32 as u32) << shift)
}
#[inline]
fn su_addr(device: &device::Device, op: u32) -> u32 {
    device.rsp.cpu.gpr[rs(op)].wrapping_add(se16(imm(op) as i16))
}
#[inline]
fn br_target(device: &device::Device, op: u32) -> u32 {
    device.rsp.regs2[device::rsp_interface::SP_PC_REG]
        .wrapping_add(se16(imm(op) as i16) << 2)
        .wrapping_add(4)
}

#[inline]
fn modify_vpr8(vpr: &mut __m128i, element: u8, value: u8) {
    let mut b: [u8; 16] = unsafe { std::mem::transmute(*vpr) };
    b[(element & 15) as usize ^ 15] = value;
    *vpr = unsafe { std::mem::transmute(b) };
}
#[inline]
fn get_vpr8(vpr: __m128i, element: u8) -> u8 {
    let b: [u8; 16] = unsafe { std::mem::transmute(vpr) };
    b[(element & 15) as usize ^ 15]
}
#[inline]
pub fn modify_vpr16(vpr: &mut __m128i, element: u8, value: u16) {
    let mut w: [u16; 8] = unsafe { std::mem::transmute(*vpr) };
    w[(element & 7) as usize ^ 7] = value;
    *vpr = unsafe { std::mem::transmute(w) };
}
#[inline]
pub fn get_vpr16(vpr: __m128i, element: u8) -> u16 {
    let w: [u16; 8] = unsafe { std::mem::transmute(vpr) };
    w[(element & 7) as usize ^ 7]
}
#[inline]
fn modify_vpr32(vpr: &mut __m128i, element: u8, value: u32) {
    let mut d: [u32; 4] = unsafe { std::mem::transmute(*vpr) };
    d[(element & 3) as usize ^ 3] = value;
    *vpr = unsafe { std::mem::transmute(d) };
}
#[inline]
fn get_vpr32(vpr: __m128i, element: u8) -> u32 {
    let d: [u32; 4] = unsafe { std::mem::transmute(vpr) };
    d[(element & 3) as usize ^ 3]
}
#[inline]
fn modify_vpr64(vpr: &mut __m128i, element: u8, value: u64) {
    let mut q: [u64; 2] = unsafe { std::mem::transmute(*vpr) };
    q[(element & 1) as usize ^ 1] = value;
    *vpr = unsafe { std::mem::transmute(q) };
}
#[inline]
fn get_vpr64(vpr: __m128i, element: u8) -> u64 {
    let q: [u64; 2] = unsafe { std::mem::transmute(vpr) };
    q[(element & 1) as usize ^ 1]
}
#[inline]
fn modify_vpr128(vpr: &mut __m128i, value: u128) {
    *vpr = unsafe { std::mem::transmute::<u128, __m128i>(value) };
}
#[inline]
fn get_vpr128(vpr: __m128i) -> u128 {
    unsafe { std::mem::transmute::<__m128i, u128>(vpr) }
}

macro_rules! su_branch {
    ($name:ident, |$d:ident, $op:ident| $cond:expr) => {
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
        pub fn $name($d: &mut device::Device, $op: u32) {
            if $cond {
                $d.rsp.cpu.branch_state.state = device::cpu::State::Take;
                $d.rsp.cpu.branch_state.pc = br_target($d, $op);
            } else {
                $d.rsp.cpu.branch_state.state = device::cpu::State::NotTaken;
            }
        }
    };
}
macro_rules! su_branch_link {
    ($name:ident, |$d:ident, $op:ident| $cond:expr) => {
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
        pub fn $name($d: &mut device::Device, $op: u32) {
            if $cond {
                $d.rsp.cpu.branch_state.state = device::cpu::State::Take;
                $d.rsp.cpu.branch_state.pc = br_target($d, $op);
            } else {
                $d.rsp.cpu.branch_state.state = device::cpu::State::NotTaken;
            }
            $d.rsp.cpu.gpr[31] =
                ($d.rsp.regs2[device::rsp_interface::SP_PC_REG].wrapping_add(8)) & 0xFFF;
        }
    };
}
macro_rules! su_i {
    ($name:ident, |$a:ident, $imm:ident| $body:expr) => {
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
        pub fn $name(device: &mut device::Device, op: u32) {
            let $a = device.rsp.cpu.gpr[rs(op)];
            let $imm = imm(op);
            device.rsp.cpu.gpr[rt(op)] = $body;
        }
    };
}
macro_rules! su_r {
    ($name:ident, |$a:ident, $b:ident| $body:expr) => {
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
        pub fn $name(device: &mut device::Device, op: u32) {
            let $a = device.rsp.cpu.gpr[rs(op)];
            let $b = device.rsp.cpu.gpr[rt(op)];
            device.rsp.cpu.gpr[rd(op)] = $body;
        }
    };
}
macro_rules! su_sh {
    ($name:ident, |$v:ident, $sh:ident| $body:expr) => {
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
        pub fn $name(device: &mut device::Device, op: u32) {
            let $v = device.rsp.cpu.gpr[rt(op)];
            let $sh = sa(op);
            device.rsp.cpu.gpr[rd(op)] = $body;
        }
    };
}

// Jumps & Branches
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn j(device: &mut device::Device, op: u32) {
    if device::rsp_cpu::in_delay_slot_taken(device) {
        return;
    }
    device.rsp.cpu.branch_state.state = device::cpu::State::Take;
    device.rsp.cpu.branch_state.pc =
        ((device.rsp.regs2[device::rsp_interface::SP_PC_REG].wrapping_add(4)) & 0xF000_0000)
            | ((op & 0x03FF_FFFF) << 2);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn jal(device: &mut device::Device, op: u32) {
    let taken_ds = device::rsp_cpu::in_delay_slot_taken(device);
    device.rsp.cpu.gpr[31] = if taken_ds {
        device.rsp.cpu.branch_state.pc.wrapping_add(4) & 0xFFF
    } else {
        device.rsp.regs2[device::rsp_interface::SP_PC_REG].wrapping_add(8) & 0xFFF
    };
    if !taken_ds {
        device.rsp.cpu.branch_state.state = device::cpu::State::Take;
        device.rsp.cpu.branch_state.pc =
            ((device.rsp.regs2[device::rsp_interface::SP_PC_REG].wrapping_add(4)) & 0xF000_0000)
                | ((op & 0x03FF_FFFF) << 2);
    } else if !device::rsp_cpu::in_delay_slot(device) {
        device.rsp.cpu.branch_state.state = device::cpu::State::NotTaken;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn jr(device: &mut device::Device, op: u32) {
    if !device::rsp_cpu::in_delay_slot_taken(device) {
        device.rsp.cpu.branch_state.state = device::cpu::State::Take;
        device.rsp.cpu.branch_state.pc = device.rsp.cpu.gpr[rs(op)];
    } else if !device::rsp_cpu::in_delay_slot(device) {
        device.rsp.cpu.branch_state.state = device::cpu::State::NotTaken;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn jalr(device: &mut device::Device, op: u32) {
    let taken_ds = device::rsp_cpu::in_delay_slot_taken(device);
    if !taken_ds {
        device.rsp.cpu.branch_state.state = device::cpu::State::Take;
        device.rsp.cpu.branch_state.pc = device.rsp.cpu.gpr[rs(op)];
    } else if !device::rsp_cpu::in_delay_slot(device) {
        device.rsp.cpu.branch_state.state = device::cpu::State::NotTaken;
    }
    device.rsp.cpu.gpr[rd(op)] = if taken_ds {
        device.rsp.cpu.branch_state.pc.wrapping_add(4) & 0xFFF
    } else {
        device.rsp.regs2[device::rsp_interface::SP_PC_REG].wrapping_add(8) & 0xFFF
    };
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn break_(device: &mut device::Device, _op: u32) {
    device.rsp.cpu.broken = true;
}

su_branch!(beq, |d, op| d.rsp.cpu.gpr[rs(op)] == d.rsp.cpu.gpr[rt(op)]);
su_branch!(bne, |d, op| d.rsp.cpu.gpr[rs(op)] != d.rsp.cpu.gpr[rt(op)]);
su_branch!(blez, |d, op| (d.rsp.cpu.gpr[rs(op)] as i32) <= 0);
su_branch!(bgtz, |d, op| (d.rsp.cpu.gpr[rs(op)] as i32) > 0);
su_branch!(bltz, |d, op| (d.rsp.cpu.gpr[rs(op)] as i32) < 0);
su_branch!(bgez, |d, op| (d.rsp.cpu.gpr[rs(op)] as i32) >= 0);
su_branch_link!(bltzal, |d, op| (d.rsp.cpu.gpr[rs(op)] as i32) < 0);
su_branch_link!(bgezal, |d, op| (d.rsp.cpu.gpr[rs(op)] as i32) >= 0);

// ALU & Shifts
su_i!(addi, |a, imm| a.wrapping_add(se16(imm as i16)));
su_i!(addiu, |a, imm| a.wrapping_add(se16(imm as i16)));
su_i!(slti, |a, imm| ((a as i32) < (imm as i16 as i32)) as u32);
su_i!(sltiu, |a, imm| (a < se16(imm as i16)) as u32);
su_i!(andi, |a, imm| a & imm as u32);
su_i!(ori, |a, imm| a | imm as u32);
su_i!(xori, |a, imm| a ^ imm as u32);
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lui(device: &mut device::Device, op: u32) {
    device.rsp.cpu.gpr[rt(op)] = (imm(op) as u32) << 16;
}
su_r!(add, |a, b| a.wrapping_add(b));
su_r!(addu, |a, b| a.wrapping_add(b));
su_r!(sub, |a, b| a.wrapping_sub(b));
su_r!(subu, |a, b| a.wrapping_sub(b));
su_r!(and, |a, b| a & b);
su_r!(or, |a, b| a | b);
su_r!(xor, |a, b| a ^ b);
su_r!(nor, |a, b| !(a | b));
su_r!(slt, |a, b| ((a as i32) < (b as i32)) as u32);
su_r!(sltu, |a, b| (a < b) as u32);
su_sh!(sll, |v, sh| v << sh);
su_sh!(srl, |v, sh| v >> sh);
su_sh!(sra, |v, sh| ((v as i32) >> sh) as u32);
su_r!(sllv, |a, b| b << (a & 31));
su_r!(srlv, |a, b| b >> (a & 31));
su_r!(srav, |a, b| ((b as i32) >> (a & 31)) as u32);

// Scalar DMEM loads/stores (aligned fast-path with wrapping fallback)
#[inline]
fn read_dmem_u16(mem: &[u8; 0x2000], addr: u32) -> u16 {
    let a = (addr & 0xFFF) as usize;
    if a <= 0xFFE {
        u16::from_be_bytes([mem[a], mem[a + 1]])
    } else {
        u16::from_be_bytes([mem[a], mem[(a + 1) & 0xFFF]])
    }
}
#[inline]
fn read_dmem_u32(mem: &[u8; 0x2000], addr: u32) -> u32 {
    let a = (addr & 0xFFF) as usize;
    if a <= 0xFFC {
        u32::from_be_bytes([mem[a], mem[a + 1], mem[a + 2], mem[a + 3]])
    } else {
        u32::from_be_bytes([
            mem[a],
            mem[(a + 1) & 0xFFF],
            mem[(a + 2) & 0xFFF],
            mem[(a + 3) & 0xFFF],
        ])
    }
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lb(device: &mut device::Device, op: u32) {
    device.rsp.cpu.gpr[rt(op)] = device.rsp.mem[(su_addr(device, op) & 0xFFF) as usize] as i8 as u32;
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lbu(device: &mut device::Device, op: u32) {
    device.rsp.cpu.gpr[rt(op)] = device.rsp.mem[(su_addr(device, op) & 0xFFF) as usize] as u32;
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lh(device: &mut device::Device, op: u32) {
    device.rsp.cpu.gpr[rt(op)] = read_dmem_u16(&device.rsp.mem, su_addr(device, op)) as i16 as u32;
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lhu(device: &mut device::Device, op: u32) {
    device.rsp.cpu.gpr[rt(op)] = read_dmem_u16(&device.rsp.mem, su_addr(device, op)) as u32;
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lw(device: &mut device::Device, op: u32) {
    device.rsp.cpu.gpr[rt(op)] = read_dmem_u32(&device.rsp.mem, su_addr(device, op));
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lwu(device: &mut device::Device, op: u32) {
    lw(device, op);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn sb(device: &mut device::Device, op: u32) {
    let a = (su_addr(device, op) & 0xFFF) as usize;
    device.rsp.mem[a] = device.rsp.cpu.gpr[rt(op)] as u8;
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn sh(device: &mut device::Device, op: u32) {
    let a = (su_addr(device, op) & 0xFFF) as usize;
    let b = (device.rsp.cpu.gpr[rt(op)] as u16).to_be_bytes();
    device.rsp.mem[a] = b[0];
    device.rsp.mem[(a + 1) & 0xFFF] = b[1];
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn sw(device: &mut device::Device, op: u32) {
    let a = (su_addr(device, op) & 0xFFF) as usize;
    let b = device.rsp.cpu.gpr[rt(op)].to_be_bytes();
    if a <= 0xFFC {
        device.rsp.mem[a..a + 4].copy_from_slice(&b);
    } else {
        for i in 0..4 {
            device.rsp.mem[(a + i) & 0xFFF] = b[i];
        }
    }
}

// COP0 / COP2 scalar moves
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn mfc0(device: &mut device::Device, op: u32) {
    device.rsp.cpu.cycle_counter += 2;
    let reg = rd(op);
    device.rsp.cpu.gpr[rt(op)] = if reg < device::rsp_interface::SP_REGS_COUNT {
        device::rsp_interface::read_regs(device, (reg << 2) as u64, device::memory::AccessSize::Word)
    } else {
        device::rdp::read_regs_dpc(
            device,
            ((reg - device::rsp_interface::SP_REGS_COUNT) << 2) as u64,
            device::memory::AccessSize::Word,
        )
    };
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn mtc0(device: &mut device::Device, op: u32) {
    let reg = rd(op);
    let val = device.rsp.cpu.gpr[rt(op)];
    if reg < device::rsp_interface::SP_REGS_COUNT {
        device::rsp_interface::write_regs(device, (reg << 2) as u64, val, u32::MAX);
    } else {
        device::rdp::write_regs_dpc(
            device,
            ((reg - device::rsp_interface::SP_REGS_COUNT) << 2) as u64,
            val,
            u32::MAX,
        );
    }
    if reg == device::rsp_interface::SP_STATUS_REG && val & device::rsp_interface::SP_SET_HALT != 0
    {
        device.rsp.regs[device::rsp_interface::SP_STATUS_REG] &=
            !device::rsp_interface::SP_STATUS_HALT;
        device.rsp.cpu.halted = true;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn mfc2(device: &mut device::Device, op: u32) {
    let el = velement(op);
    let v = device.rsp.cpu.vpr[rd(op)];
    let hi = get_vpr8(v, el);
    let lo = get_vpr8(v, el + 1);
    device.rsp.cpu.gpr[rt(op)] = (((hi as u16) << 8) | lo as u16) as i16 as u32;
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn mtc2(device: &mut device::Device, op: u32) {
    let el = velement(op);
    let val = device.rsp.cpu.gpr[rt(op)];
    let v = &mut device.rsp.cpu.vpr[rd(op)];
    modify_vpr8(v, el, (val >> 8) as u8);
    if el != 15 {
        modify_vpr8(v, el + 1, val as u8);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn cfc2(device: &mut device::Device, op: u32) {
    let zero = unsafe { _mm_setzero_si128() };
    let (hi, lo) = match rd(op) & 3 {
        0 => (device.rsp.cpu.vcoh, device.rsp.cpu.vcol),
        1 => (device.rsp.cpu.vcch, device.rsp.cpu.vccl),
        _ => (zero, device.rsp.cpu.vce),
    };
    unsafe {
        let rev = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        device.rsp.cpu.gpr[rt(op)] =
            _mm_movemask_epi8(_mm_shuffle_epi8(_mm_packs_epi16(hi, lo), rev)) as i16 as u32;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn ctc2(device: &mut device::Device, op: u32) {
    let val = device.rsp.cpu.gpr[rt(op)];
    let mut zero = unsafe { _mm_setzero_si128() };
    let (hi, lo) = match rd(op) & 3 {
        0 => (&mut device.rsp.cpu.vcoh, &mut device.rsp.cpu.vcol),
        1 => (&mut device.rsp.cpu.vcch, &mut device.rsp.cpu.vccl),
        _ => (&mut zero, &mut device.rsp.cpu.vce),
    };
    unsafe {
        let mask = _mm_set_epi16(
            0x0101, 0x0202, 0x0404, 0x0808, 0x1010, 0x2020, 0x4040, 0x8080u16 as i16,
        );
        let z = _mm_setzero_si128();
        *lo = _mm_cmpeq_epi8(_mm_and_si128(_mm_set1_epi8(!val as i8), mask), z);
        *hi = _mm_cmpeq_epi8(_mm_and_si128(_mm_set1_epi8(!(val >> 8) as i8), mask), z);
    }
}

// LWC2 vector loads
#[inline]
fn load_vec_bytes(device: &mut device::Device, vt: usize, mut el: u8, end: u8, mut addr: u32) {
    let v = &mut device.rsp.cpu.vpr[vt];
    while el < end {
        modify_vpr8(v, el, device.rsp.mem[(addr & 0xFFF) as usize]);
        addr = addr.wrapping_add(1);
        el += 1;
    }
}
#[inline]
fn store_vec_bytes(device: &mut device::Device, vt: usize, mut el: u8, end: u8, mut addr: u32) {
    let v = device.rsp.cpu.vpr[vt];
    while el < end {
        device.rsp.mem[(addr & 0xFFF) as usize] = get_vpr8(v, el);
        addr = addr.wrapping_add(1);
        el += 1;
    }
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lbv(device: &mut device::Device, op: u32) {
    let a = vaddr(device, op, 0);
    modify_vpr8(&mut device.rsp.cpu.vpr[rt(op)], velement(op), device.rsp.mem[(a & 0xFFF) as usize]);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lsv(device: &mut device::Device, op: u32) {
    let a = vaddr(device, op, 1);
    let el = velement(op);
    if el.is_multiple_of(2) {
        let val = read_dmem_u16(&device.rsp.mem, a);
        modify_vpr16(&mut device.rsp.cpu.vpr[rt(op)], el / 2, val);
    } else {
        load_vec_bytes(device, rt(op), el, (el + 2).min(16), a);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn llv(device: &mut device::Device, op: u32) {
    let a = vaddr(device, op, 2);
    let el = velement(op);
    if el.is_multiple_of(4) {
        let val = read_dmem_u32(&device.rsp.mem, a);
        modify_vpr32(&mut device.rsp.cpu.vpr[rt(op)], el / 4, val);
    } else {
        load_vec_bytes(device, rt(op), el, (el + 4).min(16), a);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn ldv(device: &mut device::Device, op: u32) {
    let a = vaddr(device, op, 3);
    let el = velement(op);
    if el.is_multiple_of(8) {
        let mut val = 0u64;
        for i in 0..8 {
            val |= (device.rsp.mem[(a.wrapping_add(i) & 0xFFF) as usize] as u64) << (8 * (7 - i));
        }
        modify_vpr64(&mut device.rsp.cpu.vpr[rt(op)], el / 8, val);
    } else {
        load_vec_bytes(device, rt(op), el, (el + 8).min(16), a);
    }
}
#[inline]
fn read_dmem_u128(mem: &[u8; 0x2000], addr: u32) -> u128 {
    let a = (addr & 0xFFF) as usize;
    if a <= 0xFF0 {
        u128::from_be_bytes(mem[a..a + 16].try_into().unwrap())
    } else {
        let mut b = [0u8; 16];
        for i in 0..16 {
            b[i] = mem[(a + i) & 0xFFF];
        }
        u128::from_be_bytes(b)
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lqv(device: &mut device::Device, op: u32) {
    let a = vaddr(device, op, 4);
    let el = velement(op);
    if el == 0 && a.is_multiple_of(16) {
        modify_vpr128(&mut device.rsp.cpu.vpr[rt(op)], read_dmem_u128(&device.rsp.mem, a));
    } else {
        let end = (16 + el - (a & 15) as u8).min(16);
        load_vec_bytes(device, rt(op), el, end, a);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lrv(device: &mut device::Device, op: u32) {
    let mut a = vaddr(device, op, 4);
    let el = 16u8.wrapping_sub(((a & 15) as u8).wrapping_sub(velement(op)));
    a &= !15;
    if el == 0 {
        modify_vpr128(&mut device.rsp.cpu.vpr[rt(op)], read_dmem_u128(&device.rsp.mem, a));
    } else {
        load_vec_bytes(device, rt(op), el, 16, a);
    }
}
#[inline]
fn load_packed_vec(device: &mut device::Device, op: u32, shift: u32, step: u8, lshift: u32) {
    let mut a = vaddr(device, op, shift);
    let index = ((a & 7) as u8).wrapping_sub(velement(op));
    a &= !7;
    let mut val = 0u128;
    for i in 0..8u8 {
        let off = (index.wrapping_add(i * step) & 15) as u32;
        let b = device.rsp.mem[(a.wrapping_add(off) & 0xFFF) as usize] as u16;
        val |= ((b << lshift) as u128) << (16 * (7 - i as u32));
    }
    modify_vpr128(&mut device.rsp.cpu.vpr[rt(op)], val);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lpv(device: &mut device::Device, op: u32) {
    load_packed_vec(device, op, 3, 1, 8);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn luv(device: &mut device::Device, op: u32) {
    load_packed_vec(device, op, 3, 1, 7);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lhv(device: &mut device::Device, op: u32) {
    load_packed_vec(device, op, 4, 2, 7);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lfv(device: &mut device::Device, op: u32) {
    let mut a = vaddr(device, op, 4);
    let index = ((a & 7) as u8).wrapping_sub(velement(op));
    a &= !7;
    let start = velement(op);
    let end = (start + 8).min(16);
    let mut tmp = unsafe { _mm_setzero_si128() };
    for offset in 0..4u8 {
        let o0 = (index.wrapping_add(offset * 4) & 15) as u32;
        let o1 = (index.wrapping_add(offset * 4 + 8) & 15) as u32;
        modify_vpr16(&mut tmp, offset, (device.rsp.mem[(a.wrapping_add(o0) & 0xFFF) as usize] as u16) << 7);
        modify_vpr16(&mut tmp, offset + 4, (device.rsp.mem[(a.wrapping_add(o1) & 0xFFF) as usize] as u16) << 7);
    }
    let v = &mut device.rsp.cpu.vpr[rt(op)];
    for offset in start..end {
        modify_vpr8(v, offset, get_vpr8(tmp, offset));
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn lwv(_device: &mut device::Device, _op: u32) {}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn ltv(device: &mut device::Device, op: u32) {
    let mut a = vaddr(device, op, 4);
    let begin = a & !7;
    let el = velement(op);
    a = begin + ((el as u32 + (a & 8)) & 15);
    let vtbase = rt(op) & !7;
    let mut vtoff = (el as usize) >> 1;
    for i in 0..8u8 {
        let v = &mut device.rsp.cpu.vpr[vtbase + vtoff];
        for half in 0..2u8 {
            modify_vpr8(v, i * 2 + half, device.rsp.mem[(a & 0xFFF) as usize]);
            a += 1;
            if a == begin + 16 {
                a = begin;
            }
        }
        vtoff = (vtoff + 1) & 7;
    }
}

// SWC2 vector stores (bounds-safe wrapping at 0xFFF prevents DMEM->IMEM overflow)
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn sbv(device: &mut device::Device, op: u32) {
    let a = vaddr(device, op, 0);
    device.rsp.mem[(a & 0xFFF) as usize] = get_vpr8(device.rsp.cpu.vpr[rt(op)], velement(op));
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn ssv(device: &mut device::Device, op: u32) {
    let a = vaddr(device, op, 1);
    let el = velement(op);
    let start = (a & 0xFFF) as usize;
    if el.is_multiple_of(2) && start <= 0xFFE {
        device.rsp.mem[start..start + 2]
            .copy_from_slice(&get_vpr16(device.rsp.cpu.vpr[rt(op)], el / 2).to_be_bytes());
    } else {
        store_vec_bytes(device, rt(op), el, el + 2, a);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn slv(device: &mut device::Device, op: u32) {
    let a = vaddr(device, op, 2);
    let el = velement(op);
    let start = (a & 0xFFF) as usize;
    if el.is_multiple_of(4) && start <= 0xFFC {
        device.rsp.mem[start..start + 4]
            .copy_from_slice(&get_vpr32(device.rsp.cpu.vpr[rt(op)], el / 4).to_be_bytes());
    } else {
        store_vec_bytes(device, rt(op), el, el + 4, a);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn sdv(device: &mut device::Device, op: u32) {
    let a = vaddr(device, op, 3);
    let el = velement(op);
    let start = (a & 0xFFF) as usize;
    if el.is_multiple_of(8) && start <= 0xFF8 {
        device.rsp.mem[start..start + 8]
            .copy_from_slice(&get_vpr64(device.rsp.cpu.vpr[rt(op)], el / 8).to_be_bytes());
    } else {
        store_vec_bytes(device, rt(op), el, el + 8, a);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn sqv(device: &mut device::Device, op: u32) {
    let a = vaddr(device, op, 4);
    let el = velement(op);
    if el == 0 && a.is_multiple_of(16) {
        let start = (a & 0xFFF) as usize;
        device.rsp.mem[start..start + 16]
            .copy_from_slice(&get_vpr128(device.rsp.cpu.vpr[rt(op)]).to_be_bytes());
    } else {
        store_vec_bytes(device, rt(op), el, el + (16 - (a & 15)) as u8, a);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn srv(device: &mut device::Device, op: u32) {
    let mut a = vaddr(device, op, 4);
    let mut el = velement(op);
    let end = el + (a & 15) as u8;
    let base = (16 - (a & 15)) as u8;
    a &= !15;
    if el == 0 && base == 0 {
        let start = (a & 0xFFF) as usize;
        device.rsp.mem[start..start + 16]
            .copy_from_slice(&get_vpr128(device.rsp.cpu.vpr[rt(op)]).to_be_bytes());
    } else {
        let v = device.rsp.cpu.vpr[rt(op)];
        while el < end {
            device.rsp.mem[(a & 0xFFF) as usize] = get_vpr8(v, el + base);
            a = a.wrapping_add(1);
            el += 1;
        }
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn spv(device: &mut device::Device, op: u32) {
    let mut a = vaddr(device, op, 3);
    let v = device.rsp.cpu.vpr[rt(op)];
    let start = velement(op);
    for el in start..start + 8 {
        device.rsp.mem[(a & 0xFFF) as usize] = if (el & 15) < 8 {
            get_vpr8(v, (el & 7) << 1)
        } else {
            (get_vpr16(v, el) >> 7) as u8
        };
        a = a.wrapping_add(1);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn suv(device: &mut device::Device, op: u32) {
    let mut a = vaddr(device, op, 3);
    let v = device.rsp.cpu.vpr[rt(op)];
    let start = velement(op);
    for el in start..start + 8 {
        device.rsp.mem[(a & 0xFFF) as usize] = if (el & 15) < 8 {
            (get_vpr16(v, el) >> 7) as u8
        } else {
            get_vpr8(v, (el & 7) << 1)
        };
        a = a.wrapping_add(1);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn shv(device: &mut device::Device, op: u32) {
    let mut a = vaddr(device, op, 4);
    let el = velement(op);
    let index = (a & 7) as u8;
    a &= !7;
    let v = device.rsp.cpu.vpr[rt(op)];
    for off in 0..8u8 {
        let bv = el + off * 2;
        let val = (get_vpr8(v, bv) << 1) | (get_vpr8(v, bv + 1) >> 7);
        device.rsp.mem[((a + ((index + off * 2) & 15) as u32) & 0xFFF) as usize] = val;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn sfv(device: &mut device::Device, op: u32) {
    let mut a = vaddr(device, op, 4);
    let base = a & 7;
    a &= !7;
    let elements = match velement(op) {
        0 | 15 => [0, 1, 2, 3],
        1 => [6, 7, 4, 5],
        4 => [1, 2, 3, 0],
        5 => [7, 4, 5, 6],
        8 => [4, 5, 6, 7],
        11 => [3, 0, 1, 2],
        12 => [5, 6, 7, 4],
        _ => {
            for off in (0..16).step_by(4) {
                device.rsp.mem[((a + ((base + off) & 15)) & 0xFFF) as usize] = 0;
            }
            return;
        }
    };
    let v = device.rsp.cpu.vpr[rt(op)];
    for (idx, el) in elements.into_iter().enumerate() {
        device.rsp.mem[((a + ((base + idx as u32 * 4) & 15)) & 0xFFF) as usize] =
            (get_vpr16(v, el) >> 7) as u8;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn swv(device: &mut device::Device, op: u32) {
    let mut a = vaddr(device, op, 4);
    let start = velement(op);
    let mut base = a & 7;
    a &= !7;
    let v = device.rsp.cpu.vpr[rt(op)];
    for el in start..start + 16 {
        device.rsp.mem[((a + (base & 15)) & 0xFFF) as usize] = get_vpr8(v, el);
        base += 1;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn stv(device: &mut device::Device, op: u32) {
    let mut a = vaddr(device, op, 4);
    let start = rt(op) & !7;
    let el_base = velement(op) & !1;
    let mut el = 16 - el_base;
    let mut base = (a & 7).wrapping_sub(el_base as u32);
    a &= !7;
    for off in start..start + 8 {
        let v = device.rsp.cpu.vpr[off];
        for _ in 0..2 {
            device.rsp.mem[((a + (base & 15)) & 0xFFF) as usize] = get_vpr8(v, el);
            base = base.wrapping_add(1);
            el += 1;
        }
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn special_reserved(device: &mut device::Device, op: u32) {
    let a = device.rsp.cpu.gpr[rs(op)];
    device.rsp.cpu.gpr[rd(op)] = a >> (a & 31);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn reserved(_device: &mut device::Device, _op: u32) {}
