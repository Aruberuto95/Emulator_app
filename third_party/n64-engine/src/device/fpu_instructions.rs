use crate::device;

#[inline]
pub fn fs(opcode: u32) -> usize {
    ((opcode >> 11) & 0x1F) as usize
}
#[inline]
pub fn ft(opcode: u32) -> usize {
    ((opcode >> 16) & 0x1F) as usize
}
#[inline]
fn fd(opcode: u32) -> usize {
    ((opcode >> 6) & 0x1F) as usize
}
#[inline]
fn to_i32_vr4300(v: f64) -> u32 {
    if v.is_nan() || !(i32::MIN as f64..=i32::MAX as f64).contains(&v) {
        i32::MAX as u32
    } else {
        v as i32 as u32
    }
}
#[inline]
fn to_i64_vr4300(v: f64) -> u64 {
    if v.is_nan() || !(-9223372036854775808.0..9223372036854775808.0).contains(&v) {
        i64::MAX as u64
    } else {
        v as i64 as u64
    }
}

macro_rules! bc1_op {
    ($name:ident, $cmp_taken:expr, $miss:ident) => {
        pub fn $name(device: &mut device::Device, opcode: u32) {
            let cond = (device.cpu.cop1.fcr31 & device::cop1::FCR31_CMP_BIT != 0) == $cmp_taken;
            if cond {
                device::cpu_instructions::check_relative_idle_loop(device, opcode);
                device.cpu.branch_state.state = device::cpu::State::Take;
                device.cpu.branch_state.pc = device.cpu.pc.wrapping_add(
                    device::cpu_instructions::se16(device::cpu_instructions::imm(opcode) as i16)
                        << 2,
                ).wrapping_add(4);
            } else {
                device.cpu.branch_state.state = device::cpu::State::$miss;
            }
        }
    };
}
bc1_op!(bc1f, false, NotTaken);
bc1_op!(bc1t, true, NotTaken);
bc1_op!(bc1fl, false, Discard);
bc1_op!(bc1tl, true, Discard);

macro_rules! fpu_bin {
    ($name:ident, $get:ident, $set:ident, $cycles:expr, |$a:ident, $b:ident| $body:expr $(, $clear:expr)?) => {
        pub fn $name(device: &mut device::Device, opcode: u32) {
            let $a = device::cop1::$get(device, fs(opcode));
            let $b = device::cop1::$get(device, ft(opcode));
            device::cop1::$set(device, fd(opcode), $body $(, $clear)?);
            device::cop0::add_cycles(device, $cycles);
        }
    };
}
macro_rules! fpu_un {
    ($name:ident, $get:ident, $set:ident, $cycles:expr, |$a:ident| $body:expr $(, $clear:expr)?) => {
        pub fn $name(device: &mut device::Device, opcode: u32) {
            let $a = device::cop1::$get(device, fs(opcode));
            device::cop1::$set(device, fd(opcode), $body $(, $clear)?);
            if $cycles != 0 {
                device::cop0::add_cycles(device, $cycles);
            }
        }
    };
}

// Single precision
fpu_bin!(add_s, get_fpr_single, set_fpr_single, 2, |a, b| a + b, true);
fpu_bin!(sub_s, get_fpr_single, set_fpr_single, 2, |a, b| a - b, true);
fpu_bin!(mul_s, get_fpr_single, set_fpr_single, 4, |a, b| a * b, true);
fpu_bin!(div_s, get_fpr_single, set_fpr_single, 28, |a, b| a / b, true);
fpu_un!(sqrt_s, get_fpr_single, set_fpr_single, 28, |a| a.sqrt(), true);
fpu_un!(abs_s, get_fpr_single, set_fpr_single, 2, |a| a.abs(), true);
fpu_un!(mov_s, get_fpr_u32, set_fpr_u32, 0, |a| a, false);
fpu_un!(neg_s, get_fpr_single, set_fpr_single, 0, |a| -a, true);
fpu_un!(round_l_s, get_fpr_single, set_fpr_u64, 4, |a| to_i64_vr4300(a.round_ties_even() as f64));
fpu_un!(trunc_l_s, get_fpr_single, set_fpr_u64, 4, |a| to_i64_vr4300(a.trunc() as f64));
fpu_un!(ceil_l_s, get_fpr_single, set_fpr_u64, 4, |a| to_i64_vr4300(a.ceil() as f64));
fpu_un!(floor_l_s, get_fpr_single, set_fpr_u64, 4, |a| to_i64_vr4300(a.floor() as f64));
fpu_un!(round_w_s, get_fpr_single, set_fpr_u32, 4, |a| to_i32_vr4300(a.round_ties_even() as f64), true);
fpu_un!(trunc_w_s, get_fpr_single, set_fpr_u32, 4, |a| to_i32_vr4300(a.trunc() as f64), true);
fpu_un!(ceil_w_s, get_fpr_single, set_fpr_u32, 4, |a| to_i32_vr4300(a.ceil() as f64), true);
fpu_un!(floor_w_s, get_fpr_single, set_fpr_u32, 4, |a| to_i32_vr4300(a.floor() as f64), true);
fpu_un!(cvt_d_s, get_fpr_single, set_fpr_double, 4, |a| a as f64);

// Double precision
fpu_bin!(add_d, get_fpr_double, set_fpr_double, 2, |a, b| a + b);
fpu_bin!(sub_d, get_fpr_double, set_fpr_double, 2, |a, b| a - b);
fpu_bin!(mul_d, get_fpr_double, set_fpr_double, 7, |a, b| a * b);
fpu_bin!(div_d, get_fpr_double, set_fpr_double, 57, |a, b| a / b);
fpu_un!(sqrt_d, get_fpr_double, set_fpr_double, 57, |a| a.sqrt());
fpu_un!(abs_d, get_fpr_double, set_fpr_double, 2, |a| a.abs());
fpu_un!(mov_d, get_fpr_u64, set_fpr_u64, 0, |a| a);
fpu_un!(neg_d, get_fpr_double, set_fpr_double, 0, |a| -a);
fpu_un!(round_l_d, get_fpr_double, set_fpr_u64, 4, |a| to_i64_vr4300(a.round_ties_even()));
fpu_un!(trunc_l_d, get_fpr_double, set_fpr_u64, 4, |a| to_i64_vr4300(a.trunc()));
fpu_un!(ceil_l_d, get_fpr_double, set_fpr_u64, 4, |a| to_i64_vr4300(a.ceil()));
fpu_un!(floor_l_d, get_fpr_double, set_fpr_u64, 4, |a| to_i64_vr4300(a.floor()));
fpu_un!(round_w_d, get_fpr_double, set_fpr_u32, 4, |a| to_i32_vr4300(a.round_ties_even()), true);
fpu_un!(trunc_w_d, get_fpr_double, set_fpr_u32, 4, |a| to_i32_vr4300(a.trunc()), true);
fpu_un!(ceil_w_d, get_fpr_double, set_fpr_u32, 4, |a| to_i32_vr4300(a.ceil()), true);
fpu_un!(floor_w_d, get_fpr_double, set_fpr_u32, 4, |a| to_i32_vr4300(a.floor()), true);
fpu_un!(cvt_s_d, get_fpr_double, set_fpr_single, 4, |a| a as f32, true);

// Integer -> Float conversions
fpu_un!(cvt_s_l, get_fpr_u64, set_fpr_single, 4, |a| (a as i64) as f32, true);
fpu_un!(cvt_d_l, get_fpr_u64, set_fpr_double, 4, |a| (a as i64) as f64);
fpu_un!(cvt_s_w, get_fpr_u32, set_fpr_single, 4, |a| (a as i32) as f32, true);
fpu_un!(cvt_d_w, get_fpr_u32, set_fpr_double, 4, |a| (a as i32) as f64);

macro_rules! cvt_rm {
    ($name:ident, $r0:ident, $r1:ident, $r2:ident, $r3:ident) => {
        pub fn $name(device: &mut device::Device, opcode: u32) {
            match device.cpu.cop1.fcr31 & 3 {
                0 => $r0(device, opcode),
                1 => $r1(device, opcode),
                2 => $r2(device, opcode),
                _ => $r3(device, opcode),
            }
        }
    };
}
cvt_rm!(cvt_w_s, round_w_s, trunc_w_s, ceil_w_s, floor_w_s);
cvt_rm!(cvt_l_s, round_l_s, trunc_l_s, ceil_l_s, floor_l_s);
cvt_rm!(cvt_w_d, round_w_d, trunc_w_d, ceil_w_d, floor_w_d);
cvt_rm!(cvt_l_d, round_l_d, trunc_l_d, ceil_l_d, floor_l_d);

// Unified IEEE-754 / MIPS COP1 condition compare (replaces 32 functions).
pub fn cmp_s(device: &mut device::Device, opcode: u32) {
    let a = device::cop1::get_fpr_single(device, fs(opcode));
    let b = device::cop1::get_fpr_single(device, ft(opcode));
    let cond = if a.is_nan() || b.is_nan() {
        opcode & 1 != 0
    } else {
        (opcode & 2 != 0 && a == b) || (opcode & 4 != 0 && a < b)
    };
    if cond {
        device.cpu.cop1.fcr31 |= device::cop1::FCR31_CMP_BIT;
    } else {
        device.cpu.cop1.fcr31 &= !device::cop1::FCR31_CMP_BIT;
    }
}

pub fn cmp_d(device: &mut device::Device, opcode: u32) {
    let a = device::cop1::get_fpr_double(device, fs(opcode));
    let b = device::cop1::get_fpr_double(device, ft(opcode));
    let cond = if a.is_nan() || b.is_nan() {
        opcode & 1 != 0
    } else {
        (opcode & 2 != 0 && a == b) || (opcode & 4 != 0 && a < b)
    };
    if cond {
        device.cpu.cop1.fcr31 |= device::cop1::FCR31_CMP_BIT;
    } else {
        device.cpu.cop1.fcr31 &= !device::cop1::FCR31_CMP_BIT;
    }
}
