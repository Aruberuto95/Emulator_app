use crate::{device, savestates};

const FCR31_CAUSE_UNIMP_BIT: u32 = 1 << 17;
pub const FCR31_CMP_BIT: u32 = 1 << 23;
const FCR31_FS_BIT: u32 = 1 << 24;
const FCR31_CAUSE_MASK: u32 = 0x0003_F000;
const FCR31_ENABLE_MASK: u32 = 0x0000_0F80;
const FCR31_WRITE_MASK: u32 = 0x0183_FFFF;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Cop1 {
    pub fcr0: u32,
    pub fcr31: u32,
    #[serde(skip)]
    pub flush_mode: u8,
    pub fgr32: [u32; 32],
    pub fgr64: [u64; 32],
    #[serde(skip, default = "savestates::default_instructions")]
    pub instrs: [fn(&mut device::Device, u32); 32],
    #[serde(skip, default = "savestates::default_instructions")]
    pub b_instrs: [fn(&mut device::Device, u32); 4],
    #[serde(skip, default = "savestates::default_instructions")]
    pub s_instrs: [fn(&mut device::Device, u32); 64],
    #[serde(skip, default = "savestates::default_instructions")]
    pub d_instrs: [fn(&mut device::Device, u32); 64],
    #[serde(skip, default = "savestates::default_instructions")]
    pub w_instrs: [fn(&mut device::Device, u32); 64],
    #[serde(skip, default = "savestates::default_instructions")]
    pub l_instrs: [fn(&mut device::Device, u32); 64],
}

#[inline]
fn cu1_enabled(device: &device::Device) -> bool {
    device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] & device::cop0::COP0_STATUS_CU1 != 0
}

#[inline]
fn fr_enabled(device: &device::Device) -> bool {
    device.cpu.cop0.regs[device::cop0::COP0_STATUS_REG] & device::cop0::COP0_STATUS_FR != 0
}

macro_rules! cu1_guard {
    ($device:expr) => {
        if !cu1_enabled($device) {
            return unusable($device, 0);
        }
    };
}

#[inline]
fn fpu_addr(device: &device::Device, opcode: u32) -> u64 {
    device.cpu.gpr[device::cpu_instructions::rs(opcode)]
        .wrapping_add(device::cpu_instructions::se16(device::cpu_instructions::imm(opcode) as i16))
}

pub fn lwc1(device: &mut device::Device, opcode: u32) {
    cu1_guard!(device);
    let (phys, cached, err) =
        device::memory::translate_address(device, fpu_addr(device, opcode), device::memory::AccessType::Read);
    if err {
        return;
    }
    let val = device::memory::data_read(device, phys, device::memory::AccessSize::Word, cached);
    set_fpr_u32(device, device::fpu_instructions::ft(opcode), val, false);
}

pub fn ldc1(device: &mut device::Device, opcode: u32) {
    cu1_guard!(device);
    let (phys, cached, err) =
        device::memory::translate_address(device, fpu_addr(device, opcode), device::memory::AccessType::Read);
    if err {
        return;
    }
    let val = device::memory::data_read_64(device, phys, cached);
    set_fpr_u64(device, device::fpu_instructions::ft(opcode), val);
}

pub fn swc1(device: &mut device::Device, opcode: u32) {
    cu1_guard!(device);
    let (phys, cached, err) =
        device::memory::translate_address(device, fpu_addr(device, opcode), device::memory::AccessType::Write);
    if err {
        return;
    }
    let val = get_fpr_u32(device, device::fpu_instructions::ft(opcode));
    device::memory::data_write(device, phys, val, 0xFFFF_FFFF, cached);
}

pub fn sdc1(device: &mut device::Device, opcode: u32) {
    cu1_guard!(device);
    let (phys, cached, err) =
        device::memory::translate_address(device, fpu_addr(device, opcode), device::memory::AccessType::Write);
    if err {
        return;
    }
    let val = get_fpr_u64(device, device::fpu_instructions::ft(opcode));
    device::memory::data_write_64(device, phys, val, u64::MAX, cached);
}

fn mfc1(device: &mut device::Device, opcode: u32) {
    cu1_guard!(device);
    let val = get_fpr_u32(device, device::fpu_instructions::fs(opcode));
    device.cpu.gpr[device::cpu_instructions::rt(opcode)] = device::cpu_instructions::se32(val as i32);
}

fn dmfc1(device: &mut device::Device, opcode: u32) {
    cu1_guard!(device);
    device.cpu.gpr[device::cpu_instructions::rt(opcode)] =
        get_fpr_u64(device, device::fpu_instructions::fs(opcode));
}

fn cfc1(device: &mut device::Device, opcode: u32) {
    cu1_guard!(device);
    let val = match device::fpu_instructions::fs(opcode) {
        0 => device.cpu.cop1.fcr0,
        31 => device.cpu.cop1.fcr31,
        _ => 0,
    };
    device.cpu.gpr[device::cpu_instructions::rt(opcode)] = device::cpu_instructions::se32(val as i32);
}

fn unimp_fp(device: &mut device::Device, _opcode: u32) {
    cu1_guard!(device);
    device.cpu.cop1.fcr31 = (device.cpu.cop1.fcr31 & !FCR31_CAUSE_MASK) | FCR31_CAUSE_UNIMP_BIT;
    device::exceptions::floating_point_exception(device);
}

fn mtc1(device: &mut device::Device, opcode: u32) {
    cu1_guard!(device);
    let val = device.cpu.gpr[device::cpu_instructions::rt(opcode)] as u32;
    set_fpr_u32(device, device::fpu_instructions::fs(opcode), val, false);
}

fn dmtc1(device: &mut device::Device, opcode: u32) {
    cu1_guard!(device);
    let val = device.cpu.gpr[device::cpu_instructions::rt(opcode)];
    set_fpr_u64(device, device::fpu_instructions::fs(opcode), val);
}

fn ctc1(device: &mut device::Device, opcode: u32) {
    cu1_guard!(device);
    if device::fpu_instructions::fs(opcode) != 31 {
        return;
    }
    let fcr31 = device.cpu.gpr[device::cpu_instructions::rt(opcode)] as u32 & FCR31_WRITE_MASK;
    device.cpu.cop1.fcr31 = fcr31;
    let ftz = u8::from((fcr31 & 2) == 0 || (fcr31 & FCR31_FS_BIT) != 0);
    if ftz != device.cpu.cop1.flush_mode {
        device.cpu.cop1.flush_mode = ftz;
        #[allow(deprecated)]
        unsafe {
            std::arch::x86_64::_MM_SET_FLUSH_ZERO_MODE(if ftz != 0 {
                std::arch::x86_64::_MM_FLUSH_ZERO_ON
            } else {
                std::arch::x86_64::_MM_FLUSH_ZERO_OFF
            });
        }
    }
    if ((fcr31 & FCR31_CAUSE_MASK) >> 5) & (fcr31 & FCR31_ENABLE_MASK) != 0
        || (fcr31 & FCR31_CAUSE_UNIMP_BIT) != 0
    {
        device::exceptions::floating_point_exception(device);
    }
}

macro_rules! cop1_dispatch {
    ($name:ident, $table:ident, $shift:expr, $mask:expr) => {
        fn $name(device: &mut device::Device, opcode: u32) {
            cu1_guard!(device);
            device.cpu.cop1.$table[((opcode >> $shift) & $mask) as usize](device, opcode);
        }
    };
}
cop1_dispatch!(execute_cop1_b, b_instrs, 16, 0x3);
cop1_dispatch!(execute_cop1_s, s_instrs, 0, 0x3F);
cop1_dispatch!(execute_cop1_d, d_instrs, 0, 0x3F);
cop1_dispatch!(execute_cop1_l, l_instrs, 0, 0x3F);
cop1_dispatch!(execute_cop1_w, w_instrs, 0, 0x3F);

fn unusable(device: &mut device::Device, _opcode: u32) {
    device::exceptions::cop_unusable_exception(device, device::cop0::COP0_CAUSE_CE1);
}

pub fn reserved(device: &mut device::Device, _opcode: u32) {
    cu1_guard!(device);
    device::exceptions::reserved_exception(device, device::cop0::COP0_CAUSE_CE1);
}

#[inline]
pub fn set_fpr_u32(device: &mut device::Device, index: usize, value: u32, clear_high: bool) {
    if !fr_enabled(device) {
        device.cpu.cop1.fgr32[index] = value;
    } else if clear_high {
        device.cpu.cop1.fgr64[index] = value as u64;
    } else {
        device.cpu.cop1.fgr64[index] =
            (device.cpu.cop1.fgr64[index] & 0xFFFF_FFFF_0000_0000) | value as u64;
    }
}

#[inline]
pub fn get_fpr_u32(device: &device::Device, index: usize) -> u32 {
    if !fr_enabled(device) {
        device.cpu.cop1.fgr32[index]
    } else {
        device.cpu.cop1.fgr64[index] as u32
    }
}

#[inline]
pub fn set_fpr_single(device: &mut device::Device, index: usize, value: f32, clear_high: bool) {
    set_fpr_u32(device, index, value.to_bits(), clear_high);
}

#[inline]
pub fn get_fpr_single(device: &device::Device, index: usize) -> f32 {
    f32::from_bits(get_fpr_u32(device, index))
}

#[inline]
pub fn set_fpr_u64(device: &mut device::Device, index: usize, value: u64) {
    if !fr_enabled(device) {
        let base = index & !1;
        device.cpu.cop1.fgr32[base] = value as u32;
        device.cpu.cop1.fgr32[base + 1] = (value >> 32) as u32;
    } else {
        device.cpu.cop1.fgr64[index] = value;
    }
}

#[inline]
pub fn get_fpr_u64(device: &device::Device, index: usize) -> u64 {
    if !fr_enabled(device) {
        let base = index & !1;
        device.cpu.cop1.fgr32[base] as u64 | ((device.cpu.cop1.fgr32[base + 1] as u64) << 32)
    } else {
        device.cpu.cop1.fgr64[index]
    }
}

#[inline]
pub fn set_fpr_double(device: &mut device::Device, index: usize, value: f64) {
    set_fpr_u64(device, index, value.to_bits());
}

#[inline]
pub fn get_fpr_double(device: &device::Device, index: usize) -> f64 {
    f64::from_bits(get_fpr_u64(device, index))
}

pub fn map_instructions(device: &mut device::Device) {
    use device::fpu_instructions as f;
    let c = &mut device.cpu.cop1;
    c.b_instrs = [f::bc1f, f::bc1t, f::bc1fl, f::bc1tl];

    c.s_instrs = [reserved; 64];
    let s_ops: [fn(&mut device::Device, u32); 16] = [
        f::add_s, f::sub_s, f::mul_s, f::div_s, f::sqrt_s, f::abs_s, f::mov_s, f::neg_s,
        f::round_l_s, f::trunc_l_s, f::ceil_l_s, f::floor_l_s,
        f::round_w_s, f::trunc_w_s, f::ceil_w_s, f::floor_w_s,
    ];
    c.s_instrs[..16].copy_from_slice(&s_ops);
    c.s_instrs[33] = f::cvt_d_s;
    c.s_instrs[36] = f::cvt_w_s;
    c.s_instrs[37] = f::cvt_l_s;
    c.s_instrs[48..64].fill(f::cmp_s);

    c.d_instrs = [reserved; 64];
    let d_ops: [fn(&mut device::Device, u32); 16] = [
        f::add_d, f::sub_d, f::mul_d, f::div_d, f::sqrt_d, f::abs_d, f::mov_d, f::neg_d,
        f::round_l_d, f::trunc_l_d, f::ceil_l_d, f::floor_l_d,
        f::round_w_d, f::trunc_w_d, f::ceil_w_d, f::floor_w_d,
    ];
    c.d_instrs[..16].copy_from_slice(&d_ops);
    c.d_instrs[32] = f::cvt_s_d;
    c.d_instrs[36] = f::cvt_w_d;
    c.d_instrs[37] = f::cvt_l_d;
    c.d_instrs[48..64].fill(f::cmp_d);

    c.l_instrs = [reserved; 64];
    c.l_instrs[32] = f::cvt_s_l;
    c.l_instrs[33] = f::cvt_d_l;

    c.w_instrs = [reserved; 64];
    c.w_instrs[32] = f::cvt_s_w;
    c.w_instrs[33] = f::cvt_d_w;

    c.instrs = [reserved; 32];
    for &(i, func) in &[
        (0, mfc1 as fn(&mut device::Device, u32)),
        (1, dmfc1),
        (2, cfc1),
        (3, unimp_fp),
        (4, mtc1),
        (5, dmtc1),
        (6, ctc1),
        (7, unimp_fp),
        (8, execute_cop1_b),
        (16, execute_cop1_s),
        (17, execute_cop1_d),
        (20, execute_cop1_w),
        (21, execute_cop1_l),
    ] {
        c.instrs[i] = func;
    }
}

pub fn init(device: &mut device::Device) {
    set_fgr_registers(device, 0);
    device.cpu.cop1.fcr0 = 0x0A00;
    map_instructions(device);
}

pub fn set_fgr_registers(device: &mut device::Device, status_reg: u64) {
    let c = &mut device.cpu.cop1;
    if (status_reg & device::cop0::COP0_STATUS_FR) == 0 {
        for i in (0..32).step_by(2) {
            let v = c.fgr64[i];
            c.fgr32[i] = v as u32;
            c.fgr32[i + 1] = (v >> 32) as u32;
        }
    } else {
        for i in (0..32).step_by(2) {
            c.fgr64[i] = c.fgr32[i] as u64 | ((c.fgr32[i + 1] as u64) << 32);
        }
    }
}
