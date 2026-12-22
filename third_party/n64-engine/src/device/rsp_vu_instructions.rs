// Keep upstream intrinsic safety blocks visible when comparing engine updates.
#![allow(unused_unsafe)]
use crate::device;
use crate::device::rsp_su_instructions::{get_vpr16, modify_vpr16};
use std::arch::x86_64::*;

#[inline]
fn vt(op: u32) -> usize {
    ((op >> 16) & 0x1F) as usize
}
#[inline]
fn ve(op: u32) -> usize {
    ((op >> 21) & 0xF) as usize
}
#[inline]
fn vs(op: u32) -> usize {
    ((op >> 11) & 0x1F) as usize
}
#[inline]
fn vd(op: u32) -> usize {
    ((op >> 6) & 0x1F) as usize
}
#[inline]
fn de(op: u32) -> u8 {
    ((op >> 11) & 0x7) as u8
}
#[inline]
fn clamp_s32(v: i32) -> i16 {
    v.clamp(-32768, 32767) as i16
}
#[inline]
fn clamp_s64(v: i64) -> i16 {
    v.clamp(-32768, 32767) as i16
}
#[inline]
fn s_clip(x: i64, bits: u32) -> i64 {
    let b = 1u64 << (bits - 1);
    let m = b * 2 - 1;
    (((x as u64 & m) ^ b).wrapping_sub(b)) as i64
}
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
fn vte(device: &device::Device, reg: usize, index: usize) -> __m128i {
    unsafe {
        let mask = _mm_load_si128(device::rsp_cpu::SHUFFLE[index].0.as_ptr().cast());
        _mm_shuffle_epi8(device.rsp.cpu.vpr[reg], mask)
    }
}
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
fn acc_mul_frac(device: &mut device::Device, op: u32) -> (__m128i, __m128i) {
    let v_s = device.rsp.cpu.vpr[vs(op)];
    let v_t = vte(device, vt(op), ve(op));
    unsafe {
        let mut lo = _mm_mullo_epi16(v_s, v_t);
        let round = _mm_slli_epi16(_mm_cmpeq_epi16(_mm_setzero_si128(), _mm_setzero_si128()), 15);
        let sign1 = _mm_srli_epi16(lo, 15);
        lo = _mm_add_epi16(lo, lo);
        let hi = _mm_slli_epi16(_mm_mulhi_epi16(v_s, v_t), 1);
        let sign2 = _mm_srli_epi16(lo, 15);
        let c = &mut device.rsp.cpu;
        c.accl = _mm_add_epi16(round, lo);
        c.accm = _mm_add_epi16(hi, _mm_add_epi16(sign1, sign2));
        let neq = _mm_cmpeq_epi16(v_s, v_t);
        let neg = _mm_srai_epi16(c.accm, 15);
        c.acch = _mm_andnot_si128(neq, neg);
        (neq, neg)
    }
}
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
fn acc_mac_frac(device: &mut device::Device, op: u32) {
    let v_s = device.rsp.cpu.vpr[vs(op)];
    let v_t = vte(device, vt(op), ve(op));
    unsafe {
        let zero = _mm_setzero_si128();
        let mut lo = _mm_mullo_epi16(v_s, v_t);
        let mut hi = _mm_mulhi_epi16(v_s, v_t);
        let mut md = _mm_or_si128(_mm_slli_epi16(hi, 1), _mm_srli_epi16(lo, 15));
        hi = _mm_srai_epi16(hi, 15);
        lo = _mm_slli_epi16(lo, 1);
        let c = &mut device.rsp.cpu;
        let mut omask = _mm_adds_epu16(c.accl, lo);
        c.accl = _mm_add_epi16(c.accl, lo);
        omask = _mm_cmpeq_epi16(_mm_cmpeq_epi16(c.accl, omask), zero);
        md = _mm_sub_epi16(md, omask);
        let carry = _mm_and_si128(_mm_cmpeq_epi16(md, zero), omask);
        hi = _mm_sub_epi16(hi, carry);
        omask = _mm_adds_epu16(c.accm, md);
        c.accm = _mm_add_epi16(c.accm, md);
        omask = _mm_cmpeq_epi16(_mm_cmpeq_epi16(c.accm, omask), zero);
        c.acch = _mm_sub_epi16(_mm_add_epi16(c.acch, hi), omask);
    }
}
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
fn pack_acc_signed(c: &mut device::rsp_cpu::Cpu, dst: usize) {
    unsafe {
        let lo = _mm_unpacklo_epi16(c.accm, c.acch);
        let hi = _mm_unpackhi_epi16(c.accm, c.acch);
        c.vpr[dst] = _mm_packs_epi32(lo, hi);
    }
}
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
fn clamp_acc_low(c: &mut device::rsp_cpu::Cpu, dst: usize) {
    unsafe {
        let nhi = _mm_srai_epi16(c.acch, 15);
        let nmd = _mm_srai_epi16(c.accm, 15);
        let cmask = _mm_and_si128(_mm_cmpeq_epi16(nhi, nmd), _mm_cmpeq_epi16(nhi, c.acch));
        let cval = _mm_cmpeq_epi16(nhi, _mm_setzero_si128());
        c.vpr[dst] = _mm_blendv_epi8(cval, c.accl, cmask);
    }
}
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
fn acc_add_mad(c: &mut device::rsp_cpu::Cpu, lo: __m128i, mut hi: __m128i, sign_ext_hi: bool) {
    unsafe {
        let zero = _mm_setzero_si128();
        let mut omask = _mm_adds_epu16(c.accl, lo);
        c.accl = _mm_add_epi16(c.accl, lo);
        omask = _mm_cmpeq_epi16(_mm_cmpeq_epi16(c.accl, omask), zero);
        hi = _mm_sub_epi16(hi, omask);
        omask = _mm_adds_epu16(c.accm, hi);
        c.accm = _mm_add_epi16(c.accm, hi);
        omask = _mm_cmpeq_epi16(_mm_cmpeq_epi16(c.accm, omask), zero);
        if sign_ext_hi {
            c.acch = _mm_add_epi16(c.acch, _mm_srai_epi16(hi, 15));
        }
        c.acch = _mm_sub_epi16(c.acch, omask);
    }
}
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
fn vrnd_common(device: &mut device::Device, op: u32, positive: bool) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    let hi_shift = vs(op) & 1 != 0;
    for n in 0..8 {
        let mut product = get_vpr16(v_t, n) as i16 as i32;
        if hi_shift {
            product <<= 16;
        }
        let mut acc = ((get_vpr16(c.acch, n) as i64) << 32)
            | ((get_vpr16(c.accm, n) as i64) << 16)
            | get_vpr16(c.accl, n) as i64;
        acc = (acc << 16) >> 16;
        if (positive && acc >= 0) || (!positive && acc < 0) {
            acc = s_clip(acc + product as i64, 48);
        }
        modify_vpr16(&mut c.acch, n, (acc >> 32) as u16);
        modify_vpr16(&mut c.accm, n, (acc >> 16) as u16);
        modify_vpr16(&mut c.accl, n, acc as u16);
        modify_vpr16(&mut c.vpr[vd(op)], n, clamp_s64(acc >> 16) as u16);
    }
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmulf(device: &mut device::Device, op: u32) {
    let (neq, neg) = acc_mul_frac(device, op);
    let c = &mut device.rsp.cpu;
    unsafe { c.vpr[vd(op)] = _mm_add_epi16(c.accm, _mm_and_si128(neq, neg)) };
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmulu(device: &mut device::Device, op: u32) {
    let (_, neg) = acc_mul_frac(device, op);
    let c = &mut device.rsp.cpu;
    unsafe { c.vpr[vd(op)] = _mm_andnot_si128(c.acch, _mm_or_si128(c.accm, neg)) };
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vrndp(device: &mut device::Device, op: u32) {
    vrnd_common(device, op, true);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vrndn(device: &mut device::Device, op: u32) {
    vrnd_common(device, op, false);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmulq(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    for n in 0..8 {
        let mut p = (get_vpr16(c.vpr[vs(op)], n) as i16 as i32)
            .wrapping_mul(get_vpr16(v_t, n) as i16 as i32);
        if p < 0 {
            p += 31;
        }
        modify_vpr16(&mut c.acch, n, (p >> 16) as u16);
        modify_vpr16(&mut c.accm, n, p as u16);
        modify_vpr16(&mut c.accl, n, 0);
        modify_vpr16(&mut c.vpr[vd(op)], n, (clamp_s32(p >> 1) & !15) as u16);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmudl(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        c.accl = _mm_mulhi_epu16(c.vpr[vs(op)], v_t);
        c.accm = _mm_setzero_si128();
        c.acch = _mm_setzero_si128();
        c.vpr[vd(op)] = c.accl;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmudm(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        let v_s = c.vpr[vs(op)];
        c.accl = _mm_mullo_epi16(v_s, v_t);
        c.accm = _mm_sub_epi16(_mm_mulhi_epu16(v_s, v_t), _mm_and_si128(v_t, _mm_srai_epi16(v_s, 15)));
        c.acch = _mm_srai_epi16(c.accm, 15);
        c.vpr[vd(op)] = c.accm;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmudn(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        let v_s = c.vpr[vs(op)];
        c.accl = _mm_mullo_epi16(v_s, v_t);
        c.accm = _mm_sub_epi16(_mm_mulhi_epu16(v_s, v_t), _mm_and_si128(v_s, _mm_srai_epi16(v_t, 15)));
        c.acch = _mm_srai_epi16(c.accm, 15);
        c.vpr[vd(op)] = c.accl;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmudh(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        let v_s = c.vpr[vs(op)];
        c.accl = _mm_setzero_si128();
        c.accm = _mm_mullo_epi16(v_s, v_t);
        c.acch = _mm_mulhi_epi16(v_s, v_t);
    }
    pack_acc_signed(c, vd(op));
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmacf(device: &mut device::Device, op: u32) {
    acc_mac_frac(device, op);
    pack_acc_signed(&mut device.rsp.cpu, vd(op));
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmacu(device: &mut device::Device, op: u32) {
    acc_mac_frac(device, op);
    let c = &mut device.rsp.cpu;
    unsafe {
        let md = _mm_andnot_si128(
            _mm_srai_epi16(c.acch, 15),
            _mm_or_si128(_mm_srai_epi16(c.accm, 15), c.accm),
        );
        c.vpr[vd(op)] = _mm_or_si128(_mm_cmpgt_epi16(c.acch, _mm_setzero_si128()), md);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmacq(device: &mut device::Device, op: u32) {
    let c = &mut device.rsp.cpu;
    for n in 0..8 {
        let mut p = ((get_vpr16(c.acch, n) as i32) << 16) | get_vpr16(c.accm, n) as i32;
        if p < 0 && (p & 32) == 0 {
            p += 32;
        } else if p >= 32 && (p & 32) == 0 {
            p -= 32;
        }
        modify_vpr16(&mut c.acch, n, (p >> 16) as u16);
        modify_vpr16(&mut c.accm, n, p as u16);
        modify_vpr16(&mut c.vpr[vd(op)], n, (clamp_s32(p >> 1) & !15) as u16);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmadl(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    let (lo, hi) = unsafe { (_mm_mulhi_epu16(c.vpr[vs(op)], v_t), _mm_setzero_si128()) };
    acc_add_mad(c, lo, hi, false);
    clamp_acc_low(c, vd(op));
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmadm(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    let (lo, hi) = unsafe {
        let v_s = c.vpr[vs(op)];
        (
            _mm_mullo_epi16(v_s, v_t),
            _mm_sub_epi16(_mm_mulhi_epu16(v_s, v_t), _mm_and_si128(v_t, _mm_srai_epi16(v_s, 15))),
        )
    };
    acc_add_mad(c, lo, hi, true);
    pack_acc_signed(c, vd(op));
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmadn(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    let (lo, hi) = unsafe {
        let v_s = c.vpr[vs(op)];
        (
            _mm_mullo_epi16(v_s, v_t),
            _mm_sub_epi16(_mm_mulhi_epu16(v_s, v_t), _mm_and_si128(v_s, _mm_srai_epi16(v_t, 15))),
        )
    };
    acc_add_mad(c, lo, hi, true);
    clamp_acc_low(c, vd(op));
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmadh(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        let v_s = c.vpr[vs(op)];
        let lo = _mm_mullo_epi16(v_s, v_t);
        let mut hi = _mm_mulhi_epi16(v_s, v_t);
        let mut omask = _mm_adds_epu16(c.accm, lo);
        c.accm = _mm_add_epi16(c.accm, lo);
        omask = _mm_cmpeq_epi16(_mm_cmpeq_epi16(c.accm, omask), _mm_setzero_si128());
        hi = _mm_sub_epi16(hi, omask);
        c.acch = _mm_add_epi16(c.acch, hi);
    }
    pack_acc_signed(c, vd(op));
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vadd(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        let v_s = c.vpr[vs(op)];
        c.accl = _mm_sub_epi16(_mm_add_epi16(v_s, v_t), c.vcol);
        let min = _mm_subs_epi16(_mm_min_epi16(v_s, v_t), c.vcol);
        c.vpr[vd(op)] = _mm_adds_epi16(min, _mm_max_epi16(v_s, v_t));
        c.vcol = _mm_setzero_si128();
        c.vcoh = _mm_setzero_si128();
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vsub(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        let v_s = c.vpr[vs(op)];
        let udiff = _mm_sub_epi16(v_t, c.vcol);
        let sdiff = _mm_subs_epi16(v_t, c.vcol);
        c.accl = _mm_sub_epi16(v_s, udiff);
        c.vpr[vd(op)] = _mm_adds_epi16(_mm_subs_epi16(v_s, sdiff), _mm_cmpgt_epi16(sdiff, udiff));
        c.vcol = _mm_setzero_si128();
        c.vcoh = _mm_setzero_si128();
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vzero(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        c.accl = _mm_add_epi16(c.vpr[vs(op)], v_t);
        c.vpr[vd(op)] = _mm_setzero_si128();
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vabs(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        let v_s = c.vpr[vs(op)];
        let slt = _mm_srai_epi16(v_s, 15);
        let tmp = _mm_xor_si128(_mm_andnot_si128(_mm_cmpeq_epi16(v_s, _mm_setzero_si128()), v_t), slt);
        c.accl = _mm_sub_epi16(tmp, slt);
        c.vpr[vd(op)] = _mm_subs_epi16(tmp, slt);
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vaddc(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        let v_s = c.vpr[vs(op)];
        let sum = _mm_adds_epu16(v_s, v_t);
        c.accl = _mm_add_epi16(v_s, v_t);
        c.vcol = _mm_cmpeq_epi16(_mm_cmpeq_epi16(sum, c.accl), _mm_setzero_si128());
        c.vcoh = _mm_setzero_si128();
        c.vpr[vd(op)] = c.accl;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vsubc(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        let v_s = c.vpr[vs(op)];
        let z = _mm_setzero_si128();
        let eq = _mm_cmpeq_epi16(v_s, v_t);
        let diff0 = _mm_cmpeq_epi16(_mm_subs_epu16(v_s, v_t), z);
        c.vcoh = _mm_cmpeq_epi16(eq, z);
        c.vcol = _mm_andnot_si128(eq, diff0);
        c.accl = _mm_sub_epi16(v_s, v_t);
        c.vpr[vd(op)] = c.accl;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vsar(device: &mut device::Device, op: u32) {
    let c = &mut device.rsp.cpu;
    c.vpr[vd(op)] = match ve(op) {
        0x8 => c.acch,
        0x9 => c.accm,
        0xA => c.accl,
        _ => unsafe { _mm_setzero_si128() },
    };
}

// Compare & merge
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
fn finish_cmp(c: &mut device::rsp_cpu::Cpu, dst: usize, v_s: __m128i, v_t: __m128i, mask: __m128i) {
    unsafe {
        c.vccl = mask;
        c.accl = _mm_blendv_epi8(v_t, v_s, mask);
        c.vcch = _mm_setzero_si128();
        c.vcoh = _mm_setzero_si128();
        c.vcol = _mm_setzero_si128();
        c.vpr[dst] = c.accl;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vlt(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    let v_s = c.vpr[vs(op)];
    let m = unsafe {
        let eq = _mm_and_si128(c.vcoh, _mm_and_si128(c.vcol, _mm_cmpeq_epi16(v_s, v_t)));
        _mm_or_si128(_mm_cmplt_epi16(v_s, v_t), eq)
    };
    finish_cmp(c, vd(op), v_s, v_t, m);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn veq(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    let v_s = c.vpr[vs(op)];
    let m = unsafe { _mm_andnot_si128(c.vcoh, _mm_cmpeq_epi16(v_s, v_t)) };
    finish_cmp(c, vd(op), v_s, v_t, m);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vne(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    let v_s = c.vpr[vs(op)];
    let m = unsafe {
        let eq = _mm_cmpeq_epi16(v_s, v_t);
        _mm_or_si128(_mm_and_si128(c.vcoh, eq), _mm_cmpeq_epi16(eq, _mm_setzero_si128()))
    };
    finish_cmp(c, vd(op), v_s, v_t, m);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vge(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    let v_s = c.vpr[vs(op)];
    let m = unsafe {
        let eq = _mm_andnot_si128(_mm_and_si128(c.vcoh, c.vcol), _mm_cmpeq_epi16(v_s, v_t));
        _mm_or_si128(_mm_cmpgt_epi16(v_s, v_t), eq)
    };
    finish_cmp(c, vd(op), v_s, v_t, m);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vcl(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        let z = _mm_setzero_si128();
        let v_s = c.vpr[vs(op)];
        let nvt = _mm_sub_epi16(_mm_xor_si128(v_t, c.vcol), c.vcol);
        let diff = _mm_sub_epi16(v_s, nvt);
        let ncarry = _mm_cmpeq_epi16(diff, _mm_adds_epu16(v_s, v_t));
        let diff0 = _mm_cmpeq_epi16(diff, z);
        let leeq = _mm_or_si128(
            _mm_and_si128(_mm_cmpeq_epi16(c.vce, z), _mm_and_si128(diff0, ncarry)),
            _mm_and_si128(c.vce, _mm_or_si128(diff0, ncarry)),
        );
        let geeq = _mm_cmpeq_epi16(_mm_subs_epu16(v_t, v_s), z);
        let le = _mm_blendv_epi8(c.vccl, leeq, _mm_andnot_si128(c.vcoh, c.vcol));
        let ge = _mm_blendv_epi8(geeq, c.vcch, _mm_or_si128(c.vcol, c.vcoh));
        c.accl = _mm_blendv_epi8(v_s, nvt, _mm_blendv_epi8(ge, le, c.vcol));
        c.vcch = ge;
        c.vccl = le;
        c.vcoh = z;
        c.vcol = z;
        c.vce = z;
        c.vpr[vd(op)] = c.accl;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vch(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        let z = _mm_setzero_si128();
        let v_s = c.vpr[vs(op)];
        c.vcol = _mm_cmplt_epi16(_mm_xor_si128(v_s, v_t), z);
        let nvt = _mm_sub_epi16(_mm_xor_si128(v_t, c.vcol), c.vcol);
        let diff = _mm_sub_epi16(v_s, nvt);
        let diff0 = _mm_cmpeq_epi16(diff, z);
        let vtn = _mm_cmplt_epi16(v_t, z);
        let dgtz = _mm_cmpgt_epi16(diff, z);
        c.vcch = _mm_blendv_epi8(_mm_or_si128(dgtz, diff0), vtn, c.vcol);
        c.vccl = _mm_blendv_epi8(vtn, _mm_cmpeq_epi16(z, dgtz), c.vcol);
        c.vce = _mm_and_si128(_mm_cmpeq_epi16(diff, c.vcol), c.vcol);
        c.vcoh = _mm_cmpeq_epi16(_mm_or_si128(diff0, c.vce), z);
        c.accl = _mm_blendv_epi8(v_s, nvt, _mm_blendv_epi8(c.vcch, c.vccl, c.vcol));
        c.vpr[vd(op)] = c.accl;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vcr(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        let z = _mm_setzero_si128();
        let v_s = c.vpr[vs(op)];
        let sign = _mm_srai_epi16(_mm_xor_si128(v_s, v_t), 15);
        c.vccl = _mm_srai_epi16(_mm_add_epi16(_mm_and_si128(v_s, sign), v_t), 15);
        c.vcch = _mm_cmpeq_epi16(_mm_min_epi16(_mm_or_si128(v_s, sign), v_t), v_t);
        let nvt = _mm_xor_si128(v_t, sign);
        c.accl = _mm_blendv_epi8(v_s, nvt, _mm_blendv_epi8(c.vcch, c.vccl, sign));
        c.vpr[vd(op)] = c.accl;
        c.vcol = z;
        c.vcoh = z;
        c.vce = z;
    }
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmrg(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    unsafe {
        c.accl = _mm_blendv_epi8(v_t, c.vpr[vs(op)], c.vccl);
        c.vcoh = _mm_setzero_si128();
        c.vcol = _mm_setzero_si128();
        c.vpr[vd(op)] = c.accl;
    }
}

// Logical ops
macro_rules! vu_logic {
    ($name:ident, $intr:ident, $invert:expr) => {
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
        pub fn $name(device: &mut device::Device, op: u32) {
            let v_t = vte(device, vt(op), ve(op));
            let c = &mut device.rsp.cpu;
            unsafe {
                let mut r = $intr(c.vpr[vs(op)], v_t);
                if $invert {
                    r = _mm_xor_si128(r, _mm_set1_epi32(-1));
                }
                c.accl = r;
                c.vpr[vd(op)] = r;
            }
        }
    };
}
vu_logic!(vand, _mm_and_si128, false);
vu_logic!(vnand, _mm_and_si128, true);
vu_logic!(vor, _mm_or_si128, false);
vu_logic!(vnor, _mm_or_si128, true);
vu_logic!(vxor, _mm_xor_si128, false);
vu_logic!(vnxor, _mm_xor_si128, true);

// Reciprocal / InvSqrt
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
fn div_op(device: &mut device::Device, op: u32, use_dp: bool, is_sqrt: bool) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    let lane = get_vpr16(c.vpr[vt(op)], ve(op) as u8);
    let input = if use_dp && c.divdp {
        ((c.divin as i32) << 16) | lane as i32
    } else {
        lane as i16 as i32
    };
    let mask = input >> 31;
    let mut data = input ^ mask;
    if input > -32768 {
        data -= mask;
    }
    let result = if data == 0 {
        0x7FFF_FFFF
    } else if input == -32768 {
        0xFFFF_0000
    } else {
        let shift = (data as u32).leading_zeros();
        let index = (((data as u64) << shift) & 0x7FC0_0000) >> 22;
        let lut = if is_sqrt {
            device::rsp_cpu::INVERSE_SQUARE_ROOTS[((index & 0x1FE) | (shift as u64 & 1)) as usize]
        } else {
            device::rsp_cpu::RECIPROCALS[index as usize]
        } as u32;
        let rshift = if is_sqrt { (31 - shift) >> 1 } else { 31 - shift };
        (((0x1_0000 | lut) << 14) >> rshift) ^ mask as u32
    };
    c.divdp = false;
    c.divout = (result >> 16) as i16;
    c.accl = v_t;
    modify_vpr16(&mut c.vpr[vd(op)], de(op), result as u16);
}
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
fn div_hi(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    c.accl = v_t;
    c.divdp = true;
    c.divin = get_vpr16(c.vpr[vt(op)], ve(op) as u8) as i16;
    modify_vpr16(&mut c.vpr[vd(op)], de(op), c.divout as u16);
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vrcp(device: &mut device::Device, op: u32) { div_op(device, op, false, false); }
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vrcpl(device: &mut device::Device, op: u32) { div_op(device, op, true, false); }
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vrcph(device: &mut device::Device, op: u32) { div_hi(device, op); }
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vrsq(device: &mut device::Device, op: u32) { div_op(device, op, false, true); }
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vrsql(device: &mut device::Device, op: u32) { div_op(device, op, true, true); }
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vrsqh(device: &mut device::Device, op: u32) { div_hi(device, op); }
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vmov(device: &mut device::Device, op: u32) {
    let v_t = vte(device, vt(op), ve(op));
    let c = &mut device.rsp.cpu;
    let val = get_vpr16(v_t, de(op));
    modify_vpr16(&mut c.vpr[vd(op)], de(op), val);
    c.accl = v_t;
}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn vnop(_device: &mut device::Device, _op: u32) {}
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
pub fn reserved(_device: &mut device::Device, _op: u32) {}
