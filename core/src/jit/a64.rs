//! Minimal, zero-`unsafe` AArch64 instruction encoder for the NDS ARM9/ARM7 recompiler.
//!
//! Emits fixed-width 32-bit little-endian ARMv8-A encodings into a `Vec<u8>`.
//! Executable memory allocation, `MAP_JIT` W^X transitions, and icache
//! invalidation live exclusively in [`crate::jit::exec_mem`].

/// AArch64 general-purpose register encoding (0..=31).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg {
    R0 = 0,
    R1 = 1,
    R2 = 2,
    R3 = 3,
    R4 = 4,
    R5 = 5,
    R6 = 6,
    R7 = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
    R16 = 16,
    R17 = 17,
    R18 = 18,
    R19 = 19,
    R20 = 20,
    R21 = 21,
    R22 = 22,
    R23 = 23,
    R24 = 24,
    R25 = 25,
    R26 = 26,
    R27 = 27,
    R28 = 28,
    Fp = 29,
    Lr = 30,
    /// Encodes `SP` in base/add-sub-imm instructions, `XZR`/`WZR` elsewhere.
    SpZr = 31,
}

impl Reg {
    #[inline(always)]
    pub const fn idx(self) -> u32 {
        self as u32
    }
}

/// ARMv8-A condition codes (identical to ARMv4T/ARMv5TE bits 31:28).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    Eq = 0,
    Ne = 1,
    Cs = 2,
    Cc = 3,
    Mi = 4,
    Pl = 5,
    Vs = 6,
    Vc = 7,
    Hi = 8,
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
    Al = 14,
}

impl Cond {
    #[inline(always)]
    pub const fn from_arm(code: u32) -> Self {
        match code & 0xF {
            0 => Self::Eq,
            1 => Self::Ne,
            2 => Self::Cs,
            3 => Self::Cc,
            4 => Self::Mi,
            5 => Self::Pl,
            6 => Self::Vs,
            7 => Self::Vc,
            8 => Self::Hi,
            9 => Self::Ls,
            10 => Self::Ge,
            11 => Self::Lt,
            12 => Self::Gt,
            13 => Self::Le,
            _ => Self::Al,
        }
    }

    #[inline(always)]
    pub const fn invert(self) -> Self {
        Self::from_arm((self as u32) ^ 1)
    }
}

/// Pure AArch64 machine-code emitter backed by a byte buffer.
#[derive(Default)]
pub struct A64Emitter {
    buf: Vec<u8>,
}

impl A64Emitter {
    /// Create a new empty emitter.
    pub fn new() -> Self {
        Self { buf: Vec::with_capacity(256) }
    }

    /// Current emitted byte length (always a multiple of 4).
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Borrow the emitted machine code bytes.
    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    /// Consume the emitter and return the emitted machine code bytes.
    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }

    #[inline(always)]
    fn emit(&mut self, insn: u32) {
        self.buf.extend_from_slice(&insn.to_le_bytes());
    }

    #[inline(always)]
    fn patch_word(&mut self, site: usize, insn: u32) {
        self.buf[site..site + 4].copy_from_slice(&insn.to_le_bytes());
    }

    #[inline(always)]
    fn read_word(&self, site: usize) -> u32 {
        u32::from_le_bytes([
            self.buf[site],
            self.buf[site + 1],
            self.buf[site + 2],
            self.buf[site + 3],
        ])
    }

    // --- Moves & Immediate Materialization ---

    /// `MOVZ Wd, #imm16, LSL #shift` (`shift` in `{0, 16}`).
    pub fn movz_32(&mut self, rd: Reg, imm16: u16, shift: u32) {
        let hw = (shift / 16) & 1;
        self.emit(0x5280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.idx());
    }

    /// `MOVK Wd, #imm16, LSL #shift` (`shift` in `{0, 16}`).
    pub fn movk_32(&mut self, rd: Reg, imm16: u16, shift: u32) {
        let hw = (shift / 16) & 1;
        self.emit(0x7280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.idx());
    }

    /// `MOVZ Xd, #imm16, LSL #shift` (`shift` in `{0, 16, 32, 48}`).
    pub fn movz_64(&mut self, rd: Reg, imm16: u16, shift: u32) {
        let hw = (shift / 16) & 3;
        self.emit(0xD280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.idx());
    }

    /// `MOVK Xd, #imm16, LSL #shift` (`shift` in `{0, 16, 32, 48}`).
    pub fn movk_64(&mut self, rd: Reg, imm16: u16, shift: u32) {
        let hw = (shift / 16) & 3;
        self.emit(0xF280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.idx());
    }

    /// Materialize any 32-bit constant into `Wd` (1 or 2 instructions).
    pub fn mov_imm32(&mut self, rd: Reg, val: u32) {
        let lo = val as u16;
        let hi = (val >> 16) as u16;
        if hi == 0 {
            self.movz_32(rd, lo, 0);
        } else if lo == 0 {
            self.movz_32(rd, hi, 16);
        } else {
            self.movz_32(rd, lo, 0);
            self.movk_32(rd, hi, 16);
        }
    }

    /// Materialize any 64-bit constant into `Xd` (1 to 4 instructions).
    pub fn mov_imm64(&mut self, rd: Reg, val: u64) {
        let mut first = true;
        for i in 0..4u32 {
            let chunk = ((val >> (i * 16)) & 0xFFFF) as u16;
            if chunk != 0 {
                if first {
                    self.movz_64(rd, chunk, i * 16);
                    first = false;
                } else {
                    self.movk_64(rd, chunk, i * 16);
                }
            }
        }
        if first {
            self.movz_64(rd, 0, 0);
        }
    }

    /// `MOV Wd, Wm` (`ORR Wd, WZR, Wm`).
    pub fn mov_rr_32(&mut self, rd: Reg, rm: Reg) {
        self.orr_reg_32(rd, Reg::SpZr, rm);
    }

    /// `MOV Xd, Xm` (`ORR Xd, XZR, Xm`).
    pub fn mov_rr_64(&mut self, rd: Reg, rm: Reg) {
        self.emit(0xAA00_03E0 | (rm.idx() << 16) | rd.idx());
    }

    /// `MVN Wd, Wm` (`ORN Wd, WZR, Wm`).
    pub fn mvn_32(&mut self, rd: Reg, rm: Reg) {
        self.emit(0x2A20_03E0 | (rm.idx() << 16) | rd.idx());
    }

    // --- Arithmetic & Comparison ---

    /// `ADD Wd, Wn, #imm12` (`imm12 < 4096`).
    pub fn add_imm_32(&mut self, rd: Reg, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(0x1100_0000 | (imm12 << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `ADDS Wd, Wn, #imm12` (`imm12 < 4096`).
    pub fn adds_imm_32(&mut self, rd: Reg, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(0x3100_0000 | (imm12 << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `SUB Wd, Wn, #imm12` (`imm12 < 4096`).
    pub fn sub_imm_32(&mut self, rd: Reg, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(0x5100_0000 | (imm12 << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `SUBS Wd, Wn, #imm12` (`imm12 < 4096`).
    pub fn subs_imm_32(&mut self, rd: Reg, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(0x7100_0000 | (imm12 << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `ADD Xd, Xn, #imm12` (`imm12 < 4096`).
    pub fn add_imm_64(&mut self, rd: Reg, rn: Reg, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit(0x9100_0000 | (imm12 << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `CMP Wn, #imm12` (`SUBS WZR, Wn, #imm12`).
    pub fn cmp_imm_32(&mut self, rn: Reg, imm12: u32) {
        self.subs_imm_32(Reg::SpZr, rn, imm12);
    }

    /// `ADD Wd, Wn, Wm`.
    pub fn add_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x0B00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `ADDS Wd, Wn, Wm`.
    pub fn adds_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x2B00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `SUB Wd, Wn, Wm`.
    pub fn sub_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x4B00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `SUBS Wd, Wn, Wm`.
    pub fn subs_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x6B00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `ADC Wd, Wn, Wm`.
    pub fn adc_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x1A00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `ADCS Wd, Wn, Wm`.
    pub fn adcs_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x3A00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `SBC Wd, Wn, Wm`.
    pub fn sbc_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x5A00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `SBCS Wd, Wn, Wm`.
    pub fn sbcs_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x7A00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `ADD Xd, Xn, Xm`.
    pub fn add_reg_64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x8B00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `ADD Xd, Xn, Wm, UXTW` (zero-extend 32-bit offset into 64-bit base).
    pub fn add_uxtw_64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x8B20_4000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `CMP Wn, Wm`.
    pub fn cmp_reg_32(&mut self, rn: Reg, rm: Reg) {
        self.subs_reg_32(Reg::SpZr, rn, rm);
    }

    /// `CMP Xn, Xm`.
    pub fn cmp_reg_64(&mut self, rn: Reg, rm: Reg) {
        self.emit(0xEB00_001F | (rm.idx() << 16) | (rn.idx() << 5));
    }

    // --- Logical ---

    /// `AND Wd, Wn, Wm`.
    pub fn and_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x0A00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `ANDS Wd, Wn, Wm`.
    pub fn ands_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x6A00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `ORR Wd, Wn, Wm`.
    pub fn orr_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x2A00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `EOR Wd, Wn, Wm`.
    pub fn eor_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x4A00_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `BIC Wd, Wn, Wm`.
    pub fn bic_reg_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x0A20_0000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `TST Wn, Wm` (`ANDS WZR, Wn, Wm`).
    pub fn tst_reg_32(&mut self, rn: Reg, rm: Reg) {
        self.ands_reg_32(Reg::SpZr, rn, rm);
    }

    /// Encode a single contiguous circular run of 1-bits as ARMv8 32-bit `(immr, imms)`.
    pub fn encode_bitmask_32(val: u32) -> Option<(u32, u32)> {
        if val == 0 || val == u32::MAX {
            return None;
        }
        let r = val.trailing_zeros();
        let shifted = val.rotate_right(r);
        if shifted.wrapping_add(1).is_power_of_two() {
            let width = shifted.trailing_ones();
            return Some(((32 - r) & 31, width - 1));
        }
        let inv = !val;
        let r0 = inv.trailing_zeros();
        let shifted0 = inv.rotate_right(r0);
        if shifted0.wrapping_add(1).is_power_of_two() {
            let zeros = shifted0.trailing_ones();
            let width = 32 - zeros;
            let lsb = (r0 + zeros) & 31;
            return Some(((32 - lsb) & 31, width - 1));
        }
        None
    }

    /// `AND Wd, Wn, #mask` for contiguous 32-bit bitmasks, falling back to
    /// `mov_imm32` + `AND` via `scratch` if `mask` is not encodable.
    pub fn and_mask_32(&mut self, rd: Reg, rn: Reg, mask: u32, scratch: Reg) {
        if mask == u32::MAX {
            if rd != rn {
                self.mov_rr_32(rd, rn);
            }
        } else if mask == 0 {
            self.mov_imm32(rd, 0);
        } else if let Some((immr, imms)) = Self::encode_bitmask_32(mask) {
            self.emit(0x1200_0000 | (immr << 16) | (imms << 10) | (rn.idx() << 5) | rd.idx());
        } else {
            self.mov_imm32(scratch, mask);
            self.and_reg_32(rd, rn, scratch);
        }
    }

    /// `ORR Wd, Wn, #mask` for contiguous 32-bit bitmasks.
    pub fn orr_imm_32(&mut self, rd: Reg, rn: Reg, mask: u32) -> bool {
        if let Some((immr, imms)) = Self::encode_bitmask_32(mask) {
            self.emit(0x3200_0000 | (immr << 16) | (imms << 10) | (rn.idx() << 5) | rd.idx());
            true
        } else {
            false
        }
    }

    /// `TST Wn, #mask` for contiguous 32-bit bitmasks, falling back via `scratch`.
    pub fn tst_mask_32(&mut self, rn: Reg, mask: u32, scratch: Reg) {
        if let Some((immr, imms)) = Self::encode_bitmask_32(mask) {
            self.emit(0x7200_0000 | (immr << 16) | (imms << 10) | (rn.idx() << 5) | Reg::SpZr.idx());
        } else {
            self.mov_imm32(scratch, mask);
            self.tst_reg_32(rn, scratch);
        }
    }

    // --- Shifts, Bitfields & Multiply ---

    /// `LSL Wd, Wn, #amount` (`1..=31`).
    pub fn lsl_imm_32(&mut self, rd: Reg, rn: Reg, amount: u32) {
        debug_assert!((1..=31).contains(&amount));
        let immr = (32 - amount) & 31;
        let imms = 31 - amount;
        self.emit(0x5300_0000 | (immr << 16) | (imms << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `LSR Wd, Wn, #amount` (`1..=31`).
    pub fn lsr_imm_32(&mut self, rd: Reg, rn: Reg, amount: u32) {
        debug_assert!((1..=31).contains(&amount));
        self.emit(0x5300_7C00 | (amount << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `ASR Wd, Wn, #amount` (`1..=31`).
    pub fn asr_imm_32(&mut self, rd: Reg, rn: Reg, amount: u32) {
        debug_assert!((1..=31).contains(&amount));
        self.emit(0x1300_7C00 | (amount << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `ROR Wd, Wn, #amount` (`1..=31`).
    pub fn ror_imm_32(&mut self, rd: Reg, rn: Reg, amount: u32) {
        debug_assert!((1..=31).contains(&amount));
        self.emit(0x1380_0000 | (rn.idx() << 16) | (amount << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `EXTR Wd, Wn, Wm, #lsb` (`0..=31`). Useful for RRX.
    pub fn extr_32(&mut self, rd: Reg, rn: Reg, rm: Reg, lsb: u32) {
        debug_assert!(lsb < 32);
        self.emit(0x1380_0000 | (rm.idx() << 16) | (lsb << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `UBFX Wd, Wn, #lsb, #width` (unsigned bitfield extract).
    pub fn ubfx_32(&mut self, rd: Reg, rn: Reg, lsb: u32, width: u32) {
        debug_assert!(lsb < 32 && width >= 1 && lsb + width <= 32);
        self.emit(0x5300_0000 | (lsb << 16) | ((lsb + width - 1) << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `BFI Wd, Wn, #lsb, #width` (`BFM` encoding).
    pub fn bfi_32(&mut self, rd: Reg, rn: Reg, lsb: u32, width: u32) {
        debug_assert!(lsb < 32 && width >= 1 && lsb + width <= 32);
        let immr = (32 - lsb) & 31;
        let imms = width - 1;
        self.emit(0x3300_0000 | (immr << 16) | (imms << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `SXTB Wd, Wn` (`SBFM Wd, Wn, #0, #7`).
    pub fn sxtb_32(&mut self, rd: Reg, rn: Reg) {
        self.emit(0x1300_1C00 | (rn.idx() << 5) | rd.idx());
    }

    /// `SXTH Wd, Wn` (`SBFM Wd, Wn, #0, #15`).
    pub fn sxth_32(&mut self, rd: Reg, rn: Reg) {
        self.emit(0x1300_3C00 | (rn.idx() << 5) | rd.idx());
    }

    /// `CLZ Wd, Wn`.
    pub fn clz_32(&mut self, rd: Reg, rn: Reg) {
        self.emit(0x5AC0_1000 | (rn.idx() << 5) | rd.idx());
    }

    /// `MUL Wd, Wn, Wm` (`MADD Wd, Wn, Wm, WZR`).
    pub fn mul_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.madd_32(rd, rn, rm, Reg::SpZr);
    }

    /// `MADD Wd, Wn, Wm, Wa` (`Wa + Wn * Wm`).
    pub fn madd_32(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit(0x1B00_0000 | (rm.idx() << 16) | (ra.idx() << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `LSLV Wd, Wn, Wm`.
    pub fn lslv_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x1AC0_2000 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `LSRV Wd, Wn, Wm`.
    pub fn lsrv_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x1AC0_2400 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `ASRV Wd, Wn, Wm`.
    pub fn asrv_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x1AC0_2800 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `RORV Wd, Wn, Wm`.
    pub fn rorv_32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x1AC0_2C00 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `MUL Xd, Xn, Xm` (`MADD Xd, Xn, Xm, XZR`).
    pub fn mul_64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x9B00_7C00 | (rm.idx() << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `SMADDL Xd, Wn, Wm, Xa` (`Xa + sx(Wn) * sx(Wm)`).
    pub fn smaddl(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit(0x9B20_0000 | (rm.idx() << 16) | (ra.idx() << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `UMADDL Xd, Wn, Wm, Xa` (`Xa + zx(Wn) * zx(Wm)`).
    pub fn umaddl(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit(0x9BA0_0000 | (rm.idx() << 16) | (ra.idx() << 10) | (rn.idx() << 5) | rd.idx());
    }

    /// `LSR Xd, Xn, #amount` (`1..=63`).
    pub fn lsr_imm_64(&mut self, rd: Reg, rn: Reg, amount: u32) {
        debug_assert!((1..=63).contains(&amount));
        self.emit(0xD340_FC00 | (amount << 16) | (rn.idx() << 5) | rd.idx());
    }

    /// `LSL Xd, Xn, #amount` (`1..=63`).
    pub fn lsl_imm_64(&mut self, rd: Reg, rn: Reg, amount: u32) {
        debug_assert!((1..=63).contains(&amount));
        let immr = (64 - amount) & 63;
        let imms = 63 - amount;
        self.emit(0xD340_0000 | (immr << 16) | (imms << 10) | (rn.idx() << 5) | rd.idx());
    }

    // --- System Flags ---

    /// `MSR NZCV, Xn` (loads bits 31:28 into PSTATE NZCV).
    pub fn msr_nzcv(&mut self, rn: Reg) {
        self.emit(0xD51B_4200 | rn.idx());
    }

    /// `MRS Xd, NZCV` (stores PSTATE NZCV in bits 31:28, rest zero).
    pub fn mrs_nzcv(&mut self, rd: Reg) {
        self.emit(0xD53B_4200 | rd.idx());
    }

    // --- Load / Store (unsigned scaled offset) ---

    /// `LDR Wt, [Xn, #off]` (`off` multiple of 4, `< 16384`).
    pub fn ldr_uoff_32(&mut self, rt: Reg, rn: Reg, off: u32) {
        debug_assert!(off % 4 == 0 && off < 16384);
        self.emit(0xB940_0000 | ((off / 4) << 10) | (rn.idx() << 5) | rt.idx());
    }

    /// `STR Wt, [Xn, #off]` (`off` multiple of 4, `< 16384`).
    pub fn str_uoff_32(&mut self, rt: Reg, rn: Reg, off: u32) {
        debug_assert!(off % 4 == 0 && off < 16384);
        self.emit(0xB900_0000 | ((off / 4) << 10) | (rn.idx() << 5) | rt.idx());
    }

    /// `LDR Xt, [Xn, #off]` (`off` multiple of 8, `< 32768`).
    pub fn ldr_uoff_64(&mut self, rt: Reg, rn: Reg, off: u32) {
        debug_assert!(off % 8 == 0 && off < 32768);
        self.emit(0xF940_0000 | ((off / 8) << 10) | (rn.idx() << 5) | rt.idx());
    }

    /// `LDR Wt, [Xn, Xm]` (unscaled 64-bit register index).
    pub fn ldr_reg_32(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0xB860_6800 | (rm.idx() << 16) | (rn.idx() << 5) | rt.idx());
    }

    /// `STR Wt, [Xn, Xm]` (unscaled 64-bit register index).
    pub fn str_reg_32(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0xB820_6800 | (rm.idx() << 16) | (rn.idx() << 5) | rt.idx());
    }

    /// `LDRH Wt, [Xn, Xm]`.
    pub fn ldrh_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x7860_6800 | (rm.idx() << 16) | (rn.idx() << 5) | rt.idx());
    }

    /// `STRH Wt, [Xn, Xm]`.
    pub fn strh_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x7820_6800 | (rm.idx() << 16) | (rn.idx() << 5) | rt.idx());
    }

    /// `LDRB Wt, [Xn, Xm]`.
    pub fn ldrb_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x3860_6800 | (rm.idx() << 16) | (rn.idx() << 5) | rt.idx());
    }

    /// `STRB Wt, [Xn, Xm]`.
    pub fn strb_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x3820_6800 | (rm.idx() << 16) | (rn.idx() << 5) | rt.idx());
    }

    /// `LDRSB Wt, [Xn, Xm]` (sign-extended byte to 32-bit).
    pub fn ldrsb_reg_32(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x38E0_6800 | (rm.idx() << 16) | (rn.idx() << 5) | rt.idx());
    }

    /// `LDRSH Wt, [Xn, Xm]` (sign-extended halfword to 32-bit).
    pub fn ldrsh_reg_32(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x78E0_6800 | (rm.idx() << 16) | (rn.idx() << 5) | rt.idx());
    }

    /// `STP Wt1, Wt2, [Xn, #off]` (32-bit signed offset, multiple of 4 in `-256..=252`).
    pub fn stp_32_off(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!(off % 4 == 0 && (-256..=252).contains(&off));
        let imm7 = ((off / 4) as u32) & 0x7F;
        self.emit(0x2900_0000 | (imm7 << 15) | (rt2.idx() << 10) | (rn.idx() << 5) | rt1.idx());
    }

    /// `LDP Wt1, Wt2, [Xn, #off]` (32-bit signed offset, multiple of 4 in `-256..=252`).
    pub fn ldp_32_off(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!(off % 4 == 0 && (-256..=252).contains(&off));
        let imm7 = ((off / 4) as u32) & 0x7F;
        self.emit(0x2940_0000 | (imm7 << 15) | (rt2.idx() << 10) | (rn.idx() << 5) | rt1.idx());
    }

    /// `STP Xt1, Xt2, [Xn, #off]!` (pre-index, `off` multiple of 8 in `-512..=504`).
    pub fn stp_64_pre(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!(off % 8 == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA980_0000 | (imm7 << 15) | (rt2.idx() << 10) | (rn.idx() << 5) | rt1.idx());
    }

    /// `LDP Xt1, Xt2, [Xn], #off` (post-index, `off` multiple of 8 in `-512..=504`).
    pub fn ldp_64_post(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!(off % 8 == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA8C0_0000 | (imm7 << 15) | (rt2.idx() << 10) | (rn.idx() << 5) | rt1.idx());
    }

    /// `STP Xt1, Xt2, [Xn, #off]` (signed offset, multiple of 8 in `-512..=504`).
    pub fn stp_64_off(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!(off % 8 == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA900_0000 | (imm7 << 15) | (rt2.idx() << 10) | (rn.idx() << 5) | rt1.idx());
    }

    /// `LDP Xt1, Xt2, [Xn, #off]` (signed offset, multiple of 8 in `-512..=504`).
    pub fn ldp_64_off(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!(off % 8 == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA940_0000 | (imm7 << 15) | (rt2.idx() << 10) | (rn.idx() << 5) | rt1.idx());
    }

    // --- Branches & Calls ---

    /// Emit `B` directly to a known earlier/later byte offset `target`.
    pub fn b_to(&mut self, target: usize) {
        let delta = (target as isize - self.len() as isize) / 4;
        debug_assert!((-0x200_0000..0x200_0000).contains(&delta));
        self.emit(0x1400_0000 | ((delta as u32) & 0x03FF_FFFF));
    }

    /// Emit placeholder `B` and return its byte offset for [`Self::patch_b`].
    pub fn b_placeholder(&mut self) -> usize {
        let site = self.len();
        self.emit(0x1400_0000);
        site
    }

    /// Patch `B` at `site` to target the current emit offset.
    pub fn patch_b(&mut self, site: usize) {
        let delta = (self.len() as isize - site as isize) / 4;
        debug_assert!((-0x200_0000..0x200_0000).contains(&delta));
        self.patch_word(site, 0x1400_0000 | ((delta as u32) & 0x03FF_FFFF));
    }

    /// Emit placeholder `B.cond` and return its byte offset for [`Self::patch_b_cond`].
    pub fn b_cond_placeholder(&mut self, cond: Cond) -> usize {
        let site = self.len();
        self.emit(0x5400_0000 | (cond as u32));
        site
    }

    /// Patch `B.cond` at `site` to target the current emit offset.
    pub fn patch_b_cond(&mut self, site: usize) {
        let delta = (self.len() as isize - site as isize) / 4;
        debug_assert!((-0x4_0000..0x4_0000).contains(&delta));
        let cond = self.read_word(site) & 0xF;
        self.patch_word(site, 0x5400_0000 | (((delta as u32) & 0x7_FFFF) << 5) | cond);
    }

    /// Emit placeholder `CBZ Wt` and return site for [`Self::patch_cb`].
    pub fn cbz_32_placeholder(&mut self, rt: Reg) -> usize {
        let site = self.len();
        self.emit(0x3400_0000 | rt.idx());
        site
    }

    /// Emit placeholder `CBNZ Wt` and return site for [`Self::patch_cb`].
    pub fn cbnz_32_placeholder(&mut self, rt: Reg) -> usize {
        let site = self.len();
        self.emit(0x3500_0000 | rt.idx());
        site
    }

    /// Emit placeholder `CBZ Xt` and return site for [`Self::patch_cb`].
    pub fn cbz_64_placeholder(&mut self, rt: Reg) -> usize {
        let site = self.len();
        self.emit(0xB400_0000 | rt.idx());
        site
    }

    /// Patch `CBZ`/`CBNZ` at `site` to target the current emit offset.
    pub fn patch_cb(&mut self, site: usize) {
        let delta = (self.len() as isize - site as isize) / 4;
        debug_assert!((-0x4_0000..0x4_0000).contains(&delta));
        let old = self.read_word(site) & 0xFF00_001F;
        self.patch_word(site, old | (((delta as u32) & 0x7_FFFF) << 5));
    }

    /// `BLR Xn`.
    pub fn blr(&mut self, rn: Reg) {
        self.emit(0xD63F_0000 | (rn.idx() << 5));
    }

    /// `BR Xn`.
    pub fn br(&mut self, rn: Reg) {
        self.emit(0xD61F_0000 | (rn.idx() << 5));
    }

    /// `RET` (`RET X30`).
    pub fn ret(&mut self) {
        self.emit(0xD65F_03C0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_encodings_match_arm_manual() {
        let mut e = A64Emitter::new();
        e.movz_32(Reg::R0, 42, 0);
        e.ret();
        assert_eq!(&e.as_slice()[0..4], &0x5280_0540u32.to_le_bytes());
        assert_eq!(&e.as_slice()[4..8], &0xD65F_03C0u32.to_le_bytes());

        let mut e2 = A64Emitter::new();
        e2.mrs_nzcv(Reg::R10);
        e2.msr_nzcv(Reg::R21);
        assert_eq!(&e2.as_slice()[0..4], &0xD53B_420Au32.to_le_bytes());
        assert_eq!(&e2.as_slice()[4..8], &0xD51B_4215u32.to_le_bytes());
    }

    #[test]
    fn patch_helpers_encode_relative_offsets() {
        let mut e = A64Emitter::new();
        let skip = e.b_cond_placeholder(Cond::Eq);
        e.movz_32(Reg::R0, 1, 0);
        e.patch_b_cond(skip);
        e.ret();
        // Delta = +2 instructions -> imm19 = 2 << 5 = 0x40, cond = Eq (0).
        assert_eq!(&e.as_slice()[0..4], &0x5400_0040u32.to_le_bytes());
    }

    #[test]
    fn new_fastmem_and_dispatch_encodings_match_arm_manual() {
        let mut e = A64Emitter::new();
        e.mul_64(Reg::R9, Reg::R10, Reg::R11);
        e.add_uxtw_64(Reg::R16, Reg::R24, Reg::R10);
        e.lslv_32(Reg::R0, Reg::R1, Reg::R2);
        e.lsrv_32(Reg::R0, Reg::R1, Reg::R2);
        e.asrv_32(Reg::R0, Reg::R1, Reg::R2);
        e.rorv_32(Reg::R0, Reg::R1, Reg::R2);
        e.ldp_32_off(Reg::R10, Reg::R11, Reg::R16, 8);
        e.stp_32_off(Reg::R10, Reg::R11, Reg::R16, -8);
        e.b_to(0);

        let w = |i: usize| u32::from_le_bytes(e.as_slice()[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(w(0), 0x9B0B_7D49); // MUL X9, X10, X11
        assert_eq!(w(1), 0x8B2A_4310); // ADD X16, X24, W10, UXTW
        assert_eq!(w(2), 0x1AC2_2020); // LSLV W0, W1, W2
        assert_eq!(w(3), 0x1AC2_2420); // LSRV W0, W1, W2
        assert_eq!(w(4), 0x1AC2_2820); // ASRV W0, W1, W2
        assert_eq!(w(5), 0x1AC2_2C20); // RORV W0, W1, W2
        assert_eq!(w(6), 0x2941_2E0A); // LDP W10, W11, [X16, #8]
        assert_eq!(w(7), 0x293F_2E0A); // STP W10, W11, [X16, #-8]
        assert_eq!(w(8), 0x17FF_FFF8); // B -8 instructions

        // Bitmask logical immediate encoding: contiguous ones/rotations vs non-bitmask fallback.
        assert_eq!(A64Emitter::encode_bitmask_32(0x3FFF), Some((0, 13)));
        assert_eq!(A64Emitter::encode_bitmask_32(0xFFFF_FFFC), Some((30, 29)));
        assert_eq!(A64Emitter::encode_bitmask_32(0x1234_5678), None);
        let mut em = A64Emitter::new();
        em.and_mask_32(Reg::R9, Reg::R10, 0x3FFF, Reg::R12);
        assert_eq!(em.len(), 4, "bitmask AND must emit a single instruction");
        let and_word = u32::from_le_bytes(em.as_slice()[0..4].try_into().unwrap());
        assert_eq!(and_word, 0x1200_3549); // AND W9, W10, #0x3FFF
        assert!(em.orr_imm_32(Reg::R9, Reg::R10, 1));
        assert_eq!(em.len(), 8, "bitmask ORR must emit a single instruction");
        let orr_word = u32::from_le_bytes(em.as_slice()[4..8].try_into().unwrap());
        assert_eq!(orr_word, 0x3200_0149); // ORR W9, W10, #1
        em.and_mask_32(Reg::R9, Reg::R10, 0x1234_5678, Reg::R12);
        assert!(em.len() > 8, "non-bitmask AND must materialize into scratch");
    }
}
