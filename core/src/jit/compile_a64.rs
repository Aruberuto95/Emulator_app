//! ARMv4T/ARMv5TE + Thumb -> AArch64 (macOS Apple Silicon) translator.
//!
//! Reuses the shared block scanner (`crate::jit::block`), decoder IR
//! (`crate::jit::compile::decode_body`), `JitContext`, `LinkSlots`,
//! `DispatchPlan`, and `exec_mem::thunks`. Zero `unsafe` lives here.
//!
//! # AAPCS64 Register Allocation
//! - `X19` = `CTX` (`*mut JitContext`), callee-saved
//! - `X20` = `GPR_BASE` (`*mut u32`, `&mut cpu.registers.gpr[0]`), callee-saved
//! - `W21` = `CPSR` (ARM bit positions: N=31, Z=30, C=29, V=28), callee-saved
//! - `X22` = `MAIN_RAM` (`ctx.main_ram`, null when shadowed or watch armed), callee-saved
//! - `X23` = `CODE_PAGES` (`ctx.code_block_pages`), callee-saved
//! - `X24` = `FAST_AUX` (`ctx.dtcm` on ARM9, `ctx.arm7_wram` on ARM7), callee-saved
//! - `W25..W28`, `W4..W7` = block-local dirty-tracked `RegCache` (top 8 guest regs)
//! - `X29`/`X30` = frame pointer / link register, saved on stack (16-byte SP alignment)
//! - `W9..W15`, `W0..W3`, `X16`, `X17` = volatile scratch (`W4..W7` spilled on cold thunk calls)
//!
//! # Flag Semantics
//! ARMv8-A `PSTATE.NZCV` shares the exact bit positions (31:28) and carry
//! polarity (C=1 means no borrow on subtract) with ARMv4T/ARMv5TE `CPSR`, so
//! condition evaluation and arithmetic flag updates need zero inversion logic.

use crate::jit::a64::{A64Emitter, Cond, Reg};
use crate::jit::compile::{
    decode_body, hist_for, ArmCond, BlockTransfer, Clz, Compiled, CompiledExit, DataProcImm, DirectBranch, DispatchPlan, DoubleTransfer, DspKind, DspOp, EarlyExit, EmitCfg,
    Exchange, FlagMode, HalfKind, HalfOffset, HalfTransfer, Instr, LinkSlots, Mrs, Msr,
    MsrOperand, Multiply, Operand2, Shift, ShiftOp, SingleTransfer, TransferOffset, CTX_ARM7_IO,
    CTX_ARM7_WRAM, CTX_ARM9_IO, CTX_BUDGET, CTX_CLASS_HITS, CTX_CODE_PAGES, CTX_CPSR, CTX_CYCLES,
    CTX_DTCM, CTX_DTCM_BASE, CTX_DTCM_SIZE, CTX_EXEC_LR, CTX_EXIT_IDX, CTX_EXTRA_CYCLES, CTX_GPR,
    CTX_ITCM, CTX_ITCM_BASE, CTX_ITCM_SIZE, CTX_LAST_EXIT, CTX_MAIN_RAM, CTX_MMU, CTX_PC_MODIFIED,
    CTX_RETIRED, CTX_SHARED_WRAM_MASK, CTX_SHARED_WRAM_PAGE_BASE, CTX_SHARED_WRAM_WIN, CTX_STOP,
    CTX_WORDS, EARLY_EXIT_SLOTS, MAX_EARLY_EXITS, READ_IRQ_EXIT_BASE,
};
use crate::jit::exec_mem::thunks;
use crate::nds::mmu::{CODE_PAGES_ITCM, CODE_PAGES_MAIN, CODE_PAGE_BITS};

// Callee-saved pinned registers.
const CTX: Reg = Reg::R19;
const GPR_BASE: Reg = Reg::R20;
const CPSR: Reg = Reg::R21;
const MAIN_RAM: Reg = Reg::R22;
const CODE_PAGES: Reg = Reg::R23;
/// `ctx.dtcm` on ARM9 (`armv5 == true`), `ctx.arm7_wram` on ARM7 (`armv5 == false`).
const FAST_AUX: Reg = Reg::R24;

// Caller-saved scratch registers (never live across thunk calls).
const T0: Reg = Reg::R9;
const T1: Reg = Reg::R10;
const T2: Reg = Reg::R11;
const T3: Reg = Reg::R12;
const T4: Reg = Reg::R13;
const T5: Reg = Reg::R14;
const IP0: Reg = Reg::R16;
const IP1: Reg = Reg::R17;

// Flag bitmask for backward NZCV liveness & PSTATE carryover.
const FL_N: u8 = 1 << 3;
const FL_Z: u8 = 1 << 2;
const FL_C: u8 = 1 << 1;
const FL_V: u8 = 1 << 0;
const FL_NZ: u8 = FL_N | FL_Z;
const FL_NZCV: u8 = FL_N | FL_Z | FL_C | FL_V;

/// Condition flags consulted by ARM condition code `cond`.
#[inline]
fn cond_flag_mask(cond: u32) -> u8 {
    match cond & 0xF {
        0 | 1 => FL_Z,
        2 | 3 => FL_C,
        4 | 5 => FL_N,
        6 | 7 => FL_V,
        8 | 9 => FL_C | FL_Z,
        10 | 11 => FL_N | FL_V,
        12 | 13 => FL_N | FL_Z | FL_V,
        _ => 0,
    }
}

/// Guest-register read/write bitmasks (`bit r` = `gpr[r]`, ignoring `r15`).
fn instr_reg_masks(op: &Instr) -> (u16, u16) {
    let bit = |r: u32| if r < 15 { 1u16 << r } else { 0u16 };
    match *op {
        Instr::DataProc(d) => {
            let mut rd_m = if matches!(d.opcode, 0xD | 0xF) { 0 } else { bit(d.rn) };
            if let Operand2::Register { rm, shift } = d.operand {
                rd_m |= bit(rm);
                if let Shift::Reg { rs, .. } = shift {
                    rd_m |= bit(rs);
                }
            }
            let wr_m = if d.discards_result() { 0 } else { bit(d.rd) };
            (rd_m, wr_m)
        }
        Instr::Transfer(t) => {
            let mut rd_m = bit(t.rn);
            if let TransferOffset::Reg { rm, .. } = t.offset {
                rd_m |= bit(rm);
            }
            let mut wr_m = 0u16;
            if t.load {
                wr_m |= bit(t.rd);
            } else {
                rd_m |= bit(t.rd);
            }
            if t.writes_base() {
                wr_m |= bit(t.rn);
            }
            (rd_m, wr_m)
        }
        Instr::Half(h) => {
            let mut rd_m = bit(h.rn);
            if let HalfOffset::Reg(rm) = h.offset {
                rd_m |= bit(rm);
            }
            let mut wr_m = 0u16;
            if h.load {
                wr_m |= bit(h.rd);
            } else {
                rd_m |= bit(h.rd);
            }
            if h.writes_base() {
                wr_m |= bit(h.rn);
            }
            (rd_m, wr_m)
        }
        Instr::Mul(m) => {
            let mut rd_m = bit(m.rm) | bit(m.rs);
            let mut wr_m = bit(m.rd);
            if m.long.is_some() {
                wr_m |= bit(m.rn);
                if m.accumulate {
                    rd_m |= bit(m.rn) | bit(m.rd);
                }
            } else if m.accumulate {
                rd_m |= bit(m.rn);
            }
            (rd_m, wr_m)
        }
        Instr::Clz(c) => (bit(c.rm), bit(c.rd)),
        Instr::CopNop => (0, 0),
        Instr::Branch(b) => (0, if b.link { bit(14) } else { 0 }),
        Instr::Block(b) => {
            let list = b.list & 0x7FFF;
            let mut rd_m = bit(b.rn);
            let mut wr_m = if b.writes_base() { bit(b.rn) } else { 0 };
            if b.load {
                wr_m |= list;
            } else {
                rd_m |= list;
            }
            (rd_m, wr_m)
        }
        Instr::Exchange(x) => (bit(x.rm), if x.link { bit(14) } else { 0 }),
        Instr::Mrs(m) => (0, bit(m.rd)),
        Instr::Msr(m) => {
            let rd_m = match m.operand {
                MsrOperand::Imm(_) => 0,
                MsrOperand::Reg(rm) => bit(rm),
            };
            (rd_m, 0)
        }
        Instr::TBranch(_) | Instr::TBlPad(_) => (0, 0),
        Instr::TBl(_) => (0, bit(14)),
        Instr::TBx { link, rs } => (bit(rs), if link { bit(14) } else { 0 }),
        Instr::TPop { list } => (bit(13), bit(13) | u16::from(list)),
        Instr::Dsp(d) => match d.kind {
            DspKind::QAdd | DspKind::QSub | DspKind::QdAdd | DspKind::QdSub => {
                (bit(d.rm) | bit(d.rn), bit(d.rd))
            }
            DspKind::Smla { .. } | DspKind::Smlaw { .. } => {
                (bit(d.rm) | bit(d.rs) | bit(d.rn), bit(d.rd))
            }
            DspKind::Smlal { .. } => {
                (bit(d.rm) | bit(d.rs) | bit(d.rn) | bit(d.rd), bit(d.rn) | bit(d.rd))
            }
            DspKind::Smul { .. } | DspKind::Smulw { .. } => (bit(d.rm) | bit(d.rs), bit(d.rd)),
        },
        Instr::Double(d) => {
            let mut rd_m = bit(d.rn);
            if let HalfOffset::Reg(rm) = d.offset {
                rd_m |= bit(rm);
            }
            let pair = bit(d.rd) | bit(d.rd | 1);
            let mut wr_m = if d.writes_base() { bit(d.rn) } else { 0 };
            if d.load {
                wr_m |= pair;
            } else {
                rd_m |= pair;
            }
            (rd_m, wr_m)
        }
        Instr::BlxImm { .. } | Instr::TBlxPad(_) => (0, bit(14)),
        Instr::TMul { rd, rs } => (bit(rd) | bit(rs), bit(rd)),
    }
}

/// Host registers dedicated to block-local guest register caching.
/// Slots `0..4` are callee-saved (`X25..X28`); slots `4..8` are caller-saved
/// (`X4..X7`, spilled to `[SP, #96..128]` only inside cold thunk slow paths).
const CACHE_REGS: [(Reg, bool); 8] = [
    (Reg::R25, true),
    (Reg::R26, true),
    (Reg::R27, true),
    (Reg::R28, true),
    (Reg::R4, false),
    (Reg::R5, false),
    (Reg::R6, false),
    (Reg::R7, false),
];

/// Block-local dirty-tracked guest register cache.
struct RegCache {
    map: [i8; 15],
    guest: [u8; 8],
    loaded: u8,
    dirty: u8,
    spill_off: i32,
}

impl RegCache {
    fn for_block(decoded: &[Instr], armv5: bool) -> Self {
        let mut score = [0u32; 15];
        for op in decoded {
            let (r, w) = instr_reg_masks(op);
            let m = r | w;
            for reg in 0..15usize {
                if (m & (1 << reg)) != 0 {
                    score[reg] += if (w & (1 << reg)) != 0 { 2 } else { 1 };
                }
            }
        }
        // Slight boost for SP/LR since prologues/epilogues/calls touch them repeatedly.
        if armv5 && score[14] > 0 {
            score[14] += 1;
        }
        if score[13] > 0 {
            score[13] += 1;
        }
        let mut order: Vec<(usize, u32)> = score
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, s)| s >= 2)
            .collect();
        order.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut map = [-1i8; 15];
        let mut guest = [0u8; 8];
        for (slot, &(g, _)) in order.iter().take(CACHE_REGS.len()).enumerate() {
            map[g] = slot as i8;
            guest[slot] = g as u8;
        }
        Self { map, guest, loaded: 0, dirty: 0, spill_off: 96 }
    }

    #[inline]
    fn uses_pair(&self, pair: usize) -> bool {
        let lo = (pair * 2) as i8;
        let hi = lo + 1;
        self.map.iter().any(|&s| s == lo || s == hi)
    }

    #[inline]
    fn cached_mask(&self) -> u16 {
        let mut mask = 0u16;
        for (r, &s) in self.map.iter().enumerate() {
            if s >= 0 {
                mask |= 1u16 << r;
            }
        }
        mask
    }

    #[inline]
    fn slot_of(&self, r: u32) -> Option<usize> {
        if r < 15 {
            let s = self.map[r as usize];
            if s >= 0 { Some(s as usize) } else { None }
        } else {
            None
        }
    }

    #[inline]
    fn host_of(&self, r: u32) -> Option<Reg> {
        self.slot_of(r).map(|s| CACHE_REGS[s].0)
    }

    #[inline]
    fn ensure_loaded(&mut self, e: &mut A64Emitter, r: u32) {
        if let Some(s) = self.slot_of(r) {
            if (self.loaded & (1 << s)) == 0 {
                e.ldr_uoff_32(CACHE_REGS[s].0, GPR_BASE, r * 4);
                self.loaded |= 1 << s;
            }
        }
    }

    #[inline]
    fn preload_mask(&mut self, e: &mut A64Emitter, mask: u16) {
        for r in 0..15u32 {
            if (mask & (1 << r)) != 0 {
                self.ensure_loaded(e, r);
            }
        }
    }

    #[inline]
    fn mark_dirty_mask(&mut self, mask: u16) {
        for r in 0..15u32 {
            if (mask & (1 << r)) != 0 {
                if let Some(s) = self.slot_of(r) {
                    self.loaded |= 1 << s;
                    self.dirty |= 1 << s;
                }
            }
        }
    }

    #[inline]
    fn read_direct(&mut self, e: &mut A64Emitter, r: u32, pc: u32, fallback: Reg) -> Reg {
        if r == 15 {
            e.mov_imm32(fallback, pc);
            return fallback;
        }
        if let Some(s) = self.slot_of(r) {
            let host = CACHE_REGS[s].0;
            if (self.loaded & (1 << s)) == 0 {
                e.ldr_uoff_32(host, GPR_BASE, r * 4);
                self.loaded |= 1 << s;
            }
            return host;
        }
        e.ldr_uoff_32(fallback, GPR_BASE, r * 4);
        fallback
    }

    #[inline]
    fn read_to(&mut self, e: &mut A64Emitter, dst: Reg, r: u32, pc: u32) {
        if r == 15 {
            e.mov_imm32(dst, pc);
        } else if let Some(s) = self.slot_of(r) {
            let host = CACHE_REGS[s].0;
            if (self.loaded & (1 << s)) == 0 {
                e.ldr_uoff_32(host, GPR_BASE, r * 4);
                self.loaded |= 1 << s;
            }
            if dst != host {
                e.mov_rr_32(dst, host);
            }
        } else {
            e.ldr_uoff_32(dst, GPR_BASE, r * 4);
        }
    }

    #[inline]
    fn write_from(&mut self, e: &mut A64Emitter, r: u32, src: Reg) {
        if r == 15 {
            e.str_uoff_32(src, GPR_BASE, 15 * 4);
        } else if let Some(s) = self.slot_of(r) {
            let host = CACHE_REGS[s].0;
            if src != host {
                e.mov_rr_32(host, src);
            }
            self.loaded |= 1 << s;
            self.dirty |= 1 << s;
        } else {
            e.str_uoff_32(src, GPR_BASE, r * 4);
        }
    }

    /// Emit stores for every currently dirty slot without clearing compile-time flags.
    fn flush_dirty_snapshot(&self, e: &mut A64Emitter) {
        for s in 0..CACHE_REGS.len() {
            if (self.dirty & (1 << s)) != 0 {
                e.str_uoff_32(CACHE_REGS[s].0, GPR_BASE, u32::from(self.guest[s]) * 4);
            }
        }
    }

    /// Flush all dirty slots and drop all cached values (required before `MSR` bank swap).
    fn flush_and_invalidate_all(&mut self, e: &mut A64Emitter) {
        self.flush_dirty_snapshot(e);
        self.dirty = 0;
        self.loaded = 0;
    }

    /// Spill loaded caller-saved cache registers (`X4..X7`) around a cold thunk call.
    fn save_caller_saved(&self, e: &mut A64Emitter) -> (bool, bool) {
        let p0 = (self.loaded & ((1 << 4) | (1 << 5))) != 0;
        let p1 = (self.loaded & ((1 << 6) | (1 << 7))) != 0;
        if p0 {
            e.stp_64_off(Reg::R4, Reg::R5, Reg::SpZr, self.spill_off);
        }
        if p1 {
            e.stp_64_off(Reg::R6, Reg::R7, Reg::SpZr, self.spill_off + 16);
        }
        (p0, p1)
    }

    fn restore_caller_saved(&self, e: &mut A64Emitter, saved: (bool, bool)) {
        if saved.1 {
            e.ldp_64_off(Reg::R6, Reg::R7, Reg::SpZr, self.spill_off + 16);
        }
        if saved.0 {
            e.ldp_64_off(Reg::R4, Reg::R5, Reg::SpZr, self.spill_off);
        }
    }
}

/// Backward flag-liveness analysis over `decoded`: returns flags potentially read after `i`.
fn compute_flags_live_after(decoded: &[Instr]) -> Vec<u8> {
    let mut out = vec![FL_NZCV; decoded.len()];
    let mut live = FL_NZCV;
    for i in (0..decoded.len()).rev() {
        out[i] = live;
        let op = &decoded[i];
        let cond = op.cond().0;
        if cond == 0xE {
            match *op {
                Instr::DataProc(d) => {
                    match d.flags {
                        FlagMode::Arithmetic => live &= !FL_NZCV,
                        FlagMode::NzOnly => live &= !FL_NZ,
                        FlagMode::Logical => {
                            live &= !FL_NZ;
                            let writes_c = match d.operand {
                                Operand2::Immediate { carry, .. } => carry.is_some(),
                                Operand2::Register { shift, .. } => shift.carry_bit().is_some(),
                            };
                            if writes_c {
                                live &= !FL_C;
                            }
                        }
                        FlagMode::None => {}
                    }
                    if matches!(d.opcode, 0x5 | 0x6 | 0x7) {
                        live |= FL_C;
                    }
                    if matches!(d.operand, Operand2::Register { shift: Shift::Rrx, .. }) {
                        live |= FL_C;
                    }
                }
                Instr::Mul(m) if m.set_flags => live &= !FL_NZ,
                Instr::TMul { .. } => live &= !FL_NZ,
                Instr::Mrs(m) if !m.spsr => live |= FL_NZCV,
                Instr::Msr(_)
                | Instr::Exchange(_)
                | Instr::TBx { .. }
                | Instr::TPop { .. }
                | Instr::BlxImm { .. }
                | Instr::TBlxPad(_) => {
                    live |= FL_NZCV;
                }
                Instr::Block(b) if b.loads_pc() => live |= FL_NZCV,
                Instr::Transfer(t) if t.load && t.rd == 15 => live |= FL_NZCV,
                _ => {}
            }
        } else {
            // Conditional ops keep `live` from fall-through; add condition + op reads.
            live |= cond_flag_mask(cond);
            match *op {
                Instr::DataProc(d) => {
                    if matches!(d.opcode, 0x5 | 0x6 | 0x7)
                        || matches!(d.operand, Operand2::Register { shift: Shift::Rrx, .. })
                    {
                        live |= FL_C;
                    }
                }
                Instr::Mrs(m) if !m.spsr => live |= FL_NZCV,
                Instr::Branch(_) | Instr::TBranch(_) => live |= FL_NZCV,
                _ => {}
            }
        }
    }
    out
}

/// Tracks PSTATE flags that have not yet been copied back to pinned `CPSR` (`W21`).
struct FlagTracker {
    valid: u8,
    dirty: u8,
}

impl FlagTracker {
    fn new() -> Self {
        Self { valid: 0, dirty: 0 }
    }

    fn flush_snapshot(&self, e: &mut A64Emitter) {
        if self.dirty == 0 {
            return;
        }
        let mask = if (self.dirty & (FL_C | FL_V)) != 0 {
            0xF000_0000
        } else {
            0xC000_0000
        };
        update_nzcv_from_pstate(e, mask);
    }

    fn flush(&mut self, e: &mut A64Emitter) {
        self.flush_snapshot(e);
        self.valid = 0;
        self.dirty = 0;
    }

    fn ensure_cond(&mut self, e: &mut A64Emitter, cond: u32) {
        let need = cond_flag_mask(cond);
        if (self.valid & need) != need {
            self.flush(e);
            e.msr_nzcv(CPSR);
            self.valid = FL_NZCV;
        }
    }

    fn record_write(&mut self, written: u8, live_after: u8) {
        self.valid = written;
        self.dirty = written & live_after;
    }
}

/// Target of a non-linking direct ARM/Thumb branch when `op` is one.
#[inline]
fn direct_branch_target_no_link(op: &Instr, pc: u32) -> Option<u32> {
    match *op {
        Instr::Branch(b) if !b.link => Some(pc.wrapping_add((b.offset << 2) as u32)),
        Instr::TBranch(t) => Some((pc as i32).wrapping_add(t.delta) as u32),
        _ => None,
    }
}

/// Compile a scanned guest trace into AAPCS64 machine code.
pub fn compile_with(
    body: &[(u32, u32)],
    thumb: bool,
    link: Option<&LinkSlots>,
    dispatch: Option<&DispatchPlan>,
    cfg: EmitCfg,
) -> Option<Compiled> {
    let allow_exchange = dispatch.is_some();
    let decoded = decode_body(body, thumb, allow_exchange, cfg);
    if decoded.is_empty() {
        return None;
    }

    let addrs: Vec<u32> = body[..decoded.len()].iter().map(|&(a, _)| a).collect();
    let start = addrs[0];
    let step = if thumb { 2u32 } else { 4u32 };
    let lead = step * 2;
    let final_pc = addrs[decoded.len() - 1].wrapping_add(step).wrapping_add(lead);

    let flags_live_after = compute_flags_live_after(&decoded);
    let mut rc = RegCache::for_block(&decoded, cfg.armv5);
    let frame = if link.is_some() {
        FrameLayout::FULL
    } else {
        FrameLayout::minimal(&decoded, &rc)
    };
    rc.spill_off = frame.spill_off;
    let mut ft = FlagTracker::new();

    // Direct self-loop back-edge when provably side-effect-free (no store, no MSR,
    // and no ARM9 word read that could trigger a Gamecard IRQ).
    let has_store_or_msr = decoded.iter().any(|op| {
        matches!(op, Instr::Msr(_))
            || matches!(op, Instr::Transfer(t) if !t.load)
            || matches!(op, Instr::Half(h) if !h.load)
            || matches!(op, Instr::Block(b) if !b.load)
            || matches!(op, Instr::Double(d) if !d.load)
            || (cfg.armv5 && op.reads_word_memory())
    });
    let can_self_loop = link.is_some() && !has_store_or_msr;
    let has_self_loop = can_self_loop
        && decoded
            .iter()
            .enumerate()
            .any(|(i, op)| direct_branch_target_no_link(op, addrs[i].wrapping_add(lead)) == Some(start));
    let last_op = decoded.last().copied();
    let defer_terminal_state = has_self_loop
        && (matches!(last_op, Some(Instr::Branch(b)) if !b.link)
            || matches!(last_op, Some(Instr::TBranch(_))));
    let last_exec_pc = addrs[decoded.len() - 1].wrapping_add(lead);

    let mut e = A64Emitter::new();
    emit_prologue(&mut e, cfg, &frame);
    let body_entry = e.len();
    // Preload all cached registers once on entry to a self-looping block so the
    // back-edge jumps straight to `loop_entry` with zero reloads or spills.
    let loop_entry = if has_self_loop {
        rc.preload_mask(&mut e, rc.cached_mask());
        e.len()
    } else {
        body_entry
    };

    let mut unconditional_hist = [0u64; 6];
    let mut early_exits: [Option<EarlyExit>; MAX_EARLY_EXITS] = [None; MAX_EARLY_EXITS];
    let mut early_count = 0usize;
    let mut exits: Vec<CompiledExit> = Vec::new();
    let mut cycles = 0u32;
    let mut worst_extra = 0u32;

    for (i, op) in decoded.iter().enumerate() {
        let terminal = i + 1 == decoded.len();
        let read_irq_exit = cfg.armv5 && op.reads_word_memory() && !terminal;
        let live_after = flags_live_after[i];
        if (terminal && !defer_terminal_state) || read_irq_exit {
            if cfg.armv5 {
                rc.read_to(&mut e, T0, 14, addrs[i].wrapping_add(lead));
                e.str_uoff_32(T0, CTX, CTX_EXEC_LR as u32);
            }
            if terminal && !defer_terminal_state {
                store_imm32(&mut e, GPR_BASE, 15 * 4, final_pc);
            }
        }

        let pc = addrs[i].wrapping_add(lead);
        let mut fast_read_bypass = None;
        if op.cond() == ArmCond::ALWAYS {
            cycles += op.cycles();
            unconditional_hist[op.hist_bucket()] += 1;
            fast_read_bypass = emit_instr(
                &mut e,
                &mut rc,
                &mut ft,
                op,
                pc,
                terminal,
                link.is_some(),
                cfg,
                read_irq_exit,
                live_after,
            );
        } else {
            cycles += 1;
            worst_extra += op.cycles().saturating_sub(1);
            let (read_mask, write_mask) = instr_reg_masks(op);
            // Preload all cached regs touched by the conditional op before branching
            // so both taken and skipped paths share identical cache occupancy.
            rc.preload_mask(&mut e, read_mask | write_mask);
            ft.ensure_cond(&mut e, op.cond().0);
            let taken_target = match op {
                Instr::Branch(b) => Some(pc.wrapping_add((b.offset << 2) as u32)),
                Instr::TBranch(t) => Some((pc as i32).wrapping_add(t.delta) as u32),
                _ => None,
            };
            let early = !terminal && taken_target.is_some() && early_count < MAX_EARLY_EXITS;
            // For conditional non-branch ops, materialize flags to CPSR before the
            // branch if the conditional op itself could modify flags or touch memory.
            let flush_before_cond = !early && !matches!(op, Instr::Branch(_) | Instr::TBranch(_));
            if flush_before_cond {
                ft.flush(&mut e);
            }
            let skip = e.b_cond_placeholder(Cond::from_arm(op.cond().0).invert());
            if cfg!(test) && !thumb {
                inc_ctx_u32(&mut e, (CTX_CLASS_HITS + (op.hist_bucket() as i32) * 4) as u32, 1);
            }
            if op.cycles() > 1 {
                inc_ctx_u32(&mut e, CTX_EXTRA_CYCLES as u32, op.cycles() - 1);
            }
            if early {
                let slot_idx = EARLY_EXIT_SLOTS[early_count];
                early_exits[early_count] = Some(EarlyExit { cycles, last_addr: addrs[i] });
                early_count += 1;
                let saved_dirty = rc.dirty;
                let self_target =
                    if has_self_loop && direct_branch_target_no_link(op, pc) == Some(start) {
                        Some(loop_entry)
                    } else {
                        None
                    };
                ft.flush_snapshot(&mut e);
                if self_target.is_some() {
                    let hist = hist_for(thumb, &unconditional_hist);
                    let slots = link.expect("self-loop requires linking");
                    exits.push(emit_linked_exit(
                        &mut e,
                        slots,
                        ExitShape {
                            index: slot_idx,
                            target: taken_target,
                            sets_pc: true,
                            cycles,
                            retired: i + 1,
                            start,
                        },
                        &hist,
                        self_target,
                        ExitDeferred { rc: Some(&rc), pc: taken_target, exec_lr_pc: None },
                        &frame,
                    ));
                } else {
                    emit_branch_taken_exit(&mut e, &mut rc, op, pc, link.is_some());
                    rc.flush_dirty_snapshot(&mut e);
                    let hist = hist_for(thumb, &unconditional_hist);
                    match link {
                        Some(slots) => exits.push(emit_linked_exit(
                            &mut e,
                            slots,
                            ExitShape {
                                index: slot_idx,
                                target: taken_target,
                                sets_pc: true,
                                cycles,
                                retired: i + 1,
                                start,
                            },
                            &hist,
                            None,
                            ExitDeferred::NONE,
                            &frame,
                        )),
                        None => emit_epilogue(&mut e, cycles, i + 1, &hist, &frame),
                    }
                }
                // Fall-through did not execute a conditional BL's link write.
                rc.dirty = saved_dirty;
            } else {
                let mut inner_ft = FlagTracker::new();
                let is_term_self_loop = terminal
                    && has_self_loop
                    && direct_branch_target_no_link(op, pc) == Some(start);
                fast_read_bypass = emit_instr(
                    &mut e,
                    &mut rc,
                    &mut inner_ft,
                    op,
                    pc,
                    terminal && !is_term_self_loop,
                    link.is_some(),
                    cfg,
                    read_irq_exit,
                    live_after,
                );
                inner_ft.flush(&mut e);
                if let (true, Some(slots), Some(target)) = (terminal, link, taken_target) {
                    ft.flush_snapshot(&mut e);
                    let (self_target, deferred) = if is_term_self_loop {
                        (
                            Some(loop_entry),
                            ExitDeferred {
                                rc: Some(&rc),
                                pc: Some(target),
                                exec_lr_pc: cfg.armv5.then_some(last_exec_pc),
                            },
                        )
                    } else {
                        rc.flush_dirty_snapshot(&mut e);
                        (
                            None,
                            ExitDeferred {
                                rc: None,
                                pc: defer_terminal_state.then_some(target),
                                exec_lr_pc: (defer_terminal_state && cfg.armv5)
                                    .then_some(last_exec_pc),
                            },
                        )
                    };
                    exits.push(emit_linked_exit(
                        &mut e,
                        slots,
                        ExitShape {
                            index: 2,
                            target: Some(target),
                            sets_pc: true,
                            cycles,
                            retired: decoded.len(),
                            start,
                        },
                        &hist_for(thumb, &unconditional_hist),
                        self_target,
                        deferred,
                        &frame,
                    ));
                }
                if write_mask != 0 {
                    rc.mark_dirty_mask(write_mask);
                }
            }
            e.patch_b_cond(skip);
        }

        if read_irq_exit {
            ft.flush(&mut e);
            e.ldr_uoff_32(T0, CTX, CTX_STOP as u32);
            let no_irq = e.cbz_32_placeholder(T0);
            rc.flush_dirty_snapshot(&mut e);
            store_imm32(&mut e, GPR_BASE, 15 * 4, pc.wrapping_add(step));
            let index = (READ_IRQ_EXIT_BASE + i as u32) as u8;
            let hist = hist_for(thumb, &unconditional_hist);
            match link {
                Some(slots) => {
                    emit_linked_exit(
                        &mut e,
                        slots,
                        ExitShape {
                            index,
                            target: None,
                            sets_pc: false,
                            cycles,
                            retired: i + 1,
                            start,
                        },
                        &hist,
                        None,
                        ExitDeferred::NONE,
                        &frame,
                    );
                }
                None => {
                    store_imm32(&mut e, CTX, CTX_EXIT_IDX as u32, u32::from(index));
                    emit_epilogue(&mut e, cycles, i + 1, &hist, &frame);
                }
            }
            e.patch_cb(no_irq);
            if let Some(site) = fast_read_bypass {
                e.patch_b(site);
            }
        }
    }

    let fall_through = addrs[decoded.len() - 1].wrapping_add(step);
    let full = decoded.len() == body.len();
    let main_target = match last_op {
        Some(Instr::Branch(b)) if b.cond == ArmCond::ALWAYS => {
            Some(addrs[decoded.len() - 1].wrapping_add(lead).wrapping_add((b.offset << 2) as u32))
        }
        Some(Instr::TBranch(t)) if t.cond == ArmCond::ALWAYS => {
            Some((addrs[decoded.len() - 1].wrapping_add(lead) as i32).wrapping_add(t.delta) as u32)
        }
        Some(Instr::TBlPad(b)) => Some(b.target),
        Some(op) if op.is_runtime_branch() => None,
        _ => full.then_some(fall_through),
    };
    let main_sets_pc = matches!(
        last_op,
        Some(Instr::Branch(b)) if b.cond == ArmCond::ALWAYS
    ) || matches!(
        last_op,
        Some(Instr::TBranch(t)) if t.cond == ArmCond::ALWAYS
    ) || matches!(last_op, Some(Instr::TBlPad(_)))
        || last_op.is_some_and(|op| op.is_runtime_branch());
    let main_dispatch = last_op.is_some_and(|op| op.is_runtime_branch());
    let main_hist = hist_for(thumb, &unconditional_hist);

    // Flush deferred flags before leaving/chaining. For a direct unconditional
    // self-loop back-edge, keep cached guest registers live in host registers
    // and flush them only on the `budget_spent` exit path.
    ft.flush(&mut e);

    let main_self_loop_target = if has_self_loop
        && main_target == Some(start)
        && last_op.is_some_and(|op| direct_branch_target_no_link(&op, last_exec_pc) == Some(start))
    {
        Some(loop_entry)
    } else {
        None
    };

    if main_self_loop_target.is_none() {
        rc.flush_dirty_snapshot(&mut e);
        if defer_terminal_state {
            if cfg.armv5 {
                rc.read_to(&mut e, T0, 14, last_exec_pc);
                e.str_uoff_32(T0, CTX, CTX_EXEC_LR as u32);
            }
            if !main_sets_pc {
                store_imm32(&mut e, GPR_BASE, 15 * 4, final_pc);
            }
        }
    }

    if let Some(slots) = link {
        let shape = ExitShape {
            index: 0,
            target: main_target,
            sets_pc: main_sets_pc,
            cycles,
            retired: decoded.len(),
            start,
        };
        let exit = if let (true, Some(plan)) = (main_dispatch, dispatch) {
            emit_dispatch_exit(&mut e, plan, shape, &main_hist, &frame)
        } else {
            let deferred = if main_self_loop_target.is_some() {
                ExitDeferred {
                    rc: Some(&rc),
                    pc: defer_terminal_state.then_some(start),
                    exec_lr_pc: (defer_terminal_state && cfg.armv5).then_some(last_exec_pc),
                }
            } else {
                ExitDeferred::NONE
            };
            emit_linked_exit(&mut e, slots, shape, &main_hist, main_self_loop_target, deferred, &frame)
        };
        exits.push(exit);
    } else {
        emit_epilogue(&mut e, cycles, decoded.len(), &main_hist, &frame);
    }

    Some(Compiled {
        code: e.into_vec(),
        instructions: decoded.len(),
        static_cycles: cycles,
        worst_cycles: cycles.saturating_add(worst_extra),
        unconditional_hist,
        thumb,
        early_exits,
        body_entry,
        exits,
    })
}

// ---------------------------------------------------------------------------
// Prologue / Epilogue / Linking / Dispatch
// ---------------------------------------------------------------------------

/// Callee-saved host register frame for one compiled block.
///
/// Linked blocks share [`Self::FULL`] so any block's exit can jump directly to
/// any other block's `body_entry`. Unlinked blocks (including all ARM7 blocks)
/// save/restore and load only the registers actually touched by the body.
struct FrameLayout {
    pairs: [(Reg, Reg); 6],
    pair_count: usize,
    frame_size: i32,
    spill_off: i32,
    need_main_ram: bool,
    need_code_pages: bool,
    need_fast_aux: bool,
}

impl FrameLayout {
    const FULL: Self = Self {
        pairs: [
            (Reg::Fp, Reg::Lr),
            (CTX, GPR_BASE),
            (CPSR, MAIN_RAM),
            (CODE_PAGES, FAST_AUX),
            (Reg::R25, Reg::R26),
            (Reg::R27, Reg::R28),
        ],
        pair_count: 6,
        frame_size: 128,
        spill_off: 96,
        need_main_ram: true,
        need_code_pages: true,
        need_fast_aux: true,
    };

    fn minimal(decoded: &[Instr], rc: &RegCache) -> Self {
        let mut need_mem = false;
        let mut need_store = false;
        let mut has_call = false;
        for op in decoded {
            match *op {
                Instr::Transfer(t) => {
                    need_mem = true;
                    has_call = true;
                    if !t.load { need_store = true; }
                }
                Instr::Half(h) => {
                    need_mem = true;
                    has_call = true;
                    if !h.load { need_store = true; }
                }
                Instr::Double(d) => {
                    need_mem = true;
                    has_call = true;
                    if !d.load { need_store = true; }
                }
                Instr::Block(b) => {
                    need_mem = true;
                    has_call = true;
                    if !b.load { need_store = true; }
                }
                Instr::TPop { .. } => {
                    need_mem = true;
                    has_call = true;
                }
                Instr::Msr(_) => has_call = true,
                Instr::Mrs(m) if m.spsr => has_call = true,
                _ => {}
            }
        }
        let mut pairs = [(Reg::SpZr, Reg::SpZr); 6];
        let mut pair_count = 0usize;
        if has_call {
            pairs[pair_count] = (Reg::Fp, Reg::Lr);
            pair_count += 1;
        }
        pairs[pair_count] = (CTX, GPR_BASE);
        pair_count += 1;
        pairs[pair_count] = (CPSR, MAIN_RAM);
        pair_count += 1;
        if need_mem {
            pairs[pair_count] = (CODE_PAGES, FAST_AUX);
            pair_count += 1;
        }
        if rc.uses_pair(0) {
            pairs[pair_count] = (Reg::R25, Reg::R26);
            pair_count += 1;
        }
        if rc.uses_pair(1) {
            pairs[pair_count] = (Reg::R27, Reg::R28);
            pair_count += 1;
        }
        let spill_off = (pair_count * 16) as i32;
        let need_spill = has_call && (rc.uses_pair(2) || rc.uses_pair(3));
        let frame_size = spill_off + if need_spill { 32 } else { 0 };
        Self {
            pairs,
            pair_count,
            frame_size,
            spill_off,
            need_main_ram: need_mem,
            need_code_pages: need_store,
            need_fast_aux: need_mem,
        }
    }
}

struct ExitShape {
    index: u8,
    target: Option<u32>,
    sets_pc: bool,
    cycles: u32,
    retired: usize,
    start: u32,
}

/// Optional state writes deferred onto the cold `budget_spent` epilogue of a
/// self-looping exit so the hot back-edge pays zero register spills or PC writes.
struct ExitDeferred<'a> {
    rc: Option<&'a RegCache>,
    pc: Option<u32>,
    exec_lr_pc: Option<u32>,
}

impl ExitDeferred<'_> {
    const NONE: Self = Self { rc: None, pc: None, exec_lr_pc: None };
}

fn emit_prologue(e: &mut A64Emitter, cfg: EmitCfg, frame: &FrameLayout) {
    let (r0, r1) = frame.pairs[0];
    e.stp_64_pre(r0, r1, Reg::SpZr, -frame.frame_size);
    for i in 1..frame.pair_count {
        let (a, b) = frame.pairs[i];
        e.stp_64_off(a, b, Reg::SpZr, (i * 16) as i32);
    }

    // X0 = *mut JitContext.
    e.mov_rr_64(CTX, Reg::R0);
    e.ldr_uoff_64(GPR_BASE, CTX, CTX_GPR as u32);
    e.ldr_uoff_32(CPSR, CTX, CTX_CPSR as u32);
    if frame.need_main_ram {
        e.ldr_uoff_64(MAIN_RAM, CTX, CTX_MAIN_RAM as u32);
    }
    if frame.need_code_pages {
        e.ldr_uoff_64(CODE_PAGES, CTX, CTX_CODE_PAGES as u32);
    }
    if frame.need_fast_aux {
        let aux_off = if cfg.armv5 { CTX_DTCM } else { CTX_ARM7_WRAM };
        e.ldr_uoff_64(FAST_AUX, CTX, aux_off as u32);
    }
}

fn emit_restore_and_ret(e: &mut A64Emitter, frame: &FrameLayout) {
    for i in (1..frame.pair_count).rev() {
        let (a, b) = frame.pairs[i];
        e.ldp_64_off(a, b, Reg::SpZr, (i * 16) as i32);
    }
    let (r0, r1) = frame.pairs[0];
    e.ldp_64_post(r0, r1, Reg::SpZr, frame.frame_size);
    e.ret();
}

/// Update `CTX_RETIRED` and `CTX_CYCLES`. Returns `true` when `T0` holds the
/// updated `CTX_CYCLES` value so exits avoid a store-forwarding reload.
fn emit_bank_counters(e: &mut A64Emitter, static_cycles: u32, retired: usize, hist: &[u64; 6]) -> bool {
    inc_ctx_u32(e, CTX_RETIRED as u32, retired as u32);
    #[cfg(test)]
    for (b, &n) in hist.iter().enumerate() {
        if n > 0 {
            inc_ctx_u32(e, (CTX_CLASS_HITS + (b as i32) * 4) as u32, n as u32);
        }
    }
    #[cfg(not(test))]
    let _ = hist;
    if static_cycles > 0 {
        e.ldr_uoff_32(T0, CTX, CTX_CYCLES as u32);
        if static_cycles < 4096 {
            e.add_imm_32(T0, T0, static_cycles);
        } else {
            e.mov_imm32(T1, static_cycles);
            e.add_reg_32(T0, T0, T1);
        }
        e.str_uoff_32(T0, CTX, CTX_CYCLES as u32);
        true
    } else {
        false
    }
}

fn emit_epilogue(
    e: &mut A64Emitter,
    static_cycles: u32,
    retired: usize,
    hist: &[u64; 6],
    frame: &FrameLayout,
) {
    let cycles_in_t0 = emit_bank_counters(e, static_cycles, retired, hist);
    e.str_uoff_32(CPSR, CTX, CTX_CPSR as u32);
    // Return value W0 = cycles + extra_cycles.
    if !cycles_in_t0 {
        e.ldr_uoff_32(T0, CTX, CTX_CYCLES as u32);
    }
    e.ldr_uoff_32(T1, CTX, CTX_EXTRA_CYCLES as u32);
    e.add_reg_32(Reg::R0, T0, T1);
    emit_restore_and_ret(e, frame);
}

fn emit_exit_epilogue(e: &mut A64Emitter, shape: &ExitShape, frame: &FrameLayout) -> usize {
    let offset = e.len();
    store_imm32(e, CTX, CTX_LAST_EXIT as u32, shape.start);
    store_imm32(e, CTX, CTX_EXIT_IDX as u32, u32::from(shape.index));
    if shape.sets_pc {
        store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
    }
    e.str_uoff_32(CPSR, CTX, CTX_CPSR as u32);
    e.ldr_uoff_32(Reg::R0, CTX, CTX_CYCLES as u32);
    e.ldr_uoff_32(T0, CTX, CTX_EXTRA_CYCLES as u32);
    e.add_reg_32(Reg::R0, Reg::R0, T0);
    emit_restore_and_ret(e, frame);
    offset
}

fn emit_deferred_exit_state(e: &mut A64Emitter, deferred: &ExitDeferred<'_>) {
    if let Some(rc) = deferred.rc {
        rc.flush_dirty_snapshot(e);
    }
    if let Some(exec_lr_pc) = deferred.exec_lr_pc {
        if let Some(rc) = deferred.rc {
            // Read R14 from live cache if present; otherwise GPR_BASE.
            if let Some(host) = rc.host_of(14) {
                e.str_uoff_32(host, CTX, CTX_EXEC_LR as u32);
            } else {
                e.ldr_uoff_32(T0, GPR_BASE, 14 * 4);
                e.str_uoff_32(T0, CTX, CTX_EXEC_LR as u32);
            }
        } else {
            e.ldr_uoff_32(T0, GPR_BASE, 14 * 4);
            e.str_uoff_32(T0, CTX, CTX_EXEC_LR as u32);
        }
        let _ = exec_lr_pc;
    }
    if let Some(pc) = deferred.pc {
        store_imm32(e, GPR_BASE, 15 * 4, pc);
    }
}

fn emit_linked_exit(
    e: &mut A64Emitter,
    slots: &LinkSlots,
    shape: ExitShape,
    hist: &[u64; 6],
    self_loop_target: Option<usize>,
    deferred: ExitDeferred<'_>,
    frame: &FrameLayout,
) -> CompiledExit {
    let cycles_in_t0 = emit_bank_counters(e, shape.cycles, shape.retired, hist);
    let epilogue_offset = if shape.target.is_none() {
        emit_deferred_exit_state(e, &deferred);
        emit_exit_epilogue(e, &shape, frame)
    } else {
        // Break chain if budget spent (and stop flag set unless provably side-effect-free self-loop).
        if !cycles_in_t0 {
            e.ldr_uoff_32(T0, CTX, CTX_CYCLES as u32);
        }
        e.ldr_uoff_32(T1, CTX, CTX_EXTRA_CYCLES as u32);
        e.add_reg_32(T0, T0, T1);
        e.ldr_uoff_32(T1, CTX, CTX_BUDGET as u32);
        e.cmp_reg_32(T0, T1);
        let budget_spent = e.b_cond_placeholder(Cond::Cs);

        let stopped = if self_loop_target.is_some() {
            None
        } else {
            e.ldr_uoff_32(T0, CTX, CTX_STOP as u32);
            Some(e.cbnz_32_placeholder(T0))
        };

        if let Some(target_off) = self_loop_target {
            e.b_to(target_off);
        } else {
            e.mov_imm64(IP0, slots.addrs[usize::from(shape.index)]);
            e.ldr_uoff_64(IP1, IP0, 0);
            e.br(IP1);
        }

        e.patch_b_cond(budget_spent);
        if let Some(s) = stopped {
            e.patch_cb(s);
        }
        let off = e.len();
        emit_deferred_exit_state(e, &deferred);
        let _ = emit_exit_epilogue(e, &shape, frame);
        off
    };
    CompiledExit {
        index: shape.index,
        target: shape.target,
        sets_pc: shape.sets_pc,
        epilogue_offset,
        dispatch: false,
    }
}

fn emit_dispatch_exit(
    e: &mut A64Emitter,
    plan: &DispatchPlan,
    shape: ExitShape,
    hist: &[u64; 6],
    frame: &FrameLayout,
) -> CompiledExit {
    let cycles_in_t0 = emit_bank_counters(e, shape.cycles, shape.retired, hist);

    if !cycles_in_t0 {
        e.ldr_uoff_32(T0, CTX, CTX_CYCLES as u32);
    }
    e.ldr_uoff_32(T1, CTX, CTX_EXTRA_CYCLES as u32);
    e.add_reg_32(T0, T0, T1);
    e.ldr_uoff_32(T1, CTX, CTX_BUDGET as u32);
    e.cmp_reg_32(T0, T1);
    let budget_spent = e.b_cond_placeholder(Cond::Cs);

    e.ldr_uoff_32(T0, CTX, CTX_STOP as u32);
    let stopped = e.cbnz_32_placeholder(T0);

    // Load runtime R15 and probe DispatchSlot table (16 bytes: u32 tag, pad, u64 body).
    // Slot hash matches `runner::dispatch_slot` bit-identically:
    // `((u64::from(target).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 32) as u32 & mask`.
    e.ldr_uoff_32(T0, GPR_BASE, 15 * 4);
    e.mov_imm64(T2, 0x9E37_79B9_7F4A_7C15);
    e.mul_64(T1, T0, T2);
    e.lsr_imm_64(T1, T1, 32);
    e.and_mask_32(T1, T1, plan.mask, T2);
    e.mov_imm64(IP0, plan.table);
    e.lsl_imm_64(T1, T1, 4); // * 16 bytes
    e.add_reg_64(IP0, IP0, T1);

    e.ldr_uoff_32(T2, IP0, 0);
    e.cmp_reg_32(T2, T0);
    let tag_miss = e.b_cond_placeholder(Cond::Ne);

    e.ldr_uoff_64(IP1, IP0, 8);
    let empty = e.cbz_64_placeholder(IP1);

    if shape.sets_pc {
        e.str_uoff_32(Reg::SpZr, CTX, CTX_PC_MODIFIED as u32);
    }
    e.br(IP1);

    e.patch_b_cond(budget_spent);
    e.patch_cb(stopped);
    e.patch_b_cond(tag_miss);
    e.patch_cb(empty);
    let epilogue_offset = emit_exit_epilogue(e, &shape, frame);

    CompiledExit {
        index: shape.index,
        target: None,
        sets_pc: shape.sets_pc,
        epilogue_offset,
        dispatch: true,
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[inline]
fn store_imm32(e: &mut A64Emitter, base: Reg, off: u32, val: u32) {
    if val == 0 {
        e.str_uoff_32(Reg::SpZr, base, off);
    } else {
        e.mov_imm32(T0, val);
        e.str_uoff_32(T0, base, off);
    }
}

#[inline]
fn inc_ctx_u32(e: &mut A64Emitter, off: u32, amount: u32) {
    if amount == 0 {
        return;
    }
    e.ldr_uoff_32(T0, CTX, off);
    if amount < 4096 {
        e.add_imm_32(T0, T0, amount);
    } else {
        e.mov_imm32(T1, amount);
        e.add_reg_32(T0, T0, T1);
    }
    e.str_uoff_32(T0, CTX, off);
}

#[inline]
fn emit_thunk_call(e: &mut A64Emitter, rc: &RegCache, thunk: usize, takes_context: bool) {
    let saved = rc.save_caller_saved(e);
    if takes_context {
        e.mov_rr_64(Reg::R0, CTX);
    } else {
        e.ldr_uoff_64(Reg::R0, CTX, CTX_MMU as u32);
    }
    e.mov_imm64(IP0, thunk as u64);
    e.blr(IP0);
    rc.restore_caller_saved(e, saved);
}

#[inline]
fn update_nzcv_from_pstate(e: &mut A64Emitter, mask: u32) {
    e.mrs_nzcv(T3);
    if mask == 0xF000_0000 {
        e.lsr_imm_32(T3, T3, 28);
        e.bfi_32(CPSR, T3, 28, 4);
    } else if mask == 0xC000_0000 {
        e.lsr_imm_32(T3, T3, 30);
        e.bfi_32(CPSR, T3, 30, 2);
    } else {
        e.and_mask_32(CPSR, CPSR, !mask, T4);
        e.and_mask_32(T3, T3, mask, T4);
        e.orr_reg_32(CPSR, CPSR, T3);
    }
}

// ---------------------------------------------------------------------------
// Instruction Emitters
// ---------------------------------------------------------------------------

fn emit_instr(
    e: &mut A64Emitter,
    rc: &mut RegCache,
    ft: &mut FlagTracker,
    op: &Instr,
    pc: u32,
    terminal: bool,
    linked: bool,
    cfg: EmitCfg,
    read_irq_exit: bool,
    live_after: u8,
) -> Option<usize> {
    match *op {
        Instr::DataProc(d) => emit_data_proc(e, rc, ft, d, pc, live_after),
        Instr::Transfer(t) => {
            ft.flush(e);
            return emit_transfer(e, rc, t, pc, cfg, read_irq_exit);
        }
        Instr::Half(h) => {
            ft.flush(e);
            emit_half(e, rc, h, pc, cfg);
        }
        Instr::Mul(m) => emit_mul(e, rc, ft, m, live_after),
        Instr::Clz(c) => emit_clz(e, rc, c),
        Instr::CopNop => {}
        Instr::Branch(b) => emit_branch(e, rc, b, pc, terminal, linked),
        Instr::Block(b) => {
            ft.flush(e);
            return emit_block_transfer(e, rc, b, pc, cfg, read_irq_exit);
        }
        Instr::Exchange(x) => {
            ft.flush(e);
            emit_exchange(e, rc, x, pc);
        }
        Instr::Mrs(m) => {
            ft.flush(e);
            emit_mrs(e, rc, m, cfg);
        }
        Instr::Msr(m) => {
            ft.flush(e);
            emit_msr(e, rc, m, pc, cfg);
        }
        Instr::TBranch(t) => {
            if terminal {
                let target = (pc as i32).wrapping_add(t.delta) as u32;
                store_imm32(e, GPR_BASE, 15 * 4, target);
                if !linked {
                    store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
                }
            }
        }
        Instr::TBl(_) => {
            e.mov_imm32(T0, pc | 1);
            rc.write_from(e, 14, T0);
        }
        Instr::TBlPad(b) => {
            if terminal {
                store_imm32(e, GPR_BASE, 15 * 4, b.target);
                if !linked {
                    store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
                }
            }
        }
        Instr::TBx { link, rs } => {
            ft.flush(e);
            rc.read_to(e, T1, rs, pc);
            if link {
                e.mov_imm32(T0, pc.wrapping_sub(2) | 1);
                rc.write_from(e, 14, T0);
            }
            e.bfi_32(CPSR, T1, 5, 1);
            e.str_uoff_32(T1, GPR_BASE, 15 * 4);
            store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
        }
        Instr::TPop { list } => {
            ft.flush(e);
            emit_thumb_pop_pc(e, rc, list, cfg);
        }
        Instr::Dsp(d) => {
            ft.flush(e);
            emit_dsp(e, rc, d, pc);
        }
        Instr::Double(d) => {
            ft.flush(e);
            return emit_double(e, rc, d, pc, cfg, read_irq_exit);
        }
        Instr::BlxImm { target } => {
            ft.flush(e);
            e.mov_imm32(T0, pc.wrapping_sub(4));
            rc.write_from(e, 14, T0);
            let _ = e.orr_imm_32(CPSR, CPSR, 1 << 5); // T = 1 (Thumb)
            store_imm32(e, GPR_BASE, 15 * 4, target | 1);
            store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
        }
        Instr::TBlxPad(b) => {
            ft.flush(e);
            e.mov_imm32(T0, pc.wrapping_sub(2) | 1);
            rc.write_from(e, 14, T0);
            e.and_mask_32(CPSR, CPSR, !(1u32 << 5), T1); // T = 0 (ARM)
            store_imm32(e, GPR_BASE, 15 * 4, b.target & !3);
            store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
        }
        Instr::TMul { rd, rs } => {
            if (ft.dirty & (FL_C | FL_V)) != 0 {
                ft.flush(e);
            }
            let a = rc.read_direct(e, rd, pc, T0);
            let b = rc.read_direct(e, rs, pc, T1);
            let dst = rc.host_of(rd).unwrap_or(T0);
            e.mul_32(dst, a, b);
            rc.write_from(e, rd, dst);
            e.cmp_imm_32(dst, 0);
            ft.record_write(FL_NZ, live_after);
        }
    }
    None
}

fn emit_branch_taken_exit(
    e: &mut A64Emitter,
    rc: &mut RegCache,
    op: &Instr,
    pc: u32,
    linked: bool,
) {
    match *op {
        Instr::Branch(b) => {
            if b.link {
                e.mov_imm32(T0, pc.wrapping_sub(4));
                rc.write_from(e, 14, T0);
            }
            let target = pc.wrapping_add((b.offset << 2) as u32);
            store_imm32(e, GPR_BASE, 15 * 4, target);
        }
        Instr::TBranch(t) => {
            let target = (pc as i32).wrapping_add(t.delta) as u32;
            store_imm32(e, GPR_BASE, 15 * 4, target);
        }
        _ => {}
    }
    if !linked {
        store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
    }
}

fn emit_branch(
    e: &mut A64Emitter,
    rc: &mut RegCache,
    b: DirectBranch,
    pc: u32,
    terminal: bool,
    linked: bool,
) {
    if b.link {
        e.mov_imm32(T0, pc.wrapping_sub(4));
        rc.write_from(e, 14, T0);
    }
    if terminal {
        let target = pc.wrapping_add((b.offset << 2) as u32);
        store_imm32(e, GPR_BASE, 15 * 4, target);
        if !linked {
            store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
        }
    }
}

fn emit_exchange(e: &mut A64Emitter, rc: &mut RegCache, x: Exchange, pc: u32) {
    rc.read_to(e, T1, x.rm, pc);
    if x.link {
        e.mov_imm32(T0, pc.wrapping_sub(4));
        rc.write_from(e, 14, T0);
    }
    e.bfi_32(CPSR, T1, 5, 1);
    e.str_uoff_32(T1, GPR_BASE, 15 * 4);
    store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
}

fn emit_pc_write_load(e: &mut A64Emitter, val: Reg, cfg: EmitCfg) {
    // Matches `GbaCpu::load_pc` exactly: ARMv5 interworks and stores `val`
    // verbatim; ARMv4 clears bit 0 and leaves T untouched.
    if cfg.armv5 {
        e.bfi_32(CPSR, val, 5, 1);
    } else {
        e.and_mask_32(val, val, !1u32, T2);
    }
    e.str_uoff_32(val, GPR_BASE, 15 * 4);
    store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
}

fn emit_mrs(e: &mut A64Emitter, rc: &mut RegCache, m: Mrs, cfg: EmitCfg) {
    if m.spsr {
        emit_thunk_call(e, rc, cfg.thunk(thunks::Access::MrsSpsr), true);
        rc.write_from(e, m.rd, Reg::R0);
    } else {
        rc.write_from(e, m.rd, CPSR);
    }
}

fn emit_msr(e: &mut A64Emitter, rc: &mut RegCache, m: Msr, pc: u32, cfg: EmitCfg) {
    match m.operand {
        MsrOperand::Imm(v) => e.mov_imm32(Reg::R1, v),
        MsrOperand::Reg(rm) => rc.read_to(e, Reg::R1, rm, pc),
    }
    // MSR may switch CPU mode and swap banked r8..r14; flush & drop all cached regs!
    rc.flush_and_invalidate_all(e);
    e.mov_imm32(Reg::R2, m.mask);
    e.mov_rr_32(Reg::R3, CPSR);
    emit_thunk_call(e, rc, cfg.thunk(thunks::Access::MsrCpsr), true);
    e.mov_rr_32(CPSR, Reg::R0);
}

fn emit_clz(e: &mut A64Emitter, rc: &mut RegCache, c: Clz) {
    let src = rc.read_direct(e, c.rm, 0, T0);
    let dst = rc.host_of(c.rd).unwrap_or(T0);
    e.clz_32(dst, src);
    rc.write_from(e, c.rd, dst);
}

fn emit_mul(e: &mut A64Emitter, rc: &mut RegCache, ft: &mut FlagTracker, m: Multiply, live_after: u8) {
    if m.set_flags && (ft.dirty & (FL_C | FL_V)) != 0 {
        ft.flush(e);
    }
    let rm = rc.read_direct(e, m.rm, 0, T0);
    let rs = rc.read_direct(e, m.rs, 0, T1);
    match m.long {
        None => {
            if m.accumulate {
                let rn = rc.read_direct(e, m.rn, 0, T2);
                let dst = rc.host_of(m.rd).unwrap_or(T0);
                e.madd_32(dst, rm, rs, rn);
                rc.write_from(e, m.rd, dst);
                if m.set_flags {
                    e.cmp_imm_32(dst, 0);
                    ft.record_write(FL_NZ, live_after);
                }
            } else {
                let dst = rc.host_of(m.rd).unwrap_or(T0);
                e.mul_32(dst, rm, rs);
                rc.write_from(e, m.rd, dst);
                if m.set_flags {
                    e.cmp_imm_32(dst, 0);
                    ft.record_write(FL_NZ, live_after);
                }
            }
        }
        Some(signed) => {
            if m.accumulate {
                rc.read_to(e, T2, m.rn, 0);
                rc.read_to(e, T3, m.rd, 0);
                e.lsl_imm_64(T3, T3, 32);
                e.add_reg_64(T2, T2, T3);
            } else {
                e.mov_imm64(T2, 0);
            }
            if signed {
                e.smaddl(T0, rm, rs, T2);
            } else {
                e.umaddl(T0, rm, rs, T2);
            }
            rc.write_from(e, m.rn, T0);
            e.lsr_imm_64(T1, T0, 32);
            rc.write_from(e, m.rd, T1);
            if m.set_flags {
                e.cmp_reg_64(T0, Reg::SpZr);
                ft.record_write(FL_NZ, live_after);
            }
        }
    }
}

/// Emit barrel-shift into `dst` (and optional shifter carry bit 0 into `carry_reg`).
fn emit_shift(e: &mut A64Emitter, dst: Reg, src: Reg, shift: Shift, carry_reg: Option<Reg>) {
    match shift {
        Shift::Pass => {
            if dst != src {
                e.mov_rr_32(dst, src);
            }
            if let Some(cr) = carry_reg {
                e.ubfx_32(cr, CPSR, 29, 1);
            }
        }
        Shift::By { op, amount, carry_bit } => {
            if let Some(cr) = carry_reg {
                e.ubfx_32(cr, src, u32::from(carry_bit), 1);
            }
            match op {
                ShiftOp::Shl => e.lsl_imm_32(dst, src, u32::from(amount)),
                ShiftOp::Shr => e.lsr_imm_32(dst, src, u32::from(amount)),
                ShiftOp::Sar => e.asr_imm_32(dst, src, u32::from(amount)),
                ShiftOp::Ror => e.ror_imm_32(dst, src, u32::from(amount)),
            }
        }
        Shift::Lsr32 => {
            if let Some(cr) = carry_reg {
                e.ubfx_32(cr, src, 31, 1);
            }
            e.mov_imm32(dst, 0);
        }
        Shift::Asr32 => {
            if let Some(cr) = carry_reg {
                e.ubfx_32(cr, src, 31, 1);
            }
            e.asr_imm_32(dst, src, 31);
        }
        Shift::Rrx => {
            if let Some(cr) = carry_reg {
                e.ubfx_32(cr, src, 0, 1);
            }
            // Use `T4` (not `T5`, which callers pass as `carry_reg`) for old C.
            e.ubfx_32(T4, CPSR, 29, 1);
            e.extr_32(dst, T4, src, 1);
        }
        Shift::Reg { .. } => unreachable!("handled by emit_reg_shift"),
    }
}

/// Emit register-specified ARM barrel shift matching `GbaCpu::reg_shift` exactly.
/// Uses `T2..T5` as scratch; preserves `T0` and `dst`.
fn emit_reg_shift(
    e: &mut A64Emitter,
    dst: Reg,
    val: Reg,
    amt_reg: Reg,
    op: ShiftOp,
    carry_reg: Option<Reg>,
) {
    if val != T2 {
        e.mov_rr_32(T2, val);
    }
    e.and_mask_32(T3, amt_reg, 0xFF, T4);
    if let Some(cr) = carry_reg {
        e.ubfx_32(cr, CPSR, 29, 1);
    }
    let amt_zero = e.cbz_32_placeholder(T3);
    let mut done_sites = Vec::with_capacity(4);
    match op {
        ShiftOp::Shl => {
            e.cmp_imm_32(T3, 32);
            let gt32 = e.b_cond_placeholder(Cond::Hi);
            let eq32 = e.b_cond_placeholder(Cond::Eq);
            if let Some(cr) = carry_reg {
                e.mov_imm32(T4, 32);
                e.sub_reg_32(T4, T4, T3);
                e.lsrv_32(T4, T2, T4);
                e.and_mask_32(cr, T4, 1, T4);
            }
            e.lslv_32(dst, T2, T3);
            done_sites.push(e.b_placeholder());
            e.patch_b_cond(eq32);
            if let Some(cr) = carry_reg {
                e.and_mask_32(cr, T2, 1, T4);
            }
            e.mov_imm32(dst, 0);
            done_sites.push(e.b_placeholder());
            e.patch_b_cond(gt32);
            if let Some(cr) = carry_reg {
                e.mov_imm32(cr, 0);
            }
            e.mov_imm32(dst, 0);
            done_sites.push(e.b_placeholder());
        }
        ShiftOp::Shr => {
            e.cmp_imm_32(T3, 32);
            let gt32 = e.b_cond_placeholder(Cond::Hi);
            let eq32 = e.b_cond_placeholder(Cond::Eq);
            if let Some(cr) = carry_reg {
                e.sub_imm_32(T4, T3, 1);
                e.lsrv_32(T4, T2, T4);
                e.and_mask_32(cr, T4, 1, T4);
            }
            e.lsrv_32(dst, T2, T3);
            done_sites.push(e.b_placeholder());
            e.patch_b_cond(eq32);
            if let Some(cr) = carry_reg {
                e.lsr_imm_32(cr, T2, 31);
            }
            e.mov_imm32(dst, 0);
            done_sites.push(e.b_placeholder());
            e.patch_b_cond(gt32);
            if let Some(cr) = carry_reg {
                e.mov_imm32(cr, 0);
            }
            e.mov_imm32(dst, 0);
            done_sites.push(e.b_placeholder());
        }
        ShiftOp::Sar => {
            e.cmp_imm_32(T3, 32);
            let ge32 = e.b_cond_placeholder(Cond::Cs);
            if let Some(cr) = carry_reg {
                e.sub_imm_32(T4, T3, 1);
                e.lsrv_32(T4, T2, T4);
                e.and_mask_32(cr, T4, 1, T4);
            }
            e.asrv_32(dst, T2, T3);
            done_sites.push(e.b_placeholder());
            e.patch_b_cond(ge32);
            if let Some(cr) = carry_reg {
                e.lsr_imm_32(cr, T2, 31);
            }
            e.asr_imm_32(dst, T2, 31);
            done_sites.push(e.b_placeholder());
        }
        ShiftOp::Ror => {
            e.rorv_32(dst, T2, T3);
            if let Some(cr) = carry_reg {
                e.and_mask_32(T4, T3, 31, T4);
                let ror_nz = e.cbnz_32_placeholder(T4);
                e.lsr_imm_32(cr, T2, 31);
                done_sites.push(e.b_placeholder());
                e.patch_cb(ror_nz);
                e.sub_imm_32(T4, T4, 1);
                e.lsrv_32(T4, T2, T4);
                e.and_mask_32(cr, T4, 1, T4);
            }
            done_sites.push(e.b_placeholder());
        }
    }
    e.patch_cb(amt_zero);
    if dst != T2 {
        e.mov_rr_32(dst, T2);
    }
    for s in done_sites {
        e.patch_b(s);
    }
}

/// Helper: saturate `adds`/`subs` overflow to `(a >> 31) ^ 0x7FFF_FFFF` and set sticky Q (bit 27).
fn emit_sat_fixup(e: &mut A64Emitter, a: Reg, res: Reg) {
    let no_ovf = e.b_cond_placeholder(Cond::Vc);
    e.asr_imm_32(T4, a, 31);
    e.mov_imm32(T5, 0x7FFF_FFFF);
    e.eor_reg_32(res, T4, T5);
    let _ = e.orr_imm_32(CPSR, CPSR, 1 << 27);
    e.patch_b_cond(no_ovf);
}

/// Helper: set sticky CPSR.Q (bit 27) when the preceding `adds`/`subs` overflowed,
/// without saturating the destination register (used by `SMLAxy`/`SMLAWy`).
fn emit_sticky_q(e: &mut A64Emitter) {
    let no_ovf = e.b_cond_placeholder(Cond::Vc);
    let _ = e.orr_imm_32(CPSR, CPSR, 1 << 27);
    e.patch_b_cond(no_ovf);
}

fn emit_dsp(e: &mut A64Emitter, rc: &mut RegCache, d: DspOp, pc: u32) {
    let rm = rc.read_direct(e, d.rm, pc, T0);
    let dst = rc.host_of(d.rd).unwrap_or(T3);
    match d.kind {
        DspKind::QAdd => {
            let rn = rc.read_direct(e, d.rn, pc, T1);
            e.mov_rr_32(T2, rm);
            e.adds_reg_32(dst, T2, rn);
            emit_sat_fixup(e, T2, dst);
            rc.write_from(e, d.rd, dst);
        }
        DspKind::QSub => {
            let rn = rc.read_direct(e, d.rn, pc, T1);
            e.mov_rr_32(T2, rm);
            e.subs_reg_32(dst, T2, rn);
            emit_sat_fixup(e, T2, dst);
            rc.write_from(e, d.rd, dst);
        }
        DspKind::QdAdd | DspKind::QdSub => {
            let rn = rc.read_direct(e, d.rn, pc, T1);
            e.mov_rr_32(T2, rm);
            e.mov_rr_32(T0, rn);
            e.adds_reg_32(T1, T0, T0);
            emit_sat_fixup(e, T0, T1);
            if matches!(d.kind, DspKind::QdAdd) {
                e.adds_reg_32(dst, T2, T1);
            } else {
                e.subs_reg_32(dst, T2, T1);
            }
            emit_sat_fixup(e, T2, dst);
            rc.write_from(e, d.rd, dst);
        }
        DspKind::Smla { x, y } => {
            let rs = rc.read_direct(e, d.rs, pc, T1);
            let rn = rc.read_direct(e, d.rn, pc, T2);
            if x { e.asr_imm_32(T0, rm, 16); } else { e.sxth_32(T0, rm); }
            if y { e.asr_imm_32(T1, rs, 16); } else { e.sxth_32(T1, rs); }
            e.mul_32(T0, T0, T1);
            e.adds_reg_32(dst, T0, rn);
            emit_sticky_q(e);
            rc.write_from(e, d.rd, dst);
        }
        DspKind::Smul { x, y } => {
            let rs = rc.read_direct(e, d.rs, pc, T1);
            if x { e.asr_imm_32(T0, rm, 16); } else { e.sxth_32(T0, rm); }
            if y { e.asr_imm_32(T1, rs, 16); } else { e.sxth_32(T1, rs); }
            e.mul_32(dst, T0, T1);
            rc.write_from(e, d.rd, dst);
        }
        DspKind::Smulw { y } => {
            let rs = rc.read_direct(e, d.rs, pc, T1);
            if y { e.asr_imm_32(T1, rs, 16); } else { e.sxth_32(T1, rs); }
            e.smaddl(T0, rm, T1, Reg::SpZr);
            e.lsr_imm_64(T0, T0, 16);
            rc.write_from(e, d.rd, T0);
        }
        DspKind::Smlaw { y } => {
            let rs = rc.read_direct(e, d.rs, pc, T1);
            let rn = rc.read_direct(e, d.rn, pc, T2);
            if y { e.asr_imm_32(T1, rs, 16); } else { e.sxth_32(T1, rs); }
            e.smaddl(T0, rm, T1, Reg::SpZr);
            e.lsr_imm_64(T0, T0, 16);
            e.adds_reg_32(dst, T0, rn);
            emit_sticky_q(e);
            rc.write_from(e, d.rd, dst);
        }
        DspKind::Smlal { x, y } => {
            let rs = rc.read_direct(e, d.rs, pc, T1);
            if x { e.asr_imm_32(T0, rm, 16); } else { e.sxth_32(T0, rm); }
            if y { e.asr_imm_32(T1, rs, 16); } else { e.sxth_32(T1, rs); }
            rc.read_to(e, T2, d.rn, pc);
            rc.read_to(e, T3, d.rd, pc);
            e.lsl_imm_64(T3, T3, 32);
            e.add_reg_64(T2, T2, T3);
            e.smaddl(T0, T0, T1, T2);
            rc.write_from(e, d.rn, T0);
            e.lsr_imm_64(T1, T0, 32);
            rc.write_from(e, d.rd, T1);
        }
    }
}

fn emit_double(
    e: &mut A64Emitter,
    rc: &mut RegCache,
    d: DoubleTransfer,
    pc: u32,
    cfg: EmitCfg,
    read_irq_exit: bool,
) -> Option<usize> {
    rc.read_to(e, T0, d.rn, pc);
    match d.offset {
        HalfOffset::Imm(imm) => e.mov_imm32(T1, imm),
        HalfOffset::Reg(rm) => rc.read_to(e, T1, rm, pc),
    }
    if d.up {
        e.add_reg_32(T2, T0, T1);
    } else {
        e.sub_reg_32(T2, T0, T1);
    }
    let eff = if d.pre { T2 } else { T0 };
    let rd_lo = d.rd;
    let rd_hi = d.rd | 1;
    let list = (1u16 << rd_lo) | (1u16 << rd_hi);

    // Inline 8-byte fastmem over DTCM / Main RAM / Shared WRAM when not overlapping.
    // Odd `Rd` aliases `rd_lo == rd_hi`, collapsing a bitmask `list` to 4 bytes, so
    // route odd `Rd` through the exact two-word slow path.
    let (fast_done, slow) = if (rd_lo & 1) == 0 {
        emit_block_fastmem(e, rc, eff, 8, list, d.load, pc, d.rn, false, T5, cfg)
    } else {
        (Vec::new(), vec![e.b_placeholder()])
    };
    patch_sites(e, slow);

    // Slow path: two word thunk calls matching `arm_halfword_transfer`.
    if d.load {
        e.mov_rr_32(Reg::R1, eff);
        emit_thunk_call(e, rc, cfg.thunk(thunks::Access::ReadWord), true);
        e.str_uoff_32(Reg::R0, CTX, CTX_WORDS as u32);
        rc.read_to(e, T0, d.rn, pc);
        match d.offset {
            HalfOffset::Imm(imm) => e.mov_imm32(T1, imm),
            HalfOffset::Reg(rm) => rc.read_to(e, T1, rm, pc),
        }
        if d.up { e.add_reg_32(T2, T0, T1); } else { e.sub_reg_32(T2, T0, T1); }
        let eff2 = if d.pre { T2 } else { T0 };
        e.add_imm_32(Reg::R1, eff2, 4);
        emit_thunk_call(e, rc, cfg.thunk(thunks::Access::ReadWord), true);
        // Match `GbaCpu` (`gpr[rd] = lo; gpr[rd | 1] = hi`) when `rd` is odd.
        e.ldr_uoff_32(T0, CTX, CTX_WORDS as u32);
        rc.write_from(e, rd_lo, T0);
        rc.write_from(e, rd_hi, Reg::R0);
    } else {
        e.mov_rr_32(Reg::R1, eff);
        rc.read_to(e, Reg::R2, rd_lo, pc);
        emit_thunk_call(e, rc, cfg.thunk(thunks::Access::WriteWord), true);
        rc.read_to(e, T0, d.rn, pc);
        match d.offset {
            HalfOffset::Imm(imm) => e.mov_imm32(T1, imm),
            HalfOffset::Reg(rm) => rc.read_to(e, T1, rm, pc),
        }
        if d.up { e.add_reg_32(T2, T0, T1); } else { e.sub_reg_32(T2, T0, T1); }
        let eff2 = if d.pre { T2 } else { T0 };
        e.add_imm_32(Reg::R1, eff2, 4);
        rc.read_to(e, Reg::R2, rd_hi, pc);
        emit_thunk_call(e, rc, cfg.thunk(thunks::Access::WriteWord), true);
    }

    let apply_wb = |e: &mut A64Emitter, rc: &mut RegCache| {
        if d.writes_base() {
            rc.read_to(e, T0, d.rn, pc);
            match d.offset {
                HalfOffset::Imm(imm) => e.mov_imm32(T1, imm),
                HalfOffset::Reg(rm) => rc.read_to(e, T1, rm, pc),
            }
            if d.up { e.add_reg_32(T0, T0, T1); } else { e.sub_reg_32(T0, T0, T1); }
            rc.write_from(e, d.rn, T0);
        }
    };

    if read_irq_exit && d.load {
        apply_wb(e, rc);
        let slow_to_irq = e.b_placeholder();
        for s in fast_done {
            e.patch_b(s);
        }
        apply_wb(e, rc);
        let bypass = e.b_placeholder();
        e.patch_b(slow_to_irq);
        Some(bypass)
    } else {
        for s in fast_done {
            e.patch_b(s);
        }
        apply_wb(e, rc);
        None
    }
}

fn emit_data_proc(
    e: &mut A64Emitter,
    rc: &mut RegCache,
    ft: &mut FlagTracker,
    op: DataProcImm,
    pc: u32,
    live_after: u8,
) {
    let want_carry = op.needs_shifter_carry();
    let sets_arith = op.flags == FlagMode::Arithmetic;

    // Fast path for small immediate ADD/SUB/CMP/CMN directly on cached host reg.
    if let Operand2::Immediate { value, .. } = op.operand {
        if value < 4096 && matches!(op.opcode, 0x2 | 0x4 | 0xA | 0xB) && !(op.align_rn && op.rn == 15) {
            if op.flags.writes_anything() && (ft.dirty & (FL_C | FL_V)) != 0 && !sets_arith {
                ft.flush(e);
            }
            let rn_r = rc.read_direct(e, op.rn, pc, T0);
            let dst = if op.discards_result() {
                Reg::SpZr
            } else {
                rc.host_of(op.rd).unwrap_or(T0)
            };
            match (op.opcode, sets_arith) {
                (0x2 | 0xA, true) => e.subs_imm_32(dst, rn_r, value),
                (0x2, false) => e.sub_imm_32(dst, rn_r, value),
                (0x4 | 0xB, true) => e.adds_imm_32(dst, rn_r, value),
                (0x4, false) => e.add_imm_32(dst, rn_r, value),
                _ => unreachable!(),
            }
            if !op.discards_result() {
                rc.write_from(e, op.rd, dst);
                if op.rd == 15 {
                    store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
                }
            }
            if sets_arith {
                ft.record_write(FL_NZCV, live_after);
            }
            return;
        }
        // Fast path for MOV rd, #imm / MVN rd, #imm directly into cached host reg.
        if matches!(op.opcode, 0xD | 0xF) && !op.flags.writes_anything() && op.rd != 15 {
            let imm_val = if op.opcode == 0xD { value } else { !value };
            let dst = rc.host_of(op.rd).unwrap_or(T0);
            e.mov_imm32(dst, imm_val);
            rc.write_from(e, op.rd, dst);
            return;
        }
    }

    // Flush C if RRX reads CPSR.C while dirty in PSTATE, or before reg-shift (clobbers PSTATE).
    let is_reg_shift = matches!(op.operand, Operand2::Register { shift: Shift::Reg { .. }, .. });
    if (is_reg_shift || matches!(op.operand, Operand2::Register { shift: Shift::Rrx, .. }))
        && (ft.dirty != 0 || matches!(op.opcode, 0x5 | 0x6 | 0x7))
    {
        ft.flush(e);
    }
    // Flush C/V if a non-arithmetic flag write is about to clobber PSTATE C/V.
    if op.flags.writes_anything() && !sets_arith && (ft.dirty & (FL_C | FL_V)) != 0 {
        ft.flush(e);
    }

    let const_carry: Option<bool>;
    let op2_r = match op.operand {
        Operand2::Immediate { value, carry } => {
            e.mov_imm32(T1, value);
            const_carry = carry;
            T1
        }
        Operand2::Register { rm, shift: Shift::Reg { op: sop, rs } } => {
            let rm_r = rc.read_direct(e, rm, pc, T2);
            let rs_r = rc.read_direct(e, rs, pc, T4);
            emit_reg_shift(e, T1, rm_r, rs_r, sop, want_carry.then_some(T5));
            const_carry = None;
            T1
        }
        Operand2::Register { rm, shift } => {
            let rm_r = rc.read_direct(e, rm, pc, T2);
            const_carry = None;
            if matches!(shift, Shift::Pass) && !want_carry {
                rm_r
            } else {
                emit_shift(e, T1, rm_r, shift, want_carry.then_some(T5));
                T1
            }
        }
    };

    // Ensure C is loaded into PSTATE for ADC/SBC/RSC (after any reg-shift clobber).
    if matches!(op.opcode, 0x5 | 0x6 | 0x7) && (is_reg_shift || (ft.valid & FL_C) == 0) {
        if !is_reg_shift {
            ft.flush(e);
        }
        e.msr_nzcv(CPSR);
        ft.valid = FL_NZCV;
    }

    let rn_r = if matches!(op.opcode, 0xD | 0xF) {
        T0
    } else if op.align_rn && op.rn == 15 {
        e.mov_imm32(T0, pc & !3u32);
        T0
    } else {
        rc.read_direct(e, op.rn, pc, T0)
    };

    let dst = if op.discards_result() {
        Reg::SpZr
    } else {
        rc.host_of(op.rd).unwrap_or(T0)
    };
    let res = match op.opcode {
        0x0 | 0x8 => {
            if op.flags.writes_anything() {
                e.ands_reg_32(dst, rn_r, op2_r);
            } else {
                e.and_reg_32(dst, rn_r, op2_r);
            }
            dst
        }
        0x1 | 0x9 => {
            let out = if op.discards_result() { T0 } else { dst };
            e.eor_reg_32(out, rn_r, op2_r);
            if op.flags.writes_anything() {
                e.cmp_imm_32(out, 0);
            }
            out
        }
        0x2 | 0xA => {
            if sets_arith {
                e.subs_reg_32(dst, rn_r, op2_r);
            } else {
                e.sub_reg_32(dst, rn_r, op2_r);
            }
            dst
        }
        0x3 => {
            if sets_arith {
                e.subs_reg_32(dst, op2_r, rn_r);
            } else {
                e.sub_reg_32(dst, op2_r, rn_r);
            }
            dst
        }
        0x4 | 0xB => {
            if sets_arith {
                e.adds_reg_32(dst, rn_r, op2_r);
            } else {
                e.add_reg_32(dst, rn_r, op2_r);
            }
            dst
        }
        0x5 => {
            if sets_arith {
                e.adcs_reg_32(dst, rn_r, op2_r);
            } else {
                e.adc_reg_32(dst, rn_r, op2_r);
            }
            dst
        }
        0x6 => {
            if sets_arith {
                e.sbcs_reg_32(dst, rn_r, op2_r);
            } else {
                e.sbc_reg_32(dst, rn_r, op2_r);
            }
            dst
        }
        0x7 => {
            if sets_arith {
                e.sbcs_reg_32(dst, op2_r, rn_r);
            } else {
                e.sbc_reg_32(dst, op2_r, rn_r);
            }
            dst
        }
        0xC => {
            let out = if op.discards_result() { T0 } else { dst };
            e.orr_reg_32(out, rn_r, op2_r);
            if op.flags.writes_anything() {
                e.cmp_imm_32(out, 0);
            }
            out
        }
        0xD => {
            let out = if op.discards_result() { T0 } else { dst };
            if out != op2_r {
                e.mov_rr_32(out, op2_r);
            }
            if op.flags.writes_anything() {
                e.cmp_imm_32(out, 0);
            }
            out
        }
        0xE => {
            let out = if op.discards_result() { T0 } else { dst };
            e.bic_reg_32(out, rn_r, op2_r);
            if op.flags.writes_anything() {
                e.cmp_imm_32(out, 0);
            }
            out
        }
        0xF => {
            let out = if op.discards_result() { T0 } else { dst };
            e.mvn_32(out, op2_r);
            if op.flags.writes_anything() {
                e.cmp_imm_32(out, 0);
            }
            out
        }
        other => unreachable!("unsupported DP opcode {other}"),
    };

    if matches!(op.opcode, 0x5 | 0x6 | 0x7) && !sets_arith {
        // Non-flag-setting ADC/SBC/RSC does not disturb PSTATE.
    } else {
        match op.flags {
            FlagMode::None => {}
            FlagMode::Arithmetic => ft.record_write(FL_NZCV, live_after),
            FlagMode::NzOnly => ft.record_write(FL_NZ, live_after),
            FlagMode::Logical => {
                ft.record_write(FL_NZ, live_after);
                if (live_after & FL_C) != 0 {
                    match const_carry {
                        Some(c) => {
                            e.mov_imm32(T3, if c { 1 } else { 0 });
                            e.bfi_32(CPSR, T3, 29, 1);
                        }
                        None => match op.operand {
                            Operand2::Immediate { .. } => {}
                            Operand2::Register { shift: Shift::Reg { .. }, .. } => {
                                e.bfi_32(CPSR, T5, 29, 1);
                            }
                            Operand2::Register { shift, .. } if shift.carry_bit().is_some() => {
                                e.bfi_32(CPSR, T5, 29, 1);
                            }
                            Operand2::Register { .. } => {}
                        },
                    }
                }
            }
        }
    }

    if !op.discards_result() {
        rc.write_from(e, op.rd, res);
        if op.rd == 15 {
            store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// Memory Transfers (Inline DTCM / Main RAM / ARM7 & Shared WRAM / ITCM Fastmem)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum MemAccess {
    Byte,
    Half,
    SignedByte,
    SignedHalf,
    Word,
}

impl MemAccess {
    fn align_mask(self) -> u32 {
        match self {
            Self::Byte | Self::SignedByte => 0,
            Self::Half | Self::SignedHalf => 1,
            Self::Word => 3,
        }
    }

    fn emit_fast_op(self, e: &mut A64Emitter, base: Reg, off: Reg, load: bool) {
        if load {
            match self {
                Self::Byte => e.ldrb_reg(Reg::R0, base, off),
                Self::Half => e.ldrh_reg(Reg::R0, base, off),
                Self::SignedByte => e.ldrsb_reg_32(Reg::R0, base, off),
                Self::SignedHalf => e.ldrsh_reg_32(Reg::R0, base, off),
                Self::Word => e.ldr_reg_32(Reg::R0, base, off),
            }
        } else {
            match self {
                Self::Byte | Self::SignedByte => e.strb_reg(Reg::R2, base, off),
                Self::Half | Self::SignedHalf => e.strh_reg(Reg::R2, base, off),
                Self::Word => e.str_reg_32(Reg::R2, base, off),
            }
        }
    }
}

fn emit_code_page_guard_fixed(
    e: &mut A64Emitter,
    off_reg: Reg,
    page_base: u32,
    slow_sites: &mut Vec<usize>,
) {
    e.lsr_imm_32(T4, off_reg, CODE_PAGE_BITS);
    if page_base != 0 {
        if page_base < 4096 {
            e.add_imm_32(T4, T4, page_base);
        } else {
            e.mov_imm32(T5, page_base);
            e.add_reg_32(T4, T4, T5);
        }
    }
    e.ldrb_reg(T4, CODE_PAGES, T4);
    slow_sites.push(e.cbnz_32_placeholder(T4));
}

fn emit_code_page_guard_dynamic(
    e: &mut A64Emitter,
    off_reg: Reg,
    slow_sites: &mut Vec<usize>,
) {
    e.lsr_imm_32(T4, off_reg, CODE_PAGE_BITS);
    e.ldr_uoff_32(T5, CTX, CTX_SHARED_WRAM_PAGE_BASE as u32);
    e.add_reg_32(T4, T4, T5);
    e.ldrb_reg(T4, CODE_PAGES, T4);
    slow_sites.push(e.cbnz_32_placeholder(T4));
}

/// Emit inline fastmem checks (DTCM-first on ARM9 -> Main RAM -> WRAM -> ITCM).
/// Expects effective address in `eff` (T0 or T2) and store value in `R2` if `!load`.
/// Returns `(fast_done_sites, slow_sites)` to patch around the slow thunk path.
fn emit_single_fastmem(
    e: &mut A64Emitter,
    eff: Reg,
    access: MemAccess,
    load: bool,
    cfg: EmitCfg,
) -> (Vec<usize>, Vec<usize>) {
    let align_mask = access.align_mask();
    let mut fast_done = Vec::with_capacity(5);
    let mut slow = Vec::with_capacity(5);

    // 1. ARM9 DTCM first (NitroSDK stack lives here; non-executable -> zero code-page check!).
    if cfg.armv5 {
        let no_dtcm = e.cbz_64_placeholder(FAST_AUX);
        e.ldr_uoff_32(T3, CTX, CTX_DTCM_BASE as u32);
        e.sub_reg_32(T3, eff, T3);
        e.ldr_uoff_32(T4, CTX, CTX_DTCM_SIZE as u32);
        e.cmp_reg_32(T3, T4);
        let not_dtcm = e.b_cond_placeholder(Cond::Cs);
        if align_mask != 0 {
            e.tst_mask_32(eff, align_mask, T4);
            slow.push(e.b_cond_placeholder(Cond::Ne));
        }
        e.and_mask_32(T3, T3, 0x3FFF, T4);
        access.emit_fast_op(e, FAST_AUX, T3, load);
        fast_done.push(e.b_placeholder());
        e.patch_cb(no_dtcm);
        e.patch_b_cond(not_dtcm);
    }

    // 2. Main RAM (`0x02xx_xxxx`, masked to 4 MiB mirror).
    // Compute top region byte once and reuse across `0x02`, `0x03`, and `0x04`.
    e.lsr_imm_32(T3, eff, 24);
    let no_main = e.cbz_64_placeholder(MAIN_RAM);
    e.cmp_imm_32(T3, 0x02);
    let not_main = e.b_cond_placeholder(Cond::Ne);
    if align_mask != 0 {
        e.tst_mask_32(eff, align_mask, T4);
        slow.push(e.b_cond_placeholder(Cond::Ne));
    }
    e.and_mask_32(T3, eff, 0x003F_FFFF, T4);
    if !load {
        emit_code_page_guard_fixed(e, T3, 0, &mut slow);
    }
    access.emit_fast_op(e, MAIN_RAM, T3, load);
    fast_done.push(e.b_placeholder());
    e.patch_cb(no_main);
    e.patch_b_cond(not_main);

    // 3. `0x03xx_xxxx`: ARM7 WRAM (`0x0380_0000`) & Shared WRAM window (`WRAMCNT`-resolved).
    e.cmp_imm_32(T3, 0x03);
    let not_wram = e.b_cond_placeholder(Cond::Ne);
    if align_mask != 0 {
        e.tst_mask_32(eff, align_mask, T4);
        slow.push(e.b_cond_placeholder(Cond::Ne));
    }
    if !cfg.armv5 {
        e.tst_mask_32(eff, 0x0080_0000, T4);
        let is_shared = e.b_cond_placeholder(Cond::Eq);
        e.and_mask_32(T3, eff, 0xFFFF, T4);
        if !load {
            emit_code_page_guard_fixed(e, T3, (CODE_PAGES_MAIN + CODE_PAGES_ITCM) as u32, &mut slow);
        }
        access.emit_fast_op(e, FAST_AUX, T3, load);
        fast_done.push(e.b_placeholder());
        e.patch_b_cond(is_shared);
    }
    e.ldr_uoff_64(IP0, CTX, CTX_SHARED_WRAM_WIN as u32);
    slow.push(e.cbz_64_placeholder(IP0));
    e.ldr_uoff_32(T4, CTX, CTX_SHARED_WRAM_MASK as u32);
    e.and_reg_32(T3, eff, T4);
    if !load {
        emit_code_page_guard_dynamic(e, T3, &mut slow);
    }
    access.emit_fast_op(e, IP0, T3, load);
    fast_done.push(e.b_placeholder());
    e.patch_b_cond(not_wram);

    // 4. `0x04xx_xxxx`: strictly whitelisted side-effect-free IO registers stored
    // verbatim in `arm9_io` / `arm7_io` (verified against `core/src/nds/mmu.rs`).
    // - ARM9 reads:  `0x0000..=0x00FF` (DISPCNT/DISPSTAT/VCOUNT/BG*/WIN*/BLD*/DMA)
    //                and `0x1000..=0x1FFF` (Engine B PPU regs).
    // - ARM9 writes: `0x0000..=0x0003`, `0x0008..=0x0057`, `0x1000..=0x1003`, `0x1008..=0x1057`
    //                (DISPCNT/BGxCNT/BGxHOFS..VOFS/BG2PA..BG3Y/WIN*/MOSAIC/BLD*).
    //                Excludes DISPSTAT(0x04), VCOUNT(0x06), DMA(0xB0+), IRQ, IPC, timers, GX.
    // - ARM7 reads:  `0x0000..=0x00FF`.
    // - ARM7 writes: `0x0000..=0x0003`, `0x0008..=0x0057`.
    e.cmp_imm_32(T3, 0x04);
    let not_io = e.b_cond_placeholder(Cond::Ne);
    let io_ctx_off = if cfg.armv5 { CTX_ARM9_IO } else { CTX_ARM7_IO };
    e.ldr_uoff_64(IP0, CTX, io_ctx_off as u32);
    slow.push(e.cbz_64_placeholder(IP0));
    if align_mask != 0 {
        e.tst_mask_32(eff, align_mask, T4);
        slow.push(e.b_cond_placeholder(Cond::Ne));
    }
    e.and_mask_32(T3, eff, 0x00FF_FFFF, T4);
    if load {
        e.cmp_imm_32(T3, 0x0100);
        if cfg.armv5 {
            let io_hit = e.b_cond_placeholder(Cond::Cc);
            e.lsr_imm_32(T4, T3, 12);
            e.cmp_imm_32(T4, 1);
            slow.push(e.b_cond_placeholder(Cond::Ne));
            e.patch_b_cond(io_hit);
        } else {
            slow.push(e.b_cond_placeholder(Cond::Cs));
        }
        access.emit_fast_op(e, IP0, T3, true);
        fast_done.push(e.b_placeholder());
    } else {
        let mut hits = Vec::with_capacity(3);
        e.sub_imm_32(T4, T3, 0x08);
        e.cmp_imm_32(T4, 0x50);
        hits.push(e.b_cond_placeholder(Cond::Cc));
        e.cmp_imm_32(T3, 0x04);
        hits.push(e.b_cond_placeholder(Cond::Cc));
        if cfg.armv5 {
            e.lsr_imm_32(T4, T3, 12);
            e.cmp_imm_32(T4, 1);
            slow.push(e.b_cond_placeholder(Cond::Ne));
            e.and_mask_32(T4, T3, 0x0FFF, T5);
            e.cmp_imm_32(T4, 0x04);
            hits.push(e.b_cond_placeholder(Cond::Cc));
            e.sub_imm_32(T4, T4, 0x08);
            e.cmp_imm_32(T4, 0x50);
            slow.push(e.b_cond_placeholder(Cond::Cs));
        } else {
            slow.push(e.b_placeholder());
        }
        for h in hits {
            e.patch_b_cond(h);
        }
        access.emit_fast_op(e, IP0, T3, false);
        fast_done.push(e.b_placeholder());
    }
    e.patch_b_cond(not_io);

    // 5. ARM9 ITCM (code/literal pools & data writes with code-page guard).
    if cfg.armv5 {
        e.ldr_uoff_64(IP0, CTX, CTX_ITCM as u32);
        slow.push(e.cbz_64_placeholder(IP0));
        e.ldr_uoff_32(T3, CTX, CTX_ITCM_BASE as u32);
        e.sub_reg_32(T3, eff, T3);
        e.ldr_uoff_32(T4, CTX, CTX_ITCM_SIZE as u32);
        e.cmp_reg_32(T3, T4);
        slow.push(e.b_cond_placeholder(Cond::Cs));
        if align_mask != 0 {
            e.tst_mask_32(eff, align_mask, T4);
            slow.push(e.b_cond_placeholder(Cond::Ne));
        }
        e.and_mask_32(T3, T3, 0x7FFF, T4);
        if !load {
            emit_code_page_guard_fixed(e, T3, CODE_PAGES_MAIN as u32, &mut slow);
        }
        access.emit_fast_op(e, IP0, T3, load);
        fast_done.push(e.b_placeholder());
    } else {
        slow.push(e.b_placeholder());
    }

    (fast_done, slow)
}

fn emit_addr_offset(e: &mut A64Emitter, rc: &mut RegCache, off: TransferOffset, dst: Reg, pc: u32) {
    match off {
        TransferOffset::Imm(imm) => e.mov_imm32(dst, imm),
        TransferOffset::Reg { rm, shift } => {
            let src = rc.read_direct(e, rm, pc, T2);
            if matches!(shift, Shift::Pass) {
                e.mov_rr_32(dst, src);
            } else {
                emit_shift(e, dst, src, shift, None);
            }
        }
    }
}

fn emit_transfer(
    e: &mut A64Emitter,
    rc: &mut RegCache,
    t: SingleTransfer,
    pc: u32,
    cfg: EmitCfg,
    read_irq_exit: bool,
) -> Option<usize> {
    rc.read_to(e, T0, t.rn, pc);
    if t.align_base && t.rn == 15 {
        e.and_mask_32(T0, T0, !3u32, T2);
    }
    emit_addr_offset(e, rc, t.offset, T1, pc);
    if t.up {
        e.add_reg_32(T2, T0, T1);
    } else {
        e.sub_reg_32(T2, T0, T1);
    }
    let eff = if t.pre { T2 } else { T0 };

    if t.writes_base() && t.load {
        rc.write_from(e, t.rn, T2);
    }
    if !t.load {
        if t.rd == 15 {
            // ARM `STR pc` stores `addr + 12` (`pc + 4`).
            e.mov_imm32(Reg::R2, pc.wrapping_add(4));
        } else {
            rc.read_to(e, Reg::R2, t.rd, pc);
        }
    }

    let access = if t.byte { MemAccess::Byte } else { MemAccess::Word };
    let (fast_done, slow) = emit_single_fastmem(e, eff, access, t.load, cfg);

    patch_sites(e, slow);

    e.mov_rr_32(Reg::R1, eff);
    if t.load {
        if t.byte {
            emit_thunk_call(e, rc, cfg.thunk(thunks::Access::ReadByte), false);
        } else {
            emit_thunk_call(e, rc, cfg.thunk(thunks::Access::ReadWord), true);
        }
    } else {
        let th = if t.byte {
            thunks::Access::WriteByte
        } else {
            thunks::Access::WriteWord
        };
        emit_thunk_call(e, rc, cfg.thunk(th), true);
    }

    let mut bypass_irq = None;
    if read_irq_exit && t.load && !t.byte {
        if t.rd == 15 {
            emit_pc_write_load(e, Reg::R0, cfg);
        } else {
            rc.write_from(e, t.rd, Reg::R0);
        }
        let slow_to_irq = e.b_placeholder();
        for s in fast_done {
            e.patch_b(s);
        }
        if t.rd == 15 {
            emit_pc_write_load(e, Reg::R0, cfg);
        } else {
            rc.write_from(e, t.rd, Reg::R0);
        }
        bypass_irq = Some(e.b_placeholder());
        e.patch_b(slow_to_irq);
    } else {
        for s in fast_done {
            e.patch_b(s);
        }
        if t.load {
            if t.rd == 15 {
                emit_pc_write_load(e, Reg::R0, cfg);
            } else {
                rc.write_from(e, t.rd, Reg::R0);
            }
        } else if t.writes_base() {
            rc.read_to(e, T0, t.rn, pc);
            emit_addr_offset(e, rc, t.offset, T1, pc);
            if t.up {
                e.add_reg_32(T0, T0, T1);
            } else {
                e.sub_reg_32(T0, T0, T1);
            }
            rc.write_from(e, t.rn, T0);
        }
    }
    bypass_irq
}

fn patch_sites(e: &mut A64Emitter, sites: Vec<usize>) {
    for s in sites {
        let w = u32::from_le_bytes([
            e.as_slice()[s],
            e.as_slice()[s + 1],
            e.as_slice()[s + 2],
            e.as_slice()[s + 3],
        ]);
        if (w & 0xFC00_0000) == 0x1400_0000 {
            e.patch_b(s);
        } else if (w & 0xFF00_0000) == 0x5400_0000 {
            e.patch_b_cond(s);
        } else {
            e.patch_cb(s);
        }
    }
}

fn emit_half(e: &mut A64Emitter, rc: &mut RegCache, t: HalfTransfer, pc: u32, cfg: EmitCfg) {
    rc.read_to(e, T0, t.rn, pc);
    match t.offset {
        HalfOffset::Imm(imm) => e.mov_imm32(T1, imm),
        HalfOffset::Reg(rm) => rc.read_to(e, T1, rm, pc),
    }
    if t.up {
        e.add_reg_32(T2, T0, T1);
    } else {
        e.sub_reg_32(T2, T0, T1);
    }
    let eff = if t.pre { T2 } else { T0 };

    if t.writes_base() && t.load {
        rc.write_from(e, t.rn, T2);
    }
    if !t.load {
        rc.read_to(e, Reg::R2, t.rd, pc);
    }

    let access = match t.kind {
        HalfKind::Half => MemAccess::Half,
        HalfKind::SignedByte => MemAccess::SignedByte,
        HalfKind::SignedHalf => MemAccess::SignedHalf,
    };
    let (fast_done, slow) = emit_single_fastmem(e, eff, access, t.load, cfg);

    patch_sites(e, slow);

    e.mov_rr_32(Reg::R1, eff);
    if t.load {
        match t.kind {
            HalfKind::Half => emit_thunk_call(e, rc, cfg.thunk(thunks::Access::ReadHalfword), false),
            HalfKind::SignedByte => {
                emit_thunk_call(e, rc, cfg.thunk(thunks::Access::ReadByte), false);
                e.sxtb_32(Reg::R0, Reg::R0);
            }
            HalfKind::SignedHalf => {
                e.tst_mask_32(eff, 1, T3);
                let is_odd = e.b_cond_placeholder(Cond::Ne);
                emit_thunk_call(e, rc, cfg.thunk(thunks::Access::ReadHalfword), false);
                e.sxth_32(Reg::R0, Reg::R0);
                let sh_done = e.b_placeholder();
                e.patch_b_cond(is_odd);
                e.mov_rr_32(Reg::R1, eff);
                emit_thunk_call(e, rc, cfg.thunk(thunks::Access::ReadByte), false);
                e.sxtb_32(Reg::R0, Reg::R0);
                e.patch_b(sh_done);
            }
        }
    } else {
        emit_thunk_call(e, rc, cfg.thunk(thunks::Access::WriteHalfword), true);
    }

    for s in fast_done {
        e.patch_b(s);
    }

    if t.load {
        rc.write_from(e, t.rd, Reg::R0);
    } else if t.writes_base() {
        rc.read_to(e, T0, t.rn, pc);
        match t.offset {
            HalfOffset::Imm(imm) => e.mov_imm32(T1, imm),
            HalfOffset::Reg(rm) => rc.read_to(e, T1, rm, pc),
        }
        if t.up {
            e.add_reg_32(T0, T0, T1);
        } else {
            e.sub_reg_32(T0, T0, T1);
        }
        rc.write_from(e, t.rn, T0);
    }
}

/// Emit `LDP`/`STP` burst sequence over `list` using host base pointer `ptr_reg`,
/// reading/writing directly through `RegCache` when slots are allocated.
fn emit_ldp_stp_regs(
    e: &mut A64Emitter,
    rc: &mut RegCache,
    ptr_reg: Reg,
    list: u16,
    load: bool,
    pc: u32,
    rn: u32,
    stores_written_back_base: bool,
    wb_reg: Reg,
) {
    let mut regs = [0u32; 16];
    let mut n = 0usize;
    for r in 0..16u32 {
        if (list & (1 << r)) != 0 {
            regs[n] = r;
            n += 1;
        }
    }
    let mut i = 0usize;
    while i + 1 < n {
        let ra = regs[i];
        let rb = regs[i + 1];
        let off = (i * 4) as i32;
        if load {
            let ha = rc.host_of(ra);
            let hb = if rb == 15 { None } else { rc.host_of(rb) };
            let dst_a = ha.unwrap_or(T3);
            let dst_b = if rb == 15 { Reg::R0 } else { hb.unwrap_or(T4) };
            e.ldp_32_off(dst_a, dst_b, ptr_reg, off);
            if ha.is_some() {
                rc.mark_dirty_mask(1u16 << ra);
            }
            if hb.is_some() {
                rc.mark_dirty_mask(1u16 << rb);
            }
            if ha.is_none() && hb.is_none() && rb != 15 && rb == ra + 1 {
                e.stp_32_off(dst_a, dst_b, GPR_BASE, (ra * 4) as i32);
            } else {
                if ha.is_none() {
                    e.str_uoff_32(dst_a, GPR_BASE, ra * 4);
                }
                if rb != 15 && hb.is_none() {
                    e.str_uoff_32(dst_b, GPR_BASE, rb * 4);
                }
            }
        } else {
            let src_a = if ra == 15 {
                e.mov_imm32(T3, pc.wrapping_add(4));
                T3
            } else if ra == rn && stores_written_back_base && i > 0 {
                wb_reg
            } else {
                rc.read_direct(e, ra, pc, T3)
            };
            let src_b = if rb == 15 {
                e.mov_imm32(T4, pc.wrapping_add(4));
                T4
            } else if rb == rn && stores_written_back_base {
                wb_reg
            } else {
                rc.read_direct(e, rb, pc, T4)
            };
            e.stp_32_off(src_a, src_b, ptr_reg, off);
        }
        i += 2;
    }
    if i < n {
        let r = regs[i];
        let off = (i * 4) as u32;
        if load {
            let h = if r == 15 { None } else { rc.host_of(r) };
            let dst = if r == 15 { Reg::R0 } else { h.unwrap_or(T3) };
            e.ldr_uoff_32(dst, ptr_reg, off);
            if r != 15 {
                if h.is_some() {
                    rc.mark_dirty_mask(1u16 << r);
                } else {
                    e.str_uoff_32(dst, GPR_BASE, r * 4);
                }
            }
        } else {
            let src = if r == 15 {
                e.mov_imm32(T3, pc.wrapping_add(4));
                T3
            } else if r == rn && stores_written_back_base && i > 0 {
                wb_reg
            } else {
                rc.read_direct(e, r, pc, T3)
            };
            e.str_uoff_32(src, ptr_reg, off);
        }
    }
}

fn emit_block_code_page_guard(
    e: &mut A64Emitter,
    off_reg: Reg,
    span: u32,
    page_base: u32,
    dynamic_page_base: bool,
    slow_sites: &mut Vec<usize>,
) {
    e.lsr_imm_32(T3, off_reg, CODE_PAGE_BITS);
    if dynamic_page_base {
        e.ldr_uoff_32(T4, CTX, CTX_SHARED_WRAM_PAGE_BASE as u32);
        e.add_reg_32(T3, T3, T4);
    } else if page_base != 0 {
        if page_base < 4096 {
            e.add_imm_32(T3, T3, page_base);
        } else {
            e.mov_imm32(T4, page_base);
            e.add_reg_32(T3, T3, T4);
        }
    }
    e.ldrb_reg(T3, CODE_PAGES, T3);
    slow_sites.push(e.cbnz_32_placeholder(T3));
    if span > 4 {
        e.add_imm_32(T3, off_reg, span - 4);
        e.lsr_imm_32(T3, T3, CODE_PAGE_BITS);
        if dynamic_page_base {
            e.ldr_uoff_32(T4, CTX, CTX_SHARED_WRAM_PAGE_BASE as u32);
            e.add_reg_32(T3, T3, T4);
        } else if page_base != 0 {
            if page_base < 4096 {
                e.add_imm_32(T3, T3, page_base);
            } else {
                e.mov_imm32(T4, page_base);
                e.add_reg_32(T3, T3, T4);
            }
        }
        e.ldrb_reg(T3, CODE_PAGES, T3);
        slow_sites.push(e.cbnz_32_placeholder(T3));
    }
}

fn emit_block_fastmem(
    e: &mut A64Emitter,
    rc: &mut RegCache,
    start_addr: Reg,
    span: u32,
    list: u16,
    load: bool,
    pc: u32,
    rn: u32,
    stores_written_back_base: bool,
    wb_reg: Reg,
    cfg: EmitCfg,
) -> (Vec<usize>, Vec<usize>) {
    let mut fast_done = Vec::with_capacity(4);
    let mut slow = Vec::with_capacity(8);

    e.tst_mask_32(start_addr, 3, T2);
    slow.push(e.b_cond_placeholder(Cond::Ne));

    // 1. ARM9 DTCM (non-executable -> zero code-page check!).
    if cfg.armv5 {
        let no_dtcm = e.cbz_64_placeholder(FAST_AUX);
        e.ldr_uoff_32(T2, CTX, CTX_DTCM_BASE as u32);
        e.sub_reg_32(T2, start_addr, T2);
        e.ldr_uoff_32(T4, CTX, CTX_DTCM_SIZE as u32);
        e.cmp_reg_32(T2, T4);
        let not_dtcm = e.b_cond_placeholder(Cond::Cs);
        // Reject transfers straddling the active DTCM window (e.g. 4 KiB / 8 KiB)
        // as well as those wrapping the 16 KiB backing buffer.
        e.sub_reg_32(T3, T4, T2);
        e.mov_imm32(T4, span);
        e.cmp_reg_32(T3, T4);
        slow.push(e.b_cond_placeholder(Cond::Cc));
        e.and_mask_32(T2, T2, 0x3FFF, T3);
        e.add_imm_32(T3, T2, span);
        e.mov_imm32(T4, 0x4000);
        e.cmp_reg_32(T3, T4);
        slow.push(e.b_cond_placeholder(Cond::Hi));
        e.add_uxtw_64(IP0, FAST_AUX, T2);
        emit_ldp_stp_regs(e, rc, IP0, list, load, pc, rn, stores_written_back_base, wb_reg);
        fast_done.push(e.b_placeholder());
        e.patch_cb(no_dtcm);
        e.patch_b_cond(not_dtcm);
    }

    // 2. Main RAM (`0x02xx_xxxx`, 4 MiB).
    let no_main = e.cbz_64_placeholder(MAIN_RAM);
    e.lsr_imm_32(T2, start_addr, 24);
    e.cmp_imm_32(T2, 0x02);
    let not_main = e.b_cond_placeholder(Cond::Ne);
    e.and_mask_32(T2, start_addr, 0x003F_FFFF, T3);
    e.add_imm_32(T3, T2, span);
    e.mov_imm32(T4, 0x0040_0000);
    e.cmp_reg_32(T3, T4);
    slow.push(e.b_cond_placeholder(Cond::Hi));
    if !load {
        emit_block_code_page_guard(e, T2, span, 0, false, &mut slow);
    }
    e.add_uxtw_64(IP0, MAIN_RAM, T2);
    emit_ldp_stp_regs(e, rc, IP0, list, load, pc, rn, stores_written_back_base, wb_reg);
    fast_done.push(e.b_placeholder());
    e.patch_cb(no_main);
    e.patch_b_cond(not_main);

    // 3. `0x03xx_xxxx`: ARM7 WRAM (`0x0380_0000`) & Shared WRAM window.
    e.lsr_imm_32(T2, start_addr, 24);
    e.cmp_imm_32(T2, 0x03);
    slow.push(e.b_cond_placeholder(Cond::Ne));
    if !cfg.armv5 {
        e.tst_mask_32(start_addr, 0x0080_0000, T3);
        let is_shared = e.b_cond_placeholder(Cond::Eq);
        e.and_mask_32(T2, start_addr, 0xFFFF, T3);
        e.add_imm_32(T3, T2, span);
        e.mov_imm32(T4, 0x1_0000);
        e.cmp_reg_32(T3, T4);
        slow.push(e.b_cond_placeholder(Cond::Hi));
        if !load {
            emit_block_code_page_guard(
                e,
                T2,
                span,
                (CODE_PAGES_MAIN + CODE_PAGES_ITCM) as u32,
                false,
                &mut slow,
            );
        }
        e.add_uxtw_64(IP0, FAST_AUX, T2);
        emit_ldp_stp_regs(e, rc, IP0, list, load, pc, rn, stores_written_back_base, wb_reg);
        fast_done.push(e.b_placeholder());
        e.patch_b_cond(is_shared);
    }
    e.ldr_uoff_64(IP1, CTX, CTX_SHARED_WRAM_WIN as u32);
    slow.push(e.cbz_64_placeholder(IP1));
    e.ldr_uoff_32(T4, CTX, CTX_SHARED_WRAM_MASK as u32);
    e.and_reg_32(T2, start_addr, T4);
    e.add_imm_32(T3, T2, span);
    e.add_imm_32(T4, T4, 1);
    e.cmp_reg_32(T3, T4);
    slow.push(e.b_cond_placeholder(Cond::Hi));
    if !load {
        emit_block_code_page_guard(e, T2, span, 0, true, &mut slow);
    }
    e.add_uxtw_64(IP0, IP1, T2);
    emit_ldp_stp_regs(e, rc, IP0, list, load, pc, rn, stores_written_back_base, wb_reg);
    fast_done.push(e.b_placeholder());

    (fast_done, slow)
}

fn emit_block_transfer(
    e: &mut A64Emitter,
    rc: &mut RegCache,
    b: BlockTransfer,
    pc: u32,
    cfg: EmitCfg,
    read_irq_exit: bool,
) -> Option<usize> {
    let count = b.count();
    let span = b.span();
    let start_delta = match (b.up, b.pre) {
        (true, false) => 0i32,
        (true, true) => 4,
        (false, false) => -(span as i32) + 4,
        (false, true) => -(span as i32),
    };
    let wb_delta = if b.up { span as i32 } else { -(span as i32) };

    rc.read_to(e, T0, b.rn, pc);
    if start_delta >= 0 {
        e.add_imm_32(T1, T0, start_delta as u32);
    } else {
        e.sub_imm_32(T1, T0, (-start_delta) as u32);
    }
    e.and_mask_32(T1, T1, !3u32, T2);

    // An STM that stores its own base after the first slot writes the
    // written-back base value, matching `GbaCpu::arm_block_transfer`.
    let stores_written_back_base = !b.load
        && b.writeback
        && (b.list >> b.rn) & 1 != 0
        && (b.list & ((1u16 << b.rn) - 1)) != 0;
    if stores_written_back_base {
        if wb_delta >= 0 {
            e.add_imm_32(T5, T0, wb_delta as u32);
        } else {
            e.sub_imm_32(T5, T0, (-wb_delta) as u32);
        }
    }

    let (fast_done, slow) = emit_block_fastmem(
        e,
        rc,
        T1,
        span,
        b.list,
        b.load,
        pc,
        b.rn,
        stores_written_back_base,
        T5,
        cfg,
    );

    patch_sites(e, slow);

    // Slow path via bulk read_words / write_words thunk.
    if !b.load {
        let mut slot = 0u32;
        for r in 0..16u32 {
            if (b.list & (1 << r)) == 0 {
                continue;
            }
            if r == 15 {
                store_imm32(e, CTX, (CTX_WORDS + (slot * 4) as i32) as u32, pc.wrapping_add(4));
            } else if r == b.rn && stores_written_back_base && slot > 0 {
                e.str_uoff_32(T5, CTX, (CTX_WORDS + (slot * 4) as i32) as u32);
            } else {
                let src = rc.read_direct(e, r, pc, T2);
                e.str_uoff_32(src, CTX, (CTX_WORDS + (slot * 4) as i32) as u32);
            }
            slot += 1;
        }
    }
    e.mov_rr_32(Reg::R1, T1);
    e.add_imm_64(Reg::R2, CTX, CTX_WORDS as u32);
    e.mov_imm32(Reg::R3, count);
    if b.load {
        emit_thunk_call(e, rc, cfg.thunk(thunks::Access::ReadWords), true);
        let mut slot = 0u32;
        for r in 0..15u32 {
            if (b.list & (1 << r)) == 0 {
                continue;
            }
            let dst = rc.host_of(r).unwrap_or(T2);
            e.ldr_uoff_32(dst, CTX, (CTX_WORDS + (slot * 4) as i32) as u32);
            rc.write_from(e, r, dst);
            slot += 1;
        }
        if b.loads_pc() {
            let pc_slot = count - 1;
            e.ldr_uoff_32(Reg::R0, CTX, (CTX_WORDS + (pc_slot * 4) as i32) as u32);
        }
    } else {
        emit_thunk_call(e, rc, cfg.thunk(thunks::Access::WriteWords), true);
    }

    let mut bypass_irq = None;
    if read_irq_exit && b.load {
        if b.writes_base() {
            rc.read_to(e, T0, b.rn, pc);
            if wb_delta >= 0 {
                e.add_imm_32(T0, T0, wb_delta as u32);
            } else {
                e.sub_imm_32(T0, T0, (-wb_delta) as u32);
            }
            rc.write_from(e, b.rn, T0);
        }
        let slow_to_irq = e.b_placeholder();
        for s in fast_done {
            e.patch_b(s);
        }
        if b.writes_base() {
            rc.read_to(e, T0, b.rn, pc);
            if wb_delta >= 0 {
                e.add_imm_32(T0, T0, wb_delta as u32);
            } else {
                e.sub_imm_32(T0, T0, (-wb_delta) as u32);
            }
            rc.write_from(e, b.rn, T0);
        }
        bypass_irq = Some(e.b_placeholder());
        e.patch_b(slow_to_irq);
    } else {
        for s in fast_done {
            e.patch_b(s);
        }
        if b.writes_base() {
            rc.read_to(e, T0, b.rn, pc);
            if wb_delta >= 0 {
                e.add_imm_32(T0, T0, wb_delta as u32);
            } else {
                e.sub_imm_32(T0, T0, (-wb_delta) as u32);
            }
            rc.write_from(e, b.rn, T0);
        }
    }

    if b.loads_pc() {
        emit_pc_write_load(e, Reg::R0, cfg);
    }
    bypass_irq
}

fn emit_thumb_pop_pc(e: &mut A64Emitter, rc: &mut RegCache, list: u8, cfg: EmitCfg) {
    let count = list.count_ones() + 1;
    let span = count * 4;
    let full_list = u16::from(list) | 0x8000;
    rc.read_to(e, T1, 13, 0);
    e.and_mask_32(T1, T1, !3u32, T2);

    let (fast_done, slow) = emit_block_fastmem(
        e,
        rc,
        T1,
        span,
        full_list,
        true,
        0,
        13,
        false,
        T5,
        cfg,
    );

    patch_sites(e, slow);

    rc.read_to(e, Reg::R1, 13, 0);
    e.and_mask_32(Reg::R1, Reg::R1, !3u32, T2);
    e.add_imm_64(Reg::R2, CTX, CTX_WORDS as u32);
    e.mov_imm32(Reg::R3, count);
    emit_thunk_call(e, rc, cfg.thunk(thunks::Access::ReadWords), true);

    let mut slot = 0u32;
    for r in 0..8u32 {
        if (list & (1 << r)) != 0 {
            let dst = rc.host_of(r).unwrap_or(T0);
            e.ldr_uoff_32(dst, CTX, (CTX_WORDS + (slot * 4) as i32) as u32);
            rc.write_from(e, r, dst);
            slot += 1;
        }
    }
    e.ldr_uoff_32(Reg::R0, CTX, (CTX_WORDS + (slot * 4) as i32) as u32);

    for s in fast_done {
        e.patch_b(s);
    }

    rc.read_to(e, T0, 13, 0);
    e.add_imm_32(T0, T0, span);
    rc.write_from(e, 13, T0);
    emit_pc_write_load(e, Reg::R0, cfg);
}
