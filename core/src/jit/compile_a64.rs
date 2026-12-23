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
//! - `X22` = `MAIN_RAM` (`ctx.main_ram`, null when TCM overlaps or watch armed), callee-saved
//! - `X23` = `CODE_PAGES` (`ctx.code_block_pages`), callee-saved
//! - `X29`/`X30` = frame pointer / link register, saved on stack (16-byte SP alignment)
//! - `W9..W15`, `W0..W7`, `X16`, `X17` = volatile scratch (never live across thunk calls)
//!
//! # Flag Semantics
//! ARMv8-A `PSTATE.NZCV` shares the exact bit positions (31:28) and carry
//! polarity (C=1 means no borrow on subtract) with ARMv4T/ARMv5TE `CPSR`, so
//! condition evaluation and arithmetic flag updates need zero inversion logic.

use crate::jit::a64::{A64Emitter, Cond, Reg};
use crate::jit::compile::{
    decode_body, hist_for, ArmCond, BlockTransfer, Clz, Compiled, CompiledExit, DataProcImm,
    DirectBranch, DispatchPlan, EarlyExit, EmitCfg, Exchange, FlagMode, HalfKind, HalfOffset,
    HalfTransfer, Instr, LinkSlots, Mrs, Msr, MsrOperand, Multiply, Operand2, Shift, ShiftOp,
    SingleTransfer, TransferOffset, CTX_BUDGET, CTX_CLASS_HITS,
    CTX_CODE_PAGES, CTX_CPSR, CTX_CYCLES, CTX_EXEC_LR, CTX_EXIT_IDX, CTX_EXTRA_CYCLES,
    CTX_GPR, CTX_LAST_EXIT, CTX_MAIN_RAM, CTX_MMU, CTX_PC_MODIFIED, CTX_RETIRED, CTX_STOP,
    CTX_WORDS, READ_IRQ_EXIT_BASE,
};
use crate::jit::exec_mem::thunks;

// Callee-saved pinned registers.
const CTX: Reg = Reg::R19;
const GPR_BASE: Reg = Reg::R20;
const CPSR: Reg = Reg::R21;
const MAIN_RAM: Reg = Reg::R22;
const CODE_PAGES: Reg = Reg::R23;

// Caller-saved scratch registers (never live across thunk calls).
const T0: Reg = Reg::R9;
const T1: Reg = Reg::R10;
const T2: Reg = Reg::R11;
const T3: Reg = Reg::R12;
const T4: Reg = Reg::R13;
const T5: Reg = Reg::R14;
const IP0: Reg = Reg::R16;
const IP1: Reg = Reg::R17;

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

    let mut e = A64Emitter::new();
    emit_prologue(&mut e);
    let body_entry = e.len();

    let mut unconditional_hist = [0u64; 6];
    let mut early_exit: Option<EarlyExit> = None;
    let mut exits: Vec<CompiledExit> = Vec::new();
    let mut cycles = 0u32;
    let mut worst_extra = 0u32;

    for (i, op) in decoded.iter().enumerate() {
        let terminal = i + 1 == decoded.len();
        let read_irq_exit = cfg.armv5 && op.reads_word_memory() && !terminal;
        if terminal || read_irq_exit {
            // Capture pre-instruction LR for diagnostics (`arm9_exec_lr`).
            e.ldr_uoff_32(T0, GPR_BASE, 14 * 4);
            e.str_uoff_32(T0, CTX, CTX_EXEC_LR as u32);
            if terminal {
                store_imm32(&mut e, GPR_BASE, 15 * 4, final_pc);
            }
        }

        let pc = addrs[i].wrapping_add(lead);
        if op.cond() == ArmCond::ALWAYS {
            cycles += op.cycles();
            unconditional_hist[op.hist_bucket()] += 1;
            emit_instr(&mut e, op, pc, terminal, cfg);
        } else {
            cycles += 1;
            worst_extra += op.cycles().saturating_sub(1);
            e.msr_nzcv(CPSR);
            let skip = e.b_cond_placeholder(Cond::from_arm(op.cond().0).invert());
            if !thumb {
                inc_ctx_u32(&mut e, (CTX_CLASS_HITS + (op.hist_bucket() as i32) * 4) as u32, 1);
            }
            if op.cycles() > 1 {
                inc_ctx_u32(&mut e, CTX_EXTRA_CYCLES as u32, op.cycles() - 1);
            }
            let taken_target = match op {
                Instr::Branch(b) => Some(pc.wrapping_add((b.offset << 2) as u32)),
                Instr::TBranch(t) => Some((pc as i32).wrapping_add(t.delta) as u32),
                _ => None,
            };
            let early = !terminal && taken_target.is_some();
            if early {
                emit_branch_taken_exit(&mut e, op, pc);
                early_exit = Some(EarlyExit { cycles, last_addr: addrs[i] });
                let hist = hist_for(thumb, &unconditional_hist);
                match link {
                    Some(slots) => exits.push(emit_linked_exit(
                        &mut e,
                        slots,
                        ExitShape {
                            index: 1,
                            target: taken_target,
                            sets_pc: true,
                            cycles,
                            retired: i + 1,
                            start,
                        },
                        &hist,
                    )),
                    None => emit_epilogue(&mut e, cycles, i + 1, &hist),
                }
            } else {
                emit_instr(&mut e, op, pc, terminal, cfg);
                if let (true, Some(slots), Some(target)) = (terminal, link, taken_target) {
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
                    ));
                }
            }
            e.patch_b_cond(skip);
        }

        if read_irq_exit {
            e.ldr_uoff_32(T0, CTX, CTX_STOP as u32);
            let no_irq = e.cbz_32_placeholder(T0);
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
                    );
                }
                None => {
                    store_imm32(&mut e, CTX, CTX_EXIT_IDX as u32, u32::from(index));
                    emit_epilogue(&mut e, cycles, i + 1, &hist);
                }
            }
            e.patch_cb(no_irq);
        }
    }

    let fall_through = addrs[decoded.len() - 1].wrapping_add(step);
    let last_op = decoded.last().copied();
    let main_target = match last_op {
        Some(Instr::Branch(b)) if b.cond == ArmCond::ALWAYS => {
            Some(addrs[decoded.len() - 1].wrapping_add(lead).wrapping_add((b.offset << 2) as u32))
        }
        Some(Instr::TBranch(t)) if t.cond == ArmCond::ALWAYS => {
            Some((addrs[decoded.len() - 1].wrapping_add(lead) as i32).wrapping_add(t.delta) as u32)
        }
        Some(Instr::TBlPad(b)) => Some(b.target),
        Some(op) if op.is_runtime_branch() => None,
        _ => Some(fall_through),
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
            emit_dispatch_exit(&mut e, plan, shape, &main_hist)
        } else {
            emit_linked_exit(&mut e, slots, shape, &main_hist)
        };
        exits.push(exit);
    } else {
        emit_epilogue(&mut e, cycles, decoded.len(), &main_hist);
    }

    Some(Compiled {
        code: e.into_vec(),
        instructions: decoded.len(),
        static_cycles: cycles,
        worst_cycles: cycles.saturating_add(worst_extra),
        unconditional_hist,
        thumb,
        early_exit,
        body_entry,
        exits,
    })
}

// ---------------------------------------------------------------------------
// Prologue / Epilogue / Linking / Dispatch
// ---------------------------------------------------------------------------

struct ExitShape {
    index: u8,
    target: Option<u32>,
    sets_pc: bool,
    cycles: u32,
    retired: usize,
    start: u32,
}

fn emit_prologue(e: &mut A64Emitter) {
    // Save callee-saved registers (64 bytes, 16-byte aligned).
    e.stp_64_pre(Reg::Fp, Reg::Lr, Reg::SpZr, -64);
    e.stp_64_off(CTX, GPR_BASE, Reg::SpZr, 16);
    e.stp_64_off(CPSR, MAIN_RAM, Reg::SpZr, 32);
    e.stp_64_off(CODE_PAGES, Reg::R24, Reg::SpZr, 48);

    // X0 = *mut JitContext.
    e.mov_rr_64(CTX, Reg::R0);
    e.ldr_uoff_64(GPR_BASE, CTX, CTX_GPR as u32);
    e.ldr_uoff_32(CPSR, CTX, CTX_CPSR as u32);
    e.ldr_uoff_64(MAIN_RAM, CTX, CTX_MAIN_RAM as u32);
    e.ldr_uoff_64(CODE_PAGES, CTX, CTX_CODE_PAGES as u32);
}

fn emit_restore_and_ret(e: &mut A64Emitter) {
    e.ldp_64_off(CODE_PAGES, Reg::R24, Reg::SpZr, 48);
    e.ldp_64_off(CPSR, MAIN_RAM, Reg::SpZr, 32);
    e.ldp_64_off(CTX, GPR_BASE, Reg::SpZr, 16);
    e.ldp_64_post(Reg::Fp, Reg::Lr, Reg::SpZr, 64);
    e.ret();
}

fn emit_bank_counters(e: &mut A64Emitter, static_cycles: u32, retired: usize, hist: &[u64; 6]) {
    inc_ctx_u32(e, CTX_RETIRED as u32, retired as u32);
    if static_cycles > 0 {
        inc_ctx_u32(e, CTX_CYCLES as u32, static_cycles);
    }
    for (b, &n) in hist.iter().enumerate() {
        if n > 0 {
            inc_ctx_u32(e, (CTX_CLASS_HITS + (b as i32) * 4) as u32, n as u32);
        }
    }
}

fn emit_epilogue(e: &mut A64Emitter, static_cycles: u32, retired: usize, hist: &[u64; 6]) {
    emit_bank_counters(e, static_cycles, retired, hist);
    e.str_uoff_32(CPSR, CTX, CTX_CPSR as u32);
    // Return value W0 = cycles + extra_cycles.
    e.ldr_uoff_32(Reg::R0, CTX, CTX_CYCLES as u32);
    e.ldr_uoff_32(T0, CTX, CTX_EXTRA_CYCLES as u32);
    e.add_reg_32(Reg::R0, Reg::R0, T0);
    emit_restore_and_ret(e);
}

fn emit_exit_epilogue(e: &mut A64Emitter, shape: &ExitShape) -> usize {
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
    emit_restore_and_ret(e);
    offset
}

fn emit_linked_exit(
    e: &mut A64Emitter,
    slots: &LinkSlots,
    shape: ExitShape,
    hist: &[u64; 6],
) -> CompiledExit {
    emit_bank_counters(e, shape.cycles, shape.retired, hist);
    let epilogue_offset = if shape.target.is_none() {
        emit_exit_epilogue(e, &shape)
    } else {
        // Break chain if budget spent or stop flag set.
        e.ldr_uoff_32(T0, CTX, CTX_CYCLES as u32);
        e.ldr_uoff_32(T1, CTX, CTX_EXTRA_CYCLES as u32);
        e.add_reg_32(T0, T0, T1);
        e.ldr_uoff_32(T1, CTX, CTX_BUDGET as u32);
        e.cmp_reg_32(T0, T1);
        let budget_spent = e.b_cond_placeholder(Cond::Cs);

        e.ldr_uoff_32(T0, CTX, CTX_STOP as u32);
        let stopped = e.cbnz_32_placeholder(T0);

        if shape.sets_pc {
            e.str_uoff_32(Reg::SpZr, CTX, CTX_PC_MODIFIED as u32);
        }
        e.mov_imm64(IP0, slots.addrs[usize::from(shape.index)]);
        e.ldr_uoff_64(IP1, IP0, 0);
        e.br(IP1);

        e.patch_b_cond(budget_spent);
        e.patch_cb(stopped);
        emit_exit_epilogue(e, &shape)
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
) -> CompiledExit {
    emit_bank_counters(e, shape.cycles, shape.retired, hist);

    e.ldr_uoff_32(T0, CTX, CTX_CYCLES as u32);
    e.ldr_uoff_32(T1, CTX, CTX_EXTRA_CYCLES as u32);
    e.add_reg_32(T0, T0, T1);
    e.ldr_uoff_32(T1, CTX, CTX_BUDGET as u32);
    e.cmp_reg_32(T0, T1);
    let budget_spent = e.b_cond_placeholder(Cond::Cs);

    e.ldr_uoff_32(T0, CTX, CTX_STOP as u32);
    let stopped = e.cbnz_32_placeholder(T0);

    // Load runtime R15 and probe DispatchSlot table (16 bytes: u32 tag, pad, u64 body).
    // Slot hash matches `runner::dispatch_slot`:
    // `((target >> 1).wrapping_mul(0x9E37_79B1)) & mask`.
    e.ldr_uoff_32(T0, GPR_BASE, 15 * 4);
    e.lsr_imm_32(T1, T0, 1);
    e.mov_imm32(T2, 0x9E37_79B1);
    e.mul_32(T1, T1, T2);
    e.mov_imm32(T2, plan.mask);
    e.and_reg_32(T1, T1, T2);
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
    let epilogue_offset = emit_exit_epilogue(e, &shape);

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
fn load_gpr(e: &mut A64Emitter, dst: Reg, r: u32, pc: u32) {
    if r == 15 {
        e.mov_imm32(dst, pc);
    } else {
        e.ldr_uoff_32(dst, GPR_BASE, r * 4);
    }
}

#[inline]
fn store_gpr(e: &mut A64Emitter, r: u32, src: Reg) {
    e.str_uoff_32(src, GPR_BASE, r * 4);
}

#[inline]
fn emit_thunk_call(e: &mut A64Emitter, thunk: usize, takes_context: bool) {
    if takes_context {
        e.mov_rr_64(Reg::R0, CTX);
    } else {
        e.ldr_uoff_64(Reg::R0, CTX, CTX_MMU as u32);
    }
    e.mov_imm64(IP0, thunk as u64);
    e.blr(IP0);
}

#[inline]
fn update_nzcv_from_pstate(e: &mut A64Emitter, mask: u32) {
    e.mrs_nzcv(T3);
    e.mov_imm32(T4, !mask);
    e.and_reg_32(CPSR, CPSR, T4);
    e.mov_imm32(T4, mask);
    e.and_reg_32(T3, T3, T4);
    e.orr_reg_32(CPSR, CPSR, T3);
}

// ---------------------------------------------------------------------------
// Instruction Emitters
// ---------------------------------------------------------------------------

fn emit_instr(e: &mut A64Emitter, op: &Instr, pc: u32, terminal: bool, cfg: EmitCfg) {
    match *op {
        Instr::DataProc(d) => emit_data_proc(e, d, pc),
        Instr::Transfer(t) => emit_transfer(e, t, pc, cfg),
        Instr::Half(h) => emit_half(e, h, pc, cfg),
        Instr::Mul(m) => emit_mul(e, m),
        Instr::Clz(c) => emit_clz(e, c),
        Instr::CopNop => {}
        Instr::Branch(b) => emit_branch(e, b, pc, terminal),
        Instr::Block(b) => emit_block_transfer(e, b, pc, cfg),
        Instr::Exchange(x) => emit_exchange(e, x, pc),
        Instr::Mrs(m) => emit_mrs(e, m),
        Instr::Msr(m) => emit_msr(e, m, pc, cfg),
        Instr::TBranch(t) => {
            if terminal {
                let target = (pc as i32).wrapping_add(t.delta) as u32;
                store_imm32(e, GPR_BASE, 15 * 4, target);
                store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
            }
        }
        Instr::TBl(b) => {
            let _ = b;
            store_imm32(e, GPR_BASE, 14 * 4, pc | 1);
        }
        Instr::TBlPad(b) => {
            if terminal {
                store_imm32(e, GPR_BASE, 15 * 4, b.target);
                store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
            }
        }
        Instr::TBx { link, rs } => {
            load_gpr(e, T1, rs, pc);
            if link {
                store_imm32(e, GPR_BASE, 14 * 4, pc.wrapping_sub(2) | 1);
            }
            // T := bit 0; R15 := target verbatim.
            e.bfi_32(CPSR, T1, 5, 1);
            store_gpr(e, 15, T1);
            store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
        }
        Instr::TPop { list } => emit_thumb_pop_pc(e, list, cfg),
    }
}

fn emit_branch_taken_exit(e: &mut A64Emitter, op: &Instr, pc: u32) {
    match *op {
        Instr::Branch(b) => {
            if b.link {
                store_imm32(e, GPR_BASE, 14 * 4, pc.wrapping_sub(4));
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
    store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
}

fn emit_branch(e: &mut A64Emitter, b: DirectBranch, pc: u32, terminal: bool) {
    if b.link {
        store_imm32(e, GPR_BASE, 14 * 4, pc.wrapping_sub(4));
    }
    if terminal {
        let target = pc.wrapping_add((b.offset << 2) as u32);
        store_imm32(e, GPR_BASE, 15 * 4, target);
        store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
    }
}

fn emit_exchange(e: &mut A64Emitter, x: Exchange, pc: u32) {
    load_gpr(e, T1, x.rm, pc);
    if x.link {
        store_imm32(e, GPR_BASE, 14 * 4, pc.wrapping_sub(4));
    }
    e.bfi_32(CPSR, T1, 5, 1);
    store_gpr(e, 15, T1);
    store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
}

fn emit_pc_write_load(e: &mut A64Emitter, val: Reg, cfg: EmitCfg) {
    // Matches `GbaCpu::load_pc` exactly: ARMv5 interworks and stores `val`
    // verbatim; ARMv4 clears bit 0 and leaves T untouched.
    if cfg.armv5 {
        e.bfi_32(CPSR, val, 5, 1);
    } else {
        e.mov_imm32(T2, !1u32);
        e.and_reg_32(val, val, T2);
    }
    store_gpr(e, 15, val);
    store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
}

fn emit_mrs(e: &mut A64Emitter, m: Mrs) {
    if m.spsr {
        emit_thunk_call(e, thunks::mrs_spsr as *const () as usize, true);
        store_gpr(e, m.rd, Reg::R0);
    } else {
        store_gpr(e, m.rd, CPSR);
    }
}

fn emit_msr(e: &mut A64Emitter, m: Msr, pc: u32, cfg: EmitCfg) {
    match m.operand {
        MsrOperand::Imm(v) => e.mov_imm32(Reg::R1, v),
        MsrOperand::Reg(rm) => load_gpr(e, Reg::R1, rm, pc),
    }
    e.mov_imm32(Reg::R2, m.mask);
    e.mov_rr_32(Reg::R3, CPSR);
    emit_thunk_call(e, cfg.thunk(thunks::Access::MsrCpsr), true);
    e.mov_rr_32(CPSR, Reg::R0);
}

fn emit_clz(e: &mut A64Emitter, c: Clz) {
    e.ldr_uoff_32(T0, GPR_BASE, c.rm * 4);
    e.clz_32(T0, T0);
    store_gpr(e, c.rd, T0);
}

fn emit_mul(e: &mut A64Emitter, m: Multiply) {
    e.ldr_uoff_32(T0, GPR_BASE, m.rm * 4);
    e.ldr_uoff_32(T1, GPR_BASE, m.rs * 4);
    match m.long {
        None => {
            if m.accumulate {
                e.ldr_uoff_32(T2, GPR_BASE, m.rn * 4);
                e.madd_32(T0, T0, T1, T2);
            } else {
                e.mul_32(T0, T0, T1);
            }
            store_gpr(e, m.rd, T0);
            if m.set_flags {
                e.cmp_imm_32(T0, 0);
                update_nzcv_from_pstate(e, 0xC000_0000);
            }
        }
        Some(signed) => {
            if m.accumulate {
                e.ldr_uoff_32(T2, GPR_BASE, m.rn * 4); // RdLo
                e.ldr_uoff_32(T3, GPR_BASE, m.rd * 4); // RdHi
                e.lsl_imm_64(T3, T3, 32);
                e.add_reg_64(T2, T2, T3);
            } else {
                e.mov_imm64(T2, 0);
            }
            if signed {
                e.smaddl(T0, T0, T1, T2);
            } else {
                e.umaddl(T0, T0, T1, T2);
            }
            store_gpr(e, m.rn, T0); // RdLo
            e.lsr_imm_64(T1, T0, 32);
            store_gpr(e, m.rd, T1); // RdHi
            if m.set_flags {
                e.cmp_reg_64(T0, Reg::SpZr);
                update_nzcv_from_pstate(e, 0xC000_0000);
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
            e.ubfx_32(T5, CPSR, 29, 1); // old C in bit 0
            e.extr_32(dst, T5, src, 1);
        }
    }
}

fn emit_data_proc(e: &mut A64Emitter, op: DataProcImm, pc: u32) {
    let want_carry = op.needs_shifter_carry();
    let const_carry: Option<bool>;
    match op.operand {
        Operand2::Immediate { value, carry } => {
            e.mov_imm32(T1, value);
            const_carry = carry;
        }
        Operand2::Register { rm, shift } => {
            load_gpr(e, T2, rm, pc);
            emit_shift(e, T1, T2, shift, want_carry.then_some(T5));
            const_carry = None;
        }
    }

    // Load Rn unless opcode ignores it (MOV/MVN).
    if !matches!(op.opcode, 0xD | 0xF) {
        load_gpr(e, T0, op.rn, pc);
        if op.align_rn && op.rn == 15 {
            e.mov_imm32(T2, !3u32);
            e.and_reg_32(T0, T0, T2);
        }
    }

    let sets_arith = op.flags == FlagMode::Arithmetic;
    let res = T0;
    match op.opcode {
        0x0 | 0x8 => {
            if op.flags.writes_anything() {
                e.ands_reg_32(res, T0, T1);
            } else {
                e.and_reg_32(res, T0, T1);
            }
        }
        0x1 | 0x9 => {
            e.eor_reg_32(res, T0, T1);
            if op.flags.writes_anything() {
                e.cmp_imm_32(res, 0);
            }
        }
        0x2 | 0xA => {
            if sets_arith {
                e.subs_reg_32(res, T0, T1);
            } else {
                e.sub_reg_32(res, T0, T1);
            }
        }
        0x3 => {
            if sets_arith {
                e.subs_reg_32(res, T1, T0);
            } else {
                e.sub_reg_32(res, T1, T0);
            }
        }
        0x4 | 0xB => {
            if sets_arith {
                e.adds_reg_32(res, T0, T1);
            } else {
                e.add_reg_32(res, T0, T1);
            }
        }
        0x5 => {
            e.msr_nzcv(CPSR);
            if sets_arith {
                e.adcs_reg_32(res, T0, T1);
            } else {
                e.adc_reg_32(res, T0, T1);
            }
        }
        0x6 => {
            e.msr_nzcv(CPSR);
            if sets_arith {
                e.sbcs_reg_32(res, T0, T1);
            } else {
                e.sbc_reg_32(res, T0, T1);
            }
        }
        0x7 => {
            e.msr_nzcv(CPSR);
            if sets_arith {
                e.sbcs_reg_32(res, T1, T0);
            } else {
                e.sbc_reg_32(res, T1, T0);
            }
        }
        0xC => {
            e.orr_reg_32(res, T0, T1);
            if op.flags.writes_anything() {
                e.cmp_imm_32(res, 0);
            }
        }
        0xD => {
            e.mov_rr_32(res, T1);
            if op.flags.writes_anything() {
                e.cmp_imm_32(res, 0);
            }
        }
        0xE => {
            e.bic_reg_32(res, T0, T1);
            if op.flags.writes_anything() {
                e.cmp_imm_32(res, 0);
            }
        }
        0xF => {
            e.mvn_32(res, T1);
            if op.flags.writes_anything() {
                e.cmp_imm_32(res, 0);
            }
        }
        other => unreachable!("unsupported DP opcode {other}"),
    }

    match op.flags {
        FlagMode::None => {}
        FlagMode::Arithmetic => update_nzcv_from_pstate(e, 0xF000_0000),
        FlagMode::NzOnly => update_nzcv_from_pstate(e, 0xC000_0000),
        FlagMode::Logical => {
            update_nzcv_from_pstate(e, 0xC000_0000);
            match const_carry {
                Some(c) => {
                    e.mov_imm32(T3, if c { 1 } else { 0 });
                    e.bfi_32(CPSR, T3, 29, 1);
                }
                None => match op.operand {
                    Operand2::Immediate { .. } => {}
                    Operand2::Register { shift, .. } if shift.carry_bit().is_some() => {
                        e.bfi_32(CPSR, T5, 29, 1);
                    }
                    Operand2::Register { .. } => {}
                },
            }
        }
    }

    if !op.discards_result() {
        if op.rd == 15 {
            store_gpr(e, 15, res);
            store_imm32(e, CTX, CTX_PC_MODIFIED as u32, 1);
        } else {
            store_gpr(e, op.rd, res);
        }
    }
}

// ---------------------------------------------------------------------------
// Memory Transfers (with Inline 4 MiB Main RAM Fastmem!)
// ---------------------------------------------------------------------------

fn emit_addr_offset(e: &mut A64Emitter, off: TransferOffset, dst: Reg) {
    match off {
        TransferOffset::Imm(imm) => e.mov_imm32(dst, imm),
        TransferOffset::Reg { rm, shift } => {
            e.ldr_uoff_32(T2, GPR_BASE, rm * 4);
            emit_shift(e, dst, T2, shift, None);
        }
    }
}

fn emit_transfer(e: &mut A64Emitter, t: SingleTransfer, pc: u32, cfg: EmitCfg) {
    load_gpr(e, T0, t.rn, pc);
    if t.align_base && t.rn == 15 {
        e.mov_imm32(T2, !3u32);
        e.and_reg_32(T0, T0, T2);
    }
    emit_addr_offset(e, t.offset, T1);
    if t.up {
        e.add_reg_32(T2, T0, T1); // post/effective
    } else {
        e.sub_reg_32(T2, T0, T1);
    }
    let eff = if t.pre { T2 } else { T0 };

    if t.writes_base() && t.load {
        store_gpr(e, t.rn, T2);
    }

    // Inline Main RAM fastmem (`0x02xx_xxxx` masked to 4 MiB; stores check code_block_pages).
    let no_fast = e.cbz_64_placeholder(MAIN_RAM);
    e.lsr_imm_32(T3, eff, 24);
    e.cmp_imm_32(T3, 0x02);
    let not_main = e.b_cond_placeholder(Cond::Ne);

    let unaligned_site = if !t.byte {
        e.mov_imm32(T3, 3);
        e.tst_reg_32(eff, T3);
        Some(e.b_cond_placeholder(Cond::Ne))
    } else {
        None
    };

    e.mov_imm32(T3, 0x003F_FFFF);
    e.and_reg_32(T3, eff, T3);

    let code_page_site = if !t.load {
        e.lsr_imm_32(T4, T3, 12);
        e.ldrb_reg(T4, CODE_PAGES, T4);
        Some(e.cbnz_32_placeholder(T4))
    } else {
        None
    };

    if t.load {
        if t.byte {
            e.ldrb_reg(Reg::R0, MAIN_RAM, T3);
        } else {
            e.ldr_reg_32(Reg::R0, MAIN_RAM, T3);
        }
    } else {
        load_gpr(e, Reg::R2, t.rd, pc);
        if t.byte {
            e.strb_reg(Reg::R2, MAIN_RAM, T3);
        } else {
            e.str_reg_32(Reg::R2, MAIN_RAM, T3);
        }
    }
    let fast_done = e.b_placeholder();

    // Slow path: call exact bus thunk.
    e.patch_cb(no_fast);
    e.patch_b_cond(not_main);
    if let Some(s) = unaligned_site {
        e.patch_b_cond(s);
    }
    if let Some(s) = code_page_site {
        e.patch_cb(s);
    }

    if t.load {
        e.mov_rr_32(Reg::R1, eff);
        if t.byte {
            emit_thunk_call(e, cfg.thunk(thunks::Access::ReadByte), false);
        } else {
            emit_thunk_call(e, cfg.thunk(thunks::Access::ReadWord), true);
        }
    } else {
        e.mov_rr_32(Reg::R1, eff);
        load_gpr(e, Reg::R2, t.rd, pc);
        let access = if t.byte {
            thunks::Access::WriteByte
        } else {
            thunks::Access::WriteWord
        };
        emit_thunk_call(e, cfg.thunk(access), true);
    }

    e.patch_b(fast_done);

    if t.load {
        if t.rd == 15 {
            emit_pc_write_load(e, Reg::R0, cfg);
        } else {
            store_gpr(e, t.rd, Reg::R0);
        }
    } else if t.writes_base() {
        // Recompute writeback base after thunk (volatile regs were clobbered).
        load_gpr(e, T0, t.rn, pc);
        emit_addr_offset(e, t.offset, T1);
        if t.up {
            e.add_reg_32(T0, T0, T1);
        } else {
            e.sub_reg_32(T0, T0, T1);
        }
        store_gpr(e, t.rn, T0);
    }
}

fn emit_half(e: &mut A64Emitter, t: HalfTransfer, pc: u32, cfg: EmitCfg) {
    load_gpr(e, T0, t.rn, pc);
    match t.offset {
        HalfOffset::Imm(imm) => e.mov_imm32(T1, imm),
        HalfOffset::Reg(rm) => e.ldr_uoff_32(T1, GPR_BASE, rm * 4),
    }
    if t.up {
        e.add_reg_32(T2, T0, T1);
    } else {
        e.sub_reg_32(T2, T0, T1);
    }
    let eff = if t.pre { T2 } else { T0 };

    if t.writes_base() && t.load {
        store_gpr(e, t.rn, T2);
    }

    // Inline Main RAM fastmem for aligned halfword / byte accesses.
    let no_fast = e.cbz_64_placeholder(MAIN_RAM);
    e.lsr_imm_32(T3, eff, 24);
    e.cmp_imm_32(T3, 0x02);
    let not_main = e.b_cond_placeholder(Cond::Ne);

    let unaligned_site = if t.kind != HalfKind::SignedByte {
        e.mov_imm32(T3, 1);
        e.tst_reg_32(eff, T3);
        Some(e.b_cond_placeholder(Cond::Ne))
    } else {
        None
    };

    e.mov_imm32(T3, 0x003F_FFFF);
    e.and_reg_32(T3, eff, T3);

    let code_page_site = if !t.load {
        e.lsr_imm_32(T4, T3, 12);
        e.ldrb_reg(T4, CODE_PAGES, T4);
        Some(e.cbnz_32_placeholder(T4))
    } else {
        None
    };

    if t.load {
        match t.kind {
            HalfKind::Half => e.ldrh_reg(Reg::R0, MAIN_RAM, T3),
            HalfKind::SignedByte => {
                e.ldrb_reg(Reg::R0, MAIN_RAM, T3);
                e.sxtb_32(Reg::R0, Reg::R0);
            }
            HalfKind::SignedHalf => {
                e.ldrh_reg(Reg::R0, MAIN_RAM, T3);
                e.sxth_32(Reg::R0, Reg::R0);
            }
        }
    } else {
        load_gpr(e, Reg::R2, t.rd, pc);
        e.strh_reg(Reg::R2, MAIN_RAM, T3);
    }
    let fast_done = e.b_placeholder();

    e.patch_cb(no_fast);
    e.patch_b_cond(not_main);
    if let Some(s) = unaligned_site {
        e.patch_b_cond(s);
    }
    if let Some(s) = code_page_site {
        e.patch_cb(s);
    }

    if t.load {
        e.mov_rr_32(Reg::R1, eff);
        match t.kind {
            HalfKind::Half => emit_thunk_call(e, cfg.thunk(thunks::Access::ReadHalfword), false),
            HalfKind::SignedByte => {
                emit_thunk_call(e, cfg.thunk(thunks::Access::ReadByte), false);
                e.sxtb_32(Reg::R0, Reg::R0);
            }
            HalfKind::SignedHalf => {
                // ARM7/ARM9: odd-address LDRSH sign-extends the single byte at `eff`.
                e.mov_imm32(T3, 1);
                e.tst_reg_32(eff, T3);
                let is_odd = e.b_cond_placeholder(Cond::Ne);
                emit_thunk_call(e, cfg.thunk(thunks::Access::ReadHalfword), false);
                e.sxth_32(Reg::R0, Reg::R0);
                let sh_done = e.b_placeholder();
                e.patch_b_cond(is_odd);
                e.mov_rr_32(Reg::R1, eff);
                emit_thunk_call(e, cfg.thunk(thunks::Access::ReadByte), false);
                e.sxtb_32(Reg::R0, Reg::R0);
                e.patch_b(sh_done);
            }
        }
    } else {
        e.mov_rr_32(Reg::R1, eff);
        load_gpr(e, Reg::R2, t.rd, pc);
        emit_thunk_call(e, cfg.thunk(thunks::Access::WriteHalfword), true);
    }

    e.patch_b(fast_done);

    if t.load {
        store_gpr(e, t.rd, Reg::R0);
    } else if t.writes_base() {
        load_gpr(e, T0, t.rn, pc);
        match t.offset {
            HalfOffset::Imm(imm) => e.mov_imm32(T1, imm),
            HalfOffset::Reg(rm) => e.ldr_uoff_32(T1, GPR_BASE, rm * 4),
        }
        if t.up {
            e.add_reg_32(T0, T0, T1);
        } else {
            e.sub_reg_32(T0, T0, T1);
        }
        store_gpr(e, t.rn, T0);
    }
}

fn emit_block_transfer(e: &mut A64Emitter, b: BlockTransfer, pc: u32, cfg: EmitCfg) {
    let count = b.count();
    let span = b.span();
    let start_delta = match (b.up, b.pre) {
        (true, false) => 0i32,
        (true, true) => 4,
        (false, false) => -(span as i32) + 4,
        (false, true) => -(span as i32),
    };
    let wb_delta = if b.up { span as i32 } else { -(span as i32) };

    load_gpr(e, T0, b.rn, pc);
    // Compute word-aligned start address in T1 (matches `GbaCpu::arm_block_transfer`).
    if start_delta >= 0 {
        e.add_imm_32(T1, T0, start_delta as u32);
    } else {
        e.sub_imm_32(T1, T0, (-start_delta) as u32);
    }
    e.mov_imm32(T2, !3u32);
    e.and_reg_32(T1, T1, T2);

    // Inline fastmem for aligned Main RAM block transfers when not storing own base.
    let rn_in_list = (b.list >> b.rn) & 1 != 0;
    let can_fast = b.load || !rn_in_list;
    let mut fast_done_site = None;

    if can_fast && !b.loads_pc() {
        let no_fast = e.cbz_64_placeholder(MAIN_RAM);
        e.lsr_imm_32(T2, T1, 24);
        e.cmp_imm_32(T2, 0x02);
        let not_main = e.b_cond_placeholder(Cond::Ne);
        e.mov_imm32(T2, 3);
        e.tst_reg_32(T1, T2);
        let unaligned = e.b_cond_placeholder(Cond::Ne);

        e.mov_imm32(T2, 0x003F_FFFF);
        e.and_reg_32(T2, T1, T2);
        e.add_imm_32(T3, T2, span);
        e.mov_imm32(T4, 0x0040_0000);
        e.cmp_reg_32(T3, T4);
        let oob = e.b_cond_placeholder(Cond::Hi);

        let code_sites = if !b.load {
            // Check both first and last 4 KiB page (span <= 64 bytes).
            e.lsr_imm_32(T3, T2, 12);
            e.ldrb_reg(T3, CODE_PAGES, T3);
            let s0 = e.cbnz_32_placeholder(T3);
            e.add_imm_32(T3, T2, span - 4);
            e.lsr_imm_32(T3, T3, 12);
            e.ldrb_reg(T3, CODE_PAGES, T3);
            let s1 = e.cbnz_32_placeholder(T3);
            Some((s0, s1))
        } else {
            None
        };

        // Fast transfer directly between Main RAM and guest register file!
        let mut slot = 0u32;
        for r in 0..16u32 {
            if (b.list & (1 << r)) == 0 {
                continue;
            }
            if b.load {
                e.ldr_reg_32(T3, MAIN_RAM, T2);
                store_gpr(e, r, T3);
            } else {
                if r == 15 {
                    e.mov_imm32(T3, pc.wrapping_add(4));
                } else {
                    load_gpr(e, T3, r, pc);
                }
                e.str_reg_32(T3, MAIN_RAM, T2);
            }
            if slot + 1 < count {
                e.add_imm_32(T2, T2, 4);
            }
            slot += 1;
        }
        let done = e.b_placeholder();
        fast_done_site = Some(done);

        e.patch_cb(no_fast);
        e.patch_b_cond(not_main);
        e.patch_b_cond(unaligned);
        e.patch_b_cond(oob);
        if let Some((s0, s1)) = code_sites {
            e.patch_cb(s0);
            e.patch_cb(s1);
        }
    }

    // An STM that stores its own base after the first slot writes the
    // written-back base value, matching `GbaCpu::arm_block_transfer`.
    let stores_written_back_base = !b.load
        && b.writeback
        && (b.list >> b.rn) & 1 != 0
        && (b.list & ((1u16 << b.rn) - 1)) != 0;

    // Slow path via bulk read_words / write_words thunk.
    if !b.load {
        if stores_written_back_base {
            load_gpr(e, T5, b.rn, pc);
            if wb_delta >= 0 {
                e.add_imm_32(T5, T5, wb_delta as u32);
            } else {
                e.sub_imm_32(T5, T5, (-wb_delta) as u32);
            }
        }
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
                load_gpr(e, T2, r, pc);
                e.str_uoff_32(T2, CTX, (CTX_WORDS + (slot * 4) as i32) as u32);
            }
            slot += 1;
        }
    }
    e.mov_rr_32(Reg::R1, T1);
    e.add_imm_64(Reg::R2, CTX, CTX_WORDS as u32);
    e.mov_imm32(Reg::R3, count);
    if b.load {
        emit_thunk_call(e, cfg.thunk(thunks::Access::ReadWords), true);
        let mut slot = 0u32;
        for r in 0..15u32 {
            if (b.list & (1 << r)) == 0 {
                continue;
            }
            e.ldr_uoff_32(T2, CTX, (CTX_WORDS + (slot * 4) as i32) as u32);
            store_gpr(e, r, T2);
            slot += 1;
        }
    } else {
        emit_thunk_call(e, cfg.thunk(thunks::Access::WriteWords), true);
    }

    if let Some(done) = fast_done_site {
        e.patch_b(done);
    }

    if b.writes_base() {
        e.ldr_uoff_32(T0, GPR_BASE, b.rn * 4);
        if wb_delta >= 0 {
            e.add_imm_32(T0, T0, wb_delta as u32);
        } else {
            e.sub_imm_32(T0, T0, (-wb_delta) as u32);
        }
        store_gpr(e, b.rn, T0);
    }

    if b.loads_pc() {
        let pc_slot = count - 1;
        e.ldr_uoff_32(Reg::R0, CTX, (CTX_WORDS + (pc_slot * 4) as i32) as u32);
        emit_pc_write_load(e, Reg::R0, cfg);
    }
}

fn emit_thumb_pop_pc(e: &mut A64Emitter, list: u8, cfg: EmitCfg) {
    let count = list.count_ones() + 1;
    e.ldr_uoff_32(Reg::R1, GPR_BASE, 13 * 4);
    e.add_imm_64(Reg::R2, CTX, CTX_WORDS as u32);
    e.mov_imm32(Reg::R3, count);
    emit_thunk_call(e, cfg.thunk(thunks::Access::ReadWords), true);

    let mut slot = 0u32;
    for r in 0..8u32 {
        if (list & (1 << r)) != 0 {
            e.ldr_uoff_32(T0, CTX, (CTX_WORDS + (slot * 4) as i32) as u32);
            store_gpr(e, r, T0);
            slot += 1;
        }
    }
    e.ldr_uoff_32(T0, GPR_BASE, 13 * 4);
    e.add_imm_32(T0, T0, count * 4);
    store_gpr(e, 13, T0);

    e.ldr_uoff_32(Reg::R0, CTX, (CTX_WORDS + (slot * 4) as i32) as u32);
    emit_pc_write_load(e, Reg::R0, cfg);
}
