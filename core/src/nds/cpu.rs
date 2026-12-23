// core/src/nds/cpu.rs
//
// ARM946E-S (ARMv5TE) and ARM7TDMI (ARMv4T) cores sharing `gba::cpu::GbaCpu` via `CpuBus`.

use crate::cpu_bus::CpuBus;
use crate::gba::cpu::{CpuMode, GbaCpu, SwiMode};
use crate::nds::mmu::NdsMmu;
use crate::snapshot::{Snap, Visitor};

pub const FLAG_I: u32 = 1 << 7;
pub const FLAG_T: u32 = 1 << 5;

#[derive(Clone, Copy, Debug, Default)]
pub struct Cp15Registers {
    pub control: u32,
    pub itcm_control: u32,
    pub dtcm_control: u32,
}

impl Snap for Cp15Registers {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.control.snap(v);
        self.itcm_control.snap(v);
        self.dtcm_control.snap(v);
    }
}

macro_rules! impl_jit_accessors {
    ($($method:ident => $inner:ident($($arg:ident: $arg_ty:ty),*) -> $ret:ty;)*) => {
        $(
            pub fn $method(&self, $($arg: $arg_ty),*) -> Option<$ret> {
                #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
                { self.jit.as_ref().map(|j| j.$inner($($arg),*)) }
                #[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64"))))]
                { $(let _ = $arg;)* None }
            }
        )*
    };
}

macro_rules! impl_jit_setters {
    ($($method:ident => $inner:ident(&mut self, $arg:ident: $arg_ty:ty);)*) => {
        $(
            pub fn $method(&mut self, $arg: $arg_ty) {
                #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
                if let Some(jit) = self.jit.as_mut() {
                    jit.$inner($arg);
                }
                #[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64"))))]
                let _ = $arg;
            }
        )*
    };
}

/// Shared IRQ entry sequence for both NDS cores.
#[inline]
fn enter_irq(cpu: &mut GbaCpu, vector: u32) {
    let regs = &mut cpu.registers;
    let old_cpsr = regs.cpsr;
    let old_mode = regs.get_mode();
    regs.swap_mode(old_mode, CpuMode::Irq);
    regs.spsr = old_cpsr;
    regs.gpr[14] = if (old_cpsr & FLAG_T) != 0 {
        regs.gpr[15]
    } else {
        regs.gpr[15].wrapping_sub(4)
    };
    regs.set_flag(FLAG_T, false);
    regs.set_flag(FLAG_I, true);
    regs.gpr[15] = vector;
    cpu.pc_modified = true;
}

/// Shared bulk-transfer fallback helpers for `Arm9Bus` / `Arm7Bus`.
#[inline]
fn read_words_fallback<B: CpuBus>(bus: &mut B, addr: u32, out: &mut [u32]) {
    for (i, w) in out.iter_mut().enumerate() {
        *w = bus.read_word(addr.wrapping_add(i as u32 * 4));
    }
}

#[inline]
fn write_words_fallback<B: CpuBus>(bus: &mut B, addr: u32, vals: &[u32]) {
    for (i, v) in vals.iter().enumerate() {
        bus.write_word(addr.wrapping_add(i as u32 * 4), *v);
    }
}

/// ARM9 view of NDS memory presented to `GbaCpu`.
pub struct Arm9Bus<'a>(pub &'a mut NdsMmu);

impl CpuBus for Arm9Bus<'_> {
    #[inline(always)]
    fn read_byte(&mut self, addr: u32) -> u8 {
        self.0.read_byte_arm9(addr)
    }
    #[inline(always)]
    fn read_halfword(&mut self, addr: u32) -> u16 {
        self.0.read_halfword_arm9(addr)
    }
    #[inline(always)]
    fn read_word(&mut self, addr: u32) -> u32 {
        match addr {
            0x0410_0000 => self.0.read_ipc_fifo_rx_arm9(),
            0x0410_0010 => self.0.gamecard_read_data(true),
            _ => self.0.read_word_arm9(addr & !3).rotate_right((addr & 3) * 8),
        }
    }
    #[inline(always)]
    fn fetch_word(&mut self, addr: u32) -> u32 {
        self.0.read_word_arm9(addr)
    }
    #[inline(always)]
    fn fetch_halfword(&mut self, addr: u32) -> u16 {
        self.0.read_halfword_arm9(addr)
    }
    fn read_words(&mut self, addr: u32, out: &mut [u32]) {
        if let Some(src) = self.0.contiguous_arm9(addr, out.len() as u32 * 4) {
            for (w, b) in out.iter_mut().zip(src.chunks_exact(4)) {
                *w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            return;
        }
        read_words_fallback(self, addr, out);
    }
    fn write_words(&mut self, addr: u32, vals: &[u32]) {
        if let Some(dst) = self.0.contiguous_arm9_mut(addr, vals.len() as u32 * 4) {
            for (d, v) in dst.chunks_exact_mut(4).zip(vals) {
                d.copy_from_slice(&v.to_le_bytes());
            }
            return;
        }
        write_words_fallback(self, addr, vals);
    }
    #[inline(always)]
    fn write_byte(&mut self, addr: u32, val: u8) {
        self.0.write_byte_arm9(addr, val);
    }
    #[inline(always)]
    fn write_halfword(&mut self, addr: u32, val: u16) {
        self.0.write_halfword_arm9(addr, val);
    }
    #[inline(always)]
    fn write_word(&mut self, addr: u32, val: u32) {
        if addr == 0x0400_0188 {
            self.0.write_ipc_fifo_tx_arm9(val);
            return;
        }
        self.0.write_word_arm9(addr & !3, val);
    }
}

/// ARM7 view of NDS memory presented to `GbaCpu`.
pub struct Arm7Bus<'a>(pub &'a mut NdsMmu);

impl CpuBus for Arm7Bus<'_> {
    #[inline(always)]
    fn read_byte(&mut self, addr: u32) -> u8 {
        self.0.read_byte_arm7(addr)
    }
    #[inline(always)]
    fn read_halfword(&mut self, addr: u32) -> u16 {
        self.0.read_halfword_arm7(addr)
    }
    #[inline(always)]
    fn read_word(&mut self, addr: u32) -> u32 {
        match addr {
            0x0410_0000 => self.0.read_ipc_fifo_rx_arm7(),
            0x0410_0010 => self.0.gamecard_read_data(false),
            _ => self.0.read_word_arm7(addr & !3).rotate_right((addr & 3) * 8),
        }
    }
    #[inline(always)]
    fn fetch_word(&mut self, addr: u32) -> u32 {
        self.0.read_word_arm7(addr)
    }
    #[inline(always)]
    fn fetch_halfword(&mut self, addr: u32) -> u16 {
        self.0.read_halfword_arm7(addr)
    }
    fn read_words(&mut self, addr: u32, out: &mut [u32]) {
        if let Some(src) = self.0.contiguous_arm7(addr, out.len() as u32 * 4) {
            for (w, b) in out.iter_mut().zip(src.chunks_exact(4)) {
                *w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            return;
        }
        read_words_fallback(self, addr, out);
    }
    fn write_words(&mut self, addr: u32, vals: &[u32]) {
        if let Some(dst) = self.0.contiguous_arm7_mut(addr, vals.len() as u32 * 4) {
            for (d, v) in dst.chunks_exact_mut(4).zip(vals) {
                d.copy_from_slice(&v.to_le_bytes());
            }
            return;
        }
        write_words_fallback(self, addr, vals);
    }
    #[inline(always)]
    fn write_byte(&mut self, addr: u32, val: u8) {
        self.0.write_byte_arm7(addr, val);
    }
    #[inline(always)]
    fn write_halfword(&mut self, addr: u32, val: u16) {
        self.0.write_halfword_arm7(addr, val);
    }
    #[inline(always)]
    fn write_word(&mut self, addr: u32, val: u32) {
        if addr == 0x0400_0188 {
            self.0.write_ipc_fifo_tx_arm7(val);
            return;
        }
        self.0.write_word_arm7(addr & !3, val);
    }
}

pub struct Arm9Cpu {
    pub cpu: GbaCpu,
    pub cp15: Cp15Registers,
    #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
    pub(crate) jit: Option<Box<crate::jit::runner::Arm9Jit>>,
}

impl Default for Arm9Cpu {
    fn default() -> Self {
        Self::new()
    }
}

/// Detect a pure 3-instruction ARM busy-wait loop polling `DISPSTAT`/`VCOUNT`/`IF`/`IPCSYNC`.
/// When the backward `BEQ`/`BNE` just fired, the polled IO register cannot change
/// until peripherals tick after `run()`, so collapsing to `budget` is exact.
#[inline]
fn try_collapse_io_poll(
    gba: &GbaCpu,
    target_pc: u32,
    read_word: impl Fn(u32) -> u32,
) -> bool {
    if gba.registers.get_flag(FLAG_T) {
        return false;
    }
    let w0 = read_word(target_pc);
    let w1 = read_word(target_pc.wrapping_add(4));
    let w2 = read_word(target_pc.wrapping_add(8));
    // w2: BEQ/BNE back to target_pc (imm24 = -4 words from target_pc + 16).
    let cond2 = w2 >> 28;
    if (cond2 != 0 && cond2 != 1) || ((w2 >> 24) & 0xF) != 0xA || (w2 & 0x00FF_FFFF) != 0x00FF_FFFC {
        return false;
    }
    // w0: unconditional LDRH rd,[rn,#imm8] or LDR rd,[rn,#imm12], no writeback, rd != rn.
    let (rn, rd, addr) = if (w0 & 0xFFF0_00F0) == 0xE1D0_00B0 {
        let rn = ((w0 >> 16) & 0xF) as usize;
        let rd = ((w0 >> 12) & 0xF) as usize;
        let imm = ((w0 >> 4) & 0xF0) | (w0 & 0xF);
        (rn, rd, gba.registers.gpr[rn].wrapping_add(imm))
    } else if (w0 & 0xFFF0_0000) == 0xE590_0000 {
        let rn = ((w0 >> 16) & 0xF) as usize;
        let rd = ((w0 >> 12) & 0xF) as usize;
        let imm = w0 & 0xFFF;
        (rn, rd, gba.registers.gpr[rn].wrapping_add(imm))
    } else {
        return false;
    };
    if rn == 15 || rd == 15 || rd == rn {
        return false;
    }
    // Only side-effect-free volatile status registers that update strictly between slices.
    if !matches!(addr, 0x0400_0004 | 0x0400_0006 | 0x0400_0180 | 0x0400_0214) {
        return false;
    }
    // w1: unconditional CMP rd,#imm or TST rd,#imm.
    let op1 = w1 & 0xFFF0_F000;
    if op1 != 0xE350_0000 && op1 != 0xE310_0000 {
        return false;
    }
    ((w1 >> 16) & 0xF) as usize == rd
}

impl Arm9Cpu {
    pub fn new() -> Self {
        let mut cpu = GbaCpu::new();
        cpu.swi_mode = SwiMode::Nds;
        cpu.armv5 = true;
        #[allow(unused_mut)]
        let mut me = Self {
            cpu,
            cp15: Cp15Registers::default(),
            #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
            jit: None,
        };
        #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
        if crate::jit::runner::env_flag("EMU_ARM9_JIT", true) {
            me.set_jit_enabled(true);
        }
        me
    }

    pub fn set_jit_enabled(&mut self, on: bool) {
        #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
        {
            self.jit = if on { Some(Box::new(crate::jit::runner::Arm9Jit::new())) } else { None };
        }
        #[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64"))))]
        let _ = on;
    }

    impl_jit_accessors! {
        jit_stats => stats() -> crate::jit::runner::JitStats;
        jit_link_stats => link_stats() -> (u64, u64);
        jit_chain_end_counts => chain_end_counts() -> [u64; 5];
        jit_dispatch_stats => dispatch_stats() -> u64;
        jit_link_refusal_counts => link_refusal_counts() -> [u64; 4];
        jit_refused_target_top => refused_target_top(n: usize) -> Vec<(u32, u64, bool, bool, u32, Option<u32>)>;
        jit_stop_counts => stop_counts() -> [u64; 10];
        jit_hot_filter_stats => hot_filter_stats() -> (u64, usize);
        jit_exit_counts => exit_counts() -> [u64; 14];
        jit_empty_exit_counts => empty_exit_counts() -> [u64; 14];
        jit_chain_stats => chain_stats() -> (u64, u64);
        jit_chain_loss_counts => chain_loss_counts() -> [u64; 12];
        jit_entry_exit_counts => entry_exit_counts() -> [u64; 14];
    }

    impl_jit_setters! {
        set_jit_dispatch_enabled => set_dispatch_enabled(&mut self, on: bool);
        set_jit_link_enabled => set_link_enabled(&mut self, on: bool);
        set_jit_diagnostics => set_diagnostics(&mut self, on: bool);
    }

    pub fn reset(&mut self, mmu: &mut NdsMmu) {
        self.cpu.reset();
        self.cpu.swi_mode = SwiMode::Nds;
        self.cpu.armv5 = true;
        self.cp15 = Cp15Registers::default();
        mmu.set_cp15(self.cp15);
    }

    pub fn flush_pipeline(&mut self, mmu: &mut NdsMmu) {
        let mut bus = Arm9Bus(mmu);
        self.cpu.flush_pipeline(&mut bus);
    }

    pub fn step(&mut self, mmu: &mut NdsMmu) -> u32 {
        if self.cpu.halted {
            if (mmu.arm9_ie & mmu.arm9_if) != 0 {
                self.cpu.halted = false;
            }
            #[cfg(test)]
            { mmu.arm9_halt_cycles = mmu.arm9_halt_cycles.wrapping_add(1); }
            return 1;
        }
        if self.cpu.pc_modified {
            self.flush_pipeline(mmu);
        }
        if (mmu.arm9_ime & 1) != 0
            && !self.cpu.registers.get_flag(FLAG_I)
            && (mmu.arm9_ie & mmu.arm9_if) != 0
        {
            let vector = if (self.cp15.control & (1 << 13)) != 0 { 0xFFFF_0018 } else { 0x0000_0018 };
            enter_irq(&mut self.cpu, vector);
            return 4;
        }

        let is_thumb = self.cpu.registers.get_flag(FLAG_T);
        let instr_size = if is_thumb { 2 } else { 4 };
        let inst = self.cpu.pipeline[0];
        self.cpu.pipeline[0] = self.cpu.pipeline[1];

        let fetch_pc = self.cpu.registers.gpr[15];
        mmu.arm9_exec_pc = fetch_pc.wrapping_sub(2 * instr_size);
        mmu.arm9_exec_lr = self.cpu.registers.gpr[14];
        {
            let mut bus = Arm9Bus(mmu);
            self.cpu.pipeline[1] = if is_thumb {
                bus.fetch_halfword(fetch_pc & !1) as u32
            } else {
                bus.fetch_word(fetch_pc & !3)
            };
        }

        if !is_thumb && Self::is_cp15_transfer(inst) {
            self.execute_cp15(mmu, inst);
            self.cpu.registers.gpr[15] = self.cpu.registers.gpr[15].wrapping_add(instr_size);
            return 1;
        }

        let cycles = {
            let mut bus = Arm9Bus(mmu);
            if is_thumb {
                self.cpu.execute_thumb(inst as u16, &mut bus)
            } else {
                self.cpu.execute_arm(inst, &mut bus)
            }
        };
        if !self.cpu.pc_modified {
            self.cpu.registers.gpr[15] = self.cpu.registers.gpr[15].wrapping_add(instr_size);
        }
        cycles
    }

    pub fn run(&mut self, mmu: &mut NdsMmu, budget: u32) -> u32 {
        let mut used = 0;
        while used < budget {
            let was_halted = self.cpu.halted;
            #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
            let jit_active = self.jit.is_some();
            #[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64"))))]
            let jit_active = false;
            if jit_active {
                #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
                { used += crate::jit::runner::step_or_block::<crate::jit::runner::Arm9Core>(self, mmu, budget - used); }
            } else {
                let before_pc = self.cpu.registers.gpr[15];
                used += self.step(mmu);
                if self.cpu.pc_modified
                    && !self.cpu.halted
                    && used < budget
                    && before_pc.wrapping_sub(self.cpu.registers.gpr[15]) == 16
                    && !((mmu.arm9_ime & 1) != 0
                        && !self.cpu.registers.get_flag(FLAG_I)
                        && (mmu.arm9_ie & mmu.arm9_if) != 0)
                    && try_collapse_io_poll(&self.cpu, self.cpu.registers.gpr[15], |a| mmu.read_word_arm9(a))
                {
                    return budget;
                }
            }
            if was_halted && self.cpu.halted {
                #[cfg(test)]
                { mmu.arm9_halt_cycles = mmu.arm9_halt_cycles.wrapping_add(u64::from(budget.saturating_sub(used))); }
                return budget;
            }
            if mmu.ipc_yield {
                mmu.ipc_yield = false;
                break;
            }
        }
        used
    }

    #[inline(always)]
    fn is_cp15_transfer(inst: u32) -> bool {
        ((inst >> 24) & 0xF) == 0xE && ((inst >> 8) & 0xF) == 0xF && (inst & 0x10) != 0
    }

    fn execute_cp15(&mut self, mmu: &mut NdsMmu, inst: u32) {
        let mcr = ((inst >> 20) & 1) == 0;
        let crn = ((inst >> 16) & 0xF) as u8;
        let rd = ((inst >> 12) & 0xF) as usize;
        let crm = (inst & 0xF) as u8;
        let opcode_2 = ((inst >> 5) & 0x7) as u8;
        if rd < 15 {
            let mut val = self.cpu.registers.gpr[rd];
            self.execute_cp15_transfer(mmu, mcr, crn, crm, opcode_2, &mut val);
            if !mcr {
                self.cpu.registers.gpr[rd] = val;
            }
        }
    }

    pub fn execute_cp15_transfer(
        &mut self,
        mmu: &mut NdsMmu,
        mcr: bool,
        crn: u8,
        crm: u8,
        opcode_2: u8,
        rd_val: &mut u32,
    ) {
        match (crn, crm, opcode_2) {
            (1, 0, 0) => {
                if mcr {
                    self.cp15.control = *rd_val;
                    mmu.set_cp15(self.cp15);
                } else {
                    *rd_val = self.cp15.control;
                }
            }
            (9, 1, 0) => {
                if mcr {
                    self.cp15.dtcm_control = *rd_val;
                    mmu.set_cp15(self.cp15);
                    mmu.update_arm9_irq_handler_ptr();
                } else {
                    *rd_val = self.cp15.dtcm_control;
                }
            }
            (9, 1, 1) => {
                if mcr {
                    self.cp15.itcm_control = *rd_val;
                    mmu.set_cp15(self.cp15);
                } else {
                    *rd_val = self.cp15.itcm_control;
                }
            }
            (7, 0, 4) if mcr => self.cpu.halted = true,
            _ => {}
        }
    }
}

pub struct Arm7Cpu {
    pub cpu: GbaCpu,
    #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
    pub(crate) jit: Option<Box<crate::jit::runner::Arm7Jit>>,
}

impl Default for Arm7Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Arm7Cpu {
    pub fn new() -> Self {
        let mut cpu = GbaCpu::new();
        cpu.swi_mode = SwiMode::Nds;
        #[allow(unused_mut)]
        let mut me = Self {
            cpu,
            #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
            jit: None,
        };
        #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
        if crate::jit::runner::env_flag("EMU_ARM7_JIT", true) {
            me.set_jit_enabled(true);
        }
        me
    }

    pub fn set_jit_enabled(&mut self, on: bool) {
        #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
        {
            self.jit = if on { Some(Box::new(crate::jit::runner::Arm7Jit::new())) } else { None };
        }
        #[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64"))))]
        let _ = on;
    }

    impl_jit_accessors! {
        jit_stats => stats() -> crate::jit::runner::JitStats;
        jit_stop_counts => stop_counts() -> [u64; 10];
        jit_entry_exit_counts => entry_exit_counts() -> [u64; 14];
        jit_link_stats => link_stats() -> (u64, u64);
        jit_dispatch_stats => dispatch_stats() -> u64;
        jit_chain_end_counts => chain_end_counts() -> [u64; 5];
        jit_declined_top => declined_top(n: usize) -> Vec<(u32, u64, u32)>;
    }

    impl_jit_setters! {
        set_jit_diagnostics => set_diagnostics(&mut self, on: bool);
    }

    pub fn jit_revalidations(&self) -> Option<u64> {
        #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
        { self.jit.as_ref().map(|j| j.revalidations) }
        #[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64"))))]
        { None }
    }

    pub fn reset(&mut self) {
        self.cpu.reset();
        self.cpu.swi_mode = SwiMode::Nds;
    }

    pub fn flush_pipeline(&mut self, mmu: &mut NdsMmu) {
        let mut bus = Arm7Bus(mmu);
        self.cpu.flush_pipeline(&mut bus);
    }

    pub fn step(&mut self, mmu: &mut NdsMmu) -> u32 {
        if self.cpu.halted {
            if (mmu.arm7_ie & mmu.arm7_if) != 0 {
                self.cpu.halted = false;
            }
            return 1;
        }
        if self.cpu.pc_modified {
            self.flush_pipeline(mmu);
        }
        if (mmu.arm7_ime & 1) != 0
            && !self.cpu.registers.get_flag(FLAG_I)
            && (mmu.arm7_ie & mmu.arm7_if) != 0
        {
            enter_irq(&mut self.cpu, 0x0000_0018);
            return 4;
        }

        let is_thumb = self.cpu.registers.get_flag(FLAG_T);
        let instr_size = if is_thumb { 2 } else { 4 };
        let inst = self.cpu.pipeline[0];
        self.cpu.pipeline[0] = self.cpu.pipeline[1];

        let fetch_pc = self.cpu.registers.gpr[15];
        let cycles = {
            let mut bus = Arm7Bus(mmu);
            self.cpu.pipeline[1] = if is_thumb {
                bus.fetch_halfword(fetch_pc & !1) as u32
            } else {
                bus.fetch_word(fetch_pc & !3)
            };
            if is_thumb {
                self.cpu.execute_thumb(inst as u16, &mut bus)
            } else {
                self.cpu.execute_arm(inst, &mut bus)
            }
        };
        if !self.cpu.pc_modified {
            self.cpu.registers.gpr[15] = self.cpu.registers.gpr[15].wrapping_add(instr_size);
        }
        cycles
    }

    pub fn run(&mut self, mmu: &mut NdsMmu, budget: u32) -> u32 {
        let mut used = 0;
        while used < budget {
            let was_halted = self.cpu.halted;
            #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
            let jit_active = self.jit.is_some();
            #[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64"))))]
            let jit_active = false;
            if jit_active {
                #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
                { used += crate::jit::runner::step_or_block::<crate::jit::runner::Arm7Core>(self, mmu, budget - used); }
            } else {
                let before_pc = self.cpu.registers.gpr[15];
                used += self.step(mmu);
                if self.cpu.pc_modified
                    && !self.cpu.halted
                    && used < budget
                    && before_pc.wrapping_sub(self.cpu.registers.gpr[15]) == 16
                    && !((mmu.arm7_ime & 1) != 0
                        && !self.cpu.registers.get_flag(FLAG_I)
                        && (mmu.arm7_ie & mmu.arm7_if) != 0)
                    && try_collapse_io_poll(&self.cpu, self.cpu.registers.gpr[15], |a| mmu.read_word_arm7(a))
                {
                    return budget;
                }
            }
            if was_halted && self.cpu.halted {
                return budget;
            }
            if mmu.ipc_yield {
                mmu.ipc_yield = false;
                break;
            }
        }
        used
    }
}

impl Snap for Arm9Cpu {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.cpu.snap(v);
        self.cp15.snap(v);
        #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
        if v.loading() {
            if let Some(jit) = self.jit.as_mut() {
                jit.clear();
            }
        }
    }
}

impl Snap for Arm7Cpu {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.cpu.snap(v);
        #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
        if v.loading() {
            if let Some(jit) = self.jit.as_mut() {
                jit.clear();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boot_arm9(instrs: &[u32]) -> (Arm9Cpu, NdsMmu) {
        let mut mmu = NdsMmu::new();
        for (i, &w) in instrs.iter().enumerate() {
            mmu.write_word_arm9(0x0200_0000 + (i as u32) * 4, w);
        }
        let mut cpu = Arm9Cpu::new();
        cpu.cpu.registers.cpsr = 0x1F;
        cpu.cpu.registers.gpr[15] = 0x0200_0000;
        cpu.flush_pipeline(&mut mmu);
        (cpu, mmu)
    }

    #[test]
    fn run_matches_step_and_collapses_halt() {
        const PROG: [u32; 5] = [0xE3A0_0000, 0xE3A0_1402, 0xE280_0001, 0xE581_0040, 0xEAFF_FFFC];
        let (mut a, mut ma) = boot_arm9(&PROG);
        let (mut b, mut mb) = boot_arm9(&PROG);
        let used_run = a.run(&mut ma, 200);
        let mut used_step = 0;
        while used_step < 200 {
            used_step += b.step(&mut mb);
        }
        assert_eq!(used_run, used_step);
        assert_eq!(a.cpu.registers.gpr, b.cpu.registers.gpr);
        assert_eq!(ma.read_word_arm9(0x0200_0040), mb.read_word_arm9(0x0200_0040));

        let (mut cpu, mut mmu) = boot_arm9(&[0xE3A0_0042]);
        cpu.cpu.halted = true;
        mmu.arm9_halt_cycles = 0;
        assert_eq!(cpu.run(&mut mmu, 64), 64);
        assert_eq!(mmu.arm9_halt_cycles, 64);

        mmu.arm9_ie = 1;
        mmu.arm9_if = 1;
        cpu.run(&mut mmu, 64);
        assert!(!cpu.cpu.halted);
        assert_eq!(cpu.cpu.registers.gpr[0], 0x42);
    }

    #[test]
    fn arm9_armv5_and_arm7_armv4_divergence() {
        let (mut cpu, mut mmu) = boot_arm9(&[0xE3A0_0801, 0xE16F_1F10, 0xE3A0_2000, 0xE16F_3F12]);
        for _ in 0..4 { cpu.step(&mut mmu); }
        assert_eq!((cpu.cpu.registers.gpr[1], cpu.cpu.registers.gpr[3]), (15, 32));

        let mut mmu = NdsMmu::new();
        mmu.write_word_arm9(0x0200_0000, 0xFA00_0000);
        mmu.write_halfword_arm9(0x0200_0008, 0x2055);
        let mut cpu = Arm9Cpu::new();
        cpu.cpu.registers.cpsr = 0x1F;
        cpu.cpu.registers.gpr[15] = 0x0200_0000;
        cpu.flush_pipeline(&mut mmu);
        cpu.step(&mut mmu);
        cpu.step(&mut mmu);
        assert!(cpu.cpu.registers.get_flag(FLAG_T));
        assert_eq!(cpu.cpu.registers.gpr[0], 0x55);

        let mut mmu = NdsMmu::new();
        mmu.write_word_arm9(0x0200_0000, 0xE8BD_8000);
        mmu.write_halfword_arm9(0x0200_0008, 0x2055);
        mmu.write_word_arm9(0x0200_1000, 0x0200_0009);
        let mut cpu = Arm9Cpu::new();
        cpu.cpu.registers.cpsr = 0x1F;
        cpu.cpu.registers.gpr[13] = 0x0200_1000;
        cpu.cpu.registers.gpr[15] = 0x0200_0000;
        cpu.flush_pipeline(&mut mmu);
        cpu.step(&mut mmu);
        assert!(cpu.cpu.registers.get_flag(FLAG_T));

        let mut mmu = NdsMmu::new();
        mmu.write_word_arm7(0x0380_0000, 0xE8BD_8000);
        mmu.write_word_arm7(0x0380_1000, 0x0380_0009);
        let mut cpu7 = Arm7Cpu::new();
        cpu7.cpu.registers.cpsr = 0x1F;
        cpu7.cpu.registers.gpr[13] = 0x0380_1000;
        cpu7.cpu.registers.gpr[15] = 0x0380_0000;
        cpu7.flush_pipeline(&mut mmu);
        cpu7.step(&mut mmu);
        assert!(!cpu7.cpu.registers.get_flag(FLAG_T));

        let mut mmu = NdsMmu::new();
        mmu.write_word_arm7(0x0380_0000, 0xE3A0_0801);
        mmu.write_word_arm7(0x0380_0004, 0xE16F_1F10);
        let mut cpu7 = Arm7Cpu::new();
        cpu7.cpu.registers.cpsr = 0x1F;
        cpu7.cpu.registers.gpr[15] = 0x0380_0000;
        cpu7.flush_pipeline(&mut mmu);
        cpu7.step(&mut mmu);
        cpu7.step(&mut mmu);
        assert_ne!(cpu7.cpu.registers.gpr[1], 15);
    }

    #[test]
    fn arm9_ldrd_strd_blx_reg_wfi_and_swi() {
        let mut mmu = NdsMmu::new();
        mmu.write_word_arm9(0x0200_0000, 0xE1C0_40D0);
        mmu.write_word_arm9(0x0200_0004, 0xE1C1_40F0);
        mmu.write_word_arm9(0x0200_0100, 0x1111_1111);
        mmu.write_word_arm9(0x0200_0104, 0x2222_2222);
        let mut cpu = Arm9Cpu::new();
        cpu.cpu.registers.cpsr = 0x1F;
        cpu.cpu.registers.gpr[0] = 0x0200_0100;
        cpu.cpu.registers.gpr[1] = 0x0200_0200;
        cpu.cpu.registers.gpr[15] = 0x0200_0000;
        cpu.flush_pipeline(&mut mmu);
        cpu.step(&mut mmu);
        cpu.step(&mut mmu);
        assert_eq!((mmu.read_word_arm9(0x0200_0200), mmu.read_word_arm9(0x0200_0204)), (0x1111_1111, 0x2222_2222));

        let (mut cpu, mut mmu) = boot_arm9(&[0xEE07_0F90, 0xE3A0_1042]);
        cpu.step(&mut mmu);
        assert!(cpu.cpu.halted);
        mmu.arm9_ie = 1 << 18;
        mmu.arm9_if = 1 << 18;
        cpu.step(&mut mmu);
        cpu.step(&mut mmu);
        assert_eq!(cpu.cpu.registers.gpr[1], 0x42);

        let (mut cpu, mut mmu) = boot_arm9(&[0xEF0E_0000]);
        for (i, b) in [0x05u8, 0x00, 0x01, 0xFF].iter().enumerate() {
            mmu.write_byte_arm9(0x0200_4000 + i as u32, *b);
        }
        cpu.cpu.registers.gpr[0] = 0xFFFF;
        cpu.cpu.registers.gpr[1] = 0x0200_4000;
        cpu.cpu.registers.gpr[2] = 4;
        cpu.step(&mut mmu);
        assert_eq!(cpu.cpu.registers.gpr[0], u32::from(crate::nds::hle::crc16(&[0x05, 0x00, 0x01, 0xFF])));

        let (mut cpu, mut mmu) = boot_arm9(&[0xEF09_0000]);
        cpu.cpu.registers.gpr[0] = (-100i32) as u32;
        cpu.cpu.registers.gpr[1] = 7;
        cpu.step(&mut mmu);
        assert_eq!((cpu.cpu.registers.gpr[0] as i32, cpu.cpu.registers.gpr[1] as i32, cpu.cpu.registers.gpr[3]), (-14, -2, 14));
    }

    #[test]
    fn arm9_thumb_blx_reg_links_and_arm7_does_not() {
        let mut mmu = NdsMmu::new();
        mmu.write_halfword_arm9(0x0200_0000, 0x4790);
        mmu.write_halfword_arm9(0x0200_0100, 0x2055);
        let mut cpu = Arm9Cpu::new();
        cpu.cpu.registers.cpsr = 0x3F;
        cpu.cpu.registers.gpr[2] = 0x0200_0101;
        cpu.cpu.registers.gpr[15] = 0x0200_0000;
        cpu.flush_pipeline(&mut mmu);
        cpu.step(&mut mmu);
        assert_eq!(cpu.cpu.registers.gpr[14], 0x0200_0003);

        mmu.write_halfword_arm7(0x0380_0000, 0x4790);
        let mut cpu7 = Arm7Cpu::new();
        cpu7.cpu.registers.cpsr = 0x3F;
        cpu7.cpu.registers.gpr[2] = 0x0380_0101;
        cpu7.cpu.registers.gpr[14] = 0xDEAD_BEEF;
        cpu7.cpu.registers.gpr[15] = 0x0380_0000;
        cpu7.flush_pipeline(&mut mmu);
        cpu7.step(&mut mmu);
        assert_eq!(cpu7.cpu.registers.gpr[14], 0xDEAD_BEEF);
    }

    #[test]
    fn io_poll_loop_collapses_only_pure_status_waits() {
        // LDRH r0, [r1, #6]; CMP r0, #192; BNE -4; WFI
        let (mut cpu, mut mmu) = boot_arm9(&[0xE1D1_00B6, 0xE350_00C0, 0x1AFF_FFFC, 0xEE07_0F90]);
        cpu.set_jit_enabled(false);
        cpu.cpu.registers.gpr[1] = 0x0400_0000;
        mmu.set_vcount(10);
        assert_eq!(cpu.run(&mut mmu, 512), 512);
        assert_eq!(cpu.cpu.registers.gpr[0], 10);
        assert!(!cpu.cpu.halted);

        // Once VCOUNT hits 192, the loop exits immediately into WFI.
        mmu.set_vcount(192);
        let _ = cpu.run(&mut mmu, 512);
        assert!(cpu.cpu.halted, "loop must exit into WFI once VCOUNT == 192");
        assert_eq!(cpu.cpu.registers.gpr[0], 192);

        // Non-status memory read must NOT collapse.
        assert!(!try_collapse_io_poll(&cpu.cpu, 0x0200_0000, |a| match a {
            0x0200_0000 => 0xE592_0000, // LDR r0, [r2] (not IO)
            0x0200_0004 => 0xE350_0000,
            _ => 0x1AFF_FFFC,
        }));
    }
}
