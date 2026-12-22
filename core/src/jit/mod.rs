//! Block recompiler (JIT) for the NDS ARM9 and ARM7.
//!
//! Generated code targets Windows x86-64 and the Win64 ABI. On all other hosts
//! (macOS ARM64, Linux, Windows ARM64), only a zero-cost interpreter stub is
//! compiled — zero executable-memory code, zero dead tables, and zero
//! per-instruction JIT checks.

#[cfg(all(windows, target_arch = "x86_64"))]
pub mod block;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod compile;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod exec_mem;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod runner;
#[cfg(all(windows, target_arch = "x86_64"))]
pub mod x64;

#[cfg(all(test, windows, target_arch = "x86_64"))]
pub mod difftest;

#[cfg(not(all(windows, target_arch = "x86_64")))]
pub mod runner {
    //! Zero-cost stub for hosts without the Win64 x86-64 recompiler.
    use std::marker::PhantomData;

    use crate::nds::cpu::{Arm7Cpu, Arm9Cpu};
    use crate::nds::mmu::NdsMmu;

    pub trait JitCore: 'static + Sized {
        type Cpu;
        fn step(cpu: &mut Self::Cpu, mmu: &mut NdsMmu) -> u32;
    }

    pub struct Arm9Core;
    impl JitCore for Arm9Core {
        type Cpu = Arm9Cpu;
        #[inline(always)]
        fn step(cpu: &mut Arm9Cpu, mmu: &mut NdsMmu) -> u32 {
            cpu.step(mmu)
        }
    }

    pub struct Arm7Core;
    impl JitCore for Arm7Core {
        type Cpu = Arm7Cpu;
        #[inline(always)]
        fn step(cpu: &mut Arm7Cpu, mmu: &mut NdsMmu) -> u32 {
            cpu.step(mmu)
        }
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct JitStats {
        pub compiled_instrs: u64,
        pub cache_hits: u64,
        pub compilations: u64,
        pub declined: u64,
    }

    pub struct Jit<C: JitCore> {
        _core: PhantomData<C>,
        pub revalidations: u64,
    }
    pub type Arm9Jit = Jit<Arm9Core>;
    pub type Arm7Jit = Jit<Arm7Core>;

    impl<C: JitCore> Default for Jit<C> {
        fn default() -> Self {
            Self::new()
        }
    }

    impl<C: JitCore> Jit<C> {
        #[inline(always)]
        pub fn new() -> Self {
            Self { _core: PhantomData, revalidations: 0 }
        }
        #[inline(always)]
        pub fn clear(&mut self) {}
        #[inline(always)]
        pub fn stats(&self) -> JitStats {
            JitStats::default()
        }
        #[inline(always)]
        pub fn link_stats(&self) -> (u64, u64) {
            (0, 0)
        }
        #[inline(always)]
        pub fn chain_end_counts(&self) -> [u64; 5] {
            [0; 5]
        }
        #[inline(always)]
        pub fn dispatch_stats(&self) -> u64 {
            0
        }
        #[inline(always)]
        pub fn link_refusal_counts(&self) -> [u64; 4] {
            [0; 4]
        }
        #[inline(always)]
        pub fn refused_target_top(&self, _n: usize) -> Vec<(u32, u64, bool, bool, u32, Option<u32>)> {
            Vec::new()
        }
        #[inline(always)]
        pub fn set_dispatch_enabled(&mut self, _on: bool) {}
        #[inline(always)]
        pub fn set_link_enabled(&mut self, _on: bool) {}
        #[inline(always)]
        pub fn set_diagnostics(&mut self, _on: bool) {}
        #[inline(always)]
        pub fn stop_counts(&self) -> [u64; 10] {
            [0; 10]
        }
        #[inline(always)]
        pub fn hot_filter_stats(&self) -> (u64, usize) {
            (0, 0)
        }
        #[inline(always)]
        pub fn exit_counts(&self) -> [u64; 14] {
            [0; 14]
        }
        #[inline(always)]
        pub fn empty_exit_counts(&self) -> [u64; 14] {
            [0; 14]
        }
        #[inline(always)]
        pub fn entry_exit_counts(&self) -> [u64; 14] {
            [0; 14]
        }
        #[inline(always)]
        pub fn chain_stats(&self) -> (u64, u64) {
            (0, 0)
        }
        #[inline(always)]
        pub fn chain_loss_counts(&self) -> [u64; 12] {
            [0; 12]
        }
        #[inline(always)]
        pub fn declined_top(&self, _n: usize) -> Vec<(u32, u64, u32)> {
            Vec::new()
        }
    }

    #[inline(always)]
    pub fn env_flag(_name: &str, _default: bool) -> bool {
        false
    }

    #[inline(always)]
    pub fn step_or_block<C: JitCore>(cpu: &mut C::Cpu, mmu: &mut NdsMmu, _budget: u32) -> u32 {
        C::step(cpu, mmu)
    }
}
