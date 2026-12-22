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
    //! Minimal stub type for hosts without the Win64 x86-64 recompiler.

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct JitStats {
        pub compiled_instrs: u64,
        pub cache_hits: u64,
        pub compilations: u64,
        pub declined: u64,
    }
}
