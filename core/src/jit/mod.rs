//! Block recompiler (JIT) for the NDS ARM9 and ARM7.
//!
//! Generated code targets Windows x86-64 (Win64 ABI) and macOS ARM64
//! (AAPCS64 with `MAP_JIT` + per-thread W^X). On all other hosts, only a
//! zero-cost interpreter stub is compiled — zero executable-memory code,
//! zero dead tables, and zero per-instruction JIT checks.

#[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
pub mod block;
#[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
pub mod compile;
#[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
pub mod exec_mem;
#[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64")))]
pub mod runner;

#[cfg(all(windows, target_arch = "x86_64"))]
pub mod x64;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod a64;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod compile_a64;

#[cfg(all(
    test,
    any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64"))
))]
pub mod difftest;

#[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64"))))]
pub mod runner {
    //! Minimal stub type for hosts without a native recompiler backend.

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct JitStats {
        pub compiled_instrs: u64,
        pub cache_hits: u64,
        pub compilations: u64,
        pub declined: u64,
    }
}
