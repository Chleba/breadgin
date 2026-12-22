//! Rust stub for the standalone `breadgin-train-ops` crate.
//!
//! The actual Part 2A training op is the pybind11 C++ extension `src/lib.cpp`
//! (Python module `breadgin_train_ops`), built via `torch.utils.cpp_extension`
//! — see README.md for the build command. This stub only exists so the crate
//! is a valid standalone cargo package; the empty `[workspace]` table in
//! Cargo.toml keeps it out of the root breadgin workspace (root
//! `cargo check` never touches it).
#![allow(dead_code)]

/// Stage 2A — frozen-expert MXFP4 backward (plan §2.2).
pub const STAGE: u32 = 2;

/// Kernel entry this scaffold binds to (cuda/nemochonk_kernels.cu):
/// `nemochonk_mxfp4_grouped_gemm_dx_bf16` (contract: file-top comment block).
pub const BACKWARD_KERNEL: &str = "nemochonk_mxfp4_grouped_gemm_dx_bf16";