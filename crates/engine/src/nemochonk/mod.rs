//! NemoChonk (Mistral 5 Nano 95B-A7B) support modules.
//!
//! Everything in this module is new code for the NemoChonk port (Phase 0,
//! CPU-only foundations). The existing GLM-5.3-Flash code paths are untouched.

pub mod chat;
pub mod config;
pub mod cpu_oracle;
pub mod jepa;
pub mod jepa_online;
pub mod jepa_replay;
pub mod lora;
pub mod model;
pub mod pipeline;
pub mod pool;
pub mod safetensors_ext;
pub mod vision;
pub mod weights;

/// Canonical per-slot kinds for the 72 layer slots of NemoChonk-Nano-95B,
/// derived from `consolidated.safetensors.index.json` (snapshot 734979ee).
///
/// One char per slot (0..71):
/// - `G` GDP linear-attention layer without MoE
/// - `F` GDP linear-attention layer with MoE
/// - `X` full-attention DSA layer with MoE (the `dsa.sharing == "full"` layers)
/// - `D` dense-FFN-only layer (no attention block)
/// - `_` empty spacer slot (no tensors in the checkpoint)
pub const CANONICAL_SLOT_KINDS: &str = "GDGDGX_F_F_GX_F_F_F_GX_F_F_F_GX_F_F_F_GX_F_F_F_GX_F_F_F_GX_F_F_GX_F_GDGD";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_slot_kinds_has_72_entries() {
        assert_eq!(CANONICAL_SLOT_KINDS.len(), 72);
        assert!(CANONICAL_SLOT_KINDS.chars().all(|c| "GFXD_".contains(c)));
    }

    #[test]
    fn canonical_slot_kinds_kind_counts() {
        let mut counts = std::collections::HashMap::new();
        for c in CANONICAL_SLOT_KINDS.chars() {
            *counts.entry(c).or_insert(0usize) += 1;
        }
        assert_eq!(counts[&'G'], 12, "GDP-only layers");
        assert_eq!(counts[&'F'], 20, "GDP+MoE layers");
        assert_eq!(counts[&'X'], 8, "full-DSA+MoE layers");
        assert_eq!(counts[&'D'], 4, "dense FFN layers");
        assert_eq!(counts[&'_'], 28, "empty spacer slots");
    }
}
