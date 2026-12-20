//! NemoChonk weight-name mapping: consolidated shard index → per-slot kinds and
//! PP4 (4-stage pipeline) assignments with a MoE-balanced 20/16/16/20 slot split
//! (11/9/9/11 decoder blocks; exactly 7 MoE + 2 DSA layers per GPU).
//!
//! Tensor naming follows the checkpoint's `layer_naming_convention: "megatron"`:
//! `layers.<slot>.*`, plus globals `tok_embeddings.weight`, `norm.weight`,
//! `output.weight`, `wide_residual_readout.read_logit`, `mtp_*`, and vision
//! tensors (deferred to Phase 2).

use std::collections::{BTreeMap, HashMap, HashSet};

/// Number of layer slots (including empty spacers).
pub const N_SLOTS: usize = 72;
/// Compute- and VRAM-balanced, decoder-block-aligned PP4 split for 4 GPUs:
/// Equalizes all 4 stages at ~7.8-8.2 ms/step with Tensor-Core LM head + __dp4a INT8 MTP:
/// - Stage 0: slots  0..20 (11 blocks: 9 GDP, 2 DSA, 7 MoE, 2 dense) + tok_embeddings + ViT
/// - Stage 1: slots 20..38 (10 blocks: 8 GDP, 2 DSA, 8 MoE, 0 dense)
/// - Stage 2: slots 38..56 (10 blocks: 8 GDP, 2 DSA, 8 MoE, 0 dense)
/// - Stage 3: slots 56..72 ( 9 blocks: 7 GDP, 2 DSA, 5 MoE, 2 dense) + LM head + MTP (1 DSA + 1 MoE)
pub const PP4_SPLITS: [usize; 4] = [20, 18, 18, 16];
/// Balanced, decoder-block-aligned PP2 split for 2-GPU replicas (`2x PP2` on 4 GPUs):
/// - Stage 0: slots  0..38 (21 blocks: 17 GDP, 4 DSA, 15 MoE, 2 dense) + tok_embeddings + ViT (~27.5 GiB)
/// - Stage 1: slots 38..72 (19 blocks: 15 GDP, 4 DSA, 13 MoE, 2 dense) + LM head + W4 + MTP (~27.8 GiB)
pub const PP2_SPLITS: [usize; 2] = [38, 34];
/// Single-GPU PP1 split (`4x DP1` on 4 GPUs, zero PCIe hops):
/// - Stage 0: slots  0..72 (all 40 blocks + tok_embeddings + LM head + W4 + MTP; ~54.9 GiB)
pub const PP1_SPLITS: [usize; 1] = [72];

/// Parallelism topology for NemoChonk across available GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParallelTopology {
    /// 1 replica across 4 GPUs (`[20, 18, 18, 16]`).
    Pp4,
    /// 2 independent PP2 replicas across 4 GPUs (`[0,1]` and `[2,3]`, `[38, 34]` each).
    Dp2Pp2,
    /// 4 independent single-GPU replicas (`[0]`, `[1]`, `[2]`, `[3]`, `[72]` each, 0 PCIe hops).
    Dp4,
}

impl ParallelTopology {
    pub fn splits(self) -> &'static [usize] {
        match self {
            ParallelTopology::Pp4 => &PP4_SPLITS,
            ParallelTopology::Dp2Pp2 => &PP2_SPLITS,
            ParallelTopology::Dp4 => &PP1_SPLITS,
        }
    }

    pub fn replica_devices(self) -> Vec<Vec<i32>> {
        match self {
            ParallelTopology::Pp4 => vec![vec![0, 1, 2, 3]],
            ParallelTopology::Dp2Pp2 => vec![vec![0, 1], vec![2, 3]],
            ParallelTopology::Dp4 => vec![vec![0], vec![1], vec![2], vec![3]],
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ParallelTopology::Pp4 => "pp4",
            ParallelTopology::Dp2Pp2 => "dp2-pp2",
            ParallelTopology::Dp4 => "dp4",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pp4" | "1xpp4" => Ok(ParallelTopology::Pp4),
            "dp2-pp2" | "dp2pp2" | "2xpp2" | "pp2" => Ok(ParallelTopology::Dp2Pp2),
            "dp4" | "4xdp1" | "dp4-pp1" | "pp1" => Ok(ParallelTopology::Dp4),
            other => Err(format!(
                "unsupported --parallel '{}' (expected: pp4, dp2-pp2, dp4, auto)",
                other
            )),
        }
    }
}

/// Choose canonical slot splits for `num_stages` ∈ {1, 2, 4}.
pub fn splits_for_num_stages(num_stages: usize) -> Result<&'static [usize], String> {
    match num_stages {
        1 => Ok(&PP1_SPLITS),
        2 => Ok(&PP2_SPLITS),
        4 => Ok(&PP4_SPLITS),
        other => Err(format!(
            "unsupported NemoChonk pipeline depth {} (expected 1, 2, or 4)",
            other
        )),
    }
}

/// Per-slot architecture kind (see `nemochonk::CANONICAL_SLOT_KINDS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotKind {
    /// GDP linear attention, no MoE.
    Gdp,
    /// GDP linear attention + MoE.
    GdpMoe,
    /// Full-attention DSA + MoE (`dsa.sharing == "full"`).
    FullDsaMoe,
    /// Dense FFN only (no attention block).
    DenseFfn,
    /// Empty spacer slot (no tensors in the checkpoint).
    Empty,
}

impl SlotKind {
    pub fn from_char(c: char) -> Option<Self> {
        match c {
            'G' => Some(SlotKind::Gdp),
            'F' => Some(SlotKind::GdpMoe),
            'X' => Some(SlotKind::FullDsaMoe),
            'D' => Some(SlotKind::DenseFfn),
            '_' => Some(SlotKind::Empty),
            _ => None,
        }
    }

    pub fn to_char(self) -> char {
        match self {
            SlotKind::Gdp => 'G',
            SlotKind::GdpMoe => 'F',
            SlotKind::FullDsaMoe => 'X',
            SlotKind::DenseFfn => 'D',
            SlotKind::Empty => '_',
        }
    }

    pub fn is_empty(self) -> bool {
        self == SlotKind::Empty
    }
}

/// The 72-slot plan.
#[derive(Debug, Clone)]
pub struct SlotPlan {
    pub kinds: Vec<SlotKind>,
}

impl SlotPlan {
    pub fn from_canonical() -> Self {
        let kinds: Vec<SlotKind> = crate::nemochonk::CANONICAL_SLOT_KINDS
            .chars()
            .map(|c| SlotKind::from_char(c).expect("canonical kinds are well-formed"))
            .collect();
        Self { kinds }
    }

    /// Derive the slot kinds from a consolidated weight map.
    pub fn from_weight_map(weight_map: &HashMap<String, String>) -> Result<Self, String> {
        let mut kinds = vec![SlotKind::Empty; N_SLOTS];
        for slot in 0..N_SLOTS {
            let has = |suffix: &str| weight_map.contains_key(&format!("layers.{}.{}", slot, suffix));
            let dense = has("ffn.ffn.w1.weight");
            let gdp = has("attention.q_conv1d.weight");
            let moe = has("gate.weight");
            let attn = has("attention.wq.weight");
            kinds[slot] = match (dense, gdp, moe, attn) {
                (true, false, false, false) => SlotKind::DenseFfn,
                (false, true, false, true) => SlotKind::Gdp,
                (false, true, true, true) => SlotKind::GdpMoe,
                (false, false, true, true) => SlotKind::FullDsaMoe,
                (false, false, false, false) => SlotKind::Empty,
                _ => {
                    return Err(format!(
                        "layer slot {} has inconsistent tensor markers (dense={}, gdp={}, moe={}, attn={})",
                        slot, dense, gdp, moe, attn
                    ))
                }
            };
        }
        Ok(Self { kinds })
    }

    pub fn to_kind_string(&self) -> String {
        self.kinds.iter().map(|k| k.to_char()).collect()
    }

    /// Pipeline stage owning `slot` under arbitrary stage splits.
    pub fn stage_of_slot_with(splits: &[usize], slot: usize) -> usize {
        assert!(slot < N_SLOTS);
        let mut acc = 0;
        for (stage, size) in splits.iter().enumerate() {
            acc += size;
            if slot < acc {
                return stage;
            }
        }
        unreachable!()
    }

    /// Slot range `[start, end)` owned by `stage` under arbitrary stage splits.
    pub fn slots_for_stage_with(splits: &[usize], stage: usize) -> (usize, usize) {
        let start: usize = splits[..stage].iter().sum();
        (start, start + splits[stage])
    }

    /// Pipeline stage owning `slot` under the balanced PP4 split.
    pub fn stage_of_slot(slot: usize) -> usize {
        Self::stage_of_slot_with(&PP4_SPLITS, slot)
    }

    /// Slot range [start, end) owned by `stage` under PP4.
    pub fn slots_for_stage(stage: usize) -> (usize, usize) {
        Self::slots_for_stage_with(&PP4_SPLITS, stage)
    }
}

/// One assigned tensor: name + shard file it lives in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub shard: String,
}

/// Result of mapping the consolidated index onto PP4 stages.
#[derive(Debug, Default)]
pub struct StageAssignment {
    /// tensors[stage] = entries for that stage (sorted by name).
    pub stages: Vec<Vec<TensorEntry>>,
    /// Vision / multimodal tensors deliberately deferred (Phase 2).
    pub deferred: Vec<String>,
}

/// Tensor name suffixes expected for each slot kind (relative to `layers.N.`).
fn expected_suffixes(kind: SlotKind, num_experts: usize) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    let mut push = |s: &str| v.push(s.to_string());
    match kind {
        SlotKind::Empty => {}
        SlotKind::DenseFfn => {
            push("ffn.ffn.w1.weight");
            push("ffn.ffn.w1.qscale_weight");
            push("ffn.ffn.w2.weight");
            push("ffn.ffn.w2.qscale_weight");
            push("ffn_norm.weight");
            push("ffn_connection.reader.read_logit");
            push("ffn_connection.writer.write_logit");
            push("ffn_connection.writer.discount.retention_logit");
        }
        SlotKind::Gdp | SlotKind::GdpMoe => {
            push("attention.decay.A_log");
            push("attention.decay.dt_bias");
            push("attention.q_conv1d.weight");
            push("attention.k_conv1d.weight");
            push("attention.v_conv1d.weight");
            push("attention.w_beta.weight");
            push("attention.w_decay.weight");
            push("attention.o_norm.weight");
            push("attention.wo_gate.weight");
            push("attention.wq.weight");
            push("attention.wk.weight");
            push("attention.wv.weight");
            push("attention.wo.weight");
            push("attention_norm.weight");
            push("attention_connection.reader.read_logit");
            push("attention_connection.writer.write_logit");
            push("attention_connection.writer.discount.retention_logit");
        }
        SlotKind::FullDsaMoe => {
            push("attention.wq.weight");
            push("attention.wq.qscale_weight");
            push("attention.wk.weight");
            push("attention.wk.qscale_weight");
            push("attention.wv.weight");
            push("attention.wv.qscale_weight");
            push("attention.wo.weight");
            push("attention.wo.qscale_weight");
            push("attention.indexer.wq_b.weight");
            push("attention.indexer.wq_b.qscale_weight");
            push("attention.indexer.wk.weight");
            push("attention.indexer.weights_proj.weight");
            push("attention.indexer.k_norm.weight");
            push("attention.indexer.k_norm.bias");
            push("attention.indexer.q_input_norm.weight");
            push("attention.indexer.q_input_norm.bias");
            push("attention_norm.weight");
            push("attention_connection.reader.read_logit");
            push("attention_connection.writer.write_logit");
            push("attention_connection.writer.discount.retention_logit");
        }
    }
    if matches!(kind, SlotKind::GdpMoe | SlotKind::FullDsaMoe) {
        push("ffn_norm.weight");
        push("ffn_connection.reader.read_logit");
        push("ffn_connection.writer.write_logit");
        push("ffn_connection.writer.discount.retention_logit");
        push("gate.weight");
        push("router_biases");
        push("routed_expert_up_proj.weight");
        push("routed_expert_down_proj.weight");
        push("routed_expert_norm.weight");
        push("shared_experts.w1.weight");
        push("shared_experts.w1.qscale_weight");
        push("shared_experts.w2.weight");
        push("shared_experts.w2.qscale_weight");
        push("shortcut_moe_pre_norm.weight");
        push("shortcut_moe_reader.read_logit");
        for e in 0..num_experts {
            push(&format!("experts.{}.w1.weight", e));
            push(&format!("experts.{}.w1.weight_scale", e));
            push(&format!("experts.{}.w2.weight", e));
            push(&format!("experts.{}.w2.weight_scale", e));
        }
    }
    v
}

/// Prefixes deferred to Phase 2 (vision / multimodal adapter).
fn is_deferred(name: &str) -> bool {
    name.starts_with("vision_encoder.")
        || name.starts_with("vision_language_adapter.")
        || name.starts_with("patch_merger.")
        || name == "pre_mm_projector_norm.weight"
}

/// Map every tensor in a consolidated weight map onto PP4 stages and verify
/// completeness against the expected per-slot tensor sets.
///
/// Globals: `tok_embeddings.weight` → stage 0; `norm.weight`, `output.weight`,
/// `mtp*`, `wide_residual_readout.*` → last stage.
pub fn assign_stages(
    weight_map: &HashMap<String, String>,
    num_experts: usize,
) -> Result<StageAssignment, String> {
    let plan = SlotPlan::from_weight_map(weight_map)?;
    if plan.to_kind_string() != crate::nemochonk::CANONICAL_SLOT_KINDS {
        return Err(format!(
            "derived slot kinds {:?} != canonical {:?}",
            plan.to_kind_string(),
            crate::nemochonk::CANONICAL_SLOT_KINDS
        ));
    }

    let last_stage = PP4_SPLITS.len() - 1;
    let mut buckets: Vec<BTreeMap<String, String>> = vec![BTreeMap::new(); PP4_SPLITS.len()];
    let mut deferred = Vec::new();
    let mut claimed: HashSet<String> = HashSet::new();

    for (name, shard) in weight_map {
        if is_deferred(name) {
            deferred.push(name.clone());
            continue;
        }
        let stage = if let Some(rest) = name.strip_prefix("layers.") {
            let dot = rest.find('.').ok_or(format!("bad layer name {}", name))?;
            let slot: usize = rest[..dot]
                .parse()
                .map_err(|_| format!("bad layer index in {}", name))?;
            if slot >= N_SLOTS {
                return Err(format!("layer slot {} out of range", slot));
            }
            claimed.insert(name.clone());
            SlotPlan::stage_of_slot(slot)
        } else if name == "tok_embeddings.weight" {
            claimed.insert(name.clone());
            0
        } else if name == "norm.weight"
            || name == "output.weight"
            || name.starts_with("mtp")
            || name.starts_with("wide_residual_readout.")
        {
            claimed.insert(name.clone());
            last_stage
        } else {
            return Err(format!("unrecognized tensor name: {}", name));
        };
        if buckets[stage]
            .insert(name.clone(), shard.clone())
            .is_some()
        {
            return Err(format!("tensor {} assigned twice", name));
        }
    }

    // Completeness & exactness: every expected tensor for every non-empty slot
    // must exist, and no unexpected layer tensor may appear.
    let mut expected_layer_tensors: HashSet<String> = HashSet::new();
    for (slot, kind) in plan.kinds.iter().enumerate() {
        for suffix in expected_suffixes(*kind, num_experts) {
            let name = format!("layers.{}.{}", slot, suffix);
            if !weight_map.contains_key(&name) {
                return Err(format!("missing expected tensor {}", name));
            }
            expected_layer_tensors.insert(name);
        }
    }
    for name in weight_map.keys() {
        if name.starts_with("layers.") && !expected_layer_tensors.contains(name.as_str()) {
            return Err(format!("unexpected layer tensor {}", name));
        }
        if !is_deferred(name) && !claimed.contains(name.as_str()) {
            return Err(format!("tensor {} not claimed by any assignment rule", name));
        }
    }

    let stages = buckets
        .into_iter()
        .map(|b| {
            b.into_iter()
                .map(|(name, shard)| TensorEntry { name, shard })
                .collect()
        })
        .collect();

    Ok(StageAssignment { stages, deferred })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a synthetic weight map covering ALL 72 slots per the canonical
    /// kinds (with a reduced expert count to keep the test light) + globals.
    fn synthetic_weight_map(num_experts: usize) -> HashMap<String, String> {
        let plan = SlotPlan::from_canonical();
        let mut m: HashMap<String, String> = HashMap::new();
        for (slot, kind) in plan.kinds.iter().enumerate() {
            for suffix in expected_suffixes(*kind, num_experts) {
                m.insert(format!("layers.{}.{}", slot, suffix), "shard-0.safetensors".to_string());
            }
        }
        // globals
        for n in [
            "tok_embeddings.weight",
            "norm.weight",
            "output.weight",
            "mtp_linear.weight",
            "wide_residual_readout.read_logit",
            // deferred vision
            "vision_encoder.patch_conv.weight",
            "patch_merger.merging_layer.weight",
            "pre_mm_projector_norm.weight",
        ] {
            m.insert(n.to_string(), "shard-0.safetensors".to_string());
        }
        m
    }

    #[test]
    fn synthetic_slot_classification() {
        let wm = synthetic_weight_map(4);
        let plan = SlotPlan::from_weight_map(&wm).unwrap();
        assert_eq!(
            plan.to_kind_string(),
            crate::nemochonk::CANONICAL_SLOT_KINDS
        );
    }

    #[test]
    fn synthetic_stage_assignment() {
        let wm = synthetic_weight_map(4);
        let a = assign_stages(&wm, 4).unwrap();
        assert_eq!(a.stages.len(), 4);
        // embed on stage 0
        assert!(
            a.stages[0].iter().any(|t| t.name == "tok_embeddings.weight"),
            "embed must be on stage 0"
        );
        // slot 0 (G) on stage 0, slot 2 (F) on stage 0 (18/18/18/18)
        assert!(a.stages[0].iter().any(|t| t.name == "layers.0.attention.wq.weight"));
        assert!(a.stages[0].iter().any(|t| t.name == "layers.5.gate.weight"));
        // lm_head/norm/mtp on last stage
        assert!(a.stages[3].iter().any(|t| t.name == "output.weight"));
        assert!(a.stages[3].iter().any(|t| t.name == "norm.weight"));
        assert!(a.stages[3].iter().any(|t| t.name == "mtp_linear.weight"));
        assert!(a.stages[3].iter().any(|t| t.name == "wide_residual_readout.read_logit"));
        // vision deferred
        assert_eq!(a.deferred.len(), 3);
        assert!(a.deferred.contains(&"vision_encoder.patch_conv.weight".to_string()));
        // no stage leaks
        assert!(!a.stages[1].iter().any(|t| t.name.starts_with("layers.0.")));
        assert!(!a.stages[0].iter().any(|t| t.name == "output.weight"));
    }

    #[test]
    fn synthetic_missing_tensor_is_an_error() {
        let mut wm = synthetic_weight_map(4);
        wm.remove("layers.5.gate.weight");
        assert!(assign_stages(&wm, 4).is_err());
    }

    #[test]
    fn synthetic_unclaimed_tensor_is_an_error() {
        let mut wm = synthetic_weight_map(4);
        wm.insert("garbage.tensor.weight".to_string(), "shard-0.safetensors".to_string());
        let err = assign_stages(&wm, 4).unwrap_err();
        assert!(err.contains("garbage.tensor.weight"), "{}", err);
    }

    #[test]
    fn stage_boundaries() {
        assert_eq!(SlotPlan::stage_of_slot(0), 0);
        assert_eq!(SlotPlan::stage_of_slot(19), 0);
        assert_eq!(SlotPlan::stage_of_slot(20), 1);
        assert_eq!(SlotPlan::stage_of_slot(37), 1);
        assert_eq!(SlotPlan::stage_of_slot(38), 2);
        assert_eq!(SlotPlan::stage_of_slot(55), 2);
        assert_eq!(SlotPlan::stage_of_slot(56), 3);
        assert_eq!(SlotPlan::stage_of_slot(71), 3);
        assert_eq!(SlotPlan::slots_for_stage(0), (0, 20));
        assert_eq!(SlotPlan::slots_for_stage(1), (20, 38));
        assert_eq!(SlotPlan::slots_for_stage(2), (38, 56));
        assert_eq!(SlotPlan::slots_for_stage(3), (56, 72));
        // Compute+VRAM balanced split [20, 18, 18, 16] equalizing all 4 stages (~7.8-8.2 ms each),
        // and no stage starts on a continuation slot ('_' or 'D').
        let plan = SlotPlan::from_canonical();
        let expected_moe = [7usize, 8, 8, 5];
        let expected_dsa = [2usize, 2, 2, 2];
        for stage in 0..4 {
            let (lo, hi) = SlotPlan::slots_for_stage(stage);
            assert!(
                !matches!(plan.kinds[lo], SlotKind::Empty | SlotKind::DenseFfn),
                "stage {} starts mid-block at slot {} ({:?})",
                stage,
                lo,
                plan.kinds[lo]
            );
            let moe_cnt = plan.kinds[lo..hi]
                .iter()
                .filter(|k| matches!(k, SlotKind::GdpMoe | SlotKind::FullDsaMoe))
                .count();
            let dsa_cnt = plan.kinds[lo..hi]
                .iter()
                .filter(|k| matches!(k, SlotKind::FullDsaMoe))
                .count();
            assert_eq!(moe_cnt, expected_moe[stage], "stage {} MoE count", stage);
            assert_eq!(dsa_cnt, expected_dsa[stage], "stage {} DSA count", stage);
        }
    }

    #[test]
    fn canonical_plan_matches_expected_counts() {
        let plan = SlotPlan::from_canonical();
        let mut counts = std::collections::HashMap::new();
        for k in &plan.kinds {
            *counts.entry(*k).or_insert(0usize) += 1;
        }
        assert_eq!(counts[&SlotKind::Gdp], 12);
        assert_eq!(counts[&SlotKind::GdpMoe], 20);
        assert_eq!(counts[&SlotKind::FullDsaMoe], 8);
        assert_eq!(counts[&SlotKind::DenseFfn], 4);
        assert_eq!(counts[&SlotKind::Empty], 28);
        // full-KV slots are exactly the X slots
        for (i, k) in plan.kinds.iter().enumerate() {
            let is_full = crate::nemochonk::config::EXPECTED_FULL_KV_SLOTS.contains(&i);
            assert_eq!(
                *k == SlotKind::FullDsaMoe,
                is_full,
                "slot {} kind {} vs sharing full={}",
                i,
                k.to_char(),
                is_full
            );
        }
    }

    /// Real-snapshot check against the downloaded consolidated index.
    /// `cargo test -p breadgin-engine nemochonk -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_index_classification_and_stages() {
        let snap = std::env::var("NEMOCHONK_SNAPSHOT").unwrap_or_else(|_| {
            "/home/chleba/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2".to_string()
        });
        let txt = std::fs::read_to_string(format!(
            "{}/consolidated.safetensors.index.json",
            snap
        ))
        .unwrap();
        let index: serde_json::Value = serde_json::from_str(&txt).unwrap();
        let wm: HashMap<String, String> = index["weight_map"]
            .as_object()
            .unwrap()
            .into_iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
            .collect();

        let plan = SlotPlan::from_weight_map(&wm).unwrap();
        assert_eq!(
            plan.to_kind_string(),
            crate::nemochonk::CANONICAL_SLOT_KINDS,
            "derived slot kinds must match canonical"
        );

        let a = assign_stages(&wm, 512).unwrap();
        assert_eq!(a.stages.len(), 4);
        for (i, stage) in a.stages.iter().enumerate() {
            println!("stage {}: {} tensors", i, stage.len());
        }
        println!("deferred: {} tensors", a.deferred.len());
        // sanity: every stage non-empty, embed stage 0, head stage 3
        assert!(a.stages.iter().all(|s| !s.is_empty()));
        assert!(a.stages[0].iter().any(|t| t.name == "tok_embeddings.weight"));
        assert!(a.stages[3].iter().any(|t| t.name == "output.weight"));
        // 60861 total tensors = assigned + deferred
        let assigned: usize = a.stages.iter().map(|s| s.len()).sum();
        assert_eq!(assigned + a.deferred.len(), wm.len());
    }

    #[test]
    fn pp1_pp2_pp4_splits_and_lora_stage_mapping() {
        use crate::nemochonk::lora::LoraTarget;

        for depth in [1usize, 2, 4] {
            let splits = splits_for_num_stages(depth).unwrap();
            assert_eq!(splits.len(), depth);
            let total: usize = splits.iter().sum();
            assert_eq!(total, N_SLOTS, "PP{} splits must sum to {}", depth, N_SLOTS);

            let mut covered = vec![false; N_SLOTS];
            for st in 0..depth {
                let (lo, hi) = SlotPlan::slots_for_stage_with(splits, st);
                assert!(lo < hi && hi <= N_SLOTS);
                for slot in lo..hi {
                    assert_eq!(SlotPlan::stage_of_slot_with(splits, slot), st);
                    assert_eq!(LoraTarget::GdpWq(slot).stage_idx_with_splits(splits), st);
                    assert_eq!(LoraTarget::DsaWq(slot).stage_idx_with_splits(splits), st);
                    assert!(!covered[slot]);
                    covered[slot] = true;
                }
            }
            assert!(covered.iter().all(|&c| c));
            // MTP targets always land on the last stage (depth - 1)
            assert_eq!(LoraTarget::MtpLinear.stage_idx_with_splits(splits), depth - 1);
            assert_eq!(LoraTarget::MtpDsaWq.stage_idx_with_splits(splits), depth - 1);
        }

        // Topology parsing
        assert_eq!(ParallelTopology::parse("pp4").unwrap(), ParallelTopology::Pp4);
        assert_eq!(ParallelTopology::parse("dp2-pp2").unwrap(), ParallelTopology::Dp2Pp2);
        assert_eq!(ParallelTopology::parse("2xpp2").unwrap(), ParallelTopology::Dp2Pp2);
        assert_eq!(ParallelTopology::parse("dp4").unwrap(), ParallelTopology::Dp4);
        assert!(ParallelTopology::parse("invalid").is_err());
    }
}
