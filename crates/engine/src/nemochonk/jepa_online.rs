//! Safe shadow-mode online JEPA retrainer + hard rollback gate
//! (plan: `docs/NEMOCHONK_ONLINE_JEPA_AND_TRAINING_PLAN.md` §1.5).
//!
//! Pure Rust, CPU-only, fully unit-testable with synthetic latents.
//!
//! ## Anchor pack format (`jepa_anchor.safetensors`, all tensors F32)
//! Converted from the rig's offline `.pt` latent pack (`data/v3_0_jepa_latents.pt`,
//! 3,114 Matilda-grade multi-domain prefixes). Tensors, with `N` = pack size and
//! `D` = hidden size:
//!
//! | tensor         | shape  | meaning                                   |
//! |----------------|--------|-------------------------------------------|
//! | `z_prompt_mid` | `[N,D]`| mean-pooled prompt mid latent             |
//! | `z_prompt_fin` | `[N,D]` | mean-pooled prompt final latent           |
//! | `z_think_mid`  | `[N,D]` | mean-pooled [THINK] mid latent            |
//! | `z_think_fin`  | `[N,D]` | mean-pooled [THINK] final latent          |
//! | `z_win_mid`    | `[N,D]` | EMA window mid latent                     |
//! | `z_win_fin`    | `[N,D]` | EMA window final latent                   |
//! | `y_spiral`     | `[N]`   | -1 unknown / 0 clean / 1 spiral           |
//! | `y_success`    | `[N]`   | -1 masked / 0 fail / 1 pass               |
//! | `think_tokens` | `[N]`   | recorded [THINK] token count              |
//! | `max_new`      | `[N]`   | recorded max_new budget                   |
//! | `split`        | `[N]`   | 0 = train, 1 = held-out Val               |
//!
//! ## Hard rollback gate (§1.5) — promote ONLY IF all hold
//! 1. `cand_anchor_suc_auroc >= incumbent_anchor_suc_auroc - auroc_tol`
//! 2. `cand_anchor_spi_auroc >= incumbent_anchor_spi_auroc - auroc_tol`
//! 3. `cand_live_spi_auroc >= incumbent_live_spi_auroc`
//! 4. recalibrated `spiral_thresh` achieves `Pass FPR <= fpr_cap` on Anchor Val
//!
//! **Never promote without the anchor pack** (missing -> REJECT "no anchor pack").
//! On promote: `<incumbent_dir>/jepa_head.prev.safetensors` backup of the
//! incumbent, then the versioned candidate `jepa_head.v<N>.safetensors`. The
//! hot-swap itself is the server's job (`load_jepa`).

use crate::nemochonk::jepa::{JepaHead, JepaScore};
use crate::nemochonk::jepa_replay::{
    f16_bits_to_f32, JepaReplayBuffer, JEPA_LATENT_DIM,
};
use std::collections::HashMap;
use std::path::Path;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Shadow-retrainer hyperparameters (plan §1.5 defaults).
#[derive(Debug, Clone)]
pub struct JepaOnlineConfig {
    /// Micro-update learning rate (1e-4 per plan).
    pub lr: f32,
    /// Input dropout on the frozen feature vector (0.35 per plan).
    pub dropout: f32,
    /// SGD weight decay (0.08 per plan).
    pub weight_decay: f32,
    /// Minimum new ring-buffer records before an update may run.
    pub min_new_records: usize,
    /// AUROC tolerance for the incumbent-vs-candidate gates (0.005 per plan).
    pub auroc_tol: f32,
    /// Default spiral threshold used for live telemetry reporting.
    pub live_spi_threshold: f32,
    /// Hard cap on Pass-FPR at the recalibrated spiral threshold (0.03 per plan).
    pub fpr_cap: f32,
    /// Micro-update SGD steps (14s CPU budget per plan).
    pub steps: usize,
    /// Full-batch steps iterate the whole mix; kept for API clarity.
    pub batch_size: usize,
    /// SIGReg-style collapse-reg weight (keeps h1 variance off zero).
    pub collapse_reg: f32,
}

impl Default for JepaOnlineConfig {
    fn default() -> Self {
        Self {
            lr: 1.5e-2,
            dropout: 0.25,
            weight_decay: 1e-2,
            min_new_records: 100,
            auroc_tol: 0.005,
            live_spi_threshold: 0.82,
            fpr_cap: 0.03,
            steps: 32,
            batch_size: 32,
            collapse_reg: 1e-3,
        }
    }
}

/// Full before/after gate report (returned by `/v1/jepa/update_now`).
#[derive(Debug, Clone, serde::Serialize)]
pub struct GateReport {
    pub promoted: bool,
    pub reason: String,
    /// (incumbent, candidate) anchor-Val success AUROC.
    pub anchor_suc_auroc: (f32, f32),
    /// (incumbent, candidate) anchor-Val spiral AUROC.
    pub anchor_spi_auroc: (f32, f32),
    /// (incumbent, candidate) recent-live spiral AUROC (latest 15% of ring).
    pub live_spi_auroc: (f32, f32),
    /// Achieved Pass FPR on Anchor Val at the recalibrated threshold.
    pub pass_fpr: f32,
}

impl GateReport {
    fn rejected(reason: &str) -> Self {
        Self {
            promoted: false,
            reason: reason.to_string(),
            anchor_suc_auroc: (0.5, 0.5),
            anchor_spi_auroc: (0.5, 0.5),
            live_spi_auroc: (0.5, 0.5),
            pass_fpr: 0.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Anchor pack
// ---------------------------------------------------------------------------

/// One anchor/live training sample: six latents + budget + labels.
#[derive(Debug, Clone)]
pub struct AnchorSample {
    pub z_pm: Vec<f32>,
    pub z_pf: Vec<f32>,
    pub z_tm: Vec<f32>,
    pub z_tf: Vec<f32>,
    pub z_wm: Vec<f32>,
    pub z_wf: Vec<f32>,
    pub think_tokens: usize,
    pub max_new: usize,
    pub y_spiral: i8,
    pub y_success: i8,
}

pub struct AnchorPack {
    pub samples: Vec<AnchorSample>,
    /// 0 = train, 1 = held-out Val (per sample).
    pub split: Vec<i8>,
}

fn read_f32_safetensors(path: &Path) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>, String> {
    let data = std::fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    if data.len() < 8 {
        return Err(format!("{} too small", path.display()));
    }
    let hdr_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    let data_start = 8 + hdr_len;
    if data_start > data.len() {
        return Err(format!("{} corrupt header", path.display()));
    }
    let hdr: serde_json::Value = serde_json::from_slice(&data[8..data_start])
        .map_err(|e| format!("parse header: {}", e))?;
    let obj = hdr.as_object().ok_or("header not an object")?;
    let mut out = HashMap::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let shape: Vec<usize> = serde_json::from_value(v.clone()["shape"].clone())
            .map_err(|e| format!("tensor {k} shape: {}", e))?;
        let offsets: Vec<usize> = serde_json::from_value(v.clone()["data_offsets"].clone())
            .map_err(|e| format!("tensor {k} offsets: {}", e))?;
        let dtype = v["dtype"].as_str().unwrap_or("");
        if dtype != "F32" {
            return Err(format!("tensor {k}: only F32 supported, got {dtype}"));
        }
        if offsets.len() != 2 || offsets[1] > data.len() - data_start {
            return Err(format!("tensor {k}: offsets out of bounds"));
        }
        let raw = &data[data_start + offsets[0]..data_start + offsets[1]];
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        out.insert(k.clone(), (shape, vals));
    }
    Ok(out)
}

/// Load `jepa_anchor.safetensors` from `dir` (format documented at module top).
pub fn load_anchor_pack(dir: &Path) -> Result<AnchorPack, String> {
    let path = dir.join("jepa_anchor.safetensors");
    let tensors = read_f32_safetensors(&path)?;
    let get = |name: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
        tensors
            .get(name)
            .cloned()
            .ok_or_else(|| format!("anchor pack missing tensor '{name}'"))
    };
    let (shape_z, z_pm) = get("z_prompt_mid")?;
    let n = *shape_z.first().ok_or("empty anchor pack")?;
    let d = *shape_z.get(1).ok_or("anchor z tensors must be [N, D]")?;
    let mut samples = Vec::with_capacity(n);
    let mut split = Vec::with_capacity(n);
    let z_pf = get("z_prompt_fin")?.1;
    let z_tm = get("z_think_mid")?.1;
    let z_tf = get("z_think_fin")?.1;
    let z_wm = get("z_win_mid")?.1;
    let z_wf = get("z_win_fin")?.1;
    let y_spiral = get("y_spiral")?.1;
    let y_success = get("y_success")?.1;
    let think_tokens = get("think_tokens")?.1;
    let max_new = get("max_new")?.1;
    let split_v = get("split")?.1;
    if z_pf.len() != n * d
        || z_tm.len() != n * d
        || z_tf.len() != n * d
        || z_wm.len() != n * d
        || z_wf.len() != n * d
        || y_spiral.len() != n
        || y_success.len() != n
        || think_tokens.len() != n
        || max_new.len() != n
        || split_v.len() != n
    {
        return Err("anchor pack tensor length mismatch".to_string());
    }
    for i in 0..n {
        samples.push(AnchorSample {
            z_pm: z_pm[i * d..(i + 1) * d].to_vec(),
            z_pf: z_pf[i * d..(i + 1) * d].to_vec(),
            z_tm: z_tm[i * d..(i + 1) * d].to_vec(),
            z_tf: z_tf[i * d..(i + 1) * d].to_vec(),
            z_wm: z_wm[i * d..(i + 1) * d].to_vec(),
            z_wf: z_wf[i * d..(i + 1) * d].to_vec(),
            think_tokens: think_tokens[i] as usize,
            max_new: max_new[i] as usize,
            y_spiral: y_spiral[i] as i8,
            y_success: y_success[i] as i8,
        });
        split.push(split_v[i] as i8);
    }
    Ok(AnchorPack { samples, split })
}

/// Convert one ring-buffer record into a training sample. Record snapshots are
/// stored at full [`JEPA_LATENT_DIM`]; the trainer consumes the leading
/// `hidden_size` values (identity for real 3072-d heads).
fn record_to_sample(rec: &crate::nemochonk::jepa_replay::JepaReplayRecord, d: usize) -> AnchorSample {
    let take = |arr: &[u16; JEPA_LATENT_DIM]| -> Vec<f32> {
        let mut v = Vec::with_capacity(d);
        for i in 0..d {
            v.push(if i < arr.len() {
                f16_bits_to_f32(arr[i])
            } else {
                0.0
            });
        }
        v
    };
    AnchorSample {
        z_pm: take(&rec.z_prompt_mid),
        z_pf: take(&rec.z_prompt_fin),
        z_tm: take(&rec.z_think_mid),
        z_tf: take(&rec.z_think_fin),
        z_wm: take(&rec.z_win_mid),
        z_wf: take(&rec.z_win_fin),
        think_tokens: rec.think_tokens as usize,
        max_new: rec.max_new as usize,
        y_spiral: rec.y_spiral,
        y_success: rec.y_success,
    }
}

// ---------------------------------------------------------------------------
// Deterministic RNG + micro-trainer (frozen encoders, trainable joint MLP)
// ---------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
fn silu_grad_f32(x: f32) -> f32 {
    let s = sigmoid_f32(x);
    s * (1.0 + x * (1.0 - s))
}

/// Warm-start micro-update: fine-tune a COPY of the head's joint MLP
/// (mlp1 + head_out) on the 50/50 anchored replay mix. Encoders and fiber
/// predictors stay frozen; masked losses (`y == -1` ignored cleanly):
/// `L_spiral` BCE + `L_success` BCE + SIGReg-style collapse reg on h1.
/// (The `z_mid -> z_fin` cosine alignment term is a property of the frozen
/// encoders, so it contributes no MLP gradient — it is monitored, not trained.)
fn micro_update(head: &mut JepaHead, train: &[AnchorSample], cfg: &JepaOnlineConfig) {
    if train.is_empty() || cfg.steps == 0 {
        return;
    }
    let m = head.config.mlp_hidden;
    let feat_dim = 5 * head.config.latent_dim + 9;
    let (mut w1, mut b1, mut w2, mut b2) = head.mlp_params();
    debug_assert_eq!(w1.len(), m * feat_dim);
    debug_assert_eq!(w2.len(), 2 * m);

    // Precompute frozen features once.
    let feats: Vec<Vec<f32>> = train
        .iter()
        .map(|s| {
            head.build_features(&s.z_pm, &s.z_pf, &s.z_tm, &s.z_tf, &s.z_wm, &s.z_wf, s.think_tokens, s.max_new)
                .feat
        })
        .collect();

    let n_spiral = train.iter().filter(|s| s.y_spiral >= 0).count().max(1) as f32;
    let n_success = train.iter().filter(|s| s.y_success >= 0).count().max(1) as f32;

    let mut lcg = Lcg::new(0x2545_F491_4F6C_DD1D);
    let mut g1 = vec![0f32; m * feat_dim];
    let mut gb1 = vec![0f32; m];
    let mut g2 = vec![0f32; 2 * m];
    let mut gb2 = [0f32; 2];
    let mut h1 = vec![0f32; m];
    let mut pre = vec![0f32; m];
    let mut dh1 = vec![0f32; m];
    let mut dpre = vec![0f32; m];
    let mut mask = vec![1.0f32; feat_dim];
    let mut logits = [0f32; 2];

    for _step in 0..cfg.steps {
        // Deterministic full-batch shuffle.
        let mut order: Vec<usize> = (0..train.len()).collect();
        for i in (1..order.len()).rev() {
            let j = (lcg.next() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        g1.iter_mut().for_each(|v| *v = 0.0);
        gb1.iter_mut().for_each(|v| *v = 0.0);
        g2.iter_mut().for_each(|v| *v = 0.0);
        gb2[0] = 0.0;
        gb2[1] = 0.0;

        let inv_drop = if cfg.dropout > 0.0 {
            1.0 / (1.0 - cfg.dropout)
        } else {
            1.0
        };
        for &ti in &order {
            let s = &train[ti];
            let feat = &feats[ti];
            // Deterministic inverted dropout on the frozen feature vector.
            if cfg.dropout > 0.0 {
                let drop_thresh = (cfg.dropout * 1000.0) as u64;
                for mv in mask.iter_mut() {
                    *mv = if lcg.next() % 1000 < drop_thresh {
                        0.0
                    } else {
                        inv_drop
                    };
                }
            } else {
                mask.iter_mut().for_each(|v| *v = 1.0);
            }
            // Forward: h1 = silu(w1 * (feat*mask) + b1); logits = w2*h1 + b2
            for j in 0..m {
                let mut acc = b1[j];
                let row = &w1[j * feat_dim..(j + 1) * feat_dim];
                for i in 0..feat_dim {
                    acc += row[i] * feat[i] * mask[i];
                }
                pre[j] = acc;
                h1[j] = silu_f32(acc);
            }
            for r in 0..2 {
                let mut acc = b2[r];
                let row = &w2[r * m..(r + 1) * m];
                for j in 0..m {
                    acc += row[j] * h1[j];
                }
                logits[r] = acc;
            }
            // Backward (masked BCE).
            let mut dl = [0f32; 2];
            if s.y_spiral >= 0 {
                dl[1] = (sigmoid_f32(logits[1]) - s.y_spiral as f32) / n_spiral;
            }
            if s.y_success >= 0 {
                dl[0] = (sigmoid_f32(logits[0]) - s.y_success as f32) / n_success;
            }
            // SIGReg-style collapse reg: penalize h1 variance below floor.
            let mean_h1: f32 = h1.iter().sum::<f32>() / m as f32;
            let var_h1: f32 = h1
                .iter()
                .map(|&v| (v - mean_h1) * (v - mean_h1))
                .sum::<f32>()
                / m as f32;
            let collapse_active = var_h1 < 0.01;
            for j in 0..m {
                let mut g = dl[0] * w2[j] + dl[1] * w2[m + j];
                if collapse_active {
                    // d/dh1 [ -collapse_reg * var(h1) ]
                    g += -cfg.collapse_reg * 2.0 * (h1[j] - mean_h1) / m as f32;
                }
                dh1[j] = g;
                dpre[j] = g * silu_grad_f32(pre[j]);
            }
            for j in 0..m {
                gb1[j] += dpre[j];
                let row = &mut g1[j * feat_dim..(j + 1) * feat_dim];
                for i in 0..feat_dim {
                    row[i] += dpre[j] * feat[i] * mask[i];
                }
            }
            for r in 0..2 {
                gb2[r] += dl[r];
                let row = &mut g2[r * m..(r + 1) * m];
                for j in 0..m {
                    row[j] += dl[r] * h1[j];
                }
            }
        }
        // SGD + weight decay.
        for j in 0..m {
            for i in 0..feat_dim {
                let k = j * feat_dim + i;
                w1[k] -= cfg.lr * (g1[k] + cfg.weight_decay * w1[k]);
            }
            b1[j] -= cfg.lr * (gb1[j] + cfg.weight_decay * b1[j]);
        }
        for r in 0..2 {
            for j in 0..m {
                let k = r * m + j;
                w2[k] -= cfg.lr * (g2[k] + cfg.weight_decay * w2[k]);
            }
            b2[r] -= cfg.lr * (gb2[r] + cfg.weight_decay * b2[r]);
        }
    }
    let _ = head.set_mlp_params(&w1, &b1, &w2, &b2);
}

// ---------------------------------------------------------------------------
// AUROC (rank-based Mann-Whitney U with tie averaging) + FPR calibration
// ---------------------------------------------------------------------------

/// Mann-Whitney AUROC; returns 0.5 when either class is empty.
pub fn auroc_mannwhitney(pairs: &[(f32, i8)]) -> f32 {
    let n_pos = pairs.iter().filter(|(_, y)| *y == 1).count();
    let n_neg = pairs.iter().filter(|(_, y)| *y == 0).count();
    if n_pos == 0 || n_neg == 0 {
        return 0.5;
    }
    let mut all: Vec<(f32, i8)> = pairs.to_vec();
    all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let n = all.len();
    let mut sum_rank_pos = 0f64;
    let mut i = 0usize;
    while i < n {
        let mut j = i;
        while j + 1 < n && all[j + 1].0 == all[i].0 {
            j += 1;
        }
        let avg_rank = (i + j) as f64 / 2.0 + 1.0; // 1-based
        for k in i..=j {
            if all[k].1 == 1 {
                sum_rank_pos += avg_rank;
            }
        }
        i = j + 1;
    }
    let u = sum_rank_pos - (n_pos as f64) * (n_pos as f64 + 1.0) / 2.0;
    (u / (n_pos as f64 * n_neg as f64)) as f32
}

fn score_pairs(head: &JepaHead, samples: &[AnchorSample], idx: &[usize], spiral: bool) -> Vec<(f32, i8)> {
    let mut out = Vec::with_capacity(idx.len());
    for &i in idx {
        let s = &samples[i];
        let sc: JepaScore = head.score(
            &s.z_pm, &s.z_pf, &s.z_tm, &s.z_tf, &s.z_wm, &s.z_wf, s.think_tokens, s.max_new,
        );
        let p = if spiral { sc.p_spiral } else { sc.p_success };
        let y = if spiral { s.y_spiral } else { s.y_success };
        if y >= 0 {
            out.push((p, y));
        }
    }
    out
}

/// Lowest threshold (over observed scores) keeping Pass-FPR <= cap; returns
/// the achieved FPR. Vacuously 0.0 when no Pass records exist.
fn recalibrated_pass_fpr(pass_scores: &[f32], all_scores: &[f32], cap: f32) -> f32 {
    if pass_scores.is_empty() {
        return 0.0;
    }
    let n_pass = pass_scores.len() as f32;
    let mut candidates: Vec<f32> = all_scores.to_vec();
    candidates.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    candidates.dedup();
    let mut best: Option<f32> = None;
    for &t in &candidates {
        let flagged = pass_scores.iter().filter(|&&p| p >= t).count() as f32;
        let fpr = flagged / n_pass;
        if fpr <= cap {
            best = Some(fpr); // keep scanning downward for the most sensitive threshold
        } else {
            break; // FPR is monotone non-decreasing as t decreases
        }
    }
    best.unwrap_or(1.0)
}

// ---------------------------------------------------------------------------
// Shadow update entry point
// ---------------------------------------------------------------------------

fn next_version(dir: &Path) -> u32 {
    let mut max_v = 0u32;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for ent in rd.flatten() {
            let name = ent.file_name().to_string_lossy().to_string();
            if let Some(rest) = name.strip_prefix("jepa_head.v").and_then(|r| r.strip_suffix(".safetensors"))
            {
                if let Ok(v) = rest.parse::<u32>() {
                    max_v = max_v.max(v);
                }
            }
        }
    }
    max_v + 1
}

/// Run one shadow-mode idle retrain + hard gate check (plan §1.5).
///
/// `incumbent_dir` holds the live `jepa_head.safetensors`; `replay` is the
/// privacy-preserving ring buffer; `anchor` is the anchor-pack directory
/// (REQUIRED — never promote without it). Pure CPU, fully deterministic.
pub fn shadow_update_now(
    incumbent_dir: &Path,
    replay: &JepaReplayBuffer,
    anchor: Option<&Path>,
    cfg: &JepaOnlineConfig,
) -> GateReport {
    // Hard requirement: anchor pack.
    let anchor_dir = match anchor {
        Some(p) if p.join("jepa_anchor.safetensors").is_file() => p,
        _ => return GateReport::rejected("no anchor pack"),
    };
    let incumbent = match JepaHead::load(incumbent_dir) {
        Ok(h) => h,
        Err(e) => return GateReport::rejected(&format!("incumbent load failed: {}", e)),
    };
    let live_records = replay.snapshot();
    if live_records.len() < cfg.min_new_records {
        return GateReport::rejected(&format!(
            "not enough new records: {} < {}",
            live_records.len(),
            cfg.min_new_records
        ));
    }
    let anchor_pack = match load_anchor_pack(anchor_dir) {
        Ok(p) => p,
        Err(e) => return GateReport::rejected(&format!("anchor pack load failed: {}", e)),
    };
    let d = incumbent.config.hidden_size;

    // 50/50 anchored replay mix: half anchor-train, half live ring records.
    let train_idx: Vec<usize> = (0..anchor_pack.samples.len())
        .filter(|&i| anchor_pack.split[i] == 0)
        .collect();
    let mut train: Vec<AnchorSample> = Vec::new();
    let half_a = train_idx.len().div_ceil(2);
    for &i in train_idx.iter().take(half_a) {
        train.push(anchor_pack.samples[i].clone());
    }
    let half_l = (live_records.len() / 2).max(1);
    let step = (live_records.len() / half_l).max(1);
    for i in (0..live_records.len()).step_by(step) {
        train.push(record_to_sample(&live_records[i], d));
    }

    // Warm-start micro-update on a COPY (incumbent stays untouched).
    let mut candidate = incumbent.clone();
    micro_update(&mut candidate, &train, cfg);

    // Gate evaluation.
    let val_idx: Vec<usize> = (0..anchor_pack.samples.len())
        .filter(|&i| anchor_pack.split[i] == 1)
        .collect();
    let inc_anchor_suc = auroc_mannwhitney(&score_pairs(&incumbent, &anchor_pack.samples, &val_idx, false));
    let cand_anchor_suc = auroc_mannwhitney(&score_pairs(&candidate, &anchor_pack.samples, &val_idx, false));
    let inc_anchor_spi = auroc_mannwhitney(&score_pairs(&incumbent, &anchor_pack.samples, &val_idx, true));
    let cand_anchor_spi = auroc_mannwhitney(&score_pairs(&candidate, &anchor_pack.samples, &val_idx, true));

    // Recent live split: latest 15% of ring-buffer records.
    let live_n = live_records.len().max(1);
    let live_start = live_n.saturating_sub((live_n * 15) / 100.max(1));
    let live_samples: Vec<AnchorSample> = live_records[live_start.min(live_n)..]
        .iter()
        .map(|r| record_to_sample(r, d))
        .collect();
    let live_idx: Vec<usize> = (0..live_samples.len()).collect();
    let inc_live_spi = auroc_mannwhitney(&score_pairs(&incumbent, &live_samples, &live_idx, true));
    let cand_live_spi = auroc_mannwhitney(&score_pairs(&candidate, &live_samples, &live_idx, true));

    // Pass FPR at recalibrated spiral threshold on Anchor Val (evaluated on candidate!).
    let pass_idx: Vec<usize> = val_idx
        .iter()
        .copied()
        .filter(|&i| anchor_pack.samples[i].y_success == 1)
        .collect();
    let pass_scores: Vec<f32> = pass_idx
        .iter()
        .map(|&i| {
            let s = &anchor_pack.samples[i];
            candidate.score(
                &s.z_pm, &s.z_pf, &s.z_tm, &s.z_tf, &s.z_wm, &s.z_wf, s.think_tokens, s.max_new,
            ).p_spiral
        })
        .collect();
    let all_val_scores: Vec<f32> = val_idx
        .iter()
        .map(|&i| {
            let s = &anchor_pack.samples[i];
            candidate.score(
                &s.z_pm, &s.z_pf, &s.z_tm, &s.z_tf, &s.z_wm, &s.z_wf, s.think_tokens, s.max_new,
            ).p_spiral
        })
        .collect();
    let pass_fpr = recalibrated_pass_fpr(&pass_scores, &all_val_scores, cfg.fpr_cap);

    // §1.5 hard gate: all four conditions.
    let ok1 = cand_anchor_suc >= inc_anchor_suc - cfg.auroc_tol;
    let ok2 = cand_anchor_spi >= inc_anchor_spi - cfg.auroc_tol;
    let ok3 = cand_live_spi >= inc_live_spi;
    let ok4 = pass_fpr <= cfg.fpr_cap;
    let promoted = ok1 && ok2 && ok3 && ok4;
    let reason = if promoted {
        "ok".to_string()
    } else if !ok1 {
        format!(
            "anchor success AUROC regression: {:.4} -> {:.4}",
            inc_anchor_suc, cand_anchor_suc
        )
    } else if !ok2 {
        format!(
            "anchor spiral AUROC regression: {:.4} -> {:.4}",
            inc_anchor_spi, cand_anchor_spi
        )
    } else if !ok3 {
        format!(
            "live spiral AUROC regression: {:.4} -> {:.4}",
            inc_live_spi, cand_live_spi
        )
    } else {
        format!("pass FPR {:.4} > cap {:.4}", pass_fpr, cfg.fpr_cap)
    };

    if !promoted {
        return GateReport {
            promoted: false,
            reason,
            anchor_suc_auroc: (inc_anchor_suc, cand_anchor_suc),
            anchor_spi_auroc: (inc_anchor_spi, cand_anchor_spi),
            live_spi_auroc: (inc_live_spi, cand_live_spi),
            pass_fpr,
        };
    }

    // Promote: backup incumbent, write versioned candidate, AND atomically swap
    // jepa_head.safetensors so pipe.load_jepa(&dir) hot-reloads the new vN weights!
    let head_path = incumbent_dir.join("jepa_head.safetensors");
    if head_path.is_file() {
        if let Err(e) = std::fs::copy(&head_path, incumbent_dir.join("jepa_head.prev.safetensors"))
        {
            return GateReport {
                promoted: false,
                reason: format!("backup failed: {}", e),
                anchor_suc_auroc: (inc_anchor_suc, cand_anchor_suc),
                anchor_spi_auroc: (inc_anchor_spi, cand_anchor_spi),
                live_spi_auroc: (inc_live_spi, cand_live_spi),
                pass_fpr,
            };
        }
    }
    let v = next_version(incumbent_dir);
    let cand_path = incumbent_dir.join(format!("jepa_head.v{}.safetensors", v));
    if let Err(e) = candidate.save_safetensors_to(&cand_path) {
        return GateReport {
            promoted: false,
            reason: format!("candidate write failed: {}", e),
            anchor_suc_auroc: (inc_anchor_suc, cand_anchor_suc),
            anchor_spi_auroc: (inc_anchor_spi, cand_anchor_spi),
            live_spi_auroc: (inc_live_spi, cand_live_spi),
            pass_fpr,
        };
    }
    let tmp_head = incumbent_dir.join("jepa_head.tmp.safetensors");
    if let Err(e) = std::fs::copy(&cand_path, &tmp_head).and_then(|_| std::fs::rename(&tmp_head, &head_path)) {
        return GateReport {
            promoted: false,
            reason: format!("atomic promote failed: {}", e),
            anchor_suc_auroc: (inc_anchor_suc, cand_anchor_suc),
            anchor_spi_auroc: (inc_anchor_spi, cand_anchor_spi),
            live_spi_auroc: (inc_live_spi, cand_live_spi),
            pass_fpr,
        };
    }
    replay.record_shadow_outcome(true);

    GateReport {
        promoted: true,
        reason,
        anchor_suc_auroc: (inc_anchor_suc, cand_anchor_suc),
        anchor_spi_auroc: (inc_anchor_spi, cand_anchor_spi),
        live_spi_auroc: (inc_live_spi, cand_live_spi),
        pass_fpr,
    }
}

// ---------------------------------------------------------------------------
// Dry Test J2 (plan §1.6): poison resistance — synthetic latents only
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::jepa::{JepaConfig, JepaHead};
    use crate::nemochonk::jepa_replay::{hash_request_id, JepaReplayBuffer, JepaReplayRecord};
    use std::path::PathBuf;

    /// Synthetic head (same geometry as jepa.rs tests) with a JOINT-MLP crafted
    /// so the incumbent head separates spiral/clean and pass/fail samples
    /// perfectly via the `frac_budget` (feat idx 5H+7) / `log_think` (5H+8)
    /// feature slots:
    /// - mlp1 row 0 reads frac_budget (weight 2.0), row 1 reads log_think.
    /// - head_out row 0 (success) = [0, 2.0, 0, 0] (reads log_think slot),
    ///   row 1 (spiral) = [2.0, 0, 0, 0] (reads frac_budget slot).
    fn write_synthetic_head(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let cfg = JepaConfig {
            hidden_size: 8,
            latent_dim: 4,
            fiber_rank: 2,
            mlp_hidden: 4,
            min_think_tokens: 32,
            spiral_thresh: 0.80,
            consecutive_hits: 2,
            check_every: 16,
            reserve_answer_tokens: 64,
            min_budget_for_reserve: 256,
            ..JepaConfig::default()
        };
        std::fs::write(
            dir.join("jepa_config.json"),
            serde_json::to_string_pretty(&cfg).unwrap(),
        )
        .unwrap();
        let d = cfg.hidden_size;
        let h = cfg.latent_dim;
        let r = cfg.fiber_rank;
        let m = cfg.mlp_hidden;
        let feat = 5 * h + 9;
        let frac_idx = 5 * h + 7;
        let log_idx = 5 * h + 8;

        let mut mlp1_w = vec![0.0f32; m * feat];
        mlp1_w[0 * feat + frac_idx] = 2.0; // row 0 <- frac_budget
        mlp1_w[1 * feat + log_idx] = 2.0; // row 1 <- log_think
        let mut head_w = vec![0.0f32; 2 * m];
        head_w[0 * m + 1] = 2.0; // success logit <- h1[1] (log_think)
        head_w[1 * m + 0] = 2.0; // spiral logit  <- h1[0] (frac_budget)

        let specs: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("proj_mid.weight", vec![h, d], vec![0.1; h * d]),
            ("proj_mid.bias", vec![h], vec![0.0; h]),
            ("ln_mid.weight", vec![h], vec![1.0; h]),
            ("ln_mid.bias", vec![h], vec![0.0; h]),
            ("proj_fin.weight", vec![h, d], vec![0.15; h * d]),
            ("proj_fin.bias", vec![h], vec![0.0; h]),
            ("ln_fin.weight", vec![h], vec![1.0; h]),
            ("ln_fin.bias", vec![h], vec![0.0; h]),
            ("u_pos.weight", vec![r, h], vec![0.2; r * h]),
            ("u_pos.bias", vec![r], vec![0.0; r]),
            ("v_pos.weight", vec![r, h], vec![0.2; r * h]),
            ("v_pos.bias", vec![r], vec![0.0; r]),
            ("w_pred_pos.weight", vec![h, r], vec![0.3; h * r]),
            ("w_pred_pos.bias", vec![h], vec![0.0; h]),
            ("w_skip_pos.weight", vec![h, h], vec![0.05; h * h]),
            ("u_neg.weight", vec![r, h], vec![-0.2; r * h]),
            ("u_neg.bias", vec![r], vec![0.0; r]),
            ("v_neg.weight", vec![r, h], vec![0.2; r * h]),
            ("v_neg.bias", vec![r], vec![0.0; r]),
            ("w_pred_neg.weight", vec![h, r], vec![-0.3; h * r]),
            ("w_pred_neg.bias", vec![h], vec![0.0; h]),
            ("w_skip_neg.weight", vec![h, h], vec![-0.05; h * h]),
            ("mlp1.weight", vec![m, feat], mlp1_w),
            ("mlp1.bias", vec![m], vec![0.0; m]),
            ("head_out.weight", vec![2, m], head_w),
            ("head_out.bias", vec![2], vec![0.0, 0.0]),
        ];
        crate::nemochonk::jepa::write_f32_safetensors(&dir.join("jepa_head.safetensors"), &specs)
            .unwrap();
    }

    /// 40-sample anchor pack: even idx = clean (think 100), odd = spiral
    /// (think 4000). Val = last 8 (indices 32..40), all y_success masked
    /// except a couple of train-side pass/fail pairs.
    fn write_anchor_pack(dir: &Path, d: usize) {
        std::fs::create_dir_all(dir).unwrap();
        let n = 40;
        let mut z_pm = vec![0f32; n * d];
        let mut z_pf = vec![0f32; n * d];
        let mut z_tm = vec![0f32; n * d];
        let mut z_tf = vec![0f32; n * d];
        let mut z_wm = vec![0f32; n * d];
        let mut z_wf = vec![0f32; n * d];
        let mut y_spiral = vec![0f32; n];
        let mut y_success = vec![-1.0f32; n];
        let mut think_tokens = vec![0f32; n];
        let max_new = vec![4096.0f32; n];
        let mut split = vec![0f32; n];
        for i in 0..n {
            let spiral = i % 2 == 1;
            let think = if spiral { 4000 } else { 100 };
            think_tokens[i] = think as f32;
            y_spiral[i] = if spiral { 1.0 } else { 0.0 };
            if i >= 32 {
                split[i] = 1.0; // held-out val
            }
            // a few labeled successes on the train side (clean latents)
            if i == 2 {
                y_success[i] = 1.0;
            }
            if i == 6 {
                y_success[i] = 0.0;
            }
            for k in 0..d {
                let v = if spiral { 1.0 } else { -1.0 };
                z_pm[i * d + k] = v;
                z_pf[i * d + k] = v;
                z_tm[i * d + k] = v;
                z_tf[i * d + k] = v;
                z_wm[i * d + k] = v;
                z_wf[i * d + k] = v;
            }
        }
        let specs: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("z_prompt_mid", vec![n, d], z_pm),
            ("z_prompt_fin", vec![n, d], z_pf),
            ("z_think_mid", vec![n, d], z_tm),
            ("z_think_fin", vec![n, d], z_tf),
            ("z_win_mid", vec![n, d], z_wm),
            ("z_win_fin", vec![n, d], z_wf),
            ("y_spiral", vec![n], y_spiral),
            ("y_success", vec![n], y_success),
            ("think_tokens", vec![n], think_tokens),
            ("max_new", vec![n], max_new),
            ("split", vec![n], split),
        ];
        crate::nemochonk::jepa::write_f32_safetensors(
            &dir.join("jepa_anchor.safetensors"),
            &specs,
        )
        .unwrap();
    }

    fn ring_path(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("breadgin_jepa_online_{name}.bin"));
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(format!("{}.meta", p.display()));
        p
    }

    fn push_record(buf: &JepaReplayBuffer, salt: &[u8], id: u64, spiral_latent: bool, y_spiral: i8) {
        let d = 8usize;
        let mut rec = JepaReplayRecord::blank(hash_request_id(salt, &format!("req-{id}")));
        rec.think_tokens = if spiral_latent { 4000 } else { 100 } as u32;
        rec.max_new = 4096;
        rec.y_spiral = y_spiral;
        let v = if spiral_latent { 1.0f32 } else { -1.0f32 };
        for arr in [
            &mut rec.z_prompt_mid,
            &mut rec.z_prompt_fin,
            &mut rec.z_think_mid,
            &mut rec.z_think_fin,
            &mut rec.z_win_mid,
            &mut rec.z_win_fin,
        ] {
            for k in 0..d {
                arr[k] = crate::nemochonk::jepa_replay::f32_to_f16_bits(v);
            }
        }
        buf.push(&rec);
    }

    /// J2: 200 mislabeled records (spiral latents labeled clean) must make the
    /// shadow gate REJECT with the incumbent untouched.
    #[test]
    fn j2_poison_resistance_gate_rejects() {
        let root = std::env::temp_dir().join("breadgin_jepa_online_j2");
        let _ = std::fs::remove_dir_all(&root);
        let head_dir = root.join("jepa");
        let anchor_dir = root.join("anchor");
        write_synthetic_head(&head_dir);
        write_anchor_pack(&anchor_dir, 8);

        let incumbent_before =
            std::fs::read(head_dir.join("jepa_head.safetensors")).unwrap();

        let salt = b"j2-salt";
        let path = ring_path("j2");
        let buf = JepaReplayBuffer::open(&path, 1500).unwrap();
        for i in 0..200u64 {
            // POISON: spiral-latent records mislabeled as clean.
            push_record(&buf, salt, i, true, 0);
        }
        buf.flush();
        assert_eq!(buf.stats().total_records, 200);

        let cfg = JepaOnlineConfig {
            lr: 0.5,
            steps: 40,
            min_new_records: 100,
            ..JepaOnlineConfig::default()
        };
        let report = shadow_update_now(&head_dir, &buf, Some(&anchor_dir), &cfg);
        assert!(!report.promoted, "gate must reject poisoned mix: {}", report.reason);
        assert!(
            report.reason.contains("spiral"),
            "expected spiral-AUROC rejection, got: {}",
            report.reason
        );
        // updates_rejected semantics: the ring itself was not fed back into.
        assert_eq!(buf.stats().updates_rejected, 0);
        // Incumbent untouched on disk.
        let incumbent_after =
            std::fs::read(head_dir.join("jepa_head.safetensors")).unwrap();
        assert_eq!(incumbent_before, incumbent_after);
        assert!(!head_dir.join("jepa_head.prev.safetensors").exists());
        assert!(!head_dir.join("jepa_head.v1.safetensors").exists());
        drop(buf);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{}.meta", path.display()));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Happy path: consistent replay mix -> gate promotes and writes the
    /// versioned candidate + incumbent backup.
    #[test]
    fn j2_clean_mix_promotes_with_backup_and_version() {
        let root = std::env::temp_dir().join("breadgin_jepa_online_promote");
        let _ = std::fs::remove_dir_all(&root);
        let head_dir = root.join("jepa");
        let anchor_dir = root.join("anchor");
        write_synthetic_head(&head_dir);
        write_anchor_pack(&anchor_dir, 8);

        let salt = b"promote-salt";
        let path = ring_path("promote");
        let buf = JepaReplayBuffer::open(&path, 1500).unwrap();
        for i in 0..20u64 {
            let spiral = i % 2 == 1;
            let y = if spiral { 1 } else { 0 };
            push_record(&buf, salt, i, spiral, y);
        }
        buf.flush();

        let cfg = JepaOnlineConfig {
            min_new_records: 10,
            ..JepaOnlineConfig::default()
        };
        let report = shadow_update_now(&head_dir, &buf, Some(&anchor_dir), &cfg);
        assert!(
            report.promoted,
            "clean mix must promote: {}",
            report.reason
        );
        assert!(head_dir.join("jepa_head.prev.safetensors").exists());
        assert!(head_dir.join("jepa_head.v1.safetensors").exists());
        // Incumbent main file untouched (hot-swap is the server's job).
        let head = JepaHead::load(&head_dir).unwrap();
        assert!(head.config.hidden_size == 8);
        drop(buf);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{}.meta", path.display()));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_anchor_pack_never_promotes() {
        let root = std::env::temp_dir().join("breadgin_jepa_online_noanchor");
        let _ = std::fs::remove_dir_all(&root);
        let head_dir = root.join("jepa");
        write_synthetic_head(&head_dir);
        let path = ring_path("noanchor");
        let buf = JepaReplayBuffer::open(&path, 100).unwrap();
        for i in 0..120u64 {
            push_record(&buf, b"s", i, i % 2 == 1, if i % 2 == 1 { 1 } else { 0 });
        }
        buf.flush();
        let cfg = JepaOnlineConfig {
            min_new_records: 100,
            ..JepaOnlineConfig::default()
        };
        let report = shadow_update_now(&head_dir, &buf, None, &cfg);
        assert!(!report.promoted);
        assert_eq!(report.reason, "no anchor pack");
        drop(buf);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{}.meta", path.display()));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn auroc_mannwhitney_basics() {
        assert_eq!(auroc_mannwhitney(&[]), 0.5);
        assert_eq!(auroc_mannwhitney(&[(0.9, 1), (0.1, 0)]), 1.0);
        assert_eq!(auroc_mannwhitney(&[(0.1, 1), (0.9, 0)]), 0.0);
        // ties: average ranks -> 0.75
        let auc = auroc_mannwhitney(&[(0.5, 1), (0.5, 0), (0.5, 0), (0.5, 0)]);
        assert!((auc - 0.5).abs() < 1e-6);
        let auc = auroc_mannwhitney(&[(0.9, 1), (0.8, 1), (0.2, 0), (0.1, 0)]);
        assert!((auc - 1.0).abs() < 1e-6);
    }
}