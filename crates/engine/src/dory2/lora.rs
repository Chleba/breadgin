//! HuggingFace PEFT LoRA adapter loader & exact FP32-accumulated BF16 weight-space merger
//! for Dory 2.0-4B (`dory2`).
//!
//! - Zero runtime decode penalty: patches `W_live = round_bf16(f32(W_base) + scale * (B @ A))`
//!   in-place into existing GPU `DeviceBuf` buffers (including exact row slices of fused
//!   `FullAttn::qkv_proj` and `Gdp::in_proj`).
//! - Fully reversible live hot-swap: reloads untouched base slices directly from `TensorSource`
//!   (Safetensors or BF16 GGUF) before merging a new adapter or unloading.
//! - Supports `r`, `lora_alpha`, `use_rslora`, `rank_pattern`, `alpha_pattern`, and all BF16
//!   linear targets (`attn`, `mlp`, `gdp`, `loop_conditioning.{up_proj,down_proj}`).

use crate::dory2::config::{Dory2Config, Dory2LayerKind};
use crate::dory2::model::{Dory2GpuMixer, Dory2GpuModel};
use crate::dory2::weights::Dory2NameMap;
use crate::safetensors::{bf16_u16_to_f32, f32_to_bf16_u16};
use crate::tensor_source::{SingleSafetensors, TensorSource};
use breadgin_kernels as bk;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
pub struct Dory2PeftConfig {
    #[serde(default = "default_peft_type")]
    pub peft_type: String,
    #[serde(default = "default_r")]
    pub r: usize,
    #[serde(default = "default_alpha")]
    pub lora_alpha: f32,
    #[serde(default)]
    pub use_rslora: bool,
    #[serde(default)]
    pub rank_pattern: HashMap<String, usize>,
    #[serde(default)]
    pub alpha_pattern: HashMap<String, f32>,
}

fn default_peft_type() -> String {
    "LORA".to_string()
}
fn default_r() -> usize {
    16
}
fn default_alpha() -> f32 {
    32.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Dory2LoraTarget {
    AttnQ(usize),
    AttnK(usize),
    AttnV(usize),
    AttnO(usize),
    MlpUp(usize),
    MlpDown(usize),
    GdpZ(usize),
    GdpV(usize),
    GdpK(usize),
    GdpQ(usize),
    GdpB(usize),
    GdpA(usize),
    GdpOut(usize),
    LoopCondDown(usize),
    LoopCondUp(usize),
}

#[derive(Debug, Clone)]
pub struct Dory2LoraPair {
    pub target: Dory2LoraTarget,
    pub r: usize,
    pub out_dim: usize,
    pub in_dim: usize,
    pub scale: f32,
    pub a_f32: Vec<f32>, // [r, in_dim]
    pub b_f32: Vec<f32>, // [out_dim, r]
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Dory2LoraStatus {
    pub loaded: bool,
    pub adapter_dir: Option<String>,
    pub num_targets: usize,
    pub r: usize,
    pub lora_alpha: f32,
    pub use_rslora: bool,
    pub bf16_changed_pct: f64,
    pub rel_dw_pct: f64,
}

fn parse_peft_module_key(cfg: &Dory2Config, key: &str) -> Option<(Dory2LoraTarget, bool)> {
    // Strip common PEFT prefixes: base_model.model., model.
    let mut s = key;
    for pref in ["base_model.model.", "model."] {
        if let Some(rest) = s.strip_prefix(pref) {
            s = rest;
        }
    }
    let (stem, is_a) = if let Some(st) = s.strip_suffix(".lora_A.default.weight").or_else(|| s.strip_suffix(".lora_A.weight")) {
        (st, true)
    } else if let Some(st) = s.strip_suffix(".lora_B.default.weight").or_else(|| s.strip_suffix(".lora_B.weight")) {
        (st, false)
    } else {
        return None;
    };

    let rest = stem.strip_prefix("layers.")?;
    let dot = rest.find('.')?;
    let p: usize = rest[..dot].parse().ok()?;
    if p >= cfg.num_hidden_layers {
        return None;
    }
    let sub = &rest[dot + 1..];
    let kind = cfg.layer_types[p];
    let target = match (kind, sub) {
        (Dory2LayerKind::FullAttention, "mixer.q_proj") => Dory2LoraTarget::AttnQ(p),
        (Dory2LayerKind::FullAttention, "mixer.k_proj") => Dory2LoraTarget::AttnK(p),
        (Dory2LayerKind::FullAttention, "mixer.v_proj") => Dory2LoraTarget::AttnV(p),
        (Dory2LayerKind::FullAttention, "mixer.o_proj") => Dory2LoraTarget::AttnO(p),
        (Dory2LayerKind::Mlp, "mixer.up_proj") => Dory2LoraTarget::MlpUp(p),
        (Dory2LayerKind::Mlp, "mixer.down_proj") => Dory2LoraTarget::MlpDown(p),
        (Dory2LayerKind::LinearAttention, "mixer.z_proj") => Dory2LoraTarget::GdpZ(p),
        (Dory2LayerKind::LinearAttention, "mixer.v_proj") => Dory2LoraTarget::GdpV(p),
        (Dory2LayerKind::LinearAttention, "mixer.k_proj") => Dory2LoraTarget::GdpK(p),
        (Dory2LayerKind::LinearAttention, "mixer.q_proj") => Dory2LoraTarget::GdpQ(p),
        (Dory2LayerKind::LinearAttention, "mixer.b_proj") => Dory2LoraTarget::GdpB(p),
        (Dory2LayerKind::LinearAttention, "mixer.a_proj") => Dory2LoraTarget::GdpA(p),
        (Dory2LayerKind::LinearAttention, "mixer.out_proj") => Dory2LoraTarget::GdpOut(p),
        (_, "loop_conditioning.down_proj") if cfg.is_conditioned_layer(p) => Dory2LoraTarget::LoopCondDown(p),
        (_, "loop_conditioning.up_proj") if cfg.is_conditioned_layer(p) => Dory2LoraTarget::LoopCondUp(p),
        _ => return None,
    };
    Some((target, is_a))
}

fn target_base_name(nm: Dory2NameMap, t: Dory2LoraTarget) -> String {
    match t {
        Dory2LoraTarget::AttnQ(p) | Dory2LoraTarget::GdpQ(p) => nm.attn_q(p),
        Dory2LoraTarget::AttnK(p) | Dory2LoraTarget::GdpK(p) => nm.attn_k(p),
        Dory2LoraTarget::AttnV(p) | Dory2LoraTarget::GdpV(p) => nm.attn_v(p),
        Dory2LoraTarget::AttnO(p) => nm.attn_o(p),
        Dory2LoraTarget::MlpUp(p) => nm.mlp_up(p),
        Dory2LoraTarget::MlpDown(p) => nm.mlp_down(p),
        Dory2LoraTarget::GdpZ(p) => nm.gdp_z(p),
        Dory2LoraTarget::GdpB(p) => nm.gdp_b(p),
        Dory2LoraTarget::GdpA(p) => nm.gdp_a(p),
        Dory2LoraTarget::GdpOut(p) => nm.gdp_out(p),
        Dory2LoraTarget::LoopCondDown(p) => nm.loop_cond(p, "down_proj", "weight"),
        Dory2LoraTarget::LoopCondUp(p) => nm.loop_cond(p, "up_proj", "weight"),
    }
}

/// Returns `(device_buf_ref, byte_offset_within_buf)` for a given LoRA target on `Dory2GpuModel`.
fn target_gpu_slice<'a>(
    model: &'a Dory2GpuModel,
    t: Dory2LoraTarget,
) -> Result<(&'a bk::DeviceBuf, usize), String> {
    let cfg = &model.config;
    let h = cfg.hidden_size;
    let m = cfg.linear_num_householder;
    let vd = cfg.gdp_value_dim();
    let kd = cfg.gdp_key_dim();
    let hv = cfg.linear_num_value_heads;
    let row_bytes = h * 2;

    match t {
        Dory2LoraTarget::AttnQ(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::FullAttn { qkv_proj, .. } => Ok((qkv_proj, 0)),
            _ => Err(format!("layer {} is not FullAttn", p)),
        },
        Dory2LoraTarget::AttnK(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::FullAttn { qkv_proj, .. } => Ok((qkv_proj, cfg.q_dim() * row_bytes)),
            _ => Err(format!("layer {} is not FullAttn", p)),
        },
        Dory2LoraTarget::AttnV(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::FullAttn { qkv_proj, .. } => {
                Ok((qkv_proj, (cfg.q_dim() + cfg.kv_dim()) * row_bytes))
            }
            _ => Err(format!("layer {} is not FullAttn", p)),
        },
        Dory2LoraTarget::AttnO(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::FullAttn { o_proj, .. } => Ok((o_proj, 0)),
            _ => Err(format!("layer {} is not FullAttn", p)),
        },
        Dory2LoraTarget::MlpUp(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::Mlp { up_proj, .. } => Ok((up_proj, 0)),
            _ => Err(format!("layer {} is not Mlp", p)),
        },
        Dory2LoraTarget::MlpDown(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::Mlp { down_proj, .. } => Ok((down_proj, 0)),
            _ => Err(format!("layer {} is not Mlp", p)),
        },
        Dory2LoraTarget::GdpZ(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::Gdp { in_proj, .. } => Ok((in_proj, 0)),
            _ => Err(format!("layer {} is not Gdp", p)),
        },
        Dory2LoraTarget::GdpV(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::Gdp { in_proj, .. } => Ok((in_proj, vd * row_bytes)),
            _ => Err(format!("layer {} is not Gdp", p)),
        },
        Dory2LoraTarget::GdpK(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::Gdp { in_proj, .. } => Ok((in_proj, (vd + m * vd) * row_bytes)),
            _ => Err(format!("layer {} is not Gdp", p)),
        },
        Dory2LoraTarget::GdpQ(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::Gdp { in_proj, .. } => Ok((in_proj, (vd + m * vd + m * kd) * row_bytes)),
            _ => Err(format!("layer {} is not Gdp", p)),
        },
        Dory2LoraTarget::GdpB(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::Gdp { in_proj, .. } => {
                Ok((in_proj, (vd + m * vd + (m + 1) * kd) * row_bytes))
            }
            _ => Err(format!("layer {} is not Gdp", p)),
        },
        Dory2LoraTarget::GdpA(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::Gdp { in_proj, .. } => {
                Ok((in_proj, (vd + m * vd + (m + 1) * kd + m * hv) * row_bytes))
            }
            _ => Err(format!("layer {} is not Gdp", p)),
        },
        Dory2LoraTarget::GdpOut(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::Gdp { out_proj, .. } => Ok((out_proj, 0)),
            _ => Err(format!("layer {} is not Gdp", p)),
        },
        Dory2LoraTarget::LoopCondDown(p) => model.layers[p]
            .cond
            .as_ref()
            .and_then(|c| c.adapter_down.as_ref())
            .map(|b| (b, 0))
            .ok_or_else(|| format!("layer {} has no adapter_down", p)),
        Dory2LoraTarget::LoopCondUp(p) => model.layers[p]
            .cond
            .as_ref()
            .and_then(|c| c.adapter_up.as_ref())
            .map(|b| (b, 0))
            .ok_or_else(|| format!("layer {} has no adapter_up", p)),
    }
}

pub struct LoadedDory2Lora {
    pub adapter_dir: PathBuf,
    pub cfg: Dory2PeftConfig,
    pub pairs: Vec<Dory2LoraPair>,
}

/// Load a HuggingFace PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`).
pub fn load_dory2_peft_adapter(
    model_cfg: &Dory2Config,
    adapter_dir: &Path,
) -> Result<LoadedDory2Lora, String> {
    let cfg_path = adapter_dir.join("adapter_config.json");
    let txt = std::fs::read_to_string(&cfg_path)
        .map_err(|e| format!("read {}: {}", cfg_path.display(), e))?;
    let peft_cfg: Dory2PeftConfig =
        serde_json::from_str(&txt).map_err(|e| format!("parse {}: {}", cfg_path.display(), e))?;
    let st_path = adapter_dir.join("adapter_model.safetensors");
    let st = SingleSafetensors::open(&st_path)?;

    // Inspect tensor keys from header via adapter_model.safetensors raw JSON
    let hdr_file = std::fs::File::open(&st_path)
        .map_err(|e| format!("open {}: {}", st_path.display(), e))?;
    let mmap = unsafe {
        memmap2::Mmap::map(&hdr_file).map_err(|e| format!("mmap {}: {}", st_path.display(), e))?
    };
    let hlen = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
    let hdr_json: serde_json::Value = serde_json::from_slice(&mmap[8..8 + hlen])
        .map_err(|e| format!("parse adapter header: {}", e))?;

    let mut a_map: BTreeMap<Dory2LoraTarget, (String, Vec<f32>, Vec<usize>)> = BTreeMap::new();
    let mut b_map: BTreeMap<Dory2LoraTarget, (String, Vec<f32>, Vec<usize>)> = BTreeMap::new();

    if let Some(obj) = hdr_json.as_object() {
        for k in obj.keys() {
            if k == "__metadata__" {
                continue;
            }
            if let Some((target, is_a)) = parse_peft_module_key(model_cfg, k) {
                let (vals, shape) = st.load_as_f32(k)?;
                if is_a {
                    a_map.insert(target, (k.clone(), vals, shape));
                } else {
                    b_map.insert(target, (k.clone(), vals, shape));
                }
            }
        }
    }

    let mut pairs = Vec::with_capacity(a_map.len());
    for (target, (ak, a_f32, a_sh)) in a_map {
        let (_bk, b_f32, b_sh) = b_map
            .remove(&target)
            .ok_or_else(|| format!("missing lora_B matching '{}'", ak))?;
        if a_sh.len() != 2 || b_sh.len() != 2 || a_sh[0] != b_sh[1] {
            return Err(format!(
                "LoRA shape mismatch for {:?}: A={:?} B={:?}",
                target, a_sh, b_sh
            ));
        }
        let r = a_sh[0];
        let in_dim = a_sh[1];
        let out_dim = b_sh[0];
        let alpha = peft_cfg
            .alpha_pattern
            .iter()
            .find(|(pat, _)| ak.contains(pat.as_str()))
            .map(|(_, &v)| v)
            .unwrap_or(peft_cfg.lora_alpha);
        let scale = if peft_cfg.use_rslora {
            alpha / (r as f32).sqrt()
        } else {
            alpha / (r as f32)
        };
        pairs.push(Dory2LoraPair {
            target,
            r,
            out_dim,
            in_dim,
            scale,
            a_f32,
            b_f32,
        });
    }

    if pairs.is_empty() {
        return Err(format!(
            "no compatible Dory 2.0 LoRA tensors found in {}",
            adapter_dir.display()
        ));
    }
    Ok(LoadedDory2Lora {
        adapter_dir: adapter_dir.to_path_buf(),
        cfg: peft_cfg,
        pairs,
    })
}

/// Restore base BF16 weights on `model` for every target in `patched`.
pub fn restore_dory2_base_targets(
    model: &Dory2GpuModel,
    base_src: &TensorSource,
    patched: &[Dory2LoraTarget],
) -> Result<(), String> {
    if patched.is_empty() {
        return Ok(());
    }
    bk::set_device(model.dev)?;
    let nm = Dory2NameMap::new(base_src.is_gguf());
    for &t in patched {
        let (buf, byte_off) = target_gpu_slice(model, t)?;
        let (base_bytes, _) = base_src.load_as_bf16_bytes(&target_base_name(nm, t))?;
        buf.copy_from_host_at(byte_off, &base_bytes)?;
    }
    bk::sync_device()?;
    Ok(())
}

/// Merge `lora` in-place onto `model` using exact FP32 accumulation + BF16 round-to-nearest-even.
/// Returns `(patched_targets, status)`.
pub fn merge_dory2_lora_into_model(
    model: &Dory2GpuModel,
    base_src: &TensorSource,
    lora: &LoadedDory2Lora,
) -> Result<(Vec<Dory2LoraTarget>, Dory2LoraStatus), String> {
    bk::set_device(model.dev)?;
    let nm = Dory2NameMap::new(base_src.is_gguf());

    // Compute merged BF16 buffers in parallel on CPU using rayon
    let results: Result<Vec<(Dory2LoraTarget, Vec<u8>, usize, usize, f64, f64)>, String> = lora
        .pairs
        .par_iter()
        .map(|pair| {
            let (base_bytes, sh) = base_src.load_as_bf16_bytes(&target_base_name(nm, pair.target))?;
            if sh != [pair.out_dim, pair.in_dim] {
                return Err(format!(
                    "base shape {:?} != LoRA [{}, {}] for {:?}",
                    sh, pair.out_dim, pair.in_dim, pair.target
                ));
            }
            let out_dim = pair.out_dim;
            let in_dim = pair.in_dim;
            let r = pair.r;
            let scale = pair.scale;

            let mut merged = vec![0u8; out_dim * in_dim * 2];
            let mut changed = 0usize;
            let mut sq_dw = 0.0f64;
            let mut sq_w = 0.0f64;

            for o in 0..out_dim {
                let b_row = &pair.b_f32[o * r..(o + 1) * r];
                for i in 0..in_dim {
                    let idx = o * in_dim + i;
                    let orig_u16 = u16::from_le_bytes([base_bytes[idx * 2], base_bytes[idx * 2 + 1]]);
                    let w0 = bf16_u16_to_f32(orig_u16);
                    let mut dw = 0.0f32;
                    for k in 0..r {
                        dw += b_row[k] * pair.a_f32[k * in_dim + i];
                    }
                    dw *= scale;
                    let new_u16 = f32_to_bf16_u16(w0 + dw);
                    if new_u16 != orig_u16 {
                        changed += 1;
                    }
                    sq_dw += (dw as f64) * (dw as f64);
                    sq_w += (w0 as f64) * (w0 as f64);
                    let le = new_u16.to_le_bytes();
                    merged[idx * 2] = le[0];
                    merged[idx * 2 + 1] = le[1];
                }
            }
            Ok((pair.target, merged, out_dim * in_dim, changed, sq_dw, sq_w))
        })
        .collect();

    let merged_list = results?;
    let mut patched = Vec::with_capacity(merged_list.len());
    let mut total_elems = 0usize;
    let mut total_changed = 0usize;
    let mut total_sq_dw = 0.0f64;
    let mut total_sq_w = 0.0f64;

    for (target, bytes, n_el, n_chg, sq_dw, sq_w) in merged_list {
        let (buf, byte_off) = target_gpu_slice(model, target)?;
        buf.copy_from_host_at(byte_off, &bytes)?;
        patched.push(target);
        total_elems += n_el;
        total_changed += n_chg;
        total_sq_dw += sq_dw;
        total_sq_w += sq_w;
    }
    bk::sync_device()?;

    let status = Dory2LoraStatus {
        loaded: true,
        adapter_dir: Some(lora.adapter_dir.display().to_string()),
        num_targets: patched.len(),
        r: lora.cfg.r,
        lora_alpha: lora.cfg.lora_alpha,
        use_rslora: lora.cfg.use_rslora,
        bf16_changed_pct: 100.0 * (total_changed as f64) / (total_elems.max(1) as f64),
        rel_dw_pct: 100.0 * (total_sq_dw / (total_sq_w.max(1e-12))).sqrt(),
    };
    Ok((patched, status))
}
