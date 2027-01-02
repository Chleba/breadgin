//! Standard HuggingFace PEFT LoRA loader & reversible BF16 weight-space merger for Qwen4-35B-A3B.
//!
//! Targets Qwen4's native BF16 matrices with ZERO runtime decode latency overhead:
//!   - All 10 Global QSA Sparse Attention layers (`40` matrices):
//!     `layers.{3,7,11,15,19,23,27,31,35,39}.self_attn.{q_proj,k_proj,v_proj,o_proj}`
//!   - All 40 Dense Shared Expert layers (`120` matrices, slicing cleanly into fused `gate_up_proj` + `down_proj`):
//!     `layers.{0..39}.mlp.shared_expert.{gate_proj,up_proj,down_proj}`
//!
//! Keeps exact BF16 CPU backups of patched target matrices so `/v1/lora/unload` or hot-swapping
//! to a new adapter restores untouched base weights bit-for-bit without reloading the model!

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use breadgin_kernels::{check, set_device, sync_device};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::model::{AttnWeights, MlpWeights, StageRunner};
use crate::safetensors::{bf16_u16_to_f32, f32_to_bf16_u16, TensorMeta};

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4PeftConfig {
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
    #[serde(default)]
    pub fan_in_fan_out: bool,
}

fn default_r() -> usize {
    16
}
fn default_alpha() -> f32 {
    32.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Qwen4LoraTarget {
    QsaQ(usize),
    QsaK(usize),
    QsaV(usize),
    QsaO(usize),
    SharedGate(usize),
    SharedUp(usize),
    SharedDown(usize),
    GdnInProjQkv(usize),
    GdnOutProj(usize),
}

impl Qwen4LoraTarget {
    pub fn layer_idx(self) -> usize {
        match self {
            Self::QsaQ(l)
            | Self::QsaK(l)
            | Self::QsaV(l)
            | Self::QsaO(l)
            | Self::SharedGate(l)
            | Self::SharedUp(l)
            | Self::SharedDown(l)
            | Self::GdnInProjQkv(l)
            | Self::GdnOutProj(l) => l,
        }
    }

    pub fn parse_module(mod_name: &str) -> Result<Self, String> {
        let mut s = mod_name;
        for pref in [
            "base_model.model.model.language_model.",
            "base_model.model.language_model.",
            "base_model.model.model.",
            "base_model.model.",
            "base_model.",
            "model.language_model.",
            "language_model.model.",
            "model.",
        ] {
            if let Some(rest) = s.strip_prefix(pref) {
                s = rest;
                break;
            }
        }
        let rest = s
            .strip_prefix("layers.")
            .ok_or_else(|| format!("unsupported Qwen4 LoRA module '{}'", mod_name))?;
        let dot = rest
            .find('.')
            .ok_or_else(|| format!("malformed Qwen4 LoRA module '{}'", mod_name))?;
        let layer_idx: usize = rest[..dot]
            .parse()
            .map_err(|_| format!("invalid layer index in '{}'", mod_name))?;
        let tail = &rest[dot + 1..];
        match tail {
            "self_attn.q_proj" => Ok(Self::QsaQ(layer_idx)),
            "self_attn.k_proj" => Ok(Self::QsaK(layer_idx)),
            "self_attn.v_proj" => Ok(Self::QsaV(layer_idx)),
            "self_attn.o_proj" => Ok(Self::QsaO(layer_idx)),
            "mlp.shared_expert.gate_proj" => Ok(Self::SharedGate(layer_idx)),
            "mlp.shared_expert.up_proj" => Ok(Self::SharedUp(layer_idx)),
            "mlp.shared_expert.down_proj" => Ok(Self::SharedDown(layer_idx)),
            "linear_attn.in_proj_qkv" => Ok(Self::GdnInProjQkv(layer_idx)),
            "linear_attn.out_proj" => Ok(Self::GdnOutProj(layer_idx)),
            _ => Err(format!(
                "unsupported Qwen4/Agnes LoRA target '{}' (supported: self_attn.{{q,k,v,o}}_proj, mlp.shared_expert.{{gate,up,down}}_proj, linear_attn.{{in_proj_qkv,out_proj}})",
                mod_name
            )),
        }
    }
}

pub struct ParsedQwen4Adapter {
    pub adapter_dir: PathBuf,
    pub use_rslora: bool,
    pub targets: BTreeMap<Qwen4LoraTarget, Qwen4LoraDelta>,
    pub total_lora_params: usize,
    pub ranks: Vec<usize>,
}

pub struct Qwen4LoraDelta {
    pub rows: usize,
    pub cols: usize,
    pub r: usize,
    pub scale: f32,
    /// `a` stored row-major `[r, cols]` in f32
    pub a: Vec<f32>,
    /// `b` stored row-major `[rows, r]` in f32
    pub b: Vec<f32>,
}

impl Qwen4LoraDelta {
    /// Compute exact FP32 `W_base + scale * (B @ A)` and round IEEE-RNE to BF16 u16!
    pub fn apply_to_bf16(&self, base_bf16: &[u16]) -> Vec<u16> {
        let rows = self.rows;
        let cols = self.cols;
        let r = self.r;
        let scale = self.scale;
        assert_eq!(base_bf16.len(), rows * cols);
        let mut out = vec![0u16; rows * cols];
        out.par_chunks_mut(cols)
            .enumerate()
            .for_each(|(row, dst_row)| {
                let b_row = &self.b[row * r..(row + 1) * r];
                let src_row = &base_bf16[row * cols..(row + 1) * cols];
                for c in 0..cols {
                    let mut acc = 0.0f32;
                    for k in 0..r {
                        acc += b_row[k] * self.a[k * cols + c];
                    }
                    let merged = bf16_u16_to_f32(src_row[c]) + scale * acc;
                    dst_row[c] = f32_to_bf16_u16(merged);
                }
            });
        out
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen4LoraStatus {
    pub loaded: bool,
    pub adapter_dir: Option<String>,
    pub num_targets: usize,
    pub total_lora_params: usize,
    pub ranks: Vec<usize>,
    pub use_rslora: bool,
    pub load_ms: f64,
}

impl Default for Qwen4LoraStatus {
    fn default() -> Self {
        Self {
            loaded: false,
            adapter_dir: None,
            num_targets: 0,
            total_lora_params: 0,
            ranks: Vec::new(),
            use_rslora: false,
            load_ms: 0.0,
        }
    }
}

fn read_tensor_f32(raw: &[u8], meta: &TensorMeta) -> Result<Vec<f32>, String> {
    match meta.dtype.as_str() {
        "F32" => {
            if raw.len() % 4 != 0 {
                return Err("misaligned F32 tensor".into());
            }
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        "BF16" => {
            if raw.len() % 2 != 0 {
                return Err("misaligned BF16 tensor".into());
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| bf16_u16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        "F16" => {
            if raw.len() % 2 != 0 {
                return Err("misaligned F16 tensor".into());
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| f16_u16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        other => Err(format!("unsupported LoRA tensor dtype '{}'", other)),
    }
}

fn f16_u16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn resolve_pattern<T: Copy>(mod_name: &str, pat: &HashMap<String, T>, default: T) -> T {
    if let Some(&v) = pat.get(mod_name) {
        return v;
    }
    let mut best: Option<(usize, T)> = None;
    for (k, &v) in pat {
        if mod_name == k || mod_name.ends_with(&format!(".{}", k)) || mod_name.contains(k.as_str()) {
            if best.map_or(true, |(bl, _)| k.len() > bl) {
                best = Some((k.len(), v));
            }
        }
    }
    best.map(|(_, v)| v).unwrap_or(default)
}

pub fn load_peft_adapter(adapter_dir: &Path) -> Result<ParsedQwen4Adapter, String> {
    let cfg_path = adapter_dir.join("adapter_config.json");
    let st_path = adapter_dir.join("adapter_model.safetensors");
    let cfg_txt = std::fs::read_to_string(&cfg_path)
        .map_err(|e| format!("read {}: {}", cfg_path.display(), e))?;
    let cfg: Qwen4PeftConfig = serde_json::from_str(&cfg_txt)
        .map_err(|e| format!("parse {}: {}", cfg_path.display(), e))?;

    let f = File::open(&st_path).map_err(|e| format!("open {}: {}", st_path.display(), e))?;
    let mmap = unsafe { Mmap::map(&f).map_err(|e| format!("mmap {}: {}", st_path.display(), e))? };
    if mmap.len() < 8 {
        return Err("truncated adapter_model.safetensors".into());
    }
    let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
    let hdr: HashMap<String, serde_json::Value> = serde_json::from_slice(&mmap[8..8 + hdr_len])
        .map_err(|e| format!("parse safetensors header: {}", e))?;
    let data_base = 8 + hdr_len;

    let mut pairs: HashMap<String, (Option<(Vec<f32>, Vec<usize>)>, Option<(Vec<f32>, Vec<usize>)>)> =
        HashMap::new();

    for (k, v) in hdr {
        if k == "__metadata__" {
            continue;
        }
        let meta: TensorMeta = serde_json::from_value(v)
            .map_err(|e| format!("parse tensor meta '{}': {}", k, e))?;
        let raw = &mmap[data_base + meta.data_offsets[0]..data_base + meta.data_offsets[1]];
        let vals = read_tensor_f32(raw, &meta)?;

        let (mod_name, is_a) = if let Some(m) = k
            .strip_suffix(".lora_A.weight")
            .or_else(|| k.strip_suffix(".lora_A.default.weight"))
        {
            (m.to_string(), true)
        } else if let Some(m) = k
            .strip_suffix(".lora_B.weight")
            .or_else(|| k.strip_suffix(".lora_B.default.weight"))
        {
            (m.to_string(), false)
        } else {
            continue;
        };
        let entry = pairs.entry(mod_name).or_insert((None, None));
        if is_a {
            entry.0 = Some((vals, meta.shape));
        } else {
            entry.1 = Some((vals, meta.shape));
        }
    }

    let mut targets = BTreeMap::new();
    let mut total_params = 0usize;
    let mut rank_set = std::collections::BTreeSet::new();

    for (mod_name, (a_opt, b_opt)) in pairs {
        let target = Qwen4LoraTarget::parse_module(&mod_name)?;
        let (a, a_shape) = a_opt.ok_or_else(|| format!("missing lora_A for {}", mod_name))?;
        let (b, b_shape) = b_opt.ok_or_else(|| format!("missing lora_B for {}", mod_name))?;
        if a_shape.len() != 2 || b_shape.len() != 2 {
            return Err(format!("non-2D LoRA tensors for {}", mod_name));
        }
        let (r, cols) = (a_shape[0], a_shape[1]);
        let (rows, rb) = (b_shape[0], b_shape[1]);
        if r != rb {
            return Err(format!("rank mismatch for {}: A={:?}, B={:?}", mod_name, a_shape, b_shape));
        }
        let alpha = resolve_pattern(&mod_name, &cfg.alpha_pattern, cfg.lora_alpha);
        let scale = if cfg.use_rslora {
            alpha / (r as f32).sqrt()
        } else {
            alpha / (r as f32)
        };
        total_params += a.len() + b.len();
        rank_set.insert(r);
        targets.insert(target, Qwen4LoraDelta { rows, cols, r, scale, a, b });
    }

    if targets.is_empty() {
        return Err(format!("no Qwen4 LoRA targets found in {}", st_path.display()));
    }

    Ok(ParsedQwen4Adapter {
        adapter_dir: adapter_dir.to_path_buf(),
        use_rslora: cfg.use_rslora,
        targets,
        total_lora_params: total_params,
        ranks: rank_set.into_iter().collect(),
    })
}

fn target_gpu_slice<'a>(
    st: &'a StageRunner,
    target: Qwen4LoraTarget,
) -> Result<Option<(&'a breadgin_kernels::DeviceBuf, usize, usize)>, String> {
    let layer_idx = target.layer_idx();
    let Some(lw) = st.layers.iter().find(|lw| lw.layer_idx == layer_idx) else {
        return Ok(None);
    };

    match target {
        Qwen4LoraTarget::QsaQ(_) | Qwen4LoraTarget::QsaK(_) | Qwen4LoraTarget::QsaV(_) | Qwen4LoraTarget::QsaO(_) => {
            let qsa = match &lw.attn {
                AttnWeights::Qsa(q) => q,
                _ => return Err(format!("layer {} is not QSA attention", layer_idx)),
            };
            let buf = match target {
                Qwen4LoraTarget::QsaQ(_) => &qsa.q_proj,
                Qwen4LoraTarget::QsaK(_) => &qsa.k_proj,
                Qwen4LoraTarget::QsaV(_) => &qsa.v_proj,
                Qwen4LoraTarget::QsaO(_) => &qsa.o_proj,
                _ => unreachable!(),
            };
            Ok(Some((buf, 0, buf.bytes)))
        }
        Qwen4LoraTarget::GdnInProjQkv(_) | Qwen4LoraTarget::GdnOutProj(_) => {
            let gdn = match &lw.attn {
                AttnWeights::Gdn(g) => g,
                _ => return Err(format!("layer {} is not GDN linear attention", layer_idx)),
            };
            let buf = match target {
                Qwen4LoraTarget::GdnInProjQkv(_) => &gdn.in_proj_qkv,
                Qwen4LoraTarget::GdnOutProj(_) => &gdn.out_proj,
                _ => unreachable!(),
            };
            Ok(Some((buf, 0, buf.bytes)))
        }
        Qwen4LoraTarget::SharedGate(_) | Qwen4LoraTarget::SharedUp(_) | Qwen4LoraTarget::SharedDown(_) => {
            let shared = match &lw.mlp {
                MlpWeights::Moe(m) => &m.shared,
                MlpWeights::Dense(d) => d,
            };
            match target {
                Qwen4LoraTarget::SharedGate(_) => Ok(Some((&shared.gate_up_proj, 0, shared.gate_up_proj.bytes / 2))),
                Qwen4LoraTarget::SharedUp(_) => {
                    let half = shared.gate_up_proj.bytes / 2;
                    Ok(Some((&shared.gate_up_proj, half, half)))
                }
                Qwen4LoraTarget::SharedDown(_) => Ok(Some((&shared.down_proj, 0, shared.down_proj.bytes))),
                _ => unreachable!(),
            }
        }
    }
}

fn download_bf16_slice(buf: &breadgin_kernels::DeviceBuf, byte_off: usize, n_bytes: usize) -> Result<Vec<u16>, String> {
    set_device(buf.dev)?;
    let mut raw = vec![0u8; n_bytes];
    check(
        unsafe {
            breadgin_kernels::breadgin_memcpy_d2h(
                raw.as_mut_ptr() as *mut std::ffi::c_void,
                (buf.as_ptr() as *const u8).add(byte_off) as *const std::ffi::c_void,
                n_bytes,
            )
        },
        "q4_lora_d2h",
    )?;
    Ok(raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn upload_bf16_slice(buf: &breadgin_kernels::DeviceBuf, byte_off: usize, vals: &[u16]) -> Result<(), String> {
    let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 2) };
    buf.copy_from_host_at(byte_off, raw)
}

fn refresh_gdn_int8_if_needed(st: &StageRunner, target: Qwen4LoraTarget) -> Result<(), String> {
    let layer_idx = target.layer_idx();
    let Some(lw) = st.layers.iter().find(|l| l.layer_idx == layer_idx) else {
        return Ok(());
    };
    let AttnWeights::Gdn(g) = &lw.attn else {
        return Ok(());
    };
    let Some(q8) = &g.int8 else {
        return Ok(());
    };
    match target {
        Qwen4LoraTarget::GdnInProjQkv(_) => {
            let n = q8.qkv.bytes / (g.in_proj_qkv.bytes / q8.qkv.bytes).max(1);
            let _ = n;
            // in_proj_qkv is [n_qkv, hidden], qkv_s is [n_qkv, hidden/128] bf16
            let k = (q8.qkv.bytes / (q8.qkv_s.bytes / 2)) * 128;
            let n_rows = q8.qkv.bytes / k;
            check(
                unsafe {
                    breadgin_kernels::breadgin_qgdn_quant_i8(
                        g.in_proj_qkv.as_ptr(),
                        q8.qkv.as_mut_ptr(),
                        q8.qkv_s.as_mut_ptr(),
                        n_rows as i32,
                        k as i32,
                    )
                },
                "q4_lora_requant_gdn_qkv",
            )?;
        }
        Qwen4LoraTarget::GdnOutProj(_) => {
            let k = (q8.out.bytes / (q8.out_s.bytes / 2)) * 128;
            let n_rows = q8.out.bytes / k;
            check(
                unsafe {
                    breadgin_kernels::breadgin_qgdn_quant_i8(
                        g.out_proj.as_ptr(),
                        q8.out.as_mut_ptr(),
                        q8.out_s.as_mut_ptr(),
                        n_rows as i32,
                        k as i32,
                    )
                },
                "q4_lora_requant_gdn_out",
            )?;
        }
        _ => {}
    }
    Ok(())
}

/// Manages reversible in-place BF16 LoRA patching on a single Qwen4 `StageRunner` (1 GPU replica).
pub struct Qwen4LoraState {
    backups: HashMap<Qwen4LoraTarget, Vec<u16>>,
    pub status: Qwen4LoraStatus,
}

impl Default for Qwen4LoraState {
    fn default() -> Self {
        Self {
            backups: HashMap::new(),
            status: Qwen4LoraStatus::default(),
        }
    }
}

impl Qwen4LoraState {
    /// Restore every previously patched matrix back to untouched base weights on GPU.
    pub fn unload(&mut self, st: &StageRunner) -> Result<(), String> {
        set_device(st.dev)?;
        for (&target, base_u16) in &self.backups {
            let Some((buf, off, n_bytes)) = target_gpu_slice(st, target)? else {
                continue;
            };
            if base_u16.len() * 2 != n_bytes {
                return Err(format!("backup size mismatch for {:?}", target));
            }
            upload_bf16_slice(buf, off, base_u16)?;
            refresh_gdn_int8_if_needed(st, target)?;
        }
        sync_device()?;
        self.status = Qwen4LoraStatus::default();
        Ok(())
    }

    /// Apply a parsed PEFT adapter in-place (automatically restoring any previous adapter first).
    /// On multi-stage PP4 pipelines, silently skips targets whose layer lives on another stage.
    pub fn apply(&mut self, st: &StageRunner, adapter: &ParsedQwen4Adapter) -> Result<Qwen4LoraStatus, String> {
        let t0 = Instant::now();
        if self.status.loaded {
            self.unload(st)?;
        }
        set_device(st.dev)?;
        let mut applied_here = 0usize;
        for (&target, delta) in &adapter.targets {
            let Some((buf, off, n_bytes)) = target_gpu_slice(st, target)? else {
                continue;
            };
            let expected_bytes = delta.rows * delta.cols * 2;
            if n_bytes != expected_bytes {
                return Err(format!(
                    "Qwen4/Agnes LoRA shape mismatch for {:?}: adapter [{}x{}] ({} B) != GPU slice {} B",
                    target, delta.rows, delta.cols, expected_bytes, n_bytes
                ));
            }
            if !self.backups.contains_key(&target) {
                let base_u16 = download_bf16_slice(buf, off, n_bytes)?;
                self.backups.insert(target, base_u16);
            }
            let base_u16 = self.backups.get(&target).unwrap();
            let merged_u16 = delta.apply_to_bf16(base_u16);
            upload_bf16_slice(buf, off, &merged_u16)?;
            refresh_gdn_int8_if_needed(st, target)?;
            applied_here += 1;
        }
        sync_device()?;
        let _ = applied_here;
        self.status = Qwen4LoraStatus {
            loaded: true,
            adapter_dir: Some(adapter.adapter_dir.display().to_string()),
            num_targets: adapter.targets.len(),
            total_lora_params: adapter.total_lora_params,
            ranks: adapter.ranks.clone(),
            use_rslora: adapter.use_rslora,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
        Ok(self.status.clone())
    }
}
