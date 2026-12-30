//! Native Rust + SM80/SM120 CUDA LoRA Trainer for Dory 2.0-4B (`Stage 2B`).
//!
//! Runs directly on the live `Dory2GpuModel` weights already resident in VRAM:
//! - Zero Python, zero model reload, zero server restart.
//! - Exact reverse-mode autograd across all 52–124 virtual layers (`k = 1..4`):
//!   `FullAttn` (Causal GQA Flash-style fwd+bwd), `Mlp` (`ReLU^2`), `Gdp` (3-Householder
//!   Tensor-Core Chunked-WY fwd+bwd), `LoopSeam` entry/exit, `StateUpdate`, FiLM + rank-r
//!   loop adapters, and chunked cross-entropy loss (`< 268 MiB` logits VRAM).
//! - Exact FP32 `rsLoRA` master weights + AdamW + global grad-norm clip + live GPU BF16 merge.
//! - Native `4×DP` data-parallel training across all replicas in `Dory2ReplicaPool`.
//! - Exports standard HuggingFace PEFT (`adapter_model.safetensors` + `adapter_config.json`
//!   with `"task_type": "CAUSAL_LM"`).

use crate::dory2::config::{Dory2Config, Dory2LayerKind};
use crate::dory2::lora::Dory2LoraTarget;
use crate::dory2::model::{Dory2GpuMixer, Dory2GpuModel};
use breadgin_kernels as bk;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;

#[inline]
fn ck(rc: i32, op: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("dory2 trainer CUDA op '{}' failed with rc={}", op, rc))
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Dory2TrainConfig {
    #[serde(default = "default_r")]
    pub r: usize,
    #[serde(default = "default_alpha")]
    pub lora_alpha: f32,
    #[serde(default = "default_true")]
    pub use_rslora: bool,
    #[serde(default = "default_lr")]
    pub lr: f32,
    #[serde(default = "default_rec_lr")]
    pub recurrent_lr_scale: f32,
    #[serde(default = "default_wd")]
    pub weight_decay: f32,
    #[serde(default = "default_clip")]
    pub grad_clip: f32,
    #[serde(default = "default_target_mode")]
    pub target_mode: String,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_r() -> usize { 24 }
fn default_alpha() -> f32 { 48.0 }
fn default_true() -> bool { true }
fn default_lr() -> f32 { 6.0e-5 }
fn default_rec_lr() -> f32 { 0.5 }
fn default_wd() -> f32 { 0.01 }
fn default_clip() -> f32 { 1.0 }
fn default_target_mode() -> String { "attn_mlp".to_string() }
fn default_seed() -> u64 { 2026 }

impl Default for Dory2TrainConfig {
    fn default() -> Self {
        Self {
            r: default_r(),
            lora_alpha: default_alpha(),
            use_rslora: true,
            lr: default_lr(),
            recurrent_lr_scale: default_rec_lr(),
            weight_decay: default_wd(),
            grad_clip: default_clip(),
            target_mode: default_target_mode(),
            seed: default_seed(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Dory2TrainSample {
    pub input_ids: Vec<u32>,
    /// Length == `input_ids.len()`, `-100` for masked prompt tokens.
    pub labels: Vec<i32>,
    /// Optional per-token loss weights (length == `input_ids.len()`).
    #[serde(default)]
    pub weights: Option<Vec<f32>>,
    #[serde(default = "default_loops")]
    pub num_loops: usize,
}

fn default_loops() -> usize { 2 }

#[derive(Debug, Clone, Default, Serialize)]
pub struct Dory2TrainStatus {
    pub initialized: bool,
    pub step: usize,
    pub num_targets: usize,
    pub trainable_params: usize,
    pub r: usize,
    pub lora_alpha: f32,
    pub use_rslora: bool,
    pub lr: f32,
    pub last_loss: Option<f32>,
    pub last_grad_norm: Option<f32>,
    pub last_step_ms: Option<f64>,
    pub total_tokens_trained: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Dory2TrainStepReport {
    pub step: usize,
    pub loss: f32,
    pub grad_norm: f32,
    pub num_samples: usize,
    pub total_tokens: usize,
    pub step_ms: f64,
    pub tok_per_sec: f64,
    pub lr: f32,
}

/// GPU-resident FP32 LoRA parameters + untouched BF16 base weight backup for one linear projection.
pub struct Dory2LoraParamGpu {
    pub target: Dory2LoraTarget,
    pub peft_stem: String,
    pub out_dim: usize,
    pub in_dim: usize,
    pub r: usize,
    pub scale: f32,
    pub is_recurrent: bool,
    pub w_base: bk::DeviceBuf,  // [out_dim, in_dim] BF16
    pub a_f32: bk::DeviceBuf,   // [r, in_dim] FP32
    pub b_f32: bk::DeviceBuf,   // [out_dim, r] FP32
    pub a_bf16: bk::DeviceBuf,  // [r, in_dim] BF16
    pub b_bf16: bk::DeviceBuf,  // [out_dim, r] BF16
    pub ga_f32: bk::DeviceBuf,  // [r, in_dim] FP32
    pub gb_f32: bk::DeviceBuf,  // [out_dim, r] FP32
    pub ma_f32: Option<bk::DeviceBuf>,
    pub va_f32: Option<bk::DeviceBuf>,
    pub mb_f32: Option<bk::DeviceBuf>,
    pub vb_f32: Option<bk::DeviceBuf>,
}

/// Target GPU slice inside `Dory2GpuModel` for a `Dory2LoraTarget`.
fn model_target_ptr(model: &Dory2GpuModel, t: Dory2LoraTarget) -> Result<(*mut c_void, usize, usize), String> {
    let cfg = &model.config;
    let h = cfg.hidden_size;
    let row_b = h * 2;
    match t {
        Dory2LoraTarget::AttnQ(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::FullAttn { qkv_proj, .. } => Ok((qkv_proj.ptr, cfg.q_dim(), h)),
            _ => Err(format!("layer {} not FullAttn", p)),
        },
        Dory2LoraTarget::AttnK(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::FullAttn { qkv_proj, .. } => Ok((
                unsafe { (qkv_proj.ptr as *mut u8).add(cfg.q_dim() * row_b) as *mut c_void },
                cfg.kv_dim(),
                h,
            )),
            _ => Err(format!("layer {} not FullAttn", p)),
        },
        Dory2LoraTarget::AttnV(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::FullAttn { qkv_proj, .. } => Ok((
                unsafe { (qkv_proj.ptr as *mut u8).add((cfg.q_dim() + cfg.kv_dim()) * row_b) as *mut c_void },
                cfg.kv_dim(),
                h,
            )),
            _ => Err(format!("layer {} not FullAttn", p)),
        },
        Dory2LoraTarget::AttnO(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::FullAttn { o_proj, .. } => Ok((o_proj.ptr, h, cfg.q_dim())),
            _ => Err(format!("layer {} not FullAttn", p)),
        },
        Dory2LoraTarget::MlpUp(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::Mlp { up_proj, .. } => Ok((up_proj.ptr, cfg.intermediate_size, h)),
            _ => Err(format!("layer {} not Mlp", p)),
        },
        Dory2LoraTarget::MlpDown(p) => match &model.layers[p].mixer {
            Dory2GpuMixer::Mlp { down_proj, .. } => Ok((down_proj.ptr, h, cfg.intermediate_size)),
            _ => Err(format!("layer {} not Mlp", p)),
        },
        other => Err(format!("unsupported trainer LoRA target {:?}", other)),
    }
}

fn peft_stem_for_target(t: Dory2LoraTarget) -> String {
    match t {
        Dory2LoraTarget::AttnQ(p) => format!("base_model.model.model.layers.{}.mixer.q_proj", p),
        Dory2LoraTarget::AttnK(p) => format!("base_model.model.model.layers.{}.mixer.k_proj", p),
        Dory2LoraTarget::AttnV(p) => format!("base_model.model.model.layers.{}.mixer.v_proj", p),
        Dory2LoraTarget::AttnO(p) => format!("base_model.model.model.layers.{}.mixer.o_proj", p),
        Dory2LoraTarget::MlpUp(p) => format!("base_model.model.model.layers.{}.mixer.up_proj", p),
        Dory2LoraTarget::MlpDown(p) => format!("base_model.model.model.layers.{}.mixer.down_proj", p),
        other => format!("unknown.{:?}", other),
    }
}

fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(b.len() / 4);
    for ch in b.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    out
}

/// Per-replica LoRA parameter bank + reusable training scratch.
pub struct Dory2ReplicaTrainer {
    pub dev: i32,
    pub cfg: Dory2TrainConfig,
    pub params: Vec<Dory2LoraParamGpu>,
    pub target_map: HashMap<Dory2LoraTarget, usize>,
    pub is_master: bool,
}

impl Dory2ReplicaTrainer {
    /// Initialize FP32 `rsLoRA` parameters on `model`'s GPU, backing up untouched BF16 base weights.
    /// When `is_master == true`, also allocates FP32 AdamW moment buffers `(m, v)`.
    pub fn init(model: &Dory2GpuModel, cfg: Dory2TrainConfig, is_master: bool) -> Result<Self, String> {
        let dev = model.dev;
        bk::set_device(dev)?;
        model.stream.activate()?;

        let mcfg = &model.config;
        let mut targets = Vec::new();
        for (p, &lt) in mcfg.layer_types.iter().enumerate() {
            match lt {
                Dory2LayerKind::FullAttention => {
                    targets.push(Dory2LoraTarget::AttnQ(p));
                    targets.push(Dory2LoraTarget::AttnK(p));
                    targets.push(Dory2LoraTarget::AttnV(p));
                    targets.push(Dory2LoraTarget::AttnO(p));
                }
                Dory2LayerKind::Mlp if cfg.target_mode != "attn_only" => {
                    targets.push(Dory2LoraTarget::MlpUp(p));
                    targets.push(Dory2LoraTarget::MlpDown(p));
                }
                _ => {}
            }
        }

        let r = cfg.r;
        let scale = if cfg.use_rslora {
            cfg.lora_alpha / (r as f32).sqrt()
        } else {
            cfg.lora_alpha / (r as f32)
        };
        let rec_lo = mcfg.n_input_layers;
        let rec_hi = rec_lo + mcfg.n_recurrent_layers;

        let mut rng = StdRng::seed_from_u64(cfg.seed);
        let mut params = Vec::with_capacity(targets.len());
        let mut target_map = HashMap::with_capacity(targets.len());

        for (idx, t) in targets.into_iter().enumerate() {
            let (live_ptr, out_dim, in_dim) = model_target_ptr(model, t)?;
            let w_bytes = out_dim * in_dim * 2;
            let w_base = bk::DeviceBuf::alloc(dev, w_bytes)?;
            ck(unsafe { bk::breadgin_memcpy_d2d_async(w_base.ptr, live_ptr, w_bytes) }, "backup_w_base")?;

            // Kaiming uniform init for A matching PyTorch PEFT (`bound = 1 / sqrt(in_dim)`), zero for B
            let bound = (1.0f32 / (in_dim as f32)).sqrt();
            let a_host: Vec<f32> = (0..(r * in_dim)).map(|_| rng.gen_range(-bound..bound)).collect();
            let a_f32 = bk::DeviceBuf::from_bytes(dev, &f32_to_bytes(&a_host))?;
            let b_f32 = bk::DeviceBuf::alloc_zeroed(dev, out_dim * r * 4)?;
            let a_bf16 = bk::DeviceBuf::alloc(dev, r * in_dim * 2)?;
            let b_bf16 = bk::DeviceBuf::alloc_zeroed(dev, out_dim * r * 2)?;
            ck(unsafe { bk::breadgin_f32_to_bf16(a_f32.ptr as *const f32, a_bf16.ptr, r * in_dim) }, "init_a_bf16")?;

            let ga_f32 = bk::DeviceBuf::alloc_zeroed(dev, r * in_dim * 4)?;
            let gb_f32 = bk::DeviceBuf::alloc_zeroed(dev, out_dim * r * 4)?;
            let (ma_f32, va_f32, mb_f32, vb_f32) = if is_master {
                (
                    Some(bk::DeviceBuf::alloc_zeroed(dev, r * in_dim * 4)?),
                    Some(bk::DeviceBuf::alloc_zeroed(dev, r * in_dim * 4)?),
                    Some(bk::DeviceBuf::alloc_zeroed(dev, out_dim * r * 4)?),
                    Some(bk::DeviceBuf::alloc_zeroed(dev, out_dim * r * 4)?),
                )
            } else {
                (None, None, None, None)
            };

            let p_layer = match t {
                Dory2LoraTarget::AttnQ(p) | Dory2LoraTarget::AttnK(p) | Dory2LoraTarget::AttnV(p)
                | Dory2LoraTarget::AttnO(p) | Dory2LoraTarget::MlpUp(p) | Dory2LoraTarget::MlpDown(p) => p,
                _ => 0,
            };
            let is_recurrent = p_layer >= rec_lo && p_layer < rec_hi;

            params.push(Dory2LoraParamGpu {
                target: t,
                peft_stem: peft_stem_for_target(t),
                out_dim,
                in_dim,
                r,
                scale,
                is_recurrent,
                w_base,
                a_f32,
                b_f32,
                a_bf16,
                b_bf16,
                ga_f32,
                gb_f32,
                ma_f32,
                va_f32,
                mb_f32,
                vb_f32,
            });
            target_map.insert(t, idx);
        }
        model.stream.sync()?;
        Ok(Self { dev, cfg, params, target_map, is_master })
    }

    pub fn trainable_param_count(&self) -> usize {
        self.params.iter().map(|p| p.r * (p.in_dim + p.out_dim)).sum()
    }

    pub fn zero_grads(&mut self, model: &Dory2GpuModel) -> Result<(), String> {
        bk::set_device(self.dev)?;
        model.stream.activate()?;
        for p in &self.params {
            p.ga_f32.zero()?;
            p.gb_f32.zero()?;
        }
        Ok(())
    }

    /// Sync FP32 `(A, B)` -> BF16 `(a_bf16, b_bf16)` AND merge live BF16 weights into `model`!
    pub fn sync_and_merge_live(&self, model: &Dory2GpuModel) -> Result<(), String> {
        bk::set_device(self.dev)?;
        model.stream.activate()?;
        for p in &self.params {
            ck(unsafe { bk::breadgin_f32_to_bf16(p.a_f32.ptr as *const f32, p.a_bf16.ptr, p.r * p.in_dim) }, "sync_a")?;
            ck(unsafe { bk::breadgin_f32_to_bf16(p.b_f32.ptr as *const f32, p.b_bf16.ptr, p.out_dim * p.r) }, "sync_b")?;
            let (live_ptr, _, _) = model_target_ptr(model, p.target)?;
            ck(
                unsafe {
                    bk::breadgin_lora_merge_bf16(
                        p.w_base.ptr,
                        p.a_f32.ptr as *const f32,
                        p.b_f32.ptr as *const f32,
                        live_ptr,
                        p.out_dim as i32,
                        p.in_dim as i32,
                        p.r as i32,
                        p.scale,
                    )
                },
                "lora_merge_live",
            )?;
        }
        model.stream.sync()?;
        Ok(())
    }

    /// Download all FP32 gradients `(ga, gb)` to host for cross-replica DDP averaging.
    pub fn download_grads_host(&self, model: &Dory2GpuModel) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        bk::set_device(self.dev)?;
        model.stream.sync()?;
        let mut out = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let mut ba = vec![0u8; p.r * p.in_dim * 4];
            let mut bb = vec![0u8; p.out_dim * p.r * 4];
            p.ga_f32.copy_to_host(&mut ba)?;
            p.gb_f32.copy_to_host(&mut bb)?;
            out.push((bytes_to_f32(&ba), bytes_to_f32(&bb)));
        }
        Ok(out)
    }

    /// Master GPU (`is_master == true`): upload averaged grads, clip global norm, step FP32 AdamW,
    /// return `(grad_norm, updated_host_weights)` to broadcast to all replicas!
    pub fn master_adamw_step(
        &mut self,
        model: &Dory2GpuModel,
        avg_grads: &[(Vec<f32>, Vec<f32>)],
        step: usize,
        lr_override: Option<f32>,
    ) -> Result<(f32, Vec<(Vec<f32>, Vec<f32>)>), String> {
        if !self.is_master {
            return Err("master_adamw_step called on non-master replica".into());
        }
        bk::set_device(self.dev)?;
        model.stream.activate()?;

        let mut sq_norm = 0.0f64;
        for (ga, gb) in avg_grads {
            for &x in ga { sq_norm += (x as f64) * (x as f64); }
            for &x in gb { sq_norm += (x as f64) * (x as f64); }
        }
        let grad_norm = sq_norm.sqrt() as f32;
        let grad_scale = if self.cfg.grad_clip > 0.0 && grad_norm > self.cfg.grad_clip {
            self.cfg.grad_clip / (grad_norm + 1e-12)
        } else {
            1.0
        };

        let base_lr = lr_override.unwrap_or(self.cfg.lr);
        let mut updated_weights = Vec::with_capacity(self.params.len());

        for (p, (ga, gb)) in self.params.iter().zip(avg_grads.iter()) {
            p.ga_f32.copy_from_host(&f32_to_bytes(ga))?;
            p.gb_f32.copy_from_host(&f32_to_bytes(gb))?;
            let eff_lr = if p.is_recurrent { base_lr * self.cfg.recurrent_lr_scale } else { base_lr };
            ck(
                unsafe {
                    bk::breadgin_adamw_step_f32(
                        p.a_f32.ptr as *mut f32,
                        p.ga_f32.ptr as *const f32,
                        p.ma_f32.as_ref().unwrap().ptr as *mut f32,
                        p.va_f32.as_ref().unwrap().ptr as *mut f32,
                        p.r * p.in_dim,
                        eff_lr, 0.9, 0.95, 1e-8, self.cfg.weight_decay, grad_scale, step as i32,
                    )
                },
                "adamw_a",
            )?;
            ck(
                unsafe {
                    bk::breadgin_adamw_step_f32(
                        p.b_f32.ptr as *mut f32,
                        p.gb_f32.ptr as *const f32,
                        p.mb_f32.as_ref().unwrap().ptr as *mut f32,
                        p.vb_f32.as_ref().unwrap().ptr as *mut f32,
                        p.out_dim * p.r,
                        eff_lr, 0.9, 0.95, 1e-8, self.cfg.weight_decay, grad_scale, step as i32,
                    )
                },
                "adamw_b",
            )?;
        }
        model.stream.sync()?;

        for p in &self.params {
            let mut ba = vec![0u8; p.r * p.in_dim * 4];
            let mut bb = vec![0u8; p.out_dim * p.r * 4];
            p.a_f32.copy_to_host(&mut ba)?;
            p.b_f32.copy_to_host(&mut bb)?;
            updated_weights.push((bytes_to_f32(&ba), bytes_to_f32(&bb)));
        }
        self.sync_and_merge_live(model)?;
        Ok((grad_norm, updated_weights))
    }

    /// Worker replica: upload master's updated FP32 `(A, B)` and merge live BF16 weights on GPU.
    pub fn apply_master_weights(
        &self,
        model: &Dory2GpuModel,
        weights: &[(Vec<f32>, Vec<f32>)],
    ) -> Result<(), String> {
        bk::set_device(self.dev)?;
        model.stream.activate()?;
        for (p, (wa, wb)) in self.params.iter().zip(weights.iter()) {
            p.a_f32.copy_from_host(&f32_to_bytes(wa))?;
            p.b_f32.copy_from_host(&f32_to_bytes(wb))?;
        }
        self.sync_and_merge_live(model)
    }

    /// Export current FP32 LoRA weights as a standard HuggingFace PEFT adapter directory
    /// (`adapter_model.safetensors` + `adapter_config.json` with `"task_type": "CAUSAL_LM"`).
    pub fn save_peft_adapter(&self, model: &Dory2GpuModel, out_dir: &Path, base_model_id: &str) -> Result<(), String> {
        bk::set_device(self.dev)?;
        model.stream.sync()?;
        std::fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {}", out_dir.display(), e))?;

        // Build safetensors binary manually (zero extra crate dependency, exact safetensors spec!)
        let mut header_map = serde_json::Map::new();
        let mut data_blob: Vec<u8> = Vec::new();
        let mut target_modules: Vec<String> = Vec::new();

        for p in &self.params {
            let mut ba = vec![0u8; p.r * p.in_dim * 4];
            let mut bb = vec![0u8; p.out_dim * p.r * 4];
            p.a_f32.copy_to_host(&mut ba)?;
            p.b_f32.copy_to_host(&mut bb)?;

            let name_a = format!("{}.lora_A.weight", p.peft_stem);
            let off_a0 = data_blob.len();
            data_blob.extend_from_slice(&ba);
            let off_a1 = data_blob.len();
            header_map.insert(
                name_a,
                serde_json::json!({
                    "dtype": "F32",
                    "shape": [p.r, p.in_dim],
                    "data_offsets": [off_a0, off_a1],
                }),
            );

            let name_b = format!("{}.lora_B.weight", p.peft_stem);
            let off_b0 = data_blob.len();
            data_blob.extend_from_slice(&bb);
            let off_b1 = data_blob.len();
            header_map.insert(
                name_b,
                serde_json::json!({
                    "dtype": "F32",
                    "shape": [p.out_dim, p.r],
                    "data_offsets": [off_b0, off_b1],
                }),
            );

            let short_mod = p.peft_stem.strip_prefix("base_model.model.model.layers.").unwrap_or(&p.peft_stem);
            target_modules.push(short_mod.to_string());
        }

        let header_json = serde_json::to_string(&serde_json::Value::Object(header_map))
            .map_err(|e| format!("serialize safetensors header: {}", e))?;
        let mut header_bytes = header_json.into_bytes();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let header_len = (header_bytes.len() as u64).to_le_bytes();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data_blob.len());
        file_bytes.extend_from_slice(&header_len);
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data_blob);
        std::fs::write(out_dir.join("adapter_model.safetensors"), &file_bytes)
            .map_err(|e| format!("write adapter_model.safetensors: {}", e))?;

        let acfg = serde_json::json!({
            "base_model_name_or_path": base_model_id,
            "bias": "none",
            "fan_in_fan_out": false,
            "inference_mode": true,
            "lora_alpha": self.cfg.lora_alpha,
            "lora_dropout": 0.0,
            "peft_type": "LORA",
            "r": self.cfg.r,
            "target_modules": target_modules,
            "task_type": "CAUSAL_LM",
            "use_rslora": self.cfg.use_rslora,
        });
        std::fs::write(
            out_dir.join("adapter_config.json"),
            serde_json::to_string_pretty(&acfg).unwrap() + "\n",
        )
        .map_err(|e| format!("write adapter_config.json: {}", e))?;
        Ok(())
    }

    /// Run exact forward + backward for ONE sample on `model`, accumulating LoRA gradients `(ga_f32, gb_f32)`
    /// scaled by `loss_scale` (e.g. `1.0 / grad_accum`). Returns weighted NLL loss on active tokens.
    pub fn forward_backward_sample(
        &self,
        model: &Dory2GpuModel,
        sample: &Dory2TrainSample,
        loss_scale: f32,
    ) -> Result<f32, String> {
        let dev = self.dev;
        bk::set_device(dev)?;
        model.stream.activate()?;

        let cfg = &model.config;
        let s = sample.input_ids.len();
        if s < 2 || sample.labels.len() != s {
            return Err(format!("invalid sample length s={} labels={}", s, sample.labels.len()));
        }
        let k_loops = sample.num_loops.clamp(1, 4);
        let h = cfg.hidden_size;
        let h_i = h as i32;
        let s_i = s as i32;
        let s_pad = ((s + 15) / 16) * 16;
        let s_pad_i = s_pad as i32;
        let n_chunks = s_pad / 16;
        let inter = cfg.intermediate_size;
        let r_max = self.cfg.r.max(cfg.loop_adapter_rank).max(1);
        let m_hh = cfg.linear_num_householder;
        let hv = cfg.linear_num_value_heads;
        let dv = cfg.linear_value_head_dim;
        let hk = cfg.linear_num_key_heads;
        let dk = cfg.linear_key_head_dim;
        let vd = cfg.gdp_value_dim();
        let cd = cfg.gdp_conv_dim();
        let gdp_in_dim = cfg.gdp_in_proj_dim();
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let qkv_dim = q_dim + 2 * kv_dim;
        let nq = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;

        // Allocate compact per-layer checkpoint buffers + reusable single-layer working scratch
        let n_in = cfg.n_input_layers;
        let n_rec = cfg.n_recurrent_layers;
        let n_out = cfg.n_output_layers;
        let total_vlayers = n_in + k_loops * n_rec + n_out;
        let sh_bytes = s * h * 2;

        let mut x_ckpts = Vec::with_capacity(total_vlayers);
        for _ in 0..total_vlayers {
            x_ckpts.push(bk::DeviceBuf::alloc(dev, sh_bytes)?);
        }
        let h_in_saved = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let mut state_pre_loops = Vec::with_capacity(k_loops);
        let mut x_cur_loops = Vec::with_capacity(k_loops);
        for _ in 0..k_loops {
            state_pre_loops.push(bk::DeviceBuf::alloc(dev, sh_bytes)?);
            x_cur_loops.push(bk::DeviceBuf::alloc(dev, sh_bytes)?);
        }
        let x_pre_norm_f = bk::DeviceBuf::alloc(dev, sh_bytes)?;

        // Single-layer reusable working scratch
        let x_cur = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let state_buf = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let loop_in_buf = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let su_logits = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let norm_buf = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let y0_buf = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let branch_buf = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let ad_mid = bk::DeviceBuf::alloc(dev, s * r_max * 2)?;
        let lora_h = bk::DeviceBuf::alloc(dev, s * self.cfg.r * 2)?;
        let lora_dh = bk::DeviceBuf::alloc(dev, s * self.cfg.r * 2)?;

        let mlp_pre = bk::DeviceBuf::alloc(dev, s * inter * 2)?;
        let mlp_act = bk::DeviceBuf::alloc(dev, s * inter * 2)?;
        let dmlp_buf = bk::DeviceBuf::alloc(dev, s * inter * 2)?;

        let gqa_qkv = bk::DeviceBuf::alloc(dev, s * qkv_dim * 2)?;
        let gqa_q = bk::DeviceBuf::alloc(dev, s * q_dim * 2)?;
        let gqa_k = bk::DeviceBuf::alloc(dev, s * kv_dim * 2)?;
        let gqa_v = bk::DeviceBuf::alloc(dev, s * kv_dim * 2)?;
        let gqa_o = bk::DeviceBuf::alloc(dev, s * q_dim * 2)?;
        let gqa_lse = bk::DeviceBuf::alloc(dev, nq * s * 4)?;
        let gqa_dsc = bk::DeviceBuf::alloc(dev, nq * s * 4)?;
        let dgqa_o = bk::DeviceBuf::alloc(dev, s * q_dim * 2)?;
        let dgqa_q = bk::DeviceBuf::alloc(dev, s * q_dim * 2)?;
        let dgqa_k = bk::DeviceBuf::alloc(dev, s * kv_dim * 2)?;
        let dgqa_v = bk::DeviceBuf::alloc(dev, s * kv_dim * 2)?;
        let dgqa_qkv = bk::DeviceBuf::alloc(dev, s * qkv_dim * 2)?;

        let gdp_fused = bk::DeviceBuf::alloc(dev, s * gdp_in_dim * 2)?;
        let gdp_z = bk::DeviceBuf::alloc(dev, s * vd * 2)?;
        let gdp_conv_in = bk::DeviceBuf::alloc(dev, s * cd * 2)?;
        let gdp_conv_out = bk::DeviceBuf::alloc(dev, s * cd * 2)?;
        let gdp_conv_state = bk::DeviceBuf::alloc_zeroed(dev, cd * cfg.linear_conv_kernel_dim * 2)?;
        let gdp_b_raw = bk::DeviceBuf::alloc(dev, s * m_hh * hv * 2)?;
        let gdp_a_raw = bk::DeviceBuf::alloc(dev, s * hv * 2)?;
        // Padded GDP tensors (zeroed so tail [s..s_pad) is strictly 0!)
        let gdp_v = bk::DeviceBuf::alloc_zeroed(dev, s_pad * hv * m_hh * dv * 2)?;
        let gdp_k = bk::DeviceBuf::alloc_zeroed(dev, s_pad * hv * m_hh * dk * 2)?;
        let gdp_q = bk::DeviceBuf::alloc_zeroed(dev, s_pad * hv * dk * 2)?;
        let gdp_g = bk::DeviceBuf::alloc_zeroed(dev, s_pad * hv * 4)?;
        let gdp_beta = bk::DeviceBuf::alloc_zeroed(dev, s_pad * hv * m_hh * 4)?;
        let gdp_o = bk::DeviceBuf::alloc_zeroed(dev, s_pad * vd * 2)?;
        let gdp_norm_o = bk::DeviceBuf::alloc(dev, s * vd * 2)?;
        let gdp_s_ckpt = bk::DeviceBuf::alloc(dev, n_chunks * hv * dv * dk * 2)?;

        let mut wy_bytes = 0usize;
        let mut du_bytes = 0usize;
        let mut part_bytes = 0usize;
        let mut chunk_toks = 0i32;
        unsafe {
            bk::breadgin_gdp_wy_scratch_sizes(
                hv as i32, s_pad_i, dk as i32, dv as i32, m_hh as i32,
                &mut wy_bytes, &mut du_bytes, &mut part_bytes, &mut chunk_toks,
            );
        }
        let gdp_wy = bk::DeviceBuf::alloc(dev, wy_bytes.max(16))?;
        let gdp_du = bk::DeviceBuf::alloc(dev, du_bytes.max(16))?;
        let gdp_part = bk::DeviceBuf::alloc(dev, part_bytes.max(16))?;
        let dgdp_norm_o = bk::DeviceBuf::alloc(dev, s * vd * 2)?;
        let dgdp_o = bk::DeviceBuf::alloc_zeroed(dev, s_pad * vd * 2)?;
        let dgdp_z = bk::DeviceBuf::alloc(dev, s * vd * 2)?;
        let dgdp_q = bk::DeviceBuf::alloc(dev, s_pad * hv * dk * 2)?;
        let dgdp_k = bk::DeviceBuf::alloc(dev, s_pad * hv * m_hh * dk * 2)?;
        let dgdp_v = bk::DeviceBuf::alloc(dev, s_pad * hv * m_hh * dv * 2)?;
        let dgdp_g = bk::DeviceBuf::alloc(dev, s_pad * hv * 4)?;
        let dgdp_beta = bk::DeviceBuf::alloc(dev, s_pad * hv * m_hh * 4)?;
        let dgdp_conv_out = bk::DeviceBuf::alloc(dev, s * cd * 2)?;
        let dgdp_conv_in = bk::DeviceBuf::alloc(dev, s * cd * 2)?;
        let dgdp_a_raw = bk::DeviceBuf::alloc(dev, s * hv * 2)?;
        let dgdp_b_raw = bk::DeviceBuf::alloc(dev, s * m_hh * hv * 2)?;
        let dgdp_fused = bk::DeviceBuf::alloc(dev, s * gdp_in_dim * 2)?;

        // Helper closure: linear forward `Y = X @ W_base^T (+ scale * (X @ A^T) @ B^T)`
        let lora_lin_fwd = |t_opt: Option<Dory2LoraTarget>, w_fallback: *const c_void, x_ptr: *const c_void, y_ptr: *mut c_void, out_d: i32, in_d: i32| -> Result<(), String> {
            let p_opt = t_opt.and_then(|t| self.target_map.get(&t).map(|&i| &self.params[i]));
            let w_ptr = p_opt.map(|p| p.w_base.ptr as *const c_void).unwrap_or(w_fallback);
            ck(unsafe { bk::breadgin_linear_bf16(model.cublas.raw, x_ptr, w_ptr, y_ptr, s_i, out_d, in_d) }, "lin_fwd")?;
            if let Some(p) = p_opt {
                let r_i = p.r as i32;
                ck(unsafe { bk::breadgin_gemm_bf16_nt(model.cublas.raw, x_ptr, p.a_bf16.ptr, lora_h.ptr, s_i, r_i, in_d, 1.0, 0.0) }, "lora_fwd_a")?;
                ck(unsafe { bk::breadgin_gemm_bf16_nt(model.cublas.raw, lora_h.ptr, p.b_bf16.ptr, y_ptr, s_i, out_d, r_i, p.scale, 1.0) }, "lora_fwd_b")?;
            }
            Ok(())
        };

        // Helper closure: linear backward `dX (+)= dY @ W_base (+ LoRA dA, dB, dX)`
        let lora_lin_bwd = |t_opt: Option<Dory2LoraTarget>, w_fallback: *const c_void, x_ptr: *const c_void, dy_ptr: *const c_void, dx_ptr: *mut c_void, out_d: i32, in_d: i32, acc_dx: bool| -> Result<(), String> {
            let p_opt = t_opt.and_then(|t| self.target_map.get(&t).map(|&i| &self.params[i]));
            let w_ptr = p_opt.map(|p| p.w_base.ptr as *const c_void).unwrap_or(w_fallback);
            let beta = if acc_dx { 1.0f32 } else { 0.0f32 };
            ck(unsafe { bk::breadgin_gemm_bf16_nn(model.cublas.raw, dy_ptr, w_ptr, dx_ptr, s_i, in_d, out_d, 1.0, beta) }, "lin_bwd_dx")?;
            if let Some(p) = p_opt {
                let r_i = p.r as i32;
                ck(unsafe { bk::breadgin_gemm_bf16_nt(model.cublas.raw, x_ptr, p.a_bf16.ptr, lora_h.ptr, s_i, r_i, in_d, 1.0, 0.0) }, "lora_bwd_h")?;
                ck(unsafe { bk::breadgin_gemm_bf16_tn_f32(model.cublas.raw, dy_ptr, lora_h.ptr, p.gb_f32.ptr as *mut f32, out_d, r_i, s_i, p.scale, 1.0) }, "lora_bwd_db")?;
                ck(unsafe { bk::breadgin_gemm_bf16_nn(model.cublas.raw, dy_ptr, p.b_bf16.ptr, lora_dh.ptr, s_i, r_i, out_d, 1.0, 0.0) }, "lora_bwd_dh")?;
                ck(unsafe { bk::breadgin_gemm_bf16_tn_f32(model.cublas.raw, lora_dh.ptr, x_ptr, p.ga_f32.ptr as *mut f32, r_i, in_d, s_i, p.scale, 1.0) }, "lora_bwd_da")?;
                ck(unsafe { bk::breadgin_gemm_bf16_nn(model.cublas.raw, lora_dh.ptr, p.a_bf16.ptr, dx_ptr, s_i, in_d, r_i, p.scale, 1.0) }, "lora_bwd_dx")?;
            }
            Ok(())
        };

        // Helper: sublayer forward (reused in both initial forward pass and single-layer backward recompute!)
        let run_sublayer_fwd = |p: usize, cond_row: Option<usize>, x_in_ptr: *const c_void, x_out_ptr: *mut c_void, save_for_bwd: bool| -> Result<(), String> {
            let layer = &model.layers[p];
            // 1. Pre-norm (+ optional FiLM + rank-r loop adapter) -> norm_buf
            if let (Some(c), Some(row)) = (&layer.cond, cond_row) {
                ck(unsafe {
                    bk::dory2_rmsnorm_film_bf16(x_in_ptr, layer.norm.ptr, c.scale_ptr(row), c.shift_ptr(row), y0_buf.ptr, s_i, h_i, cfg.rms_norm_eps)
                }, "tr_rmsnorm_film")?;
                ck(unsafe { bk::breadgin_memcpy_d2d_async(norm_buf.ptr, y0_buf.ptr, sh_bytes) }, "tr_cp_y0")?;
                if let (Some(ad_down), Some(ad_up)) = (&c.adapter_down, &c.adapter_up) {
                    let r_ad = cfg.loop_adapter_rank as i32;
                    ck(unsafe { bk::breadgin_linear_bf16(model.cublas.raw, y0_buf.ptr, ad_down.ptr, ad_mid.ptr, s_i, r_ad, h_i) }, "tr_ad_down")?;
                    ck(unsafe { bk::dory2_vec_mul_row_bf16(ad_mid.ptr, c.adapter_gate_ptr(row), ad_mid.ptr, s_i, r_ad) }, "tr_ad_gate")?;
                    ck(unsafe { bk::breadgin_linear_bf16(model.cublas.raw, ad_mid.ptr, ad_up.ptr, branch_buf.ptr, s_i, h_i, r_ad) }, "tr_ad_up")?;
                    ck(unsafe { bk::dory2_add_bf16(norm_buf.ptr, branch_buf.ptr, norm_buf.ptr, s_i * h_i) }, "tr_ad_add")?;
                }
            } else {
                ck(unsafe { bk::breadgin_rmsnorm_bf16(x_in_ptr, layer.norm.ptr, norm_buf.ptr, s_i, h_i, cfg.rms_norm_eps) }, "tr_rmsnorm")?;
            }

            // 2. Mixer -> branch_buf
            match &layer.mixer {
                Dory2GpuMixer::Mlp { up_proj, down_proj } => {
                    lora_lin_fwd(Some(Dory2LoraTarget::MlpUp(p)), up_proj.ptr, norm_buf.ptr, mlp_pre.ptr, inter as i32, h_i)?;
                    ck(unsafe { bk::dory2_relu2_bf16(mlp_pre.ptr, mlp_act.ptr, s_i * (inter as i32)) }, "tr_relu2")?;
                    lora_lin_fwd(Some(Dory2LoraTarget::MlpDown(p)), down_proj.ptr, mlp_act.ptr, branch_buf.ptr, h_i, inter as i32)?;
                }
                Dory2GpuMixer::FullAttn { qkv_proj, o_proj } => {
                    // Run Q, K, V projections cleanly (base fused QKV + per-slice LoRA!)
                    let q_p = self.target_map.get(&Dory2LoraTarget::AttnQ(p)).map(|&i| &self.params[i]);
                    let k_p = self.target_map.get(&Dory2LoraTarget::AttnK(p)).map(|&i| &self.params[i]);
                    let v_p = self.target_map.get(&Dory2LoraTarget::AttnV(p)).map(|&i| &self.params[i]);
                    if let (Some(qp), Some(kp), Some(vp)) = (q_p, k_p, v_p) {
                        lora_lin_fwd(Some(Dory2LoraTarget::AttnQ(p)), qp.w_base.ptr, norm_buf.ptr, gqa_q.ptr, q_dim as i32, h_i)?;
                        lora_lin_fwd(Some(Dory2LoraTarget::AttnK(p)), kp.w_base.ptr, norm_buf.ptr, gqa_k.ptr, kv_dim as i32, h_i)?;
                        lora_lin_fwd(Some(Dory2LoraTarget::AttnV(p)), vp.w_base.ptr, norm_buf.ptr, gqa_v.ptr, kv_dim as i32, h_i)?;
                    } else {
                        ck(unsafe { bk::breadgin_linear_bf16(model.cublas.raw, norm_buf.ptr, qkv_proj.ptr, gqa_qkv.ptr, s_i, qkv_dim as i32, h_i) }, "tr_qkv")?;
                        ck(unsafe { bk::dory2_split_gqa_qkv_append_bf16(gqa_qkv.ptr, gqa_q.ptr, gqa_k.ptr, gqa_v.ptr, s_i, 0, q_dim as i32, kv_dim as i32) }, "tr_qkv_split")?;
                    }
                    let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
                    ck(unsafe {
                        bk::breadgin_causal_gqa_attn_fwd_bf16(gqa_q.ptr, gqa_k.ptr, gqa_v.ptr, gqa_o.ptr, gqa_lse.ptr as *mut f32, s_i, nq as i32, nkv as i32, attn_scale)
                    }, "tr_gqa_fwd")?;
                    lora_lin_fwd(Some(Dory2LoraTarget::AttnO(p)), o_proj.ptr, gqa_o.ptr, branch_buf.ptr, h_i, q_dim as i32)?;
                }
                Dory2GpuMixer::Gdp { in_proj, conv1d, neg_exp_a, dt_bias, norm, out_proj } => {
                    ck(unsafe { bk::breadgin_linear_bf16(model.cublas.raw, norm_buf.ptr, in_proj.ptr, gdp_fused.ptr, s_i, gdp_in_dim as i32, h_i) }, "tr_gdp_in")?;
                    ck(unsafe {
                        bk::dory2_split_gdp_in_bf16(gdp_fused.ptr, gdp_z.ptr, gdp_conv_in.ptr, gdp_b_raw.ptr, gdp_a_raw.ptr, s_i, vd as i32, cd as i32, (m_hh * hv) as i32, hv as i32)
                    }, "tr_gdp_split")?;
                    ck(unsafe {
                        bk::dory2_gdp_gates_f32(gdp_a_raw.ptr, gdp_b_raw.ptr, neg_exp_a.ptr as *const f32, dt_bias.ptr as *const f32, gdp_g.ptr as *mut f32, gdp_beta.ptr as *mut f32, s_i, hv as i32, m_hh as i32)
                    }, "tr_gdp_gates")?;
                    gdp_conv_state.zero()?;
                    ck(unsafe {
                        bk::nemochonk_causal_conv1d_silu_k4_prefill_bf16(gdp_conv_in.ptr, conv1d.ptr, gdp_conv_state.ptr, gdp_conv_out.ptr, s_i, cd as i32)
                    }, "tr_gdp_conv")?;
                    ck(unsafe {
                        bk::breadgin_dory2_gdp_unpack_rep_bf16(gdp_conv_out.ptr, gdp_v.ptr, gdp_k.ptr, gdp_q.ptr, s_i, m_hh as i32, hv as i32, dv as i32, hk as i32, dk as i32)
                    }, "tr_gdp_unpack")?;
                    ck(unsafe {
                        bk::breadgin_gdp_wy_fwd_bf16(gdp_q.ptr, gdp_k.ptr, gdp_v.ptr, gdp_g.ptr as *const f32, gdp_beta.ptr as *const f32, gdp_wy.ptr, gdp_s_ckpt.ptr, gdp_o.ptr, s_pad_i, hv as i32, dk as i32, dv as i32, m_hh as i32)
                    }, "tr_gdp_wy_fwd")?;
                    ck(unsafe {
                        bk::nemochonk_rmsnorm_gated_mamba2_bf16(gdp_o.ptr, gdp_z.ptr, norm.ptr, gdp_norm_o.ptr, s_i, hk as i32, (vd / hk) as i32, cfg.rms_norm_eps)
                    }, "tr_gdp_norm")?;
                    ck(unsafe { bk::breadgin_linear_bf16(model.cublas.raw, gdp_norm_o.ptr, out_proj.ptr, branch_buf.ptr, s_i, h_i, vd as i32) }, "tr_gdp_out")?;
                }
            }

            // 3. Residual (+ optional gate) -> x_out_ptr
            if !save_for_bwd {
                let gate_ptr = match (&layer.cond, cond_row) {
                    (Some(c), Some(row)) => c.gate_ptr(row),
                    _ => std::ptr::null(),
                };
                ck(unsafe { bk::dory2_residual_gate_add_bf16(x_in_ptr, branch_buf.ptr, gate_ptr, x_out_ptr, s_i, h_i) }, "tr_res_add")?;
            }
            Ok(())
        };

        // ====================================================================
        // FORWARD PASS (saving ONLY per-layer input checkpoints!)
        // ====================================================================
        let mut tok_bytes = Vec::with_capacity(s * 4);
        for &id in &sample.input_ids { tok_bytes.extend_from_slice(&(id as i32).to_le_bytes()); }
        let d_tok_ids = bk::DeviceBuf::from_bytes(dev, &tok_bytes)?;
        ck(unsafe { bk::dory2_embed_lookup_bf16(model.embed_tokens.ptr, d_tok_ids.ptr as *const i32, x_cur.ptr, s_i, h_i) }, "tr_embed")?;

        let mut vstep = 0usize;
        for p in 0..n_in {
            ck(unsafe { bk::breadgin_memcpy_d2d_async(x_ckpts[vstep].ptr, x_cur.ptr, sh_bytes) }, "ckpt_in")?;
            run_sublayer_fwd(p, None, x_ckpts[vstep].ptr, x_cur.ptr, false)?;
            vstep += 1;
        }
        ck(unsafe { bk::breadgin_memcpy_d2d_async(h_in_saved.ptr, x_cur.ptr, sh_bytes) }, "save_hin")?;
        ck(unsafe { bk::breadgin_memcpy_d2d_async(state_buf.ptr, x_cur.ptr, sh_bytes) }, "init_state")?;

        let rec_start = n_in;
        let rec_end = n_in + n_rec;
        for loop_idx in 0..k_loops {
            let row = Dory2Config::loop_table_row(k_loops, loop_idx);
            ck(unsafe { bk::breadgin_memcpy_d2d_async(state_pre_loops[loop_idx].ptr, state_buf.ptr, sh_bytes) }, "save_st_pre")?;
            ck(unsafe { bk::dory2_add_bf16(state_buf.ptr, h_in_saved.ptr, loop_in_buf.ptr, s_i * h_i) }, "tr_loop_in")?;
            if loop_idx > 0 {
                ck(unsafe {
                    bk::dory2_seam_entry_bf16(
                        loop_in_buf.ptr, h_in_saved.ptr, model.entry_norm.ptr,
                        model.seam_table.entry_scale_ptr(row), model.seam_table.entry_shift_ptr(row),
                        model.seam_table.input_mix_ptr(row), x_cur.ptr, s_i, h_i, cfg.rms_norm_eps,
                    )
                }, "tr_seam_entry")?;
            } else {
                ck(unsafe { bk::breadgin_memcpy_d2d_async(x_cur.ptr, loop_in_buf.ptr, sh_bytes) }, "tr_loop0_x")?;
            }
            for p in rec_start..rec_end {
                ck(unsafe { bk::breadgin_memcpy_d2d_async(x_ckpts[vstep].ptr, x_cur.ptr, sh_bytes) }, "ckpt_rec")?;
                run_sublayer_fwd(p, Some(row), x_ckpts[vstep].ptr, x_cur.ptr, false)?;
                vstep += 1;
            }
            ck(unsafe { bk::breadgin_memcpy_d2d_async(x_cur_loops[loop_idx].ptr, x_cur.ptr, sh_bytes) }, "save_x_cur_loop")?;
            ck(unsafe { bk::breadgin_linear_bf16(model.cublas.raw, loop_in_buf.ptr, model.state_update_w.ptr, su_logits.ptr, s_i, h_i, h_i) }, "tr_su_proj")?;
            ck(unsafe {
                bk::dory2_state_update_exit_bf16(
                    state_buf.ptr, x_cur.ptr, su_logits.ptr, model.state_update_b.ptr,
                    model.state_alpha_sp_f32.ptr as *const f32, model.seam_table.exit_gate_ptr(row),
                    state_buf.ptr, s_i, h_i,
                )
            }, "tr_su_exit")?;
        }

        let out_row = Dory2Config::loop_table_row(k_loops, k_loops);
        ck(unsafe { bk::breadgin_memcpy_d2d_async(x_cur.ptr, state_buf.ptr, sh_bytes) }, "init_out")?;
        for p in rec_end..cfg.num_hidden_layers {
            ck(unsafe { bk::breadgin_memcpy_d2d_async(x_ckpts[vstep].ptr, x_cur.ptr, sh_bytes) }, "ckpt_out")?;
            run_sublayer_fwd(p, Some(out_row), x_ckpts[vstep].ptr, x_cur.ptr, false)?;
            vstep += 1;
        }
        ck(unsafe { bk::breadgin_memcpy_d2d_async(x_pre_norm_f.ptr, x_cur.ptr, sh_bytes) }, "save_pre_norm_f")?;
        ck(unsafe { bk::breadgin_rmsnorm_bf16(x_pre_norm_f.ptr, model.norm_f.ptr, norm_buf.ptr, s_i, h_i, cfg.rms_norm_eps) }, "tr_norm_f")?;

        // ====================================================================
        // CHUNKED CROSS-ENTROPY LOSS + LM_HEAD BACKWARD (`512`-tok slices!)
        // ====================================================================
        let s_shift = s - 1;
        let mut y_shift = Vec::with_capacity(s_shift);
        let mut w_shift = Vec::with_capacity(s_shift);
        let mut w_sum = 0.0f64;
        for i in 0..s_shift {
            let lbl = sample.labels[i + 1];
            let valid = lbl >= 0 && (lbl as usize) < cfg.vocab_size;
            let wt = if valid {
                sample.weights.as_ref().map(|ws| ws[i + 1]).unwrap_or(1.0)
            } else {
                0.0
            };
            y_shift.push(if valid { lbl } else { -100 });
            w_shift.push(wt);
            w_sum += wt as f64;
        }
        if w_sum <= 0.0 {
            return Ok(0.0);
        }
        let inv_w = (loss_scale as f64 / w_sum) as f32;
        let w_scaled: Vec<f32> = w_shift.iter().map(|&w| w * inv_w).collect();

        let dx_cur = bk::DeviceBuf::alloc_zeroed(dev, sh_bytes)?;
        let dx_tmp = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let dbranch = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let dnorm = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let dnorm_f = bk::DeviceBuf::alloc_zeroed(dev, sh_bytes)?;

        let ce_chunk = 512usize.min(s_shift);
        let v_size = cfg.vocab_size;
        let ce_logits = bk::DeviceBuf::alloc(dev, ce_chunk * v_size * 2)?;
        let ce_nll = bk::DeviceBuf::alloc(dev, ce_chunk * 4)?;
        let mut weighted_nll_sum = 0.0f64;

        let mut c0 = 0usize;
        while c0 < s_shift {
            let c_len = (s_shift - c0).min(ce_chunk);
            let h_ptr = unsafe { (norm_buf.ptr as *const u8).add(c0 * h * 2) as *const c_void };
            ck(unsafe { bk::breadgin_linear_bf16(model.cublas.raw, h_ptr, model.lm_head_ptr(), ce_logits.ptr, c_len as i32, v_size as i32, h_i) }, "ce_lm_fwd")?;

            let mut lbl_b = Vec::with_capacity(c_len * 4);
            for &l in &y_shift[c0..c0 + c_len] { lbl_b.extend_from_slice(&l.to_le_bytes()); }
            let d_lbl = bk::DeviceBuf::from_bytes(dev, &lbl_b)?;
            let d_wt = bk::DeviceBuf::from_bytes(dev, &f32_to_bytes(&w_scaled[c0..c0 + c_len]))?;

            ck(unsafe {
                bk::breadgin_ce_loss_bwd_logits_bf16(ce_logits.ptr, d_lbl.ptr as *const i32, d_wt.ptr as *const f32, ce_nll.ptr as *mut f32, c_len as i32, v_size as i32)
            }, "ce_loss_bwd")?;

            let mut nll_b = vec![0u8; c_len * 4];
            model.stream.sync()?;
            ce_nll.copy_to_host(&mut nll_b)?;
            let nll_h = bytes_to_f32(&nll_b);
            for j in 0..c_len {
                weighted_nll_sum += (nll_h[j] as f64) * (w_shift[c0 + j] as f64);
            }

            let dh_ptr = unsafe { (dnorm_f.ptr as *mut u8).add(c0 * h * 2) as *mut c_void };
            ck(unsafe { bk::breadgin_gemm_bf16_nn(model.cublas.raw, ce_logits.ptr, model.lm_head_ptr(), dh_ptr, c_len as i32, h_i, v_size as i32, 1.0, 0.0) }, "ce_lm_bwd")?;
            c0 += c_len;
        }
        let loss_val = (weighted_nll_sum / w_sum) as f32;

        // Backward through final RMSNorm -> dx_cur
        ck(unsafe { bk::breadgin_rmsnorm_bwd_bf16(dnorm_f.ptr, x_pre_norm_f.ptr, model.norm_f.ptr, dx_cur.ptr, s_i, h_i, cfg.rms_norm_eps, 0) }, "bwd_norm_f")?;

        // Helper: single-sublayer exact backward (`dx_cur` in-place: dX_out -> dX_in!)
        let run_sublayer_bwd = |p: usize, cond_row: Option<usize>, x_in_ptr: *const c_void| -> Result<(), String> {
            // Recompute this single sublayer's forward activations into working scratch
            run_sublayer_fwd(p, cond_row, x_in_ptr, std::ptr::null_mut(), true)?;

            let layer = &model.layers[p];
            // 1. Residual (+ optional gate) backward: dX_in_accum = dx_cur, dBranch = dx_cur * gate
            if let (Some(c), Some(row)) = (&layer.cond, cond_row) {
                ck(unsafe { bk::breadgin_gated_res_bwd_bf16(dx_cur.ptr, c.gate_ptr(row), std::ptr::null_mut(), dbranch.ptr, s_i, h_i, 0) }, "bwd_res_gate")?;
            } else {
                ck(unsafe { bk::breadgin_memcpy_d2d_async(dbranch.ptr, dx_cur.ptr, sh_bytes) }, "bwd_res_cp")?;
            }

            // 2. Mixer backward: dbranch -> dnorm
            match &layer.mixer {
                Dory2GpuMixer::Mlp { up_proj, down_proj } => {
                    lora_lin_bwd(Some(Dory2LoraTarget::MlpDown(p)), down_proj.ptr, mlp_act.ptr, dbranch.ptr, dmlp_buf.ptr, h_i, inter as i32, false)?;
                    ck(unsafe { bk::breadgin_relu2_bwd_bf16(dmlp_buf.ptr, mlp_pre.ptr, dmlp_buf.ptr, s * inter) }, "bwd_relu2")?;
                    lora_lin_bwd(Some(Dory2LoraTarget::MlpUp(p)), up_proj.ptr, norm_buf.ptr, dmlp_buf.ptr, dnorm.ptr, inter as i32, h_i, false)?;
                }
                Dory2GpuMixer::FullAttn { qkv_proj, o_proj } => {
                    lora_lin_bwd(Some(Dory2LoraTarget::AttnO(p)), o_proj.ptr, gqa_o.ptr, dbranch.ptr, dgqa_o.ptr, h_i, q_dim as i32, false)?;
                    let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
                    ck(unsafe {
                        bk::breadgin_causal_gqa_attn_bwd_bf16(
                            gqa_q.ptr, gqa_k.ptr, gqa_v.ptr, gqa_o.ptr, dgqa_o.ptr,
                            gqa_lse.ptr as *const f32, gqa_dsc.ptr as *mut f32,
                            dgqa_q.ptr, dgqa_k.ptr, dgqa_v.ptr,
                            s_i, nq as i32, nkv as i32, attn_scale,
                        )
                    }, "bwd_gqa_attn")?;
                    let q_p = self.target_map.get(&Dory2LoraTarget::AttnQ(p)).map(|&i| &self.params[i]);
                    let k_p = self.target_map.get(&Dory2LoraTarget::AttnK(p)).map(|&i| &self.params[i]);
                    let v_p = self.target_map.get(&Dory2LoraTarget::AttnV(p)).map(|&i| &self.params[i]);
                    if let (Some(qp), Some(kp), Some(vp)) = (q_p, k_p, v_p) {
                        lora_lin_bwd(Some(Dory2LoraTarget::AttnQ(p)), qp.w_base.ptr, norm_buf.ptr, dgqa_q.ptr, dnorm.ptr, q_dim as i32, h_i, false)?;
                        lora_lin_bwd(Some(Dory2LoraTarget::AttnK(p)), kp.w_base.ptr, norm_buf.ptr, dgqa_k.ptr, dnorm.ptr, kv_dim as i32, h_i, true)?;
                        lora_lin_bwd(Some(Dory2LoraTarget::AttnV(p)), vp.w_base.ptr, norm_buf.ptr, dgqa_v.ptr, dnorm.ptr, kv_dim as i32, h_i, true)?;
                    } else {
                        ck(unsafe { bk::breadgin_concat3_rows_bf16(dgqa_q.ptr, q_dim as i32, dgqa_k.ptr, kv_dim as i32, dgqa_v.ptr, kv_dim as i32, dgqa_qkv.ptr, s_i) }, "bwd_qkv_cat")?;
                        ck(unsafe { bk::breadgin_gemm_bf16_nn(model.cublas.raw, dgqa_qkv.ptr, qkv_proj.ptr, dnorm.ptr, s_i, h_i, qkv_dim as i32, 1.0, 0.0) }, "bwd_qkv_dx")?;
                    }
                }
                Dory2GpuMixer::Gdp { in_proj, conv1d, neg_exp_a, dt_bias, norm, out_proj } => {
                    ck(unsafe { bk::breadgin_gemm_bf16_nn(model.cublas.raw, dbranch.ptr, out_proj.ptr, dgdp_norm_o.ptr, s_i, vd as i32, h_i, 1.0, 0.0) }, "bwd_gdp_out")?;
                    dgdp_o.zero()?;
                    ck(unsafe {
                        bk::breadgin_gated_rmsnorm_bwd_bf16(dgdp_norm_o.ptr, gdp_o.ptr, gdp_z.ptr, norm.ptr, dgdp_o.ptr, dgdp_z.ptr, s_i, hk as i32, (vd / hk) as i32, cfg.rms_norm_eps)
                    }, "bwd_gdp_norm")?;
                    ck(unsafe {
                        bk::breadgin_gdp_wy_bwd_bf16(
                            gdp_q.ptr, gdp_k.ptr, gdp_v.ptr, gdp_g.ptr as *const f32, gdp_beta.ptr as *const f32,
                            gdp_s_ckpt.ptr, dgdp_o.ptr, gdp_wy.ptr, gdp_du.ptr, gdp_part.ptr,
                            dgdp_q.ptr, dgdp_k.ptr, dgdp_v.ptr, dgdp_g.ptr as *mut f32, dgdp_beta.ptr as *mut f32,
                            s_pad_i, hv as i32, dk as i32, dv as i32, m_hh as i32,
                        )
                    }, "bwd_gdp_wy")?;
                    ck(unsafe {
                        bk::breadgin_dory2_gdp_pack_rep_bwd_bf16(dgdp_v.ptr, dgdp_k.ptr, dgdp_q.ptr, dgdp_conv_out.ptr, s_i, m_hh as i32, hv as i32, dv as i32, hk as i32, dk as i32)
                    }, "bwd_gdp_pack")?;
                    ck(unsafe {
                        bk::breadgin_causal_conv1d_silu_k4_bwd_bf16(dgdp_conv_out.ptr, gdp_conv_in.ptr, conv1d.ptr, dgdp_conv_in.ptr, s_i, cd as i32)
                    }, "bwd_gdp_conv")?;
                    ck(unsafe {
                        bk::breadgin_gdp_gates_bwd_bf16(
                            dgdp_g.ptr as *const f32, dgdp_beta.ptr as *const f32,
                            gdp_a_raw.ptr, gdp_b_raw.ptr, neg_exp_a.ptr as *const f32, dt_bias.ptr as *const f32,
                            dgdp_a_raw.ptr, dgdp_b_raw.ptr, s_i, hv as i32, m_hh as i32,
                        )
                    }, "bwd_gdp_gates")?;
                    ck(unsafe {
                        bk::breadgin_concat4_rows_bf16(dgdp_z.ptr, vd as i32, dgdp_conv_in.ptr, cd as i32, dgdp_b_raw.ptr, (m_hh * hv) as i32, dgdp_a_raw.ptr, hv as i32, dgdp_fused.ptr, s_i)
                    }, "bwd_gdp_cat")?;
                    ck(unsafe { bk::breadgin_gemm_bf16_nn(model.cublas.raw, dgdp_fused.ptr, in_proj.ptr, dnorm.ptr, s_i, h_i, gdp_in_dim as i32, 1.0, 0.0) }, "bwd_gdp_in")?;
                }
            }

            // 3. Pre-norm (+ optional FiLM + rank-r loop adapter) backward -> accumulate into dx_cur!
            if let (Some(c), Some(row)) = (&layer.cond, cond_row) {
                if let (Some(ad_down), Some(ad_up)) = (&c.adapter_down, &c.adapter_up) {
                    let r_ad = cfg.loop_adapter_rank as i32;
                    ck(unsafe { bk::breadgin_gemm_bf16_nn(model.cublas.raw, dnorm.ptr, ad_up.ptr, ad_mid.ptr, s_i, r_ad, h_i, 1.0, 0.0) }, "bwd_ad_up")?;
                    ck(unsafe { bk::dory2_vec_mul_row_bf16(ad_mid.ptr, c.adapter_gate_ptr(row), ad_mid.ptr, s_i, r_ad) }, "bwd_ad_gate")?;
                    ck(unsafe { bk::breadgin_gemm_bf16_nn(model.cublas.raw, ad_mid.ptr, ad_down.ptr, dnorm.ptr, s_i, h_i, r_ad, 1.0, 1.0) }, "bwd_ad_down")?;
                }
                ck(unsafe { bk::breadgin_mul_row_vec_bf16(dnorm.ptr, c.scale_ptr(row), dnorm.ptr, s_i, h_i) }, "bwd_film_scale")?;
            }
            ck(unsafe { bk::breadgin_rmsnorm_bwd_bf16(dnorm.ptr, x_in_ptr, layer.norm.ptr, dx_cur.ptr, s_i, h_i, cfg.rms_norm_eps, 1) }, "bwd_rmsnorm")?;
            Ok(())
        };

        // ====================================================================
        // BACKWARD PASS (Output layers -> Recurrent Loops k-1..0 -> Input layers)
        // ====================================================================
        for p in (rec_end..cfg.num_hidden_layers).rev() {
            vstep -= 1;
            run_sublayer_bwd(p, Some(out_row), x_ckpts[vstep].ptr)?;
        }

        let dstate = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let dh_in = bk::DeviceBuf::alloc_zeroed(dev, sh_bytes)?;
        let dloop_in = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        let dsu_logits = bk::DeviceBuf::alloc(dev, sh_bytes)?;
        ck(unsafe { bk::breadgin_memcpy_d2d_async(dstate.ptr, dx_cur.ptr, sh_bytes) }, "init_dstate")?;

        for loop_idx in (0..k_loops).rev() {
            let row = Dory2Config::loop_table_row(k_loops, loop_idx);
            // Recompute loop_in & su_logits for this loop
            ck(unsafe { bk::dory2_add_bf16(state_pre_loops[loop_idx].ptr, h_in_saved.ptr, loop_in_buf.ptr, s_i * h_i) }, "bwd_recomp_li")?;
            ck(unsafe { bk::breadgin_linear_bf16(model.cublas.raw, loop_in_buf.ptr, model.state_update_w.ptr, su_logits.ptr, s_i, h_i, h_i) }, "bwd_recomp_su")?;

            // Fused state_update + seam_exit backward: dstate -> (dx_tmp=dState_pre, dx_cur=dX_cur, dsu_logits)
            ck(unsafe {
                bk::breadgin_dory2_state_update_exit_bwd_bf16(
                    dstate.ptr, state_pre_loops[loop_idx].ptr, x_cur_loops[loop_idx].ptr,
                    su_logits.ptr, model.state_update_b.ptr, model.state_alpha_sp_f32.ptr as *const f32,
                    model.seam_table.exit_gate_ptr(row), dx_tmp.ptr, dx_cur.ptr, dsu_logits.ptr, s_i, h_i,
                )
            }, "bwd_su_exit")?;
            ck(unsafe { bk::breadgin_memcpy_d2d_async(dstate.ptr, dx_tmp.ptr, sh_bytes) }, "upd_dstate_pre")?;
            ck(unsafe { bk::breadgin_gemm_bf16_nn(model.cublas.raw, dsu_logits.ptr, model.state_update_w.ptr, dloop_in.ptr, s_i, h_i, h_i, 1.0, 0.0) }, "bwd_su_w")?;

            // Walk recurrent layers 37..14 backward on dx_cur
            for p in (rec_start..rec_end).rev() {
                vstep -= 1;
                run_sublayer_bwd(p, Some(row), x_ckpts[vstep].ptr)?;
            }

            // Seam entry backward
            if loop_idx > 0 {
                let im_ptr = model.seam_table.input_mix_ptr(row);
                if !im_ptr.is_null() {
                    ck(unsafe { bk::breadgin_add_mul_row_vec_bf16(dh_in.ptr, dx_cur.ptr, im_ptr, s_i, h_i) }, "bwd_seam_im")?;
                }
                ck(unsafe { bk::breadgin_mul_row_vec_bf16(dx_cur.ptr, model.seam_table.entry_scale_ptr(row), dnorm.ptr, s_i, h_i) }, "bwd_seam_sc")?;
                ck(unsafe { bk::breadgin_rmsnorm_bwd_bf16(dnorm.ptr, loop_in_buf.ptr, model.entry_norm.ptr, dloop_in.ptr, s_i, h_i, cfg.rms_norm_eps, 1) }, "bwd_seam_norm")?;
            } else {
                ck(unsafe { bk::breadgin_axpy_bf16(dloop_in.ptr, dx_cur.ptr, s * h, 1.0) }, "bwd_loop0_add")?;
            }
            // loop_in = state_pre + h_in -> dstate += dloop_in, dh_in += dloop_in
            ck(unsafe { bk::breadgin_axpy_bf16(dstate.ptr, dloop_in.ptr, s * h, 1.0) }, "bwd_li_dstate")?;
            ck(unsafe { bk::breadgin_axpy_bf16(dh_in.ptr, dloop_in.ptr, s * h, 1.0) }, "bwd_li_dhin")?;
        }

        // state_0 = h_in -> dx_cur = dh_in + dstate
        ck(unsafe { bk::breadgin_memcpy_d2d_async(dx_cur.ptr, dh_in.ptr, sh_bytes) }, "bwd_hin_init")?;
        ck(unsafe { bk::breadgin_axpy_bf16(dx_cur.ptr, dstate.ptr, s * h, 1.0) }, "bwd_hin_add_s0")?;

        // Input layers 13..0 backward
        for p in (0..n_in).rev() {
            vstep -= 1;
            run_sublayer_bwd(p, None, x_ckpts[vstep].ptr)?;
        }

        model.stream.sync()?;
        Ok(loss_val)
    }
}
