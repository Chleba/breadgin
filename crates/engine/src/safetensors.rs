use crate::config::SafetensorsIndex;
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

pub struct ShardMmap {
    pub mmap: Mmap,
    pub data_start: usize,
    pub tensors: HashMap<String, TensorMeta>,
}

pub struct ModelShards {
    pub model_dir: PathBuf,
    pub index: SafetensorsIndex,
    shards: HashMap<String, ShardMmap>,
}

impl ModelShards {
    /// Open only the shards needed (or all text shards if `shard_filter` is None).
    pub fn open(model_dir: &Path, shard_filter: Option<&HashSet<String>>) -> Result<Self, String> {
        let index = SafetensorsIndex::load(model_dir)?;
        let mut needed: HashSet<String> = HashSet::new();
        for (name, shard) in &index.weight_map {
            if shard_filter.is_none()
                && (name.starts_with("model.visual.") || name.starts_with("model.language_model.layers.45."))
            {
                continue;
            }
            if let Some(f) = shard_filter {
                if !f.contains(shard) {
                    continue;
                }
            }
            needed.insert(shard.clone());
        }

        let mut shards = HashMap::new();
        for shard_name in needed {
            let path = model_dir.join(&shard_name);
            let file = File::open(&path).map_err(|e| format!("open {}: {}", path.display(), e))?;
            let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap {}: {}", path.display(), e))? };
            if mmap.len() < 8 {
                return Err(format!("shard {} too small", shard_name));
            }
            let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_start = 8 + hdr_len;
            if data_start > mmap.len() {
                return Err(format!("shard {} corrupt header len", shard_name));
            }
            let raw_hdr: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])
                .map_err(|e| format!("parse header {}: {}", shard_name, e))?;
            let mut tensors = HashMap::new();
            if let Some(obj) = raw_hdr.as_object() {
                for (k, v) in obj {
                    if k == "__metadata__" {
                        continue;
                    }
                    if let Ok(meta) = serde_json::from_value::<TensorMeta>(v.clone()) {
                        tensors.insert(k.clone(), meta);
                    }
                }
            }
            shards.insert(shard_name, ShardMmap { mmap, data_start, tensors });
        }

        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            index,
            shards,
        })
    }

    pub fn open_for_vision(model_dir: &Path) -> Result<Self, String> {
        let index = SafetensorsIndex::load(model_dir)?;
        let mut needed = HashSet::new();
        for (k, shard) in &index.weight_map {
            if k.starts_with("model.visual.") {
                needed.insert(shard.clone());
            }
        }
        Self::open(model_dir, Some(&needed))
    }

    pub fn open_for_layers(model_dir: &Path, layers: &[usize], include_embed: bool, include_head: bool) -> Result<Self, String> {
        let index = SafetensorsIndex::load(model_dir)?;
        let layer_set: HashSet<usize> = layers.iter().copied().collect();
        let mut needed = HashSet::new();
        for (k, shard) in &index.weight_map {
            if include_embed && k == "model.language_model.embed_tokens.weight" {
                needed.insert(shard.clone());
            } else if include_head
                && (k == "model.language_model.norm.weight"
                    || k == "lm_head.weight"
                    || k.starts_with("model.language_model.hyper_connection_mixer."))
            {
                needed.insert(shard.clone());
            } else if let Some(rest) = k.strip_prefix("model.language_model.layers.") {
                if let Some(dot) = rest.find('.') {
                    if let Ok(li) = rest[..dot].parse::<usize>() {
                        if layer_set.contains(&li) {
                            needed.insert(shard.clone());
                        }
                    }
                }
            }
        }
        Self::open(model_dir, Some(&needed))
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.weight_map.contains_key(name)
    }

    pub fn get_bytes(&self, name: &str) -> Result<(&[u8], &TensorMeta), String> {
        let shard_name = self
            .index
            .weight_map
            .get(name)
            .ok_or_else(|| format!("tensor '{}' not in weight_map", name))?;
        let shard = self
            .shards
            .get(shard_name)
            .ok_or_else(|| format!("shard '{}' not loaded for tensor '{}'", shard_name, name))?;
        let meta = shard
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{}' missing from shard '{}'", name, shard_name))?;
        let s = shard.data_start + meta.data_offsets[0];
        let e = shard.data_start + meta.data_offsets[1];
        Ok((&shard.mmap[s..e], meta))
    }

    /// Read tensor as BF16 raw bytes (converts from F32 if needed).
    pub fn load_as_bf16_bytes(&self, name: &str) -> Result<(Vec<u8>, Vec<usize>), String> {
        let (bytes, meta) = self.get_bytes(name)?;
        match meta.dtype.as_str() {
            "BF16" => Ok((bytes.to_vec(), meta.shape.clone())),
            "F32" => {
                let n = bytes.len() / 4;
                let mut out = Vec::with_capacity(n * 2);
                for c in bytes.chunks_exact(4) {
                    let f = f32::from_le_bytes(c.try_into().unwrap());
                    let bf = f32_to_bf16_u16(f);
                    out.extend_from_slice(&bf.to_le_bytes());
                }
                Ok((out, meta.shape.clone()))
            }
            other => Err(format!("tensor '{}' unexpected dtype {} (want BF16/F32)", name, other)),
        }
    }

    /// Read tensor as F32 Vec (converts from BF16 if needed).
    pub fn load_as_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
        let (bytes, meta) = self.get_bytes(name)?;
        match meta.dtype.as_str() {
            "F32" => {
                let mut out = Vec::with_capacity(bytes.len() / 4);
                for c in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes(c.try_into().unwrap()));
                }
                Ok((out, meta.shape.clone()))
            }
            "BF16" => {
                let mut out = Vec::with_capacity(bytes.len() / 2);
                for c in bytes.chunks_exact(2) {
                    let u = u16::from_le_bytes(c.try_into().unwrap());
                    out.push(bf16_u16_to_f32(u));
                }
                Ok((out, meta.shape.clone()))
            }
            other => Err(format!("tensor '{}' unexpected dtype {} (want F32/BF16)", name, other)),
        }
    }

    /// Read packed INT32 tensor as raw bytes.
    pub fn load_as_i32_vec(&self, name: &str) -> Result<(Vec<i32>, Vec<usize>), String> {
        let (bytes, meta) = self.get_bytes(name)?;
        if meta.dtype != "I32" {
            return Err(format!("tensor '{}' dtype {} != I32", name, meta.dtype));
        }
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for c in bytes.chunks_exact(4) {
            out.push(i32::from_le_bytes(c.try_into().unwrap()));
        }
        Ok((out, meta.shape.clone()))
    }
}

#[inline]
pub fn bf16_u16_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_u16(f: f32) -> u16 {
    let bits = f.to_bits();
    // Round-to-nearest-even matching IEEE / CUDA __float2bfloat16
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16; // NaN
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline]
pub fn round_bf16(f: f32) -> f32 {
    bf16_u16_to_f32(f32_to_bf16_u16(f))
}

pub fn f32_slice_to_bf16_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&f32_to_bf16_u16(x).to_le_bytes());
    }
    out
}

pub fn bf16_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for c in bytes.chunks_exact(2) {
        out.push(bf16_u16_to_f32(u16::from_le_bytes(c.try_into().unwrap())));
    }
    out
}
