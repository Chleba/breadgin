//! Unified read-only weight source abstracting over HuggingFace safetensors (sharded or single)
//! and GGUF v3 files (`BF16`/`F16`/`F32`).

use crate::gguf::GgufFile;
use crate::safetensors::{f32_to_bf16_u16, ModelShards, TensorMeta};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Single-file `.safetensors` mmap (for checkpoints without `model.safetensors.index.json`).
pub struct SingleSafetensors {
    pub path: PathBuf,
    mmap: Mmap,
    data_start: usize,
    tensors: HashMap<String, TensorMeta>,
}

impl SingleSafetensors {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap {}: {}", path.display(), e))? };
        if mmap.len() < 8 {
            return Err(format!("safetensors {} too small", path.display()));
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8 + hdr_len;
        if data_start > mmap.len() {
            return Err(format!("safetensors {} corrupt header len", path.display()));
        }
        let raw_hdr: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])
            .map_err(|e| format!("parse header {}: {}", path.display(), e))?;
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
        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            data_start,
            tensors,
        })
    }

    pub fn get_bytes(&self, name: &str) -> Result<(&[u8], &TensorMeta), String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{}' missing from {}", name, self.path.display()))?;
        let s = self.data_start + meta.data_offsets[0];
        let e = self.data_start + meta.data_offsets[1];
        Ok((&self.mmap[s..e], meta))
    }

    pub fn load_as_bf16_bytes(&self, name: &str) -> Result<(Vec<u8>, Vec<usize>), String> {
        let (bytes, meta) = self.get_bytes(name)?;
        match meta.dtype.as_str() {
            "BF16" => Ok((bytes.to_vec(), meta.shape.clone())),
            "F32" => {
                let mut out = Vec::with_capacity((bytes.len() / 4) * 2);
                for c in bytes.chunks_exact(4) {
                    let f = f32::from_le_bytes(c.try_into().unwrap());
                    out.extend_from_slice(&f32_to_bf16_u16(f).to_le_bytes());
                }
                Ok((out, meta.shape.clone()))
            }
            other => Err(format!("tensor '{}' unexpected dtype {}", name, other)),
        }
    }

    pub fn load_as_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
        let (bytes, meta) = self.get_bytes(name)?;
        match meta.dtype.as_str() {
            "F32" => Ok((
                bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
                meta.shape.clone(),
            )),
            "BF16" => Ok((
                bytes
                    .chunks_exact(2)
                    .map(|c| {
                        let u = u16::from_le_bytes(c.try_into().unwrap());
                        f32::from_bits((u as u32) << 16)
                    })
                    .collect(),
                meta.shape.clone(),
            )),
            other => Err(format!("tensor '{}' unexpected dtype {}", name, other)),
        }
    }
}

/// Unified weight source for Dory 2.0 (and future models): supports sharded safetensors,
/// single-file safetensors, and unquantized GGUF v3 files transparently.
pub enum TensorSource {
    ShardedSafetensors(ModelShards),
    SingleSafetensors(SingleSafetensors),
    Gguf(GgufFile),
}

impl TensorSource {
    /// Open a checkpoint path:
    /// - `.gguf` file → `TensorSource::Gguf`
    /// - `.safetensors` file → `TensorSource::SingleSafetensors`
    /// - directory with `model.safetensors.index.json` → `TensorSource::ShardedSafetensors`
    /// - directory with `model.safetensors` → `TensorSource::SingleSafetensors`
    /// - directory with a single `.gguf` file → `TensorSource::Gguf`
    pub fn open(path: &Path) -> Result<Self, String> {
        if path.is_file() {
            if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
                return Ok(Self::Gguf(GgufFile::open(path)?));
            }
            if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                return Ok(Self::SingleSafetensors(SingleSafetensors::open(path)?));
            }
            return Err(format!("unsupported checkpoint file: {}", path.display()));
        }
        if !path.is_dir() {
            return Err(format!("checkpoint path does not exist: {}", path.display()));
        }
        if path.join("model.safetensors.index.json").is_file() {
            return Ok(Self::ShardedSafetensors(ModelShards::open(path, None)?));
        }
        let single_st = path.join("model.safetensors");
        if single_st.is_file() {
            return Ok(Self::SingleSafetensors(SingleSafetensors::open(&single_st)?));
        }
        // Fallback: look for a single .gguf file inside the directory
        let mut ggufs: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|e| format!("read_dir {}: {}", path.display(), e))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("gguf"))
            .collect();
        ggufs.sort();
        if ggufs.len() == 1 {
            return Ok(Self::Gguf(GgufFile::open(&ggufs[0])?));
        }
        Err(format!(
            "no safetensors index, model.safetensors, or unique .gguf found in {}",
            path.display()
        ))
    }

    pub fn is_gguf(&self) -> bool {
        matches!(self, Self::Gguf(_))
    }

    pub fn gguf_ref(&self) -> Option<&GgufFile> {
        match self {
            Self::Gguf(g) => Some(g),
            _ => None,
        }
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        match self {
            Self::ShardedSafetensors(s) => s.index.weight_map.contains_key(name),
            Self::SingleSafetensors(s) => s.tensors.contains_key(name),
            Self::Gguf(g) => g.tensors.contains_key(name),
        }
    }

    pub fn load_as_bf16_bytes(&self, name: &str) -> Result<(Vec<u8>, Vec<usize>), String> {
        match self {
            Self::ShardedSafetensors(s) => s.load_as_bf16_bytes(name),
            Self::SingleSafetensors(s) => s.load_as_bf16_bytes(name),
            Self::Gguf(g) => g.load_as_bf16_bytes(name),
        }
    }

    pub fn load_as_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
        match self {
            Self::ShardedSafetensors(s) => s.load_as_f32(name),
            Self::SingleSafetensors(s) => s.load_as_f32(name),
            Self::Gguf(g) => g.load_as_f32(name),
        }
    }
}
