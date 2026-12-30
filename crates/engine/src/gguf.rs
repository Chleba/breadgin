//! Zero-copy mmap GGUF v3 reader (Tier 1: BF16 / F16 / F32 tensors + full KV metadata + GPT-2 BPE tokenizer).
//!
//! Designed for loading `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf` (and any unquantized GGUF v3 file)
//! cleanly alongside safetensors via `crate::tensor_source::TensorSource`.

use crate::safetensors::f32_to_bf16_u16;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

/// Subset of GGML tensor element types supported natively (unquantized Tier 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Other(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            30 => Self::BF16,
            other => Self::Other(other),
        }
    }

    pub fn elem_size(&self) -> Result<usize, String> {
        match self {
            Self::F32 => Ok(4),
            Self::F16 | Self::BF16 => Ok(2),
            Self::Other(id) => Err(format!(
                "unsupported quantized/unknown GGML type id {} (Tier-1 GGUF supports F32=0, F16=1, BF16=30)",
                id
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Other(_) => "OTHER",
        }
    }
}

/// Typed GGUF metadata value (all 13 GGUF v3 value types).
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            Self::U8(v) => Some(v != 0),
            Self::U32(v) => Some(v != 0),
            Self::I32(v) => Some(v != 0),
            _ => None,
        }
    }

    pub fn as_string_vec(&self) -> Option<Vec<String>> {
        match self {
            Self::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    out.push(item.as_str()?.to_string());
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub fn as_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            Self::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    let v = match *item {
                        Self::I32(x) => x,
                        Self::U32(x) => x as i32,
                        Self::I8(x) => x as i32,
                        Self::U8(x) => x as i32,
                        Self::I16(x) => x as i32,
                        Self::U16(x) => x as i32,
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(out)
            }
            _ => None,
        }
    }
}

/// Metadata for a single tensor in a GGUF file.
///
/// `shape` is stored in **PyTorch / row-major order** (reversed from GGUF's `[ne0, ne1, ...]`),
/// which matches the exact contiguous byte layout of safetensors!
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub ggml_type: GgmlType,
    /// Byte offset relative to `tensor_data_start`.
    pub rel_offset: usize,
    /// Exact byte length of this tensor (computed for supported unquantized types; 0 for unsupported).
    pub nbytes: usize,
}

pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub alignment: usize,
    pub tensor_data_start: usize,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    mmap: Mmap,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "GGUF cursor overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!(
                "GGUF unexpected EOF at offset {} (needed {} bytes, len {})",
                self.pos,
                n,
                self.buf.len()
            ));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.take(1)?[0] as i8)
    }
    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| format!("GGUF invalid UTF-8 string (len {}): {}", len, e))
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue, String> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()? as usize;
                let mut arr = Vec::with_capacity(count.min(1 << 20));
                for _ in 0..count {
                    arr.push(self.read_value(elem_type)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(format!("unknown GGUF value type {}", other)),
        }
    }
}

/// Convert IEEE-754 binary16 (FP16) bit pattern to f32.
#[inline]
pub fn f16_u16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal FP16 -> normalize into FP32
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = (e + 127) as u32;
            (sign << 31) | (f_exp << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        // Inf / NaN
        (sign << 31) | (0xFF << 23) | (mant << 13)
    } else {
        let f_exp = exp + (127 - 15);
        (sign << 31) | (f_exp << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open GGUF {}: {}", path.display(), e))?;
        let mmap = unsafe {
            Mmap::map(&file).map_err(|e| format!("mmap GGUF {}: {}", path.display(), e))?
        };
        let mut cur = Cursor::new(&mmap);

        let magic = cur.take(4)?;
        if magic != GGUF_MAGIC {
            return Err(format!(
                "{}: invalid GGUF magic {:?} (expected b\"GGUF\")",
                path.display(),
                magic
            ));
        }
        let version = cur.read_u32()?;
        if version != 3 && version != 2 {
            return Err(format!(
                "{}: unsupported GGUF version {} (expected 2 or 3)",
                path.display(),
                version
            ));
        }
        let n_tensors = cur.read_u64()? as usize;
        let n_kv = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .filter(|&a| a > 0 && a.is_power_of_two())
            .unwrap_or(DEFAULT_ALIGNMENT);

        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut gguf_dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                gguf_dims.push(cur.read_u64()? as usize);
            }
            // Reverse GGUF [ne0, ne1, ...] to PyTorch row-major [..., ne1, ne0]
            gguf_dims.reverse();
            let ggml_type = GgmlType::from_u32(cur.read_u32()?);
            let rel_offset = cur.read_u64()? as usize;
            let n_elems: usize = gguf_dims.iter().copied().product::<usize>().max(1);
            let nbytes = ggml_type
                .elem_size()
                .map(|es| n_elems * es)
                .unwrap_or(0);
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    shape: gguf_dims,
                    ggml_type,
                    rel_offset,
                    nbytes,
                },
            );
        }

        let tensor_data_start = (cur.pos + alignment - 1) & !(alignment - 1);
        if tensor_data_start > mmap.len() {
            return Err(format!(
                "{}: tensor_data_start {} exceeds file size {}",
                path.display(),
                tensor_data_start,
                mmap.len()
            ));
        }

        Ok(Self {
            path: path.to_path_buf(),
            version,
            alignment,
            tensor_data_start,
            metadata,
            tensors,
            mmap,
        })
    }

    pub fn arch(&self) -> Option<&str> {
        self.metadata.get("general.architecture").and_then(|v| v.as_str())
    }

    pub fn get_kv(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn get_bytes(&self, name: &str) -> Result<(&[u8], &GgufTensorInfo), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("GGUF tensor '{}' not found in {}", name, self.path.display()))?;
        let _ = info.ggml_type.elem_size()?;
        let start = self.tensor_data_start + info.rel_offset;
        let end = start + info.nbytes;
        if end > self.mmap.len() {
            return Err(format!(
                "GGUF tensor '{}' range [{}..{}] exceeds file size {}",
                name,
                start,
                end,
                self.mmap.len()
            ));
        }
        Ok((&self.mmap[start..end], info))
    }

    /// Read tensor as BF16 raw bytes (converts from F32 or F16 if needed).
    pub fn load_as_bf16_bytes(&self, name: &str) -> Result<(Vec<u8>, Vec<usize>), String> {
        let (bytes, info) = self.get_bytes(name)?;
        match info.ggml_type {
            GgmlType::BF16 => Ok((bytes.to_vec(), info.shape.clone())),
            GgmlType::F32 => {
                let n = bytes.len() / 4;
                let mut out = Vec::with_capacity(n * 2);
                for c in bytes.chunks_exact(4) {
                    let f = f32::from_le_bytes(c.try_into().unwrap());
                    let bf = f32_to_bf16_u16(f);
                    out.extend_from_slice(&bf.to_le_bytes());
                }
                Ok((out, info.shape.clone()))
            }
            GgmlType::F16 => {
                let n = bytes.len() / 2;
                let mut out = Vec::with_capacity(n * 2);
                for c in bytes.chunks_exact(2) {
                    let h = u16::from_le_bytes(c.try_into().unwrap());
                    let bf = f32_to_bf16_u16(f16_u16_to_f32(h));
                    out.extend_from_slice(&bf.to_le_bytes());
                }
                Ok((out, info.shape.clone()))
            }
            GgmlType::Other(id) => Err(format!(
                "GGUF tensor '{}' has unsupported quantized type id {}",
                name, id
            )),
        }
    }

    /// Read tensor as FP32 Vec (supports F32, BF16, F16).
    pub fn load_as_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
        let (bytes, info) = self.get_bytes(name)?;
        match info.ggml_type {
            GgmlType::F32 => {
                let mut out = Vec::with_capacity(bytes.len() / 4);
                for c in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes(c.try_into().unwrap()));
                }
                Ok((out, info.shape.clone()))
            }
            GgmlType::BF16 => {
                let mut out = Vec::with_capacity(bytes.len() / 2);
                for c in bytes.chunks_exact(2) {
                    let u = u16::from_le_bytes(c.try_into().unwrap());
                    out.push(f32::from_bits((u as u32) << 16));
                }
                Ok((out, info.shape.clone()))
            }
            GgmlType::F16 => {
                let mut out = Vec::with_capacity(bytes.len() / 2);
                for c in bytes.chunks_exact(2) {
                    let h = u16::from_le_bytes(c.try_into().unwrap());
                    out.push(f16_u16_to_f32(h));
                }
                Ok((out, info.shape.clone()))
            }
            GgmlType::Other(id) => Err(format!(
                "GGUF tensor '{}' has unsupported quantized type id {}",
                name, id
            )),
        }
    }

    /// Reconstruct a HuggingFace `tokenizers::Tokenizer` from embedded GPT-2 BPE GGUF metadata.
    ///
    /// Used when loading a standalone `.gguf` file without a sibling `tokenizer.json`.
    pub fn build_gpt2_bpe_tokenizer(&self) -> Result<tokenizers::Tokenizer, String> {
        use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
        use tokenizers::models::bpe::BPE;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTok;
        use tokenizers::AddedToken;

        let tokens = self
            .get_kv("tokenizer.ggml.tokens")
            .and_then(|v| v.as_string_vec())
            .ok_or_else(|| "GGUF missing tokenizer.ggml.tokens".to_string())?;
        let merges_raw = self
            .get_kv("tokenizer.ggml.merges")
            .and_then(|v| v.as_string_vec())
            .ok_or_else(|| "GGUF missing tokenizer.ggml.merges".to_string())?;
        let token_types = self
            .get_kv("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i32_vec());

        let mut vocab = ahash_or_std_vocab(&tokens);
        let mut special_tokens: Vec<AddedToken> = Vec::new();
        if let Some(types) = &token_types {
            for (idx, (&tt, tok_str)) in types.iter().zip(tokens.iter()).enumerate() {
                // GGML token types: 1=normal, 2=unknown, 3=control, 4=user_defined
                if tt == 3 || tt == 4 {
                    vocab.insert(tok_str.clone(), idx as u32);
                    special_tokens.push(AddedToken::from(tok_str.clone(), tt == 3));
                }
            }
        }

        let mut merges: Vec<(String, String)> = Vec::with_capacity(merges_raw.len());
        for m in &merges_raw {
            if let Some((a, b)) = m.split_once(' ') {
                merges.push((a.to_string(), b.to_string()));
            }
        }

        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .map_err(|e| format!("build GGUF BPE model: {}", e))?;

        let mut tok = tokenizers::Tokenizer::new(bpe);
        tok.with_pre_tokenizer(Some(ByteLevelPreTok::new(false, true, false)));
        tok.with_decoder(Some(ByteLevelDecoder::new(false, true, false)));
        if !special_tokens.is_empty() {
            tok.add_special_tokens(&special_tokens);
        }
        Ok(tok)
    }
}

fn ahash_or_std_vocab(tokens: &[String]) -> tokenizers::models::bpe::Vocab {
    let mut vocab = tokenizers::models::bpe::Vocab::with_capacity(tokens.len());
    for (i, t) in tokens.iter().enumerate() {
        vocab.insert(t.clone(), i as u32);
    }
    vocab
}

/// Helper to build a synthetic GGUF v3 file in bytes (useful for unit tests and tools).
#[cfg(test)]
pub(crate) fn build_synthetic_gguf_bytes(
    kvs: &[(&str, &GgufValue)],
    tensors: &[(&str, &[usize], GgmlType, &[u8])],
    alignment: usize,
) -> Vec<u8> {
    fn write_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn write_val(out: &mut Vec<u8>, v: &GgufValue, write_type: bool) {
        let ty: u32 = match v {
            GgufValue::U8(_) => 0,
            GgufValue::I8(_) => 1,
            GgufValue::U16(_) => 2,
            GgufValue::I16(_) => 3,
            GgufValue::U32(_) => 4,
            GgufValue::I32(_) => 5,
            GgufValue::F32(_) => 6,
            GgufValue::Bool(_) => 7,
            GgufValue::String(_) => 8,
            GgufValue::Array(_) => 9,
            GgufValue::U64(_) => 10,
            GgufValue::I64(_) => 11,
            GgufValue::F64(_) => 12,
        };
        if write_type {
            out.extend_from_slice(&ty.to_le_bytes());
        }
        match v {
            GgufValue::U8(x) => out.push(*x),
            GgufValue::I8(x) => out.push(*x as u8),
            GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::Bool(x) => out.push(if *x { 1 } else { 0 }),
            GgufValue::String(s) => write_str(out, s),
            GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
            GgufValue::Array(arr) => {
                let elem_ty: u32 = match arr.first() {
                    Some(GgufValue::String(_)) => 8,
                    Some(GgufValue::I32(_)) => 5,
                    Some(GgufValue::U32(_)) => 4,
                    _ => 4,
                };
                out.extend_from_slice(&elem_ty.to_le_bytes());
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for item in arr {
                    write_val(out, item, false);
                }
            }
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(GGUF_MAGIC);
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for (k, v) in kvs {
        write_str(&mut out, k);
        write_val(&mut out, v, true);
    }

    // Compute aligned relative offsets for tensor payloads
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    let mut cur_rel = 0usize;
    for (_, _, _, data) in tensors {
        cur_rel = (cur_rel + alignment - 1) & !(alignment - 1);
        rel_offsets.push(cur_rel);
        cur_rel += data.len();
    }

    for ((name, shape_rowmajor, gtype, _), &rel_off) in tensors.iter().zip(rel_offsets.iter()) {
        write_str(&mut out, name);
        out.extend_from_slice(&(shape_rowmajor.len() as u32).to_le_bytes());
        // GGUF stores dims reversed: [ne0, ne1, ...]
        for &d in shape_rowmajor.iter().rev() {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        let type_id: u32 = match gtype {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::BF16 => 30,
            GgmlType::Other(id) => *id,
        };
        out.extend_from_slice(&type_id.to_le_bytes());
        out.extend_from_slice(&(rel_off as u64).to_le_bytes());
    }

    // Pad header to alignment
    let data_start = (out.len() + alignment - 1) & !(alignment - 1);
    out.resize(data_start, 0);

    for ((_, _, _, data), &rel_off) in tensors.iter().zip(rel_offsets.iter()) {
        let abs = data_start + rel_off;
        if out.len() < abs {
            out.resize(abs, 0);
        }
        out.extend_from_slice(data);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn f16_conversion_matches_ieee() {
        assert_eq!(f16_u16_to_f32(0x0000), 0.0f32);
        assert_eq!(f16_u16_to_f32(0x3C00), 1.0f32);
        assert_eq!(f16_u16_to_f32(0xBC00), -1.0f32);
        assert_eq!(f16_u16_to_f32(0x4000), 2.0f32);
        assert!((f16_u16_to_f32(0x3800) - 0.5f32).abs() < 1e-7);
        // Smallest positive subnormal FP16 = 2^-24
        assert!((f16_u16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
    }

    #[test]
    fn gguf_v3_roundtrip_bf16_f16_f32_and_kv() {
        let bf16_vals: Vec<u8> = [1.0f32, -2.5f32, 0.25f32, 3.0f32, -0.5f32, 4.0f32]
            .iter()
            .flat_map(|&f| f32_to_bf16_u16(f).to_le_bytes())
            .collect();
        let f32_vals: Vec<u8> = [0.125f32, -0.75f32, 1.5f32]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        // FP16: [1.0, -2.0]
        let f16_vals: Vec<u8> = [0x3C00u16, 0xC000u16]
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .collect();

        let kv_arch = GgufValue::String("dory2".to_string());
        let kv_align = GgufValue::U32(64);
        let kv_mix = GgufValue::Bool(true);
        let kv_eps = GgufValue::F32(1e-5);
        let kv_arr = GgufValue::Array(vec![
            GgufValue::String("hello".to_string()),
            GgufValue::String("world".to_string()),
        ]);

        let raw = build_synthetic_gguf_bytes(
            &[
                ("general.architecture", &kv_arch),
                ("general.alignment", &kv_align),
                ("dory2.loop_input_mixing", &kv_mix),
                ("dory2.attention.layer_norm_rms_epsilon", &kv_eps),
                ("tokenizer.ggml.tokens", &kv_arr),
            ],
            &[
                ("blk.0.ffn_up.weight", &[2, 3], GgmlType::BF16, &bf16_vals),
                ("blk.0.ssm_a", &[3], GgmlType::F32, &f32_vals),
                ("blk.0.bias", &[2], GgmlType::F16, &f16_vals),
            ],
            64,
        );

        let tmp = std::env::temp_dir().join(format!(
            "breadgin_test_gguf_{}.gguf",
            std::process::id()
        ));
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(&raw).unwrap();
        }

        let gf = GgufFile::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(gf.version, 3);
        assert_eq!(gf.alignment, 64);
        assert_eq!(gf.arch(), Some("dory2"));
        assert_eq!(gf.get_kv("dory2.loop_input_mixing").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(
            gf.get_kv("tokenizer.ggml.tokens").and_then(|v| v.as_string_vec()),
            Some(vec!["hello".to_string(), "world".to_string()])
        );

        let (b_out, b_shape) = gf.load_as_bf16_bytes("blk.0.ffn_up.weight").unwrap();
        assert_eq!(b_shape, vec![2, 3]);
        assert_eq!(b_out, bf16_vals);

        let (f_out, f_shape) = gf.load_as_f32("blk.0.ssm_a").unwrap();
        assert_eq!(f_shape, vec![3]);
        assert_eq!(f_out, vec![0.125, -0.75, 1.5]);

        let (h_out, h_shape) = gf.load_as_f32("blk.0.bias").unwrap();
        assert_eq!(h_shape, vec![2]);
        assert_eq!(h_out, vec![1.0, -2.0]);
    }
}
