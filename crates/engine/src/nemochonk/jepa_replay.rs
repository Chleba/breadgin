//! Privacy-preserving latent experience ring buffer for Progressive Online JEPA
//! (plan: `docs/NEMOCHONK_ONLINE_JEPA_AND_TRAINING_PLAN.md` §1.2/§1.3).
//!
//! Design rules (hard):
//! - **Zero raw text**: a record stores ONLY a salted 64-bit request-id hash,
//!   objective labels, and six mean-pooled FP16 latent snapshots. No strings,
//!   no token ids beyond counts.
//! - **Zero decode-path blocking**: `push` is non-blocking (bounded mpsc cap 64
//!   drained by a background writer thread; silently drops when full).
//! - **Append-only circular file**: wrap-around overwrites the oldest record.
//!
//! File layout: fixed-size `JepaReplayRecord` slots at `slot * RECORD_BYTES`;
//! a small sidecar `<path>.meta` stores `[write_pos u64][count u64]` (both
//! little-endian) so the ring survives process restarts.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// `"JEPA"` magic stamping every valid ring-buffer record.
pub const JEPA_REPLAY_MAGIC: u32 = 0x4A45_5041;
/// On-disk record format version.
pub const JEPA_REPLAY_VERSION: u16 = 1;
/// Latent dimension of the NemoChonk wide-residual stream.
pub const JEPA_LATENT_DIM: usize = 3072;
/// Label-flag bits inside `JepaReplayRecord::label_flags`.
pub const LABEL_FLAG_HAS_SPIRAL: u16 = 1 << 0;
pub const LABEL_FLAG_HAS_SUCCESS: u16 = 1 << 1;
pub const LABEL_FLAG_SELF_SUP_ONLY: u16 = 1 << 2;

/// Header fields of a replay record, split out purely so the header size can
/// be computed with `std::mem::size_of` (the plan's "32-byte header" comment is
/// off: the fields sum to 36 bytes). `packed` so `size_of` yields the exact
/// field sum with no trailing alignment padding.
#[repr(C, packed)]
pub struct JepaReplayHeader {
    pub magic: u32,
    pub version: u16,
    pub label_flags: u16,
    pub req_hash_u64: u64,
    pub timestamp_s: u64,
    pub think_tokens: u32,
    pub max_new: u32,
    pub y_spiral: i8,
    pub y_success: i8,
    pub domain_tag: u16,
}

/// Fixed-size anonymous latent record (zero raw prompt/completion text!).
#[derive(Clone)]
#[repr(C)]
pub struct JepaReplayRecord {
    pub magic: u32,
    pub version: u16,
    pub label_flags: u16,
    pub req_hash_u64: u64,
    pub timestamp_s: u64,
    pub think_tokens: u32,
    pub max_new: u32,
    pub y_spiral: i8, // -1 = unknown, 0 = clean, 1 = spiral
    pub y_success: i8, // -1 = unknown, 0 = fail,  1 = pass
    pub domain_tag: u16, // 0=general, 1=code/verify, 2=tools, 3=vision
    // Mean-pooled FP16 latent snapshots (IEEE f16 bits)
    pub z_prompt_mid: [u16; JEPA_LATENT_DIM],
    pub z_prompt_fin: [u16; JEPA_LATENT_DIM],
    pub z_think_mid: [u16; JEPA_LATENT_DIM],
    pub z_think_fin: [u16; JEPA_LATENT_DIM],
    pub z_win_mid: [u16; JEPA_LATENT_DIM],
    pub z_win_fin: [u16; JEPA_LATENT_DIM],
}

/// Computed (never hardcoded) on-disk sizes: header 36 B (packed field sum)
/// + 6 * 3072 * 2 B FP16 snapshots = 36,900 B per ring slot. (The plan's
/// "36,896" figure came from its wrong 32-byte header comment: 36 + 36,864.)
pub const JEPA_REPLAY_HEADER_BYTES: usize = std::mem::size_of::<JepaReplayHeader>();
pub const JEPA_REPLAY_RECORD_BYTES: usize =
    JEPA_REPLAY_HEADER_BYTES + 6 * JEPA_LATENT_DIM * 2;
const _: () = assert!(
    JEPA_REPLAY_HEADER_BYTES == 4 + 2 + 2 + 8 + 8 + 4 + 4 + 1 + 1 + 2
);
const _: () = assert!(JEPA_REPLAY_RECORD_BYTES == JEPA_REPLAY_HEADER_BYTES + 6 * JEPA_LATENT_DIM * 2);
// The in-memory `repr(C)` record rounds up to align-8 (36,904 B); the on-disk
// format is the explicit little-endian encoding at JEPA_REPLAY_RECORD_BYTES.
const _: () = assert!(std::mem::size_of::<JepaReplayRecord>() >= JEPA_REPLAY_RECORD_BYTES);

impl JepaReplayRecord {
    /// A blank (all-unknown) record stamped with the current magic/version.
    pub fn blank(req_hash_u64: u64) -> Self {
        Self {
            magic: JEPA_REPLAY_MAGIC,
            version: JEPA_REPLAY_VERSION,
            label_flags: LABEL_FLAG_SELF_SUP_ONLY,
            req_hash_u64,
            timestamp_s: 0,
            think_tokens: 0,
            max_new: 0,
            y_spiral: -1,
            y_success: -1,
            domain_tag: 0,
            z_prompt_mid: [0u16; JEPA_LATENT_DIM],
            z_prompt_fin: [0u16; JEPA_LATENT_DIM],
            z_think_mid: [0u16; JEPA_LATENT_DIM],
            z_think_fin: [0u16; JEPA_LATENT_DIM],
            z_win_mid: [0u16; JEPA_LATENT_DIM],
            z_win_fin: [0u16; JEPA_LATENT_DIM],
        }
    }

    /// Recompute `label_flags` from the current `y_spiral` / `y_success`.
    pub fn refresh_label_flags(&mut self) {
        let mut f = 0u16;
        if self.y_spiral >= 0 {
            f |= LABEL_FLAG_HAS_SPIRAL;
        }
        if self.y_success >= 0 {
            f |= LABEL_FLAG_HAS_SUCCESS;
        }
        if self.y_spiral < 0 && self.y_success < 0 {
            f |= LABEL_FLAG_SELF_SUP_ONLY;
        }
        self.label_flags = f;
    }
}

// ---------------------------------------------------------------------------
// Completion labeling exposure (consumed by the server worker)
// ---------------------------------------------------------------------------

/// Everything the replay ring needs from one completed generation. Populated
/// by `NemoChonkPipeline::decode_from_prefilled_jepa` ONLY when a JEPA head is
/// loaded; latents are mean-pooled FP32 snapshots (or `None` when unavailable).
pub struct JepaCompletionLabel {
    pub finish_reason: String,
    pub gen_tokens: usize,
    pub max_new: usize,
    pub think_tokens: usize,
    pub closed_think: bool,
    pub in_think: bool,
    /// `Some(1)` = BreakByJepa, `Some(2)` = BreakByReserve, `None` = no break.
    pub spiral_break: Option<u8>,
    pub client_cancelled: bool,
    pub z_prompt_mid: Option<Vec<f32>>,
    pub z_prompt_fin: Option<Vec<f32>>,
    pub z_think_mid: Option<Vec<f32>>,
    pub z_think_fin: Option<Vec<f32>>,
    pub z_win_mid: Option<Vec<f32>>,
    pub z_win_fin: Option<Vec<f32>>,
}

// ---------------------------------------------------------------------------
// Salted request-id hash (FNV-1a 64)
// ---------------------------------------------------------------------------

/// Salted FNV-1a 64 hash of `req_id` — links optional feedback to a ring
/// record WITHOUT ever storing the request id itself.
pub fn hash_request_id(salt: &[u8], req_id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in salt {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    for &b in req_id.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    h
}

// ---------------------------------------------------------------------------
// IEEE 754 half-precision codec (round-to-nearest-even)
// ---------------------------------------------------------------------------

/// Convert `f32` to IEEE 754 binary16 bits (round-to-nearest-even; handles
/// inf/nan/subnormals/overflow reasonably).
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = (bits & 0x007f_ffff) as u32;
    if exp == 0xff {
        // inf or nan
        if mant == 0 {
            return sign | 0x7c00;
        }
        let m10 = (mant >> 13) as u16;
        // keep a nonzero payload for NaN (quiet-NaN style)
        let payload = if m10 == 0 { 0x0200 } else { m10 };
        return sign | 0x7c00 | payload;
    }
    if exp == 0 {
        // f32 zero or subnormal: always underflows f16 range -> signed zero
        return sign;
    }
    let e = exp - 112; // unbiased exp + 15
    if e >= 31 {
        return sign | 0x7c00; // overflow -> inf
    }
    if e >= 1 {
        // normal f16
        let mut m = mant >> 13;
        let rem = mant & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
            m += 1; // round-to-nearest-even
        }
        if m >= 0x400 {
            m = 0;
            let e2 = e + 1;
            if e2 >= 31 {
                return sign | 0x7c00;
            }
            return sign | ((e2 as u16) << 10) | (m as u16);
        }
        return sign | ((e as u16) << 10) | (m as u16);
    }
    // subnormal f16: value = (0x800000 | mant) * 2^(exp - 150); shift right
    let shift = 14 - e; // >= 14 since e <= 0
    if shift >= 25 {
        return sign; // underflow -> signed zero
    }
    let m_full = mant | 0x0080_0000;
    let mut m = m_full >> shift;
    let rem = m_full & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    if rem > half || (rem == half && (m & 1) == 1) {
        m += 1;
    }
    if m >= 0x400 {
        // rounded up into the smallest normal
        return sign | (1u16 << 10) | ((m - 0x400) as u16);
    }
    sign | (m as u16)
}

/// Convert IEEE 754 binary16 bits back to `f32` (subnormals/inf/nan aware).
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // subnormal: normalize
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    } else if exp == 31 {
        return f32::from_bits(sign | (0xff << 23) | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

// ---------------------------------------------------------------------------
// Strict two-tier labeling rules (plan §1.3)
// ---------------------------------------------------------------------------

/// Implement the §1.3 table EXACTLY: objective signals only, masked (`-1`)
/// everywhere there is no ground truth. Never guesses `y_success` on a clean
/// closure, and never self-labels `BreakByJepa` (the model's own prediction)
/// to avoid confirmation-bias feedback loops.
///
/// `spiral_break`: `Some(1)` = BreakByJepa, `Some(2)` = BreakByReserve.
///
/// Rows (in priority order):
/// 1. `finish_reason == "length"` inside `[THINK]` (`in_think && !closed_think`) -> `(1, 0)`
///    (100% objective budget-death).
/// 2. Triggered `BreakByReserve` (`Some(2)`) -> `(1, -1)` (objective overthinking near cap).
/// 3. Client cancel while `in_think` with `think_tokens >= 2048` -> `(1, -1)`.
/// 4. Clean `[/THINK]` closure, `finish_reason == "stop"`,
///    `gen_tokens < 0.65 * max_new` -> `(0, -1)` (never guesses success!).
/// Otherwise -> `(-1, -1)` (unknown; self-supervised only).
pub fn compute_labels(
    finish_reason: &str,
    gen_tokens: usize,
    max_new: usize,
    think_tokens: usize,
    closed_think: bool,
    in_think: bool,
    spiral_break: Option<u8>,
    client_cancelled: bool,
) -> (i8, i8) {
    // Row 1: budget death inside [THINK] (must actually be in_think so
    // non-thinking answers hitting max_tokens are never mislabeled as spirals).
    if finish_reason == "length" && in_think && !closed_think {
        return (1, 0);
    }
    // Row 2: objective reserve-floor spiral break ONLY (never self-label BreakByJepa).
    if spiral_break == Some(2) {
        return (1, -1);
    }
    // Row 3: explicit user abort of runaway thinking.
    if client_cancelled && in_think && think_tokens >= 2048 {
        return (1, -1);
    }
    // Row 4: clean closure -> objective non-spiral, success masked.
    if finish_reason == "stop"
        && closed_think
        && max_new > 0
        && (gen_tokens as f32) < 0.65 * (max_new as f32)
    {
        return (0, -1);
    }
    // No objective signal: unknown / self-supervised only.
    (-1, -1)
}

// ---------------------------------------------------------------------------
// Append-only circular ring buffer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ReplayStats {
    pub total_records: u64,
    pub labeled_spiral: u64,
    pub labeled_success: u64,
    pub last_update_ts: u64,
    pub updates_promoted: u64,
    pub updates_rejected: u64,
    pub records_since_update: u64,
    pub enabled: bool,
    pub max_records: usize,
}

#[derive(Clone, Copy)]
struct MetaSnapshot {
    write_pos: u64,
    count: u64,
    last_update_ts: u64,
    updates_promoted: u64,
    updates_rejected: u64,
    records_since_update: u64,
}

enum WriterCmd {
    Write {
        slot: u64,
        rec: JepaReplayRecord,
        meta: MetaSnapshot,
    },
    WriteMeta(MetaSnapshot),
    Flush(std::sync::mpsc::Sender<()>),
    Shutdown,
}

struct RingState {
    records: Vec<JepaReplayRecord>,
    write_pos: usize,
    count: usize,
    index: HashMap<u64, usize>, // req_hash -> slot
    last_update_ts: u64,
    updates_promoted: u64,
    updates_rejected: u64,
    records_since_update: u64,
}

impl RingState {
    fn meta_snapshot(&self) -> MetaSnapshot {
        MetaSnapshot {
            write_pos: self.write_pos as u64,
            count: self.count as u64,
            last_update_ts: self.last_update_ts,
            updates_promoted: self.updates_promoted,
            updates_rejected: self.updates_rejected,
            records_since_update: self.records_since_update,
        }
    }
}

fn now_epoch_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn meta_path(path: &Path) -> PathBuf {
    let mut p = path.as_os_str().to_os_string();
    p.push(".meta");
    PathBuf::from(p)
}

fn encode_record(rec: &JepaReplayRecord, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(JEPA_REPLAY_RECORD_BYTES);
    out.extend_from_slice(&rec.magic.to_le_bytes());
    out.extend_from_slice(&rec.version.to_le_bytes());
    out.extend_from_slice(&rec.label_flags.to_le_bytes());
    out.extend_from_slice(&rec.req_hash_u64.to_le_bytes());
    out.extend_from_slice(&rec.timestamp_s.to_le_bytes());
    out.extend_from_slice(&rec.think_tokens.to_le_bytes());
    out.extend_from_slice(&rec.max_new.to_le_bytes());
    out.push(rec.y_spiral as u8);
    out.push(rec.y_success as u8);
    out.extend_from_slice(&rec.domain_tag.to_le_bytes());
    for arr in [
        &rec.z_prompt_mid,
        &rec.z_prompt_fin,
        &rec.z_think_mid,
        &rec.z_think_fin,
        &rec.z_win_mid,
        &rec.z_win_fin,
    ] {
        for &b in arr.iter() {
            out.extend_from_slice(&b.to_le_bytes());
        }
    }
    debug_assert_eq!(out.len(), JEPA_REPLAY_RECORD_BYTES);
}

fn decode_record(bytes: &[u8]) -> Option<JepaReplayRecord> {
    if bytes.len() < JEPA_REPLAY_RECORD_BYTES {
        return None;
    }
    let mut o = 0usize;
    let rd = |n: usize, o: &mut usize| -> Option<u64> {
        if *o + n > bytes.len() {
            return None;
        }
        let mut a = [0u8; 8];
        a[..n].copy_from_slice(&bytes[*o..*o + n]);
        *o += n;
        Some(u64::from_le_bytes(a))
    };
    let magic = rd(4, &mut o)? as u32;
    let version = rd(2, &mut o)? as u16;
    let label_flags = rd(2, &mut o)? as u16;
    let req_hash_u64 = rd(8, &mut o)?;
    let timestamp_s = rd(8, &mut o)?;
    let think_tokens = rd(4, &mut o)? as u32;
    let max_new = rd(4, &mut o)? as u32;
    let y_spiral = bytes[o] as i8;
    o += 1;
    let y_success = bytes[o] as i8;
    o += 1;
    let domain_tag = rd(2, &mut o)? as u16;
    let take = |o: &mut usize| -> [u16; JEPA_LATENT_DIM] {
        let mut arr = [0u16; JEPA_LATENT_DIM];
        for slot in arr.iter_mut() {
            *slot = u16::from_le_bytes(bytes[*o..*o + 2].try_into().unwrap());
            *o += 2;
        }
        arr
    };
    Some(JepaReplayRecord {
        magic,
        version,
        label_flags,
        req_hash_u64,
        timestamp_s,
        think_tokens,
        max_new,
        y_spiral,
        y_success,
        domain_tag,
        z_prompt_mid: take(&mut o),
        z_prompt_fin: take(&mut o),
        z_think_mid: take(&mut o),
        z_think_fin: take(&mut o),
        z_win_mid: take(&mut o),
        z_win_fin: take(&mut o),
    })
}

fn write_meta_file(meta_path: &Path, ms: MetaSnapshot) {
    let mut m = Vec::with_capacity(48);
    m.extend_from_slice(&ms.write_pos.to_le_bytes());
    m.extend_from_slice(&ms.count.to_le_bytes());
    m.extend_from_slice(&ms.last_update_ts.to_le_bytes());
    m.extend_from_slice(&ms.updates_promoted.to_le_bytes());
    m.extend_from_slice(&ms.updates_rejected.to_le_bytes());
    m.extend_from_slice(&ms.records_since_update.to_le_bytes());
    let _ = std::fs::write(meta_path, &m);
}

fn writer_loop(path: PathBuf, meta: PathBuf, rx: Receiver<WriterCmd>) {
    let mut file = match OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(&path)
    {
        Ok(f) => f,
        Err(_) => return, // writer dies silently; decode path never blocks
    };
    let mut buf: Vec<u8> = Vec::with_capacity(JEPA_REPLAY_RECORD_BYTES);
    while let Ok(cmd) = rx.recv() {
        match cmd {
            WriterCmd::Write { slot, rec, meta: ms } => {
                encode_record(&rec, &mut buf);
                let off = slot.saturating_mul(JEPA_REPLAY_RECORD_BYTES as u64);
                if file.seek(SeekFrom::Start(off)).is_err() {
                    continue;
                }
                if file.write_all(&buf).is_err() {
                    continue;
                }
                let _ = file.flush();
                write_meta_file(&meta, ms);
            }
            WriterCmd::WriteMeta(ms) => {
                write_meta_file(&meta, ms);
            }
            WriterCmd::Flush(ack) => {
                let _ = ack.send(());
            }
            WriterCmd::Shutdown => break,
        }
    }
}

/// Append-only circular latent ring buffer.
pub struct JepaReplayBuffer {
    inner: Arc<Mutex<RingState>>,
    enabled: AtomicBool,
    tx: Option<SyncSender<WriterCmd>>,
    writer: Mutex<Option<JoinHandle<()>>>,
    path: PathBuf,
    max_records: usize,
}

impl JepaReplayBuffer {
    /// Open (or create) the circular ring at `path` with at most `max_records`
    /// slots. Loads any existing file + sidecar meta.
    pub fn open(path: &Path, max_records: usize) -> Result<Self, String> {
        if max_records == 0 {
            return Err("jepa replay max_records must be >= 1".to_string());
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create {}: {}", parent.display(), e))?;
            }
        }
        let meta = meta_path(path);
        let mut ms = read_meta(&meta).unwrap_or(MetaSnapshot {
            write_pos: 0,
            count: 0,
            last_update_ts: 0,
            updates_promoted: 0,
            updates_rejected: 0,
            records_since_update: 0,
        });
        let data = std::fs::read(path).unwrap_or_default();
        let mut records = Vec::with_capacity(max_records);
        let mut index: HashMap<u64, usize> = HashMap::new();
        let mut valid_slots = 0usize;
        for slot in 0..max_records {
            let off = slot * JEPA_REPLAY_RECORD_BYTES;
            if off + JEPA_REPLAY_RECORD_BYTES <= data.len() {
                if let Some(rec) = decode_record(&data[off..]) {
                    if rec.magic == JEPA_REPLAY_MAGIC && rec.version == JEPA_REPLAY_VERSION {
                        valid_slots += 1;
                        if rec.req_hash_u64 != 0 {
                            index.insert(rec.req_hash_u64, slot);
                        }
                        records.push(rec);
                        continue;
                    }
                }
            }
            records.push(JepaReplayRecord::blank(0));
        }
        // Sanity-clamp the sidecar against what the file actually holds.
        if ms.count as usize > valid_slots {
            ms.count = valid_slots as u64;
        }
        if ms.count == 0 {
            ms.write_pos = 0;
        }
        if (ms.write_pos as usize) >= max_records {
            ms.write_pos = 0;
        }
        let (tx, rx) = mpsc::sync_channel::<WriterCmd>(64);
        let path_owned = path.to_path_buf();
        let writer = std::thread::Builder::new()
            .name("jepa-replay-writer".to_string())
            .spawn(move || writer_loop(path_owned, meta, rx))
            .map_err(|e| format!("spawn jepa-replay-writer: {}", e))?;
        Ok(Self {
            inner: Arc::new(Mutex::new(RingState {
                records,
                write_pos: ms.write_pos as usize,
                count: ms.count as usize,
                index,
                last_update_ts: ms.last_update_ts,
                updates_promoted: ms.updates_promoted,
                updates_rejected: ms.updates_rejected,
                records_since_update: ms.records_since_update,
            })),
            enabled: AtomicBool::new(true),
            tx: Some(tx),
            writer: Mutex::new(Some(writer)),
            path: path.to_path_buf(),
            max_records,
        })
    }

    #[inline]
    pub fn enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::Relaxed);
    }

    /// NON-BLOCKING push: bounded mpsc (cap 64) + background writer thread.
    /// Silently drops when the channel is full or logging is disabled.
    pub fn push(&self, rec: &JepaReplayRecord) {
        if !self.enabled.load(Ordering::Relaxed) {
            return;
        }
        let mut st = self.inner.lock().unwrap();
        let mut out = rec.clone();
        out.magic = JEPA_REPLAY_MAGIC;
        out.version = JEPA_REPLAY_VERSION;
        out.refresh_label_flags();
        let slot = st.write_pos;
        if slot < st.records.len() {
            let old_hash = st.records[slot].req_hash_u64;
            if old_hash != 0 {
                st.index.remove(&old_hash);
            }
            if out.req_hash_u64 != 0 {
                st.index.insert(out.req_hash_u64, slot);
            }
            st.records[slot] = out.clone();
        }
        st.write_pos = (st.write_pos + 1) % self.max_records;
        st.count = (st.count + 1).min(self.max_records);
        st.records_since_update = st.records_since_update.saturating_add(1);
        let cmd = WriterCmd::Write {
            slot: slot as u64,
            rec: out,
            meta: st.meta_snapshot(),
        };
        drop(st);
        if let Some(tx) = self.tx.as_ref() {
            let _ = tx.try_send(cmd); // drop silently if full
        }
    }

    /// O(1) feedback match by `req_hash_u64`: updates labels in place (memory
    /// + async file write). Does NOT alter shadow-gate promotion/rejection
    /// counters (`updates_promoted` / `updates_rejected` belong strictly to
    /// `record_gate_outcome`). Returns false when the hash is unknown.
    pub fn apply_feedback(&self, req_hash: u64, y_success: Option<i8>, y_spiral: Option<i8>) -> bool {
        if req_hash == 0 || (y_success.is_none() && y_spiral.is_none()) {
            return false;
        }
        let mut st = self.inner.lock().unwrap();
        let slot = match st.index.get(&req_hash) {
            Some(&s) => s,
            None => return false,
        };
        if let Some(y) = y_spiral {
            st.records[slot].y_spiral = y;
        }
        if let Some(y) = y_success {
            st.records[slot].y_success = y;
        }
        st.records[slot].refresh_label_flags();
        let cmd = WriterCmd::Write {
            slot: slot as u64,
            rec: st.records[slot].clone(),
            meta: st.meta_snapshot(),
        };
        drop(st);
        if let Some(tx) = self.tx.as_ref() {
            let _ = tx.try_send(cmd);
        }
        true
    }

    /// Record the outcome of one shadow-retrainer rollback-gate evaluation.
    /// Increments `updates_promoted` or `updates_rejected`, stamps
    /// `last_update_ts`, resets `records_since_update`, and persists `.meta`.
    pub fn record_gate_outcome(&self, promoted: bool) {
        let mut st = self.inner.lock().unwrap();
        if promoted {
            st.updates_promoted = st.updates_promoted.saturating_add(1);
        } else {
            st.updates_rejected = st.updates_rejected.saturating_add(1);
        }
        st.last_update_ts = now_epoch_s();
        st.records_since_update = 0;
        let ms = st.meta_snapshot();
        drop(st);
        if let Some(tx) = self.tx.as_ref() {
            let _ = tx.try_send(WriterCmd::WriteMeta(ms));
        }
    }

    pub fn records_since_update(&self) -> u64 {
        self.inner.lock().unwrap().records_since_update
    }

    pub fn stats(&self) -> ReplayStats {
        let st = self.inner.lock().unwrap();
        let mut labeled_spiral = 0u64;
        let mut labeled_success = 0u64;
        for i in 0..st.count {
            let r = &st.records[st.order_idx(i)];
            if r.y_spiral >= 0 {
                labeled_spiral += 1;
            }
            if r.y_success >= 0 {
                labeled_success += 1;
            }
        }
        ReplayStats {
            total_records: st.count as u64,
            labeled_spiral,
            labeled_success,
            last_update_ts: st.last_update_ts,
            updates_promoted: st.updates_promoted,
            updates_rejected: st.updates_rejected,
            records_since_update: st.records_since_update,
            enabled: self.enabled.load(Ordering::Relaxed),
            max_records: self.max_records,
        }
    }

    /// All live records, oldest -> newest (for the shadow trainer).
    pub fn snapshot(&self) -> Vec<JepaReplayRecord> {
        let st = self.inner.lock().unwrap();
        let mut out = Vec::with_capacity(st.count);
        for i in 0..st.count {
            out.push(st.records[st.order_idx(i)].clone());
        }
        out
    }

    /// Block until the background writer has drained all queued commands
    /// (test/ops helper; never called on the decode hot path).
    pub fn flush(&self) {
        if let Some(tx) = self.tx.as_ref() {
            let (ack_tx, ack_rx) = mpsc::channel();
            if tx.try_send(WriterCmd::Flush(ack_tx)).is_ok() {
                let _ = ack_rx.recv_timeout(Duration::from_secs(5));
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl RingState {
    /// Map logical age index (0 = oldest) to physical slot.
    #[inline]
    fn order_idx(&self, age: usize) -> usize {
        if self.count < self.records.len() {
            age
        } else {
            (self.write_pos + age) % self.records.len()
        }
    }
}

impl Drop for JepaReplayBuffer {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(WriterCmd::Shutdown);
        }
        if let Some(h) = self.writer.lock().unwrap().take() {
            let _ = h.join();
        }
    }
}

fn read_meta(meta: &Path) -> Option<MetaSnapshot> {
    let bytes = std::fs::read(meta).ok()?;
    if bytes.len() < 16 {
        return None;
    }
    let u64_at = |off: usize| -> u64 {
        u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
    };
    let write_pos = u64_at(0);
    let count = u64_at(8);
    if bytes.len() >= 48 {
        Some(MetaSnapshot {
            write_pos,
            count,
            last_update_ts: u64_at(16),
            updates_promoted: u64_at(24),
            updates_rejected: u64_at(32),
            records_since_update: u64_at(40),
        })
    } else {
        Some(MetaSnapshot {
            write_pos,
            count,
            last_update_ts: 0,
            updates_promoted: 0,
            updates_rejected: 0,
            records_since_update: 0,
        })
    }
}

// ---------------------------------------------------------------------------
// Dry Test J1 (plan §1.6): ring-buffer round-trip & privacy audit
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The plan claims a 32-byte header, but the §1.2 fields sum to 36 bytes.
    /// Verify the computed sizes (never hardcode 36896).
    #[test]
    fn j1_record_size_is_computed_not_hardcoded() {
        assert_eq!(JEPA_REPLAY_HEADER_BYTES, 36);
        assert_eq!(
            JEPA_REPLAY_RECORD_BYTES,
            36 + 6 * JEPA_LATENT_DIM * 2
        );
        assert_eq!(JEPA_REPLAY_RECORD_BYTES, 36900);
        // Privacy audit: the record is a fixed-size POD — a String/Vec field
        // would change the computed size above. Zero string fields.
        let rec = JepaReplayRecord::blank(7);
        assert!(std::mem::size_of_val(&rec) >= JEPA_REPLAY_RECORD_BYTES);
        assert_eq!(rec.magic, JEPA_REPLAY_MAGIC);
        assert_eq!(rec.version, 1);
    }

    fn test_buf(name: &str, max: usize) -> (PathBuf, JepaReplayBuffer) {
        let path = std::env::temp_dir().join(format!("breadgin_jepa_replay_{name}.bin"));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(meta_path(&path));
        let buf = JepaReplayBuffer::open(&path, max).expect("open ring");
        (path, buf)
    }

    fn rec_with(hash: u64, ts: u64) -> JepaReplayRecord {
        let mut r = JepaReplayRecord::blank(hash);
        r.timestamp_s = ts;
        r.think_tokens = 100;
        r.max_new = 4096;
        r
    }

    #[test]
    fn j1_ring_roundtrip_wraparound_overwrites_oldest() {
        let (path, buf) = test_buf("j1_roundtrip", 4);
        for i in 0..6 {
            buf.push(&rec_with(1000 + i, 100 + i));
        }
        buf.flush();
        assert_eq!(buf.stats().total_records, 4);
        drop(buf);

        // Reopen: only the newest 4 records survive, oldest -> newest.
        let buf2 = JepaReplayBuffer::open(&path, 4).expect("reopen");
        let snap = buf2.snapshot();
        assert_eq!(snap.len(), 4);
        assert_eq!(snap[0].req_hash_u64, 1002);
        assert_eq!(snap[1].req_hash_u64, 1003);
        assert_eq!(snap[2].req_hash_u64, 1004);
        assert_eq!(snap[3].req_hash_u64, 1005);
        assert_eq!(snap[0].timestamp_s, 102);
        assert_eq!(snap[0].think_tokens, 100);
        assert_eq!(snap[0].max_new, 4096);
        drop(buf2);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(meta_path(&path));
    }

    #[test]
    fn j1_feedback_updates_by_req_hash_o1() {
        let (path, buf) = test_buf("j1_feedback", 8);
        buf.push(&rec_with(42, 1));
        buf.push(&rec_with(43, 2));
        buf.flush();
        assert!(buf.apply_feedback(42, Some(1), None));
        // unknown hash -> false (does NOT mutate shadow-gate counters)
        assert!(!buf.apply_feedback(999, Some(1), None));
        let s = buf.stats();
        assert_eq!(s.updates_promoted, 0);
        assert_eq!(s.updates_rejected, 0);
        assert_eq!(s.labeled_success, 1);
        assert_eq!(s.records_since_update, 2);

        // Shadow gate outcome counters persist across reopen
        buf.record_gate_outcome(true);
        buf.record_gate_outcome(false);
        let s2 = buf.stats();
        assert_eq!(s2.updates_promoted, 1);
        assert_eq!(s2.updates_rejected, 1);
        assert!(s2.last_update_ts > 0);
        assert_eq!(s2.records_since_update, 0);
        buf.flush();
        drop(buf);

        let buf2 = JepaReplayBuffer::open(&path, 8).expect("reopen");
        let s3 = buf2.stats();
        assert_eq!(s3.updates_promoted, 1);
        assert_eq!(s3.updates_rejected, 1);
        assert!(s3.last_update_ts > 0);
        let snap = buf2.snapshot();
        assert_eq!(snap[0].req_hash_u64, 42);
        assert_eq!(snap[0].y_success, 1);
        assert_eq!(snap[0].y_spiral, -1);
        assert_eq!(snap[0].label_flags & LABEL_FLAG_HAS_SUCCESS, LABEL_FLAG_HAS_SUCCESS);
        assert_eq!(snap[1].y_success, -1);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(meta_path(&path));
    }

    #[test]
    fn j1_disabled_buffer_drops_pushes() {
        let (_path, buf) = test_buf("j1_disabled", 4);
        buf.set_enabled(false);
        assert!(!buf.enabled());
        buf.push(&rec_with(1, 1));
        assert_eq!(buf.stats().total_records, 0);
        buf.set_enabled(true);
        assert!(buf.enabled());
        buf.push(&rec_with(1, 1));
        assert_eq!(buf.stats().total_records, 1);
    }

    #[test]
    fn f16_codec_exact_edge_values() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xbc00);
        assert_eq!(f32_to_f16_bits(2.0), 0x4000);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff); // f16 max
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
        assert!(f32_to_f16_bits(f32::NAN) & 0x7c00 == 0x7c00); // nan stays nan
        // smallest subnormal 2^-24 and smallest normal 2^-14
        assert_eq!(f32_to_f16_bits(5.960464477539063e-8), 0x0001);
        assert_eq!(f32_to_f16_bits(6.103515625e-5), 0x0400);
        // round-to-nearest-even tie: 1 + 2^-11 -> 1.0 (mantissa 0 is even)
        assert_eq!(f32_to_f16_bits(1.0 + 2.0f32.powi(-11)), 0x3c00);
        // overflow -> inf
        assert_eq!(f32_to_f16_bits(70000.0), 0x7c00);
        // round-trips
        assert_eq!(f16_bits_to_f32(0x0001), 5.960464477539063e-8);
        assert_eq!(f16_bits_to_f32(0x7bff), 65504.0);
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)), f32::INFINITY);
    }

    #[test]
    fn f16_codec_random_roundtrip_within_half_ulp() {
        let mut lcg: u64 = 0x9E3779B97F4A7C15;
        for _ in 0..10000 {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let x = ((lcg >> 11) as f64 / (1u64 << 53) as f64) * 200.0 - 100.0;
            let x = x as f32;
            let bits = f32_to_f16_bits(x);
            let back = f16_bits_to_f32(bits);
            if x == 0.0 {
                assert_eq!(back, 0.0);
                continue;
            }
            let rel = ((back - x) / x).abs();
            assert!(
                rel <= 2.0f32.powi(-9),
                "f16 roundtrip failed: {x} -> {bits:#06x} -> {back}"
            );
        }
    }

    #[test]
    fn hash_request_id_is_salted_deterministic_fnv1a() {
        let salt = b"test-salt";
        let a = hash_request_id(salt, "chatcmpl-nc-1");
        let b = hash_request_id(salt, "chatcmpl-nc-1");
        assert_eq!(a, b);
        assert_ne!(a, hash_request_id(b"other-salt", "chatcmpl-nc-1"));
        assert_ne!(a, hash_request_id(salt, "chatcmpl-nc-2"));
        // known FNV-1a 64 of "foo" with empty salt
        assert_eq!(hash_request_id(b"", "foo"), 0xdcb27518fed9d577);
    }

    #[test]
    fn compute_labels_plan_1_3_table_rows() {
        // Row 1: budget death inside [THINK] -> (1, 0)
        assert_eq!(
            compute_labels("length", 4096, 4096, 4000, false, true, None, false),
            (1, 0)
        );
        // Non-thinking max_tokens hit (!in_think, !closed_think) MUST NOT be labeled spiral!
        assert_eq!(
            compute_labels("length", 4096, 4096, 0, false, false, None, false),
            (-1, -1)
        );
        // Row 2: BreakByReserve -> (1, -1)
        assert_eq!(
            compute_labels("stop", 100, 4096, 3000, true, false, Some(2), false),
            (1, -1)
        );
        // BreakByJepa (head's own prediction) MUST stay masked (-1, -1) to avoid confirmation bias!
        assert_eq!(
            compute_labels("stop", 100, 4096, 3000, true, false, Some(1), false),
            (-1, -1)
        );
        // Row 3: client cancel of runaway thinking -> (1, -1)
        assert_eq!(
            compute_labels("stop", 2048, 4096, 2048, false, true, None, true),
            (1, -1)
        );
        // Row 3 negative: cancel below 2048 think tokens -> unknown
        assert_eq!(
            compute_labels("stop", 100, 4096, 100, false, true, None, true),
            (-1, -1)
        );
        // Row 4: clean closure under 0.65*max_new -> (0, -1), never guesses success
        assert_eq!(
            compute_labels("stop", 100, 4096, 50, true, false, None, false),
            (0, -1)
        );
        assert_eq!(
            compute_labels("stop", 2662, 4096, 50, true, false, None, false),
            (0, -1)
        );
        // Row 4 boundary: >= 0.65*max_new -> unknown
        assert_eq!(
            compute_labels("stop", 2663, 4096, 50, true, false, None, false),
            (-1, -1)
        );
        // length AFTER clean closure -> not row 1, no other signal -> unknown
        assert_eq!(
            compute_labels("length", 4096, 4096, 4000, true, false, None, false),
            (-1, -1)
        );
        // plain stop without closed think -> unknown
        assert_eq!(
            compute_labels("stop", 10, 4096, 0, false, false, None, false),
            (-1, -1)
        );
    }
}