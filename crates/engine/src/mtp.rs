//! Qwen4 native MTP draft head (M2a: loader + forward + parity; NO spec-loop
//! wiring — M2b wires it as an alternative drafter behind a flag).
//!
//! Math + tensor map: notes/qwen4/MTP_DESIGN.md. The MTP module is ONE extra
//! decoder layer operating on the 4-branch hyper-connection stream, preceded
//! by an input-construction block (pre_fc_norms + two square fc projections)
//! and followed by a hyper_connection_mixer head into the SHARED target
//! lm_head. All 31 mtp.* tensors are BF16 (quantization ignore list).
//!
//! Input formula (resolved from shapes; assumptions A1/A2 documented in the
//! design doc):
//!   normed_h = branch_rmsnorm(h_prev_stream, pre_fc_norm_hidden)   [S,4,2048]
//!   normed_e = rmsnorm(embed(tok), pre_fc_norm_embedding)          [S,2048]
//!   h_proj   = fc_hidden PER BRANCH (view [S*4,2048] GEMM)         [S,4,2048]
//!   e_proj   = fc_embedding(normed_e)                              [S,2048]
//!   x_stream = h_proj + expand4(e_proj)                            [S,4,2048]
//! then: attn-HC -> QSA (own KV state) -> inject -> ffn-HC -> BF16 MoE ->
//! inject -> mixer head -> shared lm_head -> draft logits.
//!
//! GLM paths are NOT touched; all kernels are the qwen4-only set.

use crate::config::TextConfig;
use crate::model::QsaLayerState;
use crate::model::{DenseMlpWeights, QsaWeights, Qwen4HcWeights};
use crate::qwen4_forward::{qsa_rope_tables, QSA_NI};
use crate::safetensors::{bf16_bytes_to_f32_vec, f32_slice_to_bf16_bytes, ModelShards};
use breadgin_kernels::{
    check, set_device, sync_device, CublasHandle, DeviceBuf,
};
use std::ffi::c_void;
use std::path::Path;
use std::sync::OnceLock;

// MTP geometry (validated against the checkpoint at load; same QSA dims as a
// main-model full_attention layer).
const D: usize = 2048; // hidden
const HC: usize = 4; // hyper-connection branches
const HC_D: usize = HC * D; // 8192 stream width
const LOW: usize = 256; // hc_lowrank
const HQ: usize = 16; // QSA query heads
const HKV: usize = 2; // QSA kv heads
const HD: usize = 256; // QSA head dim
const IH: usize = 4; // indexer query heads
const ID: usize = 128; // indexer head dim
const N_EXP: usize = 256;
const TOPK: usize = 8;
const INTER: usize = 512; // moe_intermediate_size == shared_expert_intermediate_size
const ROT: usize = 64; // baked QSA_ROTARY_DIM (head_dim * partial 0.25)
const EPS: f32 = 1e-6;
const THETA: f64 = 1e7; // mtp.rope_theta

/// Total mtp.* tensor count in the checkpoint (loader validates the full set).
pub const MTP_TENSORS: usize = 31;

// BREADGIN_MTP_PROFILE: per-phase wall-time instrumentation for the MTP drafter
// forward (input build / QSA / router / routed experts / shared expert / head
// mixer + lm_head / argmax). Profile mode syncs the device at each phase
// boundary so elapsed times are true serialized phase costs; behavior is
// unchanged when the env is unset.
fn mtp_prof_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BREADGIN_MTP_PROFILE").is_ok())
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// All 31 MTP tensors on device (BF16). Fields are pub so the parity tests can
/// build synthetic weights without a checkpoint.
pub struct MtpWeights {
    pub pre_fc_norm_hidden: DeviceBuf,    // [8192]
    pub pre_fc_norm_embedding: DeviceBuf, // [2048]
    pub fc_hidden: DeviceBuf,             // [2048, 2048]
    pub fc_embedding: DeviceBuf,          // [2048, 2048]
    pub mixer: Qwen4HcWeights,            // head (no block_inject)
    pub hc_attn: Qwen4HcWeights,          // layer attn HC (with block_inject)
    pub attn: QsaWeights,                 // layer self_attn (QSA)
    pub hc_ffn: Qwen4HcWeights,           // layer ffn HC (with block_inject)
    pub router_weight: DeviceBuf,         // [256, 2048]
    /// Fused routed experts [256*1024, 2048]: expert e occupies rows
    /// [e*1024, (e+1)*1024) = [gate 512; up 512] (assumption A3).
    pub experts_gate_up: DeviceBuf,
    /// Fused routed experts down [256*2048, 512]: expert e rows [e*2048, (e+1)*2048).
    pub experts_down: DeviceBuf,
    pub shared: DenseMlpWeights,   // gate_up fused [1024, 2048] + down [2048, 512]
    pub shared_gate: DeviceBuf,    // [1, 2048]
}

fn load_bf16(shards: &ModelShards, dev: i32, name: &str) -> Result<DeviceBuf, String> {
    let (raw, meta) = shards.get_bytes(name)?;
    if meta.dtype != "BF16" {
        return Err(format!("mtp: {} dtype {} != BF16", name, meta.dtype));
    }
    DeviceBuf::from_bytes(dev, raw)
}

fn load_hc(
    shards: &ModelShards,
    dev: i32,
    prefix: &str,
    with_inject: bool,
) -> Result<Qwen4HcWeights, String> {
    // block_inject_weight [4, 8192] zero-padded to [16, 8192] (same convention
    // as the main-model loader: the GEMM writes [S,16], inject kernels read
    // columns [0,4)).
    let block_inject = if with_inject {
        let raw = load_bf16(shards, dev, &format!("{}.block_inject_weight.weight", prefix))?;
        if raw.bytes != HC * HC_D * 2 {
            return Err(format!("mtp: {} block_inject bytes {}", prefix, raw.bytes));
        }
        let pad = DeviceBuf::alloc_zeroed(dev, 16 * HC_D * 2)?;
        check(
            unsafe { breadgin_kernels::breadgin_memcpy_d2d(pad.as_mut_ptr(), raw.as_ptr(), HC * HC_D * 2) },
            "mtp_inj_pad",
        )?;
        Some(pad)
    } else {
        None
    };
    Ok(Qwen4HcWeights {
        block_inject,
        hc_norm: load_bf16(shards, dev, &format!("{}.hc_norm.weight", prefix))?,
        mix_down: load_bf16(shards, dev, &format!("{}.input_mix_weight_down.weight", prefix))?,
        mix_up: load_bf16(shards, dev, &format!("{}.input_mix_weight_up.weight", prefix))?,
        // MTP drafter HC chains stay BF16 (DP5 phase 2 scope: main-model
        // chains only).
        int8: None,
    })
}

impl MtpWeights {
    /// Load + shape-validate all 31 mtp.* tensors from the MAIN checkpoint dir.
    pub fn load(model_dir: &Path, dev: i32) -> Result<Self, String> {
        set_device(dev)?;
        let shards = ModelShards::open(model_dir, None)?;
        let expect = |name: &str, elems: usize| -> Result<(), String> {
            let (_, meta) = shards.get_bytes(name)?;
            let got: usize = meta.shape.iter().product();
            if got != elems {
                return Err(format!("mtp: {} shape {:?} != {} elems", name, meta.shape, elems));
            }
            Ok(())
        };
        expect("mtp.pre_fc_norm_hidden.weight", HC_D)?;
        expect("mtp.pre_fc_norm_embedding.weight", D)?;
        expect("mtp.fc_hidden.weight", D * D)?;
        expect("mtp.fc_embedding.weight", D * D)?;
        expect("mtp.layers.0.mlp.gate.weight", N_EXP * D)?;
        expect("mtp.layers.0.mlp.experts.gate_up_proj", N_EXP * 2 * INTER * D)?;
        expect("mtp.layers.0.mlp.experts.down_proj", N_EXP * D * INTER)?;
        expect("mtp.layers.0.mlp.shared_expert.gate_proj.weight", INTER * D)?;
        expect("mtp.layers.0.mlp.shared_expert.up_proj.weight", INTER * D)?;
        expect("mtp.layers.0.mlp.shared_expert.down_proj.weight", D * INTER)?;
        expect("mtp.layers.0.mlp.shared_expert_gate.weight", D)?;
        expect("mtp.layers.0.self_attn.q_proj.weight", 2 * HQ * HD * D)?;
        expect("mtp.layers.0.self_attn.k_proj.weight", HKV * HD * D)?;
        expect("mtp.layers.0.self_attn.v_proj.weight", HKV * HD * D)?;
        expect("mtp.layers.0.self_attn.o_proj.weight", D * HQ * HD)?;
        expect("mtp.layers.0.self_attn.q_norm.weight", HD)?;
        expect("mtp.layers.0.self_attn.k_norm.weight", HD)?;
        expect("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", (IH + 1) * ID * D)?;
        expect("mtp.layers.0.self_attn.indexer.q_layernorm.weight", ID)?;
        expect("mtp.layers.0.self_attn.indexer.k_layernorm.weight", ID)?;

        let ap = "mtp.layers.0.self_attn";
        let attn = QsaWeights {
            q_proj: load_bf16(&shards, dev, &format!("{}.q_proj.weight", ap))?,
            k_proj: load_bf16(&shards, dev, &format!("{}.k_proj.weight", ap))?,
            v_proj: load_bf16(&shards, dev, &format!("{}.v_proj.weight", ap))?,
            o_proj: load_bf16(&shards, dev, &format!("{}.o_proj.weight", ap))?,
            q_norm: load_bf16(&shards, dev, &format!("{}.q_norm.weight", ap))?,
            k_norm: load_bf16(&shards, dev, &format!("{}.k_norm.weight", ap))?,
            idx_qk_proj: load_bf16(&shards, dev, &format!("{}.indexer.index_qk_proj.weight", ap))?,
            idx_q_norm: load_bf16(&shards, dev, &format!("{}.indexer.q_layernorm.weight", ap))?,
            idx_k_norm: load_bf16(&shards, dev, &format!("{}.indexer.k_layernorm.weight", ap))?,
        };
        // Shared expert: fuse gate_proj + up_proj into [1024, 2048] (gate first).
        let shared = DenseMlpWeights {
            gate_up_proj: {
                let g = load_bf16(&shards, dev, "mtp.layers.0.mlp.shared_expert.gate_proj.weight")?;
                let u = load_bf16(&shards, dev, "mtp.layers.0.mlp.shared_expert.up_proj.weight")?;
                // D2D copies into a fresh buffer (gate rows then up rows).
                let fused = DeviceBuf::alloc(dev, g.bytes + u.bytes)?;
                check(
                    unsafe { breadgin_kernels::breadgin_memcpy_d2d(fused.as_mut_ptr(), g.as_ptr(), g.bytes) },
                    "mtp_shared_g",
                )?;
                check(
                    unsafe {
                        breadgin_kernels::breadgin_memcpy_d2d(
                            (fused.as_mut_ptr() as *mut u8).add(g.bytes) as *mut c_void,
                            u.as_ptr(),
                            u.bytes,
                        )
                    },
                    "mtp_shared_u",
                )?;
                fused
            },
            down_proj: load_bf16(&shards, dev, "mtp.layers.0.mlp.shared_expert.down_proj.weight")?,
        };
        let w = MtpWeights {
            pre_fc_norm_hidden: load_bf16(&shards, dev, "mtp.pre_fc_norm_hidden.weight")?,
            pre_fc_norm_embedding: load_bf16(&shards, dev, "mtp.pre_fc_norm_embedding.weight")?,
            fc_hidden: load_bf16(&shards, dev, "mtp.fc_hidden.weight")?,
            fc_embedding: load_bf16(&shards, dev, "mtp.fc_embedding.weight")?,
            mixer: load_hc(&shards, dev, "mtp.hyper_connection_mixer", false)?,
            hc_attn: load_hc(&shards, dev, "mtp.layers.0.attn_hyper_connection", true)?,
            attn,
            hc_ffn: load_hc(&shards, dev, "mtp.layers.0.mlp_hyper_connection", true)?,
            router_weight: load_bf16(&shards, dev, "mtp.layers.0.mlp.gate.weight")?,
            experts_gate_up: load_bf16(&shards, dev, "mtp.layers.0.mlp.experts.gate_up_proj")?,
            experts_down: load_bf16(&shards, dev, "mtp.layers.0.mlp.experts.down_proj")?,
            shared,
            shared_gate: load_bf16(&shards, dev, "mtp.layers.0.mlp.shared_expert_gate.weight")?,
        };
        sync_device()?;
        Ok(w)
    }
}

// ---------------------------------------------------------------------------
// Scratch
// ---------------------------------------------------------------------------

struct MtpScratch {
    emb: DeviceBuf,        // [S, D] bf16
    normed_h: DeviceBuf,   // [S, HC*D] bf16
    h_proj: DeviceBuf,     // [S, HC*D] bf16
    e_proj: DeviceBuf,     // [S, D] bf16 (normed_e staging)
    e_out: DeviceBuf,      // [S, D] bf16 (fc_embedding output; NOT in-place —
                           // the split-K GEMM kernel reads the full input row
                           // per output tile, so X==Y corrupts the input)
    e_exp: DeviceBuf,      // [S, HC*D] bf16
    x_stream: DeviceBuf,   // [S, HC*D] bf16 (layer working stream)
    hc_normed: DeviceBuf,  // [S, HC*D]
    hc_low: DeviceBuf,     // [S, LOW]
    hc_mixw: DeviceBuf,    // [S, HC*D]
    hc_mixed: DeviceBuf,   // [S, D]
    hc_inj: DeviceBuf,     // [S, 16]
    sublayer: DeviceBuf,   // [S, D]
    // QSA
    qg: DeviceBuf,         // [S, 2*HQ*HD]
    q: DeviceBuf,          // [S, HQ*HD]
    gate: DeviceBuf,       // [S, HQ*HD]
    k: DeviceBuf,          // [S, HKV*HD]
    v: DeviceBuf,          // [S, HKV*HD]
    idxqk: DeviceBuf,      // [S, (IH+1)*ID]
    idx_q: DeviceBuf,      // [S, IH*ID]
    idx_kraw: DeviceBuf,   // [S, ID]
    indices: DeviceBuf,    // [S, QSA_NI] i32
    attn_out: DeviceBuf,   // [S, HQ*HD]
    cos: DeviceBuf,        // [S, ROT] f32
    sin: DeviceBuf,        // [S, ROT] f32
    // MoE
    router_logits: DeviceBuf, // [S, N_EXP] f32
    topk_idx: DeviceBuf,      // [S, TOPK] i32
    topk_w: DeviceBuf,        // [S, TOPK] f32
    gu_out: DeviceBuf,        // [1, 2*INTER] bf16 (per-assignment)
    inter: DeviceBuf,         // [1, INTER] bf16
    down_all: DeviceBuf,      // [S*TOPK, D] f32 (per-assignment down outputs)
    routed_f32: DeviceBuf,    // [S, D] f32
    shared_gu: DeviceBuf,     // [S, 2*INTER]
    shared_inter: DeviceBuf,  // [S, INTER]
    shared_out: DeviceBuf,    // [S, D]
    sgate: DeviceBuf,         // [S, 16] (N=1 GEMM, first S elems valid)
    moe_out: DeviceBuf,       // [S, D]
    // head
    logits: DeviceBuf,        // [S, vocab] f32
    arg_ids: DeviceBuf,       // [S] i32 device argmax output
    arg_hist: DeviceBuf,      // [8] i32 per-draft-step argmax stash (D2D)
    d_toks: DeviceBuf,        // [S] i32
}

impl MtpScratch {
    fn new(dev: i32, t: usize, vocab: usize) -> Result<Self, String> {
        let bf = |n: usize| n * 2;
        Ok(Self {
            emb: DeviceBuf::alloc(dev, bf(t * D))?,
            normed_h: DeviceBuf::alloc(dev, bf(t * HC_D))?,
            h_proj: DeviceBuf::alloc(dev, bf(t * HC_D))?,
            e_proj: DeviceBuf::alloc(dev, bf(t * D))?,
            e_out: DeviceBuf::alloc(dev, bf(t * D))?,
            e_exp: DeviceBuf::alloc(dev, bf(t * HC_D))?,
            x_stream: DeviceBuf::alloc(dev, bf(t * HC_D))?,
            hc_normed: DeviceBuf::alloc(dev, bf(t * HC_D))?,
            hc_low: DeviceBuf::alloc(dev, bf(t * LOW))?,
            hc_mixw: DeviceBuf::alloc(dev, bf(t * HC_D))?,
            hc_mixed: DeviceBuf::alloc(dev, bf(t * D))?,
            hc_inj: DeviceBuf::alloc(dev, bf(t * 16))?,
            sublayer: DeviceBuf::alloc(dev, bf(t * D))?,
            qg: DeviceBuf::alloc(dev, bf(t * 2 * HQ * HD))?,
            q: DeviceBuf::alloc(dev, bf(t * HQ * HD))?,
            gate: DeviceBuf::alloc(dev, bf(t * HQ * HD))?,
            k: DeviceBuf::alloc(dev, bf(t * HKV * HD))?,
            v: DeviceBuf::alloc(dev, bf(t * HKV * HD))?,
            idxqk: DeviceBuf::alloc(dev, bf(t * (IH + 1) * ID))?,
            idx_q: DeviceBuf::alloc(dev, bf(t * IH * ID))?,
            idx_kraw: DeviceBuf::alloc(dev, bf(t * ID))?,
            indices: DeviceBuf::alloc(dev, t * QSA_NI * 4)?,
            attn_out: DeviceBuf::alloc(dev, bf(t * HQ * HD))?,
            cos: DeviceBuf::alloc(dev, t * ROT * 4)?,
            sin: DeviceBuf::alloc(dev, t * ROT * 4)?,
            router_logits: DeviceBuf::alloc(dev, t * N_EXP * 4)?,
            topk_idx: DeviceBuf::alloc(dev, t * TOPK * 4)?,
            topk_w: DeviceBuf::alloc(dev, t * TOPK * 4)?,
            gu_out: DeviceBuf::alloc(dev, bf(2 * INTER))?,
            inter: DeviceBuf::alloc(dev, bf(INTER))?,
            down_all: DeviceBuf::alloc(dev, t * TOPK * D * 4)?,
            routed_f32: DeviceBuf::alloc(dev, t * D * 4)?,
            shared_gu: DeviceBuf::alloc(dev, bf(t * 2 * INTER))?,
            shared_inter: DeviceBuf::alloc(dev, bf(t * INTER))?,
            shared_out: DeviceBuf::alloc(dev, bf(t * D))?,
            sgate: DeviceBuf::alloc(dev, bf(t * 16))?,
            moe_out: DeviceBuf::alloc(dev, bf(t * D))?,
            logits: DeviceBuf::alloc(dev, t * vocab * 4)?,
            arg_ids: DeviceBuf::alloc(dev, t * 4)?,
            arg_hist: DeviceBuf::alloc(dev, 8 * 4)?,
            d_toks: DeviceBuf::alloc(dev, t * 4)?,
        })
    }
}

// ---------------------------------------------------------------------------
// Drafter
// ---------------------------------------------------------------------------

/// QSA-state snapshot for MTP K>=2 draft rollback (tiny: ~1.5 KiB device).
pub struct MtpStateSnap {
    tail_k: DeviceBuf,
    tail_cs: DeviceBuf,
    d_past: DeviceBuf,
    past: usize,
}

/// The native MTP drafter. Holds RAW DEVICE POINTERS to the shared target
/// `embed_tokens` / `lm_head` buffers (mtp_use_dedicated_embeddings: false)./// Device allocations are stable for the process lifetime; the CALLER must
/// keep the owning buffers alive for the drafter's lifetime (engine stages own
/// them; the parity tests leak them). In the engine path the drafter runs on
/// the LAST stage's GPU and loads its OWN embed_tokens copy (embed lives on
/// stage 0; P2P is disabled so a kernel cannot read cross-device); lm_head is
/// borrowed from the last stage (same GPU, pointer captured).
///
/// Per-slot mutable state lives in [`MtpSlotState`] (QSA KV/pool/tails + the
/// recycled stream + `past`), so the ~1.7 GiB weights are shared across all
/// server slots while each request keeps its own drafter state.
///
/// Spec-loop state discipline (M2b, design doc §4/§6):
/// - `slot.past` = number of tokens ingested into the MTP QSA state. The
///   drafter only ever ingests COMMITTED tokens; K>=2 rollback restores a
///   `MtpStateSnap` (tail_k/tail_cs/d_past — KV/pool rows are position-indexed
///   and simply get overwritten by later ingests at the same positions).
/// - `slot.stream` = the input stream for the NEXT ingestion (slot 0), primed
///   from the target's verify-block pre-mixer stream or recycled from the last
///   layer output (ASSUMPTION A2 self-recursion).
pub struct MtpDrafter {
    dev: i32,
    cublas: CublasHandle,
    w: MtpWeights,
    max_seq: usize,
    sc: MtpScratch,
    embed_ptr: *const c_void,
    lm_head_ptr: *const c_void,
    vocab: usize,
}

/// Per-request mutable MTP drafter state (one per server slot / SeqCache).
pub struct MtpSlotState {
    qsa: QsaLayerState,
    /// Recycled hidden stream [2, HC*D] bf16 (ASSUMPTION A2: the layer output
    /// stream pre-mixer; primed from the target's final pre-mixer stream).
    /// Two slots: an s=2 ingest consumes TWO input streams (the target's
    /// stashed pre-mixer streams at the two ingested positions).
    stream: DeviceBuf,
    past: usize,
    /// Token count of the last forward_step (for the last_topk debug hook).
    last_s: usize,
    max_seq: usize,
    /// Pre-draft QSA snapshot (server fused path): taken after each realignment
    /// / begin, consumed by the NEXT verify's rollback (K>=2 partial accept).
    pub snap: Option<MtpStateSnap>,
    /// Per-slot stochastic draft state for exact Leviathan/Chen rejection sampling at temp > 0.
    pub d_draft_logits: DeviceBuf,
    pub d_draft_ids: DeviceBuf,
    pub d_draft_q_meta: DeviceBuf,
    pub d_draft_q_tid: DeviceBuf,
    pub d_sample_scratch: DeviceBuf,
    pub d_sample_seeds: DeviceBuf,
}

// Safety: all fields are owned device resources (DeviceBuf/CublasHandle are
// Send — StageRunner moves the same types across worker threads). The raw
// pointers target device allocations owned by the engine's stages (or leaked
// test buffers), which outlive the drafter by contract; device addresses are
// unaffected by Rust struct moves.
unsafe impl Send for MtpDrafter {}
unsafe impl Send for MtpSlotState {}

impl MtpDrafter {
    pub fn new(
        dev: i32,
        w: MtpWeights,
        tc: &TextConfig,
        max_seq: usize,
        embed_tokens: &DeviceBuf,
        lm_head: &DeviceBuf,
    ) -> Result<Self, String> {
        set_device(dev)?;
        if tc.hidden_size != D || tc.hc_mult != HC || tc.n_routed_experts != N_EXP {
            return Err("mtp: config dims mismatch (want 2048/4/256)".to_string());
        }
        let embed_ptr = embed_tokens.as_ptr();
        let lm_head_ptr = lm_head.as_ptr();
        Self::with_pointers(dev, w, tc, max_seq, embed_ptr, lm_head_ptr)
    }

    /// Engine-path constructor: load the 31 mtp tensors from the MAIN
    /// checkpoint dir onto `dev` and capture device pointers to the stage's
    /// shared `embed_tokens` / `lm_head` buffers (qwen4 is single-stage: both
    /// live on the drafter's GPU; the stage keeps ownership).
    pub fn load(
        model_dir: &Path,
        dev: i32,
        tc: &TextConfig,
        max_seq: usize,
        embed_tokens: &DeviceBuf,
        lm_head: &DeviceBuf,
    ) -> Result<Self, String> {
        set_device(dev)?;
        let w = MtpWeights::load(model_dir, dev)?;
        let shards = ModelShards::open(model_dir, None)?;
        let (_, emb_meta) = shards.get_bytes("model.language_model.embed_tokens.weight")?;
        if emb_meta.shape != [tc.vocab_size, D] {
            return Err(format!(
                "mtp: embed shape {:?} != [{}, {}]",
                emb_meta.shape, tc.vocab_size, D
            ));
        }
        let embed_ptr = embed_tokens.as_ptr();
        let lm_head_ptr = lm_head.as_ptr();
        MtpDrafter::with_pointers(dev, w, tc, max_seq, embed_ptr, lm_head_ptr)
    }

    fn with_pointers(
        dev: i32,
        w: MtpWeights,
        tc: &TextConfig,
        max_seq: usize,
        embed_ptr: *const c_void,
        lm_head_ptr: *const c_void,
    ) -> Result<Self, String> {
        set_device(dev)?;
        if tc.hidden_size != D || tc.hc_mult != HC || tc.n_routed_experts != N_EXP {
            return Err("mtp: config dims mismatch (want 2048/4/256)".to_string());
        }
        let vocab = tc.vocab_size;
        Ok(Self {
            dev,
            cublas: CublasHandle::new(dev)?,
            w,
            max_seq,
            sc: MtpScratch::new(dev, 2, vocab)?,
            embed_ptr,
            lm_head_ptr,
            vocab,
        })
    }

    /// Allocate the per-request mutable state (QSA KV/pool/tails + recycled
    /// stream). One per server slot / SeqCache.
    pub fn new_slot(&self, tc: &TextConfig) -> Result<MtpSlotState, String> {
        set_device(self.dev)?;
        Ok(MtpSlotState {
            qsa: QsaLayerState::new(self.dev, self.max_seq, tc)?,
            stream: DeviceBuf::alloc_zeroed(self.dev, 2 * HC_D * 2)?,
            past: 0,
            last_s: 1,
            max_seq: self.max_seq,
            snap: None,
            d_draft_logits: DeviceBuf::alloc(self.dev, 8 * self.vocab * 4)?,
            d_draft_ids: DeviceBuf::alloc_zeroed(self.dev, 8 * 4)?,
            d_draft_q_meta: DeviceBuf::alloc_zeroed(self.dev, 8 * 4 * 4)?,
            d_draft_q_tid: DeviceBuf::alloc_zeroed(self.dev, 8 * 4)?,
            d_sample_scratch: DeviceBuf::alloc(self.dev, 16 * 36 * 1024)?,
            d_sample_seeds: DeviceBuf::alloc_zeroed(self.dev, 16 * 8)?,
        })
    }

    pub fn reset_slot(&self, slot: &mut MtpSlotState) -> Result<(), String> {
        set_device(self.dev)?;
        slot.qsa.reset()?;
        slot.past = 0;
        slot.last_s = 1;
        slot.snap = None;
        slot.stream.zero()
    }

    /// Prime the recycled hidden from the target's final pre-mixer stream.
    /// Copies `count` consecutive token streams ([count, HC*D] bf16 rows of a
    /// [S, HC*D] buffer starting at token `idx`) into slots 0..count — an
    /// s-token ingest needs s input streams (count == s, count <= 2).
    pub fn prime_stream(&self, slot: &mut MtpSlotState, src: &DeviceBuf, idx: usize, count: usize) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        let r = (|| -> Result<(), String> {
            assert!(count >= 1 && count <= 2, "count 1..=2");
            check(
                unsafe {
                    breadgin_kernels::breadgin_memcpy_d2d(
                        slot.stream.as_mut_ptr(),
                        (src.as_ptr() as *const u8).add(idx * HC_D * 2) as *const c_void,
                        count * HC_D * 2,
                    )
                },
                "mtp_prime_stream",
            )
        })();
        if mtp_prof_on() {
            eprintln!(
                "[mtpprof] prime count={} ms={:.3}",
                count,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        r
    }

    /// TEST/DEBUG: prime the recycled stream from a host f32 (bf16-rounded)
    /// slice [s, HC*D], s in 1..=2.
    pub fn prime_stream_from_host(&self, slot: &mut MtpSlotState, stream: &[f32]) -> Result<(), String> {
        assert!(stream.len() == HC_D || stream.len() == 2 * HC_D, "stream len");
        set_device(self.dev)?;
        slot.stream.copy_from_host(&f32_slice_to_bf16_bytes(stream))
    }

    /// TEST/DEBUG: download the current recycled stream slot 0 [HC*D] as f32
    /// (bf16 values).
    pub fn current_stream(&self, slot: &MtpSlotState) -> Result<Vec<f32>, String> {
        set_device(self.dev)?;
        let mut raw = vec![0u8; HC_D * 2];
        slot.stream.copy_to_host(&mut raw)?;
        Ok(bf16_bytes_to_f32_vec(&raw))
    }

    pub fn past_len(&self, slot: &MtpSlotState) -> usize {
        slot.past
    }

    /// TEST/DEBUG: the top-8 expert indices + weights from the LAST
    /// forward_step/moe_forward (router flip diagnostics in the parity tests).
    pub fn last_topk(&self, slot: &MtpSlotState) -> Result<(Vec<i32>, Vec<f32>), String> {
        set_device(self.dev)?;
        let s = slot.last_s;
        let mut ib = vec![0u8; s * TOPK * 4];
        let mut wb = vec![0u8; s * TOPK * 4];
        self.sc.topk_idx.copy_to_host(&mut ib)?;
        self.sc.topk_w.copy_to_host(&mut wb)?;
        let idx: Vec<i32> = ib
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let wt: Vec<f32> = wb
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok((idx, wt))
    }

    /// TEST/DEBUG HOOK (a): run ONLY the input construction (embed + pre_fc
    /// norms + fc projections + expand + add) from the current recycled stream
    /// and return x_stream [s, HC*D] as f32 (bf16 values). No state advance.
    pub fn build_input_stream(&self, slot: &mut MtpSlotState, tokens: &[i32]) -> Result<Vec<f32>, String> {
        let s = tokens.len();
        if s == 0 || s > 2 {
            return Err(format!("mtp: batch {} must be 1..=2", s));
        }
        set_device(self.dev)?;
        self.sc
            .d_toks
            .copy_from_host(unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, s * 4) })?;
        self.build_input(slot, s)?;
        sync_device()?;
        let mut raw = vec![0u8; s * HC_D * 2];
        self.sc.x_stream.copy_to_host(&mut raw)?;
        Ok(bf16_bytes_to_f32_vec(&raw))
    }

    /// TEST/DEBUG HOOK (c): run ONLY the BF16 MoE on the given input [s, D]
    /// (f32, bf16-rounded values) and return moe_out [s, D] as f32.
    pub fn moe_debug(&self, x: &[f32], s: usize) -> Result<Vec<f32>, String> {
        if s == 0 || s > 2 {
            return Err(format!("mtp: batch {} must be 1..=2", s));
        }
        set_device(self.dev)?;
        let bytes = f32_slice_to_bf16_bytes(x);
        self.sc.hc_mixed.copy_from_host(&bytes)?;
        self.moe_forward(s)?;
        sync_device()?;
        let mut raw = vec![0u8; s * D * 2];
        self.sc.moe_out.copy_to_host(&mut raw)?;
        Ok(bf16_bytes_to_f32_vec(&raw))
    }

    /// Input construction (shared by forward_step and build_input_stream):
    /// writes x_stream [s, HC*D] into sc.x_stream. Reads slot.stream; the
    /// token ids must already be staged in sc.d_toks.
    fn build_input(&self, slot: &MtpSlotState, s: usize) -> Result<(), String> {
        let sc = &self.sc;
        let w = &self.w;
        let s_i = s as i32;
        let d_i = D as i32;
        let hcd_i = HC_D as i32;

        // emb = embed_tokens[tokens]
        check(
            unsafe {
                breadgin_kernels::breadgin_embedding_bf16(
                    self.embed_ptr,
                    sc.d_toks.as_i32_ptr(),
                    sc.emb.as_mut_ptr(),
                    s_i,
                    d_i,
                )
            },
            "mtp_embed",
        )?;
        // normed_h = branch_rmsnorm(stream, pre_fc_norm_hidden)
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_norm(
                    slot.stream.as_ptr(),
                    w.pre_fc_norm_hidden.as_ptr(),
                    sc.normed_h.as_mut_ptr(),
                    s_i,
                    hcd_i,
                    d_i,
                    EPS,
                )
            },
            "mtp_pre_fc_norm_h",
        )?;
        // h_proj = fc_hidden per branch: [S*4, 2048] @ fc_hidden^T
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_q4(
                    self.cublas.raw,
                    sc.normed_h.as_ptr(),
                    w.fc_hidden.as_ptr(),
                    sc.h_proj.as_mut_ptr(),
                    (s * HC) as i32,
                    d_i,
                    d_i,
                )
            },
            "mtp_fc_hidden",
        )?;
        // normed_e + e_proj. pre_fc_norm_embedding is a Qwen4MoeTextRMSNorm
        // ((1+w) semantics; the checkpoint weight is zero-centered, verified
        // mean~0) so it goes through breadgin_qhc_norm with a single group
        // (C=D, G=D) — same convention as pre_fc_norm_hidden.
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_norm(
                    sc.emb.as_ptr(),
                    w.pre_fc_norm_embedding.as_ptr(),
                    sc.e_proj.as_mut_ptr(), // reuse as normed_e staging
                    s_i,
                    d_i,
                    d_i,
                    EPS,
                )
            },
            "mtp_pre_fc_norm_e",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_q4(
                    self.cublas.raw,
                    sc.e_proj.as_ptr(),
                    w.fc_embedding.as_ptr(),
                    sc.e_out.as_mut_ptr(),
                    s_i,
                    d_i,
                    d_i,
                )
            },
            "mtp_fc_embedding",
        )?;
        // e_exp = expand4(e_out); x_stream = h_proj + e_exp
        check(
            unsafe {
                breadgin_kernels::breadgin_mhc_expand_bf16(sc.e_out.as_ptr(), sc.e_exp.as_mut_ptr(), s_i, HC as i32, d_i)
            },
            "mtp_expand_e",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_add_bf16(
                    sc.h_proj.as_ptr(),
                    sc.e_exp.as_ptr(),
                    sc.x_stream.as_mut_ptr(),
                    (s * HC_D) as i32,
                )
            },
            "mtp_input_add",
        )?;
        Ok(())
    }

    /// One draft step: ingest `tokens` (1..=2 committed token ids) at absolute
    /// positions past..past+s, return draft logits [s, vocab] f32 (row-major;
    /// argmax of the LAST row = the draft token for the next position).
    /// Advances the internal QSA state and recycles the output stream.
    /// (Full-logits variant — parity tests / debug. The spec loop uses
    /// `draft_k`/`ingest_tokens` which never download logits.)
    pub fn forward_step(&self, slot: &mut MtpSlotState, tokens: &[i32]) -> Result<Vec<f32>, String> {
        let s = tokens.len();
        self.run_layer(slot, tokens, std::ptr::null())?;
        // ---- head mixer chain -> lm_head ----
        self.head_mixer(s)?;
        let sc = &self.sc;
        sync_device()?;
        let mut out = vec![0u8; s * self.vocab * 4];
        sc.logits.copy_to_host(&mut out)?;
        let logits: Vec<f32> = out
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok(logits)
    }

    /// Layer body only: input construction + attn HC + QSA + ffn HC + MoE +
    /// injects + stream recycle. NO head. Advances the QSA state by s tokens.
    /// `dev_tok`: when non-null, the (single) input token id is staged from
    /// DEVICE memory (4 B D2D — draft recursion feeds the device argmax id
    /// straight back) instead of the `tokens` host slice; `tokens` is ignored.
    fn run_layer(&self, slot: &mut MtpSlotState, tokens: &[i32], dev_tok: *const c_void) -> Result<(), String> {
        let s = if dev_tok.is_null() { tokens.len() } else { 1 };
        if s == 0 || s > 2 {
            return Err(format!("mtp: batch {} must be 1..=2", s));
        }
        if slot.past + s > slot.max_seq {
            return Err("mtp: past + s exceeds max_seq".to_string());
        }
        set_device(self.dev)?;
        let sc = &self.sc;
        let w = &self.w;
        let s_i = s as i32;
        let d_i = D as i32;
        let prof = mtp_prof_on();

        // d_past for the QSA kernels (device, graph-safe convention).
        slot.qsa.d_past.copy_from_host(&(slot.past as i32).to_le_bytes())?;
        if dev_tok.is_null() {
            sc.d_toks.copy_from_host(unsafe {
                std::slice::from_raw_parts(tokens.as_ptr() as *const u8, s * 4)
            })?;
        } else {
            // Draft recursion: token id from the device argmax (D2D, no host
            // round-trip). Only valid for s == 1.
            check(
                unsafe { breadgin_kernels::breadgin_memcpy_d2d(sc.d_toks.as_mut_ptr(), dev_tok, 4) },
                "mtp_tok_d2d",
            )?;
        }

        // ---- input construction ----
        let t_build = std::time::Instant::now();
        self.build_input(slot, s)?;
        if prof { sync_device()?; }
        let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

        // ---- attn HC mix chain (block_inject) + QSA + o_proj + inject ----
        let t_qsa = std::time::Instant::now();
        self.hc_mix_chain(&w.hc_attn, sc.x_stream.as_ptr(), s)?;
        // ---- QSA attention (own state) ----
        self.qsa_forward(slot, s)?;
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_q4(
                    self.cublas.raw,
                    sc.attn_out.as_ptr(),
                    w.attn.o_proj.as_ptr(),
                    sc.sublayer.as_mut_ptr(),
                    s_i,
                    d_i,
                    (HQ * HD) as i32,
                )
            },
            "mtp_qsa_o",
        )?;
        // ---- residual inject (attn) ----
        self.hc_inject(&sc.sublayer, s)?;
        if prof { sync_device()?; }
        let qsa_ms = t_qsa.elapsed().as_secs_f64() * 1e3;

        // ---- ffn HC mix chain ----
        let t_ffn = std::time::Instant::now();
        self.hc_mix_chain(&w.hc_ffn, sc.x_stream.as_ptr(), s)?;
        if prof { sync_device()?; }
        let ffn_ms = t_ffn.elapsed().as_secs_f64() * 1e3;

        // ---- BF16 MoE ----
        let t_moe = std::time::Instant::now();
        self.moe_forward(s)?;
        if prof { sync_device()?; }
        let moe_ms = t_moe.elapsed().as_secs_f64() * 1e3;

        // ---- residual inject (ffn) ----
        let t_tail = std::time::Instant::now();
        self.hc_inject(&sc.moe_out, s)?;

        // ---- recycle: output stream = post-ffn-inject stream (pre-mixer) ----
        // Keep the LAST ingested token's row: the next self-recursion step
        // (K>=2) feeds the drafted token back with this hidden.
        check(
            unsafe {
                breadgin_kernels::breadgin_memcpy_d2d(
                    slot.stream.as_mut_ptr(),
                    (sc.x_stream.as_ptr() as *const u8).add((s - 1) * HC_D * 2) as *const c_void,
                    HC_D * 2,
                )
            },
            "mtp_recycle",
        )?;
        slot.past += s;
        slot.last_s = s;
        if prof {
            sync_device()?;
            let tail_ms = t_tail.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[mtpprof] layer s={} build_ms={:.3} qsa_ms={:.3} ffnhc_ms={:.3} moe_ms={:.3} tail_ms={:.3}",
                s, build_ms, qsa_ms, ffn_ms, moe_ms, tail_ms
            );
        }
        Ok(())
    }

    /// Head mixer chain + shared lm_head into sc.logits [s, vocab] f32.
    fn head_mixer(&self, s: usize) -> Result<(), String> {
        set_device(self.dev)?;
        let s_i = s as i32;
        let prof = mtp_prof_on();
        let t_mix = std::time::Instant::now();
        self.hc_mix_chain(&self.w.mixer, self.sc.x_stream.as_ptr(), s)?;
        if prof { sync_device()?; }
        let mix_ms = t_mix.elapsed().as_secs_f64() * 1e3;
        // hc_mixed now holds the head's mixed hidden [S, D].
        let t_lm = std::time::Instant::now();
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_to_f32(
                    self.cublas.raw,
                    self.sc.hc_mixed.as_ptr(),
                    self.lm_head_ptr,
                    self.sc.logits.as_f32_mut_ptr(),
                    s_i,
                    self.vocab as i32,
                    D as i32,
                )
            },
            "mtp_lm_head",
        )?;
        if prof {
            sync_device()?;
            let lm_ms = t_lm.elapsed().as_secs_f64() * 1e3;
            eprintln!("[mtpprof] head s={} mixer_ms={:.3} lm_head_ms={:.3}", s, mix_ms, lm_ms);
        }
        Ok(())
    }

    /// Draft k tokens recursively: ingest `anchor` (the last committed token;
    /// `stream` must already be primed for its position) -> device argmax ->
    /// feed back. Advances the QSA state by k tokens. The argmax token id is
    /// fed back to the next layer input via D2D (no per-step host round-trip);
    /// ONE D2H of all k ids happens at the end.
    pub fn draft_k(&self, slot: &mut MtpSlotState, anchor: i32, k: usize) -> Result<Vec<i32>, String> {
        assert!((1..=8).contains(&k), "mtp: draft k must be 1..=8");
        set_device(self.dev)?;
        for i in 0..k {
            // Step 0 ingests the HOST anchor token; steps >= 1 feed the
            // previous step's device argmax id back via D2D (no host copy).
            let (tokens, tok_dev) = if i == 0 {
                (std::slice::from_ref(&anchor), std::ptr::null())
            } else {
                ([0i32].as_slice(), self.sc.arg_ids.as_ptr() as *const c_void)
            };
            self.run_layer(slot, tokens, tok_dev)?;
            self.head_mixer(1)?;
            check(
                unsafe {
                    breadgin_kernels::breadgin_argmax_batch_f32_dev(
                        self.sc.logits.as_f32_ptr(),
                        1,
                        self.vocab as i32,
                        self.sc.arg_ids.as_i32_mut_ptr(),
                    )
                },
                "mtp_argmax",
            )?;
            // Stash the argmax id (D2D) for the final host download.
            check(
                unsafe {
                    breadgin_kernels::breadgin_memcpy_d2d(
                        (self.sc.arg_hist.as_ptr() as *const u8).add(i * 4) as *mut c_void,
                        self.sc.arg_ids.as_ptr(),
                        4,
                    )
                },
                "mtp_arg_hist",
            )?;
        }
        // Single D2H: all k draft token ids.
        let mut b = vec![0u8; 8 * 4];
        self.sc.arg_hist.copy_to_host(&mut b)?;
        Ok((0..k)
            .map(|i| i32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]))
            .collect())
    }

    /// Stochastic variant of `draft_k` for exact lossless Leviathan/Chen rejection sampling
    /// at `temp > 0`. Saves per-step draft logits & filtered `q` metadata in `slot` on GPU
    /// so `nemochonk_spec_reject_sample_f32_dev` can verify in a single fused kernel!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_k_sampled(
        &self,
        slot: &mut MtpSlotState,
        anchor: i32,
        k: usize,
        temp: f32,
        min_p: f32,
        top_k: i32,
        top_p: f32,
        seeds: &[u64],
    ) -> Result<Vec<i32>, String> {
        assert!((1..=8).contains(&k), "mtp: draft k must be 1..=8");
        set_device(self.dev)?;
        let seed_bytes = unsafe {
            std::slice::from_raw_parts(seeds.as_ptr() as *const u8, k * 8)
        };
        slot.d_sample_seeds.copy_from_host_async(seed_bytes)?;

        for i in 0..k {
            let (tokens, tok_dev) = if i == 0 {
                (std::slice::from_ref(&anchor), std::ptr::null())
            } else {
                let prev_ptr = unsafe { (slot.d_draft_ids.as_ptr() as *const i32).add(i - 1) };
                ([0i32].as_slice(), prev_ptr as *const c_void)
            };
            self.run_layer(slot, tokens, tok_dev)?;
            self.head_mixer(1)?;

            let dst_logits = unsafe {
                (slot.d_draft_logits.as_mut_ptr() as *mut f32).add(i * self.vocab)
            };
            check(
                unsafe {
                    breadgin_kernels::breadgin_memcpy_d2d_async(
                        dst_logits as *mut c_void,
                        self.sc.logits.as_ptr(),
                        self.vocab * 4,
                    )
                },
                "mtp_draft_logits_d2d",
            )?;
            let d_seed_i = unsafe { (slot.d_sample_seeds.as_ptr() as *const u64).add(i) };
            let d_out_i = unsafe { (slot.d_draft_ids.as_mut_ptr() as *mut i32).add(i) };
            let d_qm_i = unsafe { (slot.d_draft_q_meta.as_mut_ptr() as *mut f32).add(i * 4) };
            let d_qt_i = unsafe { (slot.d_draft_q_tid.as_mut_ptr() as *mut i32).add(i) };
            check(
                unsafe {
                    breadgin_kernels::nemochonk_sample_batch_f32_dev(
                        self.sc.logits.as_f32_ptr(),
                        slot.d_sample_scratch.as_mut_ptr(),
                        1,
                        self.vocab as i32,
                        temp,
                        min_p,
                        top_k,
                        top_p,
                        d_seed_i,
                        d_out_i,
                        d_qm_i,
                        d_qt_i,
                    )
                },
                "mtp_draft_sample_gpu",
            )?;
        }
        let mut b = vec![0u8; 8 * 4];
        slot.d_draft_ids.copy_to_host(&mut b)?;
        Ok((0..k)
            .map(|i| i32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]))
            .collect())
    }

    /// Realignment ingest: run the layer body over already-COMMITTED tokens
    /// (no head, no logits). Used after a verify pass to fold accepted draft
    /// tokens into the MTP QSA state; `stream` must be primed for the first
    /// token's position. Tokens are processed in chunks of <=2 (s=2 ingests
    /// consume two primed stream slots).
    pub fn ingest_tokens(&self, slot: &mut MtpSlotState, tokens: &[i32]) -> Result<(), String> {
        for ch in tokens.chunks(2) {
            self.run_layer(slot, ch, std::ptr::null())?;
        }
        Ok(())
    }

    /// QSA-state snapshot for K>=2 rollback (design doc §6): tail_k/tail_cs/
    /// d_past are the only position-ORDERED state; KV/pool rows are
    /// position-indexed and simply get overwritten by later ingests at the
    /// same positions (stale rows beyond the committed prefix are never READ:
    /// attention only reads positions < the current one).
    pub fn snapshot_state(&self, slot: &MtpSlotState) -> Result<MtpStateSnap, String> {
        set_device(self.dev)?;
        let tail_k = DeviceBuf::alloc(self.dev, slot.qsa.tail_k.bytes)?;
        let tail_cs = DeviceBuf::alloc(self.dev, slot.qsa.tail_cs.bytes)?;
        let d_past = DeviceBuf::alloc(self.dev, slot.qsa.d_past.bytes)?;
        check(
            unsafe { breadgin_kernels::breadgin_memcpy_d2d(tail_k.as_mut_ptr(), slot.qsa.tail_k.as_ptr(), tail_k.bytes) },
            "mtp_snap_k",
        )?;
        check(
            unsafe { breadgin_kernels::breadgin_memcpy_d2d(tail_cs.as_mut_ptr(), slot.qsa.tail_cs.as_ptr(), tail_cs.bytes) },
            "mtp_snap_cs",
        )?;
        check(
            unsafe { breadgin_kernels::breadgin_memcpy_d2d(d_past.as_mut_ptr(), slot.qsa.d_past.as_ptr(), d_past.bytes) },
            "mtp_snap_past",
        )?;
        sync_device()?;
        Ok(MtpStateSnap { tail_k, tail_cs, d_past, past: slot.past })
    }

    pub fn restore_state(&self, slot: &mut MtpSlotState, snap: &MtpStateSnap) -> Result<(), String> {
        set_device(self.dev)?;
        check(
            unsafe { breadgin_kernels::breadgin_memcpy_d2d(slot.qsa.tail_k.as_mut_ptr(), snap.tail_k.as_ptr(), snap.tail_k.bytes) },
            "mtp_rest_k",
        )?;
        check(
            unsafe { breadgin_kernels::breadgin_memcpy_d2d(slot.qsa.tail_cs.as_mut_ptr(), snap.tail_cs.as_ptr(), snap.tail_cs.bytes) },
            "mtp_rest_cs",
        )?;
        check(
            unsafe { breadgin_kernels::breadgin_memcpy_d2d(slot.qsa.d_past.as_mut_ptr(), snap.d_past.as_ptr(), snap.d_past.bytes) },
            "mtp_rest_past",
        )?;
        slot.past = snap.past;
        Ok(())
    }

    /// Qwen4 gated-residual HC mix chain (hc_norm -> down/silu -> up/sigmoid ->
    /// mean) on `x` [S, HC*D], writing mixed [S, D] into sc.hc_mixed and (when
    /// the block has block_inject) inj [S, 16] into sc.hc_inj.
    fn hc_mix_chain(&self, hc: &Qwen4HcWeights, x: *const c_void, s: usize) -> Result<(), String> {
        let sc = &self.sc;
        let s_i = s as i32;
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_norm(
                    x,
                    hc.hc_norm.as_ptr(),
                    sc.hc_normed.as_mut_ptr(),
                    s_i,
                    HC_D as i32,
                    D as i32,
                    EPS,
                )
            },
            "mtp_hc_norm",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_q4(
                    self.cublas.raw,
                    sc.hc_normed.as_ptr(),
                    hc.mix_down.as_ptr(),
                    sc.hc_low.as_mut_ptr(),
                    s_i,
                    LOW as i32,
                    HC_D as i32,
                )
            },
            "mtp_hc_down",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_silu_div(
                    sc.hc_low.as_ptr(),
                    sc.hc_low.as_mut_ptr(),
                    (s * LOW) as i64,
                    HC as f32,
                )
            },
            "mtp_hc_silu",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_q4(
                    self.cublas.raw,
                    sc.hc_low.as_ptr(),
                    hc.mix_up.as_ptr(),
                    sc.hc_mixw.as_mut_ptr(),
                    s_i,
                    HC_D as i32,
                    LOW as i32,
                )
            },
            "mtp_hc_up",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_sigmoid(sc.hc_mixw.as_ptr(), sc.hc_mixw.as_mut_ptr(), (s * HC_D) as i64)
            },
            "mtp_hc_sigmoid",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_mix_mean(
                    sc.hc_mixw.as_ptr(),
                    sc.hc_normed.as_ptr(),
                    sc.hc_mixed.as_mut_ptr(),
                    s_i,
                    HC as i32,
                    D as i32,
                )
            },
            "mtp_hc_mix_mean",
        )?;
        if let Some(inj_w) = &hc.block_inject {
            check(
                unsafe {
                    breadgin_kernels::breadgin_linear_bf16_q4(
                        self.cublas.raw,
                        sc.hc_normed.as_ptr(),
                        inj_w.as_ptr(),
                        sc.hc_inj.as_mut_ptr(),
                        s_i,
                        16,
                        HC_D as i32,
                    )
                },
                "mtp_hc_inj_gemm",
            )?;
            check(
                unsafe {
                    breadgin_kernels::breadgin_qhc_sigmoid2_div(
                        sc.hc_inj.as_ptr(),
                        sc.hc_inj.as_mut_ptr(),
                        (s * 16) as i64,
                        HC as f32,
                    )
                },
                "mtp_hc_inj_act",
            )?;
        }
        Ok(())
    }

    /// Residual inject: stream += sublayer_out * inj_w (branch-wise), in place
    /// on sc.x_stream. `out` is the CURRENT block's sub-layer output (attn
    /// o_proj output / MoE output); requires hc_mix_chain to have run for that
    /// block (sc.hc_inj = inject weights).
    fn hc_inject(&self, out: &DeviceBuf, s: usize) -> Result<(), String> {
        let sc = &self.sc;
        check(
            unsafe {
                breadgin_kernels::breadgin_qhc_inject_apply(
                    sc.x_stream.as_ptr(),
                    out.as_ptr(),
                    sc.hc_inj.as_ptr(),
                    sc.x_stream.as_mut_ptr(),
                    s as i32,
                    HC as i32,
                    D as i32,
                    16,
                )
            },
            "mtp_inject",
        )
    }

    /// QSA attention forward: sc.hc_mixed [S, D] -> sc.attn_out [S, HQ*HD]
    /// (pre-o_proj). Mirrors run_qsa_forward's eager (non-speculative) path
    /// with the drafter's OWN state; d_past = self.qsa.d_past.
    fn qsa_forward(&self, slot: &MtpSlotState, s: usize) -> Result<(), String> {
        let sc = &self.sc;
        let w = &self.w.attn;
        let qst = &slot.qsa;
        let s_i = s as i32;
        let d_past = qst.d_past.as_i32_ptr();
        let max_blocks = qst.max_seq.div_ceil(4);
        let prof = mtp_prof_on();
        let t_proj = std::time::Instant::now();

        // q_proj -> de-interleave -> per-head RMSNorm.
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_q4(
                    self.cublas.raw,
                    sc.hc_mixed.as_ptr(),
                    w.q_proj.as_ptr(),
                    sc.qg.as_mut_ptr(),
                    s_i,
                    (2 * HQ * HD) as i32,
                    D as i32,
                )
            },
            "mtp_qsa_qproj",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_split_qgate(
                    sc.qg.as_ptr(),
                    sc.q.as_mut_ptr(),
                    sc.gate.as_mut_ptr(),
                    s_i,
                    HQ as i32,
                    HD as i32,
                )
            },
            "mtp_qsa_split",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_head_norm(
                    sc.q.as_ptr(),
                    w.q_norm.as_ptr(),
                    sc.q.as_mut_ptr(),
                    s_i,
                    HQ as i32,
                    HD as i32,
                    EPS,
                )
            },
            "mtp_qsa_qnorm",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_q4(
                    self.cublas.raw,
                    sc.hc_mixed.as_ptr(),
                    w.k_proj.as_ptr(),
                    sc.k.as_mut_ptr(),
                    s_i,
                    (HKV * HD) as i32,
                    D as i32,
                )
            },
            "mtp_qsa_kproj",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_q4(
                    self.cublas.raw,
                    sc.hc_mixed.as_ptr(),
                    w.v_proj.as_ptr(),
                    sc.v.as_mut_ptr(),
                    s_i,
                    (HKV * HD) as i32,
                    D as i32,
                )
            },
            "mtp_qsa_vproj",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_head_norm(
                    sc.k.as_ptr(),
                    w.k_norm.as_ptr(),
                    sc.k.as_mut_ptr(),
                    s_i,
                    HKV as i32,
                    HD as i32,
                    EPS,
                )
            },
            "mtp_qsa_knorm",
        )?;
        // Indexer: q/k split, q norm (k stays RAW).
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_q4(
                    self.cublas.raw,
                    sc.hc_mixed.as_ptr(),
                    w.idx_qk_proj.as_ptr(),
                    sc.idxqk.as_mut_ptr(),
                    s_i,
                    ((IH + 1) * ID) as i32,
                    D as i32,
                )
            },
            "mtp_qsa_idxproj",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_split_2d_bf16(
                    sc.idxqk.as_ptr(),
                    sc.idx_q.as_mut_ptr(),
                    sc.idx_kraw.as_mut_ptr(),
                    s_i,
                    (IH * ID) as i32,
                    ID as i32,
                )
            },
            "mtp_qsa_idxsplit",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_head_norm(
                    sc.idx_q.as_ptr(),
                    w.idx_q_norm.as_ptr(),
                    sc.idx_q.as_mut_ptr(),
                    s_i,
                    IH as i32,
                    ID as i32,
                    EPS,
                )
            },
            "mtp_qsa_idxqnorm",
        )?;
        // Partial RoPE tables (host) + rope on q/k and indexer q.
        if prof { sync_device()?; }
        let proj_ms = t_proj.elapsed().as_secs_f64() * 1e3;
        let t_rope = std::time::Instant::now();
        let (cos, sin) = qsa_rope_tables(s, slot.past, THETA);
        sc.cos.copy_from_host(unsafe {
            std::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4)
        })?;
        sc.sin.copy_from_host(unsafe {
            std::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4)
        })?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_rope(
                    sc.q.as_mut_ptr(),
                    sc.k.as_mut_ptr(),
                    sc.cos.as_f32_ptr(),
                    sc.sin.as_f32_ptr(),
                    s_i,
                    1,
                    HQ as i32,
                    HKV as i32,
                    HD as i32,
                )
            },
            "mtp_qsa_rope",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_rope(
                    sc.idx_q.as_mut_ptr(),
                    std::ptr::null_mut(),
                    sc.cos.as_f32_ptr(),
                    sc.sin.as_f32_ptr(),
                    s_i,
                    1,
                    IH as i32,
                    0,
                    ID as i32,
                )
            },
            "mtp_qsa_idxrope",
        )?;
        // Pool append + tail rotate.
        if prof { sync_device()?; }
        let rope_ms = t_rope.elapsed().as_secs_f64() * 1e3;
        let t_pool = std::time::Instant::now();
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_pool_append(
                    sc.idx_kraw.as_ptr(),
                    sc.cos.as_f32_ptr(),
                    sc.sin.as_f32_ptr(),
                    qst.tail_k.as_mut_ptr(),
                    qst.tail_cs.as_f32_mut_ptr(),
                    d_past,
                    qst.pool.as_mut_ptr(),
                    w.idx_k_norm.as_ptr(),
                    s_i,
                    1,
                    max_blocks as i32,
                )
            },
            "mtp_qsa_pool",
        )?;
        // Block top-k (MTP-only variant: parallel stable rank-count instead of
        // the shared kernel's 512-iteration serial argmax; bitwise-identical
        // selection, sized for the drafter's tiny batch).
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_indexer_topk_mtp(
                    sc.idx_q.as_ptr(),
                    qst.pool.as_ptr(),
                    d_past,
                    sc.indices.as_i32_mut_ptr(),
                    s_i,
                    1,
                    max_blocks as i32,
                )
            },
            "mtp_qsa_topk",
        )?;
        // Append roped K + V.
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_cache_append(
                    sc.k.as_ptr(),
                    sc.v.as_ptr(),
                    qst.k_cache.as_mut_ptr(),
                    qst.v_cache.as_mut_ptr(),
                    d_past,
                    s_i,
                    HKV as i32,
                    HD as i32,
                    qst.max_seq as i32,
                )
            },
            "mtp_qsa_append",
        )?;
        // Sparse attention (MTP-only variant: chunked barrier schedule,
        // output parity <=1e-2, not bitwise (accumulation order differs);
        // latency-optimized at tiny batch).
        if prof { sync_device()?; }
        let pool_ms = t_pool.elapsed().as_secs_f64() * 1e3;
        let t_attn = std::time::Instant::now();
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_attn_mtp(
                    sc.q.as_ptr(),
                    qst.k_cache.as_ptr(),
                    qst.v_cache.as_ptr(),
                    sc.indices.as_i32_ptr(),
                    sc.attn_out.as_mut_ptr(),
                    s_i,
                    1,
                    qst.max_seq as i32,
                    HQ as i32,
                    HKV as i32,
                )
            },
            "mtp_qsa_attn",
        )?;
        // Output gating: out *= sigmoid(gate).
        check(
            unsafe {
                breadgin_kernels::breadgin_qsa_mul_sigmoid(
                    sc.attn_out.as_mut_ptr(),
                    sc.gate.as_ptr(),
                    (s * HQ * HD) as i64,
                )
            },
            "mtp_qsa_gate",
        )?;
        if prof {
            sync_device()?;
            eprintln!(
                "[mtpprof] qsa s={} proj_ms={:.3} rope_ms={:.3} pool_ms={:.3} attn_ms={:.3}",
                s,
                proj_ms,
                rope_ms,
                pool_ms,
                t_attn.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }

    /// BF16 fused MoE: FP32 softmax router -> top-8-on-probs -> renorm ->
    /// per-assignment BF16 GEMV chain (fused gate_up -> swiglu -> down-to-f32)
    /// with per-assignment outputs stored ON DEVICE in down_all [s*TOPK, D]
    /// and the weighted f32 routed sum accumulated ON GPU by
    /// breadgin_qwen4_moe_scatter_add (k-ascending order per token — bitwise
    /// identical to the old host accumulation). Only the top-k INDICES come
    /// back to host (s*8*4 B, needed for the per-expert weight pointer
    /// offsets); routing weights stay on device. Then sigmoid-gated shared
    /// expert combine (GPU).
    fn moe_forward(&self, s: usize) -> Result<(), String> {
        let sc = &self.sc;
        let w = &self.w;
        let s_i = s as i32;
        let prof = mtp_prof_on();
        let mut syncs = 0usize;

        // Router logits (FP32) + softmax-top8-renorm.
        let t_router = std::time::Instant::now();
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_to_f32_sinv(
                    self.cublas.raw,
                    sc.hc_mixed.as_ptr(),
                    w.router_weight.as_ptr(),
                    sc.router_logits.as_f32_mut_ptr(),
                    s_i,
                    N_EXP as i32,
                    D as i32,
                )
            },
            "mtp_router_logits",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qwen4_router_topk(
                    sc.router_logits.as_f32_ptr(),
                    sc.topk_idx.as_i32_mut_ptr(),
                    sc.topk_w.as_f32_mut_ptr(),
                    s_i,
                    N_EXP as i32,
                    TOPK as i32,
                )
            },
            "mtp_router_topk",
        )?;
        sync_device()?;
        let mut idx_b = vec![0u8; s * TOPK * 4];
        sc.topk_idx.copy_to_host(&mut idx_b)?;
        syncs += 1;
        // topk_w stays on device — the scatter-add kernel consumes it there.
        if prof { sync_device()?; }
        let router_ms = t_router.elapsed().as_secs_f64() * 1e3;
        let idx: Vec<i32> = idx_b
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();

        // Routed experts: per-assignment GEMV chain, GPU f32 accumulation.
        let t_routed = std::time::Instant::now();
        for t in 0..s {
            let x_t = unsafe { (sc.hc_mixed.as_ptr() as *const u8).add(t * D * 2) } as *const c_void;
            for k in 0..TOPK {
                let e = idx[t * TOPK + k] as usize;
                let gu_e = unsafe { (w.experts_gate_up.as_ptr() as *const u8).add(e * 2 * INTER * D * 2) } as *const c_void;
                let dn_e = unsafe { (w.experts_down.as_ptr() as *const u8).add(e * D * INTER * 2) } as *const c_void;
                check(
                    unsafe {
                        breadgin_kernels::breadgin_linear_bf16(
                            self.cublas.raw, x_t, gu_e,
                            sc.gu_out.as_mut_ptr(), 1, (2 * INTER) as i32, D as i32,
                        )
                    },
                    "mtp_expert_gu",
                )?;
                check(
                    unsafe {
                        breadgin_kernels::breadgin_clamped_swiglu_fused_bf16(
                            sc.gu_out.as_ptr(), sc.inter.as_mut_ptr(), 1, INTER as i32, 0.0,
                        )
                    },
                    "mtp_expert_swiglu",
                )?;
                // Down GEMV -> per-assignment row of down_all [s*TOPK, D].
                check(
                    unsafe {
                        breadgin_kernels::breadgin_linear_bf16_to_f32(
                            self.cublas.raw, sc.inter.as_ptr(), dn_e,
                            sc.down_all.as_f32_mut_ptr().add((t * TOPK + k) * D), 1, D as i32, INTER as i32,
                        )
                    },
                    "mtp_expert_down",
                )?;
            }
        }
        // Weighted routed sum on GPU: routed_f32[t] = sum_k w[t,k]*down_all[t*TOPK+k]
        // (k-ascending f32 order — bitwise identical to the old host loop).
        check(
            unsafe {
                breadgin_kernels::breadgin_qwen4_moe_scatter_add(
                    sc.down_all.as_f32_ptr(),
                    sc.topk_w.as_f32_ptr(),
                    sc.routed_f32.as_f32_mut_ptr(),
                    s_i,
                    TOPK as i32,
                    D as i32,
                )
            },
            "mtp_moe_scatter",
        )?;
        if prof { sync_device()?; }
        let routed_ms = t_routed.elapsed().as_secs_f64() * 1e3;

        // Shared expert (BF16) + sigmoid gate combine.
        let t_shared = std::time::Instant::now();
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_q4(
                    self.cublas.raw,
                    sc.hc_mixed.as_ptr(),
                    w.shared.gate_up_proj.as_ptr(),
                    sc.shared_gu.as_mut_ptr(),
                    s_i,
                    (2 * INTER) as i32,
                    D as i32,
                )
            },
            "mtp_shared_gu",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_clamped_swiglu_fused_bf16(
                    sc.shared_gu.as_ptr(), sc.shared_inter.as_mut_ptr(), s_i, INTER as i32, 0.0,
                )
            },
            "mtp_shared_swiglu",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_q4(
                    self.cublas.raw,
                    sc.shared_inter.as_ptr(),
                    w.shared.down_proj.as_ptr(),
                    sc.shared_out.as_mut_ptr(),
                    s_i,
                    D as i32,
                    INTER as i32,
                )
            },
            "mtp_shared_down",
        )?;
        // N=1 GEMM: shared_expert_gate [1, D]; output lands in the first s
        // elements of the padded [S, 16] buffer (qwen4_shared_gate reads it
        // linearly — same convention as the main model).
        check(
            unsafe {
                breadgin_kernels::breadgin_linear_bf16_q4(
                    self.cublas.raw,
                    sc.hc_mixed.as_ptr(),
                    w.shared_gate.as_ptr(),
                    sc.sgate.as_mut_ptr(),
                    s_i,
                    1,
                    D as i32,
                )
            },
            "mtp_shared_gate",
        )?;
        check(
            unsafe {
                breadgin_kernels::breadgin_qwen4_shared_gate(
                    sc.sgate.as_ptr(),
                    sc.shared_out.as_ptr(),
                    sc.routed_f32.as_f32_ptr(),
                    sc.moe_out.as_mut_ptr(),
                    s_i,
                    D as i32,
                )
            },
            "mtp_shared_combine",
        )?;
        if prof {
            sync_device()?;
            let shared_ms = t_shared.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[mtpprof] moe s={} router_ms={:.3} routed_ms={:.3} d2h_syncs={} shared_ms={:.3}",
                s, router_ms, routed_ms, syncs, shared_ms
            );
        }
        Ok(())
    }
}
