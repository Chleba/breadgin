//! OpenAI-compatible HTTP/SSE server & `infer-kit` `InferenceBackend` adapter
//! for NemoChonk-Nano-95B (`mistral_large5`).
//!
//! Kept isolated from the GLM-5.3-Flash serving handlers in `main.rs` so the
//! production GLM path stays byte-identical.

use crate::dashboard::{DashboardHub, DASHBOARD_HTML};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use breadgin_engine::chat::ChatMessage;
use breadgin_engine::model::SamplingParams;
use breadgin_engine::nemochonk::chat::{
    parse_tool_calls_v15, split_reasoning_v15, NemoChonkChatTemplate, ReasoningEffort,
    V15StreamDelta, V15StreamParser,
};
use breadgin_engine::nemochonk::jepa::JepaMode;
use breadgin_engine::nemochonk::jepa_online::{shadow_update_now, JepaOnlineConfig};
use breadgin_engine::nemochonk::jepa_replay::{
    compute_labels, f32_to_f16_bits, hash_request_id, JepaReplayBuffer, JepaReplayRecord,
};
use breadgin_engine::nemochonk::pipeline::{NemoChonkPipeline, NemoChonkTokenizer};
use breadgin_engine::nemochonk::pool::{NemoChonkReplicaPool, PoolSlotLease};
use breadgin_engine::pipeline::{JepaCompletionLabel, PrefillReady};
use infer_kit::backend::{
    BackendMessage, GenOutput, GenParams, InferenceBackend, ParsedToolCalls, PrefillMeta,
    ToolCallInfo,
};
use infer_kit::orchestrator::extract_prompt_preview;
use infer_kit::sandbox::SandboxMode;
use serde::Deserialize;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Semaphore;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt as _;

/// Detect a NemoChonk / Mistral Large 5 consolidated checkpoint directory.
pub fn is_nemochonk_model_dir(model_dir: &Path) -> bool {
    model_dir.join("params.json").is_file()
        && model_dir.join("consolidated.safetensors.index.json").is_file()
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// 16 random bytes for request-id hashing (per-process; /dev/urandom with a
/// nanosecond-time fallback mix — no external rand dependency).
fn random_jepa_salt() -> [u8; 16] {
    use std::io::Read;
    let mut salt = [0u8; 16];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let _ = f.read_exact(&mut salt);
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut mix = [0u8; 16];
    for (i, b) in mix.iter_mut().enumerate() {
        *b = ((nanos >> (8 * (i % 8))) ^ (i as u64)) as u8;
    }
    for i in 0..16 {
        salt[i] ^= mix[i];
    }
    salt
}

static NC_REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_nc_req_id(prefix: &str) -> String {
    let seq = NC_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{}-{}-{}", prefix, unix_ts(), seq)
}

/// Encode one mean-pooled latent vector to IEEE f16 bits; missing vectors
/// become zeros.
fn enc_z(v: &Option<Vec<f32>>) -> [u16; 3072] {
    match v {
        Some(vals) => {
            let mut arr = [0u16; 3072];
            for (slot, x) in arr.iter_mut().zip(vals.iter()) {
                *slot = f32_to_f16_bits(*x);
            }
            arr
        }
        None => [0u16; 3072],
    }
}

/// Build + push one anonymous latent replay record from a completed
/// generation. NEVER stores text: only the salted request-id hash, label
/// flags and FP16 latent snapshots (see docs plan §1.2/§1.3).
fn push_jepa_record(
    replay: Option<&Arc<JepaReplayBuffer>>,
    salt: &[u8; 16],
    req_id: &str,
    lbl: &JepaCompletionLabel,
    domain_tag: u16,
) {
    let Some(buf) = replay else { return };
    if !buf.enabled() {
        return;
    }
    let (y_spiral, y_success) = compute_labels(
        &lbl.finish_reason,
        lbl.gen_tokens,
        lbl.max_new,
        lbl.think_tokens,
        lbl.closed_think,
        lbl.in_think,
        lbl.spiral_break,
        lbl.client_cancelled,
    );
    let mut rec = JepaReplayRecord {
        magic: 0x4A45_5041,
        version: 1,
        label_flags: 0,
        req_hash_u64: hash_request_id(salt, req_id),
        timestamp_s: unix_ts(),
        think_tokens: lbl.think_tokens as u32,
        max_new: lbl.max_new as u32,
        y_spiral,
        y_success,
        domain_tag,
        z_prompt_mid: enc_z(&lbl.z_prompt_mid),
        z_prompt_fin: enc_z(&lbl.z_prompt_fin),
        z_think_mid: enc_z(&lbl.z_think_mid),
        z_think_fin: enc_z(&lbl.z_think_fin),
        z_win_mid: enc_z(&lbl.z_win_mid),
        z_win_fin: enc_z(&lbl.z_win_fin),
    };
    rec.refresh_label_flags();
    buf.push(&rec);
}

fn jepa_replay_stats_json(buf: &JepaReplayBuffer) -> serde_json::Value {
    let s = buf.stats();
    serde_json::json!({
        "total_records": s.total_records,
        "labeled_spiral": s.labeled_spiral,
        "labeled_success": s.labeled_success,
        "last_update_ts": s.last_update_ts,
        "updates_promoted": s.updates_promoted,
        "updates_rejected": s.updates_rejected,
        "records_since_update": s.records_since_update,
        "enabled": s.enabled,
        "max_records": s.max_records,
    })
}

/// RAII drop guard releasing the `jepa_updating` concurrency lock.
struct ResetAtomicOnDrop(Arc<AtomicBool>);
impl Drop for ResetAtomicOnDrop {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn jepa_disabled_resp() -> Response {
    (
        StatusCode::OK,
        Json(serde_json::json!({"ok": false, "error": "online logging disabled"})),
    )
        .into_response()
}

/// RAII drop guard that sets a shared cancellation flag if Axum drops an in-flight
/// non-streaming HTTP request handler when the client disconnects.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn emit_v15_stream_deltas(
    deltas: Vec<V15StreamDelta>,
    req_id: &str,
    created: u64,
    model: &str,
    tx: &tokio::sync::mpsc::UnboundedSender<String>,
) -> bool {
    for d in deltas {
        let delta_obj = match d {
            V15StreamDelta::Reasoning(s) => serde_json::json!({"reasoning_content": s}),
            V15StreamDelta::Content(s) => serde_json::json!({"content": s}),
            V15StreamDelta::ToolCallStart { index, id, name } => serde_json::json!({
                "tool_calls": [{
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": ""}
                }]
            }),
            V15StreamDelta::ToolCallArgs { index, arguments } => serde_json::json!({
                "tool_calls": [{
                    "index": index,
                    "function": {"arguments": arguments}
                }]
            }),
        };
        let chunk = serde_json::json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": null}]
        });
        if tx.send(chunk.to_string()).is_err() {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// `infer-kit` InferenceBackend adapter for NemoChonk-Nano-95B
// ---------------------------------------------------------------------------

#[allow(dead_code)]
pub struct PreparedNemoChonkPrompt {
    pub ids: Vec<i32>,
}

#[allow(dead_code)]
pub struct NemoChonkBackend<'a> {
    pub pipeline: &'a Arc<NemoChonkReplicaPool>,
    pub tokenizer: &'a Arc<NemoChonkTokenizer>,
    pub tools: Option<&'a [serde_json::Value]>,
}

#[allow(dead_code)]
fn backend_to_chat_messages(messages: &[BackendMessage]) -> Vec<ChatMessage> {
    messages
        .iter()
        .map(|m| ChatMessage {
            role: m.role.clone(),
            content: m.content.clone(),
            reasoning_content: m.reasoning_content.clone(),
            tool_calls: m.tool_calls.clone(),
            tool_call_id: m.tool_call_id.clone(),
            name: m.name.clone(),
        })
        .collect()
}

#[allow(dead_code)]
fn to_sampling_params(p: &GenParams) -> SamplingParams {
    SamplingParams {
        temperature: p.temperature,
        top_p: p.top_p,
        min_p: p.min_p,
        top_k: p.top_k,
        repetition_penalty: p.repetition_penalty,
        seed: p.seed,
        think_budget: p.think_budget,
    }
}

impl<'a> InferenceBackend for NemoChonkBackend<'a> {
    type Slot = PoolSlotLease;
    type PreparedPrompt = PreparedNemoChonkPrompt;
    type PrefillState = PrefillReady;

    fn max_seq_per_slot(&self) -> usize {
        self.pipeline.max_seq_per_slot
    }

    fn normalize_effort(&self, raw_effort: Option<&str>, thinking: bool) -> (&'static str, bool) {
        if !thinking {
            return ("low", false);
        }
        match raw_effort.map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("low") => ("low", true),
            Some("max") | Some("xhigh") => ("max", true),
            _ => ("high", true),
        }
    }

    fn prepare_prompt(
        &self,
        messages: &[BackendMessage],
        raw_effort: Option<&str>,
        enable_thinking: bool,
    ) -> Result<Self::PreparedPrompt, String> {
        let effort = if !enable_thinking {
            None
        } else {
            let (norm, _) = self.normalize_effort(raw_effort, true);
            Some(ReasoningEffort::parse(norm)?)
        };
        let tpl = NemoChonkChatTemplate {
            reasoning_effort: effort,
        };
        let chat_msgs = backend_to_chat_messages(messages);
        let prompt_str = tpl.render(&chat_msgs, self.tools)?;
        let ids = self.tokenizer.encode(&prompt_str)?;
        Ok(PreparedNemoChonkPrompt { ids })
    }

    fn prompt_len(&self, prompt: &Self::PreparedPrompt) -> usize {
        prompt.ids.len()
    }

    fn encode_text(&self, text: &str) -> Result<Vec<i32>, String> {
        self.tokenizer.encode(text)
    }

    fn decode_tokens(&self, ids: &[i32]) -> Result<String, String> {
        self.tokenizer.decode(ids)
    }

    fn split_reasoning(&self, raw: &str, _started_in_think: bool) -> (Option<String>, String) {
        split_reasoning_v15(raw)
    }

    fn parse_tool_calls(&self, visible: &str) -> ParsedToolCalls {
        let (clean_content, calls) = parse_tool_calls_v15(visible);
        ParsedToolCalls {
            clean_content,
            calls: calls
                .into_iter()
                .map(|c| ToolCallInfo {
                    name: c.name,
                    arguments: c.arguments,
                })
                .collect(),
        }
    }

    fn acquire_slot(&self, prompt: &Self::PreparedPrompt, _prefer_spec: bool) -> Self::Slot {
        self.pipeline.acquire_slot_for_prompt(&prompt.ids)
    }

    fn try_acquire_extra_slot(&self) -> Option<Self::Slot> {
        self.pipeline.try_acquire_extra_slot()
    }

    fn slot_id(&self, slot: &Self::Slot) -> usize {
        slot.global_slot_id
    }

    fn prefill_only(
        &self,
        slot: &mut Self::Slot,
        prompt: &Self::PreparedPrompt,
        _want_spec: bool,
        _save_ckpt: bool,
    ) -> Result<(Self::PrefillState, PrefillMeta), String> {
        let pre = self.pipeline.prefill_only(slot, &prompt.ids, true)?;
        let meta = PrefillMeta {
            cached_tokens: pre.cached_tokens,
            has_images: false,
            has_spec: false,
        };
        Ok((pre, meta))
    }

    fn clone_slot_prefix(
        &self,
        src: &Self::Slot,
        dst: &mut Self::Slot,
        _prompt: &Self::PreparedPrompt,
        _meta: &PrefillMeta,
        _save_dst_ckpt0: bool,
    ) -> Result<(), String> {
        self.pipeline.clone_slot_prefix(src, dst)
    }

    fn decode_from_prefilled(
        &self,
        slot: &mut Self::Slot,
        prompt: &Self::PreparedPrompt,
        prefill: &Self::PrefillState,
        max_new: usize,
        params: &GenParams,
        on_tokens: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenOutput, String> {
        let sp = to_sampling_params(params);
        let out = self.pipeline.decode_from_prefilled(
            slot,
            &prompt.ids,
            prefill,
            max_new,
            &sp,
            |t| self.tokenizer.is_eos(t),
            |toks| on_tokens(toks),
        )?;
        Ok(GenOutput {
            gen_ids: out.gen_ids,
            finish_reason: out.finish_reason,
            cached_tokens: out.cached_tokens,
        })
    }

    fn generate_slot(
        &self,
        slot: &mut Self::Slot,
        prompt: &Self::PreparedPrompt,
        max_new: usize,
        params: &GenParams,
        on_tokens: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<GenOutput, String> {
        let sp = to_sampling_params(params);
        let out = self.pipeline.generate_slot(
            slot,
            &prompt.ids,
            max_new,
            &sp,
            |t| self.tokenizer.is_eos(t),
            |toks| on_tokens(toks),
        )?;
        Ok(GenOutput {
            gen_ids: out.gen_ids,
            finish_reason: out.finish_reason,
            cached_tokens: out.cached_tokens,
        })
    }

    fn record_deep_request(&self) {
        self.pipeline
            .telemetry
            .deep_requests
            .fetch_add(1, Ordering::Relaxed);
    }

    fn record_deep_candidate(&self) {
        self.pipeline
            .telemetry
            .deep_candidates_run
            .fetch_add(1, Ordering::Relaxed);
    }

    fn record_deep_consensus_skip(&self) {
        self.pipeline
            .telemetry
            .deep_consensus_skips
            .fetch_add(1, Ordering::Relaxed);
    }

    fn record_deep_refinement(&self) {
        self.pipeline
            .telemetry
            .deep_refinements
            .fetch_add(1, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// OpenAI-Compatible Axum HTTP/SSE Server for NemoChonk-Nano-95B
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct NcServerState {
    pipeline: Arc<NemoChonkReplicaPool>,
    tokenizer: Arc<NemoChonkTokenizer>,
    dashboard: Arc<DashboardHub>,
    admission: Arc<Semaphore>,
    served_model_name: String,
    max_seq_len: usize,
    /// Anonymous latent replay ring buffer (None unless --jepa-replay-path /
    /// --jepa-online-log was given).
    jepa_replay: Option<Arc<JepaReplayBuffer>>,
    /// Random per-process salt for request-id hashing (privacy: raw ids never
    /// touch disk).
    jepa_salt: [u8; 16],
    /// Incumbent JEPA head directory (for shadow updates + hot-swap).
    jepa_dir: Option<PathBuf>,
    /// Permanent verified offline anchor pack (None = anchor-free update).
    anchor_path: Option<PathBuf>,
    /// Last shadow-gate report (JSON), surfaced via /api/telemetry.
    jepa_last_gate: Arc<std::sync::Mutex<Option<serde_json::Value>>>,
    /// Concurrency guard preventing overlapping shadow retrains.
    jepa_updating: Arc<AtomicBool>,
}

fn default_max_tokens() -> usize {
    4096
}
fn default_temp() -> f32 {
    1.0
}
fn default_top_p() -> f32 {
    1.0
}
fn default_min_p() -> f32 {
    0.005
}

#[derive(Debug, Deserialize)]
struct NcChatReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    reasoning: Option<serde_json::Value>,
    #[serde(default)]
    chat_template_kwargs: Option<serde_json::Value>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    jepa_mode: Option<String>,
}

#[derive(Debug, Deserialize)]
struct NcCompletionReq {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
}

async fn nc_health_handler(State(st): State<NcServerState>) -> impl IntoResponse {
    Json(serde_json::json!({
        "status": "ok",
        "engine": "breadgin-nemochonk",
        "topology": st.pipeline.topology.label(),
        "replicas": st.pipeline.replicas.len(),
        "model": st.served_model_name,
        "max_seq_len": st.max_seq_len,
        "active_requests": st.pipeline.active_requests(),
        "lora": st.pipeline.lora_status(),
        "jepa": st.pipeline.jepa_status(),
    }))
}

async fn nc_models_handler(State(st): State<NcServerState>) -> impl IntoResponse {
    let vision = st.pipeline.config.vision_encoder.is_some();
    let efforts = serde_json::json!(["none", "low", "high", "max"]);
    let sampling = serde_json::json!({
        "temperature": default_temp(),
        "top_p": default_top_p(),
        "min_p": default_min_p()
    });
    let max_output_tokens = st.max_seq_len.min(32_768);
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": st.served_model_name,
            "object": "model",
            "created": unix_ts(),
            "owned_by": "breadgin",
            "max_model_len": st.max_seq_len,
            "max_num_seqs": st.pipeline.num_slots,
            "topology": st.pipeline.topology.label(),
            "replicas": st.pipeline.replicas.len(),
            "reasoning": true,
            "reasoning_efforts": efforts,
            "vision_enabled": vision,
            "tool_calling_enabled": true,
            "recommended_sampling": sampling,
            "capabilities": {
                "context_window": st.max_seq_len,
                "max_output_tokens": max_output_tokens,
                "reasoning": true,
                "reasoning_efforts": efforts,
                "thinking_format": "openai",
                "vision": vision,
                "tools": true,
                "recommended_sampling": sampling,
            },
            "lora": st.pipeline.lora_status(),
        }]
    }))
}

#[derive(Debug, Deserialize)]
struct NcLoraLoadReq {
    /// PEFT adapter directory path (accepts both `adapter_dir` and vLLM's `lora_path`).
    #[serde(alias = "lora_path")]
    adapter_dir: String,
    #[serde(default, rename = "lora_name")]
    _lora_name: Option<String>,
}

async fn nc_lora_status_handler(State(st): State<NcServerState>) -> impl IntoResponse {
    Json(st.pipeline.lora_status())
}

async fn nc_lora_load_handler(
    State(st): State<NcServerState>,
    Json(req): Json<NcLoraLoadReq>,
) -> Response {
    let dir = std::path::PathBuf::from(req.adapter_dir.trim());
    if !dir.is_dir() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": {"message": format!("adapter_dir '{}' does not exist or is not a directory", dir.display())}
            })),
        )
            .into_response();
    }
    // Drain all active requests across all slots before mutating GPU weights in-place.
    let n_permits = st.pipeline.num_slots.max(1) as u32;
    let _drain_guard = match st.admission.clone().acquire_many_owned(n_permits).await {
        Ok(p) => p,
        Err(_) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({"error": {"message": "server shutting down"}})),
            )
                .into_response();
        }
    };
    let pipe = Arc::clone(&st.pipeline);
    match tokio::task::spawn_blocking(move || pipe.load_lora(&dir)).await {
        Ok(Ok(status)) => (StatusCode::OK, Json(status)).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": {"message": e}})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": e.to_string()}})),
        )
            .into_response(),
    }
}

async fn nc_lora_unload_handler(State(st): State<NcServerState>) -> Response {
    let n_permits = st.pipeline.num_slots.max(1) as u32;
    let _drain_guard = match st.admission.clone().acquire_many_owned(n_permits).await {
        Ok(p) => p,
        Err(_) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({"error": {"message": "server shutting down"}})),
            )
                .into_response();
        }
    };
    let pipe = Arc::clone(&st.pipeline);
    match tokio::task::spawn_blocking(move || pipe.unload_lora()).await {
        Ok(Ok(status)) => (StatusCode::OK, Json(status)).into_response(),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": e}})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": e.to_string()}})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct NcJepaLoadReq {
    jepa_dir: String,
    #[serde(default)]
    mode: Option<String>,
}

#[derive(Debug, Deserialize)]
struct NcJepaModeReq {
    mode: String,
}

#[derive(Debug, Deserialize)]
struct NcJepaExtractReq {
    #[serde(default)]
    tokens: Option<Vec<i32>>,
    #[serde(default)]
    text: Option<String>,
    spans: Vec<[usize; 2]>,
    #[serde(default)]
    format: Option<String>,
}

async fn nc_jepa_status_handler(State(st): State<NcServerState>) -> impl IntoResponse {
    Json(st.pipeline.jepa_status())
}

async fn nc_jepa_load_handler(
    State(st): State<NcServerState>,
    Json(req): Json<NcJepaLoadReq>,
) -> Response {
    let dir = std::path::PathBuf::from(req.jepa_dir.trim());
    if !dir.is_dir() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": {"message": format!("jepa_dir '{}' does not exist or is not a directory", dir.display())}
            })),
        )
            .into_response();
    }
    let mode = match req.mode.as_deref() {
        Some(m) if !m.trim().is_empty() => match JepaMode::parse(m) {
            Ok(parsed) => Some(parsed),
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"error": {"message": e}})),
                )
                    .into_response();
            }
        },
        _ => None,
    };
    let pipe = Arc::clone(&st.pipeline);
    match tokio::task::spawn_blocking(move || pipe.load_jepa(&dir, mode)).await {
        Ok(Ok(status)) => (StatusCode::OK, Json(status)).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": {"message": e}})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": e.to_string()}})),
        )
            .into_response(),
    }
}

async fn nc_jepa_unload_handler(State(st): State<NcServerState>) -> impl IntoResponse {
    Json(st.pipeline.unload_jepa())
}

async fn nc_jepa_mode_handler(
    State(st): State<NcServerState>,
    Json(req): Json<NcJepaModeReq>,
) -> Response {
    match JepaMode::parse(&req.mode) {
        Ok(mode) => (StatusCode::OK, Json(st.pipeline.set_jepa_mode(mode))).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": {"message": e}})),
        )
            .into_response(),
    }
}

fn encode_f32_slice_b64(vals: &[f32]) -> String {
    breadgin_engine::nemochonk::jepa::encode_f32_slice_b64(vals)
}

async fn nc_jepa_extract_handler(
    State(st): State<NcServerState>,
    Json(req): Json<NcJepaExtractReq>,
) -> Response {
    let tokens = match (req.tokens, req.text) {
        (Some(toks), _) => toks,
        (None, Some(txt)) => match st.tokenizer.encode(&txt) {
            Ok(ids) => ids,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"error": {"message": e}})),
                )
                    .into_response();
            }
        },
        (None, None) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": {"message": "provide either 'tokens' or 'text'"}})),
            )
                .into_response();
        }
    };
    if req.spans.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": {"message": "spans must be non-empty"}})),
        )
            .into_response();
    }
    let spans: Vec<(usize, usize)> = req.spans.iter().map(|&[a, b]| (a, b)).collect();
    let use_b64 = req
        .format
        .as_deref()
        .map(|s| !s.eq_ignore_ascii_case("json"))
        .unwrap_or(true);
    let permit = match st.admission.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({"error": {"message": "server shutting down"}})),
            )
                .into_response();
        }
    };
    let pipe = Arc::clone(&st.pipeline);
    let n_tokens = tokens.len();
    let res = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        pipe.extract_jepa_latents(&tokens, &spans)
    })
    .await;

    match res {
        Ok(Ok((z_mid, z_fin, counts, elapsed_ms))) => {
            let dim = z_fin.first().map(|v| v.len()).unwrap_or(0);
            if use_b64 {
                let mid_b64: Vec<String> = z_mid.iter().map(|v| encode_f32_slice_b64(v)).collect();
                let fin_b64: Vec<String> = z_fin.iter().map(|v| encode_f32_slice_b64(v)).collect();
                Json(serde_json::json!({
                    "format": "f32_b64",
                    "dim": dim,
                    "num_tokens": n_tokens,
                    "counts": counts,
                    "elapsed_ms": elapsed_ms,
                    "z_mid_b64": mid_b64,
                    "z_fin_b64": fin_b64,
                }))
                .into_response()
            } else {
                Json(serde_json::json!({
                    "format": "json",
                    "dim": dim,
                    "num_tokens": n_tokens,
                    "counts": counts,
                    "elapsed_ms": elapsed_ms,
                    "z_mid": z_mid,
                    "z_fin": z_fin,
                }))
                .into_response()
            }
        }
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": {"message": e}})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": e.to_string()}})),
        )
            .into_response(),
    }
}

async fn nc_dashboard_handler() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

async fn nc_telemetry_handler(State(st): State<NcServerState>) -> impl IntoResponse {
    let hub = st.dashboard.clone();
    let replay_json = st
        .jepa_replay
        .as_ref()
        .map(|b| jepa_replay_stats_json(b))
        .unwrap_or(serde_json::Value::Null);
    let last_gate = st
        .jepa_last_gate
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    match tokio::task::spawn_blocking(move || hub.snapshot()).await {
        Ok(snap) => {
            let mut v = serde_json::to_value(snap).unwrap_or_default();
            if let Some(obj) = v.as_object_mut() {
                obj.insert("jepa_replay".to_string(), replay_json);
                obj.insert(
                    "jepa_last_gate".to_string(),
                    last_gate.unwrap_or(serde_json::Value::Null),
                );
            }
            (StatusCode::OK, Json(v)).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

// ---------------------------------------------------------------------------
// Online JEPA replay endpoints (plan §1.4): feedback, stats, toggle, update_now
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct NcJepaFeedbackReq {
    request_id: String,
    outcome: String,
}

#[derive(Debug, Deserialize)]
struct NcJepaOnlineLogReq {
    enabled: bool,
}

async fn nc_jepa_feedback_handler(
    State(st): State<NcServerState>,
    Json(req): Json<NcJepaFeedbackReq>,
) -> Response {
    let Some(buf) = st.jepa_replay.clone() else {
        return jepa_disabled_resp();
    };
    let (y_spiral, y_success) = match req.outcome.trim().to_ascii_lowercase().as_str() {
        "pass" => (None, Some(1i8)),
        "fail" | "regenerate" => (None, Some(0i8)),
        other => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": {"message": format!(
                    "invalid outcome '{}' (want pass|fail|regenerate)",
                    other
                )}})),
            )
                .into_response();
        }
    };
    let hash = hash_request_id(&st.jepa_salt, &req.request_id);
    let ok = buf.apply_feedback(hash, y_success, y_spiral);
    (StatusCode::OK, Json(serde_json::json!({"ok": ok}))).into_response()
}

async fn nc_jepa_replay_stats_handler(State(st): State<NcServerState>) -> Response {
    match st.jepa_replay.as_ref() {
        Some(buf) => (StatusCode::OK, Json(jepa_replay_stats_json(buf))).into_response(),
        None => jepa_disabled_resp(),
    }
}

async fn nc_jepa_online_log_handler(
    State(st): State<NcServerState>,
    Json(req): Json<NcJepaOnlineLogReq>,
) -> Response {
    let Some(buf) = st.jepa_replay.clone() else {
        return jepa_disabled_resp();
    };
    buf.set_enabled(req.enabled);
    (
        StatusCode::OK,
        Json(serde_json::json!({"ok": true, "stats": jepa_replay_stats_json(&buf)})),
    )
        .into_response()
}

async fn run_shadow_update_cycle(
    pipe: Arc<NemoChonkReplicaPool>,
    buf: Arc<JepaReplayBuffer>,
    fallback_dir: Option<PathBuf>,
    anchor: Option<PathBuf>,
    last_gate: Arc<std::sync::Mutex<Option<serde_json::Value>>>,
    updating: Arc<AtomicBool>,
) -> Result<(bool, serde_json::Value), (StatusCode, String)> {
    let Some(dir) = pipe.jepa.head().map(|h| h.dir.clone()).or(fallback_dir) else {
        return Err((
            StatusCode::BAD_REQUEST,
            "no JEPA head loaded (pass --jepa-dir or POST /v1/jepa/load first)".to_string(),
        ));
    };
    if updating
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err((
            StatusCode::CONFLICT,
            "JEPA shadow update already in progress".to_string(),
        ));
    }
    let _guard = ResetAtomicOnDrop(updating);
    let dir_for_update = dir.clone();
    let res = tokio::task::spawn_blocking(move || {
        let cfg = JepaOnlineConfig::default();
        shadow_update_now(&dir_for_update, &buf, anchor.as_deref(), &cfg)
    })
    .await;
    match res {
        Ok(report) => {
            let promoted = report.promoted;
            let report_json = serde_json::json!({
                "promoted": report.promoted,
                "reason": report.reason,
                "anchor_suc_auroc": report.anchor_suc_auroc,
                "anchor_spi_auroc": report.anchor_spi_auroc,
                "live_spi_auroc": report.live_spi_auroc,
                "pass_fpr": report.pass_fpr,
                "new_spiral_thresh": report.new_spiral_thresh,
                "promoted_version": report.promoted_version,
            });
            if promoted {
                // Hot-swap the atomically promoted `jepa_head.safetensors` +
                // recalibrated `jepa_config.json` (26 ms, zero KV invalidation);
                // keep the current JEPA mode.
                let pipe_h = Arc::clone(&pipe);
                let dir_h = dir.clone();
                match tokio::task::spawn_blocking(move || pipe_h.load_jepa(&dir_h, None)).await {
                    Ok(Ok(hs)) => eprintln!(
                        "[breadgin:nemochonk] JEPA shadow update PROMOTED (v{}) → hot-swapped head in {:.1} ms (spiral_thresh={:.3})",
                        report.promoted_version.unwrap_or(0),
                        hs.load_ms,
                        report.new_spiral_thresh.unwrap_or(0.82),
                    ),
                    Ok(Err(e)) => eprintln!("[breadgin:nemochonk] JEPA hot-swap failed: {}", e),
                    Err(e) => eprintln!("[breadgin:nemochonk] JEPA hot-swap task failed: {}", e),
                }
            }
            *last_gate.lock().unwrap_or_else(|p| p.into_inner()) = Some(report_json.clone());
            Ok((promoted, report_json))
        }
        Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string())),
    }
}

async fn nc_jepa_update_now_handler(State(st): State<NcServerState>) -> Response {
    let Some(buf) = st.jepa_replay.clone() else {
        return jepa_disabled_resp();
    };
    match run_shadow_update_cycle(
        Arc::clone(&st.pipeline),
        buf,
        st.jepa_dir.clone(),
        st.anchor_path.clone(),
        Arc::clone(&st.jepa_last_gate),
        Arc::clone(&st.jepa_updating),
    )
    .await
    {
        Ok((promoted, report_json)) => (
            StatusCode::OK,
            Json(serde_json::json!({"ok": promoted, "report": report_json})),
        )
            .into_response(),
        Err((code, msg)) => (code, Json(serde_json::json!({"ok": false, "error": msg}))).into_response(),
    }
}

async fn nc_telemetry_reset_handler(State(st): State<NcServerState>) -> impl IntoResponse {
    let hub = st.dashboard.clone();
    match tokio::task::spawn_blocking(move || hub.reset()).await {
        Ok(Ok(())) => (StatusCode::OK, Json(serde_json::json!({"status": "reset"}))),
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e})),
        ),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": e.to_string()})),
        ),
    }
}

async fn nc_chat_completions_handler(
    State(st): State<NcServerState>,
    Json(req): Json<NcChatReq>,
) -> Response {
    // Resolve thinking toggle & reasoning effort across OpenAI / vLLM / v5.4 client formats
    let mut enable_thinking = req.enable_thinking.unwrap_or(true);
    if let Some(b) = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|v| v.as_bool())
    {
        enable_thinking = b;
    }
    if let Some(b) = req
        .reasoning
        .as_ref()
        .and_then(|r| r.get("enabled"))
        .and_then(|v| v.as_bool())
    {
        enable_thinking = b;
    }
    let raw_effort: Option<String> = req
        .reasoning_effort
        .clone()
        .or_else(|| {
            req.reasoning
                .as_ref()
                .and_then(|r| r.get("effort"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        })
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.get("reasoning_effort"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        });
    let effort = if !enable_thinking {
        None
    } else {
        match raw_effort.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("none") | Some("off") => None,
            Some("xhigh") => Some(ReasoningEffort::Max),
            Some(other) => match ReasoningEffort::parse(other) {
                Ok(e) => Some(e),
                Err(err) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(serde_json::json!({"error": {"message": err}})),
                    )
                        .into_response();
                }
            },
            None => Some(ReasoningEffort::High),
        }
    };
    let tpl = NemoChonkChatTemplate {
        reasoning_effort: effort,
    };
    let (prompt_str, images) = if let Some(vc) = st.pipeline.config.vision_encoder.as_ref() {
        match tpl.render_multimodal(
            &req.messages,
            req.tools.as_deref(),
            vc.max_image_size,
            vc.patch_size,
            vc.spatial_merge_size,
        ) {
            Ok(pair) => pair,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"error": {"message": e}})),
                )
                    .into_response();
            }
        }
    } else {
        match tpl.render(&req.messages, req.tools.as_deref()) {
            Ok(s) => (s, Vec::new()),
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"error": {"message": e}})),
                )
                    .into_response();
            }
        }
    };
    if !images.is_empty() && !st.pipeline.has_vision {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": {"message": "vision encoder is disabled (--no-vision)"}})),
        )
            .into_response();
    }
    let prompt_ids = match st.tokenizer.encode(&prompt_str) {
        Ok(ids) => ids,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": {"message": e}})),
            )
                .into_response();
        }
    };

    let jepa_mode_override: Option<JepaMode> = match req.jepa_mode.as_deref() {
        Some(m) if !m.trim().is_empty() => match JepaMode::parse(m) {
            Ok(parsed) => Some(parsed),
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"error": {"message": e}})),
                )
                    .into_response();
            }
        },
        _ => None,
    };
    let eff_jepa_mode = jepa_mode_override.unwrap_or_else(|| st.pipeline.jepa.default_mode());

    let max_new = req.max_completion_tokens.unwrap_or(req.max_tokens);
    let sp = SamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        min_p: req.min_p.unwrap_or_else(default_min_p),
        top_k: req.top_k.unwrap_or(0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        seed: req.seed,
        think_budget: None,
    };
    let model_name = req.model.unwrap_or_else(|| st.served_model_name.clone());
    let req_id = next_nc_req_id("chatcmpl-nc");
    let created = unix_ts();
    let prompt_tokens = prompt_ids.len();
    let has_tools = req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
    let effort_str = match effort {
        None => "none",
        Some(ReasoningEffort::Low) => "low",
        Some(ReasoningEffort::High) => "high",
        Some(ReasoningEffort::Max) => "max",
    };
    let preview_msgs = crate::backend_adapter::chat_to_backend_messages(&req.messages);
    let prompt_preview = extract_prompt_preview(&preview_msgs);
    let sampling_desc = if sp.temperature <= 0.0 {
        "Greedy · MTP-3".to_string()
    } else {
        format!("T={:.2} · min_p={:.3} · MTP-3", sp.temperature, sp.min_p)
    };
    let num_images = images.len();

    let permit = match st.admission.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({"error": {"message": "server shutting down"}})),
            )
                .into_response();
        }
    };

    let run_guard = st.dashboard.orchestrator().begin_run(
        &model_name,
        "standard",
        "STANDARD",
        has_tools,
        effort_str,
        None,
        prompt_tokens,
        prompt_preview,
        &format!("Routing across {} replica pool…", st.pipeline.topology.label()),
        vec![
            ("route", "Replica Route"),
            ("prefill", "Prefill & Cache"),
            ("decode", "MTP-3 Decode"),
        ],
    );

    if req.stream {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let pipe = Arc::clone(&st.pipeline);
        let tok = Arc::clone(&st.tokenizer);
        let model_c = model_name.clone();
        let req_id_c = req_id.clone();
        let jepa_replay_c = st.jepa_replay.clone();
        let jepa_salt_c = st.jepa_salt;
        let domain_tag_c: u16 = if num_images > 0 {
            3
        } else if has_tools {
            2
        } else {
            0
        };

        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let t_req = std::time::Instant::now();
            let mut lease = pipe.acquire_slot_for_multimodal(&prompt_ids, &images);
            let rep_idx = lease.replica_idx;
            let gslot = lease.global_slot_id;
            let rep_gpus = pipe
                .replica_devs
                .get(rep_idx)
                .map(|g| format!("{:?}", g))
                .unwrap_or_default();
            run_guard.update_stage(
                "route",
                "pass",
                format!("Replica {} (GPUs {}) · Slot {}", rep_idx, rep_gpus, gslot),
                Some(t_req.elapsed().as_millis() as u64),
            );
            run_guard.update_stage(
                "prefill",
                "active",
                if num_images > 0 {
                    format!("{} tok + {} img (Pixtral ViT)", prompt_tokens, num_images)
                } else {
                    format!("{} prompt tok", prompt_tokens)
                },
                None,
            );
            run_guard.set_phase(format!(
                "Replica {} · Slot {} · Prefill + MTP-3 decode",
                rep_idx, gslot
            ));
            let tok_ctr = run_guard.start_path(
                "p0",
                &format!("Replica {} · Slot {}", rep_idx, gslot),
                "primary",
                Some(gslot),
                sampling_desc,
                None,
            );
            let mut acc_ids: Vec<i32> = Vec::new();
            let mut dec_cursor = 0usize;
            let mut parser = V15StreamParser::new();
            let mut started_decode = false;

            let res = pipe.generate_slot_multimodal_cancellable_jepa(
                &mut lease,
                &prompt_ids,
                &images,
                max_new,
                &sp,
                jepa_mode_override,
                |t| tok.is_eos(t),
                |new_toks| {
                    if tx.is_closed() {
                        return false;
                    }
                    if !started_decode {
                        started_decode = true;
                        run_guard.update_stage(
                            "prefill",
                            "done",
                            format!("TTFT {:.0}ms", t_req.elapsed().as_secs_f64() * 1000.0),
                            Some(t_req.elapsed().as_millis() as u64),
                        );
                        run_guard.update_stage("decode", "active", "Streaming MTP-3 tokens", None);
                    }
                    tok_ctr.add(new_toks.len());
                    acc_ids.extend_from_slice(new_toks);
                    // O(1) amortized incremental decode on Tekken's stateless ByteLevel BPE:
                    // only decode the newly appended tail since the last clean UTF-8 boundary.
                    if let Ok(piece) = tok.decode(&acc_ids[dec_cursor..]) {
                        let pending_toks = acc_ids.len() - dec_cursor;
                        if !piece.contains('\u{FFFD}') || pending_toks >= 8 {
                            dec_cursor = acc_ids.len();
                            let deltas = parser.push(&piece, false);
                            if !emit_v15_stream_deltas(deltas, &req_id_c, created, &model_c, &tx) {
                                return false;
                            }
                        }
                    }
                    !tx.is_closed()
                },
                || tx.is_closed(),
            );

            // If client already disconnected (during prefill or decode), STILL
            // record any captured replay label (plan §1.3 Row 3: user abort of
            // runaway thinking >= 2048 tokens) before exiting!
            if tx.is_closed() {
                if let Ok(out) = &res {
                    if let Some(lbl) = out.jepa_label.as_ref() {
                        push_jepa_record(
                            jepa_replay_c.as_ref(),
                            &jepa_salt_c,
                            &req_id_c,
                            lbl,
                            domain_tag_c,
                        );
                    }
                }
                let elapsed_ms = t_req.elapsed().as_millis() as u64;
                run_guard.finish_path("p0", "done", acc_ids.len(), elapsed_ms, "Client disconnected");
                run_guard.complete("Client cancelled (slot freed)", acc_ids.len(), 0);
                return;
            }

            let elapsed_ms = t_req.elapsed().as_millis() as u64;
            let (finish_reason, completion_tokens, cached_tokens) = match res {
                Ok(out) => {
                    let tail = if dec_cursor < out.gen_ids.len() {
                        tok.decode(&out.gen_ids[dec_cursor..]).unwrap_or_default()
                    } else {
                        String::new()
                    };
                    let deltas = parser.push(&tail, true);
                    let _ = emit_v15_stream_deltas(deltas, &req_id_c, created, &model_c, &tx);
                    let fr = if parser.tool_call_count() > 0 {
                        "tool_calls"
                    } else {
                        out.finish_reason
                    };
                    let mtp_avg = if out.spec_steps > 0 {
                        1.0 + (out.accepted_drafts as f64 / out.spec_steps as f64)
                    } else {
                        1.0
                    };
                    run_guard.set_prompt_info(prompt_tokens, out.cached_tokens, None);
                    run_guard.update_stage(
                        "prefill",
                        "pass",
                        format!(
                            "{} cached / {} tok · {:.0}ms",
                            out.cached_tokens, prompt_tokens, out.prefill_ms
                        ),
                        Some(out.prefill_ms as u64),
                    );
                    run_guard.update_stage(
                        "decode",
                        "pass",
                        format!(
                            "{} tok · {:.2} tok/step ({})",
                            out.gen_ids.len(),
                            mtp_avg,
                            fr
                        ),
                        Some(elapsed_ms.saturating_sub(out.prefill_ms as u64)),
                    );
                    run_guard.finish_path(
                        "p0",
                        "winner",
                        out.gen_ids.len(),
                        elapsed_ms,
                        format!("Replica {} · MTP {:.2} tok/step · {}", rep_idx, mtp_avg, fr),
                    );
                    run_guard.complete(
                        format!(
                            "Replica {} · Slot {} · {} tok ({:.2} tok/step)",
                            rep_idx,
                            gslot,
                            out.gen_ids.len(),
                            mtp_avg
                        ),
                        out.gen_ids.len(),
                        out.cached_tokens,
                    );
                    if let Some(lbl) = out.jepa_label.as_ref() {
                        push_jepa_record(
                            jepa_replay_c.as_ref(),
                            &jepa_salt_c,
                            &req_id_c,
                            lbl,
                            domain_tag_c,
                        );
                    }
                    (fr, out.gen_ids.len(), out.cached_tokens)
                }
                Err(e) => {
                    run_guard.finish_path("p0", "failed", acc_ids.len(), elapsed_ms, &e);
                    run_guard.fail(e);
                    ("stop", acc_ids.len(), 0)
                }
            };
            let done_chunk = serde_json::json!({
                "id": req_id_c,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_c,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": cached_tokens,
                    }
                }
            });
            let _ = tx.send(done_chunk.to_string());
            let _ = tx.send("[DONE]".to_string());
        });

        let stream = UnboundedReceiverStream::new(rx)
            .map(|data| Ok::<Event, Infallible>(Event::default().data(data)));
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancel_flag));
    let cancel_c = Arc::clone(&cancel_flag);
    let pipe = Arc::clone(&st.pipeline);
    let tok = Arc::clone(&st.tokenizer);
    let jepa_replay_ns = st.jepa_replay.clone();
    let jepa_salt_ns = st.jepa_salt;
    let req_id_ns = req_id.clone();
    let domain_tag_ns: u16 = if num_images > 0 {
        3
    } else if has_tools {
        2
    } else {
        0
    };
    let gen_res = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let t_req = std::time::Instant::now();
        let mut lease = pipe.acquire_slot_for_multimodal(&prompt_ids, &images);
        let rep_idx = lease.replica_idx;
        let gslot = lease.global_slot_id;
        let rep_gpus = pipe
            .replica_devs
            .get(rep_idx)
            .map(|g| format!("{:?}", g))
            .unwrap_or_default();
        run_guard.update_stage(
            "route",
            "pass",
            format!("Replica {} (GPUs {}) · Slot {}", rep_idx, rep_gpus, gslot),
            Some(t_req.elapsed().as_millis() as u64),
        );
        run_guard.update_stage("prefill", "active", format!("{} prompt tok", prompt_tokens), None);
        let tok_ctr = run_guard.start_path(
            "p0",
            &format!("Replica {} · Slot {}", rep_idx, gslot),
            "primary",
            Some(gslot),
            sampling_desc,
            None,
        );
        let mut started_decode = false;
        let out = if eff_jepa_mode == JepaMode::GuardedBo2 && pipe.replicas.len() >= 2 && pipe.jepa.head().is_some() {
            drop(lease);
            run_guard.update_stage("decode", "active", "JEPA Guarded-Bo2 (2x PP2)", None);
            pipe.generate_guarded_bo2(
                &prompt_ids,
                &images,
                max_new,
                &sp,
                |t| tok.is_eos(t),
                || cancel_c.load(Ordering::Relaxed),
            )
        } else {
            pipe.generate_slot_multimodal_cancellable_jepa(
                &mut lease,
                &prompt_ids,
                &images,
                max_new,
                &sp,
                jepa_mode_override,
                |t| tok.is_eos(t),
                |new_toks| {
                    if !started_decode {
                        started_decode = true;
                        run_guard.update_stage("prefill", "done", "Prefill complete", None);
                        run_guard.update_stage("decode", "active", "Decoding MTP-3 tokens", None);
                    }
                    tok_ctr.add(new_toks.len());
                    !cancel_c.load(Ordering::Relaxed)
                },
                || cancel_c.load(Ordering::Relaxed),
            )
        };
        let elapsed_ms = t_req.elapsed().as_millis() as u64;
        match &out {
            Ok(o) => {
                let mtp_avg = if o.spec_steps > 0 {
                    1.0 + (o.accepted_drafts as f64 / o.spec_steps as f64)
                } else {
                    1.0
                };
                run_guard.set_prompt_info(prompt_tokens, o.cached_tokens, None);
                run_guard.update_stage(
                    "prefill",
                    "pass",
                    format!("{} cached / {} tok · {:.0}ms", o.cached_tokens, prompt_tokens, o.prefill_ms),
                    Some(o.prefill_ms as u64),
                );
                run_guard.update_stage(
                    "decode",
                    "pass",
                    format!("{} tok · {:.2} tok/step", o.gen_ids.len(), mtp_avg),
                    Some(elapsed_ms.saturating_sub(o.prefill_ms as u64)),
                );
                run_guard.finish_path(
                    "p0",
                    "winner",
                    o.gen_ids.len(),
                    elapsed_ms,
                    format!("Replica {} · MTP {:.2} tok/step", rep_idx, mtp_avg),
                );
                run_guard.complete(
                    format!("Replica {} · Slot {} · {} tok ({:.2} tok/step)", rep_idx, gslot, o.gen_ids.len(), mtp_avg),
                    o.gen_ids.len(),
                    o.cached_tokens,
                );
                // Record replay inside spawn_blocking so even client-cancelled
                // non-streaming requests capture §1.3 Row 3 labels.
                if let Some(lbl) = o.jepa_label.as_ref() {
                    push_jepa_record(
                        jepa_replay_ns.as_ref(),
                        &jepa_salt_ns,
                        &req_id_ns,
                        lbl,
                        domain_tag_ns,
                    );
                }
            }
            Err(e) => {
                run_guard.finish_path("p0", "failed", 0, elapsed_ms, e);
                run_guard.fail(e.clone());
            }
        }
        out
    })
    .await;

    match gen_res {
        Ok(Ok(out)) => {
            let raw = st.tokenizer.decode(&out.gen_ids).unwrap_or_default();
            let (reasoning, vis) = split_reasoning_v15(&raw);
            let (clean_content, calls) = parse_tool_calls_v15(&vis);
            let finish_reason = if !calls.is_empty() {
                "tool_calls"
            } else {
                out.finish_reason
            };
            let mut msg_obj = serde_json::json!({
                "role": "assistant",
                "content": if clean_content.is_empty() && !calls.is_empty() {
                    serde_json::Value::Null
                } else {
                    serde_json::Value::String(clean_content)
                }
            });
            if let Some(r) = reasoning {
                msg_obj["reasoning_content"] = serde_json::Value::String(r);
            }
            if !calls.is_empty() {
                msg_obj["tool_calls"] = serde_json::Value::Array(
                    calls
                        .into_iter()
                        .enumerate()
                        .map(|(i, c)| {
                            serde_json::json!({
                                "id": format!("callnc{:03}", i),
                                "type": "function",
                                "function": {"name": c.name, "arguments": c.arguments}
                            })
                        })
                        .collect(),
                );
            }
            Json(serde_json::json!({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": out.gen_ids.len(),
                    "total_tokens": prompt_tokens + out.gen_ids.len(),
                    "prompt_tokens_details": {
                        "cached_tokens": out.cached_tokens,
                    }
                }
            }))
            .into_response()
        }
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": e}})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": e.to_string()}})),
        )
            .into_response(),
    }
}

async fn nc_completions_handler(
    State(st): State<NcServerState>,
    Json(req): Json<NcCompletionReq>,
) -> Response {
    let prompt_ids = match st.tokenizer.encode(&req.prompt) {
        Ok(ids) => ids,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": {"message": e}})),
            )
                .into_response();
        }
    };
    let sp = SamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        min_p: req.min_p.unwrap_or_else(default_min_p),
        top_k: req.top_k.unwrap_or(0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        seed: req.seed,
        think_budget: None,
    };
    let model_name = req.model.unwrap_or_else(|| st.served_model_name.clone());
    let req_id = next_nc_req_id("cmpl-nc");
    let prompt_tokens = prompt_ids.len();
    let max_new = req.max_tokens;
    let permit = match st.admission.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({"error": {"message": "server shutting down"}})),
            )
                .into_response();
        }
    };
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancel_flag));
    let cancel_c = Arc::clone(&cancel_flag);
    let pipe = Arc::clone(&st.pipeline);
    let tok = Arc::clone(&st.tokenizer);
    let res = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut lease = pipe.acquire_slot_for_prompt(&prompt_ids);
        pipe.generate_slot_multimodal_cancellable(
            &mut lease,
            &prompt_ids,
            &[],
            max_new,
            &sp,
            |t| tok.is_eos(t),
            |_| !cancel_c.load(Ordering::Relaxed),
            || cancel_c.load(Ordering::Relaxed),
        )
    })
    .await;

    match res {
        Ok(Ok(out)) => {
            let text = st.tokenizer.decode(&out.gen_ids).unwrap_or_default();
            if let Some(lbl) = out.jepa_label.as_ref() {
                push_jepa_record(st.jepa_replay.as_ref(), &st.jepa_salt, &req_id, lbl, 0);
            }
            Json(serde_json::json!({
                "id": req_id,
                "object": "text_completion",
                "created": unix_ts(),
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "text": text,
                    "finish_reason": out.finish_reason,
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": out.gen_ids.len(),
                    "total_tokens": prompt_tokens + out.gen_ids.len(),
                }
            }))
            .into_response()
        }
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": e}})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": e.to_string()}})),
        )
            .into_response(),
    }
}

/// Entrypoint invoked by `main.rs` when `Cmd::Serve` detects a NemoChonk checkpoint.
#[allow(clippy::too_many_arguments)]
pub async fn run_nemochonk_server(
    model_dir: &Path,
    lora_dir: Option<&Path>,
    jepa_dir: Option<&Path>,
    jepa_mode: &str,
    parallel: &str,
    host: &str,
    port: u16,
    served_model_name: String,
    max_seq_len: usize,
    gpu_memory_utilization: f64,
    max_num_seqs: usize,
    max_chunk_tokens: usize,
    jepa_replay_path: Option<&Path>,
    jepa_online_log: bool,
    jepa_anchor: Option<&Path>,
) -> Result<(), String> {
    let served_model_name = if served_model_name.is_empty() {
        "nemochonk-nano-95b".to_string()
    } else {
        served_model_name
    };
    let parsed_jepa_mode = if jepa_mode.trim().eq_ignore_ascii_case("auto") || jepa_mode.trim().is_empty() {
        None
    } else {
        Some(JepaMode::parse(jepa_mode)?)
    };
    let tokenizer = Arc::new(NemoChonkTokenizer::load(model_dir)?);
    let pipeline = Arc::new(NemoChonkReplicaPool::load_with_lora_and_jepa(
        model_dir,
        lora_dir,
        jepa_dir,
        parsed_jepa_mode,
        Some(parallel),
        max_num_seqs.max(1),
        max_seq_len,
        max_chunk_tokens,
        gpu_memory_utilization,
    )?);
    let num_slots = pipeline.num_slots;
    let eff_max_seq = pipeline.max_seq_per_slot;
    let topo_label = pipeline.topology.label();
    let n_replicas = pipeline.replicas.len();
    // Anonymous latent replay ring buffer: created when explicitly requested
    // (--jepa-replay-path, --jepa-online-log, or --jepa-anchor); default path
    // <jepa_dir>/jepa_replay_ring.bin (plan §1.2), falling back to <model_dir>.
    let resolved_jepa_dir = pipeline
        .jepa
        .head()
        .map(|h| h.dir.clone())
        .or_else(|| jepa_dir.map(|p| p.to_path_buf()));
    let jepa_replay = if jepa_replay_path.is_some() || jepa_online_log || jepa_anchor.is_some() {
        let path = match jepa_replay_path {
            Some(p) => p.to_path_buf(),
            None => match resolved_jepa_dir.as_deref() {
                Some(jd) => jd.join("jepa_replay_ring.bin"),
                None => model_dir.join("jepa_replay_ring.bin"),
            },
        };
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let buf = JepaReplayBuffer::open(&path, 1500)?;
        buf.set_enabled(jepa_online_log);
        eprintln!(
            "[breadgin:nemochonk] JEPA online replay ring: {} (max 1500 records · {})",
            path.display(),
            if jepa_online_log { "logging ON" } else { "logging OFF" }
        );
        Some(Arc::new(buf))
    } else {
        None
    };
    let dashboard = DashboardHub::start_nemochonk(
        Arc::clone(&pipeline),
        served_model_name.clone(),
        eff_max_seq,
        SandboxMode::Off,
    );
    let jepa_last_gate: Arc<std::sync::Mutex<Option<serde_json::Value>>> =
        Arc::new(std::sync::Mutex::new(None));
    let jepa_updating = Arc::new(AtomicBool::new(false));
    let state = NcServerState {
        pipeline: Arc::clone(&pipeline),
        tokenizer,
        dashboard,
        admission: Arc::new(Semaphore::new(num_slots)),
        served_model_name,
        max_seq_len: eff_max_seq,
        jepa_replay: jepa_replay.clone(),
        jepa_salt: random_jepa_salt(),
        jepa_dir: resolved_jepa_dir.clone(),
        anchor_path: jepa_anchor.map(|p| p.to_path_buf()),
        jepa_last_gate: Arc::clone(&jepa_last_gate),
        jepa_updating: Arc::clone(&jepa_updating),
    };

    // Background idle shadow-retrainer (plan §1.5): automatically triggers
    // when active_requests == 0 and new_records >= 100 (only if replay + anchor
    // are both configured and logging is enabled).
    if let (Some(buf_bg), Some(anchor_bg)) = (jepa_replay, jepa_anchor.map(|p| p.to_path_buf())) {
        let pipe_bg = Arc::clone(&pipeline);
        let dir_bg = resolved_jepa_dir;
        let gate_bg = Arc::clone(&jepa_last_gate);
        let upd_bg = Arc::clone(&jepa_updating);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(60));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                ticker.tick().await;
                if !buf_bg.enabled()
                    || pipe_bg.active_requests() > 0
                    || buf_bg.records_since_update() < 100
                {
                    continue;
                }
                match run_shadow_update_cycle(
                    Arc::clone(&pipe_bg),
                    Arc::clone(&buf_bg),
                    dir_bg.clone(),
                    Some(anchor_bg.clone()),
                    Arc::clone(&gate_bg),
                    Arc::clone(&upd_bg),
                )
                .await
                {
                    Ok((promoted, rep)) => eprintln!(
                        "[breadgin:nemochonk] Auto idle JEPA shadow update: promoted={} reason={}",
                        promoted,
                        rep.get("reason").and_then(|v| v.as_str()).unwrap_or("")
                    ),
                    Err((_, msg)) => eprintln!(
                        "[breadgin:nemochonk] Auto idle JEPA shadow update skipped: {}",
                        msg
                    ),
                }
            }
        });
    }

    let app = Router::new()
        .route("/", get(|| async { Redirect::temporary("/dashboard") }))
        .route("/dashboard", get(nc_dashboard_handler))
        .route("/health", get(nc_health_handler))
        .route("/v1/models", get(nc_models_handler))
        .route("/v1/chat/completions", post(nc_chat_completions_handler))
        .route("/v1/completions", post(nc_completions_handler))
        .route("/v1/lora/status", get(nc_lora_status_handler))
        .route("/v1/lora/load", post(nc_lora_load_handler))
        .route("/v1/lora/unload", post(nc_lora_unload_handler))
        // vLLM-compatible dynamic LoRA hot-swap aliases (plug-and-play with v5.4 rollout_backends.py)
        .route("/v1/load_lora_adapter", post(nc_lora_load_handler))
        .route("/v1/unload_lora_adapter", post(nc_lora_unload_handler))
        // Native Latent JEPA runtime endpoints (status, hot-load, mode, fast latent extraction)
        .route("/v1/jepa/status", get(nc_jepa_status_handler))
        .route("/v1/jepa/load", post(nc_jepa_load_handler))
        .route("/v1/jepa/unload", post(nc_jepa_unload_handler))
        .route("/v1/jepa/mode", post(nc_jepa_mode_handler))
        .route("/v1/jepa/extract", post(nc_jepa_extract_handler))
        // Online JEPA replay: privacy-preserving latent ring buffer, feedback,
        // live toggle and manual shadow-gate update (plan §1.4)
        .route("/v1/jepa/feedback", post(nc_jepa_feedback_handler))
        .route("/v1/jepa/replay/stats", get(nc_jepa_replay_stats_handler))
        .route("/v1/jepa/online_log", post(nc_jepa_online_log_handler))
        .route("/v1/jepa/update_now", post(nc_jepa_update_now_handler))
        .route("/api/telemetry", get(nc_telemetry_handler))
        .route("/api/telemetry/reset", post(nc_telemetry_reset_handler))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state);

    let addr = format!("{}:{}", host, port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| format!("bind {}: {}", addr, e))?;
    eprintln!(
        "[breadgin:nemochonk] OpenAI-compatible native SM80 server listening on http://{} \
         (dashboard: http://{}/dashboard, topology={}, replicas={}, max_seq_len={}, slots={}, native MXFP4+BF16)",
        addr, addr, topo_label, n_replicas, eff_max_seq, num_slots
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            eprintln!("[breadgin:nemochonk] Shutdown signal received...");
        })
        .await
        .map_err(|e| format!("nemochonk server error: {}", e))
}

/// Entrypoint invoked by `main.rs` when `Cmd::Generate` detects a NemoChonk checkpoint.
#[allow(clippy::too_many_arguments)]
pub fn run_nemochonk_generate(
    model_dir: &Path,
    lora_dir: Option<&Path>,
    prompt: String,
    images: Vec<String>,
    chat: bool,
    thinking: bool,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    max_seq_len: usize,
) -> Result<(), String> {
    let tok = NemoChonkTokenizer::load(model_dir)?;
    let pipe = NemoChonkPipeline::load_with_lora(model_dir, lora_dir, 1, max_seq_len, 512, 0.95)?;
    let (input_text, prep_images) = if chat || !images.is_empty() {
        let tpl = NemoChonkChatTemplate {
            reasoning_effort: if thinking {
                Some(ReasoningEffort::High)
            } else {
                None
            },
        };
        let content = if images.is_empty() {
            serde_json::Value::String(prompt)
        } else {
            let mut parts: Vec<serde_json::Value> = images
                .iter()
                .map(|p| {
                    serde_json::json!({
                        "type": "image_url",
                        "image_url": {"url": p}
                    })
                })
                .collect();
            parts.push(serde_json::json!({"type": "text", "text": prompt}));
            serde_json::Value::Array(parts)
        };
        let msgs = [ChatMessage {
            role: "user".into(),
            content,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        if let Some(vc) = pipe.config.vision_encoder.as_ref() {
            tpl.render_multimodal(
                &msgs,
                None,
                vc.max_image_size,
                vc.patch_size,
                vc.spatial_merge_size,
            )?
        } else {
            (tpl.render(&msgs, None)?, Vec::new())
        }
    } else {
        (prompt, Vec::new())
    };
    let prompt_ids = tok.encode(&input_text)?;
    let sp = SamplingParams {
        temperature,
        top_p,
        min_p: 0.005,
        top_k: 0,
        repetition_penalty: 1.0,
        seed: None,
        think_budget: None,
    };
    let mut lease = pipe.acquire_slot_for_multimodal(&prompt_ids, &prep_images);
    let t_all = std::time::Instant::now();
    let out = pipe.generate_slot_multimodal(
        &mut lease,
        &prompt_ids,
        &prep_images,
        max_tokens,
        &sp,
        |t| tok.is_eos(t),
        |_| true,
    )?;
    let dec_s = (t_all.elapsed().as_secs_f64() - out.prefill_ms / 1000.0).max(1e-6);
    println!("{}", tok.decode(&out.gen_ids)?);
    let spec_str = if out.spec_steps > 0 {
        let avg = (out.gen_ids.len().saturating_sub(1)) as f64 / out.spec_steps as f64;
        format!(
            " | mtp3: {} steps, {} accepted drafts ({:.2} tok/step)",
            out.spec_steps, out.accepted_drafts, avg
        )
    } else {
        String::new()
    };
    eprintln!(
        "[nemochonk generate] prefill={:.1} ms | decode={} toks in {:.2}s ({:.2} tok/s){}",
        out.prefill_ms,
        out.gen_ids.len(),
        dec_s,
        out.gen_ids.len() as f64 / dec_s,
        spec_str
    );
    Ok(())
}

/// Extract a UTF-8-safe streaming delta from `s`, holding back trailing `\u{FFFD}`
/// replacement characters emitted when a multi-byte UTF-8 sequence (e.g. 4-byte emoji
/// like `🐔`/`🌙` or accented characters) is split across BPE tokens, and clamping
/// `emitted_len` onto a valid UTF-8 char boundary so slicing can never panic.
#[allow(dead_code)]
fn safe_stream_delta<'a>(
    s: &'a str,
    emitted_len: &mut usize,
    flush_final: bool,
) -> Option<&'a str> {
    let stable = if flush_final {
        s
    } else {
        s.trim_end_matches('\u{FFFD}')
    };
    if stable.len() <= *emitted_len {
        return None;
    }
    let mut start = *emitted_len;
    while start < stable.len() && !stable.is_char_boundary(start) {
        start += 1;
    }
    if start >= stable.len() {
        return None;
    }
    *emitted_len = stable.len();
    Some(&stable[start..])
}

#[cfg(test)]
mod tests {
    use super::safe_stream_delta;

    #[test]
    fn test_safe_stream_delta_split_emoji_no_panic_no_replacement_leak() {
        let mut emitted = 0usize;
        // Normal ASCII prefix
        assert_eq!(safe_stream_delta("hello ", &mut emitted, false), Some("hello "));
        assert_eq!(emitted, 6);
        // First half of 4-byte emoji decodes as trailing U+FFFD (3 bytes) -> held back!
        assert_eq!(safe_stream_delta("hello \u{FFFD}", &mut emitted, false), None);
        assert_eq!(emitted, 6);
        // Second half arrives -> full 4-byte emoji emitted cleanly!
        assert_eq!(safe_stream_delta("hello 🐔", &mut emitted, false), Some("🐔"));
        assert_eq!(emitted, 10);
        // Second split emoji followed by text
        assert_eq!(
            safe_stream_delta("hello 🐔 \u{FFFD}", &mut emitted, false),
            Some(" ")
        );
        assert_eq!(
            safe_stream_delta("hello 🐔 🌙!", &mut emitted, false),
            Some("🌙!")
        );
    }

    #[test]
    fn test_safe_stream_delta_clamps_non_char_boundary_safely() {
        // Simulate emitted_len landing mid-character (inside 4-byte '🐔' at bytes 0..4)
        let mut emitted = 3usize;
        assert_eq!(safe_stream_delta("🐔ok", &mut emitted, false), Some("ok"));
        assert_eq!(emitted, 6);
        // Final flush emits literal U+FFFD if generation truly ends on one
        let mut emitted2 = 2usize;
        assert_eq!(
            safe_stream_delta("hi\u{FFFD}", &mut emitted2, true),
            Some("\u{FFFD}")
        );
    }
}
