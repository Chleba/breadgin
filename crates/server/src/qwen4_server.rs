//! OpenAI-compatible HTTP/SSE server for Qwen4-35B-A3B (`4×DP1` / `2×DP1` / `1×DP1`)
//! with HBM2e-resident PLE (`--ple-placement auto|vram|host`), dynamic BF16 QSA + Shared-Expert
//! LoRA hot-swap (`/v1/lora/load`, `/v1/lora/unload`), and single-pass Layer-23/39 JEPA v3
//! latent span extraction (`/v1/jepa/extract`).
//!
//! Kept isolated from the GLM-5.3-Flash serving handlers in `main.rs` so the production GLM path
//! remains byte-identical.

use crate::dashboard::{DashboardHub, DASHBOARD_HTML};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use breadgin_engine::chat::{
    format_chat_prompt, split_reasoning, ChatMessage, ModelTokenizer, StreamEvent,
    StreamToolParser, ToolArgTypes,
};
use breadgin_engine::model::{PlePlacement, SamplingParams};
use breadgin_engine::nemochonk::jepa::{encode_f32_slice_b64, JepaMode};
use breadgin_engine::qwen4_pool::{Qwen4JepaTraceMeta, Qwen4ReplicaPool};
use infer_kit::sandbox::SandboxMode;
use serde::Deserialize;
use std::convert::Infallible;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, Semaphore};
use tokio_stream::wrappers::ReceiverStream;

/// Detect a Qwen4-35B-A3B or Agnes-3.1-Flash checkpoint directory from `config.json`.
pub fn is_qwen4_model_dir(model_dir: &Path) -> bool {
    let cfg_path = model_dir.join("config.json");
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    let is_match = |s: &str| {
        let lo = s.to_ascii_lowercase();
        lo == "qwen4_moe" || lo.starts_with("qwen4") || lo == "agnes_moe" || lo.starts_with("agnes")
    };
    if v.get("model_type").and_then(|x| x.as_str()).map(is_match).unwrap_or(false) {
        return true;
    }
    if v.get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(|x| x.as_str())
        .map(is_match)
        .unwrap_or(false)
    {
        return true;
    }
    v.get("architectures")
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter().any(|x| {
                x.as_str()
                    .map(|s| {
                        let lo = s.to_ascii_lowercase();
                        lo.contains("qwen4") || lo.contains("agnes")
                    })
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn err_response(status: StatusCode, msg: impl Into<String>) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": {
                "message": msg.into(),
                "type": "invalid_request_error"
            }
        })),
    )
        .into_response()
}

#[derive(Clone)]
struct Q4ServerState {
    pool: Arc<Qwen4ReplicaPool>,
    tokenizer: Arc<ModelTokenizer>,
    dashboard: Arc<DashboardHub>,
    admission: Arc<Semaphore>,
    served_model_name: String,
    max_seq_len: usize,
}

#[derive(Debug, Deserialize)]
struct Q4ChatReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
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
    n: Option<usize>,
    #[serde(default)]
    stop: Option<serde_json::Value>,
    #[serde(default = "default_enable_thinking")]
    enable_thinking: bool,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    reasoning: Option<serde_json::Value>,
    #[serde(default)]
    thinking: Option<serde_json::Value>,
    #[serde(default)]
    chat_template_kwargs: Option<serde_json::Value>,
    #[serde(default)]
    jepa_mode: Option<String>,
    #[serde(default)]
    think_budget: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct Q4CompletionReq {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    prompt_token_ids: Option<Vec<i32>>,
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
    #[serde(default)]
    think_budget: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct Q4LoraLoadReq {
    #[serde(alias = "lora_path", alias = "lora_dir")]
    adapter_dir: String,
    #[serde(default, rename = "lora_name")]
    _lora_name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Q4JepaExtractReq {
    #[serde(default)]
    tokens: Option<Vec<i32>>,
    #[serde(default)]
    text: Option<String>,
    spans: Vec<[usize; 2]>,
    #[serde(default)]
    format: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Q4JepaModeReq {
    mode: String,
}

#[derive(Debug, Deserialize)]
struct Q4JepaLoadReq {
    #[serde(alias = "jepa_dir", alias = "path")]
    dir: String,
    #[serde(default)]
    mode: Option<String>,
}

fn default_max_tokens() -> usize {
    4096
}
fn default_temp() -> f32 {
    0.7
}
fn default_top_p() -> f32 {
    0.95
}
fn default_enable_thinking() -> bool {
    true
}

fn parse_stop_sequences(val: &Option<serde_json::Value>) -> Vec<String> {
    match val {
        Some(serde_json::Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().filter(|s| !s.is_empty()).map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

fn trim_stop_seq(text: &str, stops: &[String]) -> (String, bool) {
    let mut best: Option<usize> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str()) {
            best = Some(match best {
                Some(b) => b.min(pos),
                None => pos,
            });
        }
    }
    if let Some(pos) = best {
        (text[..pos].to_string(), true)
    } else {
        (text.to_string(), false)
    }
}

async fn q4_health_handler(State(st): State<Q4ServerState>) -> impl IntoResponse {
    Json(serde_json::json!({
        "status": "ok",
        "family": "qwen4",
        "model": st.served_model_name,
        "topology": st.pool.topology.label(),
        "replicas": st.pool.replicas.len(),
        "replica_devs": st.pool.replica_devs,
        "slots_per_replica": st.pool.slots_per_replica,
        "num_slots": st.pool.num_slots,
        "max_seq_len": st.max_seq_len,
        "ple_in_vram": st.pool.ple_in_vram,
        "has_mtp": st.pool.has_mtp,
        "mtp_k": st.pool.mtp_k,
        "active_requests": st.pool.active_requests(),
        "lora": st.pool.lora_status(),
        "jepa": st.pool.jepa_status(),
    }))
}

async fn q4_models_handler(State(st): State<Q4ServerState>) -> impl IntoResponse {
    let efforts = serde_json::json!(["off", "low", "high", "xhigh"]);
    let sampling = serde_json::json!({
        "temperature": default_temp(),
        "top_p": default_top_p(),
        "min_p": 0.05
    });
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": st.served_model_name,
            "object": "model",
            "created": unix_ts(),
            "owned_by": "breadgin",
            "max_model_len": st.max_seq_len,
            "max_num_seqs": st.pool.num_slots,
            "topology": st.pool.topology.label(),
            "replicas": st.pool.replicas.len(),
            "ple_in_vram": st.pool.ple_in_vram,
            "reasoning": true,
            "reasoning_efforts": efforts,
            "recommended_sampling": sampling,
            "lora": st.pool.lora_status(),
        }]
    }))
}

async fn q4_dashboard_handler() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

async fn q4_telemetry_handler(State(st): State<Q4ServerState>) -> Json<serde_json::Value> {
    let snap = st.dashboard.snapshot();
    Json(serde_json::to_value(snap).unwrap_or_default())
}

async fn q4_telemetry_reset_handler(State(st): State<Q4ServerState>) -> Response {
    match st.dashboard.reset() {
        Ok(()) => Json(serde_json::json!({ "status": "ok" })).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn q4_lora_status_handler(State(st): State<Q4ServerState>) -> impl IntoResponse {
    Json(st.pool.lora_status())
}

async fn q4_lora_load_handler(
    State(st): State<Q4ServerState>,
    Json(req): Json<Q4LoraLoadReq>,
) -> Response {
    let dir = std::path::PathBuf::from(req.adapter_dir.trim());
    if !dir.is_dir() {
        return err_response(
            StatusCode::BAD_REQUEST,
            format!("adapter_dir '{}' does not exist or is not a directory", dir.display()),
        );
    }
    let n_permits = st.pool.num_slots.max(1) as u32;
    let _drain_guard = match st.admission.clone().acquire_many_owned(n_permits).await {
        Ok(p) => p,
        Err(_) => return err_response(StatusCode::SERVICE_UNAVAILABLE, "server shutting down"),
    };
    let pool = Arc::clone(&st.pool);
    match tokio::task::spawn_blocking(move || pool.load_lora(&dir)).await {
        Ok(Ok(status)) => (StatusCode::OK, Json(status)).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn q4_lora_unload_handler(State(st): State<Q4ServerState>) -> Response {
    let n_permits = st.pool.num_slots.max(1) as u32;
    let _drain_guard = match st.admission.clone().acquire_many_owned(n_permits).await {
        Ok(p) => p,
        Err(_) => return err_response(StatusCode::SERVICE_UNAVAILABLE, "server shutting down"),
    };
    let pool = Arc::clone(&st.pool);
    match tokio::task::spawn_blocking(move || pool.unload_lora()).await {
        Ok(Ok(status)) => (StatusCode::OK, Json(status)).into_response(),
        Ok(Err(e)) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn q4_jepa_status_handler(State(st): State<Q4ServerState>) -> impl IntoResponse {
    Json(st.pool.jepa_status())
}

async fn q4_jepa_mode_handler(
    State(st): State<Q4ServerState>,
    Json(req): Json<Q4JepaModeReq>,
) -> Response {
    match JepaMode::parse(&req.mode) {
        Ok(m) => Json(st.pool.set_jepa_mode(m)).into_response(),
        Err(e) => err_response(StatusCode::BAD_REQUEST, e),
    }
}

async fn q4_jepa_load_handler(
    State(st): State<Q4ServerState>,
    Json(req): Json<Q4JepaLoadReq>,
) -> Response {
    let dir = std::path::PathBuf::from(req.dir.trim());
    let mode = match req.mode.as_deref() {
        Some(m) => match JepaMode::parse(m) {
            Ok(parsed) => Some(parsed),
            Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
        },
        None => None,
    };
    match st.pool.load_jepa(&dir, mode) {
        Ok(status) => (StatusCode::OK, Json(status)).into_response(),
        Err(e) => err_response(StatusCode::BAD_REQUEST, e),
    }
}

async fn q4_jepa_unload_handler(State(st): State<Q4ServerState>) -> impl IntoResponse {
    Json(st.pool.unload_jepa())
}

async fn q4_jepa_extract_handler(
    State(st): State<Q4ServerState>,
    Json(req): Json<Q4JepaExtractReq>,
) -> Response {
    let tokens = match (req.tokens, req.text) {
        (Some(toks), _) => toks,
        (None, Some(txt)) => match st.tokenizer.encode(&txt) {
            Ok(ids) => ids,
            Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
        },
        (None, None) => {
            return err_response(StatusCode::BAD_REQUEST, "provide either 'tokens' or 'text'");
        }
    };
    if req.spans.is_empty() {
        return err_response(StatusCode::BAD_REQUEST, "spans must be non-empty");
    }
    let spans: Vec<(usize, usize)> = req.spans.iter().map(|&[a, b]| (a, b)).collect();
    let use_b64 = req
        .format
        .as_deref()
        .map(|s| !s.eq_ignore_ascii_case("json"))
        .unwrap_or(true);
    let permit = match st.admission.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => return err_response(StatusCode::SERVICE_UNAVAILABLE, "server shutting down"),
    };
    let pool = Arc::clone(&st.pool);
    let n_tokens = tokens.len();
    let res = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        pool.extract_jepa_latents(&tokens, &spans)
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
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn q4_chat_completions_handler(
    State(st): State<Q4ServerState>,
    Json(req): Json<Q4ChatReq>,
) -> Response {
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

    let mut req_thinking = req.enable_thinking;
    if let Some(b) = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|v| v.as_bool())
    {
        req_thinking = b;
    }
    if let Some(b) = req
        .reasoning
        .as_ref()
        .and_then(|r| r.get("enabled"))
        .and_then(|v| v.as_bool())
    {
        req_thinking = b;
    }
    if let Some(t) = req
        .thinking
        .as_ref()
        .and_then(|t| t.get("type"))
        .and_then(|v| v.as_str())
    {
        if t.eq_ignore_ascii_case("disabled") || t.eq_ignore_ascii_case("off") {
            req_thinking = false;
        } else if t.eq_ignore_ascii_case("enabled") {
            req_thinking = true;
        }
    }

    let qwen4_effort: &'static str = if !req_thinking {
        "off"
    } else {
        match raw_effort
            .as_deref()
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("off") | Some("none") | Some("disabled") => "off",
            Some("low") => "low",
            Some("xhigh") | Some("max") => "xhigh",
            _ => "high",
        }
    };

    let (prompt_ids, started_think) = if st.tokenizer.is_qwen4() {
        let (ids, _rendered) = match st
            .tokenizer
            .encode_chat_qwen4(&req.messages, Some(qwen4_effort), true)
        {
            Ok(v) => v,
            Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
        };
        (ids, qwen4_effort != "off")
    } else {
        let prompt_str = match format_chat_prompt(&req.messages, Some("low"), qwen4_effort != "off")
        {
            Ok(s) => s,
            Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
        };
        let ids = match st.tokenizer.encode(&prompt_str) {
            Ok(v) => v,
            Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
        (ids, qwen4_effort != "off")
    };
    let max_new = req.max_completion_tokens.unwrap_or(req.max_tokens).max(1);
    if prompt_ids.len() + max_new + 16 > st.max_seq_len {
        return err_response(
            StatusCode::BAD_REQUEST,
            format!(
                "prompt ({}) + max_tokens ({}) exceeds max_seq_len {}",
                prompt_ids.len(),
                max_new,
                st.max_seq_len
            ),
        );
    }

    let model_name = req.model.unwrap_or_else(|| st.served_model_name.clone());
    let stops = parse_stop_sequences(&req.stop);
    let n_choices = req.n.unwrap_or(1).clamp(1, st.pool.num_slots.max(1).min(4));
    let req_id = format!("chatcmpl-q4-{}", uuid::Uuid::new_v4());
    let created = unix_ts();
    let sampling = SamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        min_p: req
            .min_p
            .unwrap_or(if req.temperature > 1e-5 { 0.05 } else { 0.0 }),
        top_k: req.top_k.unwrap_or(0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        seed: req.seed,
        think_budget: req.think_budget,
    };
    let want_dflash = sampling.is_greedy() && (sampling.repetition_penalty - 1.0).abs() <= 1e-4;

    let jepa_mode_override: Option<JepaMode> = match req.jepa_mode.as_deref() {
        Some(m) if !m.trim().is_empty() => match JepaMode::parse(m) {
            Ok(parsed) => Some(parsed),
            Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
        },
        _ => None,
    };
    let eff_jepa_active = jepa_mode_override
        .unwrap_or_else(|| st.pool.jepa.default_mode())
        .is_active()
        && st.pool.jepa.head().is_some()
        && started_think;

    if !req.stream {
        let permits_needed = n_choices as u32;
        let permits = match st.admission.clone().acquire_many_owned(permits_needed).await {
            Ok(p) => p,
            Err(_) => return err_response(StatusCode::SERVICE_UNAVAILABLE, "server shutting down"),
        };
        let pool = Arc::clone(&st.pool);
        let tok = Arc::clone(&st.tokenizer);
        let prompt_len = prompt_ids.len();
        let stops_bg = stops.clone();
        let res = tokio::task::spawn_blocking(move || {
            let _permits = permits;
            if n_choices <= 1 {
                let mut lease = pool.acquire_slot_for_prompt(&prompt_ids, want_dflash);
                if eff_jepa_active {
                    let (out, jmeta) = pool.generate_slot_with_jepa(
                        &mut lease,
                        &prompt_ids,
                        max_new,
                        &sampling,
                        started_think,
                        jepa_mode_override,
                        |t| tok.is_eos(t),
                    )?;
                    let raw = tok.decode(&out.gen_ids)?;
                    return Ok::<_, String>((
                        vec![(raw, out.finish_reason, jmeta)],
                        out.gen_ids.len(),
                        out.cached_tokens,
                    ));
                }
                let mut acc_ids: Vec<i32> = Vec::new();
                let out = pool.generate_slot_with_params(
                    &mut lease,
                    &prompt_ids,
                    Vec::new(),
                    max_new,
                    &sampling,
                    |t| tok.is_eos(t),
                    |toks| {
                        if !stops_bg.is_empty() {
                            acc_ids.extend_from_slice(toks);
                            let txt = tok.decode(&acc_ids).unwrap_or_default();
                            if stops_bg.iter().any(|s| txt.contains(s.as_str())) {
                                return false;
                            }
                        }
                        true
                    },
                )?;
                let raw = tok.decode(&out.gen_ids)?;
                Ok::<_, String>((vec![(raw, out.finish_reason, None::<Qwen4JepaTraceMeta>)], out.gen_ids.len(), out.cached_tokens))
            } else {
                // Parallel n > 1 across independent DP replicas!
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_choices);
                    for ci in 0..n_choices {
                        let pool_r = &pool;
                        let tok_r = &tok;
                        let pids = &prompt_ids;
                        let stops_r = &stops_bg;
                        let mut sp = sampling.clone();
                        if ci > 0 && sp.is_greedy() {
                            sp.temperature = 0.6;
                            sp.min_p = 0.05;
                        }
                        sp.seed = Some(
                            sp.seed
                                .unwrap_or(0x517cc1b727220a95u64)
                                .wrapping_add((ci as u64 + 1) * 0x9e3779b9),
                        );
                        handles.push(s.spawn(move || {
                            let mut lease = pool_r.acquire_slot_for_prompt(pids, want_dflash && ci == 0);
                            if eff_jepa_active {
                                let (out, jmeta) = pool_r.generate_slot_with_jepa(
                                    &mut lease,
                                    pids,
                                    max_new,
                                    &sp,
                                    started_think,
                                    jepa_mode_override,
                                    |t| tok_r.is_eos(t),
                                )?;
                                let raw = tok_r.decode(&out.gen_ids)?;
                                return Ok::<_, String>((raw, out.finish_reason, jmeta, out.gen_ids.len(), out.cached_tokens));
                            }
                            let mut acc_ids: Vec<i32> = Vec::new();
                            let out = pool_r.generate_slot_with_params(
                                &mut lease,
                                pids,
                                Vec::new(),
                                max_new,
                                &sp,
                                |t| tok_r.is_eos(t),
                                |toks| {
                                    if !stops_r.is_empty() {
                                        acc_ids.extend_from_slice(toks);
                                        let txt = tok_r.decode(&acc_ids).unwrap_or_default();
                                        if stops_r.iter().any(|st_s| txt.contains(st_s.as_str())) {
                                            return false;
                                        }
                                    }
                                    true
                                },
                            )?;
                            let raw = tok_r.decode(&out.gen_ids)?;
                            Ok::<_, String>((raw, out.finish_reason, None::<Qwen4JepaTraceMeta>, out.gen_ids.len(), out.cached_tokens))
                        }));
                    }
                    let mut pairs = Vec::with_capacity(n_choices);
                    let mut comp_tot = 0usize;
                    let mut cached_tot = 0usize;
                    for h in handles {
                        let (raw, fin, jmeta, n_gen, n_cached) =
                            h.join().map_err(|_| "qwen4 parallel choice panicked".to_string())??;
                        pairs.push((raw, fin, jmeta));
                        comp_tot += n_gen;
                        cached_tot += n_cached;
                    }
                    Ok::<_, String>((pairs, comp_tot, cached_tot))
                })
            }
        })
        .await;

        match res {
            Ok(Ok((items, comp_toks, cached_tokens))) => {
                let first_jepa = items.first().and_then(|(_, _, jm)| jm.clone());
                let choices: Vec<serde_json::Value> = items
                    .iter()
                    .enumerate()
                    .map(|(idx, (raw_text, fin, jmeta))| {
                        let (trimmed, hit_stop) = if !stops.is_empty() {
                            trim_stop_seq(raw_text, &stops)
                        } else {
                            (raw_text.clone(), false)
                        };
                        let eff_fin = if hit_stop { "stop" } else { *fin };
                        let (reasoning, visible) = split_reasoning(&trimmed, started_think);
                        let mut c = serde_json::json!({
                            "index": idx,
                            "message": {
                                "role": "assistant",
                                "content": visible,
                                "reasoning_content": reasoning,
                            },
                            "finish_reason": eff_fin,
                        });
                        if let Some(jm) = jmeta {
                            c["jepa"] = serde_json::to_value(jm).unwrap_or_default();
                        }
                        c
                    })
                    .collect();
                let mut body = serde_json::json!({
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": choices,
                    "usage": {
                        "prompt_tokens": prompt_len,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_len + comp_toks,
                        "prompt_tokens_details": { "cached_tokens": cached_tokens }
                    }
                });
                if let Some(jm) = first_jepa {
                    body["jepa"] = serde_json::to_value(jm).unwrap_or_default();
                }
                Json(body).into_response()
            }
            Ok(Err(e)) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
            Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        }
    } else {
        let permit = match st.admission.clone().acquire_owned().await {
            Ok(p) => p,
            Err(_) => return err_response(StatusCode::SERVICE_UNAVAILABLE, "server shutting down"),
        };
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(32);
        let pool = Arc::clone(&st.pool);
        let tok = Arc::clone(&st.tokenizer);
        let stops_bg = stops;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let mut lease = pool.acquire_slot_for_prompt(&prompt_ids, want_dflash);
            let mut acc_ids: Vec<i32> = Vec::new();
            let mut prev_decoded = String::new();
            let mut parser = StreamToolParser::new(started_think, false, ToolArgTypes::default());
            let mut hit_stop_seq = false;

            let send_event = |ev: StreamEvent, tx: &mpsc::Sender<Result<Event, Infallible>>| -> bool {
                let delta_json = match ev {
                    StreamEvent::Reasoning(r) => serde_json::json!({ "reasoning_content": r }),
                    StreamEvent::Content(c) => serde_json::json!({ "content": c }),
                    StreamEvent::ToolCall { index, call } => {
                        serde_json::json!({ "tool_calls": [call.to_openai_delta_json(index)] })
                    }
                };
                let chunk = serde_json::json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta_json, "finish_reason": null}]
                });
                tx.blocking_send(Ok(Event::default().data(chunk.to_string()))).is_ok()
            };

            let res = pool.generate_slot_with_params(
                &mut lease,
                &prompt_ids,
                Vec::new(),
                max_new,
                &sampling,
                |t| tok.is_eos(t),
                |new_toks| {
                    if tx.is_closed() {
                        return false;
                    }
                    acc_ids.extend_from_slice(new_toks);
                    let full = tok.decode(&acc_ids).unwrap_or_default();
                    let stable = full.trim_end_matches('\u{FFFD}');
                    let delta = if stable.len() >= prev_decoded.len() && stable.starts_with(&prev_decoded) {
                        stable[prev_decoded.len()..].to_string()
                    } else {
                        String::new()
                    };
                    if !delta.is_empty() {
                        prev_decoded = stable.to_string();
                        if !stops_bg.is_empty() && stops_bg.iter().any(|s| prev_decoded.contains(s.as_str())) {
                            hit_stop_seq = true;
                            return false;
                        }
                        for ev in parser.push(&delta) {
                            if !send_event(ev, &tx) {
                                return false;
                            }
                        }
                    }
                    true
                },
            );
            for ev in parser.finish() {
                let _ = send_event(ev, &tx);
            }
            let finish_reason = match res {
                Ok(out) => {
                    if hit_stop_seq {
                        "stop"
                    } else {
                        out.finish_reason
                    }
                }
                Err(_) => "stop",
            };
            let done_chunk = serde_json::json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
            });
            let _ = tx.blocking_send(Ok(Event::default().data(done_chunk.to_string())));
            let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
        });
        Sse::new(ReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    }
}

async fn q4_completions_handler(
    State(st): State<Q4ServerState>,
    Json(req): Json<Q4CompletionReq>,
) -> Response {
    let prompt_ids = if let Some(ids) = req.prompt_token_ids {
        ids
    } else {
        match st.tokenizer.encode(&req.prompt) {
            Ok(ids) => ids,
            Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
        }
    };
    let max_new = req.max_tokens.max(1);
    let sampling = SamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        min_p: req
            .min_p
            .unwrap_or(if req.temperature > 1e-5 { 0.05 } else { 0.0 }),
        top_k: req.top_k.unwrap_or(0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        seed: req.seed,
        think_budget: req.think_budget,
    };
    let want_dflash = sampling.is_greedy() && (sampling.repetition_penalty - 1.0).abs() <= 1e-4;
    let model_name = req.model.unwrap_or_else(|| st.served_model_name.clone());
    let req_id = format!("cmpl-q4-{}", unix_ts());
    let prompt_tokens = prompt_ids.len();
    let permit = match st.admission.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => return err_response(StatusCode::SERVICE_UNAVAILABLE, "server shutting down"),
    };
    let pool = Arc::clone(&st.pool);
    let tok = Arc::clone(&st.tokenizer);
    let res = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut lease = pool.acquire_slot_for_prompt(&prompt_ids, want_dflash);
        pool.generate_slot_with_params(
            &mut lease,
            &prompt_ids,
            Vec::new(),
            max_new,
            &sampling,
            |t| tok.is_eos(t),
            |_| true,
        )
    })
    .await;

    match res {
        Ok(Ok(out)) => {
            let text = st.tokenizer.decode(&out.gen_ids).unwrap_or_default();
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
        Ok(Err(e)) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// Entrypoint invoked by `main.rs` when `Cmd::Serve` detects a Qwen4-35B-A3B checkpoint.
#[allow(clippy::too_many_arguments)]
pub async fn run_qwen4_server(
    model_dir: &Path,
    lora_dir: Option<&Path>,
    jepa_dir: Option<&Path>,
    jepa_mode: &str,
    dflash2_dir: Option<&Path>,
    enable_vision: bool,
    use_mtp: bool,
    mtp_k: usize,
    parallel: &str,
    ple_placement: &str,
    host: &str,
    port: u16,
    served_model_name: String,
    max_seq_len: usize,
    gpu_memory_utilization: f64,
    max_num_seqs: usize,
    max_chunk_tokens: usize,
) -> Result<(), String> {
    let _ = PlePlacement::parse(ple_placement)?;
    std::env::set_var("BREADGIN_PLE_PLACEMENT", ple_placement);
    let parsed_jepa_mode = if jepa_mode.trim().eq_ignore_ascii_case("auto") || jepa_mode.trim().is_empty() {
        None
    } else {
        Some(JepaMode::parse(jepa_mode)?)
    };

    let pool = Arc::new(Qwen4ReplicaPool::load_with_jepa_options(
        model_dir,
        dflash2_dir,
        enable_vision,
        use_mtp,
        mtp_k,
        max_num_seqs.max(1),
        max_seq_len,
        max_chunk_tokens,
        gpu_memory_utilization,
        Some(parallel),
        jepa_dir,
        parsed_jepa_mode,
    )?);

    if let Some(ldir) = lora_dir {
        let st = pool.load_lora(ldir)?;
        eprintln!(
            "[breadgin:qwen4] Startup LoRA merged across {} replica(s): {} targets ({} params) in {:.1} ms",
            pool.replicas.len(),
            st.num_targets,
            st.total_lora_params,
            st.load_ms
        );
    }

    let served_model_name = if served_model_name.is_empty() {
        let is_agnes = std::fs::read_to_string(model_dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("model_type").and_then(|m| m.as_str()).map(|s| s.eq_ignore_ascii_case("agnes_moe")))
            .unwrap_or(false);
        let dir_lo = model_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let lora_lo = lora_dir
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if is_agnes {
            if dir_lo.contains("breadagnes") || lora_lo.contains("breadagnes") {
                "breadagnes-3.1-flash".to_string()
            } else {
                "agnes-3.1-flash".to_string()
            }
        } else if dir_lo.contains("breadwen") || lora_lo.contains("breadwen") {
            "breadwen-35b-a3b".to_string()
        } else {
            "qwen4-35b-a3b".to_string()
        }
    } else {
        served_model_name
    };

    let eos_ids = pool.replicas[0].tc.eos_token_id.clone();
    let tokenizer = Arc::new(ModelTokenizer::load(model_dir, eos_ids)?);
    let num_slots = pool.num_slots;
    let eff_max_seq = pool.max_seq_per_slot;
    let topo_label = pool.topology.label();
    let n_replicas = pool.replicas.len();
    let ple_in_vram = pool.ple_in_vram;

    let dashboard = DashboardHub::start(
        Arc::clone(&pool.replicas[0]),
        served_model_name.clone(),
        eff_max_seq,
        SandboxMode::Off,
    );

    let state = Q4ServerState {
        pool,
        tokenizer,
        dashboard,
        admission: Arc::new(Semaphore::new(num_slots)),
        served_model_name,
        max_seq_len: eff_max_seq,
    };

    let app = Router::new()
        .route("/", get(|| async { Redirect::temporary("/dashboard") }))
        .route("/dashboard", get(q4_dashboard_handler))
        .route("/health", get(q4_health_handler))
        .route("/v1/models", get(q4_models_handler))
        .route("/v1/chat/completions", post(q4_chat_completions_handler))
        .route("/v1/completions", post(q4_completions_handler))
        .route("/v1/lora/status", get(q4_lora_status_handler))
        .route("/v1/lora/load", post(q4_lora_load_handler))
        .route("/v1/lora/unload", post(q4_lora_unload_handler))
        .route("/v1/load_lora_adapter", post(q4_lora_load_handler))
        .route("/v1/unload_lora_adapter", post(q4_lora_unload_handler))
        .route("/v1/jepa/status", get(q4_jepa_status_handler))
        .route("/v1/jepa/mode", post(q4_jepa_mode_handler))
        .route("/v1/jepa/load", post(q4_jepa_load_handler))
        .route("/v1/jepa/unload", post(q4_jepa_unload_handler))
        .route("/v1/jepa/extract", post(q4_jepa_extract_handler))
        .route("/api/telemetry", get(q4_telemetry_handler))
        .route("/api/telemetry/reset", post(q4_telemetry_reset_handler))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state);

    let addr = format!("{}:{}", host, port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| format!("bind {}: {}", addr, e))?;
    eprintln!(
        "[breadgin:qwen4] OpenAI-compatible native server listening on http://{} \
         (dashboard: http://{}/dashboard, topology={}, replicas={}, ple_in_vram={}, max_seq_len={}, slots={})",
        addr, addr, topo_label, n_replicas, ple_in_vram, eff_max_seq, num_slots
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            eprintln!("[breadgin:qwen4] Shutdown signal received...");
        })
        .await
        .map_err(|e| format!("qwen4 server error: {}", e))
}
