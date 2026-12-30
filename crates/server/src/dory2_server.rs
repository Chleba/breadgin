//! OpenAI-compatible HTTP/SSE server and CLI runner for NVIDIA Nemotron-Labs Dory 2.0-4B (`dory2`).
//!
//! Supports both HuggingFace Safetensors (`Dory2.0-4B-BF16`) and GGUF v3 (`Dory2.0-4B-BF16.gguf`)
//! transparently, with `4×DP1` (`dp4`) replica parallelism on 4× CMP 170HX, per-request `num_loops`
//! (`1..=4`), native Latent JEPA v3 (`/v1/jepa/extract`, `spiral_breaker`, `latent_rewind`), and
//! live BF16 PEFT LoRA hot-swapping (`/v1/lora/load`, `/v1/lora/unload`).

use crate::dashboard::{DashboardHub, DASHBOARD_HTML};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use infer_kit::sandbox::SandboxMode;
use breadgin_engine::dory2::chat::{
    render_dory2_chat, Dory2ChatOptions, Dory2Message, Dory2ToolCall, DORY2_IM_END_ID,
};
use breadgin_engine::dory2::config::{Dory2Config, RecurrentKvMode};
use breadgin_engine::dory2::pool::{Dory2ReplicaPool, Dory2SamplingParams};
use breadgin_engine::dory2::trainer::{Dory2TrainConfig, Dory2TrainSample};
use breadgin_engine::gguf::GgufFile;
use breadgin_engine::nemochonk::jepa::{JepaHead, JepaMode, JepaRuntime};
use tokio_stream::wrappers::UnboundedReceiverStream;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

/// Returns `true` if `path` is a Dory 2.0 safetensors directory (`config.json` with `model_type == "dory2"`)
/// OR a `.gguf` file/directory whose GGUF header has `general.architecture == "dory2"`.
pub fn is_dory2_model_path(path: &Path) -> bool {
    if path.is_dir() {
        let cfg_p = path.join("config.json");
        if cfg_p.is_file() {
            if let Ok(txt) = std::fs::read_to_string(&cfg_p) {
                if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                    if v.get("model_type").and_then(|m| m.as_str()) == Some("dory2") {
                        return true;
                    }
                }
            }
        }
        if let Ok(rd) = std::fs::read_dir(path) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("gguf") {
                    if let Ok(g) = GgufFile::open(&p) {
                        if g.arch() == Some("dory2") {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }
    if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("gguf") {
        if let Ok(g) = GgufFile::open(path) {
            return g.arch() == Some("dory2");
        }
    }
    false
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Clone)]
struct Dory2ServerState {
    pool: Arc<Dory2ReplicaPool>,
    dashboard: Arc<DashboardHub>,
    served_model_name: String,
}

async fn dashboard_handler() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

async fn telemetry_handler(State(st): State<Arc<Dory2ServerState>>) -> impl IntoResponse {
    Json(st.dashboard.snapshot())
}

async fn telemetry_reset_handler(State(st): State<Arc<Dory2ServerState>>) -> Response {
    match st.dashboard.reset() {
        Ok(()) => Json(json!({"status": "reset"})).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct ChatMsgIn {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
}

#[derive(Debug, Deserialize)]
struct ChatReq {
    #[allow(dead_code)]
    model: Option<String>,
    messages: Vec<ChatMsgIn>,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    num_loops: Option<usize>,
    #[serde(default)]
    vllm_xargs: Option<Value>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    jepa_mode: Option<String>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    medium_effort: Option<bool>,
    #[serde(default)]
    loop_halt_tol: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct CompReq {
    #[allow(dead_code)]
    model: Option<String>,
    prompt: Value,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    num_loops: Option<usize>,
    #[serde(default)]
    vllm_xargs: Option<Value>,
    #[serde(default)]
    jepa_mode: Option<String>,
    #[serde(default)]
    loop_halt_tol: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct JepaExtractReq {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default, alias = "tokens")]
    token_ids: Option<Vec<u32>>,
    #[serde(default)]
    spans: Vec<[usize; 2]>,
    #[serde(default)]
    num_loops: Option<usize>,
    #[serde(default)]
    include_loops: bool,
}

#[derive(Debug, Deserialize)]
struct PathReq {
    #[serde(alias = "lora_path", alias = "adapter_dir", alias = "jepa_dir")]
    path: String,
    #[serde(default)]
    mode: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ModeReq {
    mode: String,
}

fn extract_text_content(v: &Value) -> String {
    if let Some(s) = v.as_str() {
        return s.to_string();
    }
    if let Some(arr) = v.as_array() {
        let mut out = String::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                out.push_str(t);
            }
        }
        return out;
    }
    String::new()
}

fn parse_req_loops(num_loops: Option<usize>, vllm_xargs: &Option<Value>) -> Option<usize> {
    num_loops.or_else(|| {
        vllm_xargs
            .as_ref()
            .and_then(|x| x.get("num_loops"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
    })
}

async fn health_handler(State(st): State<Arc<Dory2ServerState>>) -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "family": "dory2",
        "model": st.served_model_name,
        "topology": st.pool.topology.label(),
        "replicas": st.pool.replica_devs.len(),
        "default_loops": st.pool.default_loops,
        "spec_k": st.pool.spec_k,
        "cuda_graphs": st.pool.use_cuda_graphs,
        "kv_mode": format!("{:?}", st.pool.kv_mode),
        "max_seq_len": st.pool.max_seq_len,
        "jepa": st.pool.jepa_status(),
        "lora": st.pool.lora_status(),
    }))
}

async fn models_handler(State(st): State<Arc<Dory2ServerState>>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.served_model_name,
            "object": "model",
            "created": unix_secs(),
            "owned_by": "nvidia-nemotron-labs",
            "architecture": "dory2",
            "max_model_len": st.pool.max_seq_len,
            "default_loops": st.pool.default_loops,
        }]
    }))
}

async fn chat_completions_handler(
    State(st): State<Arc<Dory2ServerState>>,
    Json(req): Json<ChatReq>,
) -> Response {
    let mut msgs = Vec::with_capacity(req.messages.len());
    for m in &req.messages {
        let mut tcs = Vec::new();
        if let Some(arr) = &m.tool_calls {
            for tc in arr {
                let f = tc.get("function").unwrap_or(tc);
                let name = f.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let args = match f.get("arguments") {
                    Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(json!({})),
                    Some(v) => v.clone(),
                    None => json!({}),
                };
                tcs.push(Dory2ToolCall { name, arguments: args });
            }
        }
        msgs.push(Dory2Message {
            role: m.role.clone(),
            content: extract_text_content(&m.content),
            reasoning_content: m.reasoning_content.clone(),
            tool_calls: tcs,
        });
    }

    let kw = req.chat_template_kwargs.as_ref();
    let enable_thinking = req
        .enable_thinking
        .or_else(|| kw.and_then(|k| k.get("enable_thinking")).and_then(|v| v.as_bool()))
        .unwrap_or(true);
    let medium_effort = req
        .medium_effort
        .or_else(|| kw.and_then(|k| k.get("medium_effort")).and_then(|v| v.as_bool()))
        .unwrap_or(false);
    let truncate_history_thinking = kw
        .and_then(|k| k.get("truncate_history_thinking"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let prompt_str = render_dory2_chat(
        &msgs,
        &req.tools,
        &Dory2ChatOptions {
            enable_thinking,
            medium_effort,
            truncate_history_thinking,
            add_generation_prompt: true,
        },
    );
    let prompt_ids: Vec<u32> = match st.pool.tokenizer.encode(prompt_str.as_str(), false) {
        Ok(enc) => enc.get_ids().to_vec(),
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))).into_response();
        }
    };

    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(4096);
    let num_loops = parse_req_loops(req.num_loops, &req.vllm_xargs);
    let jepa_mode = match req.jepa_mode.as_deref() {
        Some(m) => match JepaMode::parse(m) {
            Ok(jm) => Some(jm),
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
        },
        None => None,
    };
    let sampling = Dory2SamplingParams {
        temperature: req.temperature.unwrap_or(0.6),
        top_p: req.top_p.unwrap_or(0.95),
        top_k: req.top_k.unwrap_or(0),
        min_p: req.min_p.unwrap_or(0.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        seed: req.seed,
        stop_token_ids: vec![DORY2_IM_END_ID],
        loop_halt_tol: req.loop_halt_tol.unwrap_or(0.0).max(0.0),
    };

    let req_id = format!("chatcmpl-dory2-{}", unix_secs());
    let model_name = st.served_model_name.clone();

    if req.stream {
        let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let pool = Arc::clone(&st.pool);
        let req_id_bg = req_id.clone();
        let model_bg = model_name.clone();

        tokio::task::spawn_blocking(move || {
            let mut in_think = enable_thinking;
            let res = pool.generate(
                &prompt_ids,
                max_tokens,
                num_loops,
                &sampling,
                jepa_mode,
                enable_thinking,
                |tok, piece| {
                    if tok == breadgin_engine::dory2::chat::DORY2_THINK_END_ID {
                        in_think = false;
                        return true;
                    }
                    let delta = if in_think {
                        json!({"reasoning_content": piece})
                    } else {
                        json!({"content": piece})
                    };
                    let chunk = json!({
                        "id": req_id_bg,
                        "object": "chat.completion.chunk",
                        "created": unix_secs(),
                        "model": model_bg,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": Value::Null}]
                    });
                    tx.send(Ok(Event::default().data(chunk.to_string()))).is_ok()
                },
            );
            let finish = match &res {
                Ok(r) => r.finish_reason.clone(),
                Err(_) => "stop".to_string(),
            };
            let end_chunk = json!({
                "id": req_id_bg,
                "object": "chat.completion.chunk",
                "created": unix_secs(),
                "model": model_bg,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]
            });
            let _ = tx.send(Ok(Event::default().data(end_chunk.to_string())));
            let _ = tx.send(Ok(Event::default().data("[DONE]")));
        });

        let stream = UnboundedReceiverStream::new(rx);
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let pool = Arc::clone(&st.pool);
    let res = tokio::task::spawn_blocking(move || {
        pool.generate(
            &prompt_ids,
            max_tokens,
            num_loops,
            &sampling,
            jepa_mode,
            enable_thinking,
            |_, _| true,
        )
    })
    .await;

    match res {
        Ok(Ok(out)) => {
            let mut msg = json!({
                "role": "assistant",
                "content": out.content,
            });
            if let Some(r) = out.reasoning {
                msg["reasoning_content"] = json!(r);
            }
            let mut body = json!({
                "id": req_id,
                "object": "chat.completion",
                "created": unix_secs(),
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": msg,
                    "finish_reason": out.finish_reason,
                }],
                "usage": {
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "total_tokens": out.prompt_tokens + out.completion_tokens,
                },
                "num_loops": out.num_loops,
                "elapsed_secs": out.elapsed_secs,
            });
            if let Some(jm) = out.jepa_meta {
                body["jepa"] = json!(jm);
            }
            Json(body).into_response()
        }
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

async fn completions_handler(
    State(st): State<Arc<Dory2ServerState>>,
    Json(req): Json<CompReq>,
) -> Response {
    let prompt_ids: Vec<u32> = if let Some(s) = req.prompt.as_str() {
        match st.pool.tokenizer.encode(s, false) {
            Ok(enc) => enc.get_ids().to_vec(),
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))).into_response(),
        }
    } else if let Some(arr) = req.prompt.as_array() {
        arr.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect()
    } else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "prompt must be string or token id array"}))).into_response();
    };

    let max_tokens = req.max_tokens.unwrap_or(512);
    let num_loops = parse_req_loops(req.num_loops, &req.vllm_xargs);
    let jepa_mode = match req.jepa_mode.as_deref() {
        Some(m) => match JepaMode::parse(m) {
            Ok(jm) => Some(jm),
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
        },
        None => None,
    };
    let sampling = Dory2SamplingParams {
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        top_k: req.top_k.unwrap_or(0),
        min_p: req.min_p.unwrap_or(0.0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        seed: req.seed,
        stop_token_ids: vec![DORY2_IM_END_ID],
        loop_halt_tol: req.loop_halt_tol.unwrap_or(0.0).max(0.0),
    };
    let thinking_started = prompt_ids.contains(&breadgin_engine::dory2::chat::DORY2_THINK_START_ID)
        && !prompt_ids.ends_with(&[breadgin_engine::dory2::chat::DORY2_THINK_END_ID]);

    let pool = Arc::clone(&st.pool);
    let model_name = st.served_model_name.clone();
    let res = tokio::task::spawn_blocking(move || {
        pool.generate(
            &prompt_ids,
            max_tokens,
            num_loops,
            &sampling,
            jepa_mode,
            thinking_started,
            |_, _| true,
        )
    })
    .await;

    match res {
        Ok(Ok(out)) => {
            let mut body = json!({
                "id": format!("cmpl-dory2-{}", unix_secs()),
                "object": "text_completion",
                "created": unix_secs(),
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "text": out.raw_text,
                    "finish_reason": out.finish_reason,
                }],
                "usage": {
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "total_tokens": out.prompt_tokens + out.completion_tokens,
                },
                "num_loops": out.num_loops,
                "elapsed_secs": out.elapsed_secs,
            });
            if let Some(jm) = out.jepa_meta {
                body["jepa"] = json!(jm);
            }
            Json(body).into_response()
        }
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn jepa_extract_handler(
    State(st): State<Arc<Dory2ServerState>>,
    Json(req): Json<JepaExtractReq>,
) -> Response {
    let token_ids: Vec<u32> = if let Some(ids) = req.token_ids {
        ids
    } else if let Some(p) = req.prompt {
        match st.pool.tokenizer.encode(p.as_str(), false) {
            Ok(enc) => enc.get_ids().to_vec(),
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))).into_response(),
        }
    } else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "provide prompt or token_ids"}))).into_response();
    };

    let spans: Vec<(usize, usize)> = if req.spans.is_empty() {
        vec![(0, token_ids.len())]
    } else {
        req.spans.into_iter().map(|[a, b]| (a, b)).collect()
    };

    let pool = Arc::clone(&st.pool);
    let n_toks = token_ids.len();
    let k = req.num_loops;
    let inc_loops = req.include_loops;
    let t0 = std::time::Instant::now();
    let res = tokio::task::spawn_blocking(move || pool.extract_jepa_spans_ex(&token_ids, k, &spans, inc_loops)).await;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    match res {
        Ok(Ok(extracted)) => {
            let z_mid_b64: Vec<String> = extracted.iter().map(|s| s.z_mid_b64.clone()).collect();
            let z_fin_b64: Vec<String> = extracted.iter().map(|s| s.z_fin_b64.clone()).collect();
            let counts: Vec<usize> = extracted.iter().map(|s| s.count).collect();
            Json(json!({
                "dim": st.pool.config.hidden_size,
                "hidden_size": st.pool.config.hidden_size,
                "num_tokens": n_toks,
                "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
                "z_mid_b64": z_mid_b64,
                "z_fin_b64": z_fin_b64,
                "counts": counts,
                "spans": extracted,
            }))
            .into_response()
        }
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn jepa_status_handler(State(st): State<Arc<Dory2ServerState>>) -> impl IntoResponse {
    Json(st.pool.jepa_status())
}

async fn jepa_load_handler(
    State(st): State<Arc<Dory2ServerState>>,
    Json(req): Json<PathReq>,
) -> Response {
    let mode = match req.mode.as_deref() {
        Some(m) => match JepaMode::parse(m) {
            Ok(jm) => Some(jm),
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
        },
        None => None,
    };
    match st.pool.jepa.load_head(Path::new(&req.path), mode) {
        Ok(s) => Json(s).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
    }
}

async fn jepa_unload_handler(State(st): State<Arc<Dory2ServerState>>) -> impl IntoResponse {
    Json(st.pool.jepa.unload_head())
}

async fn jepa_mode_handler(
    State(st): State<Arc<Dory2ServerState>>,
    Json(req): Json<ModeReq>,
) -> Response {
    match JepaMode::parse(&req.mode) {
        Ok(m) => {
            st.pool.jepa.set_default_mode(m);
            Json(st.pool.jepa_status()).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
    }
}

async fn lora_status_handler(State(st): State<Arc<Dory2ServerState>>) -> impl IntoResponse {
    Json(st.pool.lora_status())
}

async fn lora_load_handler(
    State(st): State<Arc<Dory2ServerState>>,
    Json(req): Json<PathReq>,
) -> Response {
    let pool = Arc::clone(&st.pool);
    let path = PathBuf::from(req.path);
    match tokio::task::spawn_blocking(move || pool.load_lora(&path)).await {
        Ok(Ok(s)) => Json(s).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn lora_unload_handler(State(st): State<Arc<Dory2ServerState>>) -> Response {
    let pool = Arc::clone(&st.pool);
    match tokio::task::spawn_blocking(move || pool.unload_lora()).await {
        Ok(Ok(s)) => Json(s).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

/// CLI `breadgin generate` entrypoint for Dory 2.0-4B (Safetensors or BF16 GGUF).
#[allow(clippy::too_many_arguments)]
pub fn run_dory2_generate(
    model_path: &Path,
    lora_dir: Option<&Path>,
    prompt: String,
    chat: bool,
    thinking: bool,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    max_seq_len: usize,
    dory2_loops: usize,
    dory2_kv_mode: &str,
) -> Result<(), String> {
    let kv_mode = RecurrentKvMode::from_str_opt(dory2_kv_mode)?;
    let jepa = Arc::new(JepaRuntime::new(None, JepaMode::Off));
    let pool = Dory2ReplicaPool::load(
        model_path,
        Some("dp1"),
        dory2_loops,
        kv_mode,
        max_seq_len.max(4096),
        512,
        jepa,
    )?;
    if let Some(ld) = lora_dir {
        let st = pool.load_lora(ld)?;
        eprintln!(
            "[dory2] merged LoRA {} ({} targets, bf16_changed={:.2}%)",
            ld.display(),
            st.num_targets,
            st.bf16_changed_pct
        );
    }

    let full_prompt = if chat {
        render_dory2_chat(
            &[Dory2Message {
                role: "user".into(),
                content: prompt,
                reasoning_content: None,
                tool_calls: vec![],
            }],
            &[],
            &Dory2ChatOptions {
                enable_thinking: thinking,
                ..Default::default()
            },
        )
    } else {
        prompt
    };

    let prompt_ids: Vec<u32> = pool
        .tokenizer
        .encode(full_prompt.as_str(), false)
        .map_err(|e| format!("tokenize: {}", e))?
        .get_ids()
        .to_vec();

    let sampling = Dory2SamplingParams {
        temperature,
        top_p,
        ..Default::default()
    };
    let out = pool.generate(
        &prompt_ids,
        max_tokens,
        Some(dory2_loops),
        &sampling,
        None,
        chat && thinking,
        |_, piece| {
            print!("{}", piece);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            true
        },
    )?;
    println!();
    eprintln!(
        "[dory2] {} tok in {:.2}s ({:.1} tok/s) | loops={} | finish={}",
        out.completion_tokens,
        out.elapsed_secs,
        (out.completion_tokens as f64) / out.elapsed_secs.max(1e-6),
        out.num_loops,
        out.finish_reason
    );
    Ok(())
}

/// Live OpenAI-compatible HTTP/SSE server entrypoint for Dory 2.0-4B (`dp4` / `dp2` / `dp1`).
#[allow(clippy::too_many_arguments)]
#[derive(Debug, Deserialize)]
struct TrainRftStepReq {
    samples: Vec<Dory2TrainSample>,
    #[serde(default)]
    lr: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct TrainSaveLoraReq {
    out_dir: String,
    #[serde(default = "default_dory2_base_id")]
    base_model_id: String,
}

fn default_dory2_base_id() -> String {
    "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16".to_string()
}

async fn train_status_handler(State(st): State<Arc<Dory2ServerState>>) -> impl IntoResponse {
    Json(st.pool.train_status())
}

async fn train_init_lora_handler(
    State(st): State<Arc<Dory2ServerState>>,
    Json(cfg): Json<Dory2TrainConfig>,
) -> Response {
    let pool = Arc::clone(&st.pool);
    match tokio::task::spawn_blocking(move || pool.train_init_lora(cfg)).await {
        Ok(Ok(status)) => Json(status).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("{}", e)}))).into_response(),
    }
}

async fn train_rft_step_handler(
    State(st): State<Arc<Dory2ServerState>>,
    Json(req): Json<TrainRftStepReq>,
) -> Response {
    let pool = Arc::clone(&st.pool);
    match tokio::task::spawn_blocking(move || pool.train_rft_step(&req.samples, req.lr)).await {
        Ok(Ok(rep)) => Json(rep).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("{}", e)}))).into_response(),
    }
}

async fn train_save_lora_handler(
    State(st): State<Arc<Dory2ServerState>>,
    Json(req): Json<TrainSaveLoraReq>,
) -> Response {
    let pool = Arc::clone(&st.pool);
    let out_dir = PathBuf::from(&req.out_dir);
    let base_id = req.base_model_id;
    match tokio::task::spawn_blocking(move || pool.train_save_lora(&out_dir, &base_id)).await {
        Ok(Ok(saved)) => Json(json!({"status": "saved", "out_dir": saved})).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("{}", e)}))).into_response(),
    }
}

pub async fn run_dory2_server(
    model_path: &Path,
    lora_dir: Option<&Path>,
    jepa_dir: Option<&Path>,
    jepa_mode_str: &str,
    parallel: &str,
    host: &str,
    port: u16,
    served_model_name: String,
    max_seq_len: usize,
    max_chunk_tokens: usize,
    dory2_loops: usize,
    dory2_kv_mode: &str,
) -> Result<(), String> {
    let kv_mode = RecurrentKvMode::from_str_opt(dory2_kv_mode)?;
    let _ = Dory2Config::load_from_path(model_path)?;

    let jepa_head = match jepa_dir {
        Some(dir) => Some(Arc::new(JepaHead::load(dir)?)),
        None => None,
    };
    let jepa_mode = if jepa_mode_str.eq_ignore_ascii_case("auto") {
        if jepa_head.is_some() {
            JepaMode::SpiralBreaker
        } else {
            JepaMode::Off
        }
    } else {
        JepaMode::parse(jepa_mode_str)?
    };
    let jepa = Arc::new(JepaRuntime::new(jepa_head, jepa_mode));

    let pool = Arc::new(Dory2ReplicaPool::load(
        model_path,
        Some(parallel),
        dory2_loops,
        kv_mode,
        max_seq_len,
        max_chunk_tokens.min(1024),
        jepa,
    )?);

    if let Some(ld) = lora_dir {
        let st = pool.load_lora(ld)?;
        eprintln!(
            "[dory2] loaded LoRA {} across {} replica(s) ({} targets, bf16_changed={:.2}%)",
            ld.display(),
            pool.replica_devs.len(),
            st.num_targets,
            st.bf16_changed_pct
        );
    }

    let model_name = if served_model_name.trim().is_empty() {
        "dory2.0-4b".to_string()
    } else {
        served_model_name
    };

    let dashboard = DashboardHub::start_dory2(
        Arc::clone(&pool),
        model_name.clone(),
        pool.max_seq_len,
        SandboxMode::Off,
    );

    let state = Arc::new(Dory2ServerState {
        pool,
        dashboard,
        served_model_name: model_name.clone(),
    });

    let app = Router::new()
        .route("/", get(|| async { Redirect::temporary("/dashboard") }))
        .route("/dashboard", get(dashboard_handler))
        .route("/api/telemetry", get(telemetry_handler))
        .route("/api/telemetry/reset", post(telemetry_reset_handler))
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/jepa/extract", post(jepa_extract_handler))
        .route("/v1/jepa/status", get(jepa_status_handler))
        .route("/v1/jepa/load", post(jepa_load_handler))
        .route("/v1/jepa/unload", post(jepa_unload_handler))
        .route("/v1/jepa/mode", post(jepa_mode_handler))
        .route("/v1/lora/status", get(lora_status_handler))
        .route("/v1/lora/load", post(lora_load_handler))
        .route("/v1/lora/unload", post(lora_unload_handler))
        .route("/v1/load_lora_adapter", post(lora_load_handler))
        .route("/v1/unload_lora_adapter", post(lora_unload_handler))
        .route("/v1/train/status", get(train_status_handler))
        .route("/v1/train/init_lora", post(train_init_lora_handler))
        .route("/v1/train/rft_step", post(train_rft_step_handler))
        .route("/v1/train/save_lora", post(train_save_lora_handler))
        .with_state(state);

    let addr = format!("{}:{}", host, port);
    eprintln!(
        "[dory2] serving '{}' on http://{} (Dashboard: http://{}/dashboard · OpenAI + /v1/jepa/* + /v1/lora/*)",
        model_name, addr, addr
    );
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| format!("bind {}: {}", addr, e))?;
    axum::serve(listener, app)
        .await
        .map_err(|e| format!("serve error: {}", e))
}
