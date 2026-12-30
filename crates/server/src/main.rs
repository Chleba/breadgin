mod backend_adapter;
mod dashboard;
mod dory2_server;
mod interactive;
mod nemochonk_server;
mod qwen4_server;

use axum::{
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        Html, IntoResponse, Redirect, Response,
    },
    routing::{get, post},
    Json, Router,
};
use backend_adapter::{chat_to_backend_messages, BreadginBackend};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use dashboard::{DashboardHub, DASHBOARD_HTML};
use breadgin_engine::chat::{
    extract_tool_arg_types, format_chat_prompt, format_chat_prompt_full,
    format_chat_prompt_multimodal, normalize_reasoning_effort, parse_tool_calls, split_reasoning,
    ChatMessage, ModelTokenizer, StreamEvent, StreamToolParser, ToolArgTypes,
};
use breadgin_engine::dflash2::DFlash2Cache;
use breadgin_engine::gates::run_all_kernel_gates;
use breadgin_engine::model::{sample_token, BreadginEngine, SamplingParams, SeqCache};
use breadgin_engine::pipeline::PipelineEngine;
use breadgin_profiler::{Phase, Profiler, ProfilerLevel};
use infer_kit::budget::{compute_think_budget, IntelligenceMode};
use infer_kit::deep_think::{run_parallel_synthesis, run_self_verify};
use infer_kit::orchestrator::{extract_prompt_preview, RunGuard};
use infer_kit::sandbox::{detect_sandbox_status, SandboxMode};
use infer_kit::verifier::{
    auto_spec_from_messages, run_execution_verify, CodeLang, CodeVerifySpec, IoTestCase,
};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, Semaphore};
use tokio_stream::wrappers::ReceiverStream;

#[derive(Parser)]
#[command(name = "breadgin", about = "BreadGin — Native Rust + CUDA Inference Engine (GLM-5.3-Flash · Qwen4-35B-A3B · NemoChonk-Nano-95B)")]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
pub(crate) enum Cmd {
    /// Launch interactive terminal setup (hardware check, disk model scan & option selector)
    #[command(visible_aliases = ["ui", "wizard", "launch"])]
    Interactive {
        /// Additional directories to scan for compatible models, drafters, LoRAs, and JEPA heads
        #[arg(long = "search-dir", short = 'd')]
        search_dirs: Vec<PathBuf>,
        /// Print detected hardware and compatible models on disk without opening the interactive UI
        #[arg(long, default_value_t = false)]
        scan_only: bool,
    },
    /// Run Stage 2 CPU reference oracle vs Stage 3 native SM80 CUDA gates + Stage 5 synthetic fixture
    VerifyGates {
        #[arg(long, env = "BREADGIN_MODEL_DIR", default_value = "./models/GLM-5.3-Flash-W4A16-MTP")]
        model_dir: PathBuf,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value = "./evidence/kernel-gates.json")]
        out: PathBuf,
    },
    /// Generate text on 4x CMP 170HX from CLI with optional DFlash2 speculation and profiler export
    Generate {
        #[arg(long, env = "BREADGIN_MODEL_DIR", default_value = "./models/GLM-5.3-Flash-W4A16-MTP")]
        model_dir: PathBuf,
        /// Optional HuggingFace PEFT LoRA adapter directory (NemoChonk BF16 weight-space merge)
        #[arg(long, env = "NEMOCHONK_LORA_DIR")]
        lora_dir: Option<PathBuf>,
        #[arg(long, env = "BREADGIN_DFLASH2_DIR", default_value = "./models/GLM-5.3-Flash-DFlash2")]
        dflash2_dir: PathBuf,
        #[arg(long, default_value_t = false)]
        no_dflash2: bool,
        /// Draft source for greedy decode: dflash2 (default) | mtp (qwen4 native MTP layer 45) | none.
        /// GLM ignores anything but dflash2/none (its DFlash2 path is unchanged).
        #[arg(long, default_value = "dflash2")]
        drafter: String,
        /// MTP draft depth K (1..=3, only with --drafter mtp)
        #[arg(long, default_value_t = 2)]
        mtp_k: usize,
        #[arg(long, default_value_t = false)]
        no_vision: bool,
        /// Optional image path(s) or data URI(s) for multimodal generation (implies --chat)
        #[arg(long = "image")]
        images: Vec<String>,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = false)]
        chat: bool,
        #[arg(long, default_value_t = false)]
        thinking: bool,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 4096)]
        max_seq_len: usize,
        /// Dory 2.0 default recurrent loop count (1..=4)
        #[arg(long, default_value_t = 2)]
        dory2_loops: usize,
        /// Dory 2.0 recurrent KV cache mode: per_loop (default) or last_loop
        #[arg(long, default_value = "per_loop")]
        dory2_kv_mode: String,
        #[arg(long, default_value = "off")]
        profiler: String,
        #[arg(long)]
        report_html: Option<PathBuf>,
        #[arg(long)]
        report_jsonl: Option<PathBuf>,
    },
    /// Run matched benchmark: Spec-Off (Off vs Counters) + DFlash2 K=7 lossless parity & tok/s (prose + code)
    Bench {
        #[arg(long, env = "BREADGIN_MODEL_DIR", default_value = "./models/GLM-5.3-Flash-W4A16-MTP")]
        model_dir: PathBuf,
        #[arg(long, env = "BREADGIN_DFLASH2_DIR", default_value = "./models/GLM-5.3-Flash-DFlash2")]
        dflash2_dir: PathBuf,
        #[arg(long, default_value_t = false)]
        no_dflash2: bool,
        #[arg(long, default_value_t = 128)]
        decode_tokens: usize,
        #[arg(long, default_value_t = 4096)]
        max_seq_len: usize,
        /// Dory 2.0 default recurrent loop count (1..=4)
        #[arg(long, default_value_t = 2)]
        dory2_loops: usize,
        /// Dory 2.0 recurrent KV cache mode: per_loop (default) or last_loop
        #[arg(long, default_value = "per_loop")]
        dory2_kv_mode: String,
        #[arg(long, default_value = "./evidence/bench-report.json")]
        out: PathBuf,
        #[arg(long, default_value = "./evidence/profiler-dashboard.html")]
        html_out: PathBuf,
        #[arg(long, default_value = "./evidence/profiler-trace.jsonl")]
        jsonl_out: PathBuf,
    },
    /// Start OpenAI-compatible HTTP server on 4x CMP 170HX (with optional DFlash2 acceleration)
    Serve {
        #[arg(long, env = "BREADGIN_MODEL_DIR", default_value = "./models/GLM-5.3-Flash-W4A16-MTP")]
        model_dir: PathBuf,
        /// Optional HuggingFace PEFT LoRA adapter directory (NemoChonk BF16 weight-space merge)
        #[arg(long, env = "NEMOCHONK_LORA_DIR")]
        lora_dir: Option<PathBuf>,
        #[arg(long, env = "BREADGIN_DFLASH2_DIR", default_value = "./models/GLM-5.3-Flash-DFlash2")]
        dflash2_dir: PathBuf,
        #[arg(long, default_value_t = false)]
        no_dflash2: bool,
        /// Draft source for greedy decode: dflash2 (default) | mtp (qwen4 native MTP layer 45) | none
        #[arg(long, default_value = "dflash2")]
        drafter: String,
        /// MTP draft depth K (1..=3, only with --drafter mtp)
        #[arg(long, default_value_t = 2)]
        mtp_k: usize,
        /// Disable loading the 1.05 GiB BF16 vision encoder on GPU 0 (text-only mode)
        #[arg(long, default_value_t = false)]
        no_vision: bool,
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        /// Advertised model id (default: derived from the loaded family — "glm-5.3-flash" for GLM, "qwen4-35b-a3b" for qwen4, "nemochonk-nano-95b" for NemoChonk)
        #[arg(long, default_value = "")]
        served_model_name: String,
        /// Maximum context length per slot (0 = auto-size to fill VRAM via --gpu-memory-utilization, up to 1M+)
        #[arg(long, default_value_t = 0)]
        max_seq_len: usize,
        /// Target fraction of total GPU HBM to allocate for weights + KV cache (e.g. 0.90)
        #[arg(long, default_value_t = 0.90)]
        gpu_memory_utilization: f64,
        /// Maximum simultaneous in-flight sequences across the 4-GPU pipeline
        #[arg(long, default_value_t = 4)]
        max_num_seqs: usize,
        /// Prefill micro-batch chunk size (2048 maximizes Marlin32 MoE + Chunkwise TC KDA across all 4 GPUs!)
        #[arg(long, default_value_t = 2048)]
        max_chunk_tokens: usize,
        #[arg(long, default_value = "off")]
        profiler: String,
        /// Sandbox isolation policy for `-verify` / `/v1/code/verify`: auto (Landlock+Seccomp+rlimit), strict, or off
        #[arg(long, env = "BREADGIN_SANDBOX", default_value = "auto")]
        sandbox: String,
        /// Multi-GPU parallelism topology: auto (2xPP2 on NemoChonk, 4xDP1 on Qwen4), pp4, dp2-pp2, dp4, dp2, or dp1
        #[arg(long, env = "NEMOCHONK_PARALLEL", default_value = "auto")]
        parallel: String,
        /// Qwen4 PLE n-gram table placement: auto (HBM2e VRAM on >=48 GiB GPUs, shared pinned Host RAM otherwise), vram, or host
        #[arg(long, env = "BREADGIN_PLE_PLACEMENT", default_value = "auto")]
        ple_placement: String,
        /// Optional native Latent JEPA head directory (contains jepa_head.safetensors + jepa_config.json)
        #[arg(long, env = "NEMOCHONK_JEPA_DIR")]
        jepa_dir: Option<PathBuf>,
        /// Native Latent JEPA mode: auto (spiral_breaker if head loaded, else off), off, monitor, spiral_breaker, guarded_bo2
        #[arg(long, env = "NEMOCHONK_JEPA_MODE", default_value = "auto")]
        jepa_mode: String,
        /// Anonymous latent JEPA replay ring buffer path (default <model_dir>/jepa_replay_ring.bin when --jepa-dir is set)
        #[arg(long, env = "NEMOCHONK_JEPA_REPLAY_PATH")]
        jepa_replay_path: Option<PathBuf>,
        /// Enable online JEPA replay logging at startup (privacy-preserving latent ring buffer, zero raw text)
        #[arg(long, env = "NEMOCHONK_JEPA_ONLINE_LOG", default_value_t = false)]
        jepa_online_log: bool,
        /// Permanent verified offline anchor pack dir for shadow online updates
        #[arg(long, env = "NEMOCHONK_JEPA_ANCHOR")]
        jepa_anchor: Option<PathBuf>,
        /// Dory 2.0 default recurrent loop count (1..=4)
        #[arg(long, env = "BREADGIN_DORY2_LOOPS", default_value_t = 2)]
        dory2_loops: usize,
        /// Dory 2.0 recurrent KV cache mode: per_loop (default) or last_loop
        #[arg(long, env = "BREADGIN_DORY2_KV_MODE", default_value = "per_loop")]
        dory2_kv_mode: String,
    },
}

fn resolve_dflash2_dir(model_dir: &std::path::Path, dflash2_dir: &std::path::Path, no_dflash2: bool) -> Option<PathBuf> {
    if no_dflash2 {
        return None;
    }
    if dflash2_dir.join("model.safetensors").is_file() {
        return Some(dflash2_dir.to_path_buf());
    }
    if let Some(parent) = model_dir.parent() {
        let sibling = parent.join("GLM-5.3-Flash-DFlash2");
        if sibling.join("model.safetensors").is_file() {
            return Some(sibling);
        }
    }
    None
}

/// Load the engine on whatever topology is visible: exactly 1 CUDA device -> single-GPU path,
/// exactly 4 -> the classic 4-GPU pipeline. Anything else is a clear error.
fn load_engine_auto(
    model_dir: &std::path::Path,
    df_opt: Option<&std::path::Path>,
    enable_vision: bool,
    max_chunk_tokens: usize,
    max_seq_len: usize,
) -> Result<breadgin_engine::model::BreadginEngine, String> {
    let n_dev = breadgin_kernels::device_count()?;
    match n_dev {
        1 => BreadginEngine::load_1gpu_with_options(model_dir, df_opt, enable_vision, max_chunk_tokens, max_seq_len),
        4 => BreadginEngine::load_4gpu_with_options(model_dir, df_opt, enable_vision, max_chunk_tokens, max_seq_len),
        n => Err(format!(
            "expected 1 or 4 CUDA devices, found {} (supported topologies: single-GPU, 4-GPU pipeline)",
            n
        )),
    }
}

/// Draft source selection for greedy speculative decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Drafter {
    Dflash2,
    Mtp,
    None,
}

fn parse_drafter(s: &str) -> Result<Drafter, String> {
    match s {
        "dflash2" => Ok(Drafter::Dflash2),
        "mtp" => Ok(Drafter::Mtp),
        "none" => Ok(Drafter::None),
        other => Err(format!(
            "invalid --drafter '{}' (want mtp|dflash2|none)",
            other
        )),
    }
}

fn unix_ts() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() { return 0.0; }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Clone)]
struct ServerState {
    pipeline: Arc<PipelineEngine>,
    tokenizer: Arc<ModelTokenizer>,
    profiler: Arc<Mutex<Profiler>>,
    dashboard: Arc<DashboardHub>,
    admission: Arc<Semaphore>,
    served_model_name: String,
    max_seq_len: usize,
    sandbox_mode: SandboxMode,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionReq {
    #[serde(default)] model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)] tools: Option<Vec<serde_json::Value>>,
    #[serde(default)] tool_choice: Option<serde_json::Value>,
    #[serde(default, rename = "parallel_tool_calls")] _parallel_tool_calls: Option<bool>,
    #[serde(default = "default_max_tokens")] max_tokens: usize,
    #[serde(default)] max_completion_tokens: Option<usize>,
    #[serde(default = "default_temp")] temperature: f32,
    #[serde(default = "default_top_p")] top_p: f32,
    #[serde(default)] min_p: Option<f32>,
    #[serde(default)] top_k: Option<usize>,
    #[serde(default)] repetition_penalty: Option<f32>,
    #[serde(default)] seed: Option<u64>,
    #[serde(default)] stop: Option<serde_json::Value>,
    #[serde(default)] n: Option<usize>,
    #[serde(default)] deep_mode: Option<String>,
    #[serde(default)] think_budget: Option<usize>,
    #[serde(default)] verify_tests: Option<Vec<IoTestCase>>,
    #[serde(default)] verify_test_code: Option<String>,
    #[serde(default)] verify_max_rounds: Option<usize>,
    #[serde(default)] stream: bool,
    #[serde(default, rename = "stream_options")] _stream_options: Option<serde_json::Value>,
    #[serde(default)] reasoning_effort: Option<String>,
    #[serde(default)] reasoning: Option<serde_json::Value>,
    #[serde(default)] chat_template_kwargs: Option<serde_json::Value>,
    #[serde(default)] thinking: Option<serde_json::Value>,
    #[serde(default = "default_true")] enable_thinking: bool,
    #[serde(default)] mtp: Option<serde_json::Value>,
}

fn parse_stop_sequences(stop: &Option<serde_json::Value>) -> Vec<String> {
    match stop {
        Some(serde_json::Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect(),
        _ => Vec::new(),
    }
}

fn trim_stop_seq(text: &str, stops: &[String]) -> (String, bool) {
    let mut earliest: Option<usize> = None;
    for s in stops {
        if let Some(pos) = text.find(s.as_str()) {
            earliest = Some(match earliest {
                Some(cur) => cur.min(pos),
                None => pos,
            });
        }
    }
    if let Some(pos) = earliest {
        (text[..pos].to_string(), true)
    } else {
        (text.to_string(), false)
    }
}

#[derive(Debug, Deserialize)]
struct CompletionReq {
    #[serde(default)] model: Option<String>,
    prompt: String,
    #[serde(default = "default_max_tokens")] max_tokens: usize,
    #[serde(default = "default_temp")] temperature: f32,
    #[serde(default = "default_top_p")] top_p: f32,
    #[serde(default)] stream: bool,
    #[serde(default)] mtp: Option<serde_json::Value>,
}

fn default_max_tokens() -> usize { 16384 }
fn default_temp() -> f32 { 0.0 }
fn default_top_p() -> f32 { 0.95 }
fn default_true() -> bool { true }

#[derive(Serialize)]
struct ErrorResp { error: ErrorBody }
#[derive(Serialize)]
struct ErrorBody { message: String, #[serde(rename = "type")] err_type: String }

fn err_response(code: StatusCode, msg: impl Into<String>) -> Response {
    (code, Json(ErrorResp { error: ErrorBody { message: msg.into(), err_type: "invalid_request_error".to_string() } })).into_response()
}

async fn health_handler(State(st): State<ServerState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "engine": "breadgin-native-rust-cuda",
        "sandbox": detect_sandbox_status(st.sandbox_mode)
    }))
}

async fn models_handler(State(st): State<ServerState>) -> Json<serde_json::Value> {
    let ts = unix_ts();
    let is_qwen4 = st.pipeline.family_id == "qwen4" && st.tokenizer.is_qwen4();
    let vision = st.pipeline.vision_cfg.is_some();
    let tools = !is_qwen4;
    let max_output_tokens = st.max_seq_len.min(32_768);
    let reasoning_efforts = if is_qwen4 {
        serde_json::json!(["none", "low", "high", "xhigh"])
    } else {
        serde_json::json!(["none", "low", "medium", "high", "max"])
    };
    let make_entry = |id: String, mode: &str, desc: &str| {
        serde_json::json!({
            "id": id,
            "object": "model",
            "created": ts,
            "owned_by": "breadgin",
            "intelligence_mode": mode,
            "description": desc,
            "max_model_len": st.max_seq_len,
            "max_num_seqs": st.pipeline.num_slots,
            "total_kv_tokens": st.pipeline.total_kv_tokens,
            "dflash2_enabled": st.pipeline.has_dflash2,
            "reasoning": true,
            "reasoning_efforts": reasoning_efforts,
            "vision_enabled": vision,
            "tool_calling_enabled": tools,
            "prefix_caching_enabled": true,
            "capabilities": {
                "context_window": st.max_seq_len,
                "max_output_tokens": max_output_tokens,
                "reasoning": true,
                "reasoning_efforts": reasoning_efforts,
                "thinking_format": "openai",
                "vision": vision,
                "tools": tools,
            }
        })
    };
    if is_qwen4 {
        return Json(serde_json::json!({
            "object": "list",
            "data": [
                make_entry(
                    st.served_model_name.clone(),
                    "standard",
                    "Qwen4-35B-A3B native SM120/SM80 server with graded reasoning effort"
                )
            ]
        }));
    }
    Json(serde_json::json!({
        "object": "list",
        "data": [
            make_entry(
                st.served_model_name.clone(),
                "standard",
                "Fast single-pass GLM-5.3-Flash with lossless DFlash2 K=7"
            ),
            make_entry(
                format!("{}-think", st.served_model_name),
                "self-verify",
                "2-pass Self-Verify & Refine (reuses Live KV cache for edge-case auditing)"
            ),
            make_entry(
                format!("{}-pro", st.served_model_name),
                "parallel-synthesis",
                "Parallel 2-path Differential Synthesis + Live-KV Cross-Examining Judge (zero-prefill KV clone, high thinking budget)"
            ),
            make_entry(
                format!("{}-verify", st.served_model_name),
                "execution-verify",
                "Execution-in-the-Loop Verifier: Parallel 2-path generate -> sandboxed Python/Rust test execution -> Live-KV self-debug repair"
            )
        ]
    }))
}

async fn dashboard_handler() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

async fn root_redirect_handler() -> Redirect {
    Redirect::temporary("/dashboard")
}

async fn telemetry_handler(State(st): State<ServerState>) -> Json<serde_json::Value> {
    let snap = st.dashboard.snapshot();
    Json(serde_json::to_value(snap).unwrap_or_default())
}

async fn telemetry_reset_handler(State(st): State<ServerState>) -> Response {
    match st.dashboard.reset() {
        Ok(()) => Json(serde_json::json!({ "status": "ok" })).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn profiler_summary_handler(State(st): State<ServerState>) -> Json<serde_json::Value> {
    let prof = st.profiler.lock().unwrap();
    Json(serde_json::to_value(prof.summarize()).unwrap_or_default())
}

async fn profiler_dashboard_handler(State(st): State<ServerState>) -> Result<Html<String>, Response> {
    let tmp = PathBuf::from("/tmp/breadgin_live_dashboard.html");
    {
        let prof = st.profiler.lock().unwrap();
        prof.export_html_dashboard(&tmp).map_err(|e| err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    }
    let html = fs::read_to_string(&tmp).map_err(|e| err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Html(html))
}

/// Unified generation helper: uses DFlash2 K=7 lossless speculation when greedy & DFlash2 is loaded,
/// GPU-argmax fast path when greedy without DFlash2, or full sampling when temperature > 0.
fn generate_tokens_sync<F>(
    engine: &BreadginEngine,
    tok: &ModelTokenizer,
    cache: &mut SeqCache,
    mut df_cache: Option<&mut DFlash2Cache>,
    mtp_k: Option<usize>,
    prof: &mut Profiler,
    prompt_ids: &[i32],
    max_new: usize,
    temperature: f32,
    top_p: f32,
    mut on_new_tokens: F,
) -> Result<(Vec<i32>, &'static str, f64, usize, usize), String>
where
    F: FnMut(&[i32]) -> bool,
{
    cache.reset()?;
    let use_dflash = temperature <= 1e-5 && engine.dflash2.is_some() && df_cache.is_some();
    let use_mtp = temperature <= 1e-5 && engine.mtp.is_some() && mtp_k.is_some();
    if let Some(ref mut dfc) = df_cache {
        dfc.reset();
    }

    let t_pre = Instant::now();
    let mut gen_ids = Vec::with_capacity(max_new);
    let mut finish_reason = "length";
    let mut spec_steps = 0usize;
    let mut total_accepted_drafts = 0usize;

    if use_mtp {
        // qwen4 native MTP drafter (alternative to DFlash2): stash the
        // prefill's final pre-mixer stream, draft K tokens recursively with
        // the MTP layer, verify with the SAME target machinery (deferred
        // commit, bonus from row-m argmax). Lossless: acceptance is decided
        // by the target's argmax only.
        let k_draft = mtp_k.unwrap().max(1);
        let mtp = engine.mtp.as_ref().unwrap();
        let mut mtp_slot = mtp.new_slot(&engine.config.text_config)?;
        let first_tok = engine.forward_tokens_greedy(prompt_ids, cache, None, 0, Phase::Prefill, Some(prof))?;
        engine.mtp_begin_spec(&mut mtp_slot, prompt_ids)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        if tok.is_eos(first_tok) {
            return Ok((gen_ids, "stop", prefill_ms, 0, 0));
        }
        gen_ids.push(first_tok);
        if !on_new_tokens(&[first_tok]) {
            return Ok((gen_ids, "stop", prefill_ms, 0, 0));
        }

        let mut anchor = first_tok;
        let spec_dbg = std::env::var("BREADGIN_SPEC_DEBUG").is_ok();
        while gen_ids.len() < max_new {
            spec_steps += 1;
            let (emitted, acc) = engine.step_mtp_greedy(anchor, cache, &mut mtp_slot, k_draft, spec_steps as u64, Some(prof))?;
            total_accepted_drafts += acc;
            if spec_dbg { eprintln!("[specdbg] gen_idx={} emitted={:?} acc={}", gen_ids.len(), emitted, acc); }

            let mut chunk_emit = Vec::new();
            let mut hit_stop = false;
            for &t in &emitted {
                if tok.is_eos(t) {
                    finish_reason = "stop";
                    hit_stop = true;
                    break;
                }
                gen_ids.push(t);
                chunk_emit.push(t);
                if gen_ids.len() >= max_new {
                    hit_stop = true;
                    break;
                }
            }
            if !chunk_emit.is_empty() && !on_new_tokens(&chunk_emit) {
                break;
            }
            if hit_stop {
                break;
            }
            anchor = *emitted.last().unwrap();
        }
        Ok((gen_ids, finish_reason, prefill_ms, spec_steps, total_accepted_drafts))
    } else if use_dflash {
        let dfc = df_cache.unwrap();
        let first_tok = engine.forward_tokens_greedy(prompt_ids, cache, Some(dfc), 0, Phase::Prefill, Some(prof))?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        if tok.is_eos(first_tok) {
            return Ok((gen_ids, "stop", prefill_ms, 0, 0));
        }
        gen_ids.push(first_tok);
        if !on_new_tokens(&[first_tok]) {
            return Ok((gen_ids, "stop", prefill_ms, 0, 0));
        }

        let mut anchor = first_tok;
        let spec_dbg = std::env::var("BREADGIN_SPEC_DEBUG").is_ok();
        while gen_ids.len() < max_new {
            spec_steps += 1;
            let (emitted, acc) = engine.step_dflash2_greedy(anchor, cache, dfc, spec_steps as u64, Some(prof))?;
            total_accepted_drafts += acc;
            if spec_dbg { eprintln!("[specdbg] gen_idx={} emitted={:?} acc={}", gen_ids.len(), emitted, acc); }

            let mut chunk_emit = Vec::new();
            let mut hit_stop = false;
            for &t in &emitted {
                if tok.is_eos(t) {
                    finish_reason = "stop";
                    hit_stop = true;
                    break;
                }
                gen_ids.push(t);
                chunk_emit.push(t);
                if gen_ids.len() >= max_new {
                    hit_stop = true;
                    break;
                }
            }
            if !chunk_emit.is_empty() && !on_new_tokens(&chunk_emit) {
                break;
            }
            if hit_stop {
                break;
            }
            anchor = *emitted.last().unwrap();
        }
        Ok((gen_ids, finish_reason, prefill_ms, spec_steps, total_accepted_drafts))
    } else if temperature <= 1e-5 {
        // Greedy fast path (GPU argmax, zero 619 KiB D2H logits copy)
        let mut next_tok = engine.forward_tokens_greedy(prompt_ids, cache, None, 0, Phase::Prefill, Some(prof))?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        for step in 0..max_new {
            if tok.is_eos(next_tok) {
                finish_reason = "stop";
                break;
            }
            gen_ids.push(next_tok);
            if std::env::var("BREADGIN_SPEC_DEBUG").is_ok() { eprintln!("[specdbg] gen_idx={} tok={}", gen_ids.len() - 1, next_tok); }
            if !on_new_tokens(&[next_tok]) {
                break;
            }
            if step + 1 < max_new {
                let t_fwd = std::time::Instant::now();
                // Sync-free doorbell decode (qwen4 DP1): no per-step stream
                // sync, no per-step D2H — the argmax token + EOS flag come
                // from mapped pinned host memory. GLM keeps the legacy path.
                let (t, _eos) = engine.decode_step_doorbell(next_tok, cache, (step + 1) as u64, Some(prof))?;
                next_tok = t;
                if std::env::var("BREADGIN_SPEC_PROFILE").is_ok() {
                    eprintln!(
                        "[specprof] plain step={} fwd_ms={:.2}",
                        step,
                        t_fwd.elapsed().as_secs_f64() * 1e3
                    );
                }
            }
        }
        Ok((gen_ids, finish_reason, prefill_ms, 0, 0))
    } else {
        // Sampling path
        let mut logits = engine.forward_tokens(prompt_ids, cache, 0, Phase::Prefill, Some(prof))?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        for step in 0..max_new {
            let next_tok = sample_token(&logits, temperature, top_p);
            if tok.is_eos(next_tok) {
                finish_reason = "stop";
                break;
            }
            gen_ids.push(next_tok);
            if !on_new_tokens(&[next_tok]) {
                break;
            }
            if step + 1 < max_new {
                logits = engine.forward_tokens(&[next_tok], cache, (step + 1) as u64, Phase::Decode, Some(prof))?;
            }
        }
        Ok((gen_ids, finish_reason, prefill_ms, 0, 0))
    }
}

async fn chat_completions_handler(State(st): State<ServerState>, Json(req): Json<ChatCompletionReq>) -> Response {
    if req.mtp.is_some() {
        return err_response(StatusCode::BAD_REQUEST, "MTP layer 45 is not enabled; use native DFlash2 acceleration");
    }
    let has_tools = req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false)
        && req.tool_choice.as_ref().and_then(|v| v.as_str()) != Some("none");
    let arg_types = extract_tool_arg_types(req.tools.as_deref());

    // Resolve reasoning_effort from top-level `reasoning_effort`, nested `reasoning.effort`, or `chat_template_kwargs.reasoning_effort`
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

    // Resolve enable_thinking from `enable_thinking`, `chat_template_kwargs.enable_thinking`, `reasoning.enabled`, `thinking.type`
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
    let (norm_effort, effective_thinking) = normalize_reasoning_effort(raw_effort.as_deref(), req_thinking);

    let is_qwen4 = st.pipeline.family_id == "qwen4" && st.tokenizer.is_qwen4();
    if is_qwen4 {
        if req.deep_mode.is_some() {
            return err_response(
                StatusCode::BAD_REQUEST,
                "deep intelligence modes are GLM-only; qwen4 supports standard chat completions",
            );
        }
        if has_tools {
            return err_response(
                StatusCode::BAD_REQUEST,
                "tools are not yet supported for qwen4 models",
            );
        }
    }
    // qwen4 reasoning effort: enable_thinking=false -> "off" (empty think block
    // prefilled, direct answer); otherwise the request effort or default "high"
    // (generation prompt ends with an open think block).
    let qwen4_effort: Option<&'static str> = if is_qwen4 {
        Some(if !req_thinking {
            "off"
        } else {
            match raw_effort.as_deref() {
                Some("off") | Some("none") | Some("disabled") => "off",
                Some("low") => "low",
                Some("xhigh") => "xhigh",
                _ => "high",
            }
        })
    } else {
        None
    };
    let (prompt_ids, prepared_images, qwen4_started_think) = if is_qwen4 {
        let (ids, _rendered) = match st.tokenizer.encode_chat_qwen4(&req.messages, qwen4_effort, true)
        {
            Ok(v) => v,
            Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
        };
        (ids, Vec::new(), qwen4_effort != Some("off"))
    } else {
        let (prompt_str, prepared_images) = match format_chat_prompt_full(
            &req.messages,
            req.tools.as_deref(),
            req.tool_choice.as_ref(),
            raw_effort.as_deref(),
            effective_thinking,
            st.pipeline.vision_cfg.as_ref(),
        ) {
            Ok(p) => p,
            Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
        };
        let prompt_ids = match st.tokenizer.encode(&prompt_str) {
            Ok(ids) => ids,
            Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
        (prompt_ids, prepared_images, effective_thinking)
    };
    let max_new = req.max_completion_tokens.unwrap_or(req.max_tokens).max(1);
    if prompt_ids.len() + max_new + 16 > st.max_seq_len {
        return err_response(StatusCode::BAD_REQUEST, format!("prompt ({}) + max_tokens ({}) exceeds reserved max_seq_len {}", prompt_ids.len(), max_new, st.max_seq_len));
    }
    let permit = match st.admission.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => return err_response(StatusCode::SERVICE_UNAVAILABLE, "server shutting down"),
    };
    let model_name = req.model.clone().unwrap_or_else(|| st.served_model_name.clone());
    let mode = req
        .deep_mode
        .as_deref()
        .map(|s| IntelligenceMode::from_model_name(Some(s)))
        .filter(|&m| m != IntelligenceMode::Standard)
        .unwrap_or_else(|| IntelligenceMode::from_model_name(Some(&model_name)));
    let stops = parse_stop_sequences(&req.stop);
    let n_choices = req.n.unwrap_or(1).clamp(1, st.pipeline.num_slots.max(1).min(4));
    let req_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let created = unix_ts();
    let (temp, top_p, started_think) = (
        req.temperature,
        req.top_p,
        if is_qwen4 { qwen4_started_think } else { effective_thinking },
    );
    // Adaptive Thinking-Budget Controller:
    // - Allows deep uninterrupted reasoning (up to 12K-20K tok on High/Max for coding & math)
    //   while ALWAYS reserving output tokens for code / hefty file-writing tool calls
    //   and keeping spiral-loop detection armed even when `think_budget: 0`.
    let auto_think_budget = if effective_thinking {
        compute_think_budget(
            max_new,
            raw_effort.as_deref(),
            norm_effort,
            has_tools,
            req.think_budget,
        )
    } else {
        None
    };
    let sampling = SamplingParams {
        temperature: temp,
        top_p,
        min_p: req.min_p.unwrap_or(if temp > 1e-5 { 0.05 } else { 0.0 }),
        top_k: req.top_k.unwrap_or(0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        seed: req.seed,
        think_budget: auto_think_budget,
    };
    let want_dflash = sampling.is_greedy() && (sampling.repetition_penalty - 1.0).abs() <= 1e-4;

    let build_choice_json = |index: usize,
                             raw_text: &str,
                             finish_reason: &'static str,
                             started_think_flag: bool,
                             reason_prefix: &str,
                             has_tools_flag: bool,
                             arg_types_ref: &breadgin_engine::chat::ToolArgTypes,
                             stops_ref: &[String]|
     -> serde_json::Value {
        let (trimmed_raw, hit_stop) = if !stops_ref.is_empty() {
            trim_stop_seq(raw_text, stops_ref)
        } else {
            (raw_text.to_string(), false)
        };
        let base_finish = if hit_stop { "stop" } else { finish_reason };
        let (mut reasoning, visible) = split_reasoning(&trimmed_raw, started_think_flag);
        if !reason_prefix.is_empty() {
            reasoning = Some(match reasoning {
                Some(r) => format!("{}{}", reason_prefix, r),
                None => reason_prefix.to_string(),
            });
        }
        let (msg_json, eff_finish) = if has_tools_flag {
            let (clean_content, tool_calls) = parse_tool_calls(&visible, arg_types_ref);
            if !tool_calls.is_empty() {
                let tc_json: Vec<serde_json::Value> =
                    tool_calls.iter().map(|c| c.to_openai_json()).collect();
                let content_val = if clean_content.is_empty() {
                    serde_json::Value::Null
                } else {
                    serde_json::Value::String(clean_content)
                };
                (
                    serde_json::json!({
                        "role": "assistant",
                        "content": content_val,
                        "reasoning_content": reasoning,
                        "tool_calls": tc_json
                    }),
                    "tool_calls",
                )
            } else {
                (
                    serde_json::json!({
                        "role": "assistant",
                        "content": visible,
                        "reasoning_content": reasoning
                    }),
                    base_finish,
                )
            }
        } else {
            (
                serde_json::json!({
                    "role": "assistant",
                    "content": visible,
                    "reasoning_content": reasoning
                }),
                base_finish,
            )
        };
        serde_json::json!({
            "index": index,
            "message": msg_json,
            "finish_reason": eff_finish
        })
    };

    if !req.stream {
        let st_bg = st.clone();
        let prompt_len = prompt_ids.len();
        let messages_bg = req.messages;
        let tools_bg = req.tools;
        let tool_choice_bg = req.tool_choice;
        let stops_bg = stops.clone();
        let arg_types_bg = arg_types.clone();
        let raw_effort_bg = raw_effort.clone();
        let think_override_bg = req.think_budget;
        let verify_tests_bg = req.verify_tests;
        let verify_test_code_bg = req.verify_test_code;
        let verify_max_rounds_bg = req.verify_max_rounds;

        if mode != IntelligenceMode::Standard {
            let model_bg = model_name.clone();
            let sandbox_mode_bg = st_bg.sandbox_mode;
            let res = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let orch = Some(st_bg.dashboard.orchestrator());
                let backend_msgs = chat_to_backend_messages(&messages_bg);
                let backend = BreadginBackend {
                    pipeline: &st_bg.pipeline,
                    tokenizer: &st_bg.tokenizer,
                    tools: tools_bg.as_deref(),
                    tool_choice: tool_choice_bg.as_ref(),
                    arg_types: &arg_types_bg,
                };
                match mode {
                    IntelligenceMode::SelfVerify => run_self_verify(
                        &backend,
                        &backend_msgs,
                        raw_effort_bg.as_deref(),
                        think_override_bg,
                        has_tools,
                        max_new,
                        &model_bg,
                        orch,
                        |_| true,
                        |_| true,
                    )
                    .map(|dr| (dr, None)),
                    IntelligenceMode::ParallelSynthesis => run_parallel_synthesis(
                        &backend,
                        &backend_msgs,
                        raw_effort_bg.as_deref(),
                        think_override_bg,
                        has_tools,
                        max_new,
                        &model_bg,
                        orch,
                        |_| true,
                        |_| true,
                    )
                    .map(|dr| (dr, None)),
                    IntelligenceMode::ExecutionVerify => {
                        if has_tools || sandbox_mode_bg == SandboxMode::Off {
                            run_parallel_synthesis(
                                &backend,
                                &backend_msgs,
                                raw_effort_bg.as_deref(),
                                think_override_bg,
                                has_tools,
                                max_new,
                                &model_bg,
                                orch,
                                |_| true,
                                |_| true,
                            )
                            .map(|dr| (dr, None))
                        } else {
                            let mut spec = auto_spec_from_messages(&backend_msgs, sandbox_mode_bg);
                            if let Some(tcs) = verify_tests_bg {
                                spec.io_cases = tcs;
                            }
                            if let Some(tc) = verify_test_code_bg {
                                spec.test_code = Some(tc);
                            }
                            if let Some(mr) = verify_max_rounds_bg {
                                spec.max_rounds = mr.clamp(1, 5);
                            }
                            run_execution_verify(
                                &backend,
                                &backend_msgs,
                                &spec,
                                raw_effort_bg.as_deref(),
                                think_override_bg,
                                max_new,
                                &model_bg,
                                orch,
                                |_| true,
                            )
                            .map(|vr| {
                                let vmeta = serde_json::json!({
                                    "passed": vr.eval.all_passed,
                                    "passed_tests": vr.eval.passed_tests,
                                    "total_tests": vr.eval.total_tests,
                                    "rounds_used": vr.rounds_used,
                                    "language": vr.eval.lang.label(),
                                    "summary": vr.eval.summary,
                                });
                                (vr.deep, Some(vmeta))
                            })
                        }
                    }
                    IntelligenceMode::Standard => unreachable!(),
                }
            })
            .await;

            return match res {
                Ok(Ok((dr, vmeta))) => {
                    let choice = build_choice_json(
                        0,
                        &dr.raw_text,
                        dr.finish_reason,
                        dr.started_think,
                        &dr.meta_reasoning_prefix,
                        has_tools,
                        &arg_types,
                        &stops,
                    );
                    let mut body = serde_json::json!({
                        "id": req_id, "object": "chat.completion", "created": created, "model": model_name,
                        "intelligence_mode": mode.label(),
                        "choices": [choice],
                        "usage": {
                            "prompt_tokens": prompt_len,
                            "completion_tokens": dr.completion_tokens,
                            "total_tokens": prompt_len + dr.completion_tokens,
                            "prompt_tokens_details": { "cached_tokens": dr.cached_tokens }
                        }
                    });
                    if let Some(vm) = vmeta {
                        body["verification"] = vm;
                    }
                    Json(body).into_response()
                }
                Ok(Err(e)) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
                Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
            };
        }

        // Standard mode (supports both n == 1 and parallel n > 1 via <0.5ms KV clone!)
        let model_bg = model_name.clone();
        let effort_label = if effective_thinking { norm_effort } else { "No-Think" }.to_string();
        let prompt_preview = extract_prompt_preview(&chat_to_backend_messages(&messages_bg));
        let res = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let orch = Some(st_bg.dashboard.orchestrator());
            if n_choices <= 1 {
                let guard = RunGuard::from_opt(
                    orch,
                    &model_bg,
                    "standard",
                    "STANDARD",
                    has_tools,
                    &effort_label,
                    sampling.think_budget,
                    prompt_ids.len(),
                    prompt_preview,
                    "Single-pass prefill + decode...",
                    vec![("decode", "Single-Pass Solve")],
                );
                let mut lease = st_bg.pipeline.acquire_slot_for_prompt(&prompt_ids, want_dflash);
                let sid = lease.meta.slot_id;
                let samp_desc = if want_dflash && st_bg.pipeline.has_dflash2 {
                    "T=0.0 · DFlash2 K=7".to_string()
                } else {
                    format!("T={:.2} · top_p={:.2}", sampling.temperature, sampling.top_p)
                };
                guard.set_phase(format!("Single-pass generation on Slot {} ({})...", sid, samp_desc));
                guard.update_stage("decode", "active", format!("Slot {} · {}", sid, samp_desc), None);
                let ctr = guard.start_path("main", "Primary · Single-Pass", "primary", Some(sid), samp_desc, sampling.think_budget);
                let t0 = Instant::now();
                let mut acc_ids: Vec<i32> = Vec::new();
                let out = st_bg.pipeline.generate_slot_with_params(
                    &mut lease,
                    &prompt_ids,
                    prepared_images,
                    max_new,
                    &sampling,
                    |t| st_bg.tokenizer.is_eos(t),
                    |toks| {
                        ctr.add(toks.len());
                        if !stops_bg.is_empty() {
                            acc_ids.extend_from_slice(toks);
                            let txt = st_bg.tokenizer.decode(&acc_ids).unwrap_or_default();
                            if stops_bg.iter().any(|s| txt.contains(s.as_str())) {
                                return false;
                            }
                        }
                        true
                    },
                )?;
                let ms = t0.elapsed().as_millis() as u64;
                let raw_text = st_bg.tokenizer.decode(&out.gen_ids)?;
                guard.finish_path("main", "winner", out.gen_ids.len(), ms, format!("finish={}", out.finish_reason));
                guard.update_stage("decode", "pass", format!("{} tok · {}/{} cached", out.gen_ids.len(), out.cached_tokens, prompt_ids.len()), Some(ms));
                guard.complete(format!("Single-pass complete ({} tok, finish={})", out.gen_ids.len(), out.finish_reason), out.gen_ids.len(), out.cached_tokens);
                Ok::<_, String>((vec![(raw_text, out.finish_reason)], out.gen_ids.len(), out.cached_tokens))
            } else {
                // Parallel n > 1: prefill once, clone KV prefix to extra slots, decode in parallel!
                let guard = RunGuard::from_opt(
                    orch,
                    &model_bg,
                    "standard",
                    "STANDARD",
                    has_tools,
                    &effort_label,
                    sampling.think_budget,
                    prompt_ids.len(),
                    prompt_preview,
                    &format!("Prefilling once for n={} parallel completions...", n_choices),
                    vec![("prefill", "Single Prefill"), ("clone", "GPU KV Clone"), ("parallel", "Parallel n-Choice")],
                );
                let mut primary = st_bg.pipeline.acquire_slot_for_prompt(&prompt_ids, want_dflash);
                let s0 = primary.meta.slot_id;
                guard.update_stage("prefill", "active", format!("Slot {} · {} tok", s0, prompt_ids.len()), None);
                let t_pre = Instant::now();
                let pre = st_bg.pipeline.prefill_only_multimodal(
                    &mut primary,
                    &prompt_ids,
                    prepared_images,
                    want_dflash,
                    true,
                )?;
                guard.update_stage("prefill", "done", format!("{}/{} cached", pre.cached_tokens, prompt_ids.len()), Some(t_pre.elapsed().as_millis() as u64));
                let mut leases = vec![primary];
                let mut cloned_n = 0usize;
                for _ in 1..n_choices {
                    if let Some(mut extra) = st_bg.pipeline.try_acquire_extra_slot() {
                        if st_bg.pipeline.clone_slot_prefix(&leases[0], &mut extra, false).is_ok() {
                            guard.inc_kv_clone();
                            cloned_n += 1;
                            leases.push(extra);
                        }
                    }
                }
                guard.update_stage("clone", "done", format!("{} sibling slot(s) cloned", cloned_n), Some(0));
                guard.set_phase(format!("Decoding {} parallel choices concurrently...", leases.len()));
                guard.update_stage("parallel", "active", format!("{} slots racing", leases.len()), None);
                let t_par = Instant::now();
                let results = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(leases.len());
                    let guard_ref = &guard;
                    for (ci, mut lease) in leases.into_iter().enumerate() {
                        let pipe = st_bg.pipeline.clone();
                        let tok = st_bg.tokenizer.clone();
                        let pids = &prompt_ids;
                        let pre_r = &pre;
                        let mut sp = sampling.clone();
                        if ci > 0 && sp.is_greedy() {
                            sp.temperature = 0.5 + 0.15 * ((ci - 1) as f32);
                            sp.min_p = 0.06;
                        }
                        sp.seed = Some(sp.seed.unwrap_or(0x517cc1b727220a95u64).wrapping_add((ci as u64 + 1) * 0x9e3779b9));
                        let pid = format!("choice_{}", ci + 1);
                        let ctr = guard_ref.start_path(
                            &pid,
                            &format!("Choice {} · Slot {}", ci + 1, lease.meta.slot_id),
                            if ci == 0 { "primary" } else { "parallel" },
                            Some(lease.meta.slot_id),
                            format!("T={:.2}", sp.temperature),
                            sp.think_budget,
                        );
                        handles.push(s.spawn(move || {
                            let tc = Instant::now();
                            let out = pipe.decode_from_prefilled(
                                &mut lease,
                                pids,
                                pre_r,
                                max_new,
                                &sp,
                                |t| tok.is_eos(t),
                                |toks| {
                                    ctr.add(toks.len());
                                    true
                                },
                            )?;
                            let ms = tc.elapsed().as_millis() as u64;
                            let raw = tok.decode(&out.gen_ids)?;
                            guard_ref.finish_path(&pid, "done", out.gen_ids.len(), ms, format!("finish={}", out.finish_reason));
                            Ok::<_, String>((raw, out.finish_reason, out.gen_ids.len()))
                        }));
                    }
                    let mut out_vec = Vec::with_capacity(handles.len());
                    for h in handles {
                        out_vec.push(h.join().map_err(|_| "parallel choice panicked".to_string())??);
                    }
                    Ok::<_, String>(out_vec)
                })?;
                let tot_comp: usize = results.iter().map(|x| x.2).sum();
                guard.update_stage("parallel", "pass", format!("{} choices · {} tot tok", results.len(), tot_comp), Some(t_par.elapsed().as_millis() as u64));
                guard.complete(format!("Completed {} parallel choices ({} tok)", results.len(), tot_comp), tot_comp, pre.cached_tokens);
                let pairs: Vec<(String, &'static str)> = results.into_iter().map(|(r, f, _)| (r, f)).collect();
                Ok::<_, String>((pairs, tot_comp, pre.cached_tokens))
            }
        }).await;

        match res {
            Ok(Ok((items, comp_toks, cached_tokens))) => {
                let choices: Vec<serde_json::Value> = items
                    .iter()
                    .enumerate()
                    .map(|(idx, (raw_text, fin))| {
                        build_choice_json(idx, raw_text, fin, started_think, "", has_tools, &arg_types, &stops)
                    })
                    .collect();
                Json(serde_json::json!({
                    "id": req_id, "object": "chat.completion", "created": created, "model": model_name,
                    "choices": choices,
                    "usage": {
                        "prompt_tokens": prompt_len,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_len + comp_toks,
                        "prompt_tokens_details": { "cached_tokens": cached_tokens }
                    }
                })).into_response()
            }
            Ok(Err(e)) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
            Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        }
    } else {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(32);
        let st_bg = st.clone();
        let messages_bg = req.messages;
        let tools_bg = req.tools;
        let tool_choice_bg = req.tool_choice;
        let stops_bg = stops;
        let raw_effort_bg = raw_effort;
        let think_override_bg = req.think_budget;
        let verify_tests_bg = req.verify_tests;
        let verify_test_code_bg = req.verify_test_code;
        let verify_max_rounds_bg = req.verify_max_rounds;

        let effort_label = if effective_thinking { norm_effort } else { "No-Think" }.to_string();
        let prompt_preview = extract_prompt_preview(&chat_to_backend_messages(&messages_bg));
        let sandbox_mode_bg = st_bg.sandbox_mode;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let orch = Some(st_bg.dashboard.orchestrator());
            let mut acc_ids: Vec<i32> = Vec::new();
            let mut prev_decoded = String::new();
            let stream_start_think = if mode != IntelligenceMode::Standard { true } else { started_think };
            let mut parser = StreamToolParser::new(stream_start_think, has_tools, arg_types.clone());
            let mut hit_stop_seq = false;

            let send_event = |ev: StreamEvent,
                              tx: &mpsc::Sender<Result<Event, Infallible>>,
                              req_id: &str,
                              created: u64,
                              model_name: &str|
             -> bool {
                let delta_json = match ev {
                    StreamEvent::Reasoning(r) => serde_json::json!({ "reasoning_content": r }),
                    StreamEvent::Content(c) => serde_json::json!({ "content": c }),
                    StreamEvent::ToolCall { index, call } => {
                        serde_json::json!({ "tool_calls": [call.to_openai_delta_json(index)] })
                    }
                };
                let chunk = serde_json::json!({
                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": delta_json, "finish_reason": null}]
                });
                tx.blocking_send(Ok(Event::default().data(chunk.to_string()))).is_ok()
            };

            let prompt_len = prompt_ids.len();
            let (finish, comp_toks, cached_tokens) = if mode != IntelligenceMode::Standard {
                let backend_msgs = chat_to_backend_messages(&messages_bg);
                let backend = BreadginBackend {
                    pipeline: &st_bg.pipeline,
                    tokenizer: &st_bg.tokenizer,
                    tools: tools_bg.as_deref(),
                    tool_choice: tool_choice_bg.as_ref(),
                    arg_types: &arg_types,
                };
                let mut stream_toks = |new_toks: &[i32]| -> bool {
                    if tx.is_closed() { return false; }
                    acc_ids.extend_from_slice(new_toks);
                    let full = st_bg.tokenizer.decode(&acc_ids).unwrap_or_default();
                    let delta = if full.len() >= prev_decoded.len() && full.starts_with(&prev_decoded) {
                        full[prev_decoded.len()..].to_string()
                    } else {
                        String::new()
                    };
                    prev_decoded = full;
                    if !delta.is_empty() {
                        for ev in parser.push(&delta) {
                            if !send_event(ev, &tx, &req_id, created, &model_name) {
                                return false;
                            }
                        }
                    }
                    true
                };
                let res = match mode {
                    IntelligenceMode::SelfVerify => run_self_verify(
                        &backend,
                        &backend_msgs,
                        raw_effort_bg.as_deref(),
                        think_override_bg,
                        has_tools,
                        max_new,
                        &model_name,
                        orch,
                        |status| send_event(StreamEvent::Reasoning(status.to_string()), &tx, &req_id, created, &model_name),
                        |toks| stream_toks(toks),
                    ),
                    IntelligenceMode::ParallelSynthesis => run_parallel_synthesis(
                        &backend,
                        &backend_msgs,
                        raw_effort_bg.as_deref(),
                        think_override_bg,
                        has_tools,
                        max_new,
                        &model_name,
                        orch,
                        |status| send_event(StreamEvent::Reasoning(status.to_string()), &tx, &req_id, created, &model_name),
                        |toks| stream_toks(toks),
                    ),
                    IntelligenceMode::ExecutionVerify => {
                        if has_tools || sandbox_mode_bg == SandboxMode::Off {
                            run_parallel_synthesis(
                                &backend,
                                &backend_msgs,
                                raw_effort_bg.as_deref(),
                                think_override_bg,
                                has_tools,
                                max_new,
                                &model_name,
                                orch,
                                |status| send_event(StreamEvent::Reasoning(status.to_string()), &tx, &req_id, created, &model_name),
                                |toks| stream_toks(toks),
                            )
                        } else {
                            let mut spec = auto_spec_from_messages(&backend_msgs, sandbox_mode_bg);
                            if let Some(tcs) = verify_tests_bg {
                                spec.io_cases = tcs;
                            }
                            if let Some(tc) = verify_test_code_bg {
                                spec.test_code = Some(tc);
                            }
                            if let Some(mr) = verify_max_rounds_bg {
                                spec.max_rounds = mr.clamp(1, 5);
                            }
                            run_execution_verify(
                                &backend,
                                &backend_msgs,
                                &spec,
                                raw_effort_bg.as_deref(),
                                think_override_bg,
                                max_new,
                                &model_name,
                                orch,
                                |toks| stream_toks(toks),
                            )
                            .map(|vr| vr.deep)
                        }
                    }
                    IntelligenceMode::Standard => unreachable!(),
                };
                match res {
                    Ok(dr) => (dr.finish_reason, dr.completion_tokens, dr.cached_tokens),
                    Err(_) => ("stop", acc_ids.len(), 0),
                }
            } else {
                let guard = RunGuard::from_opt(
                    orch,
                    &model_name,
                    "standard",
                    "STANDARD",
                    has_tools,
                    &effort_label,
                    sampling.think_budget,
                    prompt_ids.len(),
                    prompt_preview,
                    "Streaming single-pass generation...",
                    vec![("decode", "Stream Solve")],
                );
                let mut lease = st_bg.pipeline.acquire_slot_for_prompt(&prompt_ids, want_dflash);
                let sid = lease.meta.slot_id;
                let samp_desc = if want_dflash && st_bg.pipeline.has_dflash2 {
                    "T=0.0 · DFlash2 K=7".to_string()
                } else {
                    format!("T={:.2} · top_p={:.2}", sampling.temperature, sampling.top_p)
                };
                guard.set_phase(format!("Streaming decode on Slot {} ({})...", sid, samp_desc));
                guard.update_stage("decode", "active", format!("Slot {} · {}", sid, samp_desc), None);
                let ctr = guard.start_path("main", "Primary · SSE Stream", "primary", Some(sid), samp_desc, sampling.think_budget);
                let t0 = Instant::now();
                let res = st_bg.pipeline.generate_slot_with_params(
                    &mut lease,
                    &prompt_ids,
                    prepared_images,
                    max_new,
                    &sampling,
                    |t| st_bg.tokenizer.is_eos(t),
                    |new_toks| {
                        ctr.add(new_toks.len());
                        if tx.is_closed() { return false; }
                        acc_ids.extend_from_slice(new_toks);
                        let full = st_bg.tokenizer.decode(&acc_ids).unwrap_or_default();
                        let (eff_full, stopped) = if !stops_bg.is_empty() {
                            trim_stop_seq(&full, &stops_bg)
                        } else {
                            (full, false)
                        };
                        let delta = if eff_full.len() >= prev_decoded.len() && eff_full.starts_with(&prev_decoded) {
                            eff_full[prev_decoded.len()..].to_string()
                        } else {
                            String::new()
                        };
                        prev_decoded = eff_full;
                        if !delta.is_empty() {
                            for ev in parser.push(&delta) {
                                if !send_event(ev, &tx, &req_id, created, &model_name) {
                                    return false;
                                }
                            }
                        }
                        if stopped {
                            hit_stop_seq = true;
                            return false;
                        }
                        true
                    },
                );
                let ms = t0.elapsed().as_millis() as u64;
                match res {
                    Ok(out) => {
                        let fin = if hit_stop_seq { "stop" } else { out.finish_reason };
                        guard.finish_path("main", "winner", out.gen_ids.len(), ms, format!("finish={}", fin));
                        guard.update_stage("decode", "pass", format!("{} tok · {}/{} cached", out.gen_ids.len(), out.cached_tokens, prompt_ids.len()), Some(ms));
                        guard.complete(format!("Streamed {} tok (finish={})", out.gen_ids.len(), fin), out.gen_ids.len(), out.cached_tokens);
                        (fin, out.gen_ids.len(), out.cached_tokens)
                    }
                    Err(e) => {
                        guard.fail(e);
                        ("stop", acc_ids.len(), 0)
                    }
                }
            };

            for ev in parser.finish() {
                if !send_event(ev, &tx, &req_id, created, &model_name) {
                    break;
                }
            }
            let eff_finish = if parser.tool_calls_emitted() > 0 {
                "tool_calls"
            } else {
                finish
            };
            let done_chunk = serde_json::json!({
                "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": eff_finish}],
                "usage": {
                    "prompt_tokens": prompt_len,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_len + comp_toks,
                    "prompt_tokens_details": { "cached_tokens": cached_tokens }
                }
            });
            let _ = tx.blocking_send(Ok(Event::default().data(done_chunk.to_string())));
            let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
        });
        let stream = ReceiverStream::new(rx);
        Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
    }
}

#[derive(Debug, Deserialize)]
struct CodeVerifyReq {
    problem: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    starter_code: Option<String>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    test_cases: Vec<IoTestCase>,
    #[serde(default)]
    test_code: Option<String>,
    #[serde(default)]
    max_rounds: Option<usize>,
    #[serde(default)]
    timeout_s: Option<f64>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    think_budget: Option<usize>,
}

async fn code_verify_handler(State(st): State<ServerState>, Json(req): Json<CodeVerifyReq>) -> Response {
    if st.sandbox_mode == SandboxMode::Off {
        return err_response(StatusCode::FORBIDDEN, "code verification sandbox is disabled (--sandbox off)");
    }
    let permit = match st.admission.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => return err_response(StatusCode::SERVICE_UNAVAILABLE, "server shutting down"),
    };
    let req_id = format!("verify-{}", uuid::Uuid::new_v4());
    let created = unix_ts();
    let max_new = req.max_tokens.max(512);
    let lang_hint = CodeLang::from_str_opt(req.language.as_deref());
    let lang_label = lang_hint.map(|l| l.label()).unwrap_or("python");

    let sys_text = req.system_prompt.unwrap_or_else(|| {
        format!(
            "You are a Grandmaster systems & competitive programmer. Solve the problem cleanly and efficiently in {}. \
             Output a single complete, runnable solution inside a ```{} ... ``` block.",
            if lang_hint == Some(CodeLang::Rust) { "Rust (edition 2021, stdlib only)" } else { "Python 3 (stdlib only)" },
            lang_label
        )
    });

    let mut user_text = req.problem.clone();
    if let Some(ref starter) = req.starter_code {
        if !starter.trim().is_empty() {
            user_text.push_str(&format!(
                "\n\nComplete the following starter code (keep exact signatures):\n```{}\n{}\n```",
                lang_label, starter
            ));
        }
    }

    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: serde_json::Value::String(sys_text),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
        ChatMessage {
            role: "user".to_string(),
            content: serde_json::Value::String(user_text),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        },
    ];

    let backend_msgs = chat_to_backend_messages(&messages);
    let mut spec = if req.test_cases.is_empty() && req.test_code.is_none() {
        auto_spec_from_messages(&backend_msgs, st.sandbox_mode)
    } else {
        CodeVerifySpec {
            lang: lang_hint,
            io_cases: req.test_cases,
            test_code: req.test_code,
            max_rounds: 3,
            timeout_s: 3.0,
            sandbox_mode: st.sandbox_mode,
        }
    };
    if let Some(l) = lang_hint {
        spec.lang = Some(l);
    }
    if let Some(mr) = req.max_rounds {
        spec.max_rounds = mr.clamp(1, 5);
    }
    if let Some(ts) = req.timeout_s {
        spec.timeout_s = ts.clamp(0.5, 20.0);
    }

    let st_bg = st.clone();
    let effort_bg = req.reasoning_effort.or_else(|| Some("high".to_string()));
    let think_bg = req.think_budget;
    let verify_model_name = format!("{}-verify", st.served_model_name);

    let res = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let orch = Some(st_bg.dashboard.orchestrator());
        let empty_arg_types = ToolArgTypes::new();
        let backend = BreadginBackend {
            pipeline: &st_bg.pipeline,
            tokenizer: &st_bg.tokenizer,
            tools: None,
            tool_choice: None,
            arg_types: &empty_arg_types,
        };
        run_execution_verify(
            &backend,
            &backend_msgs,
            &spec,
            effort_bg.as_deref(),
            think_bg,
            max_new,
            &verify_model_name,
            orch,
            |_| true,
        )
    })
    .await;

    match res {
        Ok(Ok(vr)) => {
            let (reasoning, visible) = split_reasoning(&vr.deep.raw_text, vr.deep.started_think);
            Json(serde_json::json!({
                "id": req_id,
                "object": "code.verification",
                "created": created,
                "model": format!("{}-verify", st.served_model_name),
                "passed": vr.eval.all_passed,
                "compiled": vr.eval.compiled,
                "passed_tests": vr.eval.passed_tests,
                "total_tests": vr.eval.total_tests,
                "rounds_used": vr.rounds_used,
                "language": vr.eval.lang.label(),
                "code": vr.eval.code,
                "summary": vr.eval.summary,
                "cases": vr.eval.cases,
                "content": visible,
                "reasoning_content": reasoning,
                "usage": {
                    "completion_tokens": vr.deep.completion_tokens,
                    "cached_tokens": vr.deep.cached_tokens,
                }
            }))
            .into_response()
        }
        Ok(Err(e)) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn completions_handler(State(st): State<ServerState>, Json(req): Json<CompletionReq>) -> Response {
    if req.mtp.is_some() {
        return err_response(StatusCode::BAD_REQUEST, "MTP layer 45 is not enabled; use native DFlash2 acceleration");
    }
    let prompt_ids = match st.tokenizer.encode(&req.prompt) {
        Ok(ids) => ids,
        Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    let max_new = req.max_tokens.max(1);
    if prompt_ids.len() + max_new + 16 > st.max_seq_len {
        return err_response(StatusCode::BAD_REQUEST, "exceeds reserved max_seq_len");
    }
    let permit = match st.admission.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => return err_response(StatusCode::SERVICE_UNAVAILABLE, "server shutting down"),
    };
    let model_name = req.model.unwrap_or_else(|| st.served_model_name.clone());
    let req_id = format!("cmpl-{}", uuid::Uuid::new_v4());
    let created = unix_ts();
    let (temp, top_p) = (req.temperature, req.top_p);

    let want_dflash = temp <= 1e-5;
    if !req.stream {
        let st_bg = st.clone();
        let prompt_len = prompt_ids.len();
        let res = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let mut lease = st_bg.pipeline.acquire_slot_for_prompt(&prompt_ids, want_dflash);
            let out = st_bg.pipeline.generate_slot(
                &mut lease,
                &prompt_ids,
                max_new,
                temp,
                top_p,
                |t| st_bg.tokenizer.is_eos(t),
                |_| true,
            )?;
            let text = st_bg.tokenizer.decode(&out.gen_ids)?;
            Ok::<_, String>((text, out.gen_ids.len(), out.finish_reason, out.cached_tokens))
        }).await;
        match res {
            Ok(Ok((text, comp_toks, finish_reason, cached_tokens))) => Json(serde_json::json!({
                "id": req_id, "object": "text_completion", "created": created, "model": model_name,
                "choices": [{ "index": 0, "text": text, "finish_reason": finish_reason }],
                "usage": {
                    "prompt_tokens": prompt_len,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_len + comp_toks,
                    "prompt_tokens_details": { "cached_tokens": cached_tokens }
                }
            })).into_response(),
            Ok(Err(e)) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
            Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        }
    } else {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(32);
        let st_bg = st.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let mut lease = st_bg.pipeline.acquire_slot_for_prompt(&prompt_ids, want_dflash);
            let mut acc_ids = Vec::new();
            let mut prev = String::new();
            let res = st_bg.pipeline.generate_slot(
                &mut lease,
                &prompt_ids,
                max_new,
                temp,
                top_p,
                |t| st_bg.tokenizer.is_eos(t),
                |new_toks| {
                    if tx.is_closed() { return false; }
                    acc_ids.extend_from_slice(new_toks);
                    let full = st_bg.tokenizer.decode(&acc_ids).unwrap_or_default();
                    let delta = if full.len() >= prev.len() && full.starts_with(&prev) { full[prev.len()..].to_string() } else { String::new() };
                    prev = full;
                    if !delta.is_empty() {
                        let chunk = serde_json::json!({
                            "id": req_id, "object": "text_completion", "created": created, "model": model_name,
                            "choices": [{"index": 0, "text": delta, "finish_reason": null}]
                        });
                        if tx.blocking_send(Ok(Event::default().data(chunk.to_string()))).is_err() { return false; }
                    }
                    true
                },
            );
            let finish = res.map(|r| r.finish_reason).unwrap_or("stop");
            let done = serde_json::json!({ "id": req_id, "object": "text_completion", "created": created, "model": model_name, "choices": [{"index": 0, "text": "", "finish_reason": finish}] });
            let _ = tx.blocking_send(Ok(Event::default().data(done.to_string())));
            let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
        });
        let stream = ReceiverStream::new(rx);
        Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
    }
}

#[tokio::main]
async fn main() {
    // Topology-aware help text: replace the hardcoded "4x CMP 170HX" subcommand
    // about strings with the actually detected GPU topology (count + name from
    // nvidia-smi). Cosmetic only — parsing behavior is unchanged.
    let mut cmd = Cli::command();
    let topo = detect_gpu_topology();
    let abouts = [
        (
            "generate",
            format!("Generate text on {} from CLI with optional DFlash2 speculation and profiler export", topo),
        ),
        (
            "serve",
            format!("Start OpenAI-compatible HTTP server on {} (with optional DFlash2 acceleration)", topo),
        ),
    ];
    for (name, about) in abouts {
        if let Some(sc) = cmd.find_subcommand_mut(name) {
            *sc = sc.clone().about(about);
        }
    }
    let matches = cmd.clone().get_matches();
    let cli = Cli::from_arg_matches(&matches).expect("valid CLI arguments");
    let resolved_cmd = match cli.cmd {
        Some(Cmd::Interactive { search_dirs, scan_only }) => {
            if scan_only {
                interactive::print_scan_summary(&search_dirs);
                return;
            }
            if !interactive::tui::is_interactive_tty() {
                eprintln!("ERROR: interactive mode requires a TTY (use --scan-only to inspect hardware & models non-interactively)");
                std::process::exit(1);
            }
            match interactive::run_interactive_wizard(search_dirs) {
                Ok(interactive::WizardOutcome::Launch { cmd: chosen, cli_preview }) => {
                    eprintln!("[breadgin] Launching: {}", cli_preview);
                    chosen
                }
                Ok(interactive::WizardOutcome::PrintOnly { cli_preview }) => {
                    println!("{}", cli_preview);
                    return;
                }
                Ok(interactive::WizardOutcome::Cancelled) => return,
                Err(e) => {
                    eprintln!("ERROR: {}", e);
                    std::process::exit(1);
                }
            }
        }
        Some(other) => other,
        None => {
            if interactive::tui::is_interactive_tty() {
                match interactive::run_interactive_wizard(Vec::new()) {
                    Ok(interactive::WizardOutcome::Launch { cmd: chosen, cli_preview }) => {
                        eprintln!("[breadgin] Launching: {}", cli_preview);
                        chosen
                    }
                    Ok(interactive::WizardOutcome::PrintOnly { cli_preview }) => {
                        println!("{}", cli_preview);
                        return;
                    }
                    Ok(interactive::WizardOutcome::Cancelled) => return,
                    Err(e) => {
                        eprintln!("ERROR: {}", e);
                        std::process::exit(1);
                    }
                }
            } else {
                let _ = cmd.print_help();
                println!();
                return;
            }
        }
    };
    if let Err(e) = run_cli(resolved_cmd).await {
        eprintln!("ERROR: {}", e);
        std::process::exit(1);
    }
}

/// "<N>x <GPU name>" from nvidia-smi, e.g. "4x CMP 170HX" or
/// "1x NVIDIA GeForce RTX 5090". Falls back to a generic label when
/// nvidia-smi is unavailable.
fn detect_gpu_topology() -> String {
    let names: Vec<String> = match std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
    {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout)
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect(),
        _ => Vec::new(),
    };
    match names.first() {
        Some(n) => format!("{}x {}", names.len(), n),
        None => "NVIDIA GPU(s)".to_string(),
    }
}

async fn run_cli(cmd: Cmd) -> Result<(), String> {
    match cmd {
        Cmd::Interactive { .. } => unreachable!("handled in main()"),
        Cmd::VerifyGates { model_dir, device, out } => {
            let report = run_all_kernel_gates(&model_dir, device)?;
            let pretty = serde_json::to_string_pretty(&report).unwrap();
            if let Some(parent) = out.parent() { fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
            fs::write(&out, &pretty).map_err(|e| e.to_string())?;
            println!("{}", pretty);
            if report["overall_status"] != "PASS" {
                return Err("one or more Stage 3 kernel gates FAILED".to_string());
            }
            Ok(())
        }
        Cmd::Generate {
            model_dir, lora_dir, dflash2_dir, no_dflash2, no_vision, images, prompt, chat, thinking, max_tokens,
            temperature, top_p, max_seq_len, dory2_loops, dory2_kv_mode, profiler, report_html, report_jsonl, drafter, mtp_k,
        } => {
            if dory2_server::is_dory2_model_path(&model_dir) {
                return dory2_server::run_dory2_generate(
                    &model_dir,
                    lora_dir.as_deref(),
                    prompt,
                    chat,
                    thinking,
                    max_tokens,
                    temperature,
                    top_p,
                    max_seq_len,
                    dory2_loops,
                    &dory2_kv_mode,
                );
            }
            if nemochonk_server::is_nemochonk_model_dir(&model_dir) {
                if no_vision {
                    std::env::set_var("NEMOCHONK_NO_VISION", "1");
                }
                if no_dflash2 || drafter.eq_ignore_ascii_case("none") {
                    std::env::set_var("NEMOCHONK_NO_MTP", "1");
                }
                return nemochonk_server::run_nemochonk_generate(
                    &model_dir,
                    lora_dir.as_deref(),
                    prompt,
                    images,
                    chat,
                    thinking,
                    max_tokens,
                    temperature,
                    top_p,
                    max_seq_len,
                );
            }
            let level = ProfilerLevel::from_str_opt(&profiler)?;
            let drafter = parse_drafter(&drafter)?;
            let df_path = match drafter {
                Drafter::Dflash2 => resolve_dflash2_dir(&model_dir, &dflash2_dir, no_dflash2),
                _ => None,
            };
            let df_opt = df_path.as_deref();
            let enable_vision = !no_vision && !images.is_empty();
            let mut engine = load_engine_auto(&model_dir, df_opt, enable_vision, 2048, max_seq_len)?;
            if drafter == Drafter::Mtp {
                engine.load_mtp_drafter(&model_dir, max_seq_len)?;
                eprintln!("[generate] qwen4 MTP drafter loaded (K={})", mtp_k);
            }
            let engine = engine;
            let tok = ModelTokenizer::load(&model_dir, engine.eos_token_ids())?;
            if !images.is_empty() {
                let mut parts: Vec<serde_json::Value> = images
                    .iter()
                    .map(|u| serde_json::json!({ "type": "image_url", "image_url": { "url": u } }))
                    .collect();
                parts.push(serde_json::json!({ "type": "text", "text": prompt }));
                let (input_text, prepared_images) = format_chat_prompt_multimodal(
                    &[ChatMessage {
                        role: "user".into(),
                        content: serde_json::Value::Array(parts),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                    }],
                    Some("low"),
                    thinking,
                    engine.vision_config(),
                )?;
                let prompt_ids = tok.encode(&input_text)?;
                let pipeline = PipelineEngine::from_engine(engine, 1, max_seq_len)?;
                let mut lease = pipeline.acquire_slot();
                let t_all = Instant::now();
                let out = pipeline.generate_slot_multimodal(
                    &mut lease,
                    &prompt_ids,
                    prepared_images,
                    max_tokens,
                    temperature,
                    top_p,
                    |t| tok.is_eos(t),
                    |_| true,
                )?;
                let (gen_ids, prefill_ms, spec_steps, acc_drafts) =
                    (out.gen_ids, out.prefill_ms, out.spec_steps, out.accepted_drafts);
                let dec_s = (t_all.elapsed().as_secs_f64() - prefill_ms / 1000.0).max(1e-6);
                println!("{}", tok.decode(&gen_ids)?);
                let mean_acc = if spec_steps > 0 { (gen_ids.len().saturating_sub(1)) as f64 / spec_steps as f64 } else { 1.0 };
                eprintln!(
                    "[generate] vision+prefill={:.1} ms | decode={} toks in {:.2}s ({:.2} tok/s) | dflash2={} steps={} mean_tok_per_step={:.2} (acc_drafts={})",
                    prefill_ms, gen_ids.len(), dec_s, gen_ids.len() as f64 / dec_s,
                    df_opt.is_some(), spec_steps, mean_acc, acc_drafts
                );
                return Ok(());
            }
            let mut cache = engine.alloc_seq_cache(max_seq_len)?;
            let mut df_cache = engine.alloc_dflash2_cache(max_seq_len)?;
            let mut prof = Profiler::new(level, model_dir.display().to_string(), 65536, engine.profiler_dims()?);
            engine.populate_profiler_ledgers(&mut prof, &cache);

            let is_qwen4 = engine.family.id() == "qwen4" && tok.is_qwen4();
            let prompt_ids = if is_qwen4 {
                // qwen4: always render the chat protocol (raw completion prompts
                // are not the trained format). --thinking selects reasoning
                // effort: true -> "high" (open think block), default false ->
                // "off" (empty think block prefilled, direct answer).
                let effort = if thinking { "high" } else { "off" };
                let (ids, _) = tok.encode_chat_qwen4(
                    &[ChatMessage {
                        role: "user".into(),
                        content: serde_json::Value::String(prompt.clone()),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                    }],
                    Some(effort),
                    true,
                )?;
                ids
            } else {
                let input_text = if chat {
                    format_chat_prompt(
                        &[ChatMessage {
                            role: "user".into(),
                            content: serde_json::Value::String(prompt.clone()),
                            reasoning_content: None,
                            tool_calls: None,
                            tool_call_id: None,
                            name: None,
                        }],
                        Some("low"),
                        thinking,
                    )?
                } else {
                    prompt.clone()
                };
                tok.encode(&input_text)?
            };
            let t_all = Instant::now();
            let mtp_k_opt = if drafter == Drafter::Mtp { Some(mtp_k.max(1)) } else { None };
            let (gen_ids, _, prefill_ms, spec_steps, acc_drafts) = generate_tokens_sync(
                &engine, &tok, &mut cache, df_cache.as_mut(), mtp_k_opt, &mut prof,
                &prompt_ids, max_tokens, temperature, top_p, |_| true,
            )?;
            let dec_s = (t_all.elapsed().as_secs_f64() - prefill_ms / 1000.0).max(1e-6);
            let out_text = tok.decode(&gen_ids)?;
            if is_qwen4 {
                // Reasoning-effort "high" runs start inside the think block;
                // print the post-think content, reasoning to stderr.
                if let Some(pos) = out_text.find("\x3c/think\x3e") {
                    let reasoning = out_text[..pos].trim();
                    if !reasoning.is_empty() {
                        eprintln!("[reasoning] {}", reasoning);
                    }
                    println!("{}", out_text[pos + "\x3c/think\x3e".len()..].trim());
                } else {
                    println!("{}", out_text);
                }
            } else {
                println!("{}", out_text);
            }
            let mean_acc = if spec_steps > 0 { (gen_ids.len().saturating_sub(1)) as f64 / spec_steps as f64 } else { 1.0 };
            eprintln!(
                "[generate] prefill={:.1} ms | decode={} toks in {:.2}s ({:.2} tok/s) | dflash2={} steps={} mean_tok_per_step={:.2} (acc_drafts={})",
                prefill_ms, gen_ids.len(), dec_s, gen_ids.len() as f64 / dec_s,
                df_opt.is_some(), spec_steps, mean_acc, acc_drafts
            );
            if let Some(hp) = report_html { prof.export_html_dashboard(&hp).map_err(|e| e.to_string())?; }
            if let Some(jp) = report_jsonl { prof.export_jsonl(&jp).map_err(|e| e.to_string())?; }
            Ok(())
        }
        Cmd::Bench { model_dir, dflash2_dir, no_dflash2, decode_tokens, max_seq_len, out, html_out, jsonl_out, .. } => {
            let df_path = resolve_dflash2_dir(&model_dir, &dflash2_dir, no_dflash2);
            let df_opt = df_path.as_deref();
            let engine = load_engine_auto(&model_dir, df_opt, true, 64, max_seq_len)?;
            let tok = ModelTokenizer::load(&model_dir, engine.eos_token_ids())?;
            let mut cache = engine.alloc_seq_cache(max_seq_len)?;
            let mut df_cache = engine.alloc_dflash2_cache(max_seq_len)?;

            let prose_prompt = format_chat_prompt(
                &[ChatMessage {
                    role: "user".into(),
                    content: serde_json::Value::String("Explain in clear technical detail how Ampere SM80 GPUs accelerate BF16 and INT4 matrix multiplication.".into()),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                }],
                Some("low"), false,
            )?;
            let code_prompt = format_chat_prompt(
                &[ChatMessage {
                    role: "user".into(),
                    content: serde_json::Value::String("Write a clean, well-documented Rust implementation of a lock-free ring buffer with push, pop, and unit tests.".into()),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                }],
                Some("low"), false,
            )?;
            let structured_prompt = format_chat_prompt(
                &[ChatMessage {
                    role: "user".into(),
                    content: serde_json::Value::String("Output a clean JSON array of 12 European countries with keys: name, capital, currency, population_millions.".into()),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                }],
                Some("low"), false,
            )?;
            let prose_ids = tok.encode(&prose_prompt)?;
            let code_ids = tok.encode(&code_prompt)?;
            let structured_ids = tok.encode(&structured_prompt)?;

            // Warmup spec-off AND dflash2 CUDA graphs before timed runs
            eprintln!("[bench] Warmup pass (capturing S=1 and S=8 CUDA Graphs)...");
            {
                let mut p0 = Profiler::new(ProfilerLevel::Off, "warmup", 64, engine.profiler_dims()?);
                let _ = generate_tokens_sync(&engine, &tok, &mut cache, None, None, &mut p0, &prose_ids, 8, 0.0, 1.0, |_| true)?;
                if engine.dflash2.is_some() {
                    let _ = generate_tokens_sync(&engine, &tok, &mut cache, df_cache.as_mut(), None, &mut p0, &prose_ids, 16, 0.0, 1.0, |_| true)?;
                }
            }

            // 1. Spec-Off Profiler=Off (prose, 64 toks)
            let spec_off_len = decode_tokens.min(64);
            eprintln!("[bench] 1/4 Running Spec-Off (Profiler=Off, {} toks)...", spec_off_len);
            let (ids_off, pre_off, dec_off_ms, mut step_ms_off) = {
                cache.reset()?;
                let mut p = Profiler::new(ProfilerLevel::Off, model_dir.display().to_string(), 64, engine.profiler_dims()?);
                let t0 = Instant::now();
                let mut nxt = engine.forward_tokens_greedy(&prose_ids, &mut cache, None, 0, Phase::Prefill, Some(&mut p))?;
                let pre_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut gen = vec![nxt];
                let mut sms = Vec::new();
                let td = Instant::now();
                for step in 1..spec_off_len {
                    if tok.is_eos(nxt) { break; }
                    let ts = Instant::now();
                    nxt = engine.forward_tokens_greedy(&[nxt], &mut cache, None, step as u64, Phase::Decode, Some(&mut p))?;
                    sms.push(ts.elapsed().as_secs_f64() * 1000.0);
                    gen.push(nxt);
                }
                (gen, pre_ms, td.elapsed().as_secs_f64() * 1000.0, sms)
            };

            // 2. Spec-Off Profiler=Counters (prose, 64 toks) — matched A/B
            eprintln!("[bench] 2/4 Running Spec-Off (Profiler=Counters, {} toks)...", spec_off_len);
            let (ids_cnt, _pre_cnt, dec_cnt_ms, prof_cnt) = {
                cache.reset()?;
                let mut p = Profiler::new(ProfilerLevel::Counters, model_dir.display().to_string(), 65536, engine.profiler_dims()?);
                p.set_workload_id(format!("bench_spec_off_{}tok", spec_off_len));
                engine.populate_profiler_ledgers(&mut p, &cache);
                let mut nxt = engine.forward_tokens_greedy(&prose_ids, &mut cache, None, 0, Phase::Prefill, Some(&mut p))?;
                let mut gen = vec![nxt];
                let td = Instant::now();
                for step in 1..spec_off_len {
                    if tok.is_eos(nxt) { break; }
                    nxt = engine.forward_tokens_greedy(&[nxt], &mut cache, None, step as u64, Phase::Decode, Some(&mut p))?;
                    gen.push(nxt);
                }
                (gen, 0.0f64, td.elapsed().as_secs_f64() * 1000.0, p)
            };
            let prof_parity_ok = ids_off == ids_cnt;
            let prof_overhead_pct = ((dec_cnt_ms - dec_off_ms) / dec_off_ms.max(1e-6)) * 100.0;

            step_ms_off.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let spec_off_tps = (ids_off.len().saturating_sub(1)) as f64 / (dec_off_ms / 1000.0).max(1e-6);

            // 3. DFlash2 K=7 on PROSE prompt (exact lossless parity check vs ids_off!)
            let mut dflash_prose_json = serde_json::json!(null);
            let mut dflash_code_json = serde_json::json!(null);
            let mut dflash_struct_json = serde_json::json!(null);
            let mut dflash_parity_ok = true;

            if engine.dflash2.is_some() {
                eprintln!("[bench] 3/5 Running DFlash2 K=7 on PROSE ({} toks)...", decode_tokens);
                let mut p = Profiler::new(ProfilerLevel::Off, "dflash2-prose", 64, engine.profiler_dims()?);
                let t0 = Instant::now();
                let (ids_df_p, _, pre_df_p, steps_p, acc_p) = generate_tokens_sync(
                    &engine, &tok, &mut cache, df_cache.as_mut(), None, &mut p,
                    &prose_ids, decode_tokens, 0.0, 1.0, |_| true,
                )?;
                let dec_df_p_s = (t0.elapsed().as_secs_f64() - pre_df_p / 1000.0).max(1e-6);
                let cmp_len = ids_off.len().min(ids_df_p.len());
                dflash_parity_ok = ids_off[..cmp_len] == ids_df_p[..cmp_len];
                let tps_p = (ids_df_p.len().saturating_sub(1)) as f64 / dec_df_p_s;
                let mean_tok_step_p = (ids_df_p.len().saturating_sub(1)) as f64 / steps_p.max(1) as f64;
                dflash_prose_json = serde_json::json!({
                    "tokens": ids_df_p.len(),
                    "steps": steps_p,
                    "accepted_drafts": acc_p,
                    "mean_tokens_per_step": mean_tok_step_p,
                    "prefill_ms": pre_df_p,
                    "decode_s": dec_df_p_s,
                    "decode_tok_per_s": tps_p,
                    "lossless_parity_with_spec_off": dflash_parity_ok,
                    "preview": tok.decode(&ids_df_p[..ids_df_p.len().min(64)])?,
                });

                eprintln!("[bench] 4/5 Running DFlash2 K=7 on CODE ({} toks)...", decode_tokens);
                let t1 = Instant::now();
                let (ids_df_c, _, pre_df_c, steps_c, acc_c) = generate_tokens_sync(
                    &engine, &tok, &mut cache, df_cache.as_mut(), None, &mut p,
                    &code_ids, decode_tokens, 0.0, 1.0, |_| true,
                )?;
                let dec_df_c_s = (t1.elapsed().as_secs_f64() - pre_df_c / 1000.0).max(1e-6);
                let tps_c = (ids_df_c.len().saturating_sub(1)) as f64 / dec_df_c_s;
                let mean_tok_step_c = (ids_df_c.len().saturating_sub(1)) as f64 / steps_c.max(1) as f64;
                dflash_code_json = serde_json::json!({
                    "tokens": ids_df_c.len(),
                    "steps": steps_c,
                    "accepted_drafts": acc_c,
                    "mean_tokens_per_step": mean_tok_step_c,
                    "prefill_ms": pre_df_c,
                    "decode_s": dec_df_c_s,
                    "decode_tok_per_s": tps_c,
                    "preview": tok.decode(&ids_df_c[..ids_df_c.len().min(64)])?,
                });

                eprintln!("[bench] 5/5 Running DFlash2 K=7 on STRUCTURED JSON ({} toks)...", decode_tokens);
                let t2 = Instant::now();
                let (ids_df_s, _, pre_df_s, steps_s, acc_s) = generate_tokens_sync(
                    &engine, &tok, &mut cache, df_cache.as_mut(), None, &mut p,
                    &structured_ids, decode_tokens, 0.0, 1.0, |_| true,
                )?;
                let dec_df_s_s = (t2.elapsed().as_secs_f64() - pre_df_s / 1000.0).max(1e-6);
                let tps_s = (ids_df_s.len().saturating_sub(1)) as f64 / dec_df_s_s;
                let mean_tok_step_s = (ids_df_s.len().saturating_sub(1)) as f64 / steps_s.max(1) as f64;
                dflash_struct_json = serde_json::json!({
                    "tokens": ids_df_s.len(),
                    "steps": steps_s,
                    "accepted_drafts": acc_s,
                    "mean_tokens_per_step": mean_tok_step_s,
                    "prefill_ms": pre_df_s,
                    "decode_s": dec_df_s_s,
                    "decode_tok_per_s": tps_s,
                    "preview": tok.decode(&ids_df_s[..ids_df_s.len().min(64)])?,
                });
            }

            prof_cnt.export_html_dashboard(&html_out).map_err(|e| e.to_string())?;
            prof_cnt.export_jsonl(&jsonl_out).map_err(|e| e.to_string())?;

            let report = serde_json::json!({
                "schema_version": "0.3",
                "model_dir": model_dir.display().to_string(),
                "dflash2_enabled": engine.dflash2.is_some(),
                "profiler_off_vs_counters_parity": prof_parity_ok,
                "profiler_counters_overhead_pct": prof_overhead_pct,
                "spec_off_prose": {
                    "prompt_tokens": prose_ids.len(),
                    "generated_tokens": ids_off.len(),
                    "prefill_ms": pre_off,
                    "decode_tok_per_s": spec_off_tps,
                    "decode_p50_ms": percentile(&step_ms_off, 0.50),
                    "decode_p95_ms": percentile(&step_ms_off, 0.95),
                    "decode_p99_ms": percentile(&step_ms_off, 0.99),
                    "preview": tok.decode(&ids_off)?,
                },
                "dflash2_prose": dflash_prose_json,
                "dflash2_code": dflash_code_json,
                "dflash2_structured": dflash_struct_json,
                "profiler_summary": prof_cnt.summarize(),
            });

            if let Some(parent) = out.parent() { fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
            let pretty = serde_json::to_string_pretty(&report).unwrap();
            fs::write(&out, &pretty).map_err(|e| e.to_string())?;
            println!("{}", pretty);
            if !prof_parity_ok {
                return Err("CRITICAL: profiler off vs counters parity mismatch!".to_string());
            }
            if !dflash_parity_ok {
                return Err("CRITICAL: DFlash2 lossless greedy parity mismatch with target spec-off!".to_string());
            }
            Ok(())
        }
        Cmd::Serve {
            model_dir, lora_dir, dflash2_dir, no_dflash2, no_vision, host, port, served_model_name,
            max_seq_len, gpu_memory_utilization, max_num_seqs, max_chunk_tokens, profiler, sandbox,
            drafter, mtp_k, parallel, ple_placement, jepa_dir, jepa_mode,
            jepa_replay_path, jepa_online_log, jepa_anchor, dory2_loops, dory2_kv_mode,
        } => {
            if dory2_server::is_dory2_model_path(&model_dir) {
                return dory2_server::run_dory2_server(
                    &model_dir,
                    lora_dir.as_deref(),
                    jepa_dir.as_deref(),
                    &jepa_mode,
                    &parallel,
                    &host,
                    port,
                    served_model_name,
                    max_seq_len,
                    max_chunk_tokens,
                    dory2_loops,
                    &dory2_kv_mode,
                )
                .await;
            }
            if nemochonk_server::is_nemochonk_model_dir(&model_dir) {
                if no_vision {
                    std::env::set_var("NEMOCHONK_NO_VISION", "1");
                }
                if no_dflash2 || drafter.eq_ignore_ascii_case("none") {
                    std::env::set_var("NEMOCHONK_NO_MTP", "1");
                }
                return nemochonk_server::run_nemochonk_server(
                    &model_dir,
                    lora_dir.as_deref(),
                    jepa_dir.as_deref(),
                    &jepa_mode,
                    &parallel,
                    &host,
                    port,
                    served_model_name,
                    max_seq_len,
                    gpu_memory_utilization,
                    max_num_seqs,
                    max_chunk_tokens,
                    jepa_replay_path.as_deref(),
                    jepa_online_log,
                    jepa_anchor.as_deref(),
                )
                .await;
            }
            if qwen4_server::is_qwen4_model_dir(&model_dir) {
                let drafter_parsed = parse_drafter(&drafter)?;
                let df_path = match drafter_parsed {
                    Drafter::Dflash2 => resolve_dflash2_dir(&model_dir, &dflash2_dir, no_dflash2),
                    _ => None,
                };
                return qwen4_server::run_qwen4_server(
                    &model_dir,
                    lora_dir.as_deref(),
                    jepa_dir.as_deref(),
                    &jepa_mode,
                    df_path.as_deref(),
                    !no_vision,
                    drafter_parsed == Drafter::Mtp,
                    mtp_k.max(1),
                    &parallel,
                    &ple_placement,
                    &host,
                    port,
                    served_model_name,
                    max_seq_len,
                    gpu_memory_utilization,
                    max_num_seqs,
                    max_chunk_tokens,
                )
                .await;
            }
            let level = ProfilerLevel::from_str_opt(&profiler)?;
            let drafter = parse_drafter(&drafter)?;
            let mtp_k = mtp_k.max(1);
            let sandbox_mode = SandboxMode::from_str_opt(&sandbox)?;
            let sb_status = detect_sandbox_status(sandbox_mode);
            if sandbox_mode == SandboxMode::Strict && (sb_status.landlock_abi <= 0 || !sb_status.seccomp_bpf) {
                return Err(format!(
                    "--sandbox strict requires Linux Landlock + Seccomp-BPF support (detected: {})",
                    sb_status.label
                ));
            }
            eprintln!(
                "[breadgin] Code verifier sandbox: mode={} | isolation={}",
                sandbox_mode.label(),
                sb_status.label
            );
            let df_path = match drafter {
                Drafter::Dflash2 => resolve_dflash2_dir(&model_dir, &dflash2_dir, no_dflash2),
                _ => None,
            };
            let df_opt = df_path.as_deref();
            let mut engine = load_engine_auto(&model_dir, df_opt, !no_vision, max_chunk_tokens, max_seq_len)?;
            if drafter == Drafter::Mtp {
                eprintln!("[breadgin] qwen4 MTP drafter (K={}) — loading after KV sizing", mtp_k);
            }
            let tokenizer = Arc::new(ModelTokenizer::load(&model_dir, engine.eos_token_ids())?);
            let num_slots = max_num_seqs.max(1);
            let (eff_max_seq, total_kv_tokens) =
                engine.compute_auto_kv_capacity(gpu_memory_utilization, num_slots, max_seq_len)?;
            eprintln!(
                "[breadgin] Auto VRAM KV sizing (util={:.2}): max_seq_len={} per slot x {} concurrent slots = {} total KV tokens!",
                gpu_memory_utilization, eff_max_seq, num_slots, total_kv_tokens
            );
            if drafter == Drafter::Mtp {
                engine.load_mtp_drafter(&model_dir, eff_max_seq)?;
                eprintln!("[breadgin] qwen4 MTP drafter loaded from main checkpoint (K={}, max_seq={})", mtp_k, eff_max_seq);
            }
            let prof_dims = engine.profiler_dims()?;
            let prof = Profiler::new(level, model_dir.display().to_string(), 65536, prof_dims);
            let mut pipeline = PipelineEngine::from_engine(engine, num_slots, eff_max_seq)?;
            pipeline.has_mtp = drafter == Drafter::Mtp;
            pipeline.mtp_k = mtp_k;
            let pipeline = Arc::new(pipeline);
            // Family-aware advertised id: honor an explicit --served-model-name,
            // otherwise derive from the loaded family so a qwen4 checkpoint does
            // not advertise GLM ids (GLM default unchanged: "glm-5.3-flash").
            let served_model_name = if served_model_name.is_empty() {
                match pipeline.family_id.as_str() {
                    "qwen4" => "qwen4-35b-a3b".to_string(),
                    _ => "glm-5.3-flash".to_string(),
                }
            } else {
                served_model_name
            };
            eprintln!(
                "[breadgin] Serving model id '{}' (family {})",
                served_model_name, pipeline.family_id
            );
            let dashboard = DashboardHub::start(pipeline.clone(), served_model_name.clone(), eff_max_seq, sandbox_mode);

            let state = ServerState {
                pipeline,
                tokenizer,
                profiler: Arc::new(Mutex::new(prof)),
                dashboard,
                admission: Arc::new(Semaphore::new(num_slots)),
                served_model_name,
                max_seq_len: eff_max_seq,
                sandbox_mode,
            };

            let app = Router::new()
                .route("/", get(root_redirect_handler))
                .route("/dashboard", get(dashboard_handler))
                .route("/api/telemetry", get(telemetry_handler))
                .route("/api/telemetry/reset", post(telemetry_reset_handler))
                .route("/health", get(health_handler))
                .route("/v1/models", get(models_handler))
                .route("/v1/chat/completions", post(chat_completions_handler))
                .route("/v1/code/verify", post(code_verify_handler))
                .route("/v1/completions", post(completions_handler))
                .route("/v1/profiler/summary", get(profiler_summary_handler))
                .route("/v1/profiler/dashboard", get(profiler_dashboard_handler))
                .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
                .with_state(state);

            let addr = format!("{}:{}", host, port);
            let listener = tokio::net::TcpListener::bind(&addr).await.map_err(|e| format!("bind {}: {}", addr, e))?;
            eprintln!(
                "[breadgin] OpenAI-compatible native SM80 pipelined server listening on http://{} (dashboard: http://{}/dashboard | max_seq_len={}, slots={}, total_kv={}, vision={})",
                addr, addr, eff_max_seq, num_slots, total_kv_tokens, !no_vision
            );
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                    eprintln!("[breadgin] Shutdown signal received...");
                })
                .await
                .map_err(|e| format!("server error: {}", e))?;
            Ok(())
        }
    }
}
