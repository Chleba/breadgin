use crate::qwen4_tokenizer::Qwen4Tokenizer;
use crate::config::VisionConfig;
use crate::vision::{load_image_source, prepare_image_bytes, PreparedImage};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use tokenizers::Tokenizer;

static NEXT_TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: serde_json::Value,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

/// Map of `function_name -> (arg_name -> JSON schema type)` used to preserve string arguments cleanly.
pub type ToolArgTypes = HashMap<String, HashMap<String, String>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ParsedToolCall {
    pub fn to_openai_json(&self) -> serde_json::Value {
        serde_json::json!({
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            }
        })
    }

    pub fn to_openai_delta_json(&self, index: usize) -> serde_json::Value {
        serde_json::json!({
            "index": index,
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            }
        })
    }
}

pub struct Glm5Tokenizer {
    inner: Tokenizer,
    pub eos_ids: Vec<i32>,
}

impl Glm5Tokenizer {
    pub fn load(model_dir: &Path, eos_ids: Vec<i32>) -> Result<Self, String> {
        let tok_path = model_dir.join("tokenizer.json");
        let inner = Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("failed to load tokenizer {}: {}", tok_path.display(), e))?;
        Ok(Self { inner, eos_ids })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| format!("encode error: {}", e))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    pub fn decode(&self, ids: &[i32]) -> Result<String, String> {
        let u32_ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.inner
            .decode(&u32_ids, false)
            .map_err(|e| format!("decode error: {}", e))
    }

    pub fn is_eos(&self, id: i32) -> bool {
        self.eos_ids.contains(&id)
    }
}

/// Family-agnostic tokenizer handle: GLM (HF `tokenizers` crate) or qwen4
/// (tiktoken-format byte-level BPE + chat encoding protocol).
pub enum ModelTokenizer {
    Glm(Glm5Tokenizer),
    Qwen4(Qwen4Tokenizer),
}

impl ModelTokenizer {
    /// Load by model-dir shape: `tiktoken.model` present -> qwen4, else the
    /// GLM `tokenizer.json`.
    pub fn load(model_dir: &Path, eos_ids: Vec<i32>) -> Result<Self, String> {
        if model_dir.join("tiktoken.model").is_file() {
            Ok(Self::Qwen4(Qwen4Tokenizer::load(model_dir, eos_ids)?))
        } else {
            Ok(Self::Glm(Glm5Tokenizer::load(model_dir, eos_ids)?))
        }
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
        match self {
            Self::Glm(t) => t.encode(text),
            Self::Qwen4(t) => t.encode(text, false),
        }
    }

    pub fn decode(&self, ids: &[i32]) -> Result<String, String> {
        match self {
            Self::Glm(t) => t.decode(ids),
            Self::Qwen4(t) => t.decode(ids),
        }
    }

    pub fn is_eos(&self, id: i32) -> bool {
        match self {
            Self::Glm(t) => t.is_eos(id),
            Self::Qwen4(t) => t.is_eos(id),
        }
    }

    /// True when backed by the qwen4 tiktoken tokenizer (real qwen4
    /// checkpoints). Synth qwen4 fixtures ship the GLM-style tokenizer.json
    /// and keep the GLM prompt path.
    pub fn is_qwen4(&self) -> bool {
        matches!(self, Self::Qwen4(_))
    }

    /// Qwen4 chat protocol (segments with per-segment special-token handling).
    /// GLM uses `format_chat_prompt_full` + `encode` instead.
    pub fn encode_chat_qwen4(
        &self,
        messages: &[ChatMessage],
        reasoning_effort: Option<&str>,
        add_generation_prompt: bool,
    ) -> Result<(Vec<i32>, String), String> {
        match self {
            Self::Qwen4(t) => t.encode_chat(messages, reasoning_effort, add_generation_prompt),
            Self::Glm(_) => Err("qwen4 chat encoding requires the qwen4 tokenizer".to_string()),
        }
    }
}

/// Extract per-function argument schema types from OpenAI `tools` definitions.
pub fn extract_tool_arg_types(tools: Option<&[serde_json::Value]>) -> ToolArgTypes {
    let mut map: ToolArgTypes = HashMap::new();
    let Some(tools) = tools else {
        return map;
    };
    for t in tools {
        let fn_obj = t.get("function").unwrap_or(t);
        let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let mut props_map = HashMap::new();
        if let Some(props) = fn_obj
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (k, v) in props {
                if let Some(ty) = v.get("type").and_then(|t| t.as_str()) {
                    props_map.insert(k.clone(), ty.to_string());
                }
            }
        }
        map.insert(name.to_string(), props_map);
    }
    map
}

/// Validate and format text-only messages using the pinned GLM-5.3-Flash chat_template.jinja rules.
pub fn format_chat_prompt(
    messages: &[ChatMessage],
    reasoning_effort: Option<&str>,
    enable_thinking: bool,
) -> Result<String, String> {
    let (prompt, _) =
        format_chat_prompt_full(messages, None, None, reasoning_effort, enable_thinking, None)?;
    Ok(prompt)
}

/// Validate and format multimodal (text + images) messages without tools.
pub fn format_chat_prompt_multimodal(
    messages: &[ChatMessage],
    reasoning_effort: Option<&str>,
    enable_thinking: bool,
    vision_cfg: Option<&VisionConfig>,
) -> Result<(String, Vec<PreparedImage>), String> {
    format_chat_prompt_full(messages, None, None, reasoning_effort, enable_thinking, vision_cfg)
}

/// Normalize OpenAI / coding-agent `reasoning_effort` values (case-insensitive) to GLM-5.3's native
/// `chat_template.jinja` levels (`"Low"`, `"High"`, `"Max"`) plus effective `enable_thinking`.
///
/// Mapping:
/// - `"none"` / `"off"` / `"disabled"` / `"false"` / `"0"` -> `("Low", false)` (disables thinking)
/// - `"minimal"` / `"low"` -> `("Low", enable_thinking)`
/// - `"medium"` / `"med"` / `"moderate"` / `"high"` -> `("High", enable_thinking)`
/// - `"xhigh"` / `"extra_high"` / `"max"` / `"maximum"` / `"auto"` / `"default"` / `""` / `None` -> `("Max", enable_thinking)`
/// - Any other unknown value falls back to `"Max"` (matching `chat_template.jinja` line 2).
pub fn normalize_reasoning_effort(
    reasoning_effort: Option<&str>,
    enable_thinking: bool,
) -> (&'static str, bool) {
    let norm = reasoning_effort
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    match norm.as_str() {
        "none" | "off" | "disabled" | "false" | "0" => ("Low", false),
        "minimal" | "low" => ("Low", enable_thinking),
        "medium" | "med" | "moderate" | "high" => ("High", enable_thinking),
        "xhigh" | "extra_high" | "extra-high" | "max" | "maximum" | "auto" | "default" | "" => {
            ("Max", enable_thinking)
        }
        _ => ("Max", enable_thinking),
    }
}

/// Full GLM-5.3-Flash chat template formatter supporting text, images, OpenAI `tools`,
/// `tool_choice`, assistant `tool_calls` history, and grouped `role == "tool"` observations.
pub fn format_chat_prompt_full(
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    tool_choice: Option<&serde_json::Value>,
    reasoning_effort: Option<&str>,
    enable_thinking: bool,
    vision_cfg: Option<&VisionConfig>,
) -> Result<(String, Vec<PreparedImage>), String> {
    let (effort, effective_thinking) = normalize_reasoning_effort(reasoning_effort, enable_thinking);

    let mut out = String::new();
    let mut prepared_images: Vec<PreparedImage> = Vec::new();
    out.push_str("[gMASK]<sop><|system|>Reasoning Effort: ");
    out.push_str(effort);

    let tool_choice_none = tool_choice
        .and_then(|v| v.as_str())
        .map(|s| s == "none")
        .unwrap_or(false);

    if let Some(tool_list) = tools {
        if !tool_list.is_empty() && !tool_choice_none {
            out.push_str("<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for tool in tool_list {
                let fn_obj = tool.get("function").unwrap_or(tool);
                if fn_obj
                    .get("defer_loading")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                {
                    continue;
                }
                if let Some(obj) = fn_obj.as_object() {
                    let mut filtered = serde_json::Map::new();
                    for (k, v) in obj {
                        if k != "defer_loading" && k != "strict" {
                            filtered.insert(k.clone(), v.clone());
                        }
                    }
                    let serialized = serde_json::to_string(&serde_json::Value::Object(filtered))
                        .map_err(|e| format!("serialize tool json: {}", e))?;
                    out.push_str(&serialized);
                    out.push('\n');
                }
            }
            out.push_str("</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>");

            if let Some(tc) = tool_choice {
                if tc.as_str() == Some("required") {
                    out.push_str("\nYou MUST invoke at least one tool call in your response.");
                } else if let Some(forced_name) = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                {
                    out.push_str(&format!(
                        "\nYou MUST call the function `{}` in your response.",
                        forced_name
                    ));
                }
            }
        }
    }

    let mut idx = 0usize;
    while idx < messages.len() {
        let m = &messages[idx];
        match m.role.as_str() {
            "system" | "developer" => {
                let text = extract_content_multimodal(&m.content, vision_cfg, &mut prepared_images)?;
                out.push_str("<|system|>");
                out.push_str(&text);
                idx += 1;
            }
            "user" => {
                let text = extract_content_multimodal(&m.content, vision_cfg, &mut prepared_images)?;
                out.push_str("<|user|>");
                out.push_str(&text);
                idx += 1;
            }
            "assistant" => {
                let text = extract_content_multimodal(&m.content, vision_cfg, &mut prepared_images)?;
                out.push_str("<|assistant|>");
                let mut visible_body = text.as_str();
                if let Some(rc) = &m.reasoning_content {
                    // Strip any legacy synthetic status banners if present in prior chat history
                    let cleaned: String = rc
                        .lines()
                        .filter(|l| {
                            let t = l.trim_start();
                            !t.starts_with("[Deep Synthesis]") && !t.starts_with("[Self-Verify]")
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    out.push_str("<think>");
                    out.push_str(cleaned.trim_start_matches('\n'));
                    out.push_str("</think>");
                } else if let Some(end_pos) = text.find("</think>") {
                    let think_part = &text[..end_pos];
                    let think_inner = think_part
                        .rsplit_once("<think>")
                        .map(|(_, r)| r)
                        .unwrap_or(think_part);
                    out.push_str("<think>");
                    out.push_str(think_inner);
                    out.push_str("</think>");
                    visible_body = &text[end_pos + "</think>".len()..];
                } else {
                    out.push_str("<think></think>");
                }
                let trimmed = visible_body.trim();
                if !trimmed.is_empty() {
                    out.push_str(trimmed);
                }
                if let Some(tcs) = &m.tool_calls {
                    for tc in tcs {
                        format_history_tool_call(tc, &mut out)?;
                    }
                }
                idx += 1;
            }
            "tool" | "function" => {
                // Group consecutive `tool` messages under ONE `<|observation|>` (exact chat_template.jinja!)
                let block_start = idx;
                while idx < messages.len()
                    && (messages[idx].role == "tool" || messages[idx].role == "function")
                {
                    idx += 1;
                }
                let block_end = idx;
                out.push_str("<|observation|>");

                // Reorder tool responses to match preceding assistant's tool_calls IDs when unambiguous
                let prev_tcs = if block_start > 0 && messages[block_start - 1].role == "assistant" {
                    messages[block_start - 1].tool_calls.as_deref()
                } else {
                    None
                };

                let mut emitted_indices: Vec<usize> = Vec::with_capacity(block_end - block_start);
                if let Some(tcs) = prev_tcs {
                    let tc_ids: Vec<Option<&str>> = tcs
                        .iter()
                        .map(|tc| tc.get("id").and_then(|v| v.as_str()))
                        .collect();
                    let all_have_ids = !tc_ids.is_empty() && tc_ids.iter().all(|x| x.is_some());
                    if all_have_ids {
                        let mut matched: Vec<usize> = Vec::new();
                        let mut used = vec![false; block_end - block_start];
                        for want_id in tc_ids.into_iter().flatten() {
                            for (rel, msg) in messages[block_start..block_end].iter().enumerate() {
                                if !used[rel] && msg.tool_call_id.as_deref() == Some(want_id) {
                                    used[rel] = true;
                                    matched.push(block_start + rel);
                                    break;
                                }
                            }
                        }
                        if matched.len() == block_end - block_start {
                            emitted_indices = matched;
                        }
                    }
                }
                if emitted_indices.is_empty() {
                    emitted_indices.extend(block_start..block_end);
                }

                for mi in emitted_indices {
                    let tm = &messages[mi];
                    let text = extract_content_multimodal(&tm.content, vision_cfg, &mut prepared_images)?;
                    out.push_str("<tool_response>");
                    out.push_str(&text);
                    out.push_str("</tool_response>");
                }
            }
            other => return Err(format!("unsupported message role '{}'", other)),
        }
    }

    out.push_str("<|assistant|>");
    if effective_thinking {
        out.push_str("<think>");
    } else {
        out.push_str("<think></think>");
    }
    Ok((out, prepared_images))
}

fn format_history_tool_call(tc: &serde_json::Value, out: &mut String) -> Result<(), String> {
    let fn_obj = tc.get("function").unwrap_or(tc);
    let name = fn_obj
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "assistant tool_call missing function.name".to_string())?;
    out.push_str("<tool_call>");
    out.push_str(name);

    if let Some(raw_args) = fn_obj.get("arguments") {
        let parsed_map: Option<serde_json::Map<String, serde_json::Value>> = match raw_args {
            serde_json::Value::Object(m) => Some(m.clone()),
            serde_json::Value::String(s) if !s.trim().is_empty() => {
                serde_json::from_str::<serde_json::Value>(s)
                    .ok()
                    .and_then(|v| v.as_object().cloned())
            }
            _ => None,
        };
        if let Some(args_map) = parsed_map {
            for (k, v) in args_map {
                out.push_str("<arg_key>");
                out.push_str(&k);
                out.push_str("</arg_key><arg_value>");
                if let Some(s) = v.as_str() {
                    out.push_str(s);
                } else {
                    out.push_str(&serde_json::to_string(&v).unwrap_or_default());
                }
                out.push_str("</arg_value>");
            }
        }
    }
    out.push_str("</tool_call>");
    Ok(())
}

fn extract_content_multimodal(
    val: &serde_json::Value,
    vision_cfg: Option<&VisionConfig>,
    images_out: &mut Vec<PreparedImage>,
) -> Result<String, String> {
    match val {
        serde_json::Value::String(s) => Ok(s.clone()),
        serde_json::Value::Array(items) => {
            let mut acc = String::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    acc.push_str(s);
                } else if let Some(obj) = item.as_object() {
                    let typ = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match typ {
                        "text" => {
                            if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                                acc.push_str(t);
                            }
                        }
                        "image" | "image_url" => {
                            let vcfg = vision_cfg.ok_or_else(|| {
                                "image input received, but vision encoder is disabled or missing in checkpoint".to_string()
                            })?;
                            let url = obj
                                .get("image_url")
                                .and_then(|v| v.get("url").and_then(|u| u.as_str()).or_else(|| v.as_str()))
                                .or_else(|| obj.get("url").and_then(|v| v.as_str()))
                                .or_else(|| obj.get("image").and_then(|v| v.as_str()))
                                .ok_or_else(|| "image content block missing image_url.url / url field".to_string())?;
                            let raw_bytes = load_image_source(url)?;
                            let prep = prepare_image_bytes(&raw_bytes, vcfg)?;
                            acc.push_str("<|begin_of_image|>");
                            for _ in 0..prep.num_tokens {
                                acc.push_str("<|image|>");
                            }
                            acc.push_str("<|end_of_image|>");
                            images_out.push(prep);
                        }
                        "video" | "video_url" | "audio" | "audio_url" | "input_audio" => {
                            return Err(format!(
                                "multimodal content type '{}' is not yet supported (images + text are supported)",
                                typ
                            ));
                        }
                        other => {
                            return Err(format!("unsupported content block type '{}'", other));
                        }
                    }
                } else {
                    return Err("invalid content array element".to_string());
                }
            }
            Ok(acc)
        }
        serde_json::Value::Null => Ok(String::new()),
        _ => Err("unsupported message content format".to_string()),
    }
}

/// Split generated assistant text into (optional reasoning_content, visible content) on `</think>`.
pub fn split_reasoning(raw: &str, started_with_think: bool) -> (Option<String>, String) {
    if !started_with_think {
        return (None, raw.to_string());
    }
    if let Some(pos) = raw.find("</think>") {
        let r = raw[..pos].trim().to_string();
        let c = raw[pos + "</think>".len()..].trim().to_string();
        (Some(r), c)
    } else {
        (Some(raw.trim().to_string()), String::new())
    }
}

fn next_tool_call_id() -> String {
    let seq = NEXT_TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    format!("call_{:08x}{:04x}", ts & 0xffff_ffff, seq & 0xffff)
}

/// Parse one inner `<tool_call>...</tool_call>` XML body into a `ParsedToolCall`.
pub fn parse_single_tool_call_body(body: &str, arg_types: &ToolArgTypes) -> Option<ParsedToolCall> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Fallback: if model emitted a raw JSON object `{"name":..., "arguments":...}` inside <tool_call>
    if trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if let Some(name) = val.get("name").and_then(|v| v.as_str()) {
                let args = match val.get("arguments") {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                    None => "{}".to_string(),
                };
                return Some(ParsedToolCall {
                    id: next_tool_call_id(),
                    name: name.to_string(),
                    arguments: args,
                });
            }
        }
    }

    // Standard GLM-5.3 XML format: `{fn_name}<arg_key>k</arg_key><arg_value>v</arg_value>...`
    let (name_raw, mut rest) = match trimmed.find("<arg_key>") {
        Some(pos) => (&trimmed[..pos], &trimmed[pos..]),
        None => (trimmed, ""),
    };
    let name = name_raw.trim();
    if name.is_empty() {
        return None;
    }

    let fn_schema = arg_types.get(name);
    let mut args_map = serde_json::Map::new();
    while let Some(k_start) = rest.find("<arg_key>") {
        let after_k = &rest[k_start + "<arg_key>".len()..];
        let Some(k_end) = after_k.find("</arg_key>") else {
            break;
        };
        let key = after_k[..k_end].trim().to_string();
        let after_k_close = &after_k[k_end + "</arg_key>".len()..];
        let Some(v_start) = after_k_close.find("<arg_value>") else {
            break;
        };
        let after_v = &after_k_close[v_start + "<arg_value>".len()..];
        let (val_str, next_rest) = match after_v.find("</arg_value>") {
            Some(v_end) => (&after_v[..v_end], &after_v[v_end + "</arg_value>".len()..]),
            None => (after_v, ""),
        };

        let is_schema_string = fn_schema
            .and_then(|m| m.get(&key))
            .map(|t| t == "string")
            .unwrap_or(false);
        let json_val = if is_schema_string {
            serde_json::Value::String(val_str.to_string())
        } else {
            let vt = val_str.trim();
            if vt.is_empty() {
                serde_json::Value::String(String::new())
            } else if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(vt) {
                parsed
            } else {
                serde_json::Value::String(val_str.to_string())
            }
        };
        args_map.insert(key, json_val);
        rest = next_rest;
    }

    let arguments = serde_json::to_string(&serde_json::Value::Object(args_map))
        .unwrap_or_else(|_| "{}".to_string());
    Some(ParsedToolCall {
        id: next_tool_call_id(),
        name: name.to_string(),
        arguments,
    })
}

/// Extract all `<tool_call>...</tool_call>` blocks from visible assistant text.
/// Returns `(remaining_visible_content, parsed_tool_calls)`.
pub fn parse_tool_calls(visible: &str, arg_types: &ToolArgTypes) -> (String, Vec<ParsedToolCall>) {
    let mut clean = String::new();
    let mut calls = Vec::new();
    let mut rest = visible;

    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after_open = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after_open.find("</tool_call>") {
            let body = &after_open[..end];
            if let Some(tc) = parse_single_tool_call_body(body, arg_types) {
                calls.push(tc);
            }
            rest = &after_open[end + "</tool_call>".len()..];
        } else {
            // Unclosed <tool_call> (e.g. hit max_tokens): best-effort parse
            if let Some(tc) = parse_single_tool_call_body(after_open, arg_types) {
                calls.push(tc);
            }
            rest = "";
            break;
        }
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, call: ParsedToolCall },
}

/// Incremental streaming parser for `<think>...</think>`, normal text, and `<tool_call>...</tool_call>`.
/// Guarantees partial tags (`</think>`, `<tool_call>`) never leak into emitted SSE `delta.content` chunks.
pub struct StreamToolParser {
    in_think: bool,
    in_tool_call: bool,
    parse_tools: bool,
    buf: String,
    tool_buf: String,
    tool_count: usize,
    arg_types: ToolArgTypes,
}

impl StreamToolParser {
    pub fn new(started_in_think: bool, parse_tools: bool, arg_types: ToolArgTypes) -> Self {
        Self {
            in_think: started_in_think,
            in_tool_call: false,
            parse_tools,
            buf: String::new(),
            tool_buf: String::new(),
            tool_count: 0,
            arg_types,
        }
    }

    pub fn tool_calls_emitted(&self) -> usize {
        self.tool_count
    }

    fn trailing_partial_tag_len(s: &str, tag: &str) -> usize {
        let max_check = (tag.len() - 1).min(s.len());
        for len in (1..=max_check).rev() {
            if s.is_char_boundary(s.len() - len) && s.ends_with(&tag[..len]) {
                return len;
            }
        }
        0
    }

    pub fn push(&mut self, delta: &str) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if delta.is_empty() {
            return events;
        }
        if self.in_tool_call {
            self.tool_buf.push_str(delta);
        } else {
            self.buf.push_str(delta);
        }

        loop {
            if self.in_think {
                if let Some(pos) = self.buf.find("</think>") {
                    let r = self.buf[..pos].to_string();
                    let rem = self.buf[pos + "</think>".len()..].to_string();
                    self.buf = rem;
                    self.in_think = false;
                    if !r.is_empty() {
                        events.push(StreamEvent::Reasoning(r));
                    }
                    continue;
                }
                let hold = Self::trailing_partial_tag_len(&self.buf, "</think>");
                let emit_len = self.buf.len() - hold;
                if emit_len > 0 {
                    let r = self.buf[..emit_len].to_string();
                    self.buf = self.buf[emit_len..].to_string();
                    events.push(StreamEvent::Reasoning(r));
                }
                break;
            }

            if self.in_tool_call {
                if let Some(pos) = self.tool_buf.find("</tool_call>") {
                    let body = self.tool_buf[..pos].to_string();
                    let rem = self.tool_buf[pos + "</tool_call>".len()..].to_string();
                    self.tool_buf.clear();
                    self.in_tool_call = false;
                    if let Some(call) = parse_single_tool_call_body(&body, &self.arg_types) {
                        let idx = self.tool_count;
                        self.tool_count += 1;
                        events.push(StreamEvent::ToolCall { index: idx, call });
                    }
                    if !rem.is_empty() {
                        self.buf.push_str(&rem);
                        continue;
                    }
                }
                break;
            }

            if !self.parse_tools {
                if !self.buf.is_empty() {
                    let c = std::mem::take(&mut self.buf);
                    events.push(StreamEvent::Content(c));
                }
                break;
            }

            if let Some(pos) = self.buf.find("<tool_call>") {
                let c = self.buf[..pos].to_string();
                let rem = self.buf[pos + "<tool_call>".len()..].to_string();
                self.buf.clear();
                self.in_tool_call = true;
                self.tool_buf = rem;
                if !c.is_empty() {
                    events.push(StreamEvent::Content(c));
                }
                continue;
            }

            let hold = Self::trailing_partial_tag_len(&self.buf, "<tool_call>");
            let emit_len = self.buf.len() - hold;
            if emit_len > 0 {
                let c = self.buf[..emit_len].to_string();
                self.buf = self.buf[emit_len..].to_string();
                events.push(StreamEvent::Content(c));
            }
            break;
        }

        events
    }

    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if self.in_think {
            if !self.buf.is_empty() {
                events.push(StreamEvent::Reasoning(std::mem::take(&mut self.buf)));
            }
        } else if self.in_tool_call {
            let body = std::mem::take(&mut self.tool_buf);
            self.in_tool_call = false;
            if let Some(call) = parse_single_tool_call_body(&body, &self.arg_types) {
                let idx = self.tool_count;
                self.tool_count += 1;
                events.push(StreamEvent::ToolCall { index: idx, call });
            }
        } else if !self.buf.is_empty() {
            events.push(StreamEvent::Content(std::mem::take(&mut self.buf)));
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_prompt_formatting_and_reordering() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer"}
                    }
                }
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: serde_json::json!("Check main.rs and lib.rs"),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: serde_json::Value::Null,
                reasoning_content: Some("Need to read both files.".into()),
                tool_calls: Some(vec![
                    serde_json::json!({"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"main.rs\",\"limit\":50}"}}),
                    serde_json::json!({"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"lib.rs\"}"}}),
                ]),
                tool_call_id: None,
                name: None,
            },
            // Intentionally reversed order vs tool_calls to test chat_template reordering
            ChatMessage {
                role: "tool".into(),
                content: serde_json::json!("LIB_CONTENT"),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("c2".into()),
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: serde_json::json!("MAIN_CONTENT"),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("c1".into()),
                name: None,
            },
        ];

        let (prompt, imgs) =
            format_chat_prompt_full(&msgs, Some(&tools), None, Some("high"), true, None).unwrap();
        assert!(imgs.is_empty());
        assert!(prompt.contains("<tools>\n"));
        assert!(prompt.contains("<tool_call>read_file<arg_key>limit</arg_key><arg_value>50</arg_value><arg_key>path</arg_key><arg_value>main.rs</arg_value></tool_call>")
            || prompt.contains("<tool_call>read_file<arg_key>path</arg_key><arg_value>main.rs</arg_value><arg_key>limit</arg_key><arg_value>50</arg_value></tool_call>"));
        // Single <|observation|> and reordered MAIN before LIB
        assert_eq!(prompt.matches("<|observation|>").count(), 1);
        assert!(prompt.contains("<|observation|><tool_response>MAIN_CONTENT</tool_response><tool_response>LIB_CONTENT</tool_response>"));
    }

    #[test]
    fn test_tool_call_parser_schema_and_streaming() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "grep_search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "max_hits": {"type": "integer"},
                        "case_sensitive": {"type": "boolean"}
                    }
                }
            }
        })];
        let arg_types = extract_tool_arg_types(Some(&tools));
        let raw = "Thinking...<think_inner></think>Checking code.<tool_call>grep_search<arg_key>pattern</arg_key><arg_value>42</arg_value><arg_key>max_hits</arg_key><arg_value>10</arg_value><arg_key>case_sensitive</arg_key><arg_value>true</arg_value></tool_call><tool_call>list_dir</tool_call>";

        let (r, v) = split_reasoning(raw, true);
        assert_eq!(r.as_deref(), Some("Thinking...<think_inner>"));
        let (clean, calls) = parse_tool_calls(&v, &arg_types);
        assert_eq!(clean, "Checking code.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "grep_search");
        let parsed_args: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        // Schema says pattern is "string" -> "42" stays string, while max_hits is 10 and case_sensitive is true!
        assert_eq!(parsed_args["pattern"], serde_json::json!("42"));
        assert_eq!(parsed_args["max_hits"], serde_json::json!(10));
        assert_eq!(parsed_args["case_sensitive"], serde_json::json!(true));
        assert_eq!(calls[1].name, "list_dir");
        assert_eq!(calls[1].arguments, "{}");

        // Feed 1 char at a time to StreamToolParser and verify exact equivalence!
        let mut sp = StreamToolParser::new(true, true, arg_types);
        let mut s_reason = String::new();
        let mut s_content = String::new();
        let mut s_calls = Vec::new();
        for ch in raw.chars() {
            let mut tmp = [0u8; 4];
            let s = ch.encode_utf8(&mut tmp);
            for ev in sp.push(s) {
                match ev {
                    StreamEvent::Reasoning(x) => s_reason.push_str(&x),
                    StreamEvent::Content(x) => s_content.push_str(&x),
                    StreamEvent::ToolCall { call, .. } => s_calls.push(call),
                }
            }
        }
        for ev in sp.finish() {
            match ev {
                StreamEvent::Reasoning(x) => s_reason.push_str(&x),
                StreamEvent::Content(x) => s_content.push_str(&x),
                StreamEvent::ToolCall { call, .. } => s_calls.push(call),
            }
        }
        assert_eq!(s_reason, "Thinking...<think_inner>");
        assert_eq!(s_content, "Checking code.");
        assert_eq!(s_calls.len(), 2);
        assert_eq!(s_calls[0].name, "grep_search");
        assert_eq!(s_calls[0].arguments, calls[0].arguments);
        assert_eq!(s_calls[1].name, "list_dir");
    }

    #[test]
    fn test_reasoning_effort_and_developer_role() {
        assert_eq!(normalize_reasoning_effort(Some("none"), true), ("Low", false));
        assert_eq!(normalize_reasoning_effort(Some("OFF"), true), ("Low", false));
        assert_eq!(normalize_reasoning_effort(Some("minimal"), true), ("Low", true));
        assert_eq!(normalize_reasoning_effort(Some("Low"), true), ("Low", true));
        assert_eq!(normalize_reasoning_effort(Some("medium"), true), ("High", true));
        assert_eq!(normalize_reasoning_effort(Some("HIGH"), true), ("High", true));
        assert_eq!(normalize_reasoning_effort(Some("xhigh"), true), ("Max", true));
        assert_eq!(normalize_reasoning_effort(Some("max"), true), ("Max", true));
        assert_eq!(normalize_reasoning_effort(None, true), ("Max", true));

        let msgs = vec![
            ChatMessage {
                role: "developer".into(),
                content: serde_json::json!("Be concise."),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: serde_json::json!("Hi"),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        ];
        let (p_med, _) = format_chat_prompt_full(&msgs, None, None, Some("medium"), true, None).unwrap();
        assert!(p_med.starts_with("[gMASK]<sop><|system|>Reasoning Effort: High<|system|>Be concise.<|user|>Hi<|assistant|><think>"));
        let (p_none, _) = format_chat_prompt_full(&msgs, None, None, Some("none"), true, None).unwrap();
        assert!(p_none.starts_with("[gMASK]<sop><|system|>Reasoning Effort: Low<|system|>Be concise.<|user|>Hi<|assistant|><think></think>"));
    }
}
