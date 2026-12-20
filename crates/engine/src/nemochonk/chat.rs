//! Mistral tekken v15 chat template, reasoning splitter, and tool-call parser
//! for NemoChonk-Nano-95B.
//!
//! Verified byte-for-byte against `mistralai/mistral-common` `InstructTokenizerV15`
//! (`tests/unit/tokens/tokenizers/instruct/test_v15.py`) and NemoChonk's
//! `tekken.json` (`version: "v15"`, `model_settings_builder.reasoning_effort`).
//!
//! Wire format:
//! ```text
//! <s>
//! [SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]                               (optional)
//! [AVAILABLE_TOOLS]{tools_json}[/AVAILABLE_TOOLS]                       (optional)
//! [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]         (optional)
//! [INST]{user}[/INST]{assistant}</s>
//! ```
//! Assistant tool calls (v13/v15 — no `[CALL_ID]`):
//!   `[TOOL_CALLS]{name}[ARGS]{arguments_json}` (repeated per call)
//! Tool results (v13/v15 — raw content, no JSON wrapper):
//!   `[TOOL_RESULTS]{content}[/TOOL_RESULTS]`
//! Assistant reasoning:
//!   `[THINK]{reasoning}[/THINK]{visible_content}`
//!
//! The GLM template in `crate::chat` is untouched.

use crate::chat::ChatMessage;
use crate::nemochonk::vision::{
    load_image_bytes_from_url, preprocess_image_bytes, PreparedPixtralImage,
};
use std::fmt::Write as _;

pub const BOS: &str = "<s>";
pub const EOS: &str = "</s>";
pub const THINK_START: &str = "[THINK]";
pub const THINK_END: &str = "[/THINK]";
pub const TOOL_CALLS_TAG: &str = "[TOOL_CALLS]";
pub const ARGS_TAG: &str = "[ARGS]";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    High,
    Max,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::Low => "low",
            ReasoningEffort::High => "high",
            ReasoningEffort::Max => "max",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "low" => Ok(ReasoningEffort::Low),
            "high" => Ok(ReasoningEffort::High),
            "max" => Ok(ReasoningEffort::Max),
            other => Err(format!("invalid reasoning_effort '{}'", other)),
        }
    }
}

pub struct NemoChonkChatTemplate {
    pub reasoning_effort: Option<ReasoningEffort>,
}

impl Default for NemoChonkChatTemplate {
    fn default() -> Self {
        // Matches tekken.json `model_settings_builder.reasoning_effort.default = "high"`.
        Self {
            reasoning_effort: Some(ReasoningEffort::High),
        }
    }
}

/// Serialize a `serde_json::Value` using Python `json.dumps(..., ensure_ascii=False)`
/// formatting (`", "` between items and `": "` after keys), matching `mistral-common`.
fn json_dumps_py(v: &serde_json::Value, out: &mut String) {
    match v {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            let _ = write!(out, "{}", n);
        }
        serde_json::Value::String(s) => {
            out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()));
        }
        serde_json::Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                json_dumps_py(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()));
                out.push_str(": ");
                json_dumps_py(val, out);
            }
            out.push('}');
        }
    }
}

fn json_dumps_py_str(v: &serde_json::Value) -> String {
    let mut s = String::new();
    json_dumps_py(v, &mut s);
    s
}

impl NemoChonkChatTemplate {
    /// Render an OpenAI-style message list into the exact Mistral tekken v15
    /// prompt string (including BOS).
    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
    ) -> Result<String, String> {
        let (prompt, _) = self.render_inner(messages, tools, None)?;
        Ok(prompt)
    }

    /// Render a conversation that may include OpenAI `image_url` parts, returning
    /// `(rendered_prompt_with_IMG_tags, preprocessed_pixtral_images)`.
    pub fn render_multimodal(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        max_image_size: usize,
        patch_size: usize,
        spatial_merge_size: usize,
    ) -> Result<(String, Vec<PreparedPixtralImage>), String> {
        self.render_inner(
            messages,
            tools,
            Some((max_image_size, patch_size, spatial_merge_size)),
        )
    }

    fn render_inner(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        vision_cfg: Option<(usize, usize, usize)>,
    ) -> Result<(String, Vec<PreparedPixtralImage>), String> {
        let mut out = String::with_capacity(256);
        let mut images: Vec<PreparedPixtralImage> = Vec::new();
        out.push_str(BOS);

        let mut saw_system = false;
        let mut emitted_preamble = false;

        let emit_tools_and_settings = |out: &mut String| -> Result<(), String> {
            if let Some(tools) = tools {
                if !tools.is_empty() {
                    let arr = serde_json::Value::Array(tools.to_vec());
                    out.push_str("[AVAILABLE_TOOLS]");
                    json_dumps_py(&arr, out);
                    out.push_str("[/AVAILABLE_TOOLS]");
                }
            }
            if let Some(effort) = self.reasoning_effort {
                let _ = write!(
                    out,
                    "[MODEL_SETTINGS]{{\"reasoning_effort\": \"{}\"}}[/MODEL_SETTINGS]",
                    effort.as_str()
                );
            }
            Ok(())
        };

        for msg in messages {
            match msg.role.as_str() {
                "system" => {
                    if saw_system {
                        return Err("multiple system messages are not supported".to_string());
                    }
                    if emitted_preamble {
                        return Err("system message must appear before conversation turns".to_string());
                    }
                    saw_system = true;
                    let text = extract_text(&msg.content)?;
                    out.push_str("[SYSTEM_PROMPT]");
                    out.push_str(&text);
                    out.push_str("[/SYSTEM_PROMPT]");
                }
                "user" => {
                    if !emitted_preamble {
                        emit_tools_and_settings(&mut out)?;
                        emitted_preamble = true;
                    }
                    let text = if let Some((max_sz, ps, sm)) = vision_cfg {
                        extract_text_and_images(&msg.content, max_sz, ps, sm, &mut images)?
                    } else {
                        extract_text(&msg.content)?
                    };
                    out.push_str("[INST]");
                    out.push_str(&text);
                    out.push_str("[/INST]");
                }
                "assistant" => {
                    if !emitted_preamble {
                        emit_tools_and_settings(&mut out)?;
                        emitted_preamble = true;
                    }
                    if let Some(rc) = msg.reasoning_content.as_deref() {
                        if !rc.is_empty() {
                            out.push_str(THINK_START);
                            out.push_str(rc);
                            out.push_str(THINK_END);
                        }
                    }
                    let text = extract_text(&msg.content)?;
                    out.push_str(&text);
                    if let Some(tcs) = &msg.tool_calls {
                        for tc in tcs {
                            let fn_obj = tc.get("function").unwrap_or(tc);
                            let name = fn_obj
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default();
                            let args_str = match fn_obj.get("arguments") {
                                Some(serde_json::Value::String(s)) => {
                                    let trimmed = s.trim();
                                    if trimmed.is_empty() {
                                        "{}".to_string()
                                    } else if let Ok(parsed) =
                                        serde_json::from_str::<serde_json::Value>(trimmed)
                                    {
                                        json_dumps_py_str(&parsed)
                                    } else {
                                        s.clone()
                                    }
                                }
                                Some(v) if !v.is_null() => json_dumps_py_str(v),
                                _ => "{}".to_string(),
                            };
                            out.push_str(TOOL_CALLS_TAG);
                            out.push_str(name);
                            out.push_str(ARGS_TAG);
                            out.push_str(&args_str);
                        }
                    }
                    out.push_str(EOS);
                }
                "tool" | "function" => {
                    if !emitted_preamble {
                        emit_tools_and_settings(&mut out)?;
                        emitted_preamble = true;
                    }
                    let text = extract_text(&msg.content)?;
                    out.push_str("[TOOL_RESULTS]");
                    out.push_str(&text);
                    out.push_str("[/TOOL_RESULTS]");
                }
                other => return Err(format!("unsupported message role '{}'", other)),
            }
        }

        if !emitted_preamble {
            emit_tools_and_settings(&mut out)?;
        }

        Ok((out, images))
    }
}

/// Split Mistral tekken v15 assistant output into `(reasoning_content, visible_content)`.
///
/// Handles:
/// - `[THINK]reasoning[/THINK]answer` -> `(Some("reasoning"), "answer")`
/// - Unclosed `[THINK]reasoning` (truncated mid-thought) -> `(Some("reasoning"), "")`
/// - Plain `answer` without `[THINK]` -> `(None, "answer")`
pub fn split_reasoning_v15(raw: &str) -> (Option<String>, String) {
    let trimmed_start = raw.trim_start_matches('\n');
    if let Some(rest) = trimmed_start.strip_prefix(THINK_START) {
        if let Some(end_idx) = rest.find(THINK_END) {
            let thought = rest[..end_idx].to_string();
            let visible = rest[end_idx + THINK_END.len()..].to_string();
            return (Some(thought), visible);
        }
        return (Some(rest.to_string()), String::new());
    }
    (None, raw.to_string())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedV15ToolCall {
    pub name: String,
    pub arguments: String,
}

/// Parse Mistral tekken v13/v15 tool calls from assistant visible output:
/// `{prefix}[TOOL_CALLS]{name}[ARGS]{json}[TOOL_CALLS]{name2}[ARGS]{json2}`
pub fn parse_tool_calls_v15(visible: &str) -> (String, Vec<ParsedV15ToolCall>) {
    let Some(first_pos) = visible.find(TOOL_CALLS_TAG) else {
        return (visible.to_string(), Vec::new());
    };
    let clean_content = visible[..first_pos].to_string();
    let mut calls = Vec::new();
    let mut rest = &visible[first_pos..];
    while let Some(after_tag) = rest.strip_prefix(TOOL_CALLS_TAG) {
        let next_call = after_tag.find(TOOL_CALLS_TAG);
        let segment = match next_call {
            Some(idx) => &after_tag[..idx],
            None => after_tag,
        };
        if let Some(args_pos) = segment.find(ARGS_TAG) {
            let name = segment[..args_pos].trim().to_string();
            let arguments = segment[args_pos + ARGS_TAG.len()..].trim().to_string();
            if !name.is_empty() {
                calls.push(ParsedV15ToolCall { name, arguments });
            }
        }
        rest = match next_call {
            Some(idx) => &after_tag[idx..],
            None => "",
        };
    }
    (clean_content, calls)
}

/// Incremental SSE delta emitted by [`V15StreamParser`] while streaming Mistral Tekken v15
/// assistant output (`[THINK]...[/THINK]content[TOOL_CALLS]name[ARGS]json...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V15StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgs {
        index: usize,
        arguments: String,
    },
}

/// Length (in bytes) of the longest non-empty proper suffix of `s` that is a prefix of ASCII `tag`.
fn partial_tag_suffix_len(s: &str, tag: &str) -> usize {
    let sb = s.as_bytes();
    let tb = tag.as_bytes();
    let max_k = sb.len().min(tb.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if &sb[sb.len() - k..] == &tb[..k] {
            return k;
        }
    }
    0
}

#[derive(Debug)]
enum V15StreamState {
    Start {
        buf: String,
    },
    InThink {
        buf: String,
    },
    InContent {
        buf: String,
    },
    InToolName {
        buf: String,
    },
    InToolArgs {
        index: usize,
        buf: String,
        started_non_ws: bool,
    },
    InToolArgsDiscard {
        buf: String,
    },
}

/// O(1)-amortized incremental parser for Tekken v15 `[THINK]`, visible content, and
/// `[TOOL_CALLS]<name>[ARGS]<json>` streams. Streams tool-call headers and JSON argument
/// deltas live without waiting for EOS.
#[derive(Debug)]
pub struct V15StreamParser {
    state: V15StreamState,
    tool_call_count: usize,
}

impl Default for V15StreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl V15StreamParser {
    pub fn new() -> Self {
        Self {
            state: V15StreamState::Start { buf: String::new() },
            tool_call_count: 0,
        }
    }

    pub fn tool_call_count(&self) -> usize {
        self.tool_call_count
    }

    pub fn push(&mut self, chunk: &str, flush_final: bool) -> Vec<V15StreamDelta> {
        let mut out = Vec::new();
        let mut incoming = chunk;
        loop {
            match &mut self.state {
                V15StreamState::Start { buf } => {
                    if !incoming.is_empty() {
                        buf.push_str(incoming);
                        incoming = "";
                    }
                    let trimmed = buf.trim_start_matches('\n');
                    if let Some(rest) = trimmed.strip_prefix(THINK_START) {
                        let rest = rest.to_string();
                        self.state = V15StreamState::InThink { buf: rest };
                        continue;
                    }
                    if !flush_final && (trimmed.is_empty() || THINK_START.starts_with(trimmed)) {
                        break;
                    }
                    let taken = std::mem::take(buf);
                    self.state = V15StreamState::InContent { buf: taken };
                    continue;
                }
                V15StreamState::InThink { buf } => {
                    if !incoming.is_empty() {
                        buf.push_str(incoming);
                        incoming = "";
                    }
                    if let Some(end_idx) = buf.find(THINK_END) {
                        if end_idx > 0 {
                            out.push(V15StreamDelta::Reasoning(buf[..end_idx].to_string()));
                        }
                        let rest = buf[end_idx + THINK_END.len()..].to_string();
                        self.state = V15StreamState::InContent { buf: rest };
                        continue;
                    }
                    let hold = if flush_final {
                        0
                    } else {
                        partial_tag_suffix_len(buf, THINK_END)
                    };
                    let emit_len = buf.len() - hold;
                    if emit_len > 0 {
                        out.push(V15StreamDelta::Reasoning(buf[..emit_len].to_string()));
                        buf.drain(..emit_len);
                    }
                    break;
                }
                V15StreamState::InContent { buf } => {
                    if !incoming.is_empty() {
                        buf.push_str(incoming);
                        incoming = "";
                    }
                    if let Some(tc_idx) = buf.find(TOOL_CALLS_TAG) {
                        if tc_idx > 0 {
                            out.push(V15StreamDelta::Content(buf[..tc_idx].to_string()));
                        }
                        let rest = buf[tc_idx + TOOL_CALLS_TAG.len()..].to_string();
                        self.state = V15StreamState::InToolName { buf: rest };
                        continue;
                    }
                    let hold = if flush_final {
                        0
                    } else {
                        partial_tag_suffix_len(buf, TOOL_CALLS_TAG)
                    };
                    let emit_len = buf.len() - hold;
                    if emit_len > 0 {
                        out.push(V15StreamDelta::Content(buf[..emit_len].to_string()));
                        buf.drain(..emit_len);
                    }
                    break;
                }
                V15StreamState::InToolName { buf } => {
                    if !incoming.is_empty() {
                        buf.push_str(incoming);
                        incoming = "";
                    }
                    let args_pos = buf.find(ARGS_TAG);
                    let next_tc = buf.find(TOOL_CALLS_TAG);
                    if let Some(ntc) = next_tc {
                        if args_pos.map_or(true, |ap| ntc < ap) {
                            buf.drain(..ntc + TOOL_CALLS_TAG.len());
                            continue;
                        }
                    }
                    if let Some(ap) = args_pos {
                        let name = buf[..ap].trim().to_string();
                        let rest = buf[ap + ARGS_TAG.len()..].to_string();
                        if !name.is_empty() {
                            let index = self.tool_call_count;
                            self.tool_call_count += 1;
                            out.push(V15StreamDelta::ToolCallStart {
                                index,
                                id: format!("callnc{:03}", index),
                                name,
                            });
                            self.state = V15StreamState::InToolArgs {
                                index,
                                buf: rest,
                                started_non_ws: false,
                            };
                        } else {
                            self.state = V15StreamState::InToolArgsDiscard { buf: rest };
                        }
                        continue;
                    }
                    if flush_final {
                        buf.clear();
                    }
                    break;
                }
                V15StreamState::InToolArgsDiscard { buf } => {
                    if !incoming.is_empty() {
                        buf.push_str(incoming);
                        incoming = "";
                    }
                    if let Some(ntc) = buf.find(TOOL_CALLS_TAG) {
                        let rest = buf[ntc + TOOL_CALLS_TAG.len()..].to_string();
                        self.state = V15StreamState::InToolName { buf: rest };
                        continue;
                    }
                    let hold = if flush_final {
                        0
                    } else {
                        partial_tag_suffix_len(buf, TOOL_CALLS_TAG)
                    };
                    let drop_len = buf.len() - hold;
                    if drop_len > 0 {
                        buf.drain(..drop_len);
                    }
                    break;
                }
                V15StreamState::InToolArgs {
                    index,
                    buf,
                    started_non_ws,
                } => {
                    if !incoming.is_empty() {
                        buf.push_str(incoming);
                        incoming = "";
                    }
                    if let Some(ntc) = buf.find(TOOL_CALLS_TAG) {
                        let mut arg = &buf[..ntc];
                        if !*started_non_ws {
                            arg = arg.trim_start();
                        }
                        arg = arg.trim_end();
                        if !arg.is_empty() {
                            out.push(V15StreamDelta::ToolCallArgs {
                                index: *index,
                                arguments: arg.to_string(),
                            });
                        }
                        let rest = buf[ntc + TOOL_CALLS_TAG.len()..].to_string();
                        self.state = V15StreamState::InToolName { buf: rest };
                        continue;
                    }
                    if flush_final {
                        let mut arg = buf.as_str();
                        if !*started_non_ws {
                            arg = arg.trim_start();
                        }
                        arg = arg.trim_end();
                        if !arg.is_empty() {
                            out.push(V15StreamDelta::ToolCallArgs {
                                index: *index,
                                arguments: arg.to_string(),
                            });
                        }
                        buf.clear();
                        break;
                    }
                    if !*started_non_ws {
                        let ws = buf.len() - buf.trim_start().len();
                        if ws > 0 {
                            buf.drain(..ws);
                        }
                    }
                    let hold_tag = partial_tag_suffix_len(buf, TOOL_CALLS_TAG);
                    let mut emit_len = buf.len() - hold_tag;
                    let trimmed_len = buf[..emit_len].trim_end().len();
                    if emit_len - trimmed_len <= 8 {
                        emit_len = trimmed_len;
                    }
                    if emit_len > 0 {
                        *started_non_ws = true;
                        out.push(V15StreamDelta::ToolCallArgs {
                            index: *index,
                            arguments: buf[..emit_len].to_string(),
                        });
                        buf.drain(..emit_len);
                    }
                    break;
                }
            }
        }
        out
    }
}

/// Extract plain text from an OpenAI content field (string or multimodal array).
/// Image parts are rejected: the vision encoder is deferred to Phase 2.
fn extract_text(content: &serde_json::Value) -> Result<String, String> {
    match content {
        serde_json::Value::String(s) => Ok(s.clone()),
        serde_json::Value::Null => Ok(String::new()),
        serde_json::Value::Array(items) => {
            let mut acc = String::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    acc.push_str(s);
                } else if let Some(obj) = item.as_object() {
                    let typ = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match typ {
                        "text" | "" => {
                            if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                                acc.push_str(t);
                            }
                        }
                        other => {
                            return Err(format!(
                                "content type '{}' not supported (vision deferred to Phase 2)",
                                other
                            ))
                        }
                    }
                }
            }
            Ok(acc)
        }
        other => Err(format!("unsupported content value: {}", other)),
    }
}

pub fn format_pixtral_image_tags(wt: usize, ht: usize) -> String {
    let mut s = String::with_capacity((wt * 5 + 11) * ht);
    for r in 0..ht {
        for _ in 0..wt {
            s.push_str("[IMG]");
        }
        if r + 1 < ht {
            s.push_str("[IMG_BREAK]");
        } else {
            s.push_str("[IMG_END]");
        }
    }
    s
}

fn extract_text_and_images(
    v: &serde_json::Value,
    max_image_size: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    images: &mut Vec<PreparedPixtralImage>,
) -> Result<String, String> {
    match v {
        serde_json::Value::Null => Ok(String::new()),
        serde_json::Value::String(s) => Ok(s.clone()),
        serde_json::Value::Array(parts) => {
            let mut acc = String::new();
            for part in parts {
                if let Some(s) = part.as_str() {
                    acc.push_str(s);
                } else if let Some(obj) = part.as_object() {
                    let ty = obj.get("type").and_then(|x| x.as_str()).unwrap_or("");
                    match ty {
                        "text" | "input_text" => {
                            if let Some(t) = obj.get("text").and_then(|x| x.as_str()) {
                                acc.push_str(t);
                            }
                        }
                        "image_url" | "input_image" | "image" => {
                            let url = obj
                                .get("image_url")
                                .and_then(|iu| {
                                    iu.as_str()
                                        .or_else(|| iu.get("url").and_then(|u| u.as_str()))
                                })
                                .or_else(|| obj.get("url").and_then(|u| u.as_str()))
                                .or_else(|| obj.get("image").and_then(|u| u.as_str()))
                                .ok_or_else(|| "image_url part missing url".to_string())?;
                            let raw = load_image_bytes_from_url(url)?;
                            let prep = preprocess_image_bytes(
                                &raw,
                                max_image_size,
                                patch_size,
                                spatial_merge_size,
                            )?;
                            acc.push_str(&format_pixtral_image_tags(prep.wt, prep.ht));
                            images.push(prep);
                        }
                        other => {
                            return Err(format!("unsupported multimodal content part type '{}'", other));
                        }
                    }
                }
            }
            Ok(acc)
        }
        other => Err(format!("unsupported content value: {}", other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn msg(role: &str, content: serde_json::Value) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    #[test]
    fn golden_single_user_turn_no_settings() {
        let t = NemoChonkChatTemplate {
            reasoning_effort: None,
        };
        let out = t
            .render(&[msg("user", json!("How many primes are there below 100?"))], None)
            .unwrap();
        assert_eq!(out, "<s>[INST]How many primes are there below 100?[/INST]");
    }

    #[test]
    fn golden_v15_default_effort_high_even_without_system() {
        // Matches mistral-common test_v15.py `_SHARED_NORMAL_TEXT`
        let t = NemoChonkChatTemplate::default();
        let out = t
            .render(
                &[
                    msg("user", json!("a")),
                    msg("assistant", json!("b")),
                    msg("user", json!("c")),
                    msg("assistant", json!("d")),
                ],
                None,
            )
            .unwrap();
        assert_eq!(
            out,
            r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST]b</s>[INST]c[/INST]d</s>"#
        );
    }

    #[test]
    fn golden_v15_system_then_model_settings_then_inst() {
        // Matches mistral-common test_v15.py `_SYSTEM_TEXT_TEXT`
        let t = NemoChonkChatTemplate {
            reasoning_effort: Some(ReasoningEffort::High),
        };
        let out = t
            .render(&[msg("system", json!("S1")), msg("user", json!("a"))], None)
            .unwrap();
        assert_eq!(
            out,
            r#"<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST]"#
        );
    }

    #[test]
    fn golden_v15_system_tools_settings_order() {
        // Matches mistral-common test_v15.py `_SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_TEXT`
        let t = NemoChonkChatTemplate {
            reasoning_effort: Some(ReasoningEffort::Max),
        };
        let tools = [json!({
            "type": "function",
            "function": {"name": "tool1", "parameters": {}}
        })];
        let out = t
            .render(
                &[msg("system", json!("SYSTEM")), msg("user", json!("a"))],
                Some(&tools),
            )
            .unwrap();
        assert!(
            out.starts_with("<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"),
            "got: {}",
            out
        );
        assert!(
            out.ends_with(
                r#"[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]a[/INST]"#
            ),
            "got: {}",
            out
        );
    }

    #[test]
    fn golden_v15_tool_calls_and_results() {
        // Matches mistral-common test_v15.py `_SHARED_TOOL_CALLS_WITH_TWO_RESULTS_TEXT`
        let t = NemoChonkChatTemplate {
            reasoning_effort: Some(ReasoningEffort::High),
        };
        let mut assistant = msg("assistant", json!("b1b2"));
        assistant.tool_calls = Some(vec![
            json!({
                "id": "call_1",
                "type": "function",
                "function": {"name": "t1", "arguments": "{}"}
            }),
            json!({
                "id": "call_2",
                "type": "function",
                "function": {"name": "t2", "arguments": "{\"city\": \"Paris\"}"}
            }),
        ]);
        let mut r1 = msg("tool", json!("r1"));
        r1.tool_call_id = Some("call_1".to_string());
        let mut r2 = msg("tool", json!("r2"));
        r2.tool_call_id = Some("call_2".to_string());
        let out = t
            .render(&[msg("user", json!("a")), assistant, r1, r2], None)
            .unwrap();
        assert_eq!(
            out,
            r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST]b1b2[TOOL_CALLS]t1[ARGS]{}[TOOL_CALLS]t2[ARGS]{"city": "Paris"}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]"#
        );
    }

    #[test]
    fn golden_v15_think_history_and_output_parsing() {
        let t = NemoChonkChatTemplate {
            reasoning_effort: Some(ReasoningEffort::Low),
        };
        let mut assistant = msg("assistant", json!("42"));
        assistant.reasoning_content = Some("Let me calculate.".to_string());
        let out = t
            .render(
                &[msg("user", json!("Answer?")), assistant, msg("user", json!("Sure?"))],
                None,
            )
            .unwrap();
        assert_eq!(
            out,
            r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Answer?[/INST][THINK]Let me calculate.[/THINK]42</s>[INST]Sure?[/INST]"#
        );

        let (r, v) = split_reasoning_v15("[THINK]step 1\nstep 2[/THINK]Final answer");
        assert_eq!(r.as_deref(), Some("step 1\nstep 2"));
        assert_eq!(v, "Final answer");

        let (r2, v2) = split_reasoning_v15("[THINK]truncated thought");
        assert_eq!(r2.as_deref(), Some("truncated thought"));
        assert_eq!(v2, "");

        let (r3, v3) = split_reasoning_v15("plain answer");
        assert_eq!(r3, None);
        assert_eq!(v3, "plain answer");
    }

    #[test]
    fn parse_v15_tool_calls_single_and_multi() {
        let (clean, calls) = parse_tool_calls_v15(
            r#"Checking weather.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_time[ARGS]{"tz": "CET"}"#,
        );
        assert_eq!(clean, "Checking weather.");
        assert_eq!(
            calls,
            vec![
                ParsedV15ToolCall {
                    name: "get_weather".to_string(),
                    arguments: r#"{"city": "Paris"}"#.to_string(),
                },
                ParsedV15ToolCall {
                    name: "get_time".to_string(),
                    arguments: r#"{"tz": "CET"}"#.to_string(),
                },
            ]
        );
    }

    #[test]
    fn rejects_image_content() {
        let t = NemoChonkChatTemplate {
            reasoning_effort: None,
        };
        let content = json!([
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}
        ]);
        let err = t.render(&[msg("user", content)], None).unwrap_err();
        assert!(err.contains("vision deferred"), "{}", err);
    }

    #[test]
    fn reasoning_effort_parse() {
        assert_eq!(ReasoningEffort::parse("low").unwrap(), ReasoningEffort::Low);
        assert_eq!(ReasoningEffort::parse("high").unwrap(), ReasoningEffort::High);
        assert_eq!(ReasoningEffort::parse("max").unwrap(), ReasoningEffort::Max);
        assert!(ReasoningEffort::parse("medium").is_err());
    }

    #[test]
    fn v15_stream_parser_matches_batch_parser_and_streams_tool_args_incrementally() {
        let cases = [
            "plain answer without thinking or tools",
            "[THINK]step 1\nstep 2[/THINK]final answer",
            "\n\n[THINK]leading newlines[/THINK]hello [TOOL_CALLS]write_file[ARGS]{\"path\":\"a.rs\",\"content\":\"fn main() {}\"}",
            "[THINK]plan[/THINK][TOOL_CALLS]read[ARGS]{\"p\":\"x\"}[TOOL_CALLS]write[ARGS]{\"p\":\"y\",\"emoji\":\"🐔🌙\",\"body\":\"line1\\n  line2\"}",
            "[TOOL_CALLS]tool_a[ARGS]  {\"k\": 1}  [TOOL_CALLS]tool_b[ARGS]{\"k\": 2}\n",
            "[THINK]truncated thinking without closing tag",
            "prefix [TOOL_CALLS]bad_no_args[TOOL_CALLS]good[ARGS]{\"ok\":true}",
        ];

        for raw in cases {
            let (exp_r, exp_vis) = split_reasoning_v15(raw);
            let (exp_content, exp_calls) = parse_tool_calls_v15(&exp_vis);

            // Feed 1 UTF-8 scalar at a time to exercise every possible tag-split boundary.
            let mut parser = V15StreamParser::new();
            let mut got_r = String::new();
            let mut got_c = String::new();
            let mut got_calls: Vec<ParsedV15ToolCall> = Vec::new();
            let mut saw_midstream_arg_delta = false;
            let chars: Vec<char> = raw.chars().collect();
            for (ci, ch) in chars.iter().enumerate() {
                let mut tmp = [0u8; 4];
                let s = ch.encode_utf8(&mut tmp);
                for d in parser.push(s, false) {
                    match d {
                        V15StreamDelta::Reasoning(r) => got_r.push_str(&r),
                        V15StreamDelta::Content(c) => got_c.push_str(&c),
                        V15StreamDelta::ToolCallStart { index, id, name } => {
                            assert_eq!(index, got_calls.len());
                            assert_eq!(id, format!("callnc{:03}", index));
                            got_calls.push(ParsedV15ToolCall {
                                name,
                                arguments: String::new(),
                            });
                        }
                        V15StreamDelta::ToolCallArgs { index, arguments } => {
                            if ci + 1 < chars.len() {
                                saw_midstream_arg_delta = true;
                            }
                            got_calls[index].arguments.push_str(&arguments);
                        }
                    }
                }
            }
            for d in parser.push("", true) {
                match d {
                    V15StreamDelta::Reasoning(r) => got_r.push_str(&r),
                    V15StreamDelta::Content(c) => got_c.push_str(&c),
                    V15StreamDelta::ToolCallStart { index, id, name } => {
                        assert_eq!(index, got_calls.len());
                        assert_eq!(id, format!("callnc{:03}", index));
                        got_calls.push(ParsedV15ToolCall {
                            name,
                            arguments: String::new(),
                        });
                    }
                    V15StreamDelta::ToolCallArgs { index, arguments } => {
                        got_calls[index].arguments.push_str(&arguments);
                    }
                }
            }

            assert_eq!(
                if got_r.is_empty() && exp_r.is_none() {
                    None
                } else {
                    Some(got_r)
                },
                exp_r,
                "reasoning mismatch on {:?}",
                raw
            );
            assert_eq!(got_c, exp_content, "content mismatch on {:?}", raw);
            assert_eq!(got_calls, exp_calls, "tool_calls mismatch on {:?}", raw);
            assert_eq!(parser.tool_call_count(), exp_calls.len());
            if !exp_calls.is_empty() {
                assert!(
                    saw_midstream_arg_delta,
                    "expected live incremental ToolCallArgs before EOS on {:?}",
                    raw
                );
            }
        }
    }

    /// Verify the converted tekken tokenizer (metadata/nemochonk/tokenizer.json)
    /// against the reference check vectors AND verify v15 special tokens encode
    /// to their exact tekken ranks (`[MODEL_SETTINGS]=36`, `[/MODEL_SETTINGS]=37`,
    /// `[THINK]=34`, `[/THINK]=35`, `[ARGS]=32`, `[TOOL_CALLS]=9`).
    #[test]
    #[ignore]
    fn tokenizer_json_roundtrip() {
        let dir = std::env::var("NEMOCHONK_TOKENIZER_DIR").unwrap_or_else(|_| {
            format!("{}/../../metadata/nemochonk", env!("CARGO_MANIFEST_DIR"))
        });
        let tok = tokenizers::Tokenizer::from_file(format!("{}/tokenizer.json", dir))
            .expect("load tokenizer.json");
        assert_eq!(
            tok.get_vocab_size(true),
            262144,
            "vocab size must be 262144 (261144 regular + 1000 special)"
        );

        // Verify v15 control token IDs match tekken.json ranks exactly.
        for (sym, expected_id) in [
            ("<s>", 1u32),
            ("</s>", 2),
            ("[INST]", 3),
            ("[/INST]", 4),
            ("[AVAILABLE_TOOLS]", 5),
            ("[/AVAILABLE_TOOLS]", 6),
            ("[TOOL_RESULTS]", 7),
            ("[/TOOL_RESULTS]", 8),
            ("[TOOL_CALLS]", 9),
            ("[SYSTEM_PROMPT]", 17),
            ("[/SYSTEM_PROMPT]", 18),
            ("[ARGS]", 32),
            ("[THINK]", 34),
            ("[/THINK]", 35),
            ("[MODEL_SETTINGS]", 36),
            ("[/MODEL_SETTINGS]", 37),
        ] {
            let enc = tok.encode(sym, false).unwrap();
            assert_eq!(enc.get_ids(), &[expected_id], "special token {} id mismatch", sym);
        }

        // Verify full v15 prompt encodes cleanly with exact special-token boundaries.
        let tpl = NemoChonkChatTemplate::default();
        let prompt = tpl
            .render(&[msg("system", json!("Hi")), msg("user", json!("Test"))], None)
            .unwrap();
        let ids = tok.encode(prompt.as_str(), false).unwrap();
        assert_eq!(ids.get_ids()[0], 1); // <s>
        assert_eq!(ids.get_ids()[1], 17); // [SYSTEM_PROMPT]
        assert!(ids.get_ids().contains(&36)); // [MODEL_SETTINGS]
        assert!(ids.get_ids().contains(&37)); // [/MODEL_SETTINGS]
        assert_eq!(*ids.get_ids().last().unwrap(), 4); // [/INST]

        let vectors: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(format!("{}/tokenizer_check_vectors.json", dir)).unwrap(),
        )
        .unwrap();

        let mut checked = 0;
        for sample in vectors["samples"].as_array().unwrap() {
            let text = sample["text"].as_str().unwrap();
            let enc = tok.encode(text, false).unwrap();
            let ids: Vec<u32> = enc.get_ids().to_vec();
            if let Some(expected) = sample.get("ids") {
                let expected: Vec<u32> = expected
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                assert_eq!(ids, expected, "encoding mismatch for {:?}", text);
            }
            if let Some(expected) = sample.get("ids_with_special") {
                let expected: Vec<u32> = expected
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                assert_eq!(ids, expected, "special-token encoding mismatch for {:?}", text);
            }
            let decoded = tok.decode(&ids, false).unwrap();
            assert_eq!(decoded, text, "decode round-trip failed for {:?}", text);
            checked += 1;
        }
        println!("tokenizer round-trip + v15 special tokens OK for {} samples", checked);
        assert!(checked >= 15);
    }
}
