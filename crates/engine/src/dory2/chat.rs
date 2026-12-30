//! Exact Dory 2.0 ChatML prompt renderer matching NVIDIA's `chat_template.jinja`.
//!
//! Special token IDs (from `tokenizer_config.json`):
//! - `1`:  BOS
//! - `10`: `<|im_start|>`
//! - `11`: `<|im_end|>` (EOS / PAD)
//! - `12`: `<think>`
//! - `13`: `</think>`
//! - `14`: `<tool_call>`
//! - `15`: `</tool_call>`
//! - `16`: `<tool_response>`
//! - `17`: `</tool_response>`

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const DORY2_IM_START_ID: u32 = 10;
pub const DORY2_IM_END_ID: u32 = 11;
pub const DORY2_THINK_START_ID: u32 = 12;
pub const DORY2_THINK_END_ID: u32 = 13;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dory2ToolCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dory2Message {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<Dory2ToolCall>,
}

#[derive(Debug, Clone)]
pub struct Dory2ChatOptions {
    pub enable_thinking: bool,
    /// When true, appends `\n\n{reasoning effort: efficient}` to the last user message.
    pub medium_effort: bool,
    /// Matches official template default (`true`); set `false` for interleaved multi-turn thinking.
    pub truncate_history_thinking: bool,
    pub add_generation_prompt: bool,
}

impl Default for Dory2ChatOptions {
    fn default() -> Self {
        Self {
            enable_thinking: true,
            medium_effort: false,
            truncate_history_thinking: true,
            add_generation_prompt: true,
        }
    }
}

fn render_tools_xml(tools: &[Value]) -> String {
    let mut out = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for tool in tools {
        let f = tool.get("function").unwrap_or(tool);
        let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
        out.push_str("\n<function>\n<name>");
        out.push_str(name);
        out.push_str("</name>");
        if let Some(desc) = f.get("description").and_then(|v| v.as_str()) {
            out.push_str("\n<description>");
            out.push_str(desc.trim());
            out.push_str("</description>");
        }
        if let Some(params) = f.get("parameters") {
            out.push_str("\n<parameters>");
            if let Some(props) = params.get("properties").and_then(|v| v.as_object()) {
                for (pname, pval) in props {
                    out.push_str("\n<parameter>\n<name>");
                    out.push_str(pname);
                    out.push_str("</name>");
                    if let Some(t) = pval.get("type").and_then(|v| v.as_str()) {
                        out.push_str("\n<type>");
                        out.push_str(t);
                        out.push_str("</type>");
                    }
                    if let Some(d) = pval.get("description").and_then(|v| v.as_str()) {
                        out.push_str("\n<description>");
                        out.push_str(d.trim());
                        out.push_str("</description>");
                    }
                    if let Some(en) = pval.get("enum") {
                        out.push_str("\n<enum>");
                        out.push_str(&en.to_string());
                        out.push_str("</enum>");
                    }
                    out.push_str("\n</parameter>");
                }
            }
            if let Some(req) = params.get("required") {
                out.push_str("\n<required>");
                out.push_str(&req.to_string());
                out.push_str("</required>");
            }
            out.push_str("\n</parameters>");
        }
        out.push_str("\n</function>");
    }
    out.push_str(
        "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n\
</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n\
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
- Required parameters MUST be specified\n\
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
</IMPORTANT>",
    );
    out
}

/// Render messages into the exact string expected by `Dory2.0-4B` (`chat_template.jinja`).
pub fn render_dory2_chat(
    messages: &[Dory2Message],
    tools: &[Value],
    opts: &Dory2ChatOptions,
) -> String {
    let mut out = String::new();

    let (sys_msg, loop_messages): (&str, &[Dory2Message]) =
        if messages.first().map(|m| m.role.as_str()) == Some("system") {
            (messages[0].content.as_str(), &messages[1..])
        } else {
            ("", messages)
        };

    let last_user_idx = loop_messages
        .iter()
        .enumerate()
        .rev()
        .find(|(_, m)| m.role == "user")
        .map(|(i, _)| i);

    // System header (always emitted in Dory2's template, even if empty)
    out.push_str("<|im_start|>system\n");
    out.push_str(sys_msg);
    if !tools.is_empty() {
        if !sys_msg.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&render_tools_xml(tools));
    }
    out.push_str("<|im_end|>\n");

    for (idx, msg) in loop_messages.iter().enumerate() {
        match msg.role.as_str() {
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&msg.content);
                if Some(idx) == last_user_idx && opts.medium_effort {
                    out.push_str("\n\n{reasoning effort: efficient}");
                }
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let is_prior = last_user_idx.map(|u| idx < u).unwrap_or(false);
                let strip_think = opts.truncate_history_thinking && is_prior;
                out.push_str("<|im_start|>assistant\n");
                if !msg.tool_calls.is_empty() {
                    if !strip_think {
                        if let Some(rc) = &msg.reasoning_content {
                            if !rc.is_empty() {
                                out.push_str("<think>\n");
                                out.push_str(rc.trim());
                                out.push_str("\n</think>");
                            }
                        }
                        if !msg.content.trim().is_empty() {
                            out.push_str(msg.content.trim());
                            out.push('\n');
                        }
                    } else {
                        let visible = strip_think_tags(&msg.content);
                        out.push_str("<think></think>");
                        if !visible.is_empty() {
                            out.push_str(visible);
                            out.push('\n');
                        }
                    }
                    for tc in &msg.tool_calls {
                        out.push_str("<tool_call>\n<function=");
                        out.push_str(&tc.name);
                        out.push_str(">\n");
                        if let Some(obj) = tc.arguments.as_object() {
                            for (k, v) in obj {
                                out.push_str("<parameter=");
                                out.push_str(k);
                                out.push_str(">\n");
                                if let Some(s) = v.as_str() {
                                    out.push_str(s);
                                } else {
                                    out.push_str(&v.to_string());
                                }
                                out.push_str("\n</parameter>\n");
                            }
                        }
                        out.push_str("</function>\n</tool_call>\n");
                    }
                    out.push_str("<|im_end|>\n");
                } else {
                    if !strip_think {
                        if let Some(rc) = &msg.reasoning_content {
                            if !rc.is_empty() {
                                out.push_str("<think>\n");
                                out.push_str(rc.trim());
                                out.push_str("\n</think>");
                            }
                        }
                        out.push_str(msg.content.trim());
                    } else {
                        let visible = strip_think_tags(&msg.content);
                        if msg.reasoning_content.is_some()
                            || (msg.content.contains("<think>") && msg.content.contains("</think>"))
                        {
                            out.push_str("<think></think>");
                        }
                        out.push_str(visible.trim());
                    }
                    out.push_str("<|im_end|>\n");
                }
            }
            "tool" => {
                let prev_is_tool = idx > 0 && loop_messages[idx - 1].role == "tool";
                let next_is_tool =
                    idx + 1 < loop_messages.len() && loop_messages[idx + 1].role == "tool";
                if !prev_is_tool {
                    out.push_str("<|im_start|>user\n");
                }
                out.push_str("<tool_response>\n");
                out.push_str(&msg.content);
                out.push_str("\n</tool_response>\n");
                if !next_is_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            other => {
                out.push_str("<|im_start|>");
                out.push_str(other);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if opts.add_generation_prompt {
        if opts.enable_thinking {
            out.push_str("<|im_start|>assistant\n<think>\n");
        } else {
            out.push_str("<|im_start|>assistant\n<think></think>");
        }
    }
    out
}

fn strip_think_tags(s: &str) -> &str {
    if let Some(pos) = s.rfind("</think>") {
        &s[pos + "</think>".len()..]
    } else if let Some(pos) = s.find("<think>") {
        &s[..pos]
    } else {
        s
    }
}

/// Split raw assistant completion text (generated after `<think>\n`) into `(reasoning, content)`.
pub fn split_dory2_reasoning(raw: &str, thinking_started: bool) -> (Option<String>, String) {
    if let Some(pos) = raw.find("</think>") {
        let r = raw[..pos].trim().to_string();
        let c = raw[pos + "</think>".len()..].trim_start_matches('\n').to_string();
        let r_opt = if r.is_empty() { None } else { Some(r) };
        (r_opt, c)
    } else if thinking_started {
        (Some(raw.trim().to_string()), String::new())
    } else {
        (None, raw.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_single_turn_thinking_and_efficient_effort() {
        let msgs = vec![Dory2Message {
            role: "user".into(),
            content: "What is 2+2?".into(),
            reasoning_content: None,
            tool_calls: vec![],
        }];
        let s = render_dory2_chat(&msgs, &[], &Dory2ChatOptions::default());
        assert_eq!(
            s,
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );

        let eff = render_dory2_chat(
            &msgs,
            &[],
            &Dory2ChatOptions {
                medium_effort: true,
                ..Default::default()
            },
        );
        assert!(eff.contains("What is 2+2?\n\n{reasoning effort: efficient}<|im_end|>"));

        let no_think = render_dory2_chat(
            &msgs,
            &[],
            &Dory2ChatOptions {
                enable_thinking: false,
                ..Default::default()
            },
        );
        assert!(no_think.ends_with("<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn split_reasoning_parses_close_tag() {
        let (r, c) = split_dory2_reasoning("step 1\n</think>\n4", true);
        assert_eq!(r.as_deref(), Some("step 1"));
        assert_eq!(c, "4");
    }
}
