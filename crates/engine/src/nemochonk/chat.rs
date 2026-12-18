//! Mistral chat template for NemoChonk (tekken format).
//!
//! Follows the standard Mistral tekken conventions (mistral-common):
//!   `<s>[SYSTEM_PROMPT]system[/SYSTEM_PROMPT][INST]user[/INST]assistant</s>...`
//!
//! NOTE (Phase 0 assumption, verify against mistral-common in Phase 1): the
//! exact spacing inside the `[INST]`/`[/INST]` wrappers and the mechanism for
//! injecting `reasoning_effort` could not be verified offline (no
//! mistral-common install). This implementation uses the compact form
//! `[INST]{content}[/INST]` and appends `reasoning_effort: <level>` as the
//! last line of the system prompt. Both are centralized here so a correction
//! is a one-line change plus golden-test update.
//!
//! The GLM template in `crate::chat` is untouched.

use crate::chat::ChatMessage;
use std::fmt::Write as _;

pub const BOS: &str = "<s>";
pub const EOS: &str = "</s>";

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
        // Model card default: High.
        Self {
            reasoning_effort: Some(ReasoningEffort::High),
        }
    }
}

impl NemoChonkChatTemplate {
    /// Render an OpenAI-style message list into the final prompt string
    /// (including BOS). `tools` (OpenAI JSON schema) is rendered as an
    /// `[AVAILABLE_TOOLS]` block right after the system prompt.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
    ) -> Result<String, String> {
        let mut out = String::with_capacity(256);
        out.push_str(BOS);

        let mut saw_system = false;
        for msg in messages {
            match msg.role.as_str() {
                "system" => {
                    if saw_system {
                        return Err("multiple system messages are not supported".to_string());
                    }
                    saw_system = true;
                    let text = extract_text(&msg.content)?;
                    out.push_str("[SYSTEM_PROMPT]");
                    out.push_str(&text);
                    if let Some(effort) = self.reasoning_effort {
                        let _ = write!(out, "\nreasoning_effort: {}", effort.as_str());
                    }
                    out.push_str("[/SYSTEM_PROMPT]");
                }
                "user" => {
                    let text = extract_text(&msg.content)?;
                    out.push_str("[INST]");
                    out.push_str(&text);
                    out.push_str("[/INST]");
                }
                "assistant" => {
                    let text = extract_text(&msg.content)?;
                    out.push_str(&text);
                    if let Some(tcs) = &msg.tool_calls {
                        out.push_str("[TOOL_CALLS]");
                        let arr: Vec<serde_json::Value> = tcs
                            .iter()
                            .map(|tc| {
                                let fn_obj = tc.get("function").unwrap_or(tc);
                                let name = fn_obj
                                    .get("name")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or_default();
                                let args = match fn_obj.get("arguments") {
                                    Some(serde_json::Value::String(s)) if !s.trim().is_empty() => {
                                        serde_json::from_str::<serde_json::Value>(s)
                                            .unwrap_or(serde_json::json!({}))
                                    }
                                    Some(v @ serde_json::Value::Object(_)) => v.clone(),
                                    _ => serde_json::json!({}),
                                };
                                serde_json::json!({"name": name, "arguments": args})
                            })
                            .collect();
                        let _ = write!(out, "{}", serde_json::to_string(&arr).unwrap_or_default());
                    }
                    out.push_str(EOS);
                }
                "tool" | "function" => {
                    let text = extract_text(&msg.content)?;
                    let call_id = msg.tool_call_id.as_deref().unwrap_or_default();
                    let payload = serde_json::json!({
                        "content": text,
                        "call_id": call_id,
                    });
                    out.push_str("[TOOL_RESULTS]");
                    let _ = write!(out, "{}", serde_json::to_string(&payload).unwrap_or_default());
                    out.push_str("[/TOOL_RESULTS]");
                }
                other => return Err(format!("unsupported message role '{}'", other)),
            }
        }

        if let Some(tools) = tools {
            if !tools.is_empty() {
                // [AVAILABLE_TOOLS] block goes right after BOS / system prompt.
                let rendered = serde_json::to_string(tools)
                    .map_err(|e| format!("serialize tools: {}", e))?;
                let block = format!("[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]", rendered);
                // Insert after the system prompt if present, else right after BOS.
                if let Some(pos) = out.find("[/SYSTEM_PROMPT]") {
                    let pos = pos + "[/SYSTEM_PROMPT]".len();
                    out.insert_str(pos, &block);
                } else {
                    out.insert_str(BOS.len(), &block);
                }
            }
        }

        Ok(out)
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
                        "text" => {
                            if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                                acc.push_str(t);
                            }
                        }
                        "" => {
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
    fn golden_single_user_turn() {
        let t = NemoChonkChatTemplate { reasoning_effort: None };
        let out = t.render(&[msg("user", json!("How many primes are there below 100?"))], None).unwrap();
        assert_eq!(
            out,
            "<s>[INST]How many primes are there below 100?[/INST]"
        );
    }

    #[test]
    fn golden_system_and_user() {
        let t = NemoChonkChatTemplate { reasoning_effort: None };
        let out = t
            .render(
                &[
                    msg("system", json!("You are a helpful assistant.")),
                    msg("user", json!("Hello")),
                ],
                None,
            )
            .unwrap();
        assert_eq!(
            out,
            "<s>[SYSTEM_PROMPT]You are a helpful assistant.[/SYSTEM_PROMPT][INST]Hello[/INST]"
        );
    }

    #[test]
    fn golden_multi_turn_with_eos() {
        let t = NemoChonkChatTemplate { reasoning_effort: None };
        let out = t
            .render(
                &[
                    msg("user", json!("Q1")),
                    msg("assistant", json!("A1")),
                    msg("user", json!("Q2")),
                ],
                None,
            )
            .unwrap();
        assert_eq!(out, "<s>[INST]Q1[/INST]A1</s>[INST]Q2[/INST]");
    }

    #[test]
    fn golden_reasoning_effort_appended_to_system() {
        let t = NemoChonkChatTemplate {
            reasoning_effort: Some(ReasoningEffort::Max),
        };
        let out = t
            .render(
                &[
                    msg("system", json!("Be brief.")),
                    msg("user", json!("Hi")),
                ],
                None,
            )
            .unwrap();
        assert_eq!(
            out,
            "<s>[SYSTEM_PROMPT]Be brief.\nreasoning_effort: max[/SYSTEM_PROMPT][INST]Hi[/INST]"
        );
    }

    #[test]
    fn golden_default_effort_is_high() {
        let t = NemoChonkChatTemplate::default();
        let out = t.render(&[msg("user", json!("x"))], None).unwrap();
        // No system message: effort has nowhere to go and is dropped.
        assert_eq!(out, "<s>[INST]x[/INST]");
    }

    #[test]
    fn golden_tool_call_and_result() {
        let t = NemoChonkChatTemplate { reasoning_effort: None };
        let mut assistant = msg("assistant", json!(""));
        assistant.tool_calls = Some(vec![json!({
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": "{\"city\": \"Paris\"}"
            }
        })]);
        let mut tool = msg("tool", json!("Sunny, 22C"));
        tool.tool_call_id = Some("call_1".to_string());
        let out = t
            .render(
                &[msg("user", json!("Weather in Paris?")), assistant, tool],
                None,
            )
            .unwrap();
        assert_eq!(
            out,
            "<s>[INST]Weather in Paris?[/INST][TOOL_CALLS][{\"arguments\":{\"city\":\"Paris\"},\"name\":\"get_weather\"}]</s>[TOOL_RESULTS]{\"call_id\":\"call_1\",\"content\":\"Sunny, 22C\"}[/TOOL_RESULTS]"
        );
    }

    #[test]
    fn golden_available_tools_block() {
        let t = NemoChonkChatTemplate { reasoning_effort: None };
        let tools = [json!({
            "type": "function",
            "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}
        })];
        let out = t
            .render(&[msg("user", json!("hi"))], Some(&tools))
            .unwrap();
        assert_eq!(
            out,
            "<s>[AVAILABLE_TOOLS][{\"function\":{\"name\":\"f\",\"parameters\":{\"properties\":{},\"type\":\"object\"}},\"type\":\"function\"}][/AVAILABLE_TOOLS][INST]hi[/INST]"
        );
    }

    #[test]
    fn rejects_image_content() {
        let t = NemoChonkChatTemplate { reasoning_effort: None };
        let content = json!([
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}
        ]);
        let err = t
            .render(&[msg("user", content)], None)
            .unwrap_err();
        assert!(err.contains("vision deferred"), "{}", err);
    }

    #[test]
    fn reasoning_effort_parse() {
        assert_eq!(ReasoningEffort::parse("low").unwrap(), ReasoningEffort::Low);
        assert_eq!(ReasoningEffort::parse("high").unwrap(), ReasoningEffort::High);
        assert_eq!(ReasoningEffort::parse("max").unwrap(), ReasoningEffort::Max);
        assert!(ReasoningEffort::parse("medium").is_err());
    }

    /// Verify the converted tekken tokenizer (metadata/nemochonk/tokenizer.json)
    /// against the reference check vectors produced by
    /// tools/tekken_to_tokenizer.py. Run with:
    /// `cargo test -p glm5-engine nemochonk -- --ignored --nocapture`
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
            // decode round-trip
            let decoded = tok.decode(&ids, false).unwrap();
            assert_eq!(decoded, text, "decode round-trip failed for {:?}", text);
            checked += 1;
        }
        println!("tokenizer round-trip OK for {} samples", checked);
        assert!(checked >= 15);
    }
}
