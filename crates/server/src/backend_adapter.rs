//! Thin GLM-5.3-Flash adapter implementing `infer_kit::backend::InferenceBackend`.
//!
//! This ~150-line adapter is all that is needed to connect ANY custom inference engine
//! (different model architecture or different GPU/accelerator hardware) to `infer-kit`'s
//! `-think`, `-pro`, `-verify`, hardened sandbox, and live orchestration telemetry!

use breadgin_engine::chat::{
    format_chat_prompt_full, normalize_reasoning_effort, parse_tool_calls, split_reasoning,
    ChatMessage, ModelTokenizer, ToolArgTypes,
};
use breadgin_engine::model::SamplingParams;
use breadgin_engine::pipeline::{PipelineEngine, PrefillReady, SlotLease};
use breadgin_engine::vision::PreparedImage;
use infer_kit::backend::{
    BackendMessage, GenOutput, GenParams, InferenceBackend, ParsedToolCalls, PrefillMeta,
    ToolCallInfo,
};
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub fn chat_to_backend_messages(messages: &[ChatMessage]) -> Vec<BackendMessage> {
    messages
        .iter()
        .map(|m| BackendMessage {
            role: m.role.clone(),
            content: m.content.clone(),
            reasoning_content: m.reasoning_content.clone(),
            tool_calls: m.tool_calls.clone(),
            tool_call_id: m.tool_call_id.clone(),
            name: m.name.clone(),
        })
        .collect()
}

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

pub struct PreparedBreadginPrompt {
    pub ids: Vec<i32>,
    pub images: Vec<PreparedImage>,
}

pub struct BreadginBackend<'a> {
    pub pipeline: &'a Arc<PipelineEngine>,
    pub tokenizer: &'a Arc<ModelTokenizer>,
    pub tools: Option<&'a [serde_json::Value]>,
    pub tool_choice: Option<&'a serde_json::Value>,
    pub arg_types: &'a ToolArgTypes,
}

impl<'a> InferenceBackend for BreadginBackend<'a> {
    type Slot = SlotLease;
    type PreparedPrompt = PreparedBreadginPrompt;
    type PrefillState = PrefillReady;

    fn max_seq_per_slot(&self) -> usize {
        self.pipeline.max_seq_per_slot
    }

    fn normalize_effort(&self, raw_effort: Option<&str>, thinking: bool) -> (&'static str, bool) {
        normalize_reasoning_effort(raw_effort, thinking)
    }

    fn prepare_prompt(
        &self,
        messages: &[BackendMessage],
        raw_effort: Option<&str>,
        enable_thinking: bool,
    ) -> Result<Self::PreparedPrompt, String> {
        let chat_msgs = backend_to_chat_messages(messages);
        let (prompt_str, images) = format_chat_prompt_full(
            &chat_msgs,
            self.tools,
            self.tool_choice,
            raw_effort,
            enable_thinking,
            self.pipeline.vision_cfg.as_ref(),
        )?;
        let ids = self.tokenizer.encode(&prompt_str)?;
        Ok(PreparedBreadginPrompt { ids, images })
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

    fn split_reasoning(&self, raw: &str, started_in_think: bool) -> (Option<String>, String) {
        split_reasoning(raw, started_in_think)
    }

    fn parse_tool_calls(&self, visible: &str) -> ParsedToolCalls {
        let (clean_content, calls) = parse_tool_calls(visible, self.arg_types);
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

    fn acquire_slot(&self, prompt: &Self::PreparedPrompt, prefer_spec: bool) -> Self::Slot {
        self.pipeline.acquire_slot_for_prompt(&prompt.ids, prefer_spec)
    }

    fn try_acquire_extra_slot(&self) -> Option<Self::Slot> {
        self.pipeline.try_acquire_extra_slot()
    }

    fn slot_id(&self, slot: &Self::Slot) -> usize {
        slot.meta.slot_id
    }

    fn prefill_only(
        &self,
        slot: &mut Self::Slot,
        prompt: &Self::PreparedPrompt,
        want_spec: bool,
        save_ckpt: bool,
    ) -> Result<(Self::PrefillState, PrefillMeta), String> {
        let pre = self.pipeline.prefill_only_multimodal(
            slot,
            &prompt.ids,
            prompt.images.clone(),
            want_spec,
            save_ckpt,
        )?;
        let meta = PrefillMeta {
            cached_tokens: pre.cached_tokens,
            has_images: pre.has_images,
            has_spec: pre.has_dflash,
        };
        Ok((pre, meta))
    }

    fn clone_slot_prefix(
        &self,
        src: &Self::Slot,
        dst: &mut Self::Slot,
        prompt: &Self::PreparedPrompt,
        meta: &PrefillMeta,
        save_dst_ckpt0: bool,
    ) -> Result<(), String> {
        self.pipeline.clone_slot_prefix(src, dst, true)?;
        if save_dst_ckpt0 && !meta.has_images && prompt.ids.len() >= 32 {
            if self.pipeline.save_snapshot(dst.meta.slot_id, 0).is_ok() {
                dst.cache_state.ckpt_tokens[0] = prompt.ids.clone();
                dst.cache_state.ckpt_has_dflash[0] = meta.has_spec;
            }
        }
        Ok(())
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
        let out = self.pipeline.generate_slot_with_params(
            slot,
            &prompt.ids,
            prompt.images.clone(),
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
        self.pipeline.telemetry.deep_requests.fetch_add(1, Ordering::Relaxed);
    }

    fn record_deep_candidate(&self) {
        self.pipeline.telemetry.deep_candidates_run.fetch_add(1, Ordering::Relaxed);
    }

    fn record_deep_consensus_skip(&self) {
        self.pipeline.telemetry.deep_consensus_skips.fetch_add(1, Ordering::Relaxed);
    }

    fn record_deep_refinement(&self) {
        self.pipeline.telemetry.deep_refinements.fetch_add(1, Ordering::Relaxed);
    }
}
