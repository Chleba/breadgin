#!/usr/bin/env bash
# Layering guard: the HTTP server crate (crates/server) must stay
# model-family-agnostic. It may talk to the engine only through its public
# API (BreadginEngine accessors, PipelineEngine, telemetry, profiler) — never
# reach into model-family internals:
#   - family config type names (RootConfig / TextConfig / VisionConfig fields)
#   - family config field names (text_config, layer_types, hc_mult, ...)
#   - GLM weight-name strings / family ids / architecture strings
# Pragmatic rule: substring scan over crates/server/src. Engine-internal and
# dashboard-generic references (e.g. pipeline.tc.n_routed_experts) are allowed.
set -u
cd "$(dirname "$0")/.."

FORBIDDEN=(
  "RootConfig"
  "TextConfig"
  "text_config"
  "layer_types"
  "mlp_layer_types"
  "hc_mult"
  "qk_rope_head_dim"
  "linear_attention"
  "deepseek_sparse_attention"
  "model.language_model"
  "self_attn"
  "e_score_correction_bias"
  "Glm5ForCausalLM"
  "model_type"
)

fail=0
for tok in "${FORBIDDEN[@]}"; do
  hits=$(grep -rn --include='*.rs' -F "$tok" crates/server/src || true)
  if [ -n "$hits" ]; then
    echo "LAYERING VIOLATION: crates/server references model-family internal '$tok':"
    echo "$hits"
    fail=1
  fi
done

if [ "$fail" -ne 0 ]; then
  echo ""
  echo "check_model_layering: FAIL — server crate must not reference model-family internals."
  echo "Route family-specific knowledge through engine public accessors instead."
  exit 1
fi

echo "check_model_layering: OK — crates/server is free of model-family internals."
