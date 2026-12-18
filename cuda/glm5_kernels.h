#ifndef GLM5_KERNELS_H
#define GLM5_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* glm5_cublas_handle_t;
typedef void* glm5_stream_t;
typedef void* glm5_event_t;
typedef void* glm5_graph_exec_t;

// Device, stream, CUDA Graph & memory management
int glm5_get_device_count(int* count);
int glm5_set_device(int device);
int glm5_sync_device(void);
int glm5_mem_get_info(size_t* free_bytes, size_t* total_bytes);
int glm5_malloc(void** ptr, size_t bytes);
int glm5_free(void* ptr);
int glm5_malloc_host(void** ptr, size_t bytes);
int glm5_free_host(void* ptr);
int glm5_memset_zero(void* ptr, size_t bytes);
int glm5_memcpy_h2d(void* dst, const void* src, size_t bytes);
int glm5_memcpy_d2h(void* dst, const void* src, size_t bytes);
int glm5_memcpy_d2d(void* dst, const void* src, size_t bytes);
int glm5_memcpy_h2d_async(void* dst, const void* src, size_t bytes);
int glm5_memcpy_d2h_async(void* dst, const void* src, size_t bytes);
int glm5_memcpy_d2d_async(void* dst, const void* src, size_t bytes);
int glm5_memcpy_peer(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes);
int glm5_memcpy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, glm5_stream_t stream);

int glm5_stream_create(glm5_stream_t* stream);
int glm5_stream_destroy(glm5_stream_t stream);
int glm5_stream_sync(glm5_stream_t stream);
int glm5_set_stream(glm5_stream_t stream);
glm5_stream_t glm5_get_stream(void);

int glm5_event_create(glm5_event_t* ev);
int glm5_event_destroy(glm5_event_t ev);
int glm5_event_record(glm5_event_t ev, glm5_stream_t stream);
int glm5_stream_wait_event(glm5_stream_t stream, glm5_event_t ev);

int glm5_graph_begin_capture(glm5_stream_t stream);
int glm5_graph_end_capture_instantiate(glm5_stream_t stream, glm5_graph_exec_t* exec_out);
int glm5_graph_launch(glm5_graph_exec_t exec, glm5_stream_t stream);
int glm5_graph_exec_destroy(glm5_graph_exec_t exec);

// cuBLAS handle per device (for sm_80 BF16 Tensor Core GEMMs)
int glm5_cublas_create(glm5_cublas_handle_t* handle);
int glm5_cublas_destroy(glm5_cublas_handle_t handle);
int glm5_cublas_set_stream(glm5_cublas_handle_t handle, glm5_stream_t stream);

// Embedding lookup: embed_table [V, D] (BF16), tokens [S] (i32) -> out [S, D] (BF16)
int glm5_embedding_bf16(const void* embed_table, const int32_t* d_tokens, void* out, int S, int D);

// Linear projections (row-major): Y [M, N] = X [M, K] @ W [N, K]^T
// Uses roofline-tuned bf16_v2 GEMV for M==1 (~1.46 TB/s) and cuBLAS BF16 Tensor Core GEMM for M>=2!
int glm5_linear_bf16(glm5_cublas_handle_t handle, const void* X, const void* W, void* Y, int M, int N, int K);
int glm5_linear_bf16_to_f32(glm5_cublas_handle_t handle, const void* X, const void* W, float* Y, int M, int N, int K);
int glm5_linear_f32_wbf16_to_f32(const float* X, const void* W_bf16, float* Y, int M, int N, int K);

// Single-expert W4A16 ops (kept for prefill buckets / unit tests)
int glm5_w4a16_gate_up_swiglu(
    const void* X_bf16,
    const int32_t* W_gate_packed, const void* W_gate_scale_bf16,
    const int32_t* W_up_packed,   const void* W_up_scale_bf16,
    void* out_bf16,
    int M, int N_inter, int K, float swiglu_limit);

int glm5_w4a16_gemv_accum(
    const void* X_bf16,
    const int32_t* W_packed, const void* W_scale_bf16,
    const float* weights_f32,
    float* Y_f32,
    int M, int N, int K);

int glm5_w4a16_expert_tokens_accum(
    const void* X_bf16,
    const int32_t* d_tok_indices,
    const float* d_tok_weights,
    int n_tok,
    const int32_t* W_gate_packed, const void* W_gate_scale_bf16,
    const int32_t* W_up_packed,   const void* W_up_scale_bf16,
    const int32_t* W_down_packed, const void* W_down_scale_bf16,
    void* scratch_inter_bf16,
    float* Y_f32,
    int hidden_size, int moe_inter_size, float swiglu_limit);

// Marlin-interleaved load-time GPU repacking for sm_80 mma.sync.m16n8k16 W4A16 (same byte size!)
// W_in: [N, K/8] i32 -> W_out: [N/16, K/128, 2, 32] uint4
// S_in_bf16: [N, K/128] bf16 -> S_out_f16: [N/16, K/128, 16] f16
int glm5_repack_w4a16_marlin(
    const int32_t* W_in, const void* S_in_bf16,
    void* W_out, void* S_out_f16,
    int N, int K);

// MARLIN-REPACKED NATIVE sm_80 TENSOR CORE (mma.sync.m16n8k16) W4A16 MoE (~1 TB/s!)
// Deduplicates active experts on GPU, runs fused gate+up+SwiGLU and weighted down_proj accum.
// 100% static grid -> zero host syncs -> 100% CUDA-Graph captureable!
// scratch_x_f16:        [8, hidden_size] FP16
// scratch_dedup_i32:    [1 + 64 + 64 + 512 + 512] = 1153 i32
// scratch_dedup_w:      [512] f32
// scratch_inter_f16:    [64, 8, moe_inter_size] FP16 (2 MiB)
// scratch_partials_f32: [8, 8, hidden_size] F32 (1 MiB, enables 100% bit-deterministic reduction without atomicAdd!)
int glm5_moe_w4a16_marlin_gpu(
    const void* X_bf16,                // [S, hidden_size]
    const int32_t* d_topk_idx,         // [S, topk]
    const float* d_topk_w,             // [S, topk]
    const void* const* d_gate_p_ptrs,  // [288] repacked Marlin uint4*
    const void* const* d_gate_s_ptrs,  // [288] repacked BF16 scales*
    const void* const* d_up_p_ptrs,    // [288]
    const void* const* d_up_s_ptrs,    // [288]
    const void* const* d_down_p_ptrs,  // [288]
    const void* const* d_down_s_ptrs,  // [288]
    void* scratch_x_f16,
    int32_t* scratch_dedup_i32,
    float* scratch_dedup_w,
    void* scratch_inter_f16,
    float* scratch_partials_f32,
    float* Y_f32,                      // [S, hidden_size] F32
    int S, int topk, int hidden_size, int moe_inter_size, float swiglu_limit);

// Legacy non-repacked W4A16 GPU-all (kept for reference/fallback)
int glm5_moe_w4a16_gpu_all(
    const void* X_bf16,                // [S, hidden_size]
    const int32_t* d_topk_idx,         // [S, topk]
    const float* d_topk_w,             // [S, topk]
    const void* const* d_gate_p_ptrs,  // [288] device array of const int32_t*
    const void* const* d_gate_s_ptrs,  // [288] device array of const bf16*
    const void* const* d_up_p_ptrs,    // [288]
    const void* const* d_up_s_ptrs,    // [288]
    const void* const* d_down_p_ptrs,  // [288]
    const void* const* d_down_s_ptrs,  // [288]
    void* scratch_inter_bf16,          // [S, topk, moe_inter_size] BF16
    float* Y_f32,                      // [S, hidden_size] F32 (zeroed inside)
    int S, int topk, int hidden_size, int moe_inter_size, float swiglu_limit);

// Norms & activations
int glm5_rmsnorm_bf16(const void* x, const void* weight, void* out, int M, int D, float eps);
int glm5_rmsnorm_gated_bf16(const void* x, const void* gate, const void* weight, void* out, int M, int num_heads, int head_dim, float eps);
int glm5_layernorm_bf16(const void* x, const void* weight, const void* bias, void* out, int M, int D, float eps);
int glm5_clamped_swiglu_bf16(const void* gate, const void* up, void* out, int n_elems, float limit);
int glm5_clamped_swiglu_fused_bf16(const void* gate_up, void* out, int S, int inter, float limit);
int glm5_swiglu_bf16(const void* gate, const void* up, void* out, int n_elems);
int glm5_split_2d_bf16(const void* src, void* out_a, void* out_b, int S, int dim_a, int dim_b);
int glm5_split_fgb_bf16(const void* fgb_in, void* f_out, void* g_out, void* b_out, int S, int hd, int h);
int glm5_dsa_split_norm_bf16(
    const void* in_proj,
    const void* q_a_ln_w, const void* kv_a_ln_w,
    const void* idx_k_ln_w, const void* idx_k_ln_b,
    void* q_resid_out, void* kv_a_norm_out, void* idx_k_out, void* idx_gate_out, void* idx_w_out,
    int S, int q_rank, int kv_rank, int id, int ih, float rms_eps, float ln_eps);
int glm5_add_bf16(const void* a, const void* b, void* out, int n_elems);
int glm5_add_f32_bf16_to_bf16(const float* a_f32, const void* b_bf16, void* out_bf16, int n_elems);

// mHC (Manifold-Constrained Hyper-Connections, hc_mult=4)
int glm5_mhc_expand_bf16(const void* x_bf16, void* streams_bf16, int S, int H, int D);
int glm5_mhc_head_mean_bf16(const void* streams_bf16, void* out_bf16, int S, int H, int D);
int glm5_mhc_pre_norm(
    glm5_cublas_handle_t handle,
    const void* streams_bf16,
    const void* fn_bf16,
    const float* base_f32,
    const float* scale_f32,
    const void* norm_weight_bf16,
    float* scratch_flat_f32,
    float* scratch_mix_f32,
    float* post_f32,
    float* comb_f32,
    void* collapsed_bf16,
    void* normed_bf16,
    int S, int H, int D, float rms_eps, float hc_eps, int sinkhorn_iters);
int glm5_mhc_pre(
    const void* streams_bf16,
    const void* fn_bf16,
    const float* base_f32,
    const float* scale_f32,
    float* scratch_flat_f32,
    float* scratch_mix_f32,
    float* post_f32,
    float* comb_f32,
    void* collapsed_bf16,
    int S, int H, int D, float rms_eps, float hc_eps, int sinkhorn_iters);
int glm5_mhc_combine(
    const void* residual_bf16,
    const void* sublayer_bf16,
    const float* post_f32,
    const float* comb_f32,
    void* out_streams_bf16,
    int S, int H, int D);

// Linear Attention (KDA)
int glm5_causal_conv1d_silu_bf16(
    const void* x_in_bf16,
    const void* weight_bf16,
    void* conv_state_bf16,
    void* x_out_bf16,
    int S, int C, int K);

// Speculative conv1d: reads conv_state WITHOUT mutating it, writes per-step snapshots to conv_hist [S, C, K]
int glm5_causal_conv1d_silu_spec_bf16(
    const void* x_in_bf16,
    const void* weight_bf16,
    const void* conv_state_in_bf16,
    void* conv_hist_out_bf16,
    void* x_out_bf16,
    int S, int C, int K);

// Speculative conv1d with GPU-resident prev_accept scalar (CUDA Graph compatible, 0 host commit copies!):
// If *d_prev_accept > 0, commits conv_hist[*d_prev_accept - 1] -> conv_state first, then steps S new tokens into conv_hist[0..S-1].
int glm5_causal_conv1d_silu_spec_d_bf16(
    const void* x_in_bf16,
    const void* weight_bf16,
    void* conv_state_bf16,
    void* conv_hist_bf16,
    const int32_t* d_prev_accept,
    void* x_out_bf16,
    int S, int C, int K);

// Fused 3-way Q/K/V causal conv1d + SiLU from fused [S, 3*C] projection output!
int glm5_causal_conv1d_silu_qkv_bf16(
    const void* qkv_in_bf16,
    const void* w_q, const void* w_k, const void* w_v,
    void* st_q, void* st_k, void* st_v,
    void* q_out, void* k_out, void* v_out,
    int S, int C, int K);

int glm5_causal_conv1d_silu_qkv_spec_d_bf16(
    const void* qkv_in_bf16,
    const void* w_q, const void* w_k, const void* w_v,
    void* st_q, void* st_k, void* st_v,
    void* hist_q, void* hist_k, void* hist_v,
    const int32_t* d_prev_accept,
    void* q_out, void* k_out, void* v_out,
    int S, int C, int K);

// Fused 5-buffer KDA pending save (replaces 5 D2D memcpy calls per KDA layer -> saves 136 launches/step!)
int glm5_kda_save_pending(
    const void* q_in, const void* k_in, const void* v_in,
    const float* g_in, const float* beta_in,
    void* pq_out, void* pk_out, void* pv_out,
    float* pg_out, float* pbeta_out,
    int S, int qkv_dim, int num_heads);

int glm5_kda_forget_beta(
    const void* fg_raw_bf16,
    const float* dt_bias_f32,
    const float* A_log_f32,
    const void* b_raw_bf16,
    float* g_out_f32,
    float* beta_out_f32,
    int S, int H, int D, float lower_bound);

int glm5_kda_recurrent(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32,
    void* out_bf16,
    int S, int H, int D);

// Speculative KDA recurrent:
// 1. Replays `prev_accept` pending tokens (if > 0) into `state_committed` (mutating it)
// 2. Steps `S` new candidate tokens in smem (writing `out_bf16[0..S-1]`) WITHOUT mutating `state_committed`
int glm5_kda_recurrent_spec(
    const void* prev_q_bf16, const void* prev_k_bf16, const void* prev_v_bf16,
    const float* prev_g_f32, const float* prev_beta_f32, int prev_accept,
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32, int S,
    float* state_committed_f32,
    void* out_bf16,
    int H, int D);

int glm5_kda_recurrent_spec_d(
    const void* prev_q_bf16, const void* prev_k_bf16, const void* prev_v_bf16,
    const float* prev_g_f32, const float* prev_beta_f32, const int32_t* d_prev_accept,
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32, int S,
    float* state_committed_f32,
    void* out_bf16,
    int H, int D);

// DeepSeek Sparse Attention (DSA + Absorbed MLA + Indexer)
int glm5_dsa_append_caches_d(
    void* kv_cache_bf16,
    void* idx_k_cache_bf16,
    void* idx_gate_cache_bf16,
    const void* kv_a_norm_bf16,
    const void* idx_k_bf16,
    const void* idx_gate_bf16,
    const int32_t* d_past_len,
    int S, int kv_lora_rank, int index_head_dim);

int glm5_dsa_compress_pools_d(
    const void* idx_k_cache_bf16,
    const void* idx_gate_cache_bf16,
    const void* ape_bf16,
    void* pool_keys_cache_bf16,
    const int32_t* d_past_len,
    int S, int kpool, int head_dim);

int glm5_dsa_indexer_topk_d(
    const void* idx_q_bf16,
    const void* weights_raw_bf16,
    const void* pool_keys_cache_bf16,
    int32_t* topk_indices_out,
    int S, const int32_t* d_past_len, int n_heads, int head_dim, int kpool, int index_topk);

int glm5_dsa_compress_pools(
    const void* idx_k_cache_bf16,
    const void* idx_gate_cache_bf16,
    const void* ape_bf16,
    void* pool_keys_cache_bf16,
    int start_pool, int end_pool, int kpool, int head_dim);

int glm5_dsa_indexer_topk(
    const void* idx_q_bf16,
    const void* weights_raw_bf16,
    const void* pool_keys_cache_bf16,
    int32_t* topk_indices_out,
    int S, int past_len, int n_heads, int head_dim, int kpool, int index_topk);

int glm5_mla_absorb_q(
    glm5_cublas_handle_t handle,
    const void* q_bf16,
    const void* kv_b_weight_bf16,
    void* q_abs_bf16,
    int S, int H, int qk_dim, int v_dim, int kv_lora_rank);

int glm5_mla_sparse_attn(
    const void* q_abs_bf16,
    const void* kv_cache_bf16,
    const int32_t* topk_indices,
    void* latent_out_bf16,
    int S, int H, int kv_lora_rank, int topk_width, float scale);

int glm5_mla_unabsorb_v(
    glm5_cublas_handle_t handle,
    const void* latent_out_bf16,
    const void* kv_b_weight_bf16,
    void* attn_out_bf16,
    int S, int H, int qk_dim, int v_dim, int kv_lora_rank);

// MoE Router
int glm5_moe_router_topk(
    const float* router_logits_f32,
    const float* bias_f32,
    int32_t* topk_idx_out,
    float* topk_weights_out,
    int S, int E, int K, int norm_topk_prob, float scaling_factor);

int glm5_moe_router_topk_hist(
    const float* router_logits_f32,
    const float* bias_f32,
    int32_t* topk_idx_out,
    float* topk_weights_out,
    uint32_t* expert_hist_u32,
    int S, int E, int K, int norm_topk_prob, float scaling_factor);

// Batch GPU argmax: logits [S, V] F32 -> GPU d_out_ids [S] i32 (graph-captureable!)
int glm5_argmax_batch_f32_dev(const float* logits_f32, int S, int V, int32_t* d_out_ids);
// Batch GPU argmax + D2H copy
int glm5_argmax_batch_f32(const float* logits_f32, int S, int V, int32_t* d_scratch_ids, int32_t* out_ids_host);
int glm5_argmax_f32(const float* logits_f32, int V, int32_t* out_id_host);

// ============================================================================
// DFlash2 Block-Diffusion Speculative Drafter Kernels (native sm_80)
// ============================================================================

// Grouped 2-tap dynamic conv (exact match to DFlashGroupedConv in qwen3_dflash2.py)
// x: [B, D] BF16, delta: [B, 2, taps, num_groups] BF16 (side=0 or 1 selects which half),
// base: [2, taps, D] BF16 -> out: [B, D] BF16
int glm5_dflash2_grouped_conv(
    const void* x_bf16,
    const void* coeffs_bf16,
    const void* base_bf16,
    void* out_bf16,
    int B, int D, int group_size, int taps, int side);

// Per-head RMSNorm + NeoX RoPE in-place on [S, H, head_dim] BF16
int glm5_rmsnorm_rope_neox_bf16(
    void* x_bf16,
    const void* norm_weight_bf16,
    int start_pos,
    int S, int H, int head_dim, float eps, float rope_theta);

// Non-causal GQA attention for DFlash2 draft block:
// Q: [B, 32, 128] BF16, K_ctx/V_ctx: [ctx_len, 8, 128] BF16 (sliding window),
// K_blk/V_blk: [B, 8, 128] BF16 -> Out: [B, 32, 128] BF16
int glm5_dflash2_gqa_attn_bf16(
    const void* q_bf16,
    const void* k_ctx_bf16,
    const void* v_ctx_bf16,
    const void* k_blk_bf16,
    const void* v_blk_bf16,
    void* out_bf16,
    int B, int ctx_start, int ctx_len, int num_q_heads, int num_kv_heads, int head_dim);

// DFlash2 top-K (K=16) extraction + CandidateSelector greedy walk entirely on GPU!
// logits_f32: [num_steps, V] F32 (num_steps = B - 1 = 7)
// h_sel_bf16: [num_steps, rank] BF16 (hidden_projection(draft_hidden[1..B]))
// pred_cb_bf16 / succ_cb_bf16: [V, rank] BF16
// anchor_token_id: scalar i32 -> writes `num_steps` drafted token IDs to out_draft_ids_host!
// Pack 5 contiguous [S, D] tap buffers on GPU 3 into [n_accept, 5*D] aux_concat (1 vectorized kernel!)
int glm5_dflash2_conv_add_rmsnorm(
    const void* x_bf16,
    const void* coeffs_bf16,
    const void* base_bf16,
    void* h_a_inout_bf16,
    const void* norm_w_bf16,
    void* normed_out_bf16,
    int B, int D, int group_size, int taps, float eps);
int glm5_dflash2_pack_aux5(
    const void* t0, const void* t1, const void* t2, const void* t3, const void* t4,
    void* aux_concat_bf16, int n_accept, int D);

// CUDA-Graph-captureable DFlash2 device-scalar variants (d_params = [block_start_pos, ctx_start, ctx_len, anchor_token_id])
int glm5_rmsnorm_rope_neox_d_bf16(
    void* x_bf16,
    const void* norm_weight_bf16,
    const int32_t* d_start_pos,
    int S, int H, int head_dim, float eps, float rope_theta);

int glm5_dflash2_split_qkv_rope_d_bf16(
    const void* qkv_in_bf16,
    const void* q_norm_bf16,
    const void* k_norm_bf16,
    const int32_t* d_start_pos,
    void* q_out_bf16,
    void* k_out_bf16,
    void* v_out_bf16,
    int B, int num_q_heads, int num_kv_heads, int head_dim, float eps, float rope_theta);

int glm5_dflash2_gqa_attn_d_bf16(
    const void* q_bf16,
    const void* k_ctx_bf16,
    const void* v_ctx_bf16,
    const void* k_blk_bf16,
    const void* v_blk_bf16,
    void* out_bf16,
    int B, const int32_t* d_ctx_params, int num_q_heads, int num_kv_heads, int head_dim);

int glm5_dflash2_select_tokens_d(
    const float* logits_f32,
    const void* h_sel_bf16,
    const void* pred_cb_bf16,
    const void* succ_cb_bf16,
    const int32_t* d_anchor_id,
    int num_steps, int V, int rank, int top_k,
    int32_t* d_cand_ids,
    float* d_cand_logits,
    int32_t* d_out_ids);

int glm5_dflash2_select_tokens(
    const float* logits_f32,
    const void* h_sel_bf16,
    const void* pred_cb_bf16,
    const void* succ_cb_bf16,
    int anchor_token_id,
    int num_steps, int V, int rank, int top_k,
    int32_t* d_cand_ids,     // [num_steps, top_k]
    float* d_cand_logits,    // [num_steps, top_k]
    int32_t* d_out_ids,      // [num_steps]
    int32_t* out_draft_ids_host);

// ============================================================================
// NemoChonk-Nano-95B (Mistral Large 5) Native sm_80 Kernels
// ============================================================================

// 3-stream Wide Residual read + RMSNorm: streams [S, H, D] BF16 -> out [S, D] BF16
int nemochonk_wide_residual_read_rmsnorm_bf16(
    const void* streams_bf16,
    const void* read_logit_bf16,
    const void* norm_w_bf16,
    void* out_bf16,
    int S, int H, int D, float eps);

// Fused dual read + RMSNorm (e.g. mixer_in + shortcut_in in one pass over streams)
int nemochonk_wide_residual_read2_rmsnorm_bf16(
    const void* streams_bf16,
    const void* read_logit1_bf16, const void* norm_w1_bf16, void* out1_bf16,
    const void* read_logit2_bf16, const void* norm_w2_bf16, void* out2_bf16,
    int S, int H, int D, float eps);

// 3-stream Wide Residual write (in-place safe; optional extra_update added to update)
int nemochonk_wide_residual_write_bf16(
    const void* streams_in_bf16,
    const void* update_bf16,
    const void* extra_update_bf16,
    const void* write_logit_bf16,
    const void* retention_logit_bf16,
    void* streams_out_bf16,
    float max_forget, int S, int H, int D);

// Clamped squared ReLU: round_bf16(relu(clamp_scale * tanh(x / clamp_scale))^2)
int nemochonk_clamped_relu2_bf16(const void* x_bf16, void* out_bf16, int n_elems, float clamp_scale);

// Mamba2 gated RMSNorm (norm_before_gate=false, silu, group_size=head_dim, per-channel [H*D] weight)
int nemochonk_rmsnorm_gated_mamba2_bf16(
    const void* x_bf16, const void* gate_bf16, const void* weight_bf16, void* out_bf16,
    int S, int num_heads, int head_dim, float eps);

// GDP FP32 gates: softplus log-decay [S, H] + beta sigmoid [S, H*U]
int nemochonk_gdp_gates_f32(
    const void* decay_raw_bf16, const void* beta_raw_bf16,
    const void* a_log_bf16, const void* dt_bias_bf16,
    float* g_out_f32, float* beta_out_f32,
    int S, int H, int num_hh, int has_lower_bound, float lower_bound);

// GDP 3-Householder recurrent scan: state_f32 [H, d_v, d_k] updated in place
int nemochonk_gdp_recurrent_bf16(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, void* out_bf16,
    int S, int H, int d_k, int d_v, int num_hh);

// Graph-safe speculative GDP recurrence with GPU-resident prev_accept scalar:
// If *d_prev_accept > 0, commits state_hist[*d_prev_accept - 1] -> state_f32 first,
// then steps S new tokens writing snapshots into state_hist[0..S-1].
int nemochonk_gdp_recurrent_spec_d_bf16(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, float* state_hist_f32, const int32_t* d_prev_accept,
    void* out_bf16,
    int S, int H, int d_k, int d_v, int num_hh);

// Commit speculative GDP snapshot `step_idx` (0..S-1) from hist -> live state_f32/conv_state
int nemochonk_gdp_commit_spec_bf16(
    void* conv_q, const void* conv_q_hist, int q_dim,
    void* conv_k, const void* conv_k_hist, int k_dim,
    void* conv_v, const void* conv_v_hist, int v_dim, int k_conv,
    float* ssm_state, const float* ssm_hist, int ssm_elems,
    int step_idx);

// Row-wise BF16 concatenation: a [S, D] + b [S, D] -> out [S, 2*D] (for MTP cat([norm_e, norm_h]))
int nemochonk_concat_bf16(const void* a_bf16, const void* b_bf16, void* out_bf16, int S, int D);

// Pixtral Vision ViT kernels (GPU 0):
// 1. 2D interleaved complex RoPE on Q, K [ph*pw, H, 128] BF16 in place
int nemochonk_vit_rope_2d_bf16(
    void* q_bf16, void* k_bf16, int ph, int pw, int n_heads, int head_dim, float theta);

// 2. Bidirectional MHA (head_dim=128) for ViT: Q, K, V, Out [N, H, 128] BF16
int nemochonk_vit_mha_d128_bf16(
    const void* q_bf16, const void* k_bf16, const void* v_bf16, void* out_bf16,
    int N, int n_heads, float scale);

// 3. PatchMerger [D, 2, 2] unfold permutation: [ph*pw, D] -> [(ph/2)*(pw/2), 4*D] BF16
int nemochonk_patch_merger_unfold_bf16(
    const void* x_bf16, void* out_bf16, int ph, int pw, int D);

// 4. Tanh-approximate GELU in place / out-of-place
int nemochonk_gelu_tanh_bf16(const void* x_bf16, void* out_bf16, int n_elems);

// 5. Scatter projected vision embeddings into Stage 0 token embeddings where img_idx[t] >= 0
int nemochonk_scatter_img_embeds_bf16(
    void* emb_bf16, const void* img_embeds_bf16, const int32_t* d_img_idx, int S, int D);

// DSA Sparse-MQA cache append (K [S, head_dim], V [S, head_dim], idx_K [S, idx_head_dim])
int nemochonk_dsa_append_caches_bf16(
    void* k_cache_bf16, void* v_cache_bf16, void* idx_k_cache_bf16,
    const void* k_in_bf16, const void* v_in_bf16, const void* idx_k_in_bf16,
    int past_len, int S, int head_dim, int idx_head_dim);

// Graph-safe device-scalar past_len variant of nemochonk_dsa_append_caches_bf16
int nemochonk_dsa_append_caches_dev_bf16(
    void* k_cache_bf16, void* v_cache_bf16, void* idx_k_cache_bf16,
    const void* k_in_bf16, const void* v_in_bf16, const void* idx_k_in_bf16,
    const int32_t* d_past_len, int S, int head_dim, int idx_head_dim);

// DSA NoPE Lightning Indexer top-K (scratch_scores_f32: [S, past_len + S] when past_len + S > topk)
int nemochonk_dsa_indexer_topk_bf16(
    const void* q_idx_bf16, const void* weights_raw_bf16, const void* k_idx_cache_bf16,
    int32_t* topk_indices_out, float* scratch_scores_f32,
    int S, int past_len, int n_heads, int head_dim, int topk);

// Graph-safe device-scalar past_len variant of nemochonk_dsa_indexer_topk_bf16 (fixed grid, 0..1M ctx)
int nemochonk_dsa_indexer_topk_dev_bf16(
    const void* q_idx_bf16, const void* weights_raw_bf16, const void* k_idx_cache_bf16,
    int32_t* topk_indices_out, float* scratch_scores_f32,
    int S, const int32_t* d_past_len, int stride_scores, int n_heads, int head_dim, int topk);

// DSA Sparse MQA attention (16 Q heads x 256, 1 KV head x 256, top-2048, BF16 KV)
// Optional split_scratch_f32: [S, n_heads, 8, 258] F32 for Split-K acceleration when S <= 4.
int nemochonk_sparse_mqa_attn_bf16(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    const int32_t* topk_indices, void* out_bf16, float* split_scratch_f32,
    int S, int n_heads, int head_dim, int topk, float scale);

// Native packed MXFP4 2-matrix clamped-ReLU2 latent MoE (512 experts, top-10, 768->4096->768)
// scratch_partials_f32: [S * topk, latent_dim] F32
// scratch_meta_i32:     [6 * S * topk + 2048] I32 (for GPU token-bucket WMMA prefill when S >= 16)
int nemochonk_moe_mxfp4_clamped_relu2_bf16(
    const void* x_bf16,                // [S, latent_dim]
    const int32_t* d_topk_idx,         // [S, topk]
    const float* d_topk_w,             // [S, topk]
    const uint8_t* const* d_w1_p_ptrs, // [E] each [inter_dim, latent_dim/2]
    const uint8_t* const* d_w1_s_ptrs, // [E] each [inter_dim, latent_dim/32]
    const uint8_t* const* d_w2_p_ptrs, // [E] each [latent_dim, inter_dim/2]
    const uint8_t* const* d_w2_s_ptrs, // [E] each [latent_dim, inter_dim/32]
    void* scratch_inter_bf16,          // [S, topk, inter_dim]
    float* scratch_partials_f32,       // [S * topk, latent_dim]
    int32_t* scratch_meta_i32,         // [6 * S * topk + 2048]
    void* y_bf16,                      // [S, latent_dim]
    int S, int topk, int latent_dim, int inter_dim, float clamp_scale);

// Quantize BF16 [N, K] -> INT8 [N, K] + FP32 per-row scales [N] (used for fast MTP draft lm_head)
int nemochonk_quantize_bf16_to_i8_rowwise(
    const void* w_bf16, int8_t* w_i8, float* scales_f32, int N, int K);

// Fused INT8 W8A16 LM-Head + Argmax (scratch_buf >= S * 1024 * 8 bytes; zero 1 MiB logit write!)
int nemochonk_lm_head_i8_argmax_bf16(
    const void* x_bf16, const int8_t* w_i8, const float* scales_f32,
    void* scratch_buf, int32_t* out_argmax, int S, int N, int K);

// Fused exact BF16 LM-Head + Argmax (reads W ONCE across up to 8 verify tokens, zero logit write!)
int nemochonk_lm_head_bf16_argmax(
    const void* x_bf16, const void* w_bf16,
    void* scratch_buf, int32_t* out_argmax, int S, int N, int K);

// Vectorized split for fused GDP input projection [S, q+k+v+gate+decay+beta]
int nemochonk_split_gdp_in_bf16(
    const void* fused_bf16,
    void* q_bf16, void* k_bf16, void* v_bf16, void* gate_bf16, void* decay_bf16, void* beta_bf16,
    int S, int q_dim, int k_dim, int v_dim, int o_dim, int decay_dim, int beta_dim);

// Vectorized split for fused DSA input projection [S, fused_stride] -> q, k, v, idx_k_raw, idx_w
int nemochonk_split_dsa_in_bf16(
    const void* fused_bf16,
    void* q_bf16, void* k_bf16, void* v_bf16, void* idx_k_raw_bf16, void* idx_w_bf16,
    int S, int q_dim, int kv_dim, int idx_d, int idx_h, int fused_stride);

#ifdef __cplusplus
}
#endif

#endif // GLM5_KERNELS_H
