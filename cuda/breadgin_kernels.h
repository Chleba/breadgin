#ifndef BREADGIN_KERNELS_H
#define BREADGIN_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* breadgin_cublas_handle_t;
typedef void* breadgin_stream_t;
typedef void* breadgin_event_t;
typedef void* breadgin_graph_exec_t;

// Device, stream, CUDA Graph & memory management
int breadgin_get_device_count(int* count);
int breadgin_set_device(int device);
int breadgin_sync_device(void);
int breadgin_mem_get_info(size_t* free_bytes, size_t* total_bytes);
int breadgin_malloc(void** ptr, size_t bytes);
int breadgin_free(void* ptr);
int breadgin_malloc_host(void** ptr, size_t bytes);
int breadgin_free_host(void* ptr);
int breadgin_memset_zero(void* ptr, size_t bytes);
int breadgin_memcpy_h2d(void* dst, const void* src, size_t bytes);
int breadgin_memcpy_d2h(void* dst, const void* src, size_t bytes);
int breadgin_memcpy_d2d(void* dst, const void* src, size_t bytes);
int breadgin_memcpy_h2d_async(void* dst, const void* src, size_t bytes);
int breadgin_memcpy_d2h_async(void* dst, const void* src, size_t bytes);
int breadgin_memcpy_d2d_async(void* dst, const void* src, size_t bytes);
int breadgin_memcpy_peer(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes);
int breadgin_memcpy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, breadgin_stream_t stream);

int breadgin_stream_create(breadgin_stream_t* stream);
int breadgin_stream_destroy(breadgin_stream_t stream);
int breadgin_stream_sync(breadgin_stream_t stream);
int breadgin_set_stream(breadgin_stream_t stream);
breadgin_stream_t breadgin_get_stream(void);

int breadgin_event_create(breadgin_event_t* ev);
int breadgin_event_create_timing(breadgin_event_t* ev);
int breadgin_event_destroy(breadgin_event_t ev);
int breadgin_event_record(breadgin_event_t ev, breadgin_stream_t stream);
int breadgin_event_elapsed_ms(breadgin_event_t a, breadgin_event_t b, float* ms_out);
int breadgin_stream_wait_event(breadgin_stream_t stream, breadgin_event_t ev);

int breadgin_graph_begin_capture(breadgin_stream_t stream);
int breadgin_graph_end_capture_instantiate(breadgin_stream_t stream, breadgin_graph_exec_t* exec_out);
int breadgin_graph_launch(breadgin_graph_exec_t exec, breadgin_stream_t stream);
int breadgin_graph_exec_destroy(breadgin_graph_exec_t exec);

// cuBLAS handle per device (for sm_80 BF16 Tensor Core GEMMs)
int breadgin_cublas_create(breadgin_cublas_handle_t* handle);
int breadgin_cublas_destroy(breadgin_cublas_handle_t handle);
int breadgin_cublas_set_stream(breadgin_cublas_handle_t handle, breadgin_stream_t stream);

// Embedding lookup: embed_table [V, D] (BF16), tokens [S] (i32) -> out [S, D] (BF16)
int breadgin_embedding_bf16(const void* embed_table, const int32_t* d_tokens, void* out, int S, int D);

// Linear projections (row-major): Y [M, N] = X [M, K] @ W [N, K]^T
// Uses roofline-tuned bf16_v2 GEMV for M==1 (~1.46 TB/s) and cuBLAS BF16 Tensor Core GEMM for M>=2!
int breadgin_linear_bf16(breadgin_cublas_handle_t handle, const void* X, const void* W, void* Y, int M, int N, int K);
int breadgin_linear_bf16_to_f32(breadgin_cublas_handle_t handle, const void* X, const void* W, float* Y, int M, int N, int K);
int breadgin_linear_bf16_to_f32_sinv(breadgin_cublas_handle_t handle, const void* X, const void* W, float* Y, int M, int N, int K);
// Qwen4-only row-invariant variants (spec-decode losslessness; see .cu).
int breadgin_linear_bf16_q4(breadgin_cublas_handle_t handle, const void* X, const void* W, void* Y, int M, int N, int K);
int breadgin_linear_bf16_to_f32_q4(breadgin_cublas_handle_t handle, const void* X, const void* W, float* Y, int M, int N, int K);
int breadgin_linear_f32_wbf16_to_f32(const float* X, const void* W_bf16, float* Y, int M, int N, int K);

// Single-expert W4A16 ops (kept for prefill buckets / unit tests)
int breadgin_w4a16_gate_up_swiglu(
    const void* X_bf16,
    const int32_t* W_gate_packed, const void* W_gate_scale_bf16,
    const int32_t* W_up_packed,   const void* W_up_scale_bf16,
    void* out_bf16,
    int M, int N_inter, int K, float swiglu_limit);

int breadgin_w4a16_gemv_accum(
    const void* X_bf16,
    const int32_t* W_packed, const void* W_scale_bf16,
    const float* weights_f32,
    float* Y_f32,
    int M, int N, int K);

int breadgin_w4a16_expert_tokens_accum(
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
int breadgin_repack_w4a16_marlin(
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
int breadgin_moe_w4a16_marlin_gpu(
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

// Deterministic variant (qwen4): routes S <= 8 through the prefill16
// partials+reduce path instead of the FP32 atomicAdd decode path (whose
// addition order is warp-scheduling dependent -> run-to-run token jitter).
int breadgin_moe_w4a16_marlin_gpu_deterministic(
    const void* X_bf16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    const void* const* d_gate_p_ptrs,
    const void* const* d_gate_s_ptrs,
    const void* const* d_up_p_ptrs,
    const void* const* d_up_s_ptrs,
    const void* const* d_down_p_ptrs,
    const void* const* d_down_s_ptrs,
    void* scratch_x_f16,
    int32_t* scratch_dedup_i32,
    float* scratch_dedup_w,
    void* scratch_inter_f16,
    float* scratch_partials_f32,
    float* Y_f32,
    int S, int topk, int hidden_size, int moe_inter_size, float swiglu_limit);

// Qwen4-only GEMV MoE (engine default for S <= 8; BREADGIN_MOE_GEMV=0 opts out).
// Same Marlin-repacked weight layout; scratch_inter_f16 is used as
// [S*topk, moe_inter_size] fp16 (NOT the Marlin [64,8,N] layout);
// scratch_x_f16 / dedup scratch unused. Deterministic fixed-order FP32
// accumulation; per-row output bitwise independent of S; Y_f32 = sum_j w_j *
// down_out via the partials reduce.
int breadgin_qwen4_moe_gemv(
    const void* X_bf16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    const void* const* d_gate_p_ptrs,
    const void* const* d_gate_s_ptrs,
    const void* const* d_up_p_ptrs,
    const void* const* d_up_s_ptrs,
    const void* const* d_down_p_ptrs,
    const void* const* d_down_s_ptrs,
    void* scratch_inter_f16,
    float* scratch_partials_f32,
    float* Y_f32,
    int S, int topk, int hidden_size, int moe_inter_size, float swiglu_limit);

// Qwen4-only PERSISTENT fused MoE decode (BREADGIN_MOE_PERSIST=1, default OFF).
// ONE launch per MoE layer replacing the GEMV path's three: persistent
// co-resident grid, warp-granular work handout via global atomic counters
// (distribution only — values are never atomically combined), down items
// spin on per-slot done counters, fixed-k-order topk reduce folded
// block-wide by the block that completes a token's last down tile (output
// float4 range split across the block's warps; fixed k-order sum per
// element). Same Marlin-repacked weight layout and
// scratch contract as breadgin_qwen4_moe_gemv (scratch_inter_f16 =
// [S*topk, moe_inter_size] fp16, scratch_partials_f32 = [S*topk, hidden]
// f32). `ctr` = ZEROED u32 buffer of >= 256 entries (persistent counters:
// handout/done/arrive); the kernel re-zeroes it at the end so it stays valid
// across launches and CUDA-graph replays — nothing else may alias it.
// Determinism contract identical to the GEMV path: per-row fixed-order FP32
// accumulation, output bitwise independent of S and run-to-run.
int breadgin_qwen4_moe_gemv_persist(
    const void* X_bf16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    const void* const* d_gate_p_ptrs,
    const void* const* d_gate_s_ptrs,
    const void* const* d_up_p_ptrs,
    const void* const* d_up_s_ptrs,
    const void* const* d_down_p_ptrs,
    const void* const* d_down_s_ptrs,
    void* scratch_inter_f16,
    float* scratch_partials_f32,
    float* Y_f32,
    unsigned int* ctr,
    int S, int topk, int hidden_size, int moe_inter_size, float swiglu_limit);

// Legacy non-repacked W4A16 GPU-all (kept for reference/fallback)
int breadgin_moe_w4a16_gpu_all(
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
int breadgin_rmsnorm_bf16(const void* x, const void* weight, void* out, int M, int D, float eps);
int breadgin_rmsnorm_gated_bf16(const void* x, const void* gate, const void* weight, void* out, int M, int num_heads, int head_dim, float eps);
int breadgin_layernorm_bf16(const void* x, const void* weight, const void* bias, void* out, int M, int D, float eps);
int breadgin_clamped_swiglu_bf16(const void* gate, const void* up, void* out, int n_elems, float limit);
int breadgin_clamped_swiglu_fused_bf16(const void* gate_up, void* out, int S, int inter, float limit);
int breadgin_swiglu_bf16(const void* gate, const void* up, void* out, int n_elems);
int breadgin_split_2d_bf16(const void* src, void* out_a, void* out_b, int S, int dim_a, int dim_b);
int breadgin_split_fgb_bf16(const void* fgb_in, void* f_out, void* g_out, void* b_out, int S, int hd, int h);
int breadgin_dsa_split_norm_bf16(
    const void* in_proj,
    const void* q_a_ln_w, const void* kv_a_ln_w,
    const void* idx_k_ln_w, const void* idx_k_ln_b,
    void* q_resid_out, void* kv_a_norm_out, void* idx_k_out, void* idx_gate_out, void* idx_w_out,
    int S, int q_rank, int kv_rank, int id, int ih, float rms_eps, float ln_eps);
int breadgin_add_bf16(const void* a, const void* b, void* out, int n_elems);
int breadgin_add_f32_bf16_to_bf16(const float* a_f32, const void* b_bf16, void* out_bf16, int n_elems);

// mHC (Manifold-Constrained Hyper-Connections, hc_mult=4)
int breadgin_mhc_expand_bf16(const void* x_bf16, void* streams_bf16, int S, int H, int D);
int breadgin_mhc_head_mean_bf16(const void* streams_bf16, void* out_bf16, int S, int H, int D);
int breadgin_mhc_pre_norm(
    breadgin_cublas_handle_t handle,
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
int breadgin_mhc_pre(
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
int breadgin_mhc_combine(
    const void* residual_bf16,
    const void* sublayer_bf16,
    const float* post_f32,
    const float* comb_f32,
    void* out_streams_bf16,
    int S, int H, int D);

// Linear Attention (KDA)
int breadgin_causal_conv1d_silu_bf16(
    const void* x_in_bf16,
    const void* weight_bf16,
    void* conv_state_bf16,
    void* x_out_bf16,
    int S, int C, int K);

// Speculative conv1d: reads conv_state WITHOUT mutating it, writes per-step snapshots to conv_hist [S, C, K]
int breadgin_causal_conv1d_silu_spec_bf16(
    const void* x_in_bf16,
    const void* weight_bf16,
    const void* conv_state_in_bf16,
    void* conv_hist_out_bf16,
    void* x_out_bf16,
    int S, int C, int K);

// Speculative conv1d with GPU-resident prev_accept scalar (CUDA Graph compatible, 0 host commit copies!):
// If *d_prev_accept > 0, commits conv_hist[*d_prev_accept - 1] -> conv_state first, then steps S new tokens into conv_hist[0..S-1].
int breadgin_causal_conv1d_silu_spec_d_bf16(
    const void* x_in_bf16,
    const void* weight_bf16,
    void* conv_state_bf16,
    void* conv_hist_bf16,
    const int32_t* d_prev_accept,
    void* x_out_bf16,
    int S, int C, int K);

// Fused 3-way Q/K/V causal conv1d + SiLU from fused [S, 3*C] projection output!
int breadgin_causal_conv1d_silu_qkv_bf16(
    const void* qkv_in_bf16,
    const void* w_q, const void* w_k, const void* w_v,
    void* st_q, void* st_k, void* st_v,
    void* q_out, void* k_out, void* v_out,
    int S, int C, int K);

int breadgin_causal_conv1d_silu_qkv_spec_d_bf16(
    const void* qkv_in_bf16,
    const void* w_q, const void* w_k, const void* w_v,
    void* st_q, void* st_k, void* st_v,
    void* hist_q, void* hist_k, void* hist_v,
    const int32_t* d_prev_accept,
    void* q_out, void* k_out, void* v_out,
    int S, int C, int K);

// Fused 5-buffer KDA pending save (replaces 5 D2D memcpy calls per KDA layer -> saves 136 launches/step!)
int breadgin_kda_save_pending(
    const void* q_in, const void* k_in, const void* v_in,
    const float* g_in, const float* beta_in,
    void* pq_out, void* pk_out, void* pv_out,
    float* pg_out, float* pbeta_out,
    int S, int qkv_dim, int num_heads);

int breadgin_kda_forget_beta(
    const void* fg_raw_bf16,
    const float* dt_bias_f32,
    const float* A_log_f32,
    const void* b_raw_bf16,
    float* g_out_f32,
    float* beta_out_f32,
    int S, int H, int D, float lower_bound);

int breadgin_kda_recurrent(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32,
    void* out_bf16,
    int S, int H, int D);

// Speculative KDA recurrent:
// 1. Replays `prev_accept` pending tokens (if > 0) into `state_committed` (mutating it)
// 2. Steps `S` new candidate tokens in smem (writing `out_bf16[0..S-1]`) WITHOUT mutating `state_committed`
int breadgin_kda_recurrent_spec(
    const void* prev_q_bf16, const void* prev_k_bf16, const void* prev_v_bf16,
    const float* prev_g_f32, const float* prev_beta_f32, int prev_accept,
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32, int S,
    float* state_committed_f32,
    void* out_bf16,
    int H, int D);

int breadgin_kda_recurrent_spec_d(
    const void* prev_q_bf16, const void* prev_k_bf16, const void* prev_v_bf16,
    const float* prev_g_f32, const float* prev_beta_f32, const int32_t* d_prev_accept,
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32, int S,
    float* state_committed_f32,
    void* out_bf16,
    int H, int D);

// ---------------------------------------------------------------------------
// Qwen4 Gated DeltaNet (GDN) — linear attention of Qwen4-35B-A3B.
// Math: notes/qwen4/GDN_MATH.md. Layouts: q/k [B,S,HK,128] bf16,
// v/out [B,S,HV,128] bf16, g/beta [B,S,HV] f32, state [B,HV,128,128] f32.
// ---------------------------------------------------------------------------

// Fused 8192-ch depthwise short conv k=4 + silu. st_in may be NULL (zeros);
// st_out updated in place on the decode path (S < 64) or rewritten on prefill.
int breadgin_qgdn_conv1d_silu(
    const void* x_in_bf16, const void* w_bf16,
    const void* st_in_bf16, void* st_out_bf16,
    void* y_out_bf16, int S, int C, int K, int B);

// g = -exp(A_log)*softplus(a + dt_bias); beta = sigmoid(b). a,b [N,HV] bf16
// -> g,beta [N,HV] f32 (N = B*S).
int breadgin_qgdn_gating(
    const void* a_bf16, const void* b_bf16,
    const float* A_log_f32, const float* dt_bias_f32,
    float* g_out_f32, float* beta_out_f32, int N, int HV);

// Recurrent multi-token step; state updated in place.
int breadgin_qgdn_recurrent(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, void* out_bf16,
    int S, int B, int HK, int HV);

// Speculative variant: replays prev_accept pending tokens into the committed
// state, then steps S candidates writing out_bf16 WITHOUT mutating state.
int breadgin_qgdn_recurrent_spec(
    const void* prev_q_bf16, const void* prev_k_bf16, const void* prev_v_bf16,
    const float* prev_g_f32, const float* prev_beta_f32, int prev_accept,
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32, int S,
    float* state_committed_f32, void* out_bf16,
    int B, int HK, int HV);

// Chunkwise C=32 tensor-core prefill (mma.sync bf16); handles S % 32 != 0 via
// the recurrent kernel for the tail. State committed in place.
int breadgin_qgdn_prefill(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, void* out_bf16,
    int S, int B, int HK, int HV);

// ---- Qwen4 DFlash2 spec-decode deferred state commit (qwen4-only) ----
// Spec conv with per-row state history: rolls st from hist[d_prev_accept[0]-1]
// when > 0, writes per-row post-row windows to hist, does NOT advance st.
int breadgin_qgdn_conv1d_silu_spec_d(
    const void* x_in_bf16, const void* w_bf16,
    void* st_bf16, void* hist_bf16,
    const int* d_prev_accept,
    void* y_out_bf16, int S, int C, int K);

// Graph-safe speculative recurrent: replays prev_accept = d_prev_accept[0]
// pending rows into the committed state, then steps S candidates WITHOUT
// mutating state.
int breadgin_qgdn_recurrent_spec_d(
    const void* prev_q_bf16, const void* prev_k_bf16, const void* prev_v_bf16,
    const float* prev_g_f32, const float* prev_beta_f32,
    const int* d_prev_accept,
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32, int S,
    float* state_committed_f32, void* out_bf16,
    int B, int HK, int HV);

// Stash the chunk's q/k/v/g/beta rows into the pend buffers for the next replay.
int breadgin_qgdn_save_pending(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    void* pq_bf16, void* pk_bf16, void* pv_bf16,
    float* pg_f32, float* pbeta_f32,
    int S, int QK_DIM, int V_DIM, int HV);

// RMSNormGated(128, eps=1e-6, sigmoid gate): out = bf16(rmsnorm(x)) * w * sigmoid(z).
int breadgin_qgdn_norm_gate(
    const void* x_bf16, const void* z_bf16, const void* w_bf16,
    void* out_bf16, int N, int HV, int D);

// FUSED decode recurrent (DP4): q/k/v read directly from the fused conv
// output (per-token [q | k | v]); gates computed in-kernel; RMSNormGated +
// sigmoid z gate folded into the epilogue. Bitwise-identical to the unfused
// {split, gating, recurrent, norm_gate} sequence.
int breadgin_qgdn_recurrent_fused(
    const void* y_fused_bf16,
    const void* a_bf16, const void* b_bf16,
    const float* A_log_f32, const float* dt_bias_f32,
    const void* z_bf16, const void* norm_w_bf16,
    float* state_f32, void* out_bf16,
    int S, int B, int HK, int HV);

// Graph-safe speculative fused recurrent: replay rows from the split pend
// buffers (stored f32 gates), candidate rows from the fused conv output with
// in-kernel gates; prev_accept = d_prev_accept[0].
int breadgin_qgdn_recurrent_fused_spec_d(
    const void* prev_q_bf16, const void* prev_k_bf16, const void* prev_v_bf16,
    const float* prev_g_f32, const float* prev_beta_f32,
    const int* d_prev_accept,
    const void* y_fused_bf16,
    const void* a_bf16, const void* b_bf16,
    const float* A_log_f32, const float* dt_bias_f32,
    const void* z_bf16, const void* norm_w_bf16,
    int S,
    float* state_committed_f32, void* out_bf16,
    int B, int HK, int HV);

// Stash the chunk's q/k/v rows (read from the fused conv output) + in-kernel
// gates into the pend buffers for the next replay.
int breadgin_qgdn_save_pending_fused(
    const void* y_fused_bf16,
    const void* a_bf16, const void* b_bf16,
    const float* A_log_f32, const float* dt_bias_f32,
    void* pq_bf16, void* pk_bf16, void* pv_bf16,
    float* pg_f32, float* pbeta_f32,
    int S, int HK, int HV);

// DeepSeek Sparse Attention (DSA + Absorbed MLA + Indexer)
int breadgin_dsa_append_caches_d(
    void* kv_cache_bf16,
    void* idx_k_cache_bf16,
    void* idx_gate_cache_bf16,
    const void* kv_a_norm_bf16,
    const void* idx_k_bf16,
    const void* idx_gate_bf16,
    const int32_t* d_past_len,
    int S, int kv_lora_rank, int index_head_dim);

int breadgin_dsa_compress_pools_d(
    const void* idx_k_cache_bf16,
    const void* idx_gate_cache_bf16,
    const void* ape_bf16,
    void* pool_keys_cache_bf16,
    const int32_t* d_past_len,
    int S, int kpool, int head_dim);

int breadgin_dsa_indexer_topk_d(
    const void* idx_q_bf16,
    const void* weights_raw_bf16,
    const void* pool_keys_cache_bf16,
    int32_t* topk_indices_out,
    int S, const int32_t* d_past_len, int n_heads, int head_dim, int kpool, int index_topk);

int breadgin_dsa_compress_pools(
    const void* idx_k_cache_bf16,
    const void* idx_gate_cache_bf16,
    const void* ape_bf16,
    void* pool_keys_cache_bf16,
    int start_pool, int end_pool, int kpool, int head_dim);

int breadgin_dsa_indexer_topk(
    const void* idx_q_bf16,
    const void* weights_raw_bf16,
    const void* pool_keys_cache_bf16,
    int32_t* topk_indices_out,
    int S, int past_len, int n_heads, int head_dim, int kpool, int index_topk);

int breadgin_mla_absorb_q(
    breadgin_cublas_handle_t handle,
    const void* q_bf16,
    const void* kv_b_weight_bf16,
    void* q_abs_bf16,
    int S, int H, int qk_dim, int v_dim, int kv_lora_rank);

int breadgin_mla_sparse_attn(
    const void* q_abs_bf16,
    const void* kv_cache_bf16,
    const int32_t* topk_indices,
    void* latent_out_bf16,
    int S, int H, int kv_lora_rank, int topk_width, float scale);

int breadgin_mla_unabsorb_v(
    breadgin_cublas_handle_t handle,
    const void* latent_out_bf16,
    const void* kv_b_weight_bf16,
    void* attn_out_bf16,
    int S, int H, int qk_dim, int v_dim, int kv_lora_rank);

// MoE Router
int breadgin_moe_router_topk(
    const float* router_logits_f32,
    const float* bias_f32,
    int32_t* topk_idx_out,
    float* topk_weights_out,
    int S, int E, int K, int norm_topk_prob, float scaling_factor);

int breadgin_moe_router_topk_hist(
    const float* router_logits_f32,
    const float* bias_f32,
    int32_t* topk_idx_out,
    float* topk_weights_out,
    uint32_t* expert_hist_u32,
    int S, int E, int K, int norm_topk_prob, float scaling_factor);

// Batch GPU argmax: logits [S, V] F32 -> GPU d_out_ids [S] i32 (graph-captureable!)
int breadgin_argmax_batch_f32_dev(const float* logits_f32, int S, int V, int32_t* d_out_ids);

// Sync-free decode doorbell (qwen4 DP1): device writes {seq,token,eos} to mapped
// pinned host memory + self-feeds the token into d_tokens[0]. Host spins on seq.
int breadgin_doorbell_write(const int* d_argmax, int* d_tokens, int eos,
                        unsigned long long* d_ctr, void* host_doorbell);
int breadgin_doorbell_write_b(const int* d_argmax, int b,
                          unsigned long long* d_ctr, void* host_doorbell);
// Batch GPU argmax + D2H copy
int breadgin_argmax_batch_f32(const float* logits_f32, int S, int V, int32_t* d_scratch_ids, int32_t* out_ids_host);
int breadgin_argmax_f32(const float* logits_f32, int V, int32_t* out_id_host);

// ============================================================================
// DFlash2 Block-Diffusion Speculative Drafter Kernels (native sm_80)
// ============================================================================

// Grouped 2-tap dynamic conv (exact match to DFlashGroupedConv in qwen3_dflash2.py)
// x: [B, D] BF16, delta: [B, 2, taps, num_groups] BF16 (side=0 or 1 selects which half),
// base: [2, taps, D] BF16 -> out: [B, D] BF16
int breadgin_dflash2_grouped_conv(
    const void* x_bf16,
    const void* coeffs_bf16,
    const void* base_bf16,
    void* out_bf16,
    int B, int D, int group_size, int taps, int side);

// Per-head RMSNorm + NeoX RoPE in-place on [S, H, head_dim] BF16
int breadgin_rmsnorm_rope_neox_bf16(
    void* x_bf16,
    const void* norm_weight_bf16,
    int start_pos,
    int S, int H, int head_dim, float eps, float rope_theta);

// Non-causal GQA attention for DFlash2 draft block:
// Q: [B, 32, 128] BF16, K_ctx/V_ctx: [ctx_len, 8, 128] BF16 (sliding window),
// K_blk/V_blk: [B, 8, 128] BF16 -> Out: [B, 32, 128] BF16
int breadgin_dflash2_gqa_attn_bf16(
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
int breadgin_dflash2_conv_add_rmsnorm(
    const void* x_bf16,
    const void* coeffs_bf16,
    const void* base_bf16,
    void* h_a_inout_bf16,
    const void* norm_w_bf16,
    void* normed_out_bf16,
    int B, int D, int group_size, int taps, float eps);
int breadgin_dflash2_pack_aux5(
    const void* t0, const void* t1, const void* t2, const void* t3, const void* t4,
    void* aux_concat_bf16, int n_accept, int D);

// CUDA-Graph-captureable DFlash2 device-scalar variants (d_params = [block_start_pos, ctx_start, ctx_len, anchor_token_id])
int breadgin_rmsnorm_rope_neox_d_bf16(
    void* x_bf16,
    const void* norm_weight_bf16,
    const int32_t* d_start_pos,
    int S, int H, int head_dim, float eps, float rope_theta);

int breadgin_dflash2_split_qkv_rope_d_bf16(
    const void* qkv_in_bf16,
    const void* q_norm_bf16,
    const void* k_norm_bf16,
    const int32_t* d_start_pos,
    void* q_out_bf16,
    void* k_out_bf16,
    void* v_out_bf16,
    int B, int num_q_heads, int num_kv_heads, int head_dim, float eps, float rope_theta);

int breadgin_dflash2_gqa_attn_d_bf16(
    const void* q_bf16,
    const void* k_ctx_bf16,
    const void* v_ctx_bf16,
    const void* k_blk_bf16,
    const void* v_blk_bf16,
    void* out_bf16,
    int B, const int32_t* d_ctx_params, int num_q_heads, int num_kv_heads, int head_dim);

int breadgin_dflash2_select_tokens_d(
    const float* logits_f32,
    const void* h_sel_bf16,
    const void* pred_cb_bf16,
    const void* succ_cb_bf16,
    const int32_t* d_anchor_id,
    int num_steps, int V, int rank, int top_k,
    int32_t* d_cand_ids,
    float* d_cand_logits,
    int32_t* d_out_ids);

int breadgin_dflash2_select_tokens(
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

// -------------------------------------------------------------------------
// Qwen4 QSA (Qwen-Sparse-Attention) — math: notes/qwen4/QSA_MATH.md.
// Partial half-split RoPE (64 of D dims), indexer blocks of 4 tokens pooled
// by mean -> RMSNorm -> group-start RoPE, per-query top-512 blocks + 3 tail
// tokens (2051 indices), sparse attention over the full KV cache.
// -------------------------------------------------------------------------

// Partial RoPE on first 64 dims of q [B,S,HQ,D] and k [B,S,HKV,D] (bf16, in
// place); cos/sin [S,64] f32 (duplicated halves). k nullable (HKV=0).
int breadgin_qsa_rope(
    void* q_bf16, void* k_bf16,
    const float* cos_f32, const float* sin_f32,
    int S, int B, int HQ, int HKV, int D);

// Append chunk's raw indexer keys k_raw [B,S,128] bf16; emit pooled keys for
// newly complete 4-token blocks into pool [B,max_blocks,128] bf16 (mean ->
// RMSNorm(128, w) -> group-start RoPE); rotate tail_k [B,3,128] bf16 and
// tail_cs [B,3,128] f32 (cos||sin). d_past: [B] device i32 (past tokens).
int breadgin_qsa_pool_append(
    const void* k_raw_bf16, const float* cos_f32, const float* sin_f32,
    void* tail_k_bf16, float* tail_cs_f32,
    const int* d_past, void* pool_bf16, const void* w_bf16,
    int S, int B, int max_blocks);

// Qwen4 DFlash2 spec-decode deferred QSA tail commit (qwen4-only).
// Roll the persistent tail to hist[d_prev_accept[0]-1] when > 0 (launch BEFORE
// breadgin_qsa_pool_append so the group-mean gather sees the rolled tail).
int breadgin_qsa_tail_roll_d(
    const void* hist_k_bf16, const float* hist_cs_f32,
    const int* d_prev_accept,
    void* tail_k_bf16, float* tail_cs_f32);

// Per-row tail-state history: hist[s] = tail state after row s (same rank math
// as qsa_tail_update_kernel); the persistent tail is NOT advanced.
int breadgin_qsa_tail_update_spec_d(
    const void* k_raw_bf16, const float* cos_f32, const float* sin_f32,
    const int* d_past,
    const void* tail_k_bf16, const float* tail_cs_f32,
    void* hist_k_bf16, float* hist_cs_f32,
    int S, int B);

// Indexer: scores = relu(sum_h q_h.k_pool[g]) / sqrt(128) over visible
// blocks; stable top-512; out indices [B,S,2051] i32 (-1 = unselected).
// q_idx: [B,S,4,128] bf16 (normed+roped); pool: [B,max_blocks,128] bf16.
int breadgin_qsa_indexer_topk(
    const void* q_idx_bf16, const void* pool_bf16,
    const int* d_past, int* indices_out,
    int S, int B, int max_blocks);

// Sparse attention over 2051 selected indices per query; q [B,S,HQ,256] bf16
// (normed+roped), k/v caches [B,2,max_seq,256] bf16, out [B,S,HQ,256] bf16.
// Works for prefill (S>1) and decode (S=1); graph-safe.
int breadgin_qsa_attn(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    const int* indices_i32, void* out_bf16,
    int S, int B, int max_seq, int HQ, int HKV);

// MTP-only variants (drafter path ONLY; shared kernels above untouched).
// Same signatures/semantics as the shared kernels; bitwise-identical outputs,
// restructured for the drafter's tiny batch (S=1..2, B=1).
int breadgin_qsa_indexer_topk_mtp(
    const void* q_idx_bf16, const void* pool_bf16,
    const int* d_past, int* indices_out,
    int S, int B, int max_blocks);

// MAIN-MODEL-PATH parallel variant of breadgin_qsa_indexer_topk (env
// BREADGIN_QSA_TOPK_PAR=1): MTP-variant rank-count selection, BITWISE-identical
// output (same blocks, same order, ties -> lowest index).
int breadgin_qsa_indexer_topk_par(
    const void* q_idx_bf16, const void* pool_bf16,
    const int* d_past, int* indices_out,
    int S, int B, int max_blocks);
int breadgin_qsa_attn_mtp(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    const int* indices_i32, void* out_bf16,
    int S, int B, int max_seq, int HQ, int HKV);

// ---------------------------------------------------------------------------
// Qwen4: router (softmax top-k renorm), hyper-connections (qhc), PLE (qple).
// Math: notes/qwen4/HC_PLE_ROUTER_MATH.md. The GLM sigmoid router and GLM mHC
// kernels are separate families (RouterKind dispatch) and are NOT modified.
// ---------------------------------------------------------------------------

// FP32 softmax over E logits -> top-K ON PROBABILITIES -> renorm (sum of top-K,
// +1e-20 guard). NO bias, NO scaling factor. Tie-break: lowest index wins.
// logits [S,E] f32; out idx [S,K] i32, weights [S,K] f32; optional expert_hist
// [E] u32 telemetry (atomicAdd, mirrors the GLM router kernel behavior).
int breadgin_qwen4_router_topk(
    const float* router_logits_f32, int32_t* topk_idx_out, float* topk_weights_out,
    int S, int E, int K);
int breadgin_qwen4_router_topk_hist(
    const float* router_logits_f32, int32_t* topk_idx_out, float* topk_weights_out,
    uint32_t* expert_hist_u32, int S, int E, int K);

// Grouped RMSNorm with (1 + w) weight semantics: out = bf16(f32(x) *
// rsqrt(mean(sq(group)) + eps) * (1 + f32(w))). x/out [S,C] bf16, w [C] bf16,
// C % G == 0. Used for hc_norm / norm_key / norm_query / norm_conv.
int breadgin_qhc_norm(const void* x_bf16, const void* w_bf16, void* out_bf16,
                  int S, int C, int G, float eps);

// y = silu(x / div) elementwise (down-proj path); y = 2*sigmoid(x / div)
// (block_inject path). BF16 in/out, f32 math.
int breadgin_qhc_silu_div(const void* x_bf16, void* y_bf16, long n, float div);
int breadgin_qhc_sigmoid2_div(const void* x_bf16, void* y_bf16, long n, float div);
// y = sigmoid(x) elementwise (up-proj output path). BF16 in/out, f32 math.
int breadgin_qhc_sigmoid(const void* x_bf16, void* y_bf16, long n);

// mixed[s,d] = (1/HC) * sum_h mix_w[s,h,d] * normed[s,h,d]; f32 accum.
// mix_w/normed [S,HC*H] bf16 (mix_w post-sigmoid), out [S,H] bf16.
int breadgin_qhc_mix_mean(const void* mix_w_bf16, const void* normed_bf16,
                      void* out_bf16, int S, int HC, int H);

// out[s,h,d] = hyper[s,h,d] + layer_out[s,d] * inj_w[s,h]; f32 math.
// hyper/out [S,HC*H], layer_out [S,H], inj_w [S,HC].
int breadgin_qhc_inject_apply(const void* hyper_bf16, const void* layer_out_bf16,
                          const void* inj_w_bf16, void* out_bf16,
                          int S, int HC, int H, int inj_stride);

// Fused hyper-connection mix chain (qwen4 decode-perf DP2c), 2 launches:
// fused_down = qhc_norm + down GEMV + silu_div (writes inv_rms scratch [S,HC]
// f32, the normed buffer and low); fused_up = up GEMV + sigmoid + mix_mean
// (+ inject GEMV + sigmoid2_div when w_inj/inj non-null). Requires HC <= 8,
// (HC*D) % LR == 0 and (HC*D)/LR <= 32 (qwen4: D=2048, HC=4, LR=256).
// Row-invariant in S (spec-decode losslessness); accumulation order differs
// from the unfused chain (re-baselined by design).
int breadgin_qhc_fused_down(const void* x_bf16, const void* w_norm_bf16,
                        const void* w_down_bf16, float* inv_rms_f32,
                        void* normed_bf16, void* low_bf16,
                        int S, int D, int HC, int LR, float eps);
int breadgin_qhc_fused_up(const void* normed_bf16, const void* w_up_bf16,
                      const void* w_inj_bf16, const void* low_bf16,
                      void* mixw_bf16, void* mixed_bf16, void* inj_bf16,
                      int S, int D, int HC, int LR);

// qwen4 grouped GDN in-projections (decode-perf DP2c): the four M<=8 GEMMs of
// a GDN layer (in_proj_qkv/a/b/z, all K=D) in ONE launch. Per-row math and
// accumulation order are BIT-IDENTICAL to the unfused breadgin_linear_bf16_q4
// dispatch (mma split-K WARPS=8 bodies for qkv/z, small_n bodies for a/b).
// Requires 1 <= M <= 8 and K % 8 == 0.
int breadgin_qgdn_proj_grouped(const void* x_bf16,
                          const void* w_qkv, void* y_qkv, int n_qkv,
                          const void* w_a, void* y_a, int n_a,
                          const void* w_b, void* y_b, int n_b,
                          const void* w_z, void* y_z, int n_z,
                          int M, int K);

// qwen4 int8 W8A16 group-128 GDN decode projections (BREADGIN_GDN_INT8=1, default
// OFF): w_qkv_i8/w_z_i8 are int8 [N, K] with bf16 scales s_qkv/s_z [N, K/128]
// (symmetric max-abs per 128-group, quantized at load by breadgin_qgdn_quant_i8);
// dequant to bf16 in-register, same mma.sync + fp32 accumulation as the BF16
// grouped kernel. a/b stay BF16. Requires 1 <= M <= 8 and K % 128 == 0.
int breadgin_qgdn_proj_grouped_int8(const void* x_bf16,
                               const void* w_qkv_i8, const void* s_qkv, void* y_qkv, int n_qkv,
                               const void* w_a, void* y_a, int n_a,
                               const void* w_b, void* y_b, int n_b,
                               const void* w_z_i8, const void* s_z, void* y_z, int n_z,
                               int M, int K);

// qwen4 int8 out_proj decode GEMM (M <= 8, K % 128 == 0): same int8 mma
// framework, single group; replaces the cuBLAS bf16 dispatch when
// BREADGIN_GDN_INT8=1.
int breadgin_qgdn_out_i8(const void* x_bf16, const void* w_i8, const void* s_bf16,
                    void* y_bf16, int M, int N, int K);

// qwen4 int8 out_proj SPLIT-K decode GEMM (M <= 8, K % 128 == 0): K split into
// KSPLIT = clamp(K/128, 1, 8) chunks (each a multiple of 128 -> scales never
// straddle a chunk boundary); f32 partials [KSPLIT, M, N] written to part_f32
// (caller scratch, fixed address -> graph-safe), then a fixed-chunk-order
// deterministic reduce -> bf16 y [M, N]. 2 launches. Replaces breadgin_qgdn_out_i8
// on the BREADGIN_GDN_INT8 decode path (occupancy: KSPLIT*(N/16) blocks vs N/16).
// Accumulation order differs from the non-split path (re-baselined by design).
int breadgin_qgdn_out_i8_splitk(const void* x_bf16, const void* w_i8, const void* s_bf16,
                            void* part_f32, void* y_bf16, int M, int N, int K);

// Load-time int8 group-128 quantization: BF16 [N, K] -> int8 [N, K] + bf16
// scales [N, K/128] (symmetric max-abs per 128-group, scale = max/127).
// Deterministic, no atomics. Requires K % 128 == 0.
int breadgin_qgdn_quant_i8(const void* w_bf16, void* w_i8, void* s_bf16,
                       int N, int K);

// qwen4 int8 HC mix-chain down+inj SPLIT-K decode GEMMs (BREADGIN_HC_INT8=1,
// default OFF; DP5 phase 2): down [256, K] and inj [16, K] int8 W8A16
// group-128 weights (quantized at load by breadgin_qgdn_quant_i8) share ONE
// split-K launch — grid (16 down row-tiles + 1 inj row-tile) x KSPLIT =
// clamp(K/128, 1, 8) K-chunks — writing f32 partials [KSPLIT, M, 256] ++
// [KSPLIT, M, 16] to part_f32 (caller scratch, fixed address -> graph-safe),
// then a fixed-chunk-order deterministic reduce -> bf16 y_down [M, 256] and
// (when has_inj) y_inj [M, 16]. 2 launches. The branch RMS norm is FUSED
// into the x-load (x is the RAW hyper stream [M, K]; w_norm is hc_norm [K];
// each K-chunk must lie within one branch: (K/hc) % (K/ksplit) == 0) and the
// reduce FOLDS the chain's elementwise epilogues: y_down = silu(x/div),
// y_inj = 2*sigmoid(x/div) (f32 math, ONE bf16 round — replaces the separate
// breadgin_qhc_norm / breadgin_qhc_silu_div / breadgin_qhc_sigmoid2_div launches on the
// int8 decode path). Requires 1 <= M <= 8 and K % 128 == 0. The chain's up
// GEMM [8192, 256] uses breadgin_qhc_up_i8 (sigmoid epilogue baked in).
int breadgin_qhc_down_inj_i8_splitk(const void* x_bf16, const void* w_norm_bf16,
                                const void* w_down_i8, const void* s_down,
                                const void* w_inj_i8, const void* s_inj,
                                void* part_f32, void* y_down_bf16, void* y_inj_bf16,
                                int M, int K, int has_inj, float div,
                                int hc, float eps);

// qwen4 int8 HC up decode GEMM with FUSED sigmoid epilogue (BREADGIN_HC_INT8=1,
// default OFF): y = sigmoid(x @ W^T) — the chain's separate breadgin_qhc_sigmoid
// launch is folded into the GEMM epilogue (f32 accumulator, ONE bf16 round).
// Same int8 mma framework as breadgin_qgdn_out_i8. Requires 1 <= M <= 8 and
// K % 128 == 0.
int breadgin_qhc_up_i8(const void* x_bf16, const void* w_i8, const void* s_bf16,
                   void* y_bf16, int M, int N, int K);

// qwen4 HC mix_mean with INLINE branch RMS norm + wide grid (BREADGIN_HC_INT8
// decode path only): mixed[s,d] = (1/hc) * sum_h mix_w[s,h,d] *
// bf16(x[s,h,d] * inv_rms[s,h] * (1 + hc_norm[h*H+d])) — the normed buffer is
// never materialized (the splitk kernel applies the same norm fused).
// Per-(s,d) math and accumulation order are identical to breadgin_qhc_mix_mean
// (bitwise-identical for the same normed values); the grid is S*(H/256)
// blocks instead of S (the plain kernel is latency-bound at decode shapes).
// Requires H % 256 == 0 and 1 <= hc <= 8.
int breadgin_qhc_mix_mean_norm(const void* mix_w_bf16, const void* x_bf16,
                           const void* w_norm_bf16, void* out_bf16,
                           int S, int HC, int H, float eps);

// qwen4 lm_head fast GEMV (decode-perf DP2c): warp-per-row uint4-vectorized
// BF16 GEMV, f32 out, for the large-V lm_head (M <= 8, K % 8 == 0).
// Row-invariant in M; accumulation order differs from the sinv mma path
// (logits re-baselined by design).
int breadgin_lm_head_fast(const void* x_bf16, const void* w_bf16, float* y_f32,
                      int M, int N, int K);

// PLE hash + gather: per token, mixed_block = XOR_p (tok[p] * multipliers[p])
// (tok NEWEST first: tok_cur uses multipliers[0]); bigram block -> heads
// [0, hpb), trigram -> [hpb, heads); row[h] = (mixed % head_sizes[h]) +
// head_offsets[h]; gather FP8 E4M3 rows from table [rows, RD], dequant x
// weight_scale[1] (BF16), out [S, heads*RD] bf16. Table is a raw device
// pointer (placement-agnostic). Graph-safe.
int breadgin_qple_hash_gather(
    const int* tok_cur, const int* tok_prev1, const int* tok_prev2,
    const unsigned long long* multipliers,
    const unsigned long long* head_sizes, const unsigned long long* head_offsets,
    const void* table_fp8, const void* weight_scale_bf16,
    void* out_bf16, int S, int heads, int heads_per_block, int row_dim);

// Agnes-3.1-Flash BF16 PLE hash + gather (raw BF16 table, no weight_scale).
int breadgin_qple_hash_gather_bf16(
    const int* tok_cur, const int* tok_prev1, const int* tok_prev2,
    const unsigned long long* multipliers,
    const unsigned long long* head_sizes, const unsigned long long* head_offsets,
    const void* table_bf16, void* out_bf16, int S, int heads, int heads_per_block, int row_dim);

// Agnes-3.1-Flash per-row INT8 PLE hash + gather (19.07 GiB INT8 + BF16 row scales).
int breadgin_qple_hash_gather_i8(
    const int* tok_cur, const int* tok_prev1, const int* tok_prev2,
    const unsigned long long* multipliers,
    const unsigned long long* head_sizes, const unsigned long long* head_offsets,
    const void* table_i8, const void* row_scales_bf16,
    void* out_bf16, int S, int heads, int heads_per_block, int row_dim);

// Agnes-3.1-Flash BF16 fused 3D MoE routed experts (deterministic, zero atomicAdd).
int breadgin_agnes_moe_bf16_gemv(
    const void* X_bf16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    const void* gate_up_bf16,
    const void* down_bf16,
    void* scratch_inter_bf16,
    float* Y_acc_f32,
    int S, int topk, int hidden_size, int moe_inter_size);

// Agnes-3.1-Flash W8A16 Group-128 INT8 fused 3D MoE routed experts (deterministic, zero atomicAdd).
int breadgin_agnes_moe_i8_gemv(
    const void* X_bf16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    const void* gate_up_i8,
    const void* gate_up_s,
    const void* down_i8,
    const void* down_s,
    void* scratch_inter_bf16,
    float* Y_acc_f32,
    int S, int topk, int hidden_size, int moe_inter_size);

// Zero-sync on-GPU QSA RoPE cos/sin generator (reads d_past[0], graph-safe).
int breadgin_qsa_rope_tables_gpu(const int* d_past, float* cos_out, float* sin_out, int S, double theta);
// Zero-sync by-value PLE token writer for S <= 8 (n = 3*S <= 24).
int breadgin_write_ple_toks_small(int32_t* dst, int n, const int32_t* host_src);

// PLE gate: gate[b] = sum_d key_n*query_n / sqrt(H); gate = sign*sqrt(max(|g|,1e-6));
// gated[s,b,d] = sigmoid(gate[b]) * value[s,d]. key_n/query_n/gated [S,HC*H],
// value [S,H].
int breadgin_qple_gate_value(const void* key_normed_bf16, const void* query_normed_bf16,
                         const void* value_bf16, void* gated_bf16,
                         int S, int HC, int H);

// PLE short conv: depthwise causal conv1d kernel K dilation DIL + silu, then
// optional residual add (out = conv + residual). x/y [S,C] bf16, w [C,K],
// state [C,(K-1)*DIL] bf16 in/out (oldest first; new state = (old ++ x)[-ST:]).
int breadgin_qple_conv1d_silu(const void* x_bf16, const void* w_bf16,
                          void* state_bf16, const void* residual_bf16,
                          void* y_bf16, int S, int C, int K, int DIL);

// Speculative PLE conv with per-row state history + deferred commit
// (qwen4-only): rolls state from hist[d_prev_accept[0]-1] when > 0, writes
// per-row post-row windows to hist, does NOT advance state.
int breadgin_qple_conv1d_silu_spec_d(const void* x_bf16, const void* w_bf16,
                                 void* state_bf16, void* hist_bf16,
                                 const int* d_prev_accept,
                                 const void* residual_bf16,
                                 void* y_bf16, int S, int C, int K, int DIL);


// ---------------------------------------------------------------------------
// Qwen4 forward glue kernels (wiring helpers). All graph-safe.
// ---------------------------------------------------------------------------

// De-interleave fused q_proj output [S, H*2D] into q/gate halves [S, H, D]
// (view(S,H,2D).chunk(2,-1): q = dims [0,D), gate = dims [D,2D) per block).
int breadgin_qsa_split_qgate(const void* src_bf16, void* q_out_bf16, void* gate_out_bf16,
                         int S, int H, int D);

// Per-head plain RMSNorm, WEIGHT-multiply semantics (Qwen4MoeTextRMSNorm):
// out = bf16(f32(x) * rsqrt(mean(x^2)+eps) * f32(w)); single bf16 rounding.
// x/out [S, H*D] bf16 (heads contiguous), w [D] bf16.
int breadgin_qsa_head_norm(const void* x_bf16, const void* w_bf16, void* out_bf16,
                       int S, int H, int D, float eps);

// Scatter chunk K/V [S, HKV, D] (token-major, post-RoPE) into head-major
// caches [HKV, max_seq, D] at absolute positions d_past[0]..+S-1.
int breadgin_qsa_cache_append(const void* k_bf16, const void* v_bf16,
                          void* k_cache_bf16, void* v_cache_bf16,
                          const int* d_past, int S, int HKV, int D, int max_seq);

// QSA output gating: out = bf16(f32(out) * sigmoid(f32(gate))), in-place.
// out/gate [n] bf16 (gate de-interleaved, contiguous).
int breadgin_qsa_mul_sigmoid(void* out_bf16, const void* gate_bf16, long n);

// Qwen4 MoE shared-expert gating: out = bf16(routed_f32 + sigmoid(gate[s]) * shared).
// gate [S] bf16, shared [S,D] bf16, routed acc [S,D] f32, out [S,D] bf16.
int breadgin_qwen4_shared_gate(const void* gate_bf16, const void* shared_bf16,
                           const float* routed_f32, void* out_bf16, int S, int D);

// Qwen4 MTP routed-MoE GPU accumulation: out[s,d] = sum_k w[s,k]*y[(s*K+k)*D+d]
// (f32, k-ascending order — bitwise identical to the old host accumulation).
// y [S*K, D] f32 per-assignment outputs, w [S,K] f32, out [S,D] f32.
int breadgin_qwen4_moe_scatter_add(const float* y, const float* w, float* out,
                              int S, int K, int D);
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

int nemochonk_causal_conv1d_silu_k4_prefill_bf16(
    const void* x_in_bf16, const void* weight_bf16, void* conv_state_bf16,
    void* x_out_bf16, int S, int C);

int nemochonk_gdp_recurrent_wy_bf16(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, void* wy_scratch, int wy_max_chunks, void* out_bf16,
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
    int32_t* topk_indices_out, float* scratch_scores_f32, int32_t* scratch_work_i32,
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

// W4 Group-32 hardware __dp4a draft LM head (453 MB vs 805 MB INT8; supports S=1..2!)
int nemochonk_quantize_bf16_to_w4_g32(
    const void* w_bf16, uint8_t* w_q4, void* scales_f16, int N, int K);
int nemochonk_lm_head_w4_argmax_bf16(
    const void* x_bf16, const uint8_t* w_q4, const void* scales_f16,
    void* scratch_buf, int32_t* out_argmax, int S, int N, int K);
int nemochonk_lm_head_w4_logits_bf16(
    const void* x_bf16, const uint8_t* w_q4, const void* scales_f16,
    float* out_logits_f32, int S, int N, int K);

// GPU-side repetition penalty + batch sampler + exact stochastic speculative rejection sampler
int nemochonk_apply_rep_penalty_f32_dev(
    float* logits_f32, const int32_t* d_recent_ids, int recent_len,
    const int32_t* d_extra_toks, int S, int V, float rep_penalty);
int nemochonk_sample_batch_f32_dev(
    const float* logits_f32, void* sample_scratch_buf,
    int S, int V, float temp, float min_p, int top_k, float top_p,
    const uint64_t* d_seeds, int32_t* d_out_toks,
    float* d_out_q_meta, int32_t* d_out_q_tid);
int nemochonk_spec_reject_sample_f32_dev(
    const float* target_logits_f32, const float* draft_logits_f32,
    const int32_t* d_draft_ids, const float* d_draft_q_meta, const int32_t* d_draft_q_tid,
    void* sample_scratch_buf,
    int S, int num_drafts, int V, float temp, float min_p, int top_k, float top_p,
    const uint64_t* d_seeds, int32_t* d_out_toks, int32_t* d_out_accepted);

// ============================================================================
// Dory 2.0-4B (`dory2`) Native SM80 Kernels (`cuda/dory2_kernels.cu`)
// ============================================================================
int dory2_embed_lookup_bf16(
    const void* embed_w_bf16, const int32_t* d_token_ids, void* out_bf16, int S, int D);
int dory2_relu2_bf16(const void* x_bf16, void* out_bf16, int n_elems);
int dory2_add_bf16(const void* a_bf16, const void* b_bf16, void* out_bf16, int n_elems);
int dory2_vec_mul_row_bf16(
    const void* x_bf16, const void* vec_bf16, void* out_bf16, int S, int R);
int dory2_rmsnorm_film_bf16(
    const void* x_bf16, const void* norm_w_bf16,
    const void* scale_bf16, const void* shift_bf16,
    void* out_bf16, int S, int D, float eps);
int dory2_seam_entry_bf16(
    const void* loop_input_bf16, const void* h_in_bf16, const void* entry_norm_bf16,
    const void* entry_scale_bf16, const void* entry_shift_bf16, const void* input_mix_bf16,
    void* out_bf16, int S, int D, float eps);
int dory2_residual_gate_add_bf16(
    const void* residual_bf16, const void* branch_bf16, const void* gate_bf16,
    void* out_bf16, int S, int D);
int dory2_state_update_exit_bf16(
    const void* state_bf16, const void* x_cur_bf16,
    const void* proj_logits_bf16, const void* proj_bias_bf16,
    const float* alpha_softplus_f32, const void* exit_gate_bf16,
    void* out_state_bf16, int S, int D);
int dory2_split_gdp_in_bf16(
    const void* fused_bf16, void* z_out_bf16, void* conv_in_bf16,
    void* b_raw_bf16, void* a_raw_bf16,
    int S, int vd, int conv_dim, int m_hv, int hv);
int dory2_gdp_gates_f32(
    const void* a_raw_bf16, const void* b_raw_bf16,
    const float* neg_exp_a_f32, const float* dt_bias_f32,
    float* g_out_f32, float* beta_out_f32,
    int S, int hv, int num_hh);
int dory2_gdp_conv_split_l2norm_bf16(
    const void* conv_out_bf16, void* v_out_bf16, void* k_hat_bf16, void* q_hat_bf16,
    int S, int m, int hv, int dv, int hk, int dk);
int dory2_gdp_recurrent_dk64_dv32_bf16(
    const void* q_hat_bf16, const void* k_hat_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, void* out_bf16,
    int S, int hv, int hk, int num_hh);
int dory2_gdp_wy_prefill_dk64_dv32_bf16(
    const void* q_hat_bf16, const void* k_hat_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, void* wy_scratch, int wy_max_chunks, void* out_bf16,
    int S, int hv, int hk, int num_hh);
size_t dory2_gdp_wy_chunk_bytes();
int dory2_split_gqa_qkv_append_bf16(
    const void* qkv_bf16, void* q_out_bf16, void* k_cache_bf16, void* v_cache_bf16,
    int S, int start_pos, int q_dim, int kv_dim);
int dory2_gqa_nope_attn_bf16(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    void* out_bf16, float* split_scratch_f32,
    int S, int start_pos, int nq, int nkv, int hd, float scale);
int dory2_split_gqa_qkv_append_dev_bf16(
    const void* qkv_bf16, void* q_out_bf16, void* k_cache_bf16, void* v_cache_bf16,
    int S, const int32_t* d_start_pos, int q_dim, int kv_dim);
int dory2_gqa_nope_decode_dev_bf16(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    void* out_bf16, float* split_scratch_f32,
    const int32_t* d_start_pos, int nq, int nkv, int hd, float scale);
int dory2_conv1d_silu_k4_spec_bf16(
    const void* x_in_bf16, const void* weight_bf16, const void* state_in_bf16,
    void* x_out_bf16, void* state_hist_bf16, int S, int C);
int dory2_gdp_recurrent_spec_dk64_dv32_bf16(
    const void* q_hat_bf16, const void* k_hat_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    const float* state_in_f32, float* state_hist_f32, void* out_bf16,
    int S, int hv, int hk, int num_hh);

#ifdef __cplusplus
}
#endif

#endif // BREADGIN_KERNELS_H
