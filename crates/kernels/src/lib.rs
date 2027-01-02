use std::ffi::c_void;
use std::ptr;

/// Native CUDA architecture this binary was compiled against (e.g. `"sm_80"` or `"sm_120"`).
pub const COMPILED_CUDA_ARCH: &str = env!("BREADGIN_COMPILED_CUDA_ARCH");

pub type CublasHandleRaw = *mut c_void;
pub type CudaStreamRaw = *mut c_void;
pub type CudaEventRaw = *mut c_void;
pub type CudaGraphExecRaw = *mut c_void;

extern "C" {
    pub fn breadgin_get_device_count(count: *mut i32) -> i32;
    pub fn breadgin_set_device(device: i32) -> i32;
    pub fn breadgin_sync_device() -> i32;
    pub fn breadgin_mem_get_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
    pub fn breadgin_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn breadgin_free(ptr: *mut c_void) -> i32;
    pub fn breadgin_malloc_host(ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn breadgin_free_host(ptr: *mut c_void) -> i32;
    pub fn breadgin_memset_zero(ptr: *mut c_void, bytes: usize) -> i32;
    pub fn breadgin_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn breadgin_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn breadgin_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn breadgin_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn breadgin_memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn breadgin_memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn breadgin_memcpy_peer(dst: *mut c_void, dst_dev: i32, src: *const c_void, src_dev: i32, bytes: usize) -> i32;
    pub fn breadgin_memcpy_peer_async(dst: *mut c_void, dst_dev: i32, src: *const c_void, src_dev: i32, bytes: usize, stream: CudaStreamRaw) -> i32;

    pub fn breadgin_stream_create(stream: *mut CudaStreamRaw) -> i32;
    pub fn breadgin_stream_destroy(stream: CudaStreamRaw) -> i32;
    pub fn breadgin_stream_sync(stream: CudaStreamRaw) -> i32;
    pub fn breadgin_set_stream(stream: CudaStreamRaw) -> i32;

    pub fn breadgin_event_create(ev: *mut CudaEventRaw) -> i32;
    pub fn breadgin_event_create_timing(ev: *mut CudaEventRaw) -> i32;
    pub fn breadgin_event_destroy(ev: CudaEventRaw) -> i32;
    pub fn breadgin_event_record(ev: CudaEventRaw, stream: CudaStreamRaw) -> i32;
    pub fn breadgin_event_elapsed_ms(a: CudaEventRaw, b: CudaEventRaw, ms_out: *mut f32) -> i32;
    pub fn breadgin_stream_wait_event(stream: CudaStreamRaw, ev: CudaEventRaw) -> i32;
    pub fn breadgin_doorbell_write(d_argmax: *const c_void, d_tokens: *mut c_void, eos: i32,
                               d_ctr: *mut c_void, host_doorbell: *mut c_void) -> i32;
    pub fn breadgin_doorbell_write_b(d_argmax: *const c_void, b: i32,
                                 d_ctr: *mut c_void, host_doorbell: *mut c_void) -> i32;

    pub fn breadgin_graph_begin_capture(stream: CudaStreamRaw) -> i32;
    pub fn breadgin_graph_end_capture_instantiate(stream: CudaStreamRaw, exec_out: *mut CudaGraphExecRaw) -> i32;
    pub fn breadgin_graph_launch(exec: CudaGraphExecRaw, stream: CudaStreamRaw) -> i32;
    pub fn breadgin_graph_exec_destroy(exec: CudaGraphExecRaw) -> i32;

    pub fn breadgin_cublas_create(handle: *mut CublasHandleRaw) -> i32;
    pub fn breadgin_cublas_destroy(handle: CublasHandleRaw) -> i32;
    pub fn breadgin_cublas_set_stream(handle: CublasHandleRaw, stream: CudaStreamRaw) -> i32;

    pub fn breadgin_write_i32_2(dst: *mut i32, v0: i32, v1: i32) -> i32;
    pub fn breadgin_write_i32_4(dst: *mut i32, v0: i32, v1: i32, v2: i32, v3: i32) -> i32;
    pub fn breadgin_write_i32_8(
        dst: *mut i32, n: i32,
        v0: i32, v1: i32, v2: i32, v3: i32,
        v4: i32, v5: i32, v6: i32, v7: i32,
    ) -> i32;

    pub fn breadgin_embedding_bf16(embed_table: *const c_void, d_tokens: *const i32, out: *mut c_void, s: i32, d: i32) -> i32;
    pub fn breadgin_linear_bf16(handle: CublasHandleRaw, x: *const c_void, w: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32) -> i32;
    pub fn breadgin_linear_bf16_to_f32(handle: CublasHandleRaw, x: *const c_void, w: *const c_void, y: *mut f32, m: i32, n: i32, k: i32) -> i32;
    pub fn breadgin_linear_bf16_to_f32_sinv(handle: CublasHandleRaw, x: *const c_void, w: *const c_void, y: *mut f32, m: i32, n: i32, k: i32) -> i32;
    // Qwen4-only row-invariant variants (spec-decode losslessness).
    pub fn breadgin_linear_bf16_q4(handle: CublasHandleRaw, x: *const c_void, w: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32) -> i32;
    pub fn breadgin_linear_bf16_to_f32_q4(handle: CublasHandleRaw, x: *const c_void, w: *const c_void, y: *mut f32, m: i32, n: i32, k: i32) -> i32;
    pub fn breadgin_linear_f32_wbf16_to_f32(x: *const f32, w_bf16: *const c_void, y: *mut f32, m: i32, n: i32, k: i32) -> i32;

    pub fn breadgin_w4a16_gate_up_swiglu(
        x_bf16: *const c_void,
        w_gate_packed: *const i32, w_gate_scale_bf16: *const c_void,
        w_up_packed: *const i32, w_up_scale_bf16: *const c_void,
        out_bf16: *mut c_void, m: i32, n_inter: i32, k: i32, swiglu_limit: f32,
    ) -> i32;

    pub fn breadgin_w4a16_gemv_accum(
        x_bf16: *const c_void, w_packed: *const i32, w_scale_bf16: *const c_void,
        weights_f32: *const f32, y_f32: *mut f32, m: i32, n: i32, k: i32,
    ) -> i32;

    pub fn breadgin_w4a16_expert_tokens_accum(
        x_bf16: *const c_void, d_tok_indices: *const i32, d_tok_weights: *const f32, n_tok: i32,
        w_gate_packed: *const i32, w_gate_scale_bf16: *const c_void,
        w_up_packed: *const i32, w_up_scale_bf16: *const c_void,
        w_down_packed: *const i32, w_down_scale_bf16: *const c_void,
        scratch_inter_bf16: *mut c_void, y_f32: *mut f32,
        hidden_size: i32, moe_inter_size: i32, swiglu_limit: f32,
    ) -> i32;

    pub fn breadgin_repack_w4a16_marlin(
        w_in: *const i32, s_in_bf16: *const c_void,
        w_out: *mut c_void, s_out_f16: *mut c_void,
        n: i32, k: i32,
    ) -> i32;

    pub fn breadgin_moe_w4a16_marlin_gpu(
        x_bf16: *const c_void,
        d_topk_idx: *const i32,
        d_topk_w: *const f32,
        d_gate_p_ptrs: *const *const c_void,
        d_gate_s_ptrs: *const *const c_void,
        d_up_p_ptrs: *const *const c_void,
        d_up_s_ptrs: *const *const c_void,
        d_down_p_ptrs: *const *const c_void,
        d_down_s_ptrs: *const *const c_void,
        scratch_x_f16: *mut c_void,
        scratch_dedup_i32: *mut i32,
        scratch_dedup_w: *mut f32,
        scratch_inter_f16: *mut c_void,
        scratch_partials_f32: *mut f32,
        y_f32: *mut f32,
        s: i32,
        topk: i32,
        hidden_size: i32,
        moe_inter_size: i32,
        swiglu_limit: f32,
    ) -> i32;

    /// Deterministic variant (qwen4): S <= 8 goes through the prefill16
    /// partials+reduce path (the decode path's FP32 atomicAdd reduction is
    /// warp-scheduling order dependent -> run-to-run token jitter).
    pub fn breadgin_moe_w4a16_marlin_gpu_deterministic(
        x_bf16: *const c_void,
        d_topk_idx: *const i32,
        d_topk_w: *const f32,
        d_gate_p_ptrs: *const *const c_void,
        d_gate_s_ptrs: *const *const c_void,
        d_up_p_ptrs: *const *const c_void,
        d_up_s_ptrs: *const *const c_void,
        d_down_p_ptrs: *const *const c_void,
        d_down_s_ptrs: *const *const c_void,
        scratch_x_f16: *mut c_void,
        scratch_dedup_i32: *mut i32,
        scratch_dedup_w: *mut f32,
        scratch_inter_f16: *mut c_void,
        scratch_partials_f32: *mut f32,
        y_f32: *mut f32,
        s: i32,
        topk: i32,
        hidden_size: i32,
        moe_inter_size: i32,
        swiglu_limit: f32,
    ) -> i32;

    /// Qwen4-only GEMV MoE for decode/verify batch sizes (engine default for
    /// S <= 8; BREADGIN_MOE_GEMV=0 opts out). Same Marlin-repacked weight layout;
    /// scratch_inter_f16 is used as
    /// [S*topk, moe_inter_size] fp16 (NOT the Marlin [64,8,N] layout);
    /// scratch_x_f16 / dedup scratch unused. Deterministic fixed-order FP32
    /// accumulation; per-row output is bitwise independent of S; Y_f32 =
    /// sum_j w_j * down_out via the partials reduce.
    #[allow(clippy::too_many_arguments)]
    pub fn breadgin_qwen4_moe_gemv(
        x_bf16: *const c_void,
        d_topk_idx: *const i32,
        d_topk_w: *const f32,
        d_gate_p_ptrs: *const *const c_void,
        d_gate_s_ptrs: *const *const c_void,
        d_up_p_ptrs: *const *const c_void,
        d_up_s_ptrs: *const *const c_void,
        d_down_p_ptrs: *const *const c_void,
        d_down_s_ptrs: *const *const c_void,
        scratch_inter_f16: *mut c_void,
        scratch_partials_f32: *mut f32,
        y_f32: *mut f32,
        s: i32,
        topk: i32,
        hidden_size: i32,
        moe_inter_size: i32,
        swiglu_limit: f32,
    ) -> i32;

    /// Qwen4-only PERSISTENT fused MoE decode (BREADGIN_MOE_PERSIST=1, default
    /// OFF). ONE launch per MoE layer replacing the GEMV path's three:
    /// persistent co-resident grid, warp-granular work handout via global
    /// atomic counters (distribution only — values are never atomically
    /// combined), fixed-k-order topk reduce folded block-wide by the block
    /// that completes a token's last down tile (output float4 range split
    /// across the block's warps; fixed k-order sum per element). Same
    /// Marlin-repacked weight layout and scratch contract as
    /// [`breadgin_qwen4_moe_gemv`] (scratch_inter_f16 = [S*topk, moe_inter_size]
    /// fp16, scratch_partials_f32 = [S*topk, hidden] f32). `ctr` = ZEROED u32
    /// buffer of >= 256 entries (persistent counters: handout/done/arrive);
    /// the kernel re-zeroes it at the end so it stays valid across launches
    /// and CUDA-graph replays — nothing else may alias it. Determinism
    /// contract identical to the GEMV path: per-row fixed-order FP32
    /// accumulation, output bitwise independent of S and run-to-run.
    #[allow(clippy::too_many_arguments)]
    pub fn breadgin_qwen4_moe_gemv_persist(
        x_bf16: *const c_void,
        d_topk_idx: *const i32,
        d_topk_w: *const f32,
        d_gate_p_ptrs: *const *const c_void,
        d_gate_s_ptrs: *const *const c_void,
        d_up_p_ptrs: *const *const c_void,
        d_up_s_ptrs: *const *const c_void,
        d_down_p_ptrs: *const *const c_void,
        d_down_s_ptrs: *const *const c_void,
        scratch_inter_f16: *mut c_void,
        scratch_partials_f32: *mut f32,
        y_f32: *mut f32,
        ctr: *mut u32,
        s: i32,
        topk: i32,
        hidden_size: i32,
        moe_inter_size: i32,
        swiglu_limit: f32,
    ) -> i32;

    pub fn breadgin_moe_w4a16_gpu_all(
        x_bf16: *const c_void,
        d_topk_idx: *const i32,
        d_topk_w: *const f32,
        d_gate_p_ptrs: *const *const c_void,
        d_gate_s_ptrs: *const *const c_void,
        d_up_p_ptrs: *const *const c_void,
        d_up_s_ptrs: *const *const c_void,
        d_down_p_ptrs: *const *const c_void,
        d_down_s_ptrs: *const *const c_void,
        scratch_inter_bf16: *mut c_void,
        y_f32: *mut f32,
        s: i32,
        topk: i32,
        hidden_size: i32,
        moe_inter_size: i32,
        swiglu_limit: f32,
    ) -> i32;

    pub fn breadgin_rmsnorm_bf16(x: *const c_void, weight: *const c_void, out: *mut c_void, m: i32, d: i32, eps: f32) -> i32;
    pub fn breadgin_rmsnorm_gated_bf16(x: *const c_void, gate: *const c_void, weight: *const c_void, out: *mut c_void, m: i32, num_heads: i32, head_dim: i32, eps: f32) -> i32;
    pub fn breadgin_layernorm_bf16(x: *const c_void, weight: *const c_void, bias: *const c_void, out: *mut c_void, m: i32, d: i32, eps: f32) -> i32;
    pub fn breadgin_clamped_swiglu_bf16(gate: *const c_void, up: *const c_void, out: *mut c_void, n_elems: i32, limit: f32) -> i32;
    pub fn breadgin_clamped_swiglu_fused_bf16(gate_up: *const c_void, out: *mut c_void, s: i32, inter: i32, limit: f32) -> i32;
    pub fn breadgin_swiglu_bf16(gate: *const c_void, up: *const c_void, out: *mut c_void, n_elems: i32) -> i32;
    pub fn breadgin_split_2d_bf16(src: *const c_void, out_a: *mut c_void, out_b: *mut c_void, s: i32, dim_a: i32, dim_b: i32) -> i32;
    pub fn breadgin_split_fgb_bf16(fgb_in: *const c_void, f_out: *mut c_void, g_out: *mut c_void, b_out: *mut c_void, s: i32, hd: i32, h: i32) -> i32;
    pub fn breadgin_dsa_split_norm_bf16(
        in_proj: *const c_void,
        q_a_ln_w: *const c_void, kv_a_ln_w: *const c_void,
        idx_k_ln_w: *const c_void, idx_k_ln_b: *const c_void,
        q_resid_out: *mut c_void, kv_a_norm_out: *mut c_void, idx_k_out: *mut c_void, idx_gate_out: *mut c_void, idx_w_out: *mut c_void,
        s: i32, q_rank: i32, kv_rank: i32, id: i32, ih: i32, rms_eps: f32, ln_eps: f32,
    ) -> i32;
    pub fn breadgin_add_bf16(a: *const c_void, b: *const c_void, out: *mut c_void, n_elems: i32) -> i32;
    pub fn breadgin_add_f32_bf16_to_bf16(a_f32: *const f32, b_bf16: *const c_void, out_bf16: *mut c_void, n_elems: i32) -> i32;

    pub fn breadgin_mhc_expand_bf16(x_bf16: *const c_void, streams_bf16: *mut c_void, s: i32, h: i32, d: i32) -> i32;
    pub fn breadgin_mhc_head_mean_bf16(streams_bf16: *const c_void, out_bf16: *mut c_void, s: i32, h: i32, d: i32) -> i32;
    pub fn breadgin_mhc_pre_norm(
        handle: CublasHandleRaw,
        streams_bf16: *const c_void, fn_bf16: *const c_void, base_f32: *const f32, scale_f32: *const f32,
        norm_weight_bf16: *const c_void,
        scratch_flat_f32: *mut f32, scratch_mix_f32: *mut f32, post_f32: *mut f32, comb_f32: *mut f32,
        collapsed_bf16: *mut c_void, normed_bf16: *mut c_void,
        s: i32, h: i32, d: i32, rms_eps: f32, hc_eps: f32, sinkhorn_iters: i32,
    ) -> i32;
    pub fn breadgin_mhc_pre(
        streams_bf16: *const c_void, fn_bf16: *const c_void, base_f32: *const f32, scale_f32: *const f32,
        scratch_flat_f32: *mut f32, scratch_mix_f32: *mut f32, post_f32: *mut f32, comb_f32: *mut f32,
        collapsed_bf16: *mut c_void, s: i32, h: i32, d: i32, rms_eps: f32, hc_eps: f32, sinkhorn_iters: i32,
    ) -> i32;
    pub fn breadgin_mhc_combine(
        residual_bf16: *const c_void, sublayer_bf16: *const c_void, post_f32: *const f32, comb_f32: *const f32,
        out_streams_bf16: *mut c_void, s: i32, h: i32, d: i32,
    ) -> i32;

    pub fn breadgin_causal_conv1d_silu_bf16(
        x_in_bf16: *const c_void, weight_bf16: *const c_void, conv_state_bf16: *mut c_void, x_out_bf16: *mut c_void,
        s: i32, c: i32, k: i32,
    ) -> i32;

    pub fn breadgin_causal_conv1d_silu_spec_bf16(
        x_in_bf16: *const c_void, weight_bf16: *const c_void, conv_state_in_bf16: *const c_void,
        conv_hist_out_bf16: *mut c_void, x_out_bf16: *mut c_void, s: i32, c: i32, k: i32,
    ) -> i32;

    pub fn breadgin_causal_conv1d_silu_spec_d_bf16(
        x_in_bf16: *const c_void, weight_bf16: *const c_void, conv_state_bf16: *mut c_void,
        conv_hist_bf16: *mut c_void, d_prev_accept: *const i32, x_out_bf16: *mut c_void, s: i32, c: i32, k: i32,
    ) -> i32;

    pub fn breadgin_causal_conv1d_silu_qkv_bf16(
        qkv_in_bf16: *const c_void,
        w_q: *const c_void, w_k: *const c_void, w_v: *const c_void,
        st_q: *mut c_void, st_k: *mut c_void, st_v: *mut c_void,
        q_out: *mut c_void, k_out: *mut c_void, v_out: *mut c_void,
        s: i32, c: i32, k: i32,
    ) -> i32;

    pub fn breadgin_causal_conv1d_silu_qkv_spec_d_bf16(
        qkv_in_bf16: *const c_void,
        w_q: *const c_void, w_k: *const c_void, w_v: *const c_void,
        st_q: *mut c_void, st_k: *mut c_void, st_v: *mut c_void,
        hist_q: *mut c_void, hist_k: *mut c_void, hist_v: *mut c_void,
        d_prev_accept: *const i32,
        q_out: *mut c_void, k_out: *mut c_void, v_out: *mut c_void,
        s: i32, c: i32, k: i32,
    ) -> i32;

    pub fn breadgin_kda_save_pending(
        q_in: *const c_void, k_in: *const c_void, v_in: *const c_void,
        g_in: *const f32, beta_in: *const f32,
        pq_out: *mut c_void, pk_out: *mut c_void, pv_out: *mut c_void,
        pg_out: *mut f32, pbeta_out: *mut f32,
        s: i32, qkv_dim: i32, num_heads: i32,
    ) -> i32;

    pub fn breadgin_kda_forget_beta(
        fg_raw_bf16: *const c_void, dt_bias_f32: *const f32, a_log_f32: *const f32, b_raw_bf16: *const c_void,
        g_out_f32: *mut f32, beta_out_f32: *mut f32, s: i32, h: i32, d: i32, lower_bound: f32,
    ) -> i32;

    pub fn breadgin_kda_recurrent(
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32, state_f32: *mut f32, out_bf16: *mut c_void,
        s: i32, h: i32, d: i32,
    ) -> i32;

    pub fn breadgin_kda_recurrent_spec(
        prev_q_bf16: *const c_void, prev_k_bf16: *const c_void, prev_v_bf16: *const c_void,
        prev_g_f32: *const f32, prev_beta_f32: *const f32, prev_accept: i32,
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32, s: i32,
        state_committed_f32: *mut f32, out_bf16: *mut c_void, h: i32, d: i32,
    ) -> i32;

    pub fn breadgin_kda_recurrent_spec_d(
        prev_q_bf16: *const c_void, prev_k_bf16: *const c_void, prev_v_bf16: *const c_void,
        prev_g_f32: *const f32, prev_beta_f32: *const f32, d_prev_accept: *const i32,
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32, s: i32,
        state_committed_f32: *mut f32, out_bf16: *mut c_void, h: i32, d: i32,
    ) -> i32;

    // -----------------------------------------------------------------------
    // Qwen4 Gated DeltaNet (GDN) — linear attention of Qwen4-35B-A3B.
    // Math: notes/qwen4/GDN_MATH.md. Layouts: q/k [B,S,HK,128] bf16,
    // v/out [B,S,HV,128] bf16, g/beta [B,S,HV] f32, state [B,HV,128,128] f32.
    // -----------------------------------------------------------------------

    pub fn breadgin_qgdn_conv1d_silu(
        x_in_bf16: *const c_void, w_bf16: *const c_void,
        st_in_bf16: *const c_void, st_out_bf16: *mut c_void,
        y_out_bf16: *mut c_void, s: i32, c: i32, k: i32, b: i32,
    ) -> i32;

    pub fn breadgin_qgdn_gating(
        a_bf16: *const c_void, b_bf16: *const c_void,
        a_log_f32: *const f32, dt_bias_f32: *const f32,
        g_out_f32: *mut f32, beta_out_f32: *mut f32, n: i32, hv: i32,
    ) -> i32;

    pub fn breadgin_qgdn_recurrent(
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32,
        state_f32: *mut f32, out_bf16: *mut c_void,
        s: i32, b: i32, hk: i32, hv: i32,
    ) -> i32;

    pub fn breadgin_qgdn_recurrent_spec(
        prev_q_bf16: *const c_void, prev_k_bf16: *const c_void, prev_v_bf16: *const c_void,
        prev_g_f32: *const f32, prev_beta_f32: *const f32, prev_accept: i32,
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32, s: i32,
        state_committed_f32: *mut f32, out_bf16: *mut c_void,
        b: i32, hk: i32, hv: i32,
    ) -> i32;

    pub fn breadgin_qgdn_prefill(
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32,
        state_f32: *mut f32, out_bf16: *mut c_void,
        s: i32, b: i32, hk: i32, hv: i32,
    ) -> i32;

    // Qwen4 DFlash2 spec-decode deferred state commit (qwen4-only).
    pub fn breadgin_qgdn_conv1d_silu_spec_d(
        x_in_bf16: *const c_void, w_bf16: *const c_void,
        st_bf16: *mut c_void, hist_bf16: *mut c_void,
        d_prev_accept: *const i32,
        y_out_bf16: *mut c_void, s: i32, c: i32, k: i32,
    ) -> i32;
    pub fn breadgin_qgdn_recurrent_spec_d(
        prev_q_bf16: *const c_void, prev_k_bf16: *const c_void, prev_v_bf16: *const c_void,
        prev_g_f32: *const f32, prev_beta_f32: *const f32,
        d_prev_accept: *const i32,
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32, s: i32,
        state_committed_f32: *mut f32, out_bf16: *mut c_void,
        b: i32, hk: i32, hv: i32,
    ) -> i32;
    pub fn breadgin_qgdn_save_pending(
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32,
        pq_bf16: *mut c_void, pk_bf16: *mut c_void, pv_bf16: *mut c_void,
        pg_f32: *mut f32, pbeta_f32: *mut f32,
        s: i32, qk_dim: i32, v_dim: i32, hv: i32,
    ) -> i32;

    pub fn breadgin_qgdn_norm_gate(
        x_bf16: *const c_void, z_bf16: *const c_void, w_bf16: *const c_void,
        out_bf16: *mut c_void, n: i32, hv: i32, d: i32,
    ) -> i32;

    // FUSED decode recurrent (DP4): reads q/k/v directly from the fused conv
    // output (per-token [q | k | v]), computes gates in-kernel, applies
    // RMSNormGated + sigmoid z gate in the epilogue. Bitwise-identical to the
    // unfused {split, gating, recurrent, norm_gate} sequence.
    pub fn breadgin_qgdn_recurrent_fused(
        y_fused_bf16: *const c_void,
        a_bf16: *const c_void, b_bf16: *const c_void,
        a_log_f32: *const f32, dt_bias_f32: *const f32,
        z_bf16: *const c_void, norm_w_bf16: *const c_void,
        state_f32: *mut f32, out_bf16: *mut c_void,
        s: i32, b: i32, hk: i32, hv: i32,
    ) -> i32;
    pub fn breadgin_qgdn_recurrent_fused_spec_d(
        prev_q_bf16: *const c_void, prev_k_bf16: *const c_void, prev_v_bf16: *const c_void,
        prev_g_f32: *const f32, prev_beta_f32: *const f32,
        d_prev_accept: *const i32,
        y_fused_bf16: *const c_void,
        a_bf16: *const c_void, b_bf16: *const c_void,
        a_log_f32: *const f32, dt_bias_f32: *const f32,
        z_bf16: *const c_void, norm_w_bf16: *const c_void,
        s: i32,
        state_committed_f32: *mut f32, out_bf16: *mut c_void,
        b: i32, hk: i32, hv: i32,
    ) -> i32;
    pub fn breadgin_qgdn_save_pending_fused(
        y_fused_bf16: *const c_void,
        a_bf16: *const c_void, b_bf16: *const c_void,
        a_log_f32: *const f32, dt_bias_f32: *const f32,
        pq_bf16: *mut c_void, pk_bf16: *mut c_void, pv_bf16: *mut c_void,
        pg_f32: *mut f32, pbeta_f32: *mut f32,
        s: i32, hk: i32, hv: i32,
    ) -> i32;

    // -----------------------------------------------------------------------
    // Qwen4 QSA (Qwen-Sparse-Attention) — math: notes/qwen4/QSA_MATH.md.
    // -----------------------------------------------------------------------

    pub fn breadgin_qsa_rope(
        q_bf16: *mut c_void, k_bf16: *mut c_void,
        cos_f32: *const f32, sin_f32: *const f32,
        s: i32, b: i32, hq: i32, hkv: i32, d: i32,
    ) -> i32;

    pub fn breadgin_qsa_pool_append(
        k_raw_bf16: *const c_void, cos_f32: *const f32, sin_f32: *const f32,
        tail_k_bf16: *mut c_void, tail_cs_f32: *mut f32,
        d_past: *const i32, pool_bf16: *mut c_void, w_bf16: *const c_void,
        s: i32, b: i32, max_blocks: i32,
    ) -> i32;

    // Qwen4 DFlash2 spec-decode deferred QSA tail commit (qwen4-only).
    pub fn breadgin_qsa_tail_roll_d(
        hist_k_bf16: *const c_void, hist_cs_f32: *const f32,
        d_prev_accept: *const i32,
        tail_k_bf16: *mut c_void, tail_cs_f32: *mut f32,
    ) -> i32;
    pub fn breadgin_qsa_tail_update_spec_d(
        k_raw_bf16: *const c_void, cos_f32: *const f32, sin_f32: *const f32,
        d_past: *const i32,
        tail_k_bf16: *const c_void, tail_cs_f32: *const f32,
        hist_k_bf16: *mut c_void, hist_cs_f32: *mut f32,
        s: i32, b: i32,
    ) -> i32;

    pub fn breadgin_qsa_indexer_topk(
        q_idx_bf16: *const c_void, pool_bf16: *const c_void,
        d_past: *const i32, indices_out: *mut i32,
        s: i32, b: i32, max_blocks: i32,
    ) -> i32;

    pub fn breadgin_qsa_attn(
        q_bf16: *const c_void, k_cache_bf16: *const c_void, v_cache_bf16: *const c_void,
        indices_i32: *const i32, out_bf16: *mut c_void,
        s: i32, b: i32, max_seq: i32, hq: i32, hkv: i32,
    ) -> i32;

    // MTP-only QSA variants (drafter path ONLY; shared kernels untouched).
    // Bitwise-identical outputs, restructured for tiny batch (S=1..2, B=1).
    pub fn breadgin_qsa_indexer_topk_mtp(
        q_idx_bf16: *const c_void, pool_bf16: *const c_void,
        d_past: *const i32, indices_out: *mut i32,
        s: i32, b: i32, max_blocks: i32,
    ) -> i32;

    /// MAIN-MODEL-PATH parallel variant of `breadgin_qsa_indexer_topk` (engine
    /// default for decode S==1; BREADGIN_QSA_TOPK_PAR=0 opts out): MTP-variant
    /// rank-count selection, BITWISE-identical
    /// output (same blocks, same order, ties -> lowest index).
    pub fn breadgin_qsa_indexer_topk_par(
        q_idx_bf16: *const c_void, pool_bf16: *const c_void,
        d_past: *const i32, indices_out: *mut i32,
        s: i32, b: i32, max_blocks: i32,
    ) -> i32;
    pub fn breadgin_qsa_attn_mtp(
        q_bf16: *const c_void, k_cache_bf16: *const c_void, v_cache_bf16: *const c_void,
        indices_i32: *const i32, out_bf16: *mut c_void,
        s: i32, b: i32, max_seq: i32, hq: i32, hkv: i32,
    ) -> i32;

    // -----------------------------------------------------------------------
    // Qwen4: router (softmax top-k renorm), hyper-connections (qhc), PLE
    // (qple). Math: notes/qwen4/HC_PLE_ROUTER_MATH.md. Separate kernels from
    // the GLM sigmoid router / mHC (RouterKind dispatch); GLM kernels untouched.
    // -----------------------------------------------------------------------

    pub fn breadgin_qwen4_router_topk(
        logits_f32: *const f32, topk_idx_out: *mut i32, topk_weights_out: *mut f32,
        s: i32, e: i32, k: i32,
    ) -> i32;
    pub fn breadgin_qwen4_router_topk_hist(
        logits_f32: *const f32, topk_idx_out: *mut i32, topk_weights_out: *mut f32,
        expert_hist_u32: *mut u32, s: i32, e: i32, k: i32,
    ) -> i32;
    pub fn breadgin_qhc_norm(
        x_bf16: *const c_void, w_bf16: *const c_void, out_bf16: *mut c_void,
        s: i32, c: i32, g: i32, eps: f32,
    ) -> i32;
    pub fn breadgin_qhc_silu_div(x_bf16: *const c_void, y_bf16: *mut c_void, n: i64, div: f32) -> i32;
    pub fn breadgin_qhc_sigmoid2_div(x_bf16: *const c_void, y_bf16: *mut c_void, n: i64, div: f32) -> i32;
    pub fn breadgin_qhc_sigmoid(x_bf16: *const c_void, y_bf16: *mut c_void, n: i64) -> i32;
    pub fn breadgin_qhc_mix_mean(
        mix_w_bf16: *const c_void, normed_bf16: *const c_void, out_bf16: *mut c_void,
        s: i32, hc: i32, h: i32,
    ) -> i32;
    pub fn breadgin_qhc_inject_apply(
        hyper_bf16: *const c_void, layer_out_bf16: *const c_void, inj_w_bf16: *const c_void,
        out_bf16: *mut c_void, s: i32, hc: i32, h: i32, inj_stride: i32,
    ) -> i32;
    pub fn breadgin_qhc_fused_down(
        x_bf16: *const c_void, w_norm_bf16: *const c_void, w_down_bf16: *const c_void,
        inv_rms_f32: *mut f32, normed_bf16: *mut c_void, low_bf16: *mut c_void,
        s: i32, d: i32, hc: i32, lr: i32, eps: f32,
    ) -> i32;
    pub fn breadgin_qhc_fused_up(
        normed_bf16: *const c_void, w_up_bf16: *const c_void, w_inj_bf16: *const c_void,
        low_bf16: *const c_void, mixw_bf16: *mut c_void, mixed_bf16: *mut c_void,
        inj_bf16: *mut c_void, s: i32, d: i32, hc: i32, lr: i32,
    ) -> i32;
    pub fn breadgin_qgdn_proj_grouped(
        x_bf16: *const c_void,
        w_qkv: *const c_void, y_qkv: *mut c_void, n_qkv: i32,
        w_a: *const c_void, y_a: *mut c_void, n_a: i32,
        w_b: *const c_void, y_b: *mut c_void, n_b: i32,
        w_z: *const c_void, y_z: *mut c_void, n_z: i32,
        m: i32, k: i32,
    ) -> i32;
    pub fn breadgin_qgdn_proj_grouped_int8(
        x_bf16: *const c_void,
        w_qkv_i8: *const c_void, s_qkv: *const c_void, y_qkv: *mut c_void, n_qkv: i32,
        w_a: *const c_void, y_a: *mut c_void, n_a: i32,
        w_b: *const c_void, y_b: *mut c_void, n_b: i32,
        w_z_i8: *const c_void, s_z: *const c_void, y_z: *mut c_void, n_z: i32,
        m: i32, k: i32,
    ) -> i32;
    pub fn breadgin_qgdn_out_i8(
        x_bf16: *const c_void, w_i8: *const c_void, s_bf16: *const c_void,
        y_bf16: *mut c_void, m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn breadgin_qgdn_out_i8_splitk(
        x_bf16: *const c_void, w_i8: *const c_void, s_bf16: *const c_void,
        part_f32: *mut c_void, y_bf16: *mut c_void, m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn breadgin_qgdn_quant_i8(
        w_bf16: *const c_void, w_i8: *mut c_void, s_bf16: *mut c_void,
        n: i32, k: i32,
    ) -> i32;
    pub fn breadgin_qhc_down_inj_i8_splitk(
        x_bf16: *const c_void, w_norm_bf16: *const c_void,
        w_down_i8: *const c_void, s_down: *const c_void,
        w_inj_i8: *const c_void, s_inj: *const c_void,
        part_f32: *mut c_void, y_down_bf16: *mut c_void, y_inj_bf16: *mut c_void,
        m: i32, k: i32, has_inj: i32, div: f32, hc: i32, eps: f32,
    ) -> i32;
    pub fn breadgin_qhc_up_i8(
        x_bf16: *const c_void, w_i8: *const c_void, s_bf16: *const c_void,
        y_bf16: *mut c_void, m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn breadgin_qhc_mix_mean_norm(
        mix_w_bf16: *const c_void, x_bf16: *const c_void, w_norm_bf16: *const c_void,
        out_bf16: *mut c_void, s: i32, hc: i32, h: i32, eps: f32,
    ) -> i32;
    pub fn breadgin_lm_head_fast(
        x_bf16: *const c_void, w_bf16: *const c_void, y_f32: *mut f32,
        m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn breadgin_qple_hash_gather(
        tok_cur: *const i32, tok_prev1: *const i32, tok_prev2: *const i32,
        multipliers: *const u64, head_sizes: *const u64, head_offsets: *const u64,
        table_fp8: *const c_void, weight_scale_bf16: *const c_void,
        out_bf16: *mut c_void, s: i32, heads: i32, heads_per_block: i32, row_dim: i32,
    ) -> i32;
    pub fn breadgin_qple_hash_gather_bf16(
        tok_cur: *const i32, tok_prev1: *const i32, tok_prev2: *const i32,
        multipliers: *const u64, head_sizes: *const u64, head_offsets: *const u64,
        table_bf16: *const c_void, out_bf16: *mut c_void,
        s: i32, heads: i32, heads_per_block: i32, row_dim: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn breadgin_qple_hash_gather_i8(
        tok_cur: *const i32, tok_prev1: *const i32, tok_prev2: *const i32,
        multipliers: *const u64, head_sizes: *const u64, head_offsets: *const u64,
        table_i8: *const c_void, row_scales_bf16: *const c_void,
        out_bf16: *mut c_void, s: i32, heads: i32, heads_per_block: i32, row_dim: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn breadgin_agnes_moe_bf16_gemv(
        x_bf16: *const c_void,
        d_topk_idx: *const i32,
        d_topk_w: *const f32,
        gate_up_bf16: *const c_void,
        down_bf16: *const c_void,
        scratch_inter_bf16: *mut c_void,
        y_acc_f32: *mut f32,
        s: i32, topk: i32, hidden_size: i32, moe_inter_size: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn breadgin_agnes_moe_i8_gemv(
        x_bf16: *const c_void,
        d_topk_idx: *const i32,
        d_topk_w: *const f32,
        gate_up_i8: *const c_void,
        gate_up_s: *const c_void,
        down_i8: *const c_void,
        down_s: *const c_void,
        scratch_inter_bf16: *mut c_void,
        y_acc_f32: *mut f32,
        s: i32, topk: i32, hidden_size: i32, moe_inter_size: i32,
    ) -> i32;
    pub fn breadgin_qsa_rope_tables_gpu(
        d_past: *const i32, cos_out: *mut f32, sin_out: *mut f32, s: i32, theta: f64,
    ) -> i32;
    pub fn breadgin_write_ple_toks_small(dst: *mut i32, n: i32, host_src: *const i32) -> i32;
    pub fn breadgin_qple_gate_value(
        key_normed_bf16: *const c_void, query_normed_bf16: *const c_void,
        value_bf16: *const c_void, gated_bf16: *mut c_void,
        s: i32, hc: i32, h: i32,
    ) -> i32;
    pub fn breadgin_qple_conv1d_silu(
        x_bf16: *const c_void, w_bf16: *const c_void, state_bf16: *mut c_void,
        residual_bf16: *const c_void, y_bf16: *mut c_void,
        s: i32, c: i32, k: i32, dil: i32,
    ) -> i32;
    pub fn breadgin_qple_conv1d_silu_spec_d(
        x_bf16: *const c_void, w_bf16: *const c_void, state_bf16: *mut c_void,
        hist_bf16: *mut c_void, d_prev_accept: *const i32,
        residual_bf16: *const c_void, y_bf16: *mut c_void,
        s: i32, c: i32, k: i32, dil: i32,
    ) -> i32;

    // Qwen4 forward glue kernels (wiring helpers; graph-safe). Math:
    // notes/qwen4/QSA_MATH.md + HC_PLE_ROUTER_MATH.md.
    pub fn breadgin_qsa_split_qgate(
        src_bf16: *const c_void, q_out_bf16: *mut c_void, gate_out_bf16: *mut c_void,
        s: i32, h: i32, d: i32,
    ) -> i32;
    pub fn breadgin_qsa_head_norm(
        x_bf16: *const c_void, w_bf16: *const c_void, out_bf16: *mut c_void,
        s: i32, h: i32, d: i32, eps: f32,
    ) -> i32;
    pub fn breadgin_qsa_cache_append(
        k_bf16: *const c_void, v_bf16: *const c_void,
        k_cache_bf16: *mut c_void, v_cache_bf16: *mut c_void,
        d_past: *const i32, s: i32, hkv: i32, d: i32, max_seq: i32,
    ) -> i32;
    pub fn breadgin_qsa_mul_sigmoid(out_bf16: *mut c_void, gate_bf16: *const c_void, n: i64) -> i32;
    pub fn breadgin_qwen4_shared_gate(
        gate_bf16: *const c_void, shared_bf16: *const c_void, routed_f32: *const f32,
        out_bf16: *mut c_void, s: i32, d: i32,
    ) -> i32;

    // Qwen4 MTP routed-MoE GPU accumulation (qwen4-only): out[s,d] =
    // sum_k w[s,k]*y[(s*K+k)*D+d], f32, k-ascending order (bitwise identical
    // to the old host accumulation). y [S*K, D] f32, w [S,K] f32, out [S,D] f32.
    pub fn breadgin_qwen4_moe_scatter_add(
        y_f32: *const f32, w_f32: *const f32, out_f32: *mut f32,
        s: i32, k: i32, d: i32,
    ) -> i32;

    pub fn breadgin_dsa_append_caches_d(
        kv_cache_bf16: *mut c_void, idx_k_cache_bf16: *mut c_void, idx_gate_cache_bf16: *mut c_void,
        kv_a_norm_bf16: *const c_void, idx_k_bf16: *const c_void, idx_gate_bf16: *const c_void,
        d_past_len: *const i32, s: i32, kv_lora_rank: i32, index_head_dim: i32,
    ) -> i32;

    pub fn breadgin_dsa_compress_pools_d(
        idx_k_cache_bf16: *const c_void, idx_gate_cache_bf16: *const c_void, ape_bf16: *const c_void,
        pool_keys_cache_bf16: *mut c_void, d_past_len: *const i32, s: i32, kpool: i32, head_dim: i32,
    ) -> i32;

    pub fn breadgin_dsa_indexer_topk_d(
        idx_q_bf16: *const c_void, weights_raw_bf16: *const c_void, pool_keys_cache_bf16: *const c_void,
        topk_indices_out: *mut i32, s: i32, d_past_len: *const i32, n_heads: i32, head_dim: i32, kpool: i32, index_topk: i32,
    ) -> i32;

    pub fn breadgin_dsa_compress_pools(
        idx_k_cache_bf16: *const c_void, idx_gate_cache_bf16: *const c_void, ape_bf16: *const c_void,
        pool_keys_cache_bf16: *mut c_void, start_pool: i32, end_pool: i32, kpool: i32, head_dim: i32,
    ) -> i32;

    pub fn breadgin_dsa_indexer_topk(
        idx_q_bf16: *const c_void, weights_raw_bf16: *const c_void, pool_keys_cache_bf16: *const c_void,
        topk_indices_out: *mut i32, s: i32, past_len: i32, n_heads: i32, head_dim: i32, kpool: i32, index_topk: i32,
    ) -> i32;

    pub fn breadgin_mla_absorb_q(
        handle: CublasHandleRaw, q_bf16: *const c_void, kv_b_weight_bf16: *const c_void, q_abs_bf16: *mut c_void,
        s: i32, h: i32, qk_dim: i32, v_dim: i32, kv_lora_rank: i32,
    ) -> i32;

    pub fn breadgin_mla_sparse_attn(
        q_abs_bf16: *const c_void, kv_cache_bf16: *const c_void, topk_indices: *const i32,
        latent_out_bf16: *mut c_void, s: i32, h: i32, kv_lora_rank: i32, topk_width: i32, scale: f32,
    ) -> i32;

    pub fn breadgin_mla_unabsorb_v(
        handle: CublasHandleRaw, latent_out_bf16: *const c_void, kv_b_weight_bf16: *const c_void, attn_out_bf16: *mut c_void,
        s: i32, h: i32, qk_dim: i32, v_dim: i32, kv_lora_rank: i32,
    ) -> i32;

    pub fn breadgin_moe_router_topk(
        router_logits_f32: *const f32, bias_f32: *const f32, topk_idx_out: *mut i32, topk_weights_out: *mut f32,
        s: i32, e: i32, k: i32, norm_topk_prob: i32, scaling_factor: f32,
    ) -> i32;

    pub fn breadgin_moe_router_topk_hist(
        router_logits_f32: *const f32, bias_f32: *const f32, topk_idx_out: *mut i32, topk_weights_out: *mut f32,
        expert_hist_u32: *mut u32, s: i32, e: i32, k: i32, norm_topk_prob: i32, scaling_factor: f32,
    ) -> i32;

    pub fn breadgin_argmax_batch_f32_dev(logits_f32: *const f32, s: i32, v: i32, d_out_ids: *mut i32) -> i32;
    pub fn breadgin_argmax_batch_f32(
        logits_f32: *const f32, s: i32, v: i32, d_scratch_ids: *mut i32, out_ids_host: *mut i32,
    ) -> i32;
    pub fn breadgin_argmax_f32(logits_f32: *const f32, v: i32, out_id_host: *mut i32) -> i32;

    // DFlash2 kernels
    pub fn breadgin_dflash2_grouped_conv(
        x_bf16: *const c_void, coeffs_bf16: *const c_void, base_bf16: *const c_void, out_bf16: *mut c_void,
        b: i32, d: i32, group_size: i32, taps: i32, side: i32,
    ) -> i32;

    pub fn breadgin_rmsnorm_rope_neox_bf16(
        x_bf16: *mut c_void, norm_weight_bf16: *const c_void, start_pos: i32,
        s: i32, h: i32, head_dim: i32, eps: f32, rope_theta: f32,
    ) -> i32;

    pub fn breadgin_dflash2_gqa_attn_bf16(
        q_bf16: *const c_void, k_ctx_bf16: *const c_void, v_ctx_bf16: *const c_void,
        k_blk_bf16: *const c_void, v_blk_bf16: *const c_void, out_bf16: *mut c_void,
        b: i32, ctx_start: i32, ctx_len: i32, num_q_heads: i32, num_kv_heads: i32, head_dim: i32,
    ) -> i32;

    pub fn breadgin_dflash2_conv_add_rmsnorm(
        x_bf16: *const c_void, coeffs_bf16: *const c_void, base_bf16: *const c_void,
        h_a_inout_bf16: *mut c_void, norm_w_bf16: *const c_void, normed_out_bf16: *mut c_void,
        b: i32, d: i32, group_size: i32, taps: i32, eps: f32,
    ) -> i32;
    pub fn breadgin_dflash2_pack_aux5(
        t0: *const c_void, t1: *const c_void, t2: *const c_void, t3: *const c_void, t4: *const c_void,
        aux_concat_bf16: *mut c_void, n_accept: i32, d: i32,
    ) -> i32;
    pub fn breadgin_dflash2_ctx_kv_rope_ring_store(
        kv_in_bf16: *const c_void, k_norm_w_bf16: *const c_void,
        k_ring_bf16: *mut c_void, v_ring_bf16: *mut c_void,
        n: i32, start_pos: i32, ring_cap: i32, h_kv: i32, head_dim: i32, eps: f32, rope_theta: f32,
    ) -> i32;

    pub fn breadgin_rmsnorm_rope_neox_d_bf16(
        x_bf16: *mut c_void, norm_weight_bf16: *const c_void, d_start_pos: *const i32,
        s: i32, h: i32, head_dim: i32, eps: f32, rope_theta: f32,
    ) -> i32;

    pub fn breadgin_dflash2_split_qkv_rope_d_bf16(
        qkv_in_bf16: *const c_void, q_norm_bf16: *const c_void, k_norm_bf16: *const c_void,
        d_start_pos: *const i32, q_out_bf16: *mut c_void, k_out_bf16: *mut c_void, v_out_bf16: *mut c_void,
        b: i32, num_q_heads: i32, num_kv_heads: i32, head_dim: i32, eps: f32, rope_theta: f32,
    ) -> i32;

    pub fn breadgin_dflash2_gqa_attn_d_bf16(
        q_bf16: *const c_void, k_ctx_bf16: *const c_void, v_ctx_bf16: *const c_void,
        k_blk_bf16: *const c_void, v_blk_bf16: *const c_void, out_bf16: *mut c_void,
        b: i32, d_ctx_params: *const i32, num_q_heads: i32, num_kv_heads: i32, head_dim: i32,
    ) -> i32;

    pub fn breadgin_dflash2_select_tokens_d(
        logits_f32: *const f32, h_sel_bf16: *const c_void, pred_cb_bf16: *const c_void, succ_cb_bf16: *const c_void,
        d_anchor_id: *const i32, num_steps: i32, v: i32, rank: i32, top_k: i32,
        d_cand_ids: *mut i32, d_cand_logits: *mut f32, d_out_ids: *mut i32,
    ) -> i32;

    pub fn breadgin_dflash2_select_tokens(
        logits_f32: *const f32, h_sel_bf16: *const c_void, pred_cb_bf16: *const c_void, succ_cb_bf16: *const c_void,
        anchor_token_id: i32, num_steps: i32, v: i32, rank: i32, top_k: i32,
        d_cand_ids: *mut i32, d_cand_logits: *mut f32, d_out_ids: *mut i32, out_draft_ids_host: *mut i32,
    ) -> i32;

    pub fn breadgin_add_bias_bf16(x_inout_bf16: *mut c_void, bias_bf16: *const c_void, m: i32, n: i32) -> i32;
    pub fn breadgin_gelu_exact_bf16(x_inout_bf16: *mut c_void, n_elems: i32) -> i32;
    pub fn breadgin_vision_qkv_norm_rope_bf16(
        qkv_in_bf16: *const c_void, q_norm_w_bf16: *const c_void, k_norm_w_bf16: *const c_void,
        d_pos_hw: *const i32, q_out_bf16: *mut c_void, k_out_bf16: *mut c_void, v_out_bf16: *mut c_void,
        n: i32, h: i32, head_dim: i32, eps: f32, rope_theta: f32,
    ) -> i32;
    pub fn breadgin_vision_flash_attn_d64_bf16(
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void, out_bf16: *mut c_void,
        n: i32, h: i32, head_dim: i32, scale: f32,
    ) -> i32;

    // NemoChonk-Nano-95B (Mistral Large 5) native sm_80 kernels
    pub fn breadgin_get_stream() -> CudaStreamRaw;

    pub fn nemochonk_wide_residual_read_rmsnorm_bf16(
        streams_bf16: *const c_void, read_logit_bf16: *const c_void, norm_w_bf16: *const c_void,
        out_bf16: *mut c_void, s: i32, h: i32, d: i32, eps: f32,
    ) -> i32;

    pub fn nemochonk_wide_residual_read2_rmsnorm_bf16(
        streams_bf16: *const c_void,
        read_logit1_bf16: *const c_void, norm_w1_bf16: *const c_void, out1_bf16: *mut c_void,
        read_logit2_bf16: *const c_void, norm_w2_bf16: *const c_void, out2_bf16: *mut c_void,
        s: i32, h: i32, d: i32, eps: f32,
    ) -> i32;

    pub fn nemochonk_wide_residual_write_bf16(
        streams_in_bf16: *const c_void, update_bf16: *const c_void, extra_update_bf16: *const c_void,
        write_logit_bf16: *const c_void, retention_logit_bf16: *const c_void,
        streams_out_bf16: *mut c_void, max_forget: f32, s: i32, h: i32, d: i32,
    ) -> i32;

    pub fn nemochonk_clamped_relu2_bf16(
        x_bf16: *const c_void, out_bf16: *mut c_void, n_elems: i32, clamp_scale: f32,
    ) -> i32;

    pub fn nemochonk_rmsnorm_gated_mamba2_bf16(
        x_bf16: *const c_void, gate_bf16: *const c_void, weight_bf16: *const c_void, out_bf16: *mut c_void,
        s: i32, num_heads: i32, head_dim: i32, eps: f32,
    ) -> i32;

    pub fn nemochonk_gdp_gates_f32(
        decay_raw_bf16: *const c_void, beta_raw_bf16: *const c_void,
        a_log_bf16: *const c_void, dt_bias_bf16: *const c_void,
        g_out_f32: *mut f32, beta_out_f32: *mut f32,
        s: i32, h: i32, num_hh: i32, has_lower_bound: i32, lower_bound: f32,
    ) -> i32;

    pub fn nemochonk_gdp_recurrent_bf16(
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32,
        state_f32: *mut f32, out_bf16: *mut c_void,
        s: i32, h: i32, d_k: i32, d_v: i32, num_hh: i32,
    ) -> i32;

    pub fn nemochonk_causal_conv1d_silu_k4_prefill_bf16(
        x_in_bf16: *const c_void, weight_bf16: *const c_void, conv_state_bf16: *mut c_void,
        x_out_bf16: *mut c_void, s: i32, c: i32,
    ) -> i32;

    pub fn nemochonk_gdp_recurrent_wy_bf16(
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32,
        state_f32: *mut f32, wy_scratch: *mut c_void, wy_max_chunks: i32, out_bf16: *mut c_void,
        s: i32, h: i32, d_k: i32, d_v: i32, num_hh: i32,
    ) -> i32;

    pub fn nemochonk_gdp_recurrent_spec_d_bf16(
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32,
        state_f32: *mut f32, state_hist_f32: *mut f32, d_prev_accept: *const i32,
        out_bf16: *mut c_void,
        s: i32, h: i32, d_k: i32, d_v: i32, num_hh: i32,
    ) -> i32;

    pub fn nemochonk_gdp_commit_spec_bf16(
        conv_q: *mut c_void, conv_q_hist: *const c_void, q_dim: i32,
        conv_k: *mut c_void, conv_k_hist: *const c_void, k_dim: i32,
        conv_v: *mut c_void, conv_v_hist: *const c_void, v_dim: i32, k_conv: i32,
        ssm_state: *mut f32, ssm_hist: *const f32, ssm_elems: i32,
        step_idx: i32,
    ) -> i32;

    pub fn nemochonk_concat_bf16(
        a_bf16: *const c_void, b_bf16: *const c_void, out_bf16: *mut c_void, s: i32, d: i32,
    ) -> i32;

    pub fn nemochonk_vit_rope_2d_bf16(
        q_bf16: *mut c_void, k_bf16: *mut c_void, ph: i32, pw: i32, n_heads: i32, head_dim: i32, theta: f32,
    ) -> i32;

    pub fn nemochonk_vit_mha_d128_bf16(
        q_bf16: *const c_void, k_bf16: *const c_void, v_bf16: *const c_void, out_bf16: *mut c_void,
        n: i32, n_heads: i32, scale: f32,
    ) -> i32;

    pub fn nemochonk_patch_merger_unfold_bf16(
        x_bf16: *const c_void, out_bf16: *mut c_void, ph: i32, pw: i32, d: i32,
    ) -> i32;

    pub fn nemochonk_gelu_tanh_bf16(
        x_bf16: *const c_void, out_bf16: *mut c_void, n_elems: i32,
    ) -> i32;

    pub fn nemochonk_scatter_img_embeds_bf16(
        emb_bf16: *mut c_void, img_embeds_bf16: *const c_void, d_img_idx: *const i32, s: i32, d: i32,
    ) -> i32;

    pub fn nemochonk_dsa_append_caches_bf16(
        k_cache_bf16: *mut c_void, v_cache_bf16: *mut c_void, idx_k_cache_bf16: *mut c_void,
        k_in_bf16: *const c_void, v_in_bf16: *const c_void, idx_k_in_bf16: *const c_void,
        past_len: i32, s: i32, head_dim: i32, idx_head_dim: i32,
    ) -> i32;

    pub fn nemochonk_dsa_append_caches_dev_bf16(
        k_cache_bf16: *mut c_void, v_cache_bf16: *mut c_void, idx_k_cache_bf16: *mut c_void,
        k_in_bf16: *const c_void, v_in_bf16: *const c_void, idx_k_in_bf16: *const c_void,
        d_past_len: *const i32, s: i32, head_dim: i32, idx_head_dim: i32,
    ) -> i32;

    pub fn nemochonk_dsa_indexer_topk_bf16(
        q_idx_bf16: *const c_void, weights_raw_bf16: *const c_void, k_idx_cache_bf16: *const c_void,
        topk_indices_out: *mut i32, scratch_scores_f32: *mut f32,
        s: i32, past_len: i32, n_heads: i32, head_dim: i32, topk: i32,
    ) -> i32;

    pub fn nemochonk_dsa_indexer_topk_dev_bf16(
        q_idx_bf16: *const c_void, weights_raw_bf16: *const c_void, k_idx_cache_bf16: *const c_void,
        topk_indices_out: *mut i32, scratch_scores_f32: *mut f32, scratch_work_i32: *mut i32,
        s: i32, d_past_len: *const i32, stride_scores: i32, n_heads: i32, head_dim: i32, topk: i32,
    ) -> i32;

    pub fn nemochonk_sparse_mqa_attn_bf16(
        q_bf16: *const c_void, k_cache_bf16: *const c_void, v_cache_bf16: *const c_void,
        topk_indices: *const i32, out_bf16: *mut c_void, split_scratch_f32: *mut f32,
        s: i32, n_heads: i32, head_dim: i32, topk: i32, scale: f32,
    ) -> i32;

    pub fn nemochonk_moe_mxfp4_clamped_relu2_bf16(
        x_bf16: *const c_void,
        d_topk_idx: *const i32,
        d_topk_w: *const f32,
        d_w1_p_ptrs: *const *const u8,
        d_w1_s_ptrs: *const *const u8,
        d_w2_p_ptrs: *const *const u8,
        d_w2_s_ptrs: *const *const u8,
        scratch_inter_bf16: *mut c_void,
        scratch_partials_f32: *mut f32,
        scratch_meta_i32: *mut i32,
        y_bf16: *mut c_void,
        s: i32, topk: i32, latent_dim: i32, inter_dim: i32, clamp_scale: f32,
    ) -> i32;

    pub fn nemochonk_quantize_bf16_to_i8_rowwise(
        w_bf16: *const c_void, w_i8: *mut i8, scales_f32: *mut f32, n: i32, k: i32,
    ) -> i32;

    pub fn nemochonk_lm_head_i8_argmax_bf16(
        x_bf16: *const c_void, w_i8: *const i8, scales_f32: *const f32,
        scratch_buf: *mut c_void, out_argmax: *mut i32, s: i32, n: i32, k: i32,
    ) -> i32;

    pub fn nemochonk_lm_head_bf16_argmax(
        x_bf16: *const c_void, w_bf16: *const c_void,
        scratch_buf: *mut c_void, out_argmax: *mut i32, s: i32, n: i32, k: i32,
    ) -> i32;

    pub fn nemochonk_split_gdp_in_bf16(
        fused_bf16: *const c_void,
        q_bf16: *mut c_void, k_bf16: *mut c_void, v_bf16: *mut c_void,
        gate_bf16: *mut c_void, decay_bf16: *mut c_void, beta_bf16: *mut c_void,
        s: i32, q_dim: i32, k_dim: i32, v_dim: i32, o_dim: i32, decay_dim: i32, beta_dim: i32,
    ) -> i32;

    pub fn nemochonk_split_dsa_in_bf16(
        fused_bf16: *const c_void,
        q_bf16: *mut c_void, k_bf16: *mut c_void, v_bf16: *mut c_void,
        idx_k_raw_bf16: *mut c_void, idx_w_bf16: *mut c_void,
        s: i32, q_dim: i32, kv_dim: i32, idx_d: i32, idx_h: i32, fused_stride: i32,
    ) -> i32;

    pub fn nemochonk_quantize_bf16_to_w4_g32(
        w_bf16: *const c_void, w_q4: *mut u8, scales_f16: *mut c_void, n: i32, k: i32,
    ) -> i32;

    pub fn nemochonk_lm_head_w4_argmax_bf16(
        x_bf16: *const c_void, w_q4: *const u8, scales_f16: *const c_void,
        scratch_buf: *mut c_void, out_argmax: *mut i32, s: i32, n: i32, k: i32,
    ) -> i32;

    pub fn nemochonk_lm_head_w4_logits_bf16(
        x_bf16: *const c_void, w_q4: *const u8, scales_f16: *const c_void,
        out_logits_f32: *mut f32, s: i32, n: i32, k: i32,
    ) -> i32;

    pub fn nemochonk_apply_rep_penalty_f32_dev(
        logits_f32: *mut f32, d_recent_ids: *const i32, recent_len: i32,
        d_extra_toks: *const i32, s: i32, v: i32, rep_penalty: f32,
    ) -> i32;

    pub fn nemochonk_sample_batch_f32_dev(
        logits_f32: *const f32, sample_scratch_buf: *mut c_void,
        s: i32, v: i32, temp: f32, min_p: f32, top_k: i32, top_p: f32,
        d_seeds: *const u64, d_out_toks: *mut i32,
        d_out_q_meta: *mut f32, d_out_q_tid: *mut i32,
    ) -> i32;

    pub fn nemochonk_spec_reject_sample_f32_dev(
        target_logits_f32: *const f32, draft_logits_f32: *const f32,
        d_draft_ids: *const i32, d_draft_q_meta: *const f32, d_draft_q_tid: *const i32,
        sample_scratch_buf: *mut c_void,
        s: i32, num_drafts: i32, v: i32, temp: f32, min_p: f32, top_k: i32, top_p: f32,
        d_seeds: *const u64, d_out_toks: *mut i32, d_out_accepted: *mut i32,
    ) -> i32;

    // ---- Dory 2.0-4B (`dory2`) native SM80 kernels ----
    pub fn dory2_embed_lookup_bf16(
        embed_w_bf16: *const c_void, d_token_ids: *const i32, out_bf16: *mut c_void, s: i32, d: i32,
    ) -> i32;
    pub fn dory2_relu2_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n_elems: i32) -> i32;
    pub fn dory2_add_bf16(a_bf16: *const c_void, b_bf16: *const c_void, out_bf16: *mut c_void, n_elems: i32) -> i32;
    pub fn dory2_vec_mul_row_bf16(
        x_bf16: *const c_void, vec_bf16: *const c_void, out_bf16: *mut c_void, s: i32, r: i32,
    ) -> i32;
    pub fn dory2_rmsnorm_film_bf16(
        x_bf16: *const c_void, norm_w_bf16: *const c_void,
        scale_bf16: *const c_void, shift_bf16: *const c_void,
        out_bf16: *mut c_void, s: i32, d: i32, eps: f32,
    ) -> i32;
    pub fn dory2_seam_entry_bf16(
        loop_input_bf16: *const c_void, h_in_bf16: *const c_void, entry_norm_bf16: *const c_void,
        entry_scale_bf16: *const c_void, entry_shift_bf16: *const c_void, input_mix_bf16: *const c_void,
        out_bf16: *mut c_void, s: i32, d: i32, eps: f32,
    ) -> i32;
    pub fn dory2_residual_gate_add_bf16(
        residual_bf16: *const c_void, branch_bf16: *const c_void, gate_bf16: *const c_void,
        out_bf16: *mut c_void, s: i32, d: i32,
    ) -> i32;
    pub fn dory2_state_update_exit_bf16(
        state_bf16: *const c_void, x_cur_bf16: *const c_void,
        proj_logits_bf16: *const c_void, proj_bias_bf16: *const c_void,
        alpha_softplus_f32: *const f32, exit_gate_bf16: *const c_void,
        out_state_bf16: *mut c_void, s: i32, d: i32,
    ) -> i32;
    pub fn dory2_split_gdp_in_bf16(
        fused_bf16: *const c_void, z_out_bf16: *mut c_void, conv_in_bf16: *mut c_void,
        b_raw_bf16: *mut c_void, a_raw_bf16: *mut c_void,
        s: i32, vd: i32, conv_dim: i32, m_hv: i32, hv: i32,
    ) -> i32;
    pub fn dory2_gdp_gates_f32(
        a_raw_bf16: *const c_void, b_raw_bf16: *const c_void,
        neg_exp_a_f32: *const f32, dt_bias_f32: *const f32,
        g_out_f32: *mut f32, beta_out_f32: *mut f32,
        s: i32, hv: i32, num_hh: i32,
    ) -> i32;
    pub fn dory2_gdp_conv_split_l2norm_bf16(
        conv_out_bf16: *const c_void, v_out_bf16: *mut c_void, k_hat_bf16: *mut c_void, q_hat_bf16: *mut c_void,
        s: i32, m: i32, hv: i32, dv: i32, hk: i32, dk: i32,
    ) -> i32;
    pub fn dory2_gdp_recurrent_dk64_dv32_bf16(
        q_hat_bf16: *const c_void, k_hat_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32,
        state_f32: *mut f32, out_bf16: *mut c_void,
        s: i32, hv: i32, hk: i32, num_hh: i32,
    ) -> i32;
    pub fn dory2_gdp_wy_prefill_dk64_dv32_bf16(
        q_hat_bf16: *const c_void, k_hat_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32,
        state_f32: *mut f32, wy_scratch: *mut c_void, wy_max_chunks: i32, out_bf16: *mut c_void,
        s: i32, hv: i32, hk: i32, num_hh: i32,
    ) -> i32;
    pub fn dory2_gdp_wy_chunk_bytes() -> usize;
    pub fn dory2_split_gqa_qkv_append_bf16(
        qkv_bf16: *const c_void, q_out_bf16: *mut c_void, k_cache_bf16: *mut c_void, v_cache_bf16: *mut c_void,
        s: i32, start_pos: i32, q_dim: i32, kv_dim: i32,
    ) -> i32;
    pub fn dory2_gqa_nope_attn_bf16(
        q_bf16: *const c_void, k_cache_bf16: *const c_void, v_cache_bf16: *const c_void,
        out_bf16: *mut c_void, split_scratch_f32: *mut f32,
        s: i32, start_pos: i32, nq: i32, nkv: i32, hd: i32, scale: f32,
    ) -> i32;
    pub fn dory2_split_gqa_qkv_append_dev_bf16(
        qkv_bf16: *const c_void, q_out_bf16: *mut c_void, k_cache_bf16: *mut c_void, v_cache_bf16: *mut c_void,
        s: i32, d_start_pos: *const i32, q_dim: i32, kv_dim: i32,
    ) -> i32;
    pub fn dory2_gqa_nope_decode_dev_bf16(
        q_bf16: *const c_void, k_cache_bf16: *const c_void, v_cache_bf16: *const c_void,
        out_bf16: *mut c_void, split_scratch_f32: *mut f32,
        d_start_pos: *const i32, nq: i32, nkv: i32, hd: i32, scale: f32,
    ) -> i32;
    pub fn dory2_conv1d_silu_k4_spec_bf16(
        x_in_bf16: *const c_void, weight_bf16: *const c_void, state_in_bf16: *const c_void,
        x_out_bf16: *mut c_void, state_hist_bf16: *mut c_void, s: i32, c: i32,
    ) -> i32;
    pub fn dory2_gdp_recurrent_spec_dk64_dv32_bf16(
        q_hat_bf16: *const c_void, k_hat_bf16: *const c_void, v_bf16: *const c_void,
        g_f32: *const f32, beta_f32: *const f32,
        state_in_f32: *const f32, state_hist_f32: *mut f32, out_bf16: *mut c_void,
        s: i32, hv: i32, hk: i32, num_hh: i32,
    ) -> i32;

    /// Part 2A (plan docs/NEMOCHONK_ONLINE_JEPA_AND_TRAINING_PLAN.md §2.2):
    /// frozen-expert MXFP4 latent-MoE backward dX = dY @ W_e (no dW — all 512
    /// routed experts frozen). CSR-sorted rows; `h_sorted_bf16` may be null to
    /// skip the clamped-ReLU^2 local derivative (pure transposed GEMM).
    /// Contract: see the file-top comment block in cuda/nemochonk_kernels.cu.
    pub fn nemochonk_mxfp4_grouped_gemm_dx_bf16(
        dy_sorted_bf16: *const c_void,
        h_sorted_bf16: *const c_void,
        w_packed: *const u8,
        w_scales: *const u8,
        csr_offsets: *const i32,
        dx_sorted_bf16: *mut c_void,
        m: i32, e: i32, k: i32, n: i32, clamp_scale: f32,
    ) -> i32;

    // ---- Stage 2A/2B Native SM80/SM120 Training Kernels (`gdp_train_kernels.cu` + `train_bwd_kernels.cu`) ----
    pub fn breadgin_gdp_wy_scratch_sizes(
        h: i32, s_pad: i32, d_k: i32, d_v: i32, num_hh: i32,
        out_wy_bytes: *mut usize, out_du_bytes: *mut usize,
        out_partials_bytes: *mut usize, out_chunk_toks: *mut i32,
    );
    pub fn breadgin_gdp_wy_fwd_bf16(
        q: *const c_void, k: *const c_void, v: *const c_void,
        g: *const f32, beta: *const f32,
        wy_scratch: *mut c_void, s_ckpt: *mut c_void, out: *mut c_void,
        s_pad: i32, h: i32, d_k: i32, d_v: i32, num_hh: i32,
    ) -> i32;
    pub fn breadgin_gdp_wy_bwd_bf16(
        q: *const c_void, k: *const c_void, v: *const c_void,
        g: *const f32, beta: *const f32,
        s_ckpt: *const c_void, d_o: *const c_void,
        wy_scratch: *mut c_void, du_rhs_buf: *mut c_void, partials_buf: *mut c_void,
        d_q: *mut c_void, d_k_out: *mut c_void, d_v_out: *mut c_void,
        d_g: *mut f32, d_beta: *mut f32,
        s_pad: i32, h: i32, d_k: i32, d_v: i32, num_hh: i32,
    ) -> i32;
    pub fn breadgin_rmsnorm_bwd_bf16(
        dy: *const c_void, x: *const c_void, w: *const c_void, dx: *mut c_void,
        s: i32, d: i32, eps: f32, accumulate: i32,
    ) -> i32;
    pub fn breadgin_relu2_bwd_bf16(dy: *const c_void, x: *const c_void, dx: *mut c_void, n: usize) -> i32;
    pub fn breadgin_gated_rmsnorm_bwd_bf16(
        dy: *const c_void, o: *const c_void, z: *const c_void, w: *const c_void,
        d_o: *mut c_void, d_z: *mut c_void, s: i32, n_groups: i32, group_dim: i32, eps: f32,
    ) -> i32;
    pub fn breadgin_causal_conv1d_silu_k4_bwd_bf16(
        dy: *const c_void, x: *const c_void, w: *const c_void, dx: *mut c_void, s: i32, c: i32,
    ) -> i32;
    pub fn breadgin_gdp_gates_bwd_bf16(
        dg: *const f32, dbeta: *const f32,
        a_raw: *const c_void, b_raw: *const c_void,
        neg_exp_a: *const f32, dt_bias: *const f32,
        da_raw: *mut c_void, db_raw: *mut c_void,
        s: i32, h: i32, hh: i32,
    ) -> i32;
    pub fn breadgin_causal_gqa_attn_fwd_bf16(
        q: *const c_void, k: *const c_void, v: *const c_void,
        o: *mut c_void, lse: *mut f32, s: i32, hq: i32, hkv: i32, scale: f32,
    ) -> i32;
    pub fn breadgin_causal_gqa_attn_bwd_bf16(
        q: *const c_void, k: *const c_void, v: *const c_void, o: *const c_void, d_o: *const c_void,
        lse: *const f32, d_scratch: *mut f32,
        dq: *mut c_void, dk: *mut c_void, dv: *mut c_void,
        s: i32, hq: i32, hkv: i32, scale: f32,
    ) -> i32;
    pub fn breadgin_ce_loss_bwd_logits_bf16(
        logits_inout: *mut c_void, labels: *const i32, weights: *const f32, out_nll: *mut f32,
        c: i32, v: i32,
    ) -> i32;
    pub fn breadgin_gated_res_bwd_bf16(
        d_out: *const c_void, gate: *const c_void, dx: *mut c_void, dy: *mut c_void,
        s: i32, h: i32, add_to_dx: i32,
    ) -> i32;
    pub fn breadgin_seam_exit_bwd_bf16(
        d_out: *const c_void, gate: *const c_void, d_state: *mut c_void, d_new: *mut c_void,
        s: i32, h: i32,
    ) -> i32;
    pub fn breadgin_dory2_state_update_exit_bwd_bf16(
        d_out: *const c_void, state: *const c_void, x_cur: *const c_void,
        proj_logits: *const c_void, proj_bias: *const c_void,
        alpha_softplus: *const f32, exit_gate: *const c_void,
        d_state: *mut c_void, d_xcur: *mut c_void, d_proj_logits: *mut c_void,
        s: i32, h: i32,
    ) -> i32;
    pub fn breadgin_add_mul_row_vec_bf16(
        dst: *mut c_void, src: *const c_void, vec: *const c_void, s: i32, d: i32,
    ) -> i32;
    pub fn breadgin_state_upd_bwd_bf16(
        d_out: *const c_void, state: *const c_void, x_cur: *const c_void,
        proj_out: *const c_void, base_alpha: *const c_void,
        d_state: *mut c_void, d_xcur: *mut c_void, d_proj_out: *mut c_void,
        s: i32, h: i32,
    ) -> i32;
    pub fn breadgin_adamw_step_f32(
        param: *mut f32, grad: *const f32, m: *mut f32, v: *mut f32,
        n: usize, lr: f32, beta1: f32, beta2: f32, eps: f32,
        wd: f32, grad_scale: f32, step: i32,
    ) -> i32;
    pub fn breadgin_axpy_bf16(dst: *mut c_void, src: *const c_void, n: usize, alpha: f32) -> i32;
    pub fn breadgin_gemm_bf16_nn(
        cublas_handle: CublasHandleRaw, a: *const c_void, b: *const c_void, c: *mut c_void,
        m: i32, n: i32, k: i32, alpha: f32, beta: f32,
    ) -> i32;
    pub fn breadgin_gemm_bf16_tn_f32(
        cublas_handle: CublasHandleRaw, a: *const c_void, b: *const c_void, c: *mut f32,
        m: i32, n: i32, k: i32, alpha: f32, beta: f32,
    ) -> i32;
    pub fn breadgin_gemm_bf16_nt(
        cublas_handle: CublasHandleRaw, a: *const c_void, b: *const c_void, c: *mut c_void,
        m: i32, n: i32, k: i32, alpha: f32, beta: f32,
    ) -> i32;
    pub fn breadgin_f32_to_bf16(src: *const f32, dst: *mut c_void, n: usize) -> i32;
    pub fn breadgin_lora_merge_bf16(
        w_base: *const c_void, a_f32: *const f32, b_f32: *const f32, w_live: *mut c_void,
        out_dim: i32, in_dim: i32, r: i32, scale: f32,
    ) -> i32;
    pub fn breadgin_concat3_rows_bf16(
        a: *const c_void, da: i32, b: *const c_void, db: i32, c: *const c_void, dc: i32,
        out: *mut c_void, s: i32,
    ) -> i32;
    pub fn breadgin_concat4_rows_bf16(
        a: *const c_void, da: i32, b: *const c_void, db: i32, c: *const c_void, dc: i32,
        d: *const c_void, dd: i32, out: *mut c_void, s: i32,
    ) -> i32;
    pub fn breadgin_dory2_gdp_unpack_rep_bf16(
        conv_out: *const c_void, v_out: *mut c_void, k_out: *mut c_void, q_out: *mut c_void,
        s: i32, m: i32, hv: i32, dv: i32, hk: i32, dk: i32,
    ) -> i32;
    pub fn breadgin_dory2_gdp_pack_rep_bwd_bf16(
        dv: *const c_void, dk: *const c_void, dq: *const c_void, d_conv_out: *mut c_void,
        s: i32, m: i32, hv: i32, dv_dim: i32, hk: i32, dk_dim: i32,
    ) -> i32;
    pub fn breadgin_mul_row_vec_bf16(
        src: *const c_void, vec: *const c_void, dst: *mut c_void, s: i32, d: i32,
    ) -> i32;
    pub fn breadgin_sum_sq_f32(x: *const f32, out_sum_scalar: *mut f32, n: usize) -> i32;
}

/// Safe wrapper for the Part 2A frozen-expert MXFP4 MoE backward dX kernel
/// (plan §2.2). `dy_sorted` [M, K] bf16, `h_sorted` [M, K] bf16 (null = skip
/// derivative), `w_packed` [E, K, N/2] MXFP4, `w_scales` [E, K, N/32] UE8M0,
/// `csr_offsets` [E+1] i32, `dx_sorted` [M, N] bf16 out. K % 32 == 0,
/// N % 64 == 0. Runs on the breadgin global stream.
pub fn nemochonk_mxfp4_grouped_gemm_dx(
    dy_sorted: *const c_void,
    h_sorted: *const c_void,
    w_packed: *const u8,
    w_scales: *const u8,
    csr_offsets: *const i32,
    dx_sorted: *mut c_void,
    m: i32, e: i32, k: i32, n: i32, clamp_scale: f32,
) -> Result<(), String> {
    check(
        unsafe {
            nemochonk_mxfp4_grouped_gemm_dx_bf16(
                dy_sorted, h_sorted, w_packed, w_scales, csr_offsets, dx_sorted,
                m, e, k, n, clamp_scale,
            )
        },
        "nemochonk_mxfp4_grouped_gemm_dx",
    )
}

#[inline]
pub fn check(rc: i32, op: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("CUDA/cuBLAS op '{}' failed with code {}", op, rc))
    }
}

pub fn device_count() -> Result<i32, String> {
    let mut c = 0i32;
    check(unsafe { breadgin_get_device_count(&mut c) }, "get_device_count")?;
    Ok(c)
}

pub fn set_device(dev: i32) -> Result<(), String> {
    check(unsafe { breadgin_set_device(dev) }, "set_device")
}

pub fn sync_device() -> Result<(), String> {
    check(unsafe { breadgin_sync_device() }, "sync_device")
}

pub fn mem_get_info(dev: i32) -> Result<(usize, usize), String> {
    set_device(dev)?;
    let (mut free, mut total) = (0usize, 0usize);
    check(unsafe { breadgin_mem_get_info(&mut free, &mut total) }, "mem_get_info")?;
    Ok((free, total))
}

pub fn set_stream(stream: CudaStreamRaw) -> Result<(), String> {
    check(unsafe { breadgin_set_stream(stream) }, "set_stream")
}

pub struct CudaStream {
    pub dev: i32,
    pub raw: CudaStreamRaw,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new(dev: i32) -> Result<Self, String> {
        set_device(dev)?;
        let mut raw: CudaStreamRaw = ptr::null_mut();
        check(unsafe { breadgin_stream_create(&mut raw) }, "stream_create")?;
        Ok(Self { dev, raw })
    }

    pub fn activate(&self) -> Result<(), String> {
        set_device(self.dev)?;
        set_stream(self.raw)
    }

    pub fn sync(&self) -> Result<(), String> {
        set_device(self.dev)?;
        check(unsafe { breadgin_stream_sync(self.raw) }, "stream_sync")
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = set_device(self.dev);
            unsafe { let _ = breadgin_stream_destroy(self.raw); }
            self.raw = ptr::null_mut();
        }
    }
}

pub struct CudaGraphExec {
    pub dev: i32,
    pub raw: CudaGraphExecRaw,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn launch(&self, stream: &CudaStream) -> Result<(), String> {
        set_device(self.dev)?;
        check(unsafe { breadgin_graph_launch(self.raw, stream.raw) }, "graph_launch")
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = set_device(self.dev);
            unsafe { let _ = breadgin_graph_exec_destroy(self.raw); }
            self.raw = ptr::null_mut();
        }
    }
}

pub fn capture_graph<F: FnOnce() -> Result<(), String>>(stream: &CudaStream, body: F) -> Result<CudaGraphExec, String> {
    stream.activate()?;
    check(unsafe { breadgin_graph_begin_capture(stream.raw) }, "graph_begin_capture")?;
    let res = body();
    let mut exec_raw: CudaGraphExecRaw = ptr::null_mut();
    let end_rc = unsafe { breadgin_graph_end_capture_instantiate(stream.raw, &mut exec_raw) };
    res?;
    check(end_rc, "graph_end_capture_instantiate")?;
    Ok(CudaGraphExec { dev: stream.dev, raw: exec_raw })
}

pub struct CublasHandle {
    pub dev: i32,
    pub raw: CublasHandleRaw,
}

unsafe impl Send for CublasHandle {}
unsafe impl Sync for CublasHandle {}

impl CublasHandle {
    pub fn new(dev: i32) -> Result<Self, String> {
        set_device(dev)?;
        let mut raw: CublasHandleRaw = ptr::null_mut();
        check(unsafe { breadgin_cublas_create(&mut raw) }, "cublas_create")?;
        Ok(Self { dev, raw })
    }

    pub fn set_stream(&self, stream: &CudaStream) -> Result<(), String> {
        set_device(self.dev)?;
        check(unsafe { breadgin_cublas_set_stream(self.raw, stream.raw) }, "cublas_set_stream")
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = set_device(self.dev);
            unsafe { let _ = breadgin_cublas_destroy(self.raw); }
            self.raw = ptr::null_mut();
        }
    }
}

pub struct DeviceBuf {
    pub dev: i32,
    pub ptr: *mut c_void,
    pub bytes: usize,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(dev: i32, bytes: usize) -> Result<Self, String> {
        set_device(dev)?;
        let alloc_bytes = bytes.max(16);
        let mut ptr: *mut c_void = ptr::null_mut();
        check(unsafe { breadgin_malloc(&mut ptr, alloc_bytes) }, "malloc")?;
        Ok(Self { dev, ptr, bytes })
    }

    pub fn alloc_zeroed(dev: i32, bytes: usize) -> Result<Self, String> {
        let buf = Self::alloc(dev, bytes)?;
        buf.zero()?;
        Ok(buf)
    }

    pub fn from_bytes(dev: i32, data: &[u8]) -> Result<Self, String> {
        let buf = Self::alloc(dev, data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    pub fn from_ptrs(dev: i32, ptrs: &[*const c_void]) -> Result<Self, String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, ptrs.len() * std::mem::size_of::<*const c_void>())
        };
        Self::from_bytes(dev, bytes)
    }

    pub fn zero(&self) -> Result<(), String> {
        if self.bytes == 0 { return Ok(()); }
        set_device(self.dev)?;
        check(unsafe { breadgin_memset_zero(self.ptr, self.bytes) }, "memset_zero")
    }

    pub fn copy_from_host(&self, data: &[u8]) -> Result<(), String> {
        if data.is_empty() { return Ok(()); }
        if data.len() > self.bytes {
            return Err(format!("copy_from_host overflow: {} > {}", data.len(), self.bytes));
        }
        set_device(self.dev)?;
        check(unsafe { breadgin_memcpy_h2d(self.ptr, data.as_ptr() as *const c_void, data.len()) }, "memcpy_h2d")
    }

    pub fn copy_from_host_at(&self, byte_offset: usize, data: &[u8]) -> Result<(), String> {
        if data.is_empty() { return Ok(()); }
        let end = byte_offset
            .checked_add(data.len())
            .ok_or_else(|| "copy_from_host_at offset overflow".to_string())?;
        if end > self.bytes {
            return Err(format!(
                "copy_from_host_at overflow: {} + {} > {}",
                byte_offset,
                data.len(),
                self.bytes
            ));
        }
        set_device(self.dev)?;
        let dst = unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void };
        check(
            unsafe { breadgin_memcpy_h2d(dst, data.as_ptr() as *const c_void, data.len()) },
            "memcpy_h2d_at",
        )
    }

    pub fn copy_from_host_async(&self, data: &[u8]) -> Result<(), String> {
        if data.is_empty() { return Ok(()); }
        if data.len() > self.bytes {
            return Err(format!("copy_from_host_async overflow: {} > {}", data.len(), self.bytes));
        }
        set_device(self.dev)?;
        check(unsafe { breadgin_memcpy_h2d_async(self.ptr, data.as_ptr() as *const c_void, data.len()) }, "memcpy_h2d_async")
    }

    pub fn copy_to_host_async(&self, dst: &mut [u8]) -> Result<(), String> {
        if dst.is_empty() { return Ok(()); }
        if dst.len() > self.bytes {
            return Err(format!("copy_to_host_async overflow: {} > {}", dst.len(), self.bytes));
        }
        set_device(self.dev)?;
        check(unsafe { breadgin_memcpy_d2h_async(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len()) }, "memcpy_d2h_async")
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), String> {
        if dst.is_empty() { return Ok(()); }
        if dst.len() > self.bytes {
            return Err(format!("copy_to_host overflow: {} > {}", dst.len(), self.bytes));
        }
        set_device(self.dev)?;
        check(unsafe { breadgin_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len()) }, "memcpy_d2h")
    }

    #[inline] pub fn as_ptr(&self) -> *const c_void { self.ptr }
    #[inline] pub fn as_mut_ptr(&self) -> *mut c_void { self.ptr }
    #[inline] pub fn as_f32_ptr(&self) -> *const f32 { self.ptr as *const f32 }
    #[inline] pub fn as_f32_mut_ptr(&self) -> *mut f32 { self.ptr as *mut f32 }
    #[inline] pub fn as_i32_ptr(&self) -> *const i32 { self.ptr as *const i32 }
    #[inline] pub fn as_i32_mut_ptr(&self) -> *mut i32 { self.ptr as *mut i32 }
    #[inline] pub fn as_ptr_array(&self) -> *const *const c_void { self.ptr as *const *const c_void }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = set_device(self.dev);
            unsafe { let _ = breadgin_free(self.ptr); }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Page-locked, device-visible HOST buffer (cudaMallocHost). Under UVA the host
/// pointer is directly usable as a device pointer in kernel launches — zero-copy
/// reads stream over PCIe without an explicit H2D copy. Used for the qwen4 PLE
/// n-gram table (~19 GiB) which cannot fit in VRAM alongside the weights.
pub struct HostPinnedBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

unsafe impl Send for HostPinnedBuf {}
unsafe impl Sync for HostPinnedBuf {}

impl HostPinnedBuf {
    pub fn alloc(bytes: usize) -> Result<Self, String> {
        let alloc_bytes = bytes.max(16);
        let mut ptr: *mut c_void = ptr::null_mut();
        check(unsafe { breadgin_malloc_host(&mut ptr, alloc_bytes) }, "malloc_host")?;
        Ok(Self { ptr, bytes })
    }

    /// Host-side write of `data` at byte `offset` (plain memcpy — this memory IS
    /// host RAM; no CUDA call involved).
    pub fn write_at(&self, offset: usize, data: &[u8]) -> Result<(), String> {
        if offset + data.len() > self.bytes {
            return Err(format!(
                "HostPinnedBuf::write_at overflow: {} + {} > {}",
                offset,
                data.len(),
                self.bytes
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), (self.ptr as *mut u8).add(offset), data.len());
        }
        Ok(())
    }

    #[inline] pub fn as_ptr(&self) -> *const c_void { self.ptr }
    #[inline] pub fn as_mut_ptr(&self) -> *mut c_void { self.ptr }
}

impl Drop for HostPinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = breadgin_free_host(self.ptr); }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Sync-free decode doorbell (qwen4 DP1): mapped pinned host buffer written by
/// `breadgin_doorbell_write[_b]` from inside the decode graph. Layout is
/// binary-fixed and must match `breadgin_doorbell_t` in breadgin_kernels.cu:
/// `{u64 seq, i32 token, i32 eos}` header + optional trailing i32 tokens
/// (multi-row spec-verify variant). The host spins on `seq` (written LAST by
/// the kernel, after __threadfence_system) — no cudaStreamSynchronize.
pub struct DoorbellBuf {
    inner: HostPinnedBuf,
}

unsafe impl Send for DoorbellBuf {}
unsafe impl Sync for DoorbellBuf {}

impl DoorbellBuf {
    /// `b` = trailing token slots (0 for the single-token s=1 doorbell).
    pub fn alloc(b: usize) -> Result<Self, String> {
        Ok(Self { inner: HostPinnedBuf::alloc(16 + 4 * b)? })
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut c_void { self.inner.as_mut_ptr() }

    #[inline]
    pub fn seq(&self) -> u64 {
        unsafe { std::ptr::read_volatile(self.inner.ptr as *const u64) }
    }

    #[inline]
    pub fn token(&self) -> i32 {
        unsafe { std::ptr::read_volatile((self.inner.ptr as *const u8).add(8) as *const i32) }
    }

    #[inline]
    pub fn eos(&self) -> i32 {
        unsafe { std::ptr::read_volatile((self.inner.ptr as *const u8).add(12) as *const i32) }
    }

    /// Trailing multi-row tokens (spec-verify variant). Call AFTER `spin_until`.
    pub fn tokens(&self, b: usize) -> Vec<i32> {
        (0..b)
            .map(|i| unsafe {
                std::ptr::read_volatile((self.inner.ptr as *const u8).add(16 + 4 * i) as *const i32)
            })
            .collect()
    }

    /// Spin until `seq >= expected` (monotonic counter; never wraps in practice).
    /// Returns Err on a 120 s timeout (dead GPU / lost doorbell) instead of
    /// hanging forever.
    pub fn spin_until(&self, expected: u64) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        loop {
            if self.seq() >= expected {
                return Ok(());
            }
            if t0.elapsed().as_secs() > 120 {
                return Err(format!("doorbell timeout waiting for seq={expected} (have seq={})", self.seq()));
            }
            std::hint::spin_loop();
        }
    }
}

pub struct CudaEvent {
    pub dev: i32,
    pub raw: CudaEventRaw,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn new(dev: i32) -> Result<Self, String> {
        set_device(dev)?;
        let mut raw: CudaEventRaw = ptr::null_mut();
        check(unsafe { breadgin_event_create(&mut raw) }, "event_create")?;
        Ok(Self { dev, raw })
    }

    /// Timing-enabled event (cudaEventDefault) — required for `elapsed_ms`.
    /// Slightly higher record cost than the DisableTiming default; profiling only.
    pub fn new_timing(dev: i32) -> Result<Self, String> {
        set_device(dev)?;
        let mut raw: CudaEventRaw = ptr::null_mut();
        check(unsafe { breadgin_event_create_timing(&mut raw) }, "event_create_timing")?;
        Ok(Self { dev, raw })
    }

    pub fn record(&self, stream: &CudaStream) -> Result<(), String> {
        set_device(self.dev)?;
        check(unsafe { breadgin_event_record(self.raw, stream.raw) }, "event_record")
    }

    pub fn wait_on(&self, stream: &CudaStream) -> Result<(), String> {
        set_device(stream.dev)?;
        check(unsafe { breadgin_stream_wait_event(stream.raw, self.raw) }, "stream_wait_event")
    }

    /// GPU-side elapsed milliseconds between two recorded events (both must have
    /// completed). Used by the BREADGIN_DECODE_PROFILE instrumentation.
    pub fn elapsed_ms(&self, later: &CudaEvent) -> Result<f32, String> {
        let mut ms = 0.0f32;
        set_device(self.dev)?;
        check(unsafe { breadgin_event_elapsed_ms(self.raw, later.raw, &mut ms) }, "event_elapsed_ms")?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = set_device(self.dev);
            unsafe { let _ = breadgin_event_destroy(self.raw); }
            self.raw = ptr::null_mut();
        }
    }
}

pub fn copy_between_devices(dst: &DeviceBuf, src: &DeviceBuf, bytes: usize) -> Result<(), String> {
    if bytes == 0 { return Ok(()); }
    if dst.dev == src.dev {
        set_device(dst.dev)?;
        check(unsafe { breadgin_memcpy_d2d(dst.ptr, src.ptr, bytes) }, "memcpy_d2d")
    } else {
        check(unsafe { breadgin_memcpy_peer(dst.ptr, dst.dev, src.ptr, src.dev, bytes) }, "memcpy_peer")
    }
}

pub fn copy_between_devices_async(
    dst: &DeviceBuf,
    src: &DeviceBuf,
    bytes: usize,
    stream: &CudaStream,
) -> Result<(), String> {
    if bytes == 0 { return Ok(()); }
    if dst.dev == src.dev {
        stream.activate()?;
        check(unsafe { breadgin_memcpy_d2d_async(dst.ptr, src.ptr, bytes) }, "memcpy_d2d_async")
    } else {
        set_device(stream.dev)?;
        check(unsafe { breadgin_memcpy_peer_async(dst.ptr, dst.dev, src.ptr, src.dev, bytes, stream.raw) }, "memcpy_peer_async")
    }
}
