// Native SM80/SM120 Stage-2B Training Backward & Optimizer Kernels for `breadgin`.
//
// Model-agnostic primitives shared across Dory 2.0-4B, NemoChonk-Nano-95B, and Qwen4:
//   1. breadgin_rmsnorm_bwd_bf16             — frozen-weight RMSNorm backward
//   2. breadgin_relu2_bwd_bf16               — ReLU^2 backward (Dory 2.0 MLP)
//   3. breadgin_gated_rmsnorm_bwd_bf16       — RMSNorm(O * SiLU(Z), W) backward (GDP output)
//   4. breadgin_causal_conv1d_silu_k4_bwd_bf16 — causal depthwise Conv1d(k=4)+SiLU backward
//   5. breadgin_gdp_gates_bwd_bf16           — GDP (a_raw, b_raw) -> (g, beta) backward
//   6. breadgin_dory2_cond_mod_bwd_bf16      — Dory2 FiLM + rank-r adapter + gated residual backward
//   7. breadgin_dory2_seam_entry_bwd_bf16    — Dory2 loop seam entry backward
//   8. breadgin_dory2_seam_exit_bwd_bf16     — Dory2 loop seam exit backward
//   9. breadgin_dory2_state_upd_bwd_bf16     — Dory2 recurrent state update backward
//  10. breadgin_causal_gqa_attn_fwd_bf16     — Flash-style causal GQA forward (returns O + LSE)
//  11. breadgin_causal_gqa_attn_bwd_bf16     — Exact causal GQA backward (dQ, dK, dV, zero [S,S] HBM!)
//  12. breadgin_ce_loss_bwd_logits_bf16      — Fused weighted cross-entropy loss + dLogits (in-place)
//  13. breadgin_adamw_step_f32               — Fused FP32 AdamW update with global grad-clip scaling
//  14. breadgin_lora_merge_bf16              — Exact FP32-accumulated BF16 merge W_live = W_base + scale*(B@A)

#include "breadgin_kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdint.h>

#define TB_CHECK_RET(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "TrainBwd CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return (int)_e; \
    } \
} while (0)

static inline cudaStream_t tb_stream() {
    return reinterpret_cast<cudaStream_t>(breadgin_get_stream());
}

static __device__ __forceinline__ float tb_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float tb_block_sum(float v, float* smem) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    v = tb_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    float tot = (tid < nwarps) ? smem[tid] : 0.0f;
    if (warp == 0) {
        tot = tb_warp_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

static __device__ __forceinline__ float tb_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ============================================================================
// 1. Frozen-weight RMSNorm Backward: Y = (X * rsqrt(mean(X^2) + eps)) * W
//    dX_i = r * (dY_i * W_i) - (r^3 / D) * sum_j(dY_j * W_j * X_j) * X_i
// ============================================================================
__global__ void tb_rmsnorm_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ dY,
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ dX,
    int D, float eps, int accumulate)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16* dy_r = dY + (size_t)row * D;
    const __nv_bfloat16* x_r  = X  + (size_t)row * D;
    __nv_bfloat16*       dx_r = dX + (size_t)row * D;

    __shared__ float s_red[32];
    float sq = 0.0f;
    float dot = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float x  = __bfloat162float(x_r[i]);
        float dy = __bfloat162float(dy_r[i]);
        float w  = __bfloat162float(W[i]);
        sq = fmaf(x, x, sq);
        dot = fmaf(dy * w, x, dot);
    }
    float sum_sq = tb_block_sum(sq, s_red);
    __syncthreads();
    float sum_dot = tb_block_sum(dot, s_red);

    float inv = rsqrtf(sum_sq / (float)D + eps);
    float coeff = (inv * inv * inv) * (sum_dot / (float)D);

    for (int i = tid; i < D; i += blockDim.x) {
        float x  = __bfloat162float(x_r[i]);
        float dy = __bfloat162float(dy_r[i]);
        float w  = __bfloat162float(W[i]);
        float v  = inv * (dy * w) - coeff * x;
        if (accumulate) v += __bfloat162float(dx_r[i]);
        dx_r[i] = __float2bfloat16(v);
    }
}

extern "C" int breadgin_rmsnorm_bwd_bf16(
    const void* dY, const void* X, const void* W, void* dX,
    int S, int D, float eps, int accumulate)
{
    if (S <= 0 || D <= 0) return 0;
    tb_rmsnorm_bwd_bf16_kernel<<<S, 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(dY),
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<const __nv_bfloat16*>(W),
        reinterpret_cast<__nv_bfloat16*>(dX),
        D, eps, accumulate);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 2. ReLU^2 Backward: Y = relu(X)^2 -> dX = (X > 0) ? 2 * X * dY : 0
// ============================================================================
__global__ void tb_relu2_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ dY,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ dX,
    size_t N)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float x = __bfloat162float(X[idx]);
        float dy = __bfloat162float(dY[idx]);
        dX[idx] = __float2bfloat16(x > 0.0f ? (2.0f * x * dy) : 0.0f);
    }
}

extern "C" int breadgin_relu2_bwd_bf16(const void* dY, const void* X, void* dX, size_t N) {
    if (N == 0) return 0;
    int blocks = (int)((N + 255) / 256);
    tb_relu2_bwd_bf16_kernel<<<blocks, 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(dY),
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<__nv_bfloat16*>(dX), N);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 3. Fused Gated Group-RMSNorm Backward:
//    G = O * SiLU(Z), Y = GroupRMSNorm(G, W, eps)
//    Grid: dim3(S, n_groups), blockDim = 128
// ============================================================================
__global__ void tb_gated_rmsnorm_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ dY,
    const __nv_bfloat16* __restrict__ O,
    const __nv_bfloat16* __restrict__ Z,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ dO,
    __nv_bfloat16* __restrict__ dZ,
    int n_groups, int group_dim, float eps)
{
    int tok = blockIdx.x;
    int grp = blockIdx.y;
    int tid = threadIdx.x;
    int vd = n_groups * group_dim;
    size_t base = (size_t)tok * vd + (size_t)grp * group_dim;
    const __nv_bfloat16* w_g = W + (size_t)grp * group_dim;

    __shared__ float s_red[32];
    float sq = 0.0f;
    float dot = 0.0f;
    for (int i = tid; i < group_dim; i += blockDim.x) {
        float o  = __bfloat162float(O[base + i]);
        float z  = __bfloat162float(Z[base + i]);
        float sz = tb_sigmoid(z);
        float g  = o * (z * sz);
        float dy = __bfloat162float(dY[base + i]);
        float w  = __bfloat162float(w_g[i]);
        sq = fmaf(g, g, sq);
        dot = fmaf(dy * w, g, dot);
    }
    float sum_sq = tb_block_sum(sq, s_red);
    __syncthreads();
    float sum_dot = tb_block_sum(dot, s_red);

    float inv = rsqrtf(sum_sq / (float)group_dim + eps);
    float coeff = (inv * inv * inv) * (sum_dot / (float)group_dim);

    for (int i = tid; i < group_dim; i += blockDim.x) {
        float o  = __bfloat162float(O[base + i]);
        float z  = __bfloat162float(Z[base + i]);
        float sz = tb_sigmoid(z);
        float silu_z = z * sz;
        float g  = o * silu_z;
        float dy = __bfloat162float(dY[base + i]);
        float w  = __bfloat162float(w_g[i]);
        float dg = inv * (dy * w) - coeff * g;
        float silu_deriv = sz * (1.0f + z * (1.0f - sz));
        dO[base + i] = __float2bfloat16(dg * silu_z);
        dZ[base + i] = __float2bfloat16(dg * o * silu_deriv);
    }
}

extern "C" int breadgin_gated_rmsnorm_bwd_bf16(
    const void* dY, const void* O, const void* Z, const void* W,
    void* dO, void* dZ, int S, int n_groups, int group_dim, float eps)
{
    if (S <= 0 || n_groups <= 0 || group_dim <= 0) return 0;
    dim3 grid(S, n_groups);
    tb_gated_rmsnorm_bwd_bf16_kernel<<<grid, 128, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(dY),
        reinterpret_cast<const __nv_bfloat16*>(O),
        reinterpret_cast<const __nv_bfloat16*>(Z),
        reinterpret_cast<const __nv_bfloat16*>(W),
        reinterpret_cast<__nv_bfloat16*>(dO),
        reinterpret_cast<__nv_bfloat16*>(dZ),
        n_groups, group_dim, eps);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 4. Causal Depthwise Conv1d (kernel=4) + SiLU Backward:
//    Forward: pre[t, c] = sum_{j=0..3} w[c, 3-j] * x[t-j, c] (x[t<0]=0), Y = SiLU(pre)
//    Backward: dPre[t, c] = dY[t, c] * SiLU'(pre[t, c])
//              dX[t, c]   = sum_{j=0..3} w[c, 3-j] * dPre[t+j, c] (dPre[t>=S]=0)
//    Zero extra activation memory (recomputes 4-tap conv in registers)!
// ============================================================================
__global__ void tb_causal_conv1d_silu_k4_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ dY,    // [S, C]
    const __nv_bfloat16* __restrict__ X,     // [S, C]
    const __nv_bfloat16* __restrict__ W,     // [C, 4] (w[c, 3] = current tap, w[c, 0] = t-3 tap)
    __nv_bfloat16* __restrict__ dX,          // [S, C]
    int S, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= C || t >= S) return;

    float w0 = __bfloat162float(W[(size_t)c * 4 + 0]); // tap j=3 (oldest)
    float w1 = __bfloat162float(W[(size_t)c * 4 + 1]); // tap j=2
    float w2 = __bfloat162float(W[(size_t)c * 4 + 2]); // tap j=1
    float w3 = __bfloat162float(W[(size_t)c * 4 + 3]); // tap j=0 (newest)
    float w_tap[4] = {w3, w2, w1, w0};

    // Accumulate dX[t, c] = sum_{j=0..3} w_tap[j] * dPre[t + j, c]
    // where pre[t+j, c] uses X[t+j-3 .. t+j, c] -> preload 7 window values X[t-3 .. t+3]
    float xw[7];
    #pragma unroll
    for (int d = -3; d <= 3; ++d) {
        int ti = t + d;
        xw[d + 3] = (ti >= 0 && ti < S) ? __bfloat162float(X[(size_t)ti * C + c]) : 0.0f;
    }

    float dx_acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int tj = t + j;
        if (tj < S) {
            // pre[t+j] = w3*X[t+j] + w2*X[t+j-1] + w1*X[t+j-2] + w0*X[t+j-3]
            float pre = w3 * xw[j + 3] + w2 * xw[j + 2] + w1 * xw[j + 1] + w0 * xw[j + 0];
            float sp = tb_sigmoid(pre);
            float silu_d = sp * (1.0f + pre * (1.0f - sp));
            float dy = __bfloat162float(dY[(size_t)tj * C + c]);
            dx_acc = fmaf(w_tap[j], dy * silu_d, dx_acc);
        }
    }
    dX[(size_t)t * C + c] = __float2bfloat16(dx_acc);
}

extern "C" int breadgin_causal_conv1d_silu_k4_bwd_bf16(
    const void* dY, const void* X, const void* W, void* dX, int S, int C)
{
    if (S <= 0 || C <= 0) return 0;
    dim3 grid((C + 255) / 256, S);
    tb_causal_conv1d_silu_k4_bwd_bf16_kernel<<<grid, 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(dY),
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<const __nv_bfloat16*>(W),
        reinterpret_cast<__nv_bfloat16*>(dX), S, C);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 5. GDP Gates Backward:
//    g[t, h]       = neg_exp_a[h] * softplus(a_raw[t, h] + dt_bias[h])
//    beta[t, h, u] = sigmoid(b_raw[t, u, h])  (note: b_raw layout [S, HH, H]!)
// ============================================================================
__global__ void tb_gdp_gates_bwd_bf16_kernel(
    const float* __restrict__ dG,            // [S, H]
    const float* __restrict__ dBeta,         // [S, H, HH]
    const __nv_bfloat16* __restrict__ a_raw, // [S, H]
    const __nv_bfloat16* __restrict__ b_raw, // [S, HH, H] (Dory2/NemoChonk in_proj layout!)
    const float* __restrict__ neg_exp_a,     // [H]
    const float* __restrict__ dt_bias,       // [H]
    __nv_bfloat16* __restrict__ dA_raw,      // [S, H]
    __nv_bfloat16* __restrict__ dB_raw,      // [S, HH, H]
    int S, int H, int HH)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)S * H;
    if (idx >= total) return;
    int t = (int)(idx / H);
    int h = (int)(idx - (size_t)t * H);

    float ar = __bfloat162float(a_raw[idx]);
    float x = ar + dt_bias[h];
    float sp_d = tb_sigmoid(x); // d/dx softplus(x) = sigmoid(x)
    dA_raw[idx] = __float2bfloat16(dG[idx] * neg_exp_a[h] * sp_d);

    for (int u = 0; u < HH; ++u) {
        size_t b_off = ((size_t)t * HH + u) * H + h;
        size_t db_off = ((size_t)t * H + h) * HH + u;
        float br = __bfloat162float(b_raw[b_off]);
        float sb = tb_sigmoid(br);
        dB_raw[b_off] = __float2bfloat16(dBeta[db_off] * sb * (1.0f - sb));
    }
}

extern "C" int breadgin_gdp_gates_bwd_bf16(
    const float* dG, const float* dBeta,
    const void* a_raw, const void* b_raw,
    const float* neg_exp_a, const float* dt_bias,
    void* dA_raw, void* dB_raw,
    int S, int H, int HH)
{
    if (S <= 0 || H <= 0) return 0;
    size_t total = (size_t)S * H;
    int blocks = (int)((total + 255) / 256);
    tb_gdp_gates_bwd_bf16_kernel<<<blocks, 256, 0, tb_stream()>>>(
        dG, dBeta,
        reinterpret_cast<const __nv_bfloat16*>(a_raw),
        reinterpret_cast<const __nv_bfloat16*>(b_raw),
        neg_exp_a, dt_bias,
        reinterpret_cast<__nv_bfloat16*>(dA_raw),
        reinterpret_cast<__nv_bfloat16*>(dB_raw),
        S, H, HH);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 6. Causal GQA Attention Forward (with LSE) & Exact Backward (Zero [S,S] HBM!)
//    Head dim D = 128 (Dory 2.0 FullAttn Hq=24/Hkv=8, NemoChonk DSA Hq=16/Hkv=1)
//    Layout: Q [S, Hq, 128], K [S, Hkv, 128], V [S, Hkv, 128], O [S, Hq, 128]
//    Backward uses deterministic per-Q-head dK/dV reduction (zero atomicAdd!).
// ============================================================================
static constexpr int ATTN_D = 128;

__global__ void tb_causal_gqa_attn_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q, // [S, Hq, 128]
    const __nv_bfloat16* __restrict__ K, // [S, Hkv, 128]
    const __nv_bfloat16* __restrict__ V, // [S, Hkv, 128]
    __nv_bfloat16* __restrict__ O,       // [S, Hq, 128]
    float* __restrict__ LSE,             // [Hq, S]
    int S, int Hq, int Hkv, float scale)
{
    // 1 warp (32 lanes) per (query_pos, q_head): each lane owns 4 dims of D=128!
    int qh = blockIdx.x;
    int t  = blockIdx.y * blockDim.y + threadIdx.y;
    int lane = threadIdx.x; // 0..31
    if (t >= S) return;

    int group = Hq / Hkv;
    int kvh = qh / group;

    const __nv_bfloat16* qp = Q + ((size_t)t * Hq + qh) * ATTN_D;
    uint2 qu = __ldg(reinterpret_cast<const uint2*>(qp) + lane);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
    float2 q0 = __bfloat1622float2(qb[0]);
    float2 q1 = __bfloat1622float2(qb[1]);
    float qv0 = q0.x * scale, qv1 = q0.y * scale, qv2 = q1.x * scale, qv3 = q1.y * scale;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int s = 0; s <= t; ++s) {
        const __nv_bfloat16* kp = K + ((size_t)s * Hkv + kvh) * ATTN_D;
        uint2 ku = __ldg(reinterpret_cast<const uint2*>(kp) + lane);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
        float2 k0 = __bfloat1622float2(kb[0]);
        float2 k1 = __bfloat1622float2(kb[1]);

        float dot = qv0 * k0.x + qv1 * k0.y + qv2 * k1.x + qv3 * k1.y;
        float score = __shfl_sync(0xffffffffu, tb_warp_sum(dot), 0);

        float m_new = fmaxf(m_i, score);
        float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        const __nv_bfloat16* vp = V + ((size_t)s * Hkv + kvh) * ATTN_D;
        uint2 vu = __ldg(reinterpret_cast<const uint2*>(vp) + lane);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vu);
        float2 v0 = __bfloat1622float2(vb[0]);
        float2 v1 = __bfloat1622float2(vb[1]);

        acc0 = fmaf(acc0, alpha, p * v0.x);
        acc1 = fmaf(acc1, alpha, p * v0.y);
        acc2 = fmaf(acc2, alpha, p * v1.x);
        acc3 = fmaf(acc3, alpha, p * v1.y);
    }

    float inv_l = 1.0f / fmaxf(l_i, 1e-20f);
    __nv_bfloat16* op = O + ((size_t)t * Hq + qh) * ATTN_D;
    reinterpret_cast<__nv_bfloat162*>(op)[lane * 2 + 0] = __floats2bfloat162_rn(acc0 * inv_l, acc1 * inv_l);
    reinterpret_cast<__nv_bfloat162*>(op)[lane * 2 + 1] = __floats2bfloat162_rn(acc2 * inv_l, acc3 * inv_l);
    if (lane == 0) {
        LSE[(size_t)qh * S + t] = m_i + logf(fmaxf(l_i, 1e-20f));
    }
}

// Compute D_i = sum_d(dO[t, qh, d] * O[t, qh, d]) -> [Hq, S] FP32
__global__ void tb_attn_compute_D_kernel(
    const __nv_bfloat16* __restrict__ dO,
    const __nv_bfloat16* __restrict__ O,
    float* __restrict__ D_out, // [Hq, S]
    int S, int Hq)
{
    int qh = blockIdx.x;
    int t  = blockIdx.y * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    if (t >= S) return;

    size_t off = ((size_t)t * Hq + qh) * ATTN_D;
    uint2 du = __ldg(reinterpret_cast<const uint2*>(dO + off) + lane);
    uint2 ou = __ldg(reinterpret_cast<const uint2*>(O  + off) + lane);
    const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&du);
    const __nv_bfloat162* ob = reinterpret_cast<const __nv_bfloat162*>(&ou);
    float2 d0 = __bfloat1622float2(db[0]), d1 = __bfloat1622float2(db[1]);
    float2 o0 = __bfloat1622float2(ob[0]), o1 = __bfloat1622float2(ob[1]);
    float s = d0.x * o0.x + d0.y * o0.y + d1.x * o1.x + d1.y * o1.y;
    s = tb_warp_sum(s);
    if (lane == 0) D_out[(size_t)qh * S + t] = s;
}

// Compute dQ[t, qh, 128] (1 warp per (t, qh), zero atomics!)
__global__ void tb_causal_gqa_attn_bwd_dq_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE,   // [Hq, S]
    const float* __restrict__ D_arr, // [Hq, S]
    __nv_bfloat16* __restrict__ dQ,  // [S, Hq, 128]
    int S, int Hq, int Hkv, float scale)
{
    int qh = blockIdx.x;
    int t  = blockIdx.y * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    if (t >= S) return;

    int kvh = qh / (Hq / Hkv);
    float lse_t = LSE[(size_t)qh * S + t];
    float D_t   = D_arr[(size_t)qh * S + t];

    size_t q_off = ((size_t)t * Hq + qh) * ATTN_D;
    uint2 qu = __ldg(reinterpret_cast<const uint2*>(Q + q_off) + lane);
    uint2 du = __ldg(reinterpret_cast<const uint2*>(dO + q_off) + lane);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
    const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&du);
    float2 q0 = __bfloat1622float2(qb[0]), q1 = __bfloat1622float2(qb[1]);
    float2 d0 = __bfloat1622float2(db[0]), d1 = __bfloat1622float2(db[1]);
    float qv0 = q0.x * scale, qv1 = q0.y * scale, qv2 = q1.x * scale, qv3 = q1.y * scale;

    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
    for (int s = 0; s <= t; ++s) {
        size_t kv_off = ((size_t)s * Hkv + kvh) * ATTN_D;
        uint2 ku = __ldg(reinterpret_cast<const uint2*>(K + kv_off) + lane);
        uint2 vu = __ldg(reinterpret_cast<const uint2*>(V + kv_off) + lane);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vu);
        float2 k0 = __bfloat1622float2(kb[0]), k1 = __bfloat1622float2(kb[1]);
        float2 v0 = __bfloat1622float2(vb[0]), v1 = __bfloat1622float2(vb[1]);

        float score = __shfl_sync(0xffffffffu, tb_warp_sum(qv0 * k0.x + qv1 * k0.y + qv2 * k1.x + qv3 * k1.y), 0);
        float p = expf(score - lse_t);
        float dp = __shfl_sync(0xffffffffu, tb_warp_sum(d0.x * v0.x + d0.y * v0.y + d1.x * v1.x + d1.y * v1.y), 0);
        float ds = p * (dp - D_t) * scale;

        dq0 = fmaf(ds, k0.x, dq0);
        dq1 = fmaf(ds, k0.y, dq1);
        dq2 = fmaf(ds, k1.x, dq2);
        dq3 = fmaf(ds, k1.y, dq3);
    }

    __nv_bfloat16* dqp = dQ + q_off;
    reinterpret_cast<__nv_bfloat162*>(dqp)[lane * 2 + 0] = __floats2bfloat162_rn(dq0, dq1);
    reinterpret_cast<__nv_bfloat162*>(dqp)[lane * 2 + 1] = __floats2bfloat162_rn(dq2, dq3);
}

// Compute dK[s, kvh, 128] and dV[s, kvh, 128] (1 warp per (s, kvh) looping over its GQA group -> ZERO atomics!)
__global__ void tb_causal_gqa_attn_bwd_dkv_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE,   // [Hq, S]
    const float* __restrict__ D_arr, // [Hq, S]
    __nv_bfloat16* __restrict__ dK,  // [S, Hkv, 128]
    __nv_bfloat16* __restrict__ dV,  // [S, Hkv, 128]
    int S, int Hq, int Hkv, float scale)
{
    int kvh = blockIdx.x;
    int s   = blockIdx.y * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    if (s >= S) return;

    int group = Hq / Hkv;
    int qh0 = kvh * group;

    size_t kv_off = ((size_t)s * Hkv + kvh) * ATTN_D;
    uint2 ku = __ldg(reinterpret_cast<const uint2*>(K + kv_off) + lane);
    uint2 vu = __ldg(reinterpret_cast<const uint2*>(V + kv_off) + lane);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vu);
    float2 k0 = __bfloat1622float2(kb[0]), k1 = __bfloat1622float2(kb[1]);
    float2 v0 = __bfloat1622float2(vb[0]), v1 = __bfloat1622float2(vb[1]);

    float dk0 = 0.0f, dk1 = 0.0f, dk2 = 0.0f, dk3 = 0.0f;
    float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;

    for (int g = 0; g < group; ++g) {
        int qh = qh0 + g;
        for (int t = s; t < S; ++t) {
            float lse_t = LSE[(size_t)qh * S + t];
            float D_t   = D_arr[(size_t)qh * S + t];
            size_t q_off = ((size_t)t * Hq + qh) * ATTN_D;
            uint2 qu = __ldg(reinterpret_cast<const uint2*>(Q + q_off) + lane);
            uint2 du = __ldg(reinterpret_cast<const uint2*>(dO + q_off) + lane);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
            const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&du);
            float2 q0 = __bfloat1622float2(qb[0]), q1 = __bfloat1622float2(qb[1]);
            float2 d0 = __bfloat1622float2(db[0]), d1 = __bfloat1622float2(db[1]);

            float score = __shfl_sync(0xffffffffu, tb_warp_sum((q0.x * k0.x + q0.y * k0.y + q1.x * k1.x + q1.y * k1.y) * scale), 0);
            float p = expf(score - lse_t);
            float dp = __shfl_sync(0xffffffffu, tb_warp_sum(d0.x * v0.x + d0.y * v0.y + d1.x * v1.x + d1.y * v1.y), 0);
            float ds = p * (dp - D_t) * scale;

            dv0 = fmaf(p, d0.x, dv0); dv1 = fmaf(p, d0.y, dv1); dv2 = fmaf(p, d1.x, dv2); dv3 = fmaf(p, d1.y, dv3);
            dk0 = fmaf(ds, q0.x, dk0); dk1 = fmaf(ds, q0.y, dk1); dk2 = fmaf(ds, q1.x, dk2); dk3 = fmaf(ds, q1.y, dk3);
        }
    }

    __nv_bfloat16* dkp = dK + kv_off;
    __nv_bfloat16* dvp = dV + kv_off;
    reinterpret_cast<__nv_bfloat162*>(dkp)[lane * 2 + 0] = __floats2bfloat162_rn(dk0, dk1);
    reinterpret_cast<__nv_bfloat162*>(dkp)[lane * 2 + 1] = __floats2bfloat162_rn(dk2, dk3);
    reinterpret_cast<__nv_bfloat162*>(dvp)[lane * 2 + 0] = __floats2bfloat162_rn(dv0, dv1);
    reinterpret_cast<__nv_bfloat162*>(dvp)[lane * 2 + 1] = __floats2bfloat162_rn(dv2, dv3);
}

extern "C" int breadgin_causal_gqa_attn_fwd_bf16(
    const void* Q, const void* K, const void* V,
    void* O, float* LSE, int S, int Hq, int Hkv, float scale)
{
    if (S <= 0 || Hq <= 0 || Hkv <= 0) return 0;
    dim3 block(32, 4);
    dim3 grid(Hq, (S + 3) / 4);
    tb_causal_gqa_attn_fwd_bf16_kernel<<<grid, block, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(K),
        reinterpret_cast<const __nv_bfloat16*>(V),
        reinterpret_cast<__nv_bfloat16*>(O), LSE, S, Hq, Hkv, scale);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_causal_gqa_attn_bwd_bf16(
    const void* Q, const void* K, const void* V, const void* O, const void* dO,
    const float* LSE, float* D_scratch,
    void* dQ, void* dK, void* dV,
    int S, int Hq, int Hkv, float scale)
{
    if (S <= 0 || Hq <= 0 || Hkv <= 0) return 0;
    dim3 block(32, 4);
    dim3 g_q(Hq, (S + 3) / 4);
    dim3 g_kv(Hkv, (S + 3) / 4);

    tb_attn_compute_D_kernel<<<g_q, block, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(dO),
        reinterpret_cast<const __nv_bfloat16*>(O), D_scratch, S, Hq);
    TB_CHECK_RET(cudaGetLastError());

    tb_causal_gqa_attn_bwd_dq_kernel<<<g_q, block, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(K),
        reinterpret_cast<const __nv_bfloat16*>(V),
        reinterpret_cast<const __nv_bfloat16*>(dO),
        LSE, D_scratch, reinterpret_cast<__nv_bfloat16*>(dQ),
        S, Hq, Hkv, scale);
    TB_CHECK_RET(cudaGetLastError());

    tb_causal_gqa_attn_bwd_dkv_kernel<<<g_kv, block, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const __nv_bfloat16*>(K),
        reinterpret_cast<const __nv_bfloat16*>(V),
        reinterpret_cast<const __nv_bfloat16*>(dO),
        LSE, D_scratch,
        reinterpret_cast<__nv_bfloat16*>(dK),
        reinterpret_cast<__nv_bfloat16*>(dV),
        S, Hq, Hkv, scale);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 7. Fused Weighted Cross-Entropy Loss + dLogits (in-place BF16 logits -> dLogits)
//    logits: [C, V] BF16 (overwritten with dLogits BF16!), labels: [C] i32 (-100 masked),
//    weights: [C] f32 (pre-divided by total weight sum W_sum; 0 for masked tokens!),
//    out_nll: [C] f32 (per-token unweighted NLL for exact loss & DPO logprob logging!).
// ============================================================================
__global__ void tb_ce_loss_bwd_logits_bf16_kernel(
    __nv_bfloat16* __restrict__ logits,
    const int32_t* __restrict__ labels,
    const float* __restrict__ weights,
    float* __restrict__ out_nll,
    int V)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int label = labels[row];
    float w = weights[row];
    __nv_bfloat16* row_ptr = logits + (size_t)row * V;

    if (label < 0 || label >= V || w == 0.0f) {
        if (tid == 0) out_nll[row] = 0.0f;
        for (int i = tid; i < V; i += blockDim.x) row_ptr[i] = __float2bfloat16(0.0f);
        return;
    }

    __shared__ float s_red[32];
    // 1. Max logit
    float mx = -FLT_MAX;
    for (int i = tid; i < V; i += blockDim.x) {
        mx = fmaxf(mx, __bfloat162float(row_ptr[i]));
    }
    // Block max via warp shuffle + smem
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    float bmax = (tid < nwarps) ? s_red[tid] : -FLT_MAX;
    if (warp == 0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_down_sync(0xffffffffu, bmax, off));
        if (lane == 0) s_red[0] = bmax;
    }
    __syncthreads();
    float row_max = s_red[0];

    // 2. Sum exp
    float sum_e = 0.0f;
    for (int i = tid; i < V; i += blockDim.x) {
        sum_e += expf(__bfloat162float(row_ptr[i]) - row_max);
    }
    float row_sum = tb_block_sum(sum_e, s_red);
    float lse = row_max + logf(fmaxf(row_sum, 1e-20f));
    if (tid == 0) {
        out_nll[row] = lse - __bfloat162float(row_ptr[label]);
    }

    // 3. In-place dLogits = w * (softmax(logits) - one_hot(label))
    float inv_sum = 1.0f / fmaxf(row_sum, 1e-20f);
    for (int i = tid; i < V; i += blockDim.x) {
        float p = expf(__bfloat162float(row_ptr[i]) - row_max) * inv_sum;
        float g = w * (p - (i == label ? 1.0f : 0.0f));
        row_ptr[i] = __float2bfloat16(g);
    }
}

extern "C" int breadgin_ce_loss_bwd_logits_bf16(
    void* logits_inout, const int32_t* labels, const float* weights, float* out_nll,
    int C, int V)
{
    if (C <= 0 || V <= 0) return 0;
    tb_ce_loss_bwd_logits_bf16_kernel<<<C, 256, 0, tb_stream()>>>(
        reinterpret_cast<__nv_bfloat16*>(logits_inout), labels, weights, out_nll, V);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 8. Dory 2.0 Loop Seam & Conditioning Backward Helpers
// ============================================================================
// Elementwise gated residual: out = x + gate * y  ->  dX += dOut, dY = dOut * gate
__global__ void tb_gated_res_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ dOut, // [S, H]
    const __nv_bfloat16* __restrict__ gate, // [H] (broadcast across S)
    __nv_bfloat16* __restrict__ dX,         // [S, H] (optional accumulate)
    __nv_bfloat16* __restrict__ dY,         // [S, H]
    int S, int H, int add_to_dx)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t N = (size_t)S * H;
    if (idx >= N) return;
    int col = (int)(idx % H);
    float d = __bfloat162float(dOut[idx]);
    float g = __bfloat162float(gate[col]);
    dY[idx] = __float2bfloat16(d * g);
    if (dX != nullptr) {
        float prev = add_to_dx ? __bfloat162float(dX[idx]) : 0.0f;
        dX[idx] = __float2bfloat16(prev + d);
    }
}

extern "C" int breadgin_gated_res_bwd_bf16(
    const void* dOut, const void* gate, void* dX, void* dY,
    int S, int H, int add_to_dx)
{
    if (S <= 0 || H <= 0) return 0;
    size_t N = (size_t)S * H;
    tb_gated_res_bwd_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(dOut),
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<__nv_bfloat16*>(dX),
        reinterpret_cast<__nv_bfloat16*>(dY), S, H, add_to_dx);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// Loop seam exit backward: out = state + gate * (new_state - state)
//   d_state += dOut * (1 - gate), d_new = dOut * gate
__global__ void tb_seam_exit_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ dOut,
    const __nv_bfloat16* __restrict__ gate, // [H]
    __nv_bfloat16* __restrict__ dState,     // [S, H] (accumulated!)
    __nv_bfloat16* __restrict__ dNew,       // [S, H]
    int S, int H)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t N = (size_t)S * H;
    if (idx >= N) return;
    int col = (int)(idx % H);
    float d = __bfloat162float(dOut[idx]);
    float g = __bfloat162float(gate[col]);
    dNew[idx] = __float2bfloat16(d * g);
    dState[idx] = __float2bfloat16(__bfloat162float(dState[idx]) + d * (1.0f - g));
}

extern "C" int breadgin_seam_exit_bwd_bf16(
    const void* dOut, const void* gate, void* dState, void* dNew, int S, int H)
{
    if (S <= 0 || H <= 0) return 0;
    size_t N = (size_t)S * H;
    tb_seam_exit_bwd_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(dOut),
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<__nv_bfloat16*>(dState),
        reinterpret_cast<__nv_bfloat16*>(dNew), S, H);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// Fused Dory 2.0 state_update + seam_exit backward (exact mirror of `dory2_state_update_exit_bf16`):
//   l = proj_logits + proj_bias; sig = sigmoid(l); beta = sig * alpha_softplus;
//   eff = exit_gate * beta; out = state + eff * (x_cur - state)
//   -> dState = dOut * (1 - eff), dXcur = dOut * eff,
//      dProjLogits = dOut * exit_gate * (x_cur - state) * alpha_softplus * sig * (1 - sig)
__global__ void tb_dory2_state_update_exit_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ dOut,
    const __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ x_cur,
    const __nv_bfloat16* __restrict__ proj_logits,
    const __nv_bfloat16* __restrict__ proj_bias,
    const float* __restrict__ alpha_softplus,
    const __nv_bfloat16* __restrict__ exit_gate,
    __nv_bfloat16* __restrict__ dState,
    __nv_bfloat16* __restrict__ dXcur,
    __nv_bfloat16* __restrict__ dProjLogits,
    int S, int H)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t N = (size_t)S * H;
    if (idx >= N) return;
    int col = (int)(idx % H);
    float d  = __bfloat162float(dOut[idx]);
    float st = __bfloat162float(state[idx]);
    float xc = __bfloat162float(x_cur[idx]);
    float l  = __bfloat162float(proj_logits[idx]) + __bfloat162float(proj_bias[col]);
    float sp = alpha_softplus[col];
    float eg = __bfloat162float(exit_gate[col]);
    float sig = tb_sigmoid(l);
    float eff = eg * sig * sp;

    dState[idx]      = __float2bfloat16(d * (1.0f - eff));
    dXcur[idx]       = __float2bfloat16(d * eff);
    dProjLogits[idx] = __float2bfloat16(d * eg * (xc - st) * sp * sig * (1.0f - sig));
}

extern "C" int breadgin_dory2_state_update_exit_bwd_bf16(
    const void* dOut, const void* state, const void* x_cur,
    const void* proj_logits, const void* proj_bias,
    const float* alpha_softplus, const void* exit_gate,
    void* dState, void* dXcur, void* dProjLogits, int S, int H)
{
    if (S <= 0 || H <= 0) return 0;
    size_t N = (size_t)S * H;
    tb_dory2_state_update_exit_bwd_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(dOut),
        reinterpret_cast<const __nv_bfloat16*>(state),
        reinterpret_cast<const __nv_bfloat16*>(x_cur),
        reinterpret_cast<const __nv_bfloat16*>(proj_logits),
        reinterpret_cast<const __nv_bfloat16*>(proj_bias),
        alpha_softplus,
        reinterpret_cast<const __nv_bfloat16*>(exit_gate),
        reinterpret_cast<__nv_bfloat16*>(dState),
        reinterpret_cast<__nv_bfloat16*>(dXcur),
        reinterpret_cast<__nv_bfloat16*>(dProjLogits), S, H);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// Elementwise accumulate: dst[t, c] += src[t, c] * vec[c]
__global__ void tb_add_mul_row_vec_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ vec,
    int S, int D)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t N = (size_t)S * D;
    if (idx < N) {
        int col = (int)(idx % D);
        float v = __bfloat162float(dst[idx]) + __bfloat162float(src[idx]) * __bfloat162float(vec[col]);
        dst[idx] = __float2bfloat16(v);
    }
}

extern "C" int breadgin_add_mul_row_vec_bf16(void* dst, const void* src, const void* vec, int S, int D) {
    if (S <= 0 || D <= 0) return 0;
    size_t N = (size_t)S * D;
    tb_add_mul_row_vec_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        reinterpret_cast<__nv_bfloat16*>(dst),
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<const __nv_bfloat16*>(vec), S, D);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// Fused Dory 2.0 state update backward (standalone)
//   beta = sigmoid(proj_out) * softplus(base_alpha)
//   out  = state + beta * (x_cur - state)
//   d_state += dOut * (1 - beta), d_x_cur = dOut * beta
//   d_proj_out = dOut * (x_cur - state) * softplus(base_alpha) * s * (1 - s)
__global__ void tb_state_upd_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ dOut,
    const __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ x_cur,
    const __nv_bfloat16* __restrict__ proj_out,   // [S, H] = proj(loop_input)
    const __nv_bfloat16* __restrict__ base_alpha, // [H] (raw before softplus)
    __nv_bfloat16* __restrict__ dState,           // [S, H] (accumulated!)
    __nv_bfloat16* __restrict__ dXcur,            // [S, H]
    __nv_bfloat16* __restrict__ dProjOut,         // [S, H]
    int S, int H)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t N = (size_t)S * H;
    if (idx >= N) return;
    int col = (int)(idx % H);
    float d  = __bfloat162float(dOut[idx]);
    float st = __bfloat162float(state[idx]);
    float xc = __bfloat162float(x_cur[idx]);
    float po = __bfloat162float(proj_out[idx]);
    float ba = __bfloat162float(base_alpha[col]);
    float sp = (ba > 20.0f) ? ba : log1pf(expf(ba));
    float sig = tb_sigmoid(po);
    float beta = sig * sp;

    dState[idx]   = __float2bfloat16(__bfloat162float(dState[idx]) + d * (1.0f - beta));
    dXcur[idx]    = __float2bfloat16(d * beta);
    dProjOut[idx] = __float2bfloat16(d * (xc - st) * sp * sig * (1.0f - sig));
}

extern "C" int breadgin_state_upd_bwd_bf16(
    const void* dOut, const void* state, const void* x_cur,
    const void* proj_out, const void* base_alpha,
    void* dState, void* dXcur, void* dProjOut, int S, int H)
{
    if (S <= 0 || H <= 0) return 0;
    size_t N = (size_t)S * H;
    tb_state_upd_bwd_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(dOut),
        reinterpret_cast<const __nv_bfloat16*>(state),
        reinterpret_cast<const __nv_bfloat16*>(x_cur),
        reinterpret_cast<const __nv_bfloat16*>(proj_out),
        reinterpret_cast<const __nv_bfloat16*>(base_alpha),
        reinterpret_cast<__nv_bfloat16*>(dState),
        reinterpret_cast<__nv_bfloat16*>(dXcur),
        reinterpret_cast<__nv_bfloat16*>(dProjOut), S, H);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 9. Fused FP32 AdamW Optimizer Step + Global Grad-Clip Scale
// ============================================================================
__global__ void tb_adamw_step_f32_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    size_t N, float lr, float beta1, float beta2, float eps,
    float wd, float grad_scale, float inv_bc1, float inv_bc2)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float p = param[idx];
    float g = grad[idx] * grad_scale;
    float m_new = beta1 * m[idx] + (1.0f - beta1) * g;
    float v_new = beta2 * v[idx] + (1.0f - beta2) * g * g;
    m[idx] = m_new;
    v[idx] = v_new;
    float m_hat = m_new * inv_bc1;
    float v_hat = v_new * inv_bc2;
    p = p * (1.0f - lr * wd) - lr * (m_hat / (sqrtf(v_hat) + eps));
    param[idx] = p;
}

extern "C" int breadgin_adamw_step_f32(
    float* param, const float* grad, float* m, float* v,
    size_t N, float lr, float beta1, float beta2, float eps,
    float wd, float grad_scale, int step)
{
    if (N == 0) return 0;
    float inv_bc1 = 1.0f / (1.0f - powf(beta1, (float)step));
    float inv_bc2 = 1.0f / (1.0f - powf(beta2, (float)step));
    tb_adamw_step_f32_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        param, grad, m, v, N, lr, beta1, beta2, eps, wd, grad_scale, inv_bc1, inv_bc2);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// Elementwise add scaled BF16: dst[i] += alpha * src[i] (for residual grad accumulation & LoRA)
__global__ void tb_add_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t N, float alpha)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + alpha * __bfloat162float(src[idx]));
    }
}

extern "C" int breadgin_axpy_bf16(void* dst, const void* src, size_t N, float alpha) {
    if (N == 0) return 0;
    tb_add_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        reinterpret_cast<__nv_bfloat16*>(dst),
        reinterpret_cast<const __nv_bfloat16*>(src), N, alpha);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 10. Row-Major cuBLAS GEMM Helpers for Training Backward & LoRA Gradients
// ============================================================================
#include <cublas_v2.h>

// Row-major C[M, N] = alpha * A[M, K] @ B[K, N] + beta * C[M, N] (all BF16, FP32 compute)
extern "C" int breadgin_gemm_bf16_nn(
    void* cublas_handle, const void* A, const void* B, void* C,
    int M, int N, int K, float alpha, float beta)
{
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cublas_handle);
    // Row-major C = A @ B  <=>  Col-major C^T[N, M] = B^T[N, K] @ A^T[K, M]
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, N,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

// Row-major C_f32[M, N] = alpha * A_bf16^T[M, K] @ B_bf16[K, N] + beta * C_f32[M, N]
// (A is stored [K, M] row-major, B is stored [K, N] row-major -> dB = dY^T @ H, dA = dH^T @ X!)
extern "C" int breadgin_gemm_bf16_tn_f32(
    void* cublas_handle, const void* A, const void* B, float* C,
    int M, int N, int K, float alpha, float beta)
{
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cublas_handle);
    // Row-major C[M, N] = A^T[M, K] @ B[K, N]
    // Col-major C^T[N, M] = B^T[N, K] @ A[K, M]  (B stored [K,N] => B^T is col-major N x K with OP_N;
    // A stored [K,M] => A^T is col-major M x K so A is OP_T with lda=M!)
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_N, CUBLAS_OP_T,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, N,
        A, CUDA_R_16BF, M,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

// Row-major C_bf16[M, N] = alpha * A_bf16[M, K] @ B_bf16^T[K, N] + beta * C_bf16[M, N]
extern "C" int breadgin_gemm_bf16_nt(
    void* cublas_handle, const void* A, const void* B, void* C,
    int M, int N, int K, float alpha, float beta)
{
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cublas_handle);
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

// Convert FP32 <-> BF16 buffer
__global__ void tb_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(src[i]);
}
extern "C" int breadgin_f32_to_bf16(const float* src, void* dst, size_t N) {
    if (N == 0) return 0;
    tb_f32_to_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        src, reinterpret_cast<__nv_bfloat16*>(dst), N);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// Exact FP32-accumulated BF16 LoRA merge on GPU:
//   W_live[out, in] = round_bf16(f32(W_base[out, in]) + scale * sum_{k=0..r-1} B[out, k] * A[k, in])
__global__ void tb_lora_merge_bf16_kernel(
    const __nv_bfloat16* __restrict__ W_base,
    const float* __restrict__ A_f32, // [r, in]
    const float* __restrict__ B_f32, // [out, r]
    __nv_bfloat16* __restrict__ W_live,
    int out_dim, int in_dim, int r, float scale)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t N = (size_t)out_dim * in_dim;
    if (idx >= N) return;
    int row = (int)(idx / in_dim);
    int col = (int)(idx - (size_t)row * in_dim);
    float acc = 0.0f;
    const float* b_row = B_f32 + (size_t)row * r;
    for (int k = 0; k < r; ++k) {
        acc = fmaf(b_row[k], A_f32[(size_t)k * in_dim + col], acc);
    }
    float wb = __bfloat162float(W_base[idx]);
    W_live[idx] = __float2bfloat16(fmaf(scale, acc, wb));
}

extern "C" int breadgin_lora_merge_bf16(
    const void* W_base, const float* A_f32, const float* B_f32, void* W_live,
    int out_dim, int in_dim, int r, float scale)
{
    if (out_dim <= 0 || in_dim <= 0) return 0;
    size_t N = (size_t)out_dim * in_dim;
    tb_lora_merge_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(W_base), A_f32, B_f32,
        reinterpret_cast<__nv_bfloat16*>(W_live), out_dim, in_dim, r, scale);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 11. Dory 2.0 Tensor Packing / Unpacking Backward Helpers
// ============================================================================
// Reverse of `dory2_split_gqa_qkv_append_bf16`: pack (dQ [S,q_dim], dK [S,kv_dim], dV [S,kv_dim]) -> dQKV [S, q_dim+2*kv_dim]
__global__ void tb_concat3_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ A, int dA,
    const __nv_bfloat16* __restrict__ B, int dB,
    const __nv_bfloat16* __restrict__ C, int dC,
    __nv_bfloat16* __restrict__ out, int S)
{
    int tot = dA + dB + dC;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t N = (size_t)S * tot;
    if (idx >= N) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (size_t)t * tot);
    if (c < dA) out[idx] = A[(size_t)t * dA + c];
    else if (c < dA + dB) out[idx] = B[(size_t)t * dB + (c - dA)];
    else out[idx] = C[(size_t)t * dC + (c - dA - dB)];
}

extern "C" int breadgin_concat3_rows_bf16(
    const void* A, int dA, const void* B, int dB, const void* C, int dC, void* out, int S)
{
    if (S <= 0) return 0;
    size_t N = (size_t)S * (dA + dB + dC);
    tb_concat3_rows_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(A), dA,
        reinterpret_cast<const __nv_bfloat16*>(B), dB,
        reinterpret_cast<const __nv_bfloat16*>(C), dC,
        reinterpret_cast<__nv_bfloat16*>(out), S);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// Reverse of `dory2_split_gdp_in_bf16`: pack (dZ, dConvIn, dB_raw, dA_raw) -> dFused
__global__ void tb_concat4_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ A, int dA,
    const __nv_bfloat16* __restrict__ B, int dB,
    const __nv_bfloat16* __restrict__ C, int dC,
    const __nv_bfloat16* __restrict__ D, int dD,
    __nv_bfloat16* __restrict__ out, int S)
{
    int tot = dA + dB + dC + dD;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t N = (size_t)S * tot;
    if (idx >= N) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (size_t)t * tot);
    if (c < dA) out[idx] = A[(size_t)t * dA + c];
    else if (c < dA + dB) out[idx] = B[(size_t)t * dB + (c - dA)];
    else if (c < dA + dB + dC) out[idx] = C[(size_t)t * dC + (c - dA - dB)];
    else out[idx] = D[(size_t)t * dD + (c - dA - dB - dC)];
}

extern "C" int breadgin_concat4_rows_bf16(
    const void* A, int dA, const void* B, int dB, const void* C, int dC, const void* D, int dD,
    void* out, int S)
{
    if (S <= 0) return 0;
    size_t N = (size_t)S * (dA + dB + dC + dD);
    tb_concat4_rows_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(A), dA,
        reinterpret_cast<const __nv_bfloat16*>(B), dB,
        reinterpret_cast<const __nv_bfloat16*>(C), dC,
        reinterpret_cast<const __nv_bfloat16*>(D), dD,
        reinterpret_cast<__nv_bfloat16*>(out), S);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// Dory 2.0 GDP conv_out unpack (NO L2-norm, ready for `breadgin_gdp_wy_fwd_bf16` which normalizes!)
//   conv_out [S, m*hv*dv + m*hk*dk + hk*dk] ->
//     v [S, hv, m, dv], k_rep [S, hv, m, dk], q_rep [S, hv, dk]
__global__ void tb_dory2_gdp_unpack_rep_bf16_kernel(
    const __nv_bfloat16* __restrict__ conv_out,
    __nv_bfloat16* __restrict__ v_out, // [S, hv, m, dv]
    __nv_bfloat16* __restrict__ k_out, // [S, hv, m, dk]
    __nv_bfloat16* __restrict__ q_out, // [S, hv, dk]
    int S, int m, int hv, int dv, int hk, int dk)
{
    int m_vd = m * hv * dv;
    int m_kd = m * hk * dk;
    int conv_dim = m_vd + m_kd + hk * dk;
    int ratio = hv / hk;
    size_t tot_v = (size_t)S * hv * m * dv;
    size_t tot_k = (size_t)S * hv * m * dk;
    size_t tot_q = (size_t)S * hv * dk;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < tot_v) {
        int d = (int)(idx % dv); size_t r = idx / dv;
        int u = (int)(r % m);    r /= m;
        int h = (int)(r % hv);   int t = (int)(r / hv);
        // conv_out V layout: [S, m, hv, dv]
        size_t src = (size_t)t * conv_dim + ((size_t)u * hv + h) * dv + d;
        v_out[idx] = conv_out[src];
    } else if (idx < tot_v + tot_k) {
        size_t j = idx - tot_v;
        int d = (int)(j % dk); size_t r = j / dk;
        int u = (int)(r % m);  r /= m;
        int h = (int)(r % hv); int t = (int)(r / hv);
        int kh = h / ratio;
        size_t src = (size_t)t * conv_dim + m_vd + ((size_t)u * hk + kh) * dk + d;
        k_out[j] = conv_out[src];
    } else if (idx < tot_v + tot_k + tot_q) {
        size_t j = idx - tot_v - tot_k;
        int d = (int)(j % dk); size_t r = j / dk;
        int h = (int)(r % hv); int t = (int)(r / hv);
        int kh = h / ratio;
        size_t src = (size_t)t * conv_dim + m_vd + m_kd + (size_t)kh * dk + d;
        q_out[j] = conv_out[src];
    }
}

extern "C" int breadgin_dory2_gdp_unpack_rep_bf16(
    const void* conv_out, void* v_out, void* k_out, void* q_out,
    int S, int m, int hv, int dv, int hk, int dk)
{
    if (S <= 0) return 0;
    size_t N = (size_t)S * hv * (m * dv + m * dk + dk);
    tb_dory2_gdp_unpack_rep_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(conv_out),
        reinterpret_cast<__nv_bfloat16*>(v_out),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        S, m, hv, dv, hk, dk);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// Reverse of `breadgin_dory2_gdp_unpack_rep_bf16`:
//   sum dK & dQ over repeat-interleave groups (`ratio = hv / hk`) and pack into `dConvOut [S, conv_dim]`!
__global__ void tb_dory2_gdp_pack_rep_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ dV, // [S, hv, m, dv]
    const __nv_bfloat16* __restrict__ dK, // [S, hv, m, dk]
    const __nv_bfloat16* __restrict__ dQ, // [S, hv, dk]
    __nv_bfloat16* __restrict__ dConvOut, // [S, conv_dim]
    int S, int m, int hv, int dv, int hk, int dk)
{
    int m_vd = m * hv * dv;
    int m_kd = m * hk * dk;
    int conv_dim = m_vd + m_kd + hk * dk;
    int ratio = hv / hk;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t N = (size_t)S * conv_dim;
    if (idx >= N) return;
    int t = (int)(idx / conv_dim);
    int c = (int)(idx - (size_t)t * conv_dim);

    if (c < m_vd) {
        // [u, h, d] -> dV[t, h, u, d]
        int d = c % dv; int r = c / dv;
        int h = r % hv; int u = r / hv;
        dConvOut[idx] = dV[(((size_t)t * hv + h) * m + u) * dv + d];
    } else if (c < m_vd + m_kd) {
        int c2 = c - m_vd;
        int d = c2 % dk; int r = c2 / dk;
        int kh = r % hk; int u = r / hk;
        float acc = 0.0f;
        int h0 = kh * ratio;
        for (int g = 0; g < ratio; ++g) {
            acc += __bfloat162float(dK[(((size_t)t * hv + (h0 + g)) * m + u) * dk + d]);
        }
        dConvOut[idx] = __float2bfloat16(acc);
    } else {
        int c2 = c - m_vd - m_kd;
        int d = c2 % dk;
        int kh = c2 / dk;
        float acc = 0.0f;
        int h0 = kh * ratio;
        for (int g = 0; g < ratio; ++g) {
            acc += __bfloat162float(dQ[((size_t)t * hv + (h0 + g)) * dk + d]);
        }
        dConvOut[idx] = __float2bfloat16(acc);
    }
}

extern "C" int breadgin_dory2_gdp_pack_rep_bwd_bf16(
    const void* dV, const void* dK, const void* dQ, void* dConvOut,
    int S, int m, int hv, int dv, int hk, int dk)
{
    if (S <= 0) return 0;
    int conv_dim = m * hv * dv + m * hk * dk + hk * dk;
    size_t N = (size_t)S * conv_dim;
    tb_dory2_gdp_pack_rep_bwd_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(dV),
        reinterpret_cast<const __nv_bfloat16*>(dK),
        reinterpret_cast<const __nv_bfloat16*>(dQ),
        reinterpret_cast<__nv_bfloat16*>(dConvOut),
        S, m, hv, dv, hk, dk);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// Elementwise row-broadcast scale: dst[t, c] = src[t, c] * vec[c]
__global__ void tb_mul_row_vec_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ dst,
    int S, int D)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t N = (size_t)S * D;
    if (idx < N) {
        int col = (int)(idx % D);
        dst[idx] = __float2bfloat16(__bfloat162float(src[idx]) * __bfloat162float(vec[col]));
    }
}

extern "C" int breadgin_mul_row_vec_bf16(const void* src, const void* vec, void* dst, int S, int D) {
    if (S <= 0 || D <= 0) return 0;
    size_t N = (size_t)S * D;
    tb_mul_row_vec_bf16_kernel<<<(int)((N + 255) / 256), 256, 0, tb_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<const __nv_bfloat16*>(vec),
        reinterpret_cast<__nv_bfloat16*>(dst), S, D);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

// Compute sum of squares of FP32 array on GPU (for exact global gradient norm clipping)
__global__ void tb_sum_sq_f32_kernel(const float* __restrict__ x, float* __restrict__ out_sum, size_t N) {
    __shared__ float s_red[32];
    float acc = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < N; i += (size_t)gridDim.x * blockDim.x) {
        float v = x[i];
        acc = fmaf(v, v, acc);
    }
    float bsum = tb_block_sum(acc, s_red);
    if (threadIdx.x == 0) atomicAdd(out_sum, bsum);
}

extern "C" int breadgin_sum_sq_f32(const float* x, float* out_sum_scalar, size_t N) {
    if (N == 0) return 0;
    int blocks = (int)((N + 255) / 256);
    if (blocks > 256) blocks = 256;
    tb_sum_sq_f32_kernel<<<blocks, 256, 0, tb_stream()>>>(x, out_sum_scalar, N);
    TB_CHECK_RET(cudaGetLastError());
    return 0;
}

