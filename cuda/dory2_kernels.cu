// Native SM 8.0 CUDA Kernels for NVIDIA Nemotron-Labs Dory 2.0-4B (`dory2`).
// Pure dense BF16 looped hybrid:
//   - 3-Householder Gated DeltaProduct (GDP): hk=8 -> hv=96 (12:1), d_k=64, d_v=32
//   - Dense GQA NoPE Attention: 24 Q / 8 KV, head_dim=128 (WMMA FlashAttention prefill + Split-K decode)
//   - Dense ReLU^2 MLP + fused loop conditioning / seam / state_update kernels
//
// All kernels stay <= 40 KiB SMEM/block and use portable BF16 WMMA (`nvcuda::wmma`).

#include "breadgin_kernels.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdint.h>

using namespace nvcuda;

#define D2_CHECK_RET(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "Dory2 CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return (int)_e; \
    } \
} while (0)

static inline cudaStream_t d2_stream() {
    return reinterpret_cast<cudaStream_t>(breadgin_get_stream());
}

static __device__ __forceinline__ float d2_warp_sum_all(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float d2_warp_max_all(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

static __device__ __forceinline__ float d2_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float d2_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

// ============================================================================
// 1. Embedding Lookup & Elementwise / Loop Conditioning / Seam / StateUpdate
// ============================================================================

__global__ void d2_embed_lookup_kernel(
    const __nv_bfloat16* __restrict__ embed_w, // [V, D]
    const int32_t* __restrict__ token_ids,     // [S]
    __nv_bfloat16* __restrict__ out,           // [S, D]
    int S, int D)
{
    int t = blockIdx.y;
    if (t >= S) return;
    int tid = token_ids[t];
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < D) {
        out[(size_t)t * D + c] = __ldg(embed_w + (size_t)tid * D + c);
    }
}

extern "C" int dory2_embed_lookup_bf16(
    const void* embed_w_bf16, const int32_t* d_token_ids, void* out_bf16, int S, int D)
{
    if (S <= 0 || D <= 0) return 0;
    dim3 g((D + 255) / 256, S);
    d2_embed_lookup_kernel<<<g, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(embed_w_bf16),
        d_token_ids,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, D);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void d2_relu2_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int n_elems)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        float v = __bfloat162float(__ldg(x + idx));
        float r = (v > 0.0f) ? v : 0.0f;
        out[idx] = __float2bfloat16(r * r);
    }
}

extern "C" int dory2_relu2_bf16(const void* x_bf16, void* out_bf16, int n_elems) {
    if (n_elems <= 0) return 0;
    d2_relu2_kernel<<<(n_elems + 255) / 256, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), n_elems);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void d2_add_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int n_elems)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        out[idx] = __float2bfloat16(__bfloat162float(__ldg(a + idx)) + __bfloat162float(__ldg(b + idx)));
    }
}

extern "C" int dory2_add_bf16(const void* a_bf16, const void* b_bf16, void* out_bf16, int n_elems) {
    if (n_elems <= 0) return 0;
    d2_add_kernel<<<(n_elems + 255) / 256, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(a_bf16),
        reinterpret_cast<const __nv_bfloat16*>(b_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), n_elems);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void d2_vec_mul_row_kernel(
    const __nv_bfloat16* __restrict__ x,   // [S, R]
    const __nv_bfloat16* __restrict__ vec, // [R]
    __nv_bfloat16* __restrict__ out,       // [S, R]
    int S, int R)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * R;
    if (idx < total) {
        int r = idx % R;
        out[idx] = __float2bfloat16(__bfloat162float(__ldg(x + idx)) * __bfloat162float(__ldg(vec + r)));
    }
}

extern "C" int dory2_vec_mul_row_bf16(
    const void* x_bf16, const void* vec_bf16, void* out_bf16, int S, int R)
{
    int total = S * R;
    if (total <= 0) return 0;
    d2_vec_mul_row_kernel<<<(total + 255) / 256, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(vec_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, R);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

// Fused RMSNorm + optional FiLM (scale * norm + shift) + optional input_mix * h_in
// Used for both pre-layer conditioning (h_in == NULL, input_mix == NULL) and loop seam entry!
__global__ void d2_rmsnorm_film_mix_kernel(
    const __nv_bfloat16* __restrict__ x,          // [S, D]
    const __nv_bfloat16* __restrict__ norm_w,     // [D]
    const __nv_bfloat16* __restrict__ scale,      // [D] or NULL
    const __nv_bfloat16* __restrict__ shift,      // [D] or NULL
    const __nv_bfloat16* __restrict__ h_in,       // [S, D] or NULL
    const __nv_bfloat16* __restrict__ input_mix,  // [D] or NULL
    __nv_bfloat16* __restrict__ out,              // [S, D]
    int S, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= S) return;
    int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)t * D;
    __nv_bfloat16* orow = out + (size_t)t * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __bfloat162float(__ldg(xr + i));
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = d2_warp_sum_all(sum_sq);
    __shared__ float s_warp[8];
    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) tot += s_warp[w];
        s_warp[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];

    const __nv_bfloat16* hr = (h_in != nullptr) ? (h_in + (size_t)t * D) : nullptr;
    for (int i = tid; i < D; i += blockDim.x) {
        float y = __bfloat162float(__ldg(xr + i)) * inv_rms * __bfloat162float(__ldg(norm_w + i));
        if (scale != nullptr) {
            y = fmaf(y, __bfloat162float(__ldg(scale + i)), __bfloat162float(__ldg(shift + i)));
        }
        if (hr != nullptr && input_mix != nullptr) {
            y = fmaf(__bfloat162float(__ldg(hr + i)), __bfloat162float(__ldg(input_mix + i)), y);
        }
        orow[i] = __float2bfloat16(y);
    }
}

extern "C" int dory2_rmsnorm_film_bf16(
    const void* x_bf16, const void* norm_w_bf16,
    const void* scale_bf16, const void* shift_bf16,
    void* out_bf16, int S, int D, float eps)
{
    if (S <= 0 || D <= 0) return 0;
    d2_rmsnorm_film_mix_kernel<<<S, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
        reinterpret_cast<const __nv_bfloat16*>(scale_bf16),
        reinterpret_cast<const __nv_bfloat16*>(shift_bf16),
        nullptr, nullptr,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, D, eps);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int dory2_seam_entry_bf16(
    const void* loop_input_bf16, const void* h_in_bf16, const void* entry_norm_bf16,
    const void* entry_scale_bf16, const void* entry_shift_bf16, const void* input_mix_bf16,
    void* out_bf16, int S, int D, float eps)
{
    if (S <= 0 || D <= 0) return 0;
    d2_rmsnorm_film_mix_kernel<<<S, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(loop_input_bf16),
        reinterpret_cast<const __nv_bfloat16*>(entry_norm_bf16),
        reinterpret_cast<const __nv_bfloat16*>(entry_scale_bf16),
        reinterpret_cast<const __nv_bfloat16*>(entry_shift_bf16),
        reinterpret_cast<const __nv_bfloat16*>(h_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(input_mix_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, D, eps);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void d2_residual_gate_add_kernel(
    const __nv_bfloat16* __restrict__ residual, // [S, D]
    const __nv_bfloat16* __restrict__ branch,   // [S, D]
    const __nv_bfloat16* __restrict__ gate,     // [D] or NULL
    __nv_bfloat16* __restrict__ out,            // [S, D]
    int S, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * D;
    if (idx < total) {
        float r = __bfloat162float(__ldg(residual + idx));
        float b = __bfloat162float(__ldg(branch + idx));
        if (gate != nullptr) {
            float g = __bfloat162float(__ldg(gate + (idx % D)));
            out[idx] = __float2bfloat16(fmaf(b, g, r));
        } else {
            out[idx] = __float2bfloat16(r + b);
        }
    }
}

extern "C" int dory2_residual_gate_add_bf16(
    const void* residual_bf16, const void* branch_bf16, const void* gate_bf16,
    void* out_bf16, int S, int D)
{
    int total = S * D;
    if (total <= 0) return 0;
    d2_residual_gate_add_kernel<<<(total + 255) / 256, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
        reinterpret_cast<const __nv_bfloat16*>(branch_bf16),
        reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, D);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void d2_state_update_exit_kernel(
    const __nv_bfloat16* __restrict__ state,          // [S, D]
    const __nv_bfloat16* __restrict__ x_cur,          // [S, D]
    const __nv_bfloat16* __restrict__ proj_logits,    // [S, D] (W @ loop_input)
    const __nv_bfloat16* __restrict__ proj_bias,      // [D]
    const float* __restrict__ alpha_softplus,         // [D] FP32
    const __nv_bfloat16* __restrict__ exit_gate,      // [D]
    __nv_bfloat16* __restrict__ out_state,            // [S, D]
    int S, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * D;
    if (idx < total) {
        int d = idx % D;
        float s = __bfloat162float(__ldg(state + idx));
        float x = __bfloat162float(__ldg(x_cur + idx));
        float l = __bfloat162float(__ldg(proj_logits + idx)) + __bfloat162float(__ldg(proj_bias + d));
        float beta = d2_sigmoid(l) * __ldg(alpha_softplus + d);
        float s_up = fmaf(beta, x - s, s);
        float eg = __bfloat162float(__ldg(exit_gate + d));
        out_state[idx] = __float2bfloat16(fmaf(eg, s_up - s, s));
    }
}

extern "C" int dory2_state_update_exit_bf16(
    const void* state_bf16, const void* x_cur_bf16,
    const void* proj_logits_bf16, const void* proj_bias_bf16,
    const float* alpha_softplus_f32, const void* exit_gate_bf16,
    void* out_state_bf16, int S, int D)
{
    int total = S * D;
    if (total <= 0) return 0;
    d2_state_update_exit_kernel<<<(total + 255) / 256, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(state_bf16),
        reinterpret_cast<const __nv_bfloat16*>(x_cur_bf16),
        reinterpret_cast<const __nv_bfloat16*>(proj_logits_bf16),
        reinterpret_cast<const __nv_bfloat16*>(proj_bias_bf16),
        alpha_softplus_f32,
        reinterpret_cast<const __nv_bfloat16*>(exit_gate_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_state_bf16), S, D);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 2. GDP Split, Gates, L2-Norm Split, Register Decode, and WMMA Chunked-WY Prefill
// ============================================================================

__global__ void d2_split_gdp_in_kernel(
    const __nv_bfloat16* __restrict__ fused, // [S, vd + conv_dim + m_hv + hv]
    __nv_bfloat16* __restrict__ z_out,       // [S, vd]
    __nv_bfloat16* __restrict__ conv_in,     // [S, conv_dim]
    __nv_bfloat16* __restrict__ b_raw,       // [S, m_hv]
    __nv_bfloat16* __restrict__ a_raw,       // [S, hv]
    int S, int vd, int conv_dim, int m_hv, int hv)
{
    int stride = vd + conv_dim + m_hv + hv;
    int t = blockIdx.y;
    if (t >= S) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= stride) return;
    __nv_bfloat16 val = __ldg(fused + (size_t)t * stride + c);
    if (c < vd) {
        z_out[(size_t)t * vd + c] = val;
    } else if (c < vd + conv_dim) {
        conv_in[(size_t)t * conv_dim + (c - vd)] = val;
    } else if (c < vd + conv_dim + m_hv) {
        b_raw[(size_t)t * m_hv + (c - vd - conv_dim)] = val;
    } else {
        a_raw[(size_t)t * hv + (c - vd - conv_dim - m_hv)] = val;
    }
}

extern "C" int dory2_split_gdp_in_bf16(
    const void* fused_bf16, void* z_out_bf16, void* conv_in_bf16,
    void* b_raw_bf16, void* a_raw_bf16,
    int S, int vd, int conv_dim, int m_hv, int hv)
{
    int stride = vd + conv_dim + m_hv + hv;
    if (S <= 0 || stride <= 0) return 0;
    dim3 g((stride + 255) / 256, S);
    d2_split_gdp_in_kernel<<<g, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(fused_bf16),
        reinterpret_cast<__nv_bfloat16*>(z_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(conv_in_bf16),
        reinterpret_cast<__nv_bfloat16*>(b_raw_bf16),
        reinterpret_cast<__nv_bfloat16*>(a_raw_bf16),
        S, vd, conv_dim, m_hv, hv);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void d2_gdp_gates_kernel(
    const __nv_bfloat16* __restrict__ a_raw, // [S, hv]
    const __nv_bfloat16* __restrict__ b_raw, // [S, m*hv]
    const float* __restrict__ neg_exp_a,     // [hv]
    const float* __restrict__ dt_bias,       // [hv]
    float* __restrict__ g_out,               // [S, hv]
    float* __restrict__ beta_out,            // [S, m*hv]
    int S, int hv, int num_hh)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_g = S * hv;
    if (idx < total_g) {
        int h = idx % hv;
        float a = __bfloat162float(__ldg(a_raw + idx)) + __ldg(dt_bias + h);
        g_out[idx] = __ldg(neg_exp_a + h) * d2_softplus(a);
    }
    int total_b = S * hv * num_hh;
    for (int bi = idx; bi < total_b; bi += gridDim.x * blockDim.x) {
        beta_out[bi] = d2_sigmoid(__bfloat162float(__ldg(b_raw + bi)));
    }
}

extern "C" int dory2_gdp_gates_f32(
    const void* a_raw_bf16, const void* b_raw_bf16,
    const float* neg_exp_a_f32, const float* dt_bias_f32,
    float* g_out_f32, float* beta_out_f32,
    int S, int hv, int num_hh)
{
    int total_b = S * hv * num_hh;
    if (total_b <= 0) return 0;
    int blocks = (total_b + 255) / 256;
    d2_gdp_gates_kernel<<<blocks, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(a_raw_bf16),
        reinterpret_cast<const __nv_bfloat16*>(b_raw_bf16),
        neg_exp_a_f32, dt_bias_f32, g_out_f32, beta_out_f32, S, hv, num_hh);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

// Split conv_out [S, m*vd + m*kd + kd] -> v [S, m*vd], L2-normed k [S, m*hk, sk], L2-normed*scale q [S, hk, sk]
__global__ void d2_gdp_conv_split_v_kernel(
    const __nv_bfloat16* __restrict__ conv_out,
    __nv_bfloat16* __restrict__ v_out,
    int S, int conv_dim, int m_vd)
{
    int t = blockIdx.y;
    if (t >= S) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < m_vd) {
        v_out[(size_t)t * m_vd + c] = __ldg(conv_out + (size_t)t * conv_dim + c);
    }
}

// Each warp (32 lanes) normalizes one key or query head of dim sk=64 (2 elems/lane)
__global__ void d2_gdp_conv_l2norm_kq_kernel(
    const __nv_bfloat16* __restrict__ conv_out, // [S, conv_dim]
    __nv_bfloat16* __restrict__ k_hat,          // [S, m*hk, 64]
    __nv_bfloat16* __restrict__ q_hat,          // [S, hk, 64]
    int S, int conv_dim, int m_vd, int m_hk, int hk, float q_scale)
{
    int total_heads_per_tok = m_hk + hk;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = S * total_heads_per_tok;
    if (warp_global >= total_warps) return;

    int t = warp_global / total_heads_per_tok;
    int h_local = warp_global % total_heads_per_tok;

    const __nv_bfloat16* src = conv_out + (size_t)t * conv_dim + m_vd + (size_t)h_local * 64;
    float x0 = __bfloat162float(__ldg(src + lane));
    float x1 = __bfloat162float(__ldg(src + lane + 32));
    float ss = d2_warp_sum_all(x0 * x0 + x1 * x1);
    float inv = rsqrtf(ss + 1e-6f);
    if (h_local >= m_hk) {
        inv *= q_scale;
        int qh = h_local - m_hk;
        __nv_bfloat16* dst = q_hat + ((size_t)t * hk + qh) * 64;
        dst[lane] = __float2bfloat16(x0 * inv);
        dst[lane + 32] = __float2bfloat16(x1 * inv);
    } else {
        __nv_bfloat16* dst = k_hat + ((size_t)t * m_hk + h_local) * 64;
        dst[lane] = __float2bfloat16(x0 * inv);
        dst[lane + 32] = __float2bfloat16(x1 * inv);
    }
}

extern "C" int dory2_gdp_conv_split_l2norm_bf16(
    const void* conv_out_bf16, void* v_out_bf16, void* k_hat_bf16, void* q_hat_bf16,
    int S, int m, int hv, int dv, int hk, int dk)
{
    if (S <= 0) return 0;
    if (dk != 64) {
        fprintf(stderr, "dory2_gdp_conv_split_l2norm_bf16: expected dk=64, got %d\n", dk);
        return -1;
    }
    int vd = hv * dv;
    int kd = hk * dk;
    int m_vd = m * vd;
    int conv_dim = m_vd + (m + 1) * kd;

    dim3 gv((m_vd + 255) / 256, S);
    d2_gdp_conv_split_v_kernel<<<gv, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(conv_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(v_out_bf16),
        S, conv_dim, m_vd);
    D2_CHECK_RET(cudaGetLastError());

    int m_hk = m * hk;
    int total_warps = S * (m_hk + hk);
    int blocks = (total_warps * 32 + 255) / 256;
    float q_scale = 1.0f / sqrtf((float)dk);
    d2_gdp_conv_l2norm_kq_kernel<<<blocks, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(conv_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_hat_bf16),
        reinterpret_cast<__nv_bfloat16*>(q_hat_bf16),
        S, conv_dim, m_vd, m_hk, hk, q_scale);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

// Register-resident 3-Householder GDP recurrence for dk=64, dv=32, grouped hk -> hv.
// 1 block per value head (96 blocks on 98 SMs!), 4 warps = 128 threads, 0 bytes SMEM, 0 __syncthreads()!
// Each warp owns 8 rows of dv=32; each lane owns 2 cols (lane, lane+32) of dk=64 -> 16 FP32 regs/thread.
__global__ void d2_gdp_recurrent_dk64_dv32_kernel(
    const __nv_bfloat16* __restrict__ q_hat, // [S, hk, 64] (L2-normed * 1/sqrt(64))
    const __nv_bfloat16* __restrict__ k_hat, // [S, m, hk, 64] (L2-normed)
    const __nv_bfloat16* __restrict__ v,     // [S, m, hv, 32]
    const float* __restrict__ g_f32,         // [S, hv]
    const float* __restrict__ beta_f32,      // [S, m, hv]
    float* __restrict__ state_f32,           // [hv, 32, 64]
    __nv_bfloat16* __restrict__ out_bf16,    // [S, hv, 32]
    int S, int hv, int hk, int num_hh)
{
    int vh = blockIdx.x;
    if (vh >= hv) return;
    int kh = vh / (hv / hk);
    int warp = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31; // 0..31
    int row0 = warp * 8;

    float* st_head = state_f32 + (size_t)vh * 32 * 64;
    float s0[8], s1[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float* row = st_head + (size_t)(row0 + r) * 64;
        s0[r] = row[lane];
        s1[r] = row[lane + 32];
    }

    for (int t = 0; t < S; ++t) {
        float decay = expf(__ldg(g_f32 + (size_t)t * hv + vh));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s0[r] *= decay;
            s1[r] *= decay;
        }

        for (int u = 0; u < num_hh; ++u) {
            const __nv_bfloat16* kptr = k_hat + (((size_t)t * num_hh + u) * hk + kh) * 64;
            float k0 = __bfloat162float(__ldg(kptr + lane));
            float k1 = __bfloat162float(__ldg(kptr + lane + 32));
            float beta = __ldg(beta_f32 + ((size_t)t * num_hh + u) * hv + vh);
            const __nv_bfloat16* vptr = v + (((size_t)t * num_hh + u) * hv + vh) * 32 + row0;

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float dot = d2_warp_sum_all(fmaf(s0[r], k0, s1[r] * k1));
                float vr = __bfloat162float(__ldg(vptr + r));
                float delta = beta * (vr - dot);
                s0[r] = fmaf(delta, k0, s0[r]);
                s1[r] = fmaf(delta, k1, s1[r]);
            }
        }

        const __nv_bfloat16* qptr = q_hat + ((size_t)t * hk + kh) * 64;
        float q0 = __bfloat162float(__ldg(qptr + lane));
        float q1 = __bfloat162float(__ldg(qptr + lane + 32));
        __nv_bfloat16* optr = out_bf16 + ((size_t)t * hv + vh) * 32 + row0;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float o_r = d2_warp_sum_all(fmaf(s0[r], q0, s1[r] * q1));
            if (lane == 0) {
                optr[r] = __float2bfloat16(o_r);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float* row = st_head + (size_t)(row0 + r) * 64;
        row[lane] = s0[r];
        row[lane + 32] = s1[r];
    }
}

// Chunkwise Parallel WY Tensor-Core Prefill for Dory 2.0 (HH=3, C=16 tokens -> M=48 steps, dk=64, dv=32).
// Scratch layout per (head, chunk):
//   W[48,64] bf16 (6144 B) + U[48,32] bf16 (3072 B) + K_sc[48,64] bf16 (6144 B)
//   + Q_sc[16,64] bf16 (2048 B) + M_intra[16,48] bf16 (1536 B) + g_end f32 (16 B padded) = 18960 B
static constexpr size_t D2_WY_W_OFF    = 0;
static constexpr size_t D2_WY_U_OFF    = D2_WY_W_OFF    + 48 * 64 * 2; // 6144
static constexpr size_t D2_WY_KSC_OFF  = D2_WY_U_OFF    + 48 * 32 * 2; // 9216
static constexpr size_t D2_WY_QSC_OFF  = D2_WY_KSC_OFF  + 48 * 64 * 2; // 15360
static constexpr size_t D2_WY_M_OFF    = D2_WY_QSC_OFF  + 16 * 64 * 2; // 17408
static constexpr size_t D2_WY_GEND_OFF = D2_WY_M_OFF    + 16 * 48 * 2; // 18944
static constexpr size_t D2_WY_CHUNK_BYTES = 18960;

__global__ void d2_gdp_wy_prep_dk64_dv32_kernel(
    const __nv_bfloat16* __restrict__ q_hat, // [S, hk, 64]
    const __nv_bfloat16* __restrict__ k_hat, // [S, 3, hk, 64]
    const __nv_bfloat16* __restrict__ v,     // [S, 3, hv, 32]
    const float* __restrict__ g_f32,         // [S, hv]
    const float* __restrict__ beta_f32,      // [S, 3, hv]
    uint8_t* __restrict__ wy_scratch,        // [n_chunks, hv, D2_WY_CHUNK_BYTES]
    int hv, int hk, int n_chunks)
{
    int vh = blockIdx.x;
    int chunk = blockIdx.y;
    if (vh >= hv || chunk >= n_chunks) return;
    int kh = vh / (hv / hk);
    int tid = threadIdx.x; // 0..127
    int warp = tid >> 5;
    int t0 = chunk * 16;

    // SMEM (~27 KiB total)
    __shared__ __nv_bfloat16 s_K[48][64];     // 6 KiB
    __shared__ __nv_bfloat16 s_V[48][32];     // 3 KiB
    __shared__ __nv_bfloat16 s_Q[16][64];     // 2 KiB
    __shared__ float s_g_cum[48];             // 192 B
    __shared__ float s_beta[48];              // 192 B
    __shared__ float s_A[48][48];             // 9 KiB (holds A -> T=(I+A)^-1)
    __shared__ __nv_bfloat16 s_T_bf16[48][48];// 4.5 KiB
    __shared__ float s_C[48][64];             // reused? Wait: 48*64*4 = 12 KiB -> total ~37 KiB (< 48 KiB!)

    // 1. Load K[48,64], V[48,32], Q[16,64], beta[48], g_cum[48]
    for (int idx = tid; idx < 48 * 64; idx += 128) {
        int i = idx >> 6;
        int d = idx & 63;
        int dt = i / 3;
        int u = i % 3;
        s_K[i][d] = __ldg(k_hat + (((size_t)(t0 + dt) * 3 + u) * hk + kh) * 64 + d);
    }
    for (int idx = tid; idx < 48 * 32; idx += 128) {
        int i = idx >> 5;
        int d = idx & 31;
        int dt = i / 3;
        int u = i % 3;
        s_V[i][d] = __ldg(v + (((size_t)(t0 + dt) * 3 + u) * hv + vh) * 32 + d);
    }
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        int dt = idx >> 6;
        int d = idx & 63;
        s_Q[dt][d] = __ldg(q_hat + ((size_t)(t0 + dt) * hk + kh) * 64 + d);
    }
    if (tid < 48) {
        int dt = tid / 3;
        int u = tid % 3;
        s_beta[tid] = __ldg(beta_f32 + ((size_t)(t0 + dt) * 3 + u) * hv + vh);
    }
    if (tid == 0) {
        float acc = 0.0f;
        for (int dt = 0; dt < 16; ++dt) {
            acc += __ldg(g_f32 + (size_t)(t0 + dt) * hv + vh);
            s_g_cum[dt * 3 + 0] = acc;
            s_g_cum[dt * 3 + 1] = acc;
            s_g_cum[dt * 3 + 2] = acc;
        }
    }
    __syncthreads();

    uint8_t* dst = wy_scratch + ((size_t)chunk * hv + vh) * D2_WY_CHUNK_BYTES;
    __nv_bfloat16* out_W    = reinterpret_cast<__nv_bfloat16*>(dst + D2_WY_W_OFF);
    __nv_bfloat16* out_U    = reinterpret_cast<__nv_bfloat16*>(dst + D2_WY_U_OFF);
    __nv_bfloat16* out_Ksc  = reinterpret_cast<__nv_bfloat16*>(dst + D2_WY_KSC_OFF);
    __nv_bfloat16* out_Qsc  = reinterpret_cast<__nv_bfloat16*>(dst + D2_WY_QSC_OFF);
    __nv_bfloat16* out_M    = reinterpret_cast<__nv_bfloat16*>(dst + D2_WY_M_OFF);
    float* out_gend         = reinterpret_cast<float*>(dst + D2_WY_GEND_OFF);

    float g_last = s_g_cum[47];
    if (tid == 0) *out_gend = expf(g_last);

    // 2. Write Q_sc[16,64] and K_sc[48,64] directly to scratch
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        int dt = idx >> 6;
        int d = idx & 63;
        float sc = expf(s_g_cum[dt * 3 + 2]);
        out_Qsc[idx] = __float2bfloat16(__bfloat162float(s_Q[dt][d]) * sc);
    }
    for (int idx = tid; idx < 48 * 64; idx += 128) {
        int i = idx >> 6;
        int d = idx & 63;
        float sc = expf(g_last - s_g_cum[i]);
        out_Ksc[idx] = __float2bfloat16(__bfloat162float(s_K[i][d]) * sc);
    }

    // 3. Compute M_intra[16, 48] = (Q @ K^T) * causal_decay using WMMA (3 tiles of 16x16 across warps 0..2)
    if (warp < 3) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
        wmma::fill_fragment(c, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
            wmma::load_matrix_sync(a, &s_Q[0][kk], 64);
            wmma::load_matrix_sync(b, &s_K[warp * 16][kk], 64);
            wmma::mma_sync(c, a, b, c);
        }
        wmma::store_matrix_sync(&s_A[0][warp * 16], c, 48, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * 48; idx += 128) {
        int dt = idx / 48;
        int j = idx % 48;
        float val = 0.0f;
        if (j <= dt * 3 + 2) {
            val = s_A[dt][j] * expf(s_g_cum[dt * 3 + 2] - s_g_cum[j]);
        }
        out_M[idx] = __float2bfloat16(val);
    }
    __syncthreads();

    // 4. Compute K @ K^T [48, 48] into s_A using WMMA (9 tiles of 16x16 across 4 warps)
    for (int tile = warp; tile < 9; tile += 4) {
        int bm = (tile / 3) * 16;
        int bn = (tile % 3) * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
        wmma::fill_fragment(c, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
            wmma::load_matrix_sync(a, &s_K[bm][kk], 64);
            wmma::load_matrix_sync(b, &s_K[bn][kk], 64);
            wmma::mma_sync(c, a, b, c);
        }
        wmma::store_matrix_sync(&s_A[bm][bn], c, 48, wmma::mem_row_major);
    }
    __syncthreads();

    // Scale strictly lower part: A[i][j] = beta[i] * exp(g_cum[i] - g_cum[j]) * (k_i . k_j) for i > j, else 0
    for (int idx = tid; idx < 48 * 48; idx += 128) {
        int i = idx / 48;
        int j = idx % 48;
        if (i > j) {
            s_A[i][j] = s_A[i][j] * s_beta[i] * expf(s_g_cum[i] - s_g_cum[j]);
        } else {
            s_A[i][j] = 0.0f;
        }
    }
    __syncthreads();

    // 5. Invert unit lower triangular (I + A) in-place into s_A -> T[48, 48]
    // For row i = 1..47, T[i][j] = -A[i][j] - sum_{p=j+1..i-1} A[i][p] * T[p][j] for j < i, T[i][i] = 1
    if (tid < 48) {
        // Initialize diagonal of T; copy strict lower A into s_C temporarily so reads don't alias writes
        for (int j = 0; j < 48; ++j) {
            s_C[tid][j] = s_A[tid][j];
            s_A[tid][j] = (tid == j) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    for (int i = 1; i < 48; ++i) {
        // 48 threads (tid < i) compute column j = tid of row i in parallel!
        if (tid < i) {
            int j = tid;
            float acc = -s_C[i][j];
            for (int p = j + 1; p < i; ++p) {
                acc = fmaf(-s_C[i][p], s_A[p][j], acc);
            }
            s_A[i][j] = acc;
        }
        __syncthreads();
    }

    // Store T into s_T_bf16[48][48] and prepare scaled K_tilde = beta*exp(g_cum)*K in s_K, V_tilde = beta*V in s_V
    for (int idx = tid; idx < 48 * 48; idx += 128) {
        int i = idx / 48;
        int j = idx % 48;
        s_T_bf16[i][j] = __float2bfloat16(s_A[i][j]);
    }
    for (int idx = tid; idx < 48 * 64; idx += 128) {
        int i = idx >> 6;
        int d = idx & 63;
        float sc = s_beta[i] * expf(s_g_cum[i]);
        s_K[i][d] = __float2bfloat16(__bfloat162float(s_K[i][d]) * sc);
    }
    for (int idx = tid; idx < 48 * 32; idx += 128) {
        int i = idx >> 5;
        int d = idx & 31;
        s_V[i][d] = __float2bfloat16(__bfloat162float(s_V[i][d]) * s_beta[i]);
    }
    __syncthreads();

    // 6. W[48, 64] = T[48, 48] @ K_tilde[48, 64] via WMMA (12 tiles of 16x16 across 4 warps)
    for (int tile = warp; tile < 12; tile += 4) {
        int bm = (tile / 4) * 16;
        int bn = (tile % 4) * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
        wmma::fill_fragment(c, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < 48; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
            wmma::load_matrix_sync(a, &s_T_bf16[bm][kk], 48);
            wmma::load_matrix_sync(b, &s_K[kk][bn], 64);
            wmma::mma_sync(c, a, b, c);
        }
        wmma::store_matrix_sync(&s_C[bm][bn], c, 64, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < 48 * 64; idx += 128) {
        out_W[idx] = __float2bfloat16(s_C[idx >> 6][idx & 63]);
    }
    __syncthreads();

    // 7. U[48, 32] = T[48, 48] @ V_tilde[48, 32] via WMMA (6 tiles of 16x16 across 4 warps)
    for (int tile = warp; tile < 6; tile += 4) {
        int bm = (tile / 2) * 16;
        int bn = (tile % 2) * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
        wmma::fill_fragment(c, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < 48; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
            wmma::load_matrix_sync(a, &s_T_bf16[bm][kk], 48);
            wmma::load_matrix_sync(b, &s_V[kk][bn], 32);
            wmma::mma_sync(c, a, b, c);
        }
        wmma::store_matrix_sync(&s_C[bm][bn], c, 64, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < 48 * 32; idx += 128) {
        out_U[idx] = __float2bfloat16(s_C[idx >> 5][idx & 31]);
    }
}

// Single-block-per-head (96 blocks on 98 SMs!) WY chunk scan: holds entire S[32, 64] (8 KiB) in SMEM!
__global__ void d2_gdp_wy_scan_dk64_dv32_kernel(
    const uint8_t* __restrict__ wy_scratch, // [n_chunks, hv, D2_WY_CHUNK_BYTES]
    float* __restrict__ state_f32,          // [hv, 32, 64]
    __nv_bfloat16* __restrict__ out_bf16,   // [S, hv, 32]
    int hv, int n_chunks)
{
    int vh = blockIdx.x;
    if (vh >= hv) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;

    // SMEM (~34 KiB total)
    __shared__ float s_S_f32[32][64];        // 8 KiB
    __shared__ __nv_bfloat16 s_S_bf16[32][64]; // 4 KiB
    __shared__ __nv_bfloat16 s_WK[48][64];   // 6 KiB (reused for W then K_sc)
    __shared__ __nv_bfloat16 s_U[48][32];    // 3 KiB (holds U_corr)
    __shared__ __nv_bfloat16 s_Q[16][64];    // 2 KiB
    __shared__ __nv_bfloat16 s_M[16][48];    // 1.5 KiB
    __shared__ float s_C[48][64];            // 12 KiB temp accum

    float* st_head = state_f32 + (size_t)vh * 32 * 64;
    for (int idx = tid; idx < 32 * 64; idx += 128) {
        s_S_f32[idx >> 6][idx & 63] = st_head[idx];
    }
    __syncthreads();

    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const uint8_t* src = wy_scratch + ((size_t)chunk * hv + vh) * D2_WY_CHUNK_BYTES;
        const __nv_bfloat16* in_W   = reinterpret_cast<const __nv_bfloat16*>(src + D2_WY_W_OFF);
        const __nv_bfloat16* in_U   = reinterpret_cast<const __nv_bfloat16*>(src + D2_WY_U_OFF);
        const __nv_bfloat16* in_Ksc = reinterpret_cast<const __nv_bfloat16*>(src + D2_WY_KSC_OFF);
        const __nv_bfloat16* in_Qsc = reinterpret_cast<const __nv_bfloat16*>(src + D2_WY_QSC_OFF);
        const __nv_bfloat16* in_M   = reinterpret_cast<const __nv_bfloat16*>(src + D2_WY_M_OFF);
        float g_end = *reinterpret_cast<const float*>(src + D2_WY_GEND_OFF);

        for (int idx = tid; idx < 32 * 64; idx += 128) {
            s_S_bf16[idx >> 6][idx & 63] = __float2bfloat16(s_S_f32[idx >> 6][idx & 63]);
        }
        for (int idx = tid; idx < 48 * 64; idx += 128) {
            s_WK[idx >> 6][idx & 63] = __ldg(in_W + idx);
        }
        for (int idx = tid; idx < 16 * 64; idx += 128) {
            s_Q[idx >> 6][idx & 63] = __ldg(in_Qsc + idx);
        }
        for (int idx = tid; idx < 16 * 48; idx += 128) {
            s_M[idx / 48][idx % 48] = __ldg(in_M + idx);
        }
        __syncthreads();

        // 1. U_corr[48, 32] = U[48, 32] - W[48, 64] @ S^T[64, 32] (6 tiles of 16x16)
        for (int tile = warp; tile < 6; tile += 4) {
            int bm = (tile / 2) * 16;
            int bn = (tile % 2) * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                wmma::load_matrix_sync(a, &s_WK[bm][kk], 64);
                wmma::load_matrix_sync(b, &s_S_bf16[bn][kk], 64);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&s_C[bm][bn], acc, 64, wmma::mem_row_major);
        }
        __syncthreads();

        for (int idx = tid; idx < 48 * 32; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            float u_val = __bfloat162float(__ldg(in_U + idx)) - s_C[r][c];
            s_U[r][c] = __float2bfloat16(u_val);
        }
        __syncthreads();

        // 2. O[16, 32] = Q_sc[16, 64] @ S^T[64, 32] + M_intra[16, 48] @ U_corr[48, 32]
        // Warps 0..1 compute Q_sc @ S^T (2 tiles of 16x16), warps 2..3 compute M_intra @ U_corr (2 tiles of 16x16)!
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            if (warp < 2) {
                int bn = warp * 16;
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                    wmma::load_matrix_sync(a, &s_Q[0][kk], 64);
                    wmma::load_matrix_sync(b, &s_S_bf16[bn][kk], 64);
                    wmma::mma_sync(acc, a, b, acc);
                }
                wmma::store_matrix_sync(&s_C[0][bn], acc, 64, wmma::mem_row_major);
            } else {
                int bn = (warp - 2) * 16;
                #pragma unroll
                for (int kk = 0; kk < 48; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                    wmma::load_matrix_sync(a, &s_M[0][kk], 48);
                    wmma::load_matrix_sync(b, &s_U[kk][bn], 32);
                    wmma::mma_sync(acc, a, b, acc);
                }
                wmma::store_matrix_sync(&s_C[0][32 + bn], acc, 64, wmma::mem_row_major);
            }
        }
        __syncthreads();

        int t0 = chunk * 16;
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int dt = idx >> 5;
            int d = idx & 31;
            float o_val = s_C[dt][d] + s_C[dt][32 + d];
            out_bf16[((size_t)(t0 + dt) * hv + vh) * 32 + d] = __float2bfloat16(o_val);
        }
        __syncthreads();

        // 3. Load K_sc[48, 64] and update S[32, 64] = g_end * S + U_corr^T[32, 48] @ K_sc[48, 64] (8 tiles of 16x16)
        for (int idx = tid; idx < 48 * 64; idx += 128) {
            s_WK[idx >> 6][idx & 63] = __ldg(in_Ksc + idx);
        }
        __syncthreads();

        for (int tile = warp; tile < 8; tile += 4) {
            int bm = (tile / 4) * 16; // 0 or 16 (dv)
            int bn = (tile % 4) * 16; // 0, 16, 32, 48 (dk)
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 48; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, &s_U[kk][bm], 32);
                wmma::load_matrix_sync(b, &s_WK[kk][bn], 64);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&s_C[bm][bn], acc, 64, wmma::mem_row_major);
        }
        __syncthreads();

        for (int idx = tid; idx < 32 * 64; idx += 128) {
            int r = idx >> 6;
            int c = idx & 63;
            s_S_f32[r][c] = fmaf(g_end, s_S_f32[r][c], s_C[r][c]);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 32 * 64; idx += 128) {
        st_head[idx] = s_S_f32[idx >> 6][idx & 63];
    }
}

extern "C" int dory2_gdp_recurrent_dk64_dv32_bf16(
    const void* q_hat_bf16, const void* k_hat_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, void* out_bf16,
    int S, int hv, int hk, int num_hh)
{
    if (S <= 0 || hv <= 0) return 0;
    if (hk <= 0 || (hv % hk) != 0) {
        fprintf(stderr, "dory2_gdp_recurrent_dk64_dv32_bf16: invalid hv=%d hk=%d\n", hv, hk);
        return -1;
    }
    d2_gdp_recurrent_dk64_dv32_kernel<<<hv, 128, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_hat_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_hat_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, beta_f32, state_f32,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, hv, hk, num_hh);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int dory2_gdp_wy_prefill_dk64_dv32_bf16(
    const void* q_hat_bf16, const void* k_hat_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, void* wy_scratch, int wy_max_chunks, void* out_bf16,
    int S, int hv, int hk, int num_hh)
{
    if (S <= 0 || hv <= 0) return 0;
    if (hk <= 0 || (hv % hk) != 0) {
        fprintf(stderr, "dory2_gdp_wy_prefill_dk64_dv32_bf16: invalid hv=%d hk=%d\n", hv, hk);
        return -1;
    }
    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(q_hat_bf16);
    const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(k_hat_bf16);
    const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(v_bf16);
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out_bf16);

    int done = 0;
    if (num_hh == 3 && wy_scratch != nullptr && wy_max_chunks > 0 && S >= 16) {
        int total_chunks = S / 16;
        int c_off = 0;
        while (c_off < total_chunks) {
            int nc = total_chunks - c_off;
            if (nc > wy_max_chunks) nc = wy_max_chunks;
            int tok_off = c_off * 16;
            dim3 gp(hv, nc);
            d2_gdp_wy_prep_dk64_dv32_kernel<<<gp, 128, 0, d2_stream()>>>(
                qp + (size_t)tok_off * hk * 64,
                kp + (size_t)tok_off * 3 * hk * 64,
                vp + (size_t)tok_off * 3 * hv * 32,
                g_f32 + (size_t)tok_off * hv,
                beta_f32 + (size_t)tok_off * 3 * hv,
                reinterpret_cast<uint8_t*>(wy_scratch), hv, hk, nc);
            D2_CHECK_RET(cudaGetLastError());
            d2_gdp_wy_scan_dk64_dv32_kernel<<<hv, 128, 0, d2_stream()>>>(
                reinterpret_cast<const uint8_t*>(wy_scratch),
                state_f32,
                op + (size_t)tok_off * hv * 32, hv, nc);
            D2_CHECK_RET(cudaGetLastError());
            c_off += nc;
        }
        done = total_chunks * 16;
    }

    int rem = S - done;
    if (rem > 0) {
        d2_gdp_recurrent_dk64_dv32_kernel<<<hv, 128, 0, d2_stream()>>>(
            qp + (size_t)done * hk * 64,
            kp + (size_t)done * num_hh * hk * 64,
            vp + (size_t)done * num_hh * hv * 32,
            g_f32 + (size_t)done * hv,
            beta_f32 + (size_t)done * num_hh * hv,
            state_f32,
            op + (size_t)done * hv * 32, rem, hv, hk, num_hh);
        D2_CHECK_RET(cudaGetLastError());
    }
    return 0;
}

extern "C" size_t dory2_gdp_wy_chunk_bytes() {
    return D2_WY_CHUNK_BYTES;
}

// ============================================================================
// 3. Dense GQA NoPE Attention (QKV Split + KV Append + WMMA Prefill + Split-K Decode)
// ============================================================================

__global__ void d2_split_gqa_qkv_append_kernel(
    const __nv_bfloat16* __restrict__ qkv, // [S, q_dim + 2*kv_dim]
    __nv_bfloat16* __restrict__ q_out,     // [S, q_dim]
    __nv_bfloat16* __restrict__ k_cache,   // [max_seq, kv_dim]
    __nv_bfloat16* __restrict__ v_cache,   // [max_seq, kv_dim]
    int S, int start_pos, int q_dim, int kv_dim)
{
    int stride = q_dim + 2 * kv_dim;
    int t = blockIdx.y;
    if (t >= S) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= stride) return;
    __nv_bfloat16 val = __ldg(qkv + (size_t)t * stride + c);
    if (c < q_dim) {
        q_out[(size_t)t * q_dim + c] = val;
    } else if (c < q_dim + kv_dim) {
        k_cache[(size_t)(start_pos + t) * kv_dim + (c - q_dim)] = val;
    } else {
        v_cache[(size_t)(start_pos + t) * kv_dim + (c - q_dim - kv_dim)] = val;
    }
}

extern "C" int dory2_split_gqa_qkv_append_bf16(
    const void* qkv_bf16, void* q_out_bf16, void* k_cache_bf16, void* v_cache_bf16,
    int S, int start_pos, int q_dim, int kv_dim)
{
    int stride = q_dim + 2 * kv_dim;
    if (S <= 0 || stride <= 0) return 0;
    dim3 g((stride + 255) / 256, S);
    d2_split_gqa_qkv_append_kernel<<<g, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_bf16),
        reinterpret_cast<__nv_bfloat16*>(q_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_cache_bf16),
        reinterpret_cast<__nv_bfloat16*>(v_cache_bf16),
        S, start_pos, q_dim, kv_dim);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

// FlashAttention-2 style WMMA Causal Prefill for Dense GQA NoPE (hd=128, Br=32, Bc=32, ~38 KiB SMEM)
__global__ void d2_gqa_nope_prefill_hd128_kernel(
    const __nv_bfloat16* __restrict__ q,       // [S, nq, 128]
    const __nv_bfloat16* __restrict__ k_cache, // [max_seq, nkv, 128]
    const __nv_bfloat16* __restrict__ v_cache, // [max_seq, nkv, 128]
    __nv_bfloat16* __restrict__ out,           // [S, nq, 128]
    int S, int start_pos, int nq, int nkv, float scale)
{
    int q_blk = blockIdx.x;
    int qh = blockIdx.y;
    int q_row0 = q_blk * 32;
    if (q_row0 >= S || qh >= nq) return;
    int kvh = qh / (nq / nkv);

    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ __nv_bfloat16 s_Q[32][128];  // 8 KiB
    __shared__ __nv_bfloat16 s_KV[32][128]; // 8 KiB (K then V)
    __shared__ float s_S[32][32];           // 4 KiB
    __shared__ __nv_bfloat16 s_P[32][32];   // 2 KiB
    __shared__ float s_O[32][128];          // 16 KiB -> total 38 KiB

    // Load Q tile [32, 128] and zero s_O
    for (int idx = tid; idx < 32 * 128; idx += 128) {
        int r = idx >> 7;
        int d = idx & 127;
        int qr = q_row0 + r;
        s_Q[r][d] = (qr < S) ? __ldg(q + ((size_t)qr * nq + qh) * 128 + d) : __float2bfloat16(0.0f);
        s_O[r][d] = 0.0f;
    }

    // Per-warp online softmax state for its 8 rows (r = warp*8 + rr)
    float m_row[8], l_row[8];
    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        m_row[rr] = -INFINITY;
        l_row[rr] = 0.0f;
    }
    __syncthreads();

    int max_abs_q = start_pos + min(S - 1, q_row0 + 31);
    int total_kv_len = max_abs_q + 1;

    for (int k0 = 0; k0 < total_kv_len; k0 += 32) {
        // 1. Load K tile [32, 128]
        for (int idx = tid; idx < 32 * 128; idx += 128) {
            int r = idx >> 7;
            int d = idx & 127;
            int kr = k0 + r;
            s_KV[r][d] = (kr < total_kv_len)
                ? __ldg(k_cache + ((size_t)kr * nkv + kvh) * 128 + d)
                : __float2bfloat16(0.0f);
        }
        __syncthreads();

        // 2. S[32, 32] = Q[32, 128] @ K^T[128, 32] (4 tiles of 16x16, 1 per warp)
        {
            int bm = (warp >> 1) * 16;
            int bn = (warp & 1) * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                wmma::load_matrix_sync(a, &s_Q[bm][kk], 128);
                wmma::load_matrix_sync(b, &s_KV[bn][kk], 128);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&s_S[bm][bn], acc, 32, wmma::mem_row_major);
        }
        __syncthreads();

        // 3. Causal online softmax per row (warp owns 8 rows, 32 lanes = 32 KV cols!)
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            int r = warp * 8 + rr;
            int abs_q = start_pos + q_row0 + r;
            int abs_k = k0 + lane;
            bool valid = (q_row0 + r < S) && (abs_k <= abs_q) && (abs_k < total_kv_len);
            float sc = valid ? (s_S[r][lane] * scale) : -INFINITY;
            float tile_max = d2_warp_max_all(sc);
            float m_new = fmaxf(m_row[rr], tile_max);
            float p = (valid && m_new > -1e30f) ? expf(sc - m_new) : 0.0f;
            float l_tile = d2_warp_sum_all(p);
            float alpha = (m_row[rr] > -1e30f && m_new > -1e30f) ? expf(m_row[rr] - m_new) : 0.0f;
            l_row[rr] = fmaf(l_row[rr], alpha, l_tile);
            m_row[rr] = m_new;
            s_P[r][lane] = __float2bfloat16(p);
            // Rescale s_O[r][0..127] by alpha
            s_O[r][lane]      *= alpha;
            s_O[r][lane + 32] *= alpha;
            s_O[r][lane + 64] *= alpha;
            s_O[r][lane + 96] *= alpha;
        }
        __syncthreads();

        // 4. Load V tile [32, 128] into s_KV
        for (int idx = tid; idx < 32 * 128; idx += 128) {
            int r = idx >> 7;
            int d = idx & 127;
            int kr = k0 + r;
            s_KV[r][d] = (kr < total_kv_len)
                ? __ldg(v_cache + ((size_t)kr * nkv + kvh) * 128 + d)
                : __float2bfloat16(0.0f);
        }
        __syncthreads();

        // 5. s_O[32, 128] += s_P[32, 32] @ s_KV[32, 128] (16 tiles of 16x16 across 4 warps)
        for (int tile = warp; tile < 16; tile += 4) {
            int bm = (tile >> 3) * 16;  // 0 or 16
            int bn = (tile & 7) * 16;   // 0,16,...,112
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::load_matrix_sync(acc, &s_O[bm][bn], 128, wmma::mem_row_major);
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, &s_P[bm][kk], 32);
                wmma::load_matrix_sync(b, &s_KV[kk][bn], 128);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&s_O[bm][bn], acc, 128, wmma::mem_row_major);
        }
        __syncthreads();
    }

    // Final normalization & store
    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        int r = warp * 8 + rr;
        int qr = q_row0 + r;
        if (qr < S) {
            float inv_l = (l_row[rr] > 0.0f) ? (1.0f / l_row[rr]) : 0.0f;
            __nv_bfloat16* dst = out + ((size_t)qr * nq + qh) * 128;
            dst[lane]      = __float2bfloat16(s_O[r][lane] * inv_l);
            dst[lane + 32] = __float2bfloat16(s_O[r][lane + 32] * inv_l);
            dst[lane + 64] = __float2bfloat16(s_O[r][lane + 64] * inv_l);
            dst[lane + 96] = __float2bfloat16(s_O[r][lane + 96] * inv_l);
        }
    }
}

// Split-K Decode Kernel for Dense GQA NoPE (S == 1, hd=128)
// partial_buf: [nq, num_splits, 130] FP32 -> [0..127]=acc, [128]=m, [129]=l
__global__ void d2_gqa_nope_decode_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,       // [nq, 128]
    const __nv_bfloat16* __restrict__ k_cache, // [total_len, nkv, 128]
    const __nv_bfloat16* __restrict__ v_cache, // [total_len, nkv, 128]
    float* __restrict__ partials,              // [nq, num_splits, 130]
    int total_len, int nq, int nkv, int num_splits, float scale)
{
    int qh = blockIdx.x;
    int sp = blockIdx.y;
    if (qh >= nq || sp >= num_splits) return;
    int kvh = qh / (nq / nkv);
    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int lane = tid & 31;

    int chunk = (total_len + num_splits - 1) / num_splits;
    int k_start = sp * chunk;
    int k_end = min(total_len, k_start + chunk);

    // Load Q[128] into registers (4 floats per lane, replicated across all 4 warps!)
    const __nv_bfloat16* qptr = q + (size_t)qh * 128;
    float q0 = __bfloat162float(__ldg(qptr + lane));
    float q1 = __bfloat162float(__ldg(qptr + lane + 32));
    float q2 = __bfloat162float(__ldg(qptr + lane + 64));
    float q3 = __bfloat162float(__ldg(qptr + lane + 96));

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    // Each of the 4 warps strides by 4 over [k_start, k_end)
    for (int pos = k_start + warp; pos < k_end; pos += 4) {
        const __nv_bfloat16* kptr = k_cache + ((size_t)pos * nkv + kvh) * 128;
        float dot = q0 * __bfloat162float(__ldg(kptr + lane))
                  + q1 * __bfloat162float(__ldg(kptr + lane + 32))
                  + q2 * __bfloat162float(__ldg(kptr + lane + 64))
                  + q3 * __bfloat162float(__ldg(kptr + lane + 96));
        float sc = d2_warp_sum_all(dot) * scale;
        float m_new = fmaxf(m_w, sc);
        float alpha = (m_w > -1e30f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(sc - m_new);
        l_w = fmaf(l_w, alpha, p);
        m_w = m_new;

        const __nv_bfloat16* vptr = v_cache + ((size_t)pos * nkv + kvh) * 128;
        o0 = fmaf(o0, alpha, p * __bfloat162float(__ldg(vptr + lane)));
        o1 = fmaf(o1, alpha, p * __bfloat162float(__ldg(vptr + lane + 32)));
        o2 = fmaf(o2, alpha, p * __bfloat162float(__ldg(vptr + lane + 64)));
        o3 = fmaf(o3, alpha, p * __bfloat162float(__ldg(vptr + lane + 96)));
    }

    // Reduce the 4 warps inside this block via SMEM (~2.1 KiB)
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    s_o[warp][lane]      = o0;
    s_o[warp][lane + 32] = o1;
    s_o[warp][lane + 64] = o2;
    s_o[warp][lane + 96] = o3;
    __syncthreads();

    float* dst = partials + ((size_t)qh * num_splits + sp) * 130;
    float m_blk = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_m[0] > -1e30f && m_blk > -1e30f) ? expf(s_m[0] - m_blk) : 0.0f;
    float w1 = (s_m[1] > -1e30f && m_blk > -1e30f) ? expf(s_m[1] - m_blk) : 0.0f;
    float w2 = (s_m[2] > -1e30f && m_blk > -1e30f) ? expf(s_m[2] - m_blk) : 0.0f;
    float w3 = (s_m[3] > -1e30f && m_blk > -1e30f) ? expf(s_m[3] - m_blk) : 0.0f;
    float l_blk = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;

    dst[tid] = s_o[0][tid] * w0 + s_o[1][tid] * w1 + s_o[2][tid] * w2 + s_o[3][tid] * w3;
    if (tid == 0) {
        dst[128] = m_blk;
        dst[129] = l_blk;
    }
}

__global__ void d2_gqa_nope_decode_merge_kernel(
    const float* __restrict__ partials, // [nq, num_splits, 130]
    __nv_bfloat16* __restrict__ out,    // [nq, 128]
    int nq, int num_splits)
{
    int qh = blockIdx.x;
    int d = threadIdx.x; // 0..127
    if (qh >= nq || d >= 128) return;

    float m_max = -INFINITY;
    for (int sp = 0; sp < num_splits; ++sp) {
        float ms = partials[((size_t)qh * num_splits + sp) * 130 + 128];
        m_max = fmaxf(m_max, ms);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float* p = partials + ((size_t)qh * num_splits + sp) * 130;
        float ms = p[128];
        float ls = p[129];
        if (ms > -1e30f && m_max > -1e30f) {
            float w = expf(ms - m_max);
            l_tot = fmaf(ls, w, l_tot);
            o_tot = fmaf(p[d], w, o_tot);
        }
    }
    float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out[(size_t)qh * 128 + d] = __float2bfloat16(o_tot * inv);
}

extern "C" int dory2_gqa_nope_attn_bf16(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    void* out_bf16, float* split_scratch_f32,
    int S, int start_pos, int nq, int nkv, int hd, float scale)
{
    if (S <= 0 || nq <= 0) return 0;
    if (hd != 128) {
        fprintf(stderr, "dory2_gqa_nope_attn_bf16: expected hd=128, got %d\n", hd);
        return -1;
    }
    if (S == 1 && split_scratch_f32 != nullptr) {
        int total_len = start_pos + 1;
        int num_splits = (total_len >= 512) ? 8 : ((total_len >= 128) ? 4 : 1);
        dim3 g1(nq, num_splits);
        d2_gqa_nope_decode_splitk_kernel<<<g1, 128, 0, d2_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_cache_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_cache_bf16),
            split_scratch_f32, total_len, nq, nkv, num_splits, scale);
        D2_CHECK_RET(cudaGetLastError());
        d2_gqa_nope_decode_merge_kernel<<<nq, 128, 0, d2_stream()>>>(
            split_scratch_f32,
            reinterpret_cast<__nv_bfloat16*>(out_bf16), nq, num_splits);
        D2_CHECK_RET(cudaGetLastError());
        return 0;
    }

    dim3 g((S + 31) / 32, nq);
    d2_gqa_nope_prefill_hd128_kernel<<<g, 128, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_cache_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_cache_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        S, start_pos, nq, nkv, scale);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 4. CUDA-Graph-Safe Device-Position Kernels (`S == 1` Decode) & Spec-Verify History Kernels
// ============================================================================

__global__ void d2_split_gqa_qkv_append_dev_kernel(
    const __nv_bfloat16* __restrict__ qkv, // [S, q_dim + 2*kv_dim]
    __nv_bfloat16* __restrict__ q_out,     // [S, q_dim]
    __nv_bfloat16* __restrict__ k_cache,   // [max_seq, kv_dim]
    __nv_bfloat16* __restrict__ v_cache,   // [max_seq, kv_dim]
    int S, const int32_t* __restrict__ d_start_pos, int q_dim, int kv_dim)
{
    int stride = q_dim + 2 * kv_dim;
    int t = blockIdx.y;
    if (t >= S) return;
    int start_pos = *d_start_pos;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= stride) return;
    __nv_bfloat16 val = __ldg(qkv + (size_t)t * stride + c);
    if (c < q_dim) {
        q_out[(size_t)t * q_dim + c] = val;
    } else if (c < q_dim + kv_dim) {
        k_cache[(size_t)(start_pos + t) * kv_dim + (c - q_dim)] = val;
    } else {
        v_cache[(size_t)(start_pos + t) * kv_dim + (c - q_dim - kv_dim)] = val;
    }
}

extern "C" int dory2_split_gqa_qkv_append_dev_bf16(
    const void* qkv_bf16, void* q_out_bf16, void* k_cache_bf16, void* v_cache_bf16,
    int S, const int32_t* d_start_pos, int q_dim, int kv_dim)
{
    int stride = q_dim + 2 * kv_dim;
    if (S <= 0 || stride <= 0) return 0;
    dim3 g((stride + 255) / 256, S);
    d2_split_gqa_qkv_append_dev_kernel<<<g, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_bf16),
        reinterpret_cast<__nv_bfloat16*>(q_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_cache_bf16),
        reinterpret_cast<__nv_bfloat16*>(v_cache_bf16),
        S, d_start_pos, q_dim, kv_dim);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void d2_gqa_nope_decode_splitk_dev_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ partials,
    const int32_t* __restrict__ d_start_pos, int nq, int nkv, int num_splits, float scale)
{
    int qh = blockIdx.x;
    int sp = blockIdx.y;
    if (qh >= nq || sp >= num_splits) return;
    int total_len = (*d_start_pos) + 1;
    int kvh = qh / (nq / nkv);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int chunk = (total_len + num_splits - 1) / num_splits;
    int k_start = sp * chunk;
    int k_end = min(total_len, k_start + chunk);

    const __nv_bfloat16* qptr = q + (size_t)qh * 128;
    float q0 = __bfloat162float(__ldg(qptr + lane));
    float q1 = __bfloat162float(__ldg(qptr + lane + 32));
    float q2 = __bfloat162float(__ldg(qptr + lane + 64));
    float q3 = __bfloat162float(__ldg(qptr + lane + 96));

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int pos = k_start + warp; pos < k_end; pos += 4) {
        const __nv_bfloat16* kptr = k_cache + ((size_t)pos * nkv + kvh) * 128;
        float dot = q0 * __bfloat162float(__ldg(kptr + lane))
                  + q1 * __bfloat162float(__ldg(kptr + lane + 32))
                  + q2 * __bfloat162float(__ldg(kptr + lane + 64))
                  + q3 * __bfloat162float(__ldg(kptr + lane + 96));
        float sc = d2_warp_sum_all(dot) * scale;
        float m_new = fmaxf(m_w, sc);
        float alpha = (m_w > -1e30f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(sc - m_new);
        l_w = fmaf(l_w, alpha, p);
        m_w = m_new;

        const __nv_bfloat16* vptr = v_cache + ((size_t)pos * nkv + kvh) * 128;
        o0 = fmaf(o0, alpha, p * __bfloat162float(__ldg(vptr + lane)));
        o1 = fmaf(o1, alpha, p * __bfloat162float(__ldg(vptr + lane + 32)));
        o2 = fmaf(o2, alpha, p * __bfloat162float(__ldg(vptr + lane + 64)));
        o3 = fmaf(o3, alpha, p * __bfloat162float(__ldg(vptr + lane + 96)));
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    s_o[warp][lane]      = o0;
    s_o[warp][lane + 32] = o1;
    s_o[warp][lane + 64] = o2;
    s_o[warp][lane + 96] = o3;
    __syncthreads();

    float* dst = partials + ((size_t)qh * num_splits + sp) * 130;
    float m_blk = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_m[0] > -1e30f && m_blk > -1e30f) ? expf(s_m[0] - m_blk) : 0.0f;
    float w1 = (s_m[1] > -1e30f && m_blk > -1e30f) ? expf(s_m[1] - m_blk) : 0.0f;
    float w2 = (s_m[2] > -1e30f && m_blk > -1e30f) ? expf(s_m[2] - m_blk) : 0.0f;
    float w3 = (s_m[3] > -1e30f && m_blk > -1e30f) ? expf(s_m[3] - m_blk) : 0.0f;
    float l_blk = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;

    dst[tid] = s_o[0][tid] * w0 + s_o[1][tid] * w1 + s_o[2][tid] * w2 + s_o[3][tid] * w3;
    if (tid == 0) {
        dst[128] = m_blk;
        dst[129] = l_blk;
    }
}

extern "C" int dory2_gqa_nope_decode_dev_bf16(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    void* out_bf16, float* split_scratch_f32,
    const int32_t* d_start_pos, int nq, int nkv, int hd, float scale)
{
    if (nq <= 0) return 0;
    if (hd != 128) return -1;
    const int num_splits = 8;
    dim3 g1(nq, num_splits);
    d2_gqa_nope_decode_splitk_dev_kernel<<<g1, 128, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_cache_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_cache_bf16),
        split_scratch_f32, d_start_pos, nq, nkv, num_splits, scale);
    D2_CHECK_RET(cudaGetLastError());
    d2_gqa_nope_decode_merge_kernel<<<nq, 128, 0, d2_stream()>>>(
        split_scratch_f32,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), nq, num_splits);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

// Causal conv1d k=4 + SiLU for speculative verify (S <= 8): saves post-step conv_state[t, C, 4] for instant O(1) commit!
__global__ void d2_conv1d_silu_k4_spec_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [S, C]
    const __nv_bfloat16* __restrict__ weight,     // [C, 4]
    const __nv_bfloat16* __restrict__ state_in,   // [C, 4] (slots 1,2,3 = t=-3,-2,-1)
    __nv_bfloat16* __restrict__ x_out,            // [S, C]
    __nv_bfloat16* __restrict__ state_hist,       // [S, C, 4] (post-token conv state after step t)
    int S, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const __nv_bfloat16* wp = weight + (size_t)c * 4;
    float w0 = __bfloat162float(__ldg(wp + 0));
    float w1 = __bfloat162float(__ldg(wp + 1));
    float w2 = __bfloat162float(__ldg(wp + 2));
    float w3 = __bfloat162float(__ldg(wp + 3));

    const __nv_bfloat16* sp = state_in + (size_t)c * 4;
    __nv_bfloat16 b0 = __ldg(sp + 0);
    __nv_bfloat16 b1 = __ldg(sp + 1);
    __nv_bfloat16 b2 = __ldg(sp + 2);
    __nv_bfloat16 b3 = __ldg(sp + 3);

    for (int t = 0; t < S; ++t) {
        __nv_bfloat16 cur = __ldg(x_in + (size_t)t * C + c);
        float acc = fmaf(__bfloat162float(b1), w0,
                    fmaf(__bfloat162float(b2), w1,
                    fmaf(__bfloat162float(b3), w2, __bfloat162float(cur) * w3)));
        float silu = acc / (1.0f + expf(-acc));
        x_out[(size_t)t * C + c] = __float2bfloat16(silu);
        b0 = b1; b1 = b2; b2 = b3; b3 = cur;
        __nv_bfloat16* hp = state_hist + ((size_t)t * C + c) * 4;
        hp[0] = b0; hp[1] = b1; hp[2] = b2; hp[3] = b3;
    }
}

extern "C" int dory2_conv1d_silu_k4_spec_bf16(
    const void* x_in_bf16, const void* weight_bf16, const void* state_in_bf16,
    void* x_out_bf16, void* state_hist_bf16, int S, int C)
{
    if (S <= 0 || C <= 0) return 0;
    d2_conv1d_silu_k4_spec_kernel<<<(C + 255) / 256, 256, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(weight_bf16),
        reinterpret_cast<const __nv_bfloat16*>(state_in_bf16),
        reinterpret_cast<__nv_bfloat16*>(x_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(state_hist_bf16), S, C);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}

// Register-resident 3-Householder GDP recurrence saving post-step state_hist[t, hv, 32, 64] for O(1) spec commit!
__global__ void d2_gdp_recurrent_spec_dk64_dv32_kernel(
    const __nv_bfloat16* __restrict__ q_hat,
    const __nv_bfloat16* __restrict__ k_hat,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g_f32,
    const float* __restrict__ beta_f32,
    const float* __restrict__ state_in_f32,   // [hv, 32, 64] (read-only!)
    float* __restrict__ state_hist_f32,       // [S, hv, 32, 64] (post-step t state)
    __nv_bfloat16* __restrict__ out_bf16,     // [S, hv, 32]
    int S, int hv, int hk, int num_hh)
{
    int vh = blockIdx.x;
    if (vh >= hv) return;
    int kh = vh / (hv / hk);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = warp * 8;

    const float* st_head = state_in_f32 + (size_t)vh * 32 * 64;
    float s0[8], s1[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float* row = st_head + (size_t)(row0 + r) * 64;
        s0[r] = row[lane];
        s1[r] = row[lane + 32];
    }

    size_t state_stride = (size_t)hv * 32 * 64;
    for (int t = 0; t < S; ++t) {
        float decay = expf(__ldg(g_f32 + (size_t)t * hv + vh));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s0[r] *= decay;
            s1[r] *= decay;
        }
        for (int u = 0; u < num_hh; ++u) {
            const __nv_bfloat16* kptr = k_hat + (((size_t)t * num_hh + u) * hk + kh) * 64;
            float k0 = __bfloat162float(__ldg(kptr + lane));
            float k1 = __bfloat162float(__ldg(kptr + lane + 32));
            float beta = __ldg(beta_f32 + ((size_t)t * num_hh + u) * hv + vh);
            const __nv_bfloat16* vptr = v + (((size_t)t * num_hh + u) * hv + vh) * 32 + row0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float dot = d2_warp_sum_all(fmaf(s0[r], k0, s1[r] * k1));
                float vr = __bfloat162float(__ldg(vptr + r));
                float delta = beta * (vr - dot);
                s0[r] = fmaf(delta, k0, s0[r]);
                s1[r] = fmaf(delta, k1, s1[r]);
            }
        }
        const __nv_bfloat16* qptr = q_hat + ((size_t)t * hk + kh) * 64;
        float q0 = __bfloat162float(__ldg(qptr + lane));
        float q1 = __bfloat162float(__ldg(qptr + lane + 32));
        __nv_bfloat16* optr = out_bf16 + ((size_t)t * hv + vh) * 32 + row0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float o_r = d2_warp_sum_all(fmaf(s0[r], q0, s1[r] * q1));
            if (lane == 0) optr[r] = __float2bfloat16(o_r);
        }
        // Snapshot post-step t state for O(1) commit of any accepted prefix
        float* hist_head = state_hist_f32 + (size_t)t * state_stride + (size_t)vh * 32 * 64;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float* row = hist_head + (size_t)(row0 + r) * 64;
            row[lane] = s0[r];
            row[lane + 32] = s1[r];
        }
    }
}

extern "C" int dory2_gdp_recurrent_spec_dk64_dv32_bf16(
    const void* q_hat_bf16, const void* k_hat_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    const float* state_in_f32, float* state_hist_f32, void* out_bf16,
    int S, int hv, int hk, int num_hh)
{
    if (S <= 0 || hv <= 0) return 0;
    if (hk <= 0 || (hv % hk) != 0) return -1;
    d2_gdp_recurrent_spec_dk64_dv32_kernel<<<hv, 128, 0, d2_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_hat_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_hat_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, beta_f32, state_in_f32, state_hist_f32,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, hv, hk, num_hh);
    D2_CHECK_RET(cudaGetLastError());
    return 0;
}
