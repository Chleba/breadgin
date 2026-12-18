// Native SM 8.0 CUDA Kernels for NemoChonk-Nano-95B (Mistral Large 5).
// Exact numerical match to `crates/engine/src/nemochonk/cpu_oracle.rs` and
// `docs/NEMOCHONK_ARCH_SPEC.md`.

#include "glm5_kernels.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdint.h>

#define NC_CHECK_RET(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return (int)_e; \
    } \
} while (0)

static inline cudaStream_t nc_stream() {
    return reinterpret_cast<cudaStream_t>(glm5_get_stream());
}

static __device__ __forceinline__ float nc_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float nc_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float nc_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

static __device__ __forceinline__ uint32_t nc_float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// OCP MX FP4 E2M1 decode LUT (sign bit in bit 3, magnitude code in bits 0..2)
__constant__ float c_nc_fp4_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Exact IEEE-754 UE8M0 decode: 2^(b - 127), handling b==0 (2^-127 subnormal) and b==255 (NaN)
static __device__ __forceinline__ float nc_ue8m0_to_f32(uint8_t b) {
    if (b == 0) return __uint_as_float(0x00400000u);
    if (b == 255) return __uint_as_float(0x7FC00000u);
    return __uint_as_float((uint32_t)b << 23);
}

// ============================================================================
// 1. 3-Stream Wide Residual Read (+RMSNorm) and Write
// ============================================================================

__global__ void nc_wide_residual_read_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int H, int D, float eps)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_f[8];
    __shared__ float s_warp[8];
    if (tid < H) {
        s_f[tid] = __bfloat162float(__float2bfloat16(nc_sigmoid(__bfloat162float(read_logit[tid]))));
    }
    __syncthreads();

    const __nv_bfloat16* base = streams + (size_t)t * H * D;
    float sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < H) acc = fmaf(s_f[s], __bfloat162float(base[(size_t)s * D + d]), acc);
        }
        for (int s = 3; s < H; ++s) {
            acc = fmaf(s_f[s], __bfloat162float(base[(size_t)s * D + d]), acc);
        }
        float mb = __bfloat162float(__float2bfloat16(acc));
        sq = fmaf(mb, mb, sq);
    }
    sq = nc_warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        val = nc_warp_reduce_sum(val);
        if (lane == 0) s_warp[0] = rsqrtf(val / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* out_row = out + (size_t)t * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < H) acc = fmaf(s_f[s], __bfloat162float(base[(size_t)s * D + d]), acc);
        }
        for (int s = 3; s < H; ++s) {
            acc = fmaf(s_f[s], __bfloat162float(base[(size_t)s * D + d]), acc);
        }
        float mb = __bfloat162float(__float2bfloat16(acc));
        out_row[d] = __float2bfloat16(mb * inv_rms * __bfloat162float(norm_w[d]));
    }
}

__global__ void nc_wide_residual_read2_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit1, const __nv_bfloat16* __restrict__ norm_w1, __nv_bfloat16* __restrict__ out1,
    const __nv_bfloat16* __restrict__ read_logit2, const __nv_bfloat16* __restrict__ norm_w2, __nv_bfloat16* __restrict__ out2,
    int H, int D, float eps)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_f1[8], s_f2[8];
    __shared__ float s_w1[8], s_w2[8];
    if (tid < H) {
        s_f1[tid] = __bfloat162float(__float2bfloat16(nc_sigmoid(__bfloat162float(read_logit1[tid]))));
        s_f2[tid] = __bfloat162float(__float2bfloat16(nc_sigmoid(__bfloat162float(read_logit2[tid]))));
    }
    __syncthreads();

    const __nv_bfloat16* base = streams + (size_t)t * H * D;
    float sq1 = 0.0f, sq2 = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float a1 = 0.0f, a2 = 0.0f;
        for (int s = 0; s < H; ++s) {
            float xv = __bfloat162float(base[(size_t)s * D + d]);
            a1 = fmaf(s_f1[s], xv, a1);
            a2 = fmaf(s_f2[s], xv, a2);
        }
        float m1 = __bfloat162float(__float2bfloat16(a1));
        float m2 = __bfloat162float(__float2bfloat16(a2));
        sq1 = fmaf(m1, m1, sq1);
        sq2 = fmaf(m2, m2, sq2);
    }
    sq1 = nc_warp_reduce_sum(sq1);
    sq2 = nc_warp_reduce_sum(sq2);
    if (lane == 0) { s_w1[warp] = sq1; s_w2[warp] = sq2; }
    __syncthreads();
    if (warp == 0) {
        float v1 = (lane < (blockDim.x >> 5)) ? s_w1[lane] : 0.0f;
        float v2 = (lane < (blockDim.x >> 5)) ? s_w2[lane] : 0.0f;
        v1 = nc_warp_reduce_sum(v1);
        v2 = nc_warp_reduce_sum(v2);
        if (lane == 0) {
            s_w1[0] = rsqrtf(v1 / (float)D + eps);
            s_w2[0] = rsqrtf(v2 / (float)D + eps);
        }
    }
    __syncthreads();
    float inv1 = s_w1[0], inv2 = s_w2[0];

    __nv_bfloat16* o1 = out1 + (size_t)t * D;
    __nv_bfloat16* o2 = out2 + (size_t)t * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float a1 = 0.0f, a2 = 0.0f;
        for (int s = 0; s < H; ++s) {
            float xv = __bfloat162float(base[(size_t)s * D + d]);
            a1 = fmaf(s_f1[s], xv, a1);
            a2 = fmaf(s_f2[s], xv, a2);
        }
        float m1 = __bfloat162float(__float2bfloat16(a1));
        float m2 = __bfloat162float(__float2bfloat16(a2));
        o1[d] = __float2bfloat16(m1 * inv1 * __bfloat162float(norm_w1[d]));
        o2[d] = __float2bfloat16(m2 * inv2 * __bfloat162float(norm_w2[d]));
    }
}

__global__ void nc_wide_residual_write_kernel(
    const __nv_bfloat16* __restrict__ streams_in,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    __nv_bfloat16* __restrict__ streams_out,
    float max_forget, int S, int H, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * D;
    if (idx >= total) return;
    int t = idx / D;
    int d = idx - t * D;

    float upd = __bfloat162float(update[idx]);
    if (extra_update != nullptr) {
        upd += __bfloat162float(extra_update[idx]);
    }
    const __nv_bfloat16* in_base = streams_in + (size_t)t * H * D + d;
    __nv_bfloat16* out_base = streams_out + (size_t)t * H * D + d;

    for (int s = 0; s < H; ++s) {
        float w_s = 2.0f * nc_sigmoid(__bfloat162float(write_logit[s]));
        float r_s = 1.0f - max_forget * nc_sigmoid(-__bfloat162float(retention_logit[s]));
        float x_s = __bfloat162float(in_base[(size_t)s * D]);
        out_base[(size_t)s * D] = __float2bfloat16(fmaf(upd, w_s, x_s * r_s));
    }
}

extern "C" int nemochonk_wide_residual_read_rmsnorm_bf16(
    const void* streams_bf16, const void* read_logit_bf16, const void* norm_w_bf16,
    void* out_bf16, int S, int H, int D, float eps)
{
    if (S <= 0) return 0;
    nc_wide_residual_read_rmsnorm_kernel<<<S, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
        reinterpret_cast<const __nv_bfloat16*>(read_logit_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), H, D, eps);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int nemochonk_wide_residual_read2_rmsnorm_bf16(
    const void* streams_bf16,
    const void* read_logit1_bf16, const void* norm_w1_bf16, void* out1_bf16,
    const void* read_logit2_bf16, const void* norm_w2_bf16, void* out2_bf16,
    int S, int H, int D, float eps)
{
    if (S <= 0) return 0;
    nc_wide_residual_read2_rmsnorm_kernel<<<S, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
        reinterpret_cast<const __nv_bfloat16*>(read_logit1_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_w1_bf16),
        reinterpret_cast<__nv_bfloat16*>(out1_bf16),
        reinterpret_cast<const __nv_bfloat16*>(read_logit2_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_w2_bf16),
        reinterpret_cast<__nv_bfloat16*>(out2_bf16), H, D, eps);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int nemochonk_wide_residual_write_bf16(
    const void* streams_in_bf16, const void* update_bf16, const void* extra_update_bf16,
    const void* write_logit_bf16, const void* retention_logit_bf16,
    void* streams_out_bf16, float max_forget, int S, int H, int D)
{
    int total = S * D;
    if (total <= 0) return 0;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    nc_wide_residual_write_kernel<<<blocks, threads, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(streams_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(update_bf16),
        reinterpret_cast<const __nv_bfloat16*>(extra_update_bf16),
        reinterpret_cast<const __nv_bfloat16*>(write_logit_bf16),
        reinterpret_cast<const __nv_bfloat16*>(retention_logit_bf16),
        reinterpret_cast<__nv_bfloat16*>(streams_out_bf16),
        max_forget, S, H, D);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 2. Clamped Squared ReLU
// ============================================================================

__global__ void nc_clamped_relu2_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
    int n_elems, float clamp_scale, float inv_scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float v = __bfloat162float(x[i]);
    float c = clamp_scale * tanhf(v * inv_scale);
    float r = fmaxf(0.0f, c);
    out[i] = __float2bfloat16(r * r);
}

extern "C" int nemochonk_clamped_relu2_bf16(const void* x_bf16, void* out_bf16, int n_elems, float clamp_scale) {
    if (n_elems <= 0) return 0;
    int threads = 256;
    int blocks = (n_elems + threads - 1) / threads;
    nc_clamped_relu2_bf16_kernel<<<blocks, threads, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        n_elems, clamp_scale, 1.0f / clamp_scale);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 3. Mamba2 Gated RMSNorm (norm_before_gate=false, SiLU, per-channel weight)
// ============================================================================

// Fast 1-warp-per-head kernel for head_dim == 64 (each lane handles 2 elements)
__global__ void nc_rmsnorm_gated_mamba2_hd64_kernel(
    const __nv_bfloat162* __restrict__ x,
    const __nv_bfloat162* __restrict__ gate,
    const __nv_bfloat162* __restrict__ weight,
    __nv_bfloat162* __restrict__ out,
    int total_rows, int num_heads, float eps)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= total_rows) return;
    int h = row % num_heads;

    size_t off = (size_t)row * 32 + lane;
    size_t w_off = (size_t)h * 32 + lane;
    float2 xv = __bfloat1622float2(__ldg(x + off));
    float2 gv = __bfloat1622float2(__ldg(gate + off));
    float2 wv = __bfloat1622float2(__ldg(weight + w_off));

    float u0 = xv.x * nc_silu(gv.x);
    float u1 = xv.y * nc_silu(gv.y);
    float sq = nc_warp_reduce_sum(fmaf(u0, u0, u1 * u1));
    sq = __shfl_sync(0xffffffffu, sq, 0);
    float inv = rsqrtf(sq * (1.0f / 64.0f) + eps);
    out[off] = __floats2bfloat162_rn(u0 * inv * wv.x, u1 * inv * wv.y);
}

__global__ void nc_rmsnorm_gated_mamba2_generic_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int total_rows, int num_heads, int head_dim, float eps)
{
    int row = blockIdx.x;
    if (row >= total_rows) return;
    int h = row % num_heads;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const __nv_bfloat16* xr = x + (size_t)row * head_dim;
    const __nv_bfloat16* gr = gate + (size_t)row * head_dim;
    const __nv_bfloat16* wr = weight + (size_t)h * head_dim;
    __nv_bfloat16* yr = out + (size_t)row * head_dim;

    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float u = __bfloat162float(xr[d]) * nc_silu(__bfloat162float(gr[d]));
        sq = fmaf(u, u, sq);
    }
    __shared__ float s_w[8];
    sq = nc_warp_reduce_sum(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_w[lane] : 0.0f;
        v = nc_warp_reduce_sum(v);
        if (lane == 0) s_w[0] = rsqrtf(v / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = s_w[0];
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float u = __bfloat162float(xr[d]) * nc_silu(__bfloat162float(gr[d]));
        yr[d] = __float2bfloat16(u * inv * __bfloat162float(wr[d]));
    }
}

extern "C" int nemochonk_rmsnorm_gated_mamba2_bf16(
    const void* x_bf16, const void* gate_bf16, const void* weight_bf16, void* out_bf16,
    int S, int num_heads, int head_dim, float eps)
{
    int rows = S * num_heads;
    if (rows <= 0) return 0;
    if (head_dim == 64) {
        nc_rmsnorm_gated_mamba2_hd64_kernel<<<(rows + 3) / 4, 128, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat162*>(x_bf16),
            reinterpret_cast<const __nv_bfloat162*>(gate_bf16),
            reinterpret_cast<const __nv_bfloat162*>(weight_bf16),
            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, num_heads, eps);
    } else {
        nc_rmsnorm_gated_mamba2_generic_kernel<<<rows, 128, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
            reinterpret_cast<const __nv_bfloat16*>(weight_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16), rows, num_heads, head_dim, eps);
    }
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 4. GDP (Gated DeltaProduct) Gates + Register-Resident 3-Householder Recurrence
// ============================================================================

__global__ void nc_gdp_gates_f32_kernel(
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int S, int H, int num_hh, int has_lower_bound, float lower_bound)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_g = S * H;
    if (idx < total_g) {
        int h = idx % H;
        float ld = -expf(__bfloat162float(a_log[h]))
                   * nc_softplus(__bfloat162float(decay_raw[idx]) + __bfloat162float(dt_bias[h]));
        if (has_lower_bound && ld < lower_bound) ld = lower_bound;
        g_out[idx] = ld;
    }
    int total_b = S * H * num_hh;
    for (int bi = idx; bi < total_b; bi += gridDim.x * blockDim.x) {
        beta_out[bi] = nc_sigmoid(__bfloat162float(beta_raw[bi]));
    }
}

extern "C" int nemochonk_gdp_gates_f32(
    const void* decay_raw_bf16, const void* beta_raw_bf16,
    const void* a_log_bf16, const void* dt_bias_bf16,
    float* g_out_f32, float* beta_out_f32,
    int S, int H, int num_hh, int has_lower_bound, float lower_bound)
{
    int total_b = S * H * num_hh;
    if (total_b <= 0) return 0;
    int threads = 256;
    int blocks = (total_b + threads - 1) / threads;
    nc_gdp_gates_f32_kernel<<<blocks, threads, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(decay_raw_bf16),
        reinterpret_cast<const __nv_bfloat16*>(beta_raw_bf16),
        reinterpret_cast<const __nv_bfloat16*>(a_log_bf16),
        reinterpret_cast<const __nv_bfloat16*>(dt_bias_bf16),
        g_out_f32, beta_out_f32, S, H, num_hh, has_lower_bound, lower_bound);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Register-resident GDP recurrence specialized for d_k=128, d_v=64:
// Grid: dim3(H, 4), 128 threads/block (4 warps).
// Each block owns 16 rows of d_v (4 rows/warp). Each lane owns 4 cols of d_k=128 -> 16 FP32 regs!
// Zero global state traffic inside the S-token loop!
__global__ void nc_gdp_recurrent_dk128_dv64_kernel(
    const __nv_bfloat16* __restrict__ q,    // [S, H, 128]
    const __nv_bfloat16* __restrict__ k,    // [S, H, num_hh, 128]
    const __nv_bfloat16* __restrict__ v,    // [S, H, num_hh, 64]
    const float* __restrict__ g,            // [S, H]
    const float* __restrict__ beta,         // [S, H, num_hh]
    float* __restrict__ state_f32,          // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,        // [S, H, 64]
    int S, int H, int num_hh)
{
    int head = blockIdx.x;
    int tile_v = blockIdx.y; // 0..3 -> rows [tile_v*16 .. tile_v*16 + 16)
    int tid = threadIdx.x;   // 0..127
    int warp = tid >> 5;     // 0..3
    int lane = tid & 31;     // 0..31 -> cols [lane*4 .. lane*4 + 4)

    int j_warp = tile_v * 16 + warp * 4;
    int i_lane = lane * 4;
    float* st_head = state_f32 + (size_t)head * 64 * 128;

    // Load 4x4 state tile into 16 FP32 registers (vectorized float4 loads)
    float st[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float4 tmp = *reinterpret_cast<const float4*>(st_head + (size_t)(j_warp + r) * 128 + i_lane);
        st[r][0] = tmp.x; st[r][1] = tmp.y; st[r][2] = tmp.z; st[r][3] = tmp.w;
    }

    const float l2_eps = 1e-6f;
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    // Zero-barrier warp-independent scan: each warp owns all 128 k/q elements (4/lane via uint2)!
    for (int t = 0; t < S; ++t) {
        float decay = expf(__ldg(g + (size_t)t * H + head));

        // Apply num_hh Householder updates
        for (int u = 0; u < num_hh; ++u) {
            const __nv_bfloat16* k_ptr = k + (((size_t)t * H + head) * num_hh + u) * 128;
            uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_ptr + i_lane));
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
            float2 kf0 = __bfloat1622float2(kb[0]);
            float2 kf1 = __bfloat1622float2(kb[1]);
            float sq = kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y;
            float tot = __shfl_sync(0xffffffffu, nc_warp_reduce_sum(sq), 0);
            float inv = rsqrtf(tot + l2_eps);
            float k0 = kf0.x * inv, k1 = kf0.y * inv, k2 = kf1.x * inv, k3 = kf1.y * inv;

            if (u == 0) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    st[r][0] *= decay; st[r][1] *= decay; st[r][2] *= decay; st[r][3] *= decay;
                }
            }

            float b_val = __ldg(beta + ((size_t)t * H + head) * num_hh + u);
            const __nv_bfloat16* v_ptr = v + (((size_t)t * H + head) * num_hh + u) * 64 + j_warp;
            uint2 vu = __ldg(reinterpret_cast<const uint2*>(v_ptr));
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vu);
            float2 vf0 = __bfloat1622float2(vb[0]);
            float2 vf1 = __bfloat1622float2(vb[1]);
            float vr[4] = {vf0.x, vf0.y, vf1.x, vf1.y};

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float dot = fmaf(st[r][0], k0, fmaf(st[r][1], k1, fmaf(st[r][2], k2, st[r][3] * k3)));
                float v_pred = __shfl_sync(0xffffffffu, nc_warp_reduce_sum(dot), 0);
                float delta = b_val * (vr[r] - v_pred);
                st[r][0] = fmaf(delta, k0, st[r][0]);
                st[r][1] = fmaf(delta, k1, st[r][1]);
                st[r][2] = fmaf(delta, k2, st[r][2]);
                st[r][3] = fmaf(delta, k3, st[r][3]);
            }
        }

        // Load & L2-normalize q in registers (warp-local), scale by 1/sqrt(128), and read output
        const __nv_bfloat16* q_ptr = q + ((size_t)t * H + head) * 128;
        uint2 qu = __ldg(reinterpret_cast<const uint2*>(q_ptr + i_lane));
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
        float2 qf0 = __bfloat1622float2(qb[0]);
        float2 qf1 = __bfloat1622float2(qb[1]);
        float sq = qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y;
        float tot = __shfl_sync(0xffffffffu, nc_warp_reduce_sum(sq), 0);
        float inv_q = q_scale * rsqrtf(tot + l2_eps);
        float q0 = qf0.x * inv_q, q1 = qf0.y * inv_q, q2 = qf1.x * inv_q, q3 = qf1.y * inv_q;

        __nv_bfloat16* out_ptr = out + ((size_t)t * H + head) * 64 + j_warp;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float dot = fmaf(st[r][0], q0, fmaf(st[r][1], q1, fmaf(st[r][2], q2, st[r][3] * q3)));
            float ov = nc_warp_reduce_sum(dot);
            if (lane == 0) out_ptr[r] = __float2bfloat16(ov);
        }
    }

    // Store final state back to global memory
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float4 tmp = make_float4(st[r][0], st[r][1], st[r][2], st[r][3]);
        *reinterpret_cast<float4*>(st_head + (size_t)(j_warp + r) * 128 + i_lane) = tmp;
    }
}

extern "C" int nemochonk_gdp_recurrent_bf16(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, void* out_bf16,
    int S, int H, int d_k, int d_v, int num_hh)
{
    if (S <= 0 || H <= 0) return 0;
    if (d_k != 128 || d_v != 64) {
        fprintf(stderr, "nemochonk_gdp_recurrent_bf16: unsupported d_k=%d d_v=%d (expected 128/64)\n", d_k, d_v);
        return -1;
    }
    dim3 grid(H, 4);
    nc_gdp_recurrent_dk128_dv64_kernel<<<grid, 128, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, beta_f32, state_f32,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, H, num_hh);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Graph-safe speculative GDP recurrence with GPU-resident prev_accept scalar:
// Commits state_hist[*d_prev_accept - 1] -> state_f32 in-kernel, then steps S tokens
// saving snapshots into state_hist[0..S-1] without mutating live state_f32 beyond commit.
__global__ void nc_gdp_recurrent_spec_d_dk128_dv64_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ state_f32,          // [H, 64, 128]
    float* __restrict__ state_hist_f32,     // [S_max, H, 64, 128]
    const int32_t* __restrict__ d_prev_accept,
    __nv_bfloat16* __restrict__ out,        // [S, H, 64]
    int S, int H, int num_hh)
{
    int head = blockIdx.x;
    int tile_v = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int j_warp = tile_v * 16 + warp * 4;
    int i_lane = lane * 4;
    size_t head_stride = (size_t)H * 64 * 128;
    float* st_live = state_f32 + (size_t)head * 64 * 128;

    int prev_accept = d_prev_accept ? d_prev_accept[0] : 0;
    float st[4][4];
    if (prev_accept > 0) {
        const float* st_src = state_hist_f32 + (size_t)(prev_accept - 1) * head_stride + (size_t)head * 64 * 128;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float4 tmp = *reinterpret_cast<const float4*>(st_src + (size_t)(j_warp + r) * 128 + i_lane);
            *reinterpret_cast<float4*>(st_live + (size_t)(j_warp + r) * 128 + i_lane) = tmp;
            st[r][0] = tmp.x; st[r][1] = tmp.y; st[r][2] = tmp.z; st[r][3] = tmp.w;
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float4 tmp = *reinterpret_cast<const float4*>(st_live + (size_t)(j_warp + r) * 128 + i_lane);
            st[r][0] = tmp.x; st[r][1] = tmp.y; st[r][2] = tmp.z; st[r][3] = tmp.w;
        }
    }

    const float l2_eps = 1e-6f;
    const float q_scale = 0.08838834764831845f;

    // Zero-barrier warp-independent speculative scan (0 __syncthreads() per token!)
    for (int t = 0; t < S; ++t) {
        float decay = expf(__ldg(g + (size_t)t * H + head));

        for (int u = 0; u < num_hh; ++u) {
            const __nv_bfloat16* k_ptr = k + (((size_t)t * H + head) * num_hh + u) * 128;
            uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_ptr + i_lane));
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
            float2 kf0 = __bfloat1622float2(kb[0]);
            float2 kf1 = __bfloat1622float2(kb[1]);
            float sq = kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y;
            float tot = __shfl_sync(0xffffffffu, nc_warp_reduce_sum(sq), 0);
            float inv = rsqrtf(tot + l2_eps);
            float k0 = kf0.x * inv, k1 = kf0.y * inv, k2 = kf1.x * inv, k3 = kf1.y * inv;

            if (u == 0) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    st[r][0] *= decay; st[r][1] *= decay; st[r][2] *= decay; st[r][3] *= decay;
                }
            }

            float b_val = __ldg(beta + ((size_t)t * H + head) * num_hh + u);
            const __nv_bfloat16* v_ptr = v + (((size_t)t * H + head) * num_hh + u) * 64 + j_warp;
            uint2 vu = __ldg(reinterpret_cast<const uint2*>(v_ptr));
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vu);
            float2 vf0 = __bfloat1622float2(vb[0]);
            float2 vf1 = __bfloat1622float2(vb[1]);
            float vr[4] = {vf0.x, vf0.y, vf1.x, vf1.y};

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float dot = fmaf(st[r][0], k0, fmaf(st[r][1], k1, fmaf(st[r][2], k2, st[r][3] * k3)));
                float v_pred = __shfl_sync(0xffffffffu, nc_warp_reduce_sum(dot), 0);
                float delta = b_val * (vr[r] - v_pred);
                st[r][0] = fmaf(delta, k0, st[r][0]);
                st[r][1] = fmaf(delta, k1, st[r][1]);
                st[r][2] = fmaf(delta, k2, st[r][2]);
                st[r][3] = fmaf(delta, k3, st[r][3]);
            }
        }

        // Write post-step state snapshot to state_hist_f32[t]
        float* st_hist_t = state_hist_f32 + (size_t)t * head_stride + (size_t)head * 64 * 128;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float4 tmp = make_float4(st[r][0], st[r][1], st[r][2], st[r][3]);
            *reinterpret_cast<float4*>(st_hist_t + (size_t)(j_warp + r) * 128 + i_lane) = tmp;
        }

        const __nv_bfloat16* q_ptr = q + ((size_t)t * H + head) * 128;
        uint2 qu = __ldg(reinterpret_cast<const uint2*>(q_ptr + i_lane));
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
        float2 qf0 = __bfloat1622float2(qb[0]);
        float2 qf1 = __bfloat1622float2(qb[1]);
        float sq = qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y;
        float tot = __shfl_sync(0xffffffffu, nc_warp_reduce_sum(sq), 0);
        float inv_q = q_scale * rsqrtf(tot + l2_eps);
        float q0 = qf0.x * inv_q, q1 = qf0.y * inv_q, q2 = qf1.x * inv_q, q3 = qf1.y * inv_q;

        __nv_bfloat16* out_ptr = out + ((size_t)t * H + head) * 64 + j_warp;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float dot = fmaf(st[r][0], q0, fmaf(st[r][1], q1, fmaf(st[r][2], q2, st[r][3] * q3)));
            float ov = nc_warp_reduce_sum(dot);
            if (lane == 0) out_ptr[r] = __float2bfloat16(ov);
        }
    }
}

extern "C" int nemochonk_gdp_recurrent_spec_d_bf16(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, float* state_hist_f32, const int32_t* d_prev_accept,
    void* out_bf16,
    int S, int H, int d_k, int d_v, int num_hh)
{
    if (S <= 0 || H <= 0) return 0;
    if (d_k != 128 || d_v != 64) {
        fprintf(stderr, "nemochonk_gdp_recurrent_spec_d_bf16: unsupported d_k=%d d_v=%d\n", d_k, d_v);
        return -1;
    }
    dim3 grid(H, 4);
    nc_gdp_recurrent_spec_d_dk128_dv64_kernel<<<grid, 128, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, beta_f32, state_f32, state_hist_f32, d_prev_accept,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, H, num_hh);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int nemochonk_gdp_commit_spec_bf16(
    void* conv_q, const void* conv_q_hist, int q_dim,
    void* conv_k, const void* conv_k_hist, int k_dim,
    void* conv_v, const void* conv_v_hist, int v_dim, int k_conv,
    float* ssm_state, const float* ssm_hist, int ssm_elems,
    int step_idx)
{
    if (step_idx < 0) return 0;
    cudaStream_t st = nc_stream();
    size_t qb = (size_t)q_dim * k_conv * 2;
    size_t kb = (size_t)k_dim * k_conv * 2;
    size_t vb = (size_t)v_dim * k_conv * 2;
    size_t sb = (size_t)ssm_elems * 4;
    NC_CHECK_RET(cudaMemcpyAsync(conv_q, reinterpret_cast<const uint8_t*>(conv_q_hist) + (size_t)step_idx * qb, qb, cudaMemcpyDeviceToDevice, st));
    NC_CHECK_RET(cudaMemcpyAsync(conv_k, reinterpret_cast<const uint8_t*>(conv_k_hist) + (size_t)step_idx * kb, kb, cudaMemcpyDeviceToDevice, st));
    NC_CHECK_RET(cudaMemcpyAsync(conv_v, reinterpret_cast<const uint8_t*>(conv_v_hist) + (size_t)step_idx * vb, vb, cudaMemcpyDeviceToDevice, st));
    NC_CHECK_RET(cudaMemcpyAsync(ssm_state, ssm_hist + (size_t)step_idx * ssm_elems, sb, cudaMemcpyDeviceToDevice, st));
    return 0;
}

__global__ void nc_concat_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int S, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * D;
    if (idx >= total) return;
    int t = idx / D;
    int d = idx - t * D;
    out[(size_t)t * (2 * D) + d] = a[idx];
    out[(size_t)t * (2 * D) + D + d] = b[idx];
}

extern "C" int nemochonk_concat_bf16(const void* a_bf16, const void* b_bf16, void* out_bf16, int S, int D) {
    int total = S * D;
    if (total <= 0) return 0;
    nc_concat_bf16_kernel<<<(total + 255) / 256, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(a_bf16),
        reinterpret_cast<const __nv_bfloat16*>(b_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, D);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 5. DSA Sparse MQA + NoPE Lightning Indexer
// ============================================================================

__global__ void nc_dsa_append_caches_kernel(
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ idx_k_cache,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ idx_k_in,
    int past_len, int S, int head_dim, int idx_head_dim)
{
    int t = blockIdx.x;
    if (t >= S) return;
    int pos = past_len + t;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_cache[(size_t)pos * head_dim + d] = k_in[(size_t)t * head_dim + d];
        v_cache[(size_t)pos * head_dim + d] = v_in[(size_t)t * head_dim + d];
    }
    for (int d = threadIdx.x; d < idx_head_dim; d += blockDim.x) {
        idx_k_cache[(size_t)pos * idx_head_dim + d] = idx_k_in[(size_t)t * idx_head_dim + d];
    }
}

extern "C" int nemochonk_dsa_append_caches_bf16(
    void* k_cache_bf16, void* v_cache_bf16, void* idx_k_cache_bf16,
    const void* k_in_bf16, const void* v_in_bf16, const void* idx_k_in_bf16,
    int past_len, int S, int head_dim, int idx_head_dim)
{
    if (S <= 0) return 0;
    nc_dsa_append_caches_kernel<<<S, 256, 0, nc_stream()>>>(
        reinterpret_cast<__nv_bfloat16*>(k_cache_bf16),
        reinterpret_cast<__nv_bfloat16*>(v_cache_bf16),
        reinterpret_cast<__nv_bfloat16*>(idx_k_cache_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(idx_k_in_bf16),
        past_len, S, head_dim, idx_head_dim);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void nc_dsa_append_caches_dev_kernel(
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ idx_k_cache,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ idx_k_in,
    const int32_t* __restrict__ d_past_len, int S, int head_dim, int idx_head_dim)
{
    int t = blockIdx.x;
    if (t >= S) return;
    int pos = *d_past_len + t;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_cache[(size_t)pos * head_dim + d] = k_in[(size_t)t * head_dim + d];
        v_cache[(size_t)pos * head_dim + d] = v_in[(size_t)t * head_dim + d];
    }
    for (int d = threadIdx.x; d < idx_head_dim; d += blockDim.x) {
        idx_k_cache[(size_t)pos * idx_head_dim + d] = idx_k_in[(size_t)t * idx_head_dim + d];
    }
}

extern "C" int nemochonk_dsa_append_caches_dev_bf16(
    void* k_cache_bf16, void* v_cache_bf16, void* idx_k_cache_bf16,
    const void* k_in_bf16, const void* v_in_bf16, const void* idx_k_in_bf16,
    const int32_t* d_past_len, int S, int head_dim, int idx_head_dim)
{
    if (S <= 0) return 0;
    nc_dsa_append_caches_dev_kernel<<<S, 256, 0, nc_stream()>>>(
        reinterpret_cast<__nv_bfloat16*>(k_cache_bf16),
        reinterpret_cast<__nv_bfloat16*>(v_cache_bf16),
        reinterpret_cast<__nv_bfloat16*>(idx_k_cache_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(idx_k_in_bf16),
        d_past_len, S, head_dim, idx_head_dim);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Fast-path trivial fill when past_len + S <= topk
__global__ void nc_dsa_topk_trivial_fill_kernel(int32_t* __restrict__ out, int S, int past_len, int topk) {
    int t = blockIdx.x;
    int valid = past_len + t + 1;
    int32_t* row = out + (size_t)t * topk;
    for (int i = threadIdx.x; i < topk; i += blockDim.x) {
        row[i] = (i < valid) ? i : -1;
    }
}

// Multi-query shared-K score kernel: tiles 8 queries per CTA so k_cache[j] is read ONCE
// from HBM across up to 8 queries (8x HBM traffic reduction for prefill and MTP-7!).
__global__ void nc_dsa_indexer_score_d128_qtile_kernel(
    const __nv_bfloat16* __restrict__ q_idx,   // [S, H_idx, 128]
    const __nv_bfloat16* __restrict__ w_raw,   // [S, H_idx]
    const __nv_bfloat16* __restrict__ k_cache, // [total_len, 128]
    float* __restrict__ scores,                // [S, stride_scores]
    int S, int past_len, int stride_scores, int n_heads, float w_scale)
{
    int t0 = blockIdx.y * 8;
    int t_cnt = min(8, S - t0);
    if (t_cnt <= 0) return;
    int max_valid = past_len + t0 + t_cnt;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 8 + warp;

    // 8 queries x 4 heads x 128 BF16 = 8 KiB shared memory (fits effortlessly!)
    __shared__ __nv_bfloat16 s_q[8][4][128];
    __shared__ float s_w[8][4];
    int total_w = t_cnt * n_heads;
    if (threadIdx.x < total_w) {
        int dt = threadIdx.x / n_heads;
        int h = threadIdx.x - dt * n_heads;
        s_w[dt][h] = __bfloat162float(w_raw[(size_t)(t0 + dt) * n_heads + h]) * w_scale;
    }
    int total_q = t_cnt * n_heads * 128;
    const __nv_bfloat16* q_base = q_idx + (size_t)t0 * n_heads * 128;
    for (int idx = threadIdx.x; idx < total_q; idx += blockDim.x) {
        int dt = idx / (n_heads * 128);
        int rem = idx - dt * (n_heads * 128);
        s_q[dt][rem >> 7][rem & 127] = q_base[idx];
    }
    __syncthreads();

    if (j >= max_valid) return;
    const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_cache + (size_t)j * 128) + lane);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
    float2 k0 = __bfloat1622float2(kb[0]);
    float2 k1 = __bfloat1622float2(kb[1]);

    int col = lane * 4;
    for (int dt = 0; dt < t_cnt; ++dt) {
        if (j >= past_len + t0 + dt + 1) continue;
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h >= n_heads) break;
            const uint2 qu = *reinterpret_cast<const uint2*>(&s_q[dt][h][col]);
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
            float2 q0 = __bfloat1622float2(qb[0]);
            float2 q1 = __bfloat1622float2(qb[1]);
            float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q1.x, k1.x, q1.y * k1.y)));
            dot = nc_warp_reduce_sum(dot);
            if (lane == 0) total = fmaf(s_w[dt][h], fmaxf(0.0f, dot), total);
        }
        if (lane == 0) {
            scores[(size_t)(t0 + dt) * stride_scores + j] = total;
        }
    }
}

// Score kernel: 8 warps/block, each warp scores 1 key j across d=128 (4 BF16s/lane via uint2)
__global__ void nc_dsa_indexer_score_d128_kernel(
    const __nv_bfloat16* __restrict__ q_idx,   // [S, H_idx, 128]
    const __nv_bfloat16* __restrict__ w_raw,   // [S, H_idx]
    const __nv_bfloat16* __restrict__ k_cache, // [total_len, 128]
    float* __restrict__ scores,                // [S, stride_scores]
    int past_len, int stride_scores, int n_heads, float w_scale)
{
    int t = blockIdx.y;
    int valid_len = past_len + t + 1;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 8 + warp;

    __shared__ float s_q[8][128]; // supports up to 8 indexer heads (Nano=4)
    __shared__ float s_w[8];
    if (threadIdx.x < n_heads) {
        s_w[threadIdx.x] = __bfloat162float(w_raw[(size_t)t * n_heads + threadIdx.x]) * w_scale;
    }
    const __nv_bfloat16* qt = q_idx + (size_t)t * n_heads * 128;
    for (int idx = threadIdx.x; idx < n_heads * 128; idx += blockDim.x) {
        s_q[idx >> 7][idx & 127] = __bfloat162float(qt[idx]);
    }
    __syncthreads();

    if (j >= valid_len) return;
    const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_cache + (size_t)j * 128) + lane);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
    float2 k0 = __bfloat1622float2(kb[0]);
    float2 k1 = __bfloat1622float2(kb[1]);

    int col = lane * 4;
    float total = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        float dot = fmaf(s_q[h][col + 0], k0.x,
                    fmaf(s_q[h][col + 1], k0.y,
                    fmaf(s_q[h][col + 2], k1.x, s_q[h][col + 3] * k1.y)));
        dot = nc_warp_reduce_sum(dot);
        if (lane == 0) {
            total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
    }
    if (lane == 0) {
        scores[(size_t)t * stride_scores + j] = total;
    }
}

// 4-pass 8-bit MSB radix select top-K per query t (works up to 1M+ context)
__global__ void nc_dsa_radix_topk_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ out,
    int past_len, int stride_scores, int topk)
{
    int t = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int valid_len = past_len + t + 1;
    int32_t* out_row = out + (size_t)t * topk;

    if (valid_len <= topk) {
        for (int i = tid; i < topk; i += 256) {
            out_row[i] = (i < valid_len) ? i : -1;
        }
        return;
    }

    const float* sc = scores + (size_t)t * stride_scores;
    __shared__ int s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ int s_out_cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = topk;
        s_out_cnt = 0;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        uint32_t mask_hi = (pass == 0) ? 0u : (~0u << (shift + 8));
        uint32_t pref = s_prefix;
        s_hist[tid] = 0;
        __syncthreads();

        for (int i = tid; i < valid_len; i += 256) {
            uint32_t key = nc_float_to_ordered_u32(__ldg(sc + i));
            if ((key & mask_hi) == pref) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem;
            int acc = 0;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                int c = s_hist[b];
                if (acc + c >= rem) {
                    chosen = b;
                    rem -= acc;
                    break;
                }
                acc += c;
            }
            s_prefix = pref | ((uint32_t)chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = s_prefix;
    // Emit strictly greater than threshold
    for (int i = tid; i < valid_len; i += 256) {
        uint32_t key = nc_float_to_ordered_u32(__ldg(sc + i));
        if (key > thresh) {
            int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < topk) out_row[pos] = i;
        }
    }
    __syncthreads();
    // Emit ties == threshold up to topk
    for (int i = tid; i < valid_len; i += 256) {
        uint32_t key = nc_float_to_ordered_u32(__ldg(sc + i));
        if (key == thresh) {
            int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < topk) out_row[pos] = i;
        }
    }
}

extern "C" int nemochonk_dsa_indexer_topk_bf16(
    const void* q_idx_bf16, const void* weights_raw_bf16, const void* k_idx_cache_bf16,
    int32_t* topk_indices_out, float* scratch_scores_f32,
    int S, int past_len, int n_heads, int head_dim, int topk)
{
    if (S <= 0) return 0;
    int max_valid = past_len + S;
    if (max_valid <= topk) {
        nc_dsa_topk_trivial_fill_kernel<<<S, 256, 0, nc_stream()>>>(topk_indices_out, S, past_len, topk);
        NC_CHECK_RET(cudaGetLastError());
        return 0;
    }
    if (head_dim != 128 || n_heads > 8) {
        fprintf(stderr, "nemochonk_dsa_indexer_topk_bf16: unsupported head_dim=%d n_heads=%d\n", head_dim, n_heads);
        return -1;
    }
    float w_scale = rsqrtf((float)head_dim) * rsqrtf((float)n_heads);
    if (n_heads <= 4 && S >= 2) {
        dim3 score_grid((max_valid + 7) / 8, (S + 7) / 8);
        nc_dsa_indexer_score_d128_qtile_kernel<<<score_grid, 256, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_idx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_idx_cache_bf16),
            scratch_scores_f32, S, past_len, max_valid, n_heads, w_scale);
    } else {
        dim3 score_grid((max_valid + 7) / 8, S);
        nc_dsa_indexer_score_d128_kernel<<<score_grid, 256, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_idx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_idx_cache_bf16),
            scratch_scores_f32, past_len, max_valid, n_heads, w_scale);
    }
    NC_CHECK_RET(cudaGetLastError());

    nc_dsa_radix_topk_kernel<<<S, 256, 0, nc_stream()>>>(
        scratch_scores_f32, topk_indices_out, past_len, max_valid, topk);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Graph-safe fixed-grid persistent score + radix top-K reading past_len from device memory
__global__ void nc_dsa_indexer_score_d128_dev_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_raw,
    const __nv_bfloat16* __restrict__ k_cache,
    float* __restrict__ scores,
    const int32_t* __restrict__ d_past_len, int stride_scores, int n_heads, int topk, float w_scale)
{
    int t = blockIdx.y;
    int valid_len = *d_past_len + t + 1;
    if (valid_len <= topk) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    __shared__ float s_q[8][128];
    __shared__ float s_w[8];
    if (threadIdx.x < n_heads) {
        s_w[threadIdx.x] = __bfloat162float(w_raw[(size_t)t * n_heads + threadIdx.x]) * w_scale;
    }
    const __nv_bfloat16* qt = q_idx + (size_t)t * n_heads * 128;
    for (int idx = threadIdx.x; idx < n_heads * 128; idx += blockDim.x) {
        s_q[idx >> 7][idx & 127] = __bfloat162float(qt[idx]);
    }
    __syncthreads();

    int col = lane * 4;
    int step = gridDim.x * 8;
    for (int j = blockIdx.x * 8 + warp; j < valid_len; j += step) {
        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_cache + (size_t)j * 128) + lane);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
        float2 k0 = __bfloat1622float2(kb[0]);
        float2 k1 = __bfloat1622float2(kb[1]);

        float total = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            float dot = fmaf(s_q[h][col + 0], k0.x,
                        fmaf(s_q[h][col + 1], k0.y,
                        fmaf(s_q[h][col + 2], k1.x, s_q[h][col + 3] * k1.y)));
            dot = nc_warp_reduce_sum(dot);
            if (lane == 0) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
        if (lane == 0) {
            scores[(size_t)t * stride_scores + j] = total;
        }
    }
}

__global__ void nc_dsa_radix_topk_dev_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ out,
    const int32_t* __restrict__ d_past_len, int stride_scores, int topk)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int valid_len = *d_past_len + t + 1;
    int32_t* out_row = out + (size_t)t * topk;

    if (valid_len <= topk) {
        for (int i = tid; i < topk; i += 256) {
            out_row[i] = (i < valid_len) ? i : -1;
        }
        return;
    }

    const float* sc = scores + (size_t)t * stride_scores;
    __shared__ int s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ int s_out_cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = topk;
        s_out_cnt = 0;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        uint32_t mask_hi = (pass == 0) ? 0u : (~0u << (shift + 8));
        uint32_t pref = s_prefix;
        s_hist[tid] = 0;
        __syncthreads();

        for (int i = tid; i < valid_len; i += 256) {
            uint32_t key = nc_float_to_ordered_u32(__ldg(sc + i));
            if ((key & mask_hi) == pref) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem;
            int acc = 0;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                int c = s_hist[b];
                if (acc + c >= rem) {
                    chosen = b;
                    rem -= acc;
                    break;
                }
                acc += c;
            }
            s_prefix = pref | ((uint32_t)chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = s_prefix;
    for (int i = tid; i < valid_len; i += 256) {
        uint32_t key = nc_float_to_ordered_u32(__ldg(sc + i));
        if (key > thresh) {
            int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < topk) out_row[pos] = i;
        }
    }
    __syncthreads();
    for (int i = tid; i < valid_len; i += 256) {
        uint32_t key = nc_float_to_ordered_u32(__ldg(sc + i));
        if (key == thresh) {
            int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < topk) out_row[pos] = i;
        }
    }
}

// Graph-safe shared-K persistent score kernel for S <= 8 (reads k_cache ONCE across all S queries!)
__global__ void nc_dsa_indexer_score_d128_dev_sharedk_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_raw,
    const __nv_bfloat16* __restrict__ k_cache,
    float* __restrict__ scores,
    int S, const int32_t* __restrict__ d_past_len, int stride_scores, int n_heads, int topk, float w_scale)
{
    int past_len = *d_past_len;
    int max_valid = past_len + S;
    if (max_valid <= topk) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    __shared__ __nv_bfloat16 s_q[8][4][128];
    __shared__ float s_w[8][4];
    int total_w = S * n_heads;
    if (threadIdx.x < total_w) {
        int t = threadIdx.x / n_heads;
        int h = threadIdx.x - t * n_heads;
        s_w[t][h] = __bfloat162float(w_raw[(size_t)t * n_heads + h]) * w_scale;
    }
    int total_q = S * n_heads * 128;
    for (int idx = threadIdx.x; idx < total_q; idx += blockDim.x) {
        int t = idx / (n_heads * 128);
        int rem = idx - t * (n_heads * 128);
        s_q[t][rem >> 7][rem & 127] = q_idx[idx];
    }
    __syncthreads();

    int col = lane * 4;
    int step = gridDim.x * 8;
    for (int j = blockIdx.x * 8 + warp; j < max_valid; j += step) {
        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_cache + (size_t)j * 128) + lane);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
        float2 k0 = __bfloat1622float2(kb[0]);
        float2 k1 = __bfloat1622float2(kb[1]);

        for (int t = 0; t < S; ++t) {
            if (j >= past_len + t + 1) continue;
            float total = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                if (h >= n_heads) break;
                const uint2 qu = *reinterpret_cast<const uint2*>(&s_q[t][h][col]);
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
                float2 q0 = __bfloat1622float2(qb[0]);
                float2 q1 = __bfloat1622float2(qb[1]);
                float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q1.x, k1.x, q1.y * k1.y)));
                dot = nc_warp_reduce_sum(dot);
                if (lane == 0) total = fmaf(s_w[t][h], fmaxf(0.0f, dot), total);
            }
            if (lane == 0) {
                scores[(size_t)t * stride_scores + j] = total;
            }
        }
    }
}

extern "C" int nemochonk_dsa_indexer_topk_dev_bf16(
    const void* q_idx_bf16, const void* weights_raw_bf16, const void* k_idx_cache_bf16,
    int32_t* topk_indices_out, float* scratch_scores_f32,
    int S, const int32_t* d_past_len, int stride_scores, int n_heads, int head_dim, int topk)
{
    if (S <= 0) return 0;
    if (head_dim != 128 || n_heads > 8) {
        fprintf(stderr, "nemochonk_dsa_indexer_topk_dev_bf16: unsupported head_dim=%d n_heads=%d\n", head_dim, n_heads);
        return -1;
    }
    float w_scale = rsqrtf((float)head_dim) * rsqrtf((float)n_heads);
    if (S >= 2 && S <= 8 && n_heads <= 4) {
        nc_dsa_indexer_score_d128_dev_sharedk_kernel<<<256, 256, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_idx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_idx_cache_bf16),
            scratch_scores_f32, S, d_past_len, stride_scores, n_heads, topk, w_scale);
    } else {
        dim3 score_grid(256, S);
        nc_dsa_indexer_score_d128_dev_kernel<<<score_grid, 256, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_idx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_idx_cache_bf16),
            scratch_scores_f32, d_past_len, stride_scores, n_heads, topk, w_scale);
    }
    NC_CHECK_RET(cudaGetLastError());

    nc_dsa_radix_topk_dev_kernel<<<S, 256, 0, nc_stream()>>>(
        scratch_scores_f32, topk_indices_out, d_past_len, stride_scores, topk);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Sparse MQA Attention for head_dim=256:
// Grid: dim3(S, n_heads), 128 threads/block (4 warps).
// Each lane holds 8 elements of Q and acc[8] (256/32=8). Each warp strides topk by 4,
// loading K and V with single 128-bit uint4 loads! Online softmax merged across 4 warps.
__global__ void nc_sparse_mqa_d256_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int n_heads, int topk, float scale)
{
    int t = blockIdx.x;
    int h = blockIdx.y;
    int warp = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31; // 0..31 -> 8 dims/lane

    const uint4 qu = __ldg(reinterpret_cast<const uint4*>(q + ((size_t)t * n_heads + h) * 256) + lane);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
    float qr[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(qb[i]);
        qr[2 * i] = f.x * scale;
        qr[2 * i + 1] = f.y * scale;
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int32_t* idxs = topk_indices + (size_t)t * topk;
    for (int ki = warp; ki < topk; ki += 4) {
        int32_t j = __ldg(idxs + ki);
        if (j < 0) continue;

        const uint4 ku = __ldg(reinterpret_cast<const uint4*>(k_cache + (size_t)j * 256) + lane);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = __bfloat1622float2(kb[i]);
            dot = fmaf(qr[2 * i], kf.x, fmaf(qr[2 * i + 1], kf.y, dot));
        }
        float logit = __shfl_sync(0xffffffffu, nc_warp_reduce_sum(dot), 0);

        float m_new = fmaxf(m_w, logit);
        float alpha = expf(m_w - m_new);
        float p = expf(logit - m_new);
        l_w = fmaf(l_w, alpha, p);
        m_w = m_new;

        const uint4 vu = __ldg(reinterpret_cast<const uint4*>(v_cache + (size_t)j * 256) + lane);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vu);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 vf = __bfloat1622float2(vb[i]);
            acc[2 * i]     = fmaf(acc[2 * i],     alpha, p * vf.x);
            acc[2 * i + 1] = fmaf(acc[2 * i + 1], alpha, p * vf.y);
        }
    }

    // Merge 4 warps via shared memory
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[warp][lane * 8 + i] = acc[i];
    }
    __syncthreads();

    if (warp == 0) {
        float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_all) : 0.0f;
        float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_all) : 0.0f;
        float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_all) : 0.0f;
        float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_all) : 0.0f;
        float l_all = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        uint4 ou;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ou);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d0 = lane * 8 + 2 * i;
            int d1 = d0 + 1;
            float v0 = (w0 * s_acc[0][d0] + w1 * s_acc[1][d0] + w2 * s_acc[2][d0] + w3 * s_acc[3][d0]) * inv_l;
            float v1 = (w0 * s_acc[0][d1] + w1 * s_acc[1][d1] + w2 * s_acc[2][d1] + w3 * s_acc[3][d1]) * inv_l;
            ob[i] = __floats2bfloat162_rn(v0, v1);
        }
        reinterpret_cast<uint4*>(out + ((size_t)t * n_heads + h) * 256)[lane] = ou;
    }
}

// Split-K Sparse MQA Attention for head_dim=256 when S <= 4 (8 splits -> 128 CTAs at S=1!)
static constexpr int NC_MQA_SPLITS = 8;

__global__ void nc_sparse_mqa_d256_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf, // [S, n_heads, 8, 258] (m, l, acc[256])
    int n_heads, int topk, float scale)
{
    int t = blockIdx.x;
    int h = blockIdx.y;
    int sp = blockIdx.z;
    int warp = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31; // 0..31 -> 8 dims/lane

    const uint4 qu = __ldg(reinterpret_cast<const uint4*>(q + ((size_t)t * n_heads + h) * 256) + lane);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
    float qr[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(qb[i]);
        qr[2 * i] = f.x * scale;
        qr[2 * i + 1] = f.y * scale;
    }

    int chunk = (topk + NC_MQA_SPLITS - 1) / NC_MQA_SPLITS;
    int ki_start = sp * chunk;
    int ki_end = min(topk, ki_start + chunk);

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int32_t* idxs = topk_indices + (size_t)t * topk;
    for (int ki = ki_start + warp; ki < ki_end; ki += 4) {
        int32_t j = __ldg(idxs + ki);
        if (j < 0) continue;

        const uint4 ku = __ldg(reinterpret_cast<const uint4*>(k_cache + (size_t)j * 256) + lane);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = __bfloat1622float2(kb[i]);
            dot = fmaf(qr[2 * i], kf.x, fmaf(qr[2 * i + 1], kf.y, dot));
        }
        float logit = __shfl_sync(0xffffffffu, nc_warp_reduce_sum(dot), 0);

        float m_new = fmaxf(m_w, logit);
        float alpha = expf(m_w - m_new);
        float p = expf(logit - m_new);
        l_w = fmaf(l_w, alpha, p);
        m_w = m_new;

        const uint4 vu = __ldg(reinterpret_cast<const uint4*>(v_cache + (size_t)j * 256) + lane);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vu);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 vf = __bfloat1622float2(vb[i]);
            acc[2 * i]     = fmaf(acc[2 * i],     alpha, p * vf.x);
            acc[2 * i + 1] = fmaf(acc[2 * i + 1], alpha, p * vf.y);
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];
    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[warp][lane * 8 + i] = acc[i];
    }
    __syncthreads();

    if (warp == 0) {
        float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_all) : 0.0f;
        float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_all) : 0.0f;
        float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_all) : 0.0f;
        float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_all) : 0.0f;
        float l_all = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];

        float* dst = split_buf + (((size_t)t * n_heads + h) * NC_MQA_SPLITS + sp) * 258;
        if (lane == 0) {
            dst[0] = m_all;
            dst[1] = l_all;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            dst[2 + d] = w0 * s_acc[0][d] + w1 * s_acc[1][d] + w2 * s_acc[2][d] + w3 * s_acc[3][d];
        }
    }
}

__global__ void nc_sparse_mqa_d256_merge_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads)
{
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x; // 0..31 -> 8 dims/lane
    const float* base = split_buf + ((size_t)t * n_heads + h) * NC_MQA_SPLITS * 258;

    float m_all = -FLT_MAX;
    float ms[NC_MQA_SPLITS], ls[NC_MQA_SPLITS];
    #pragma unroll
    for (int sp = 0; sp < NC_MQA_SPLITS; ++sp) {
        ms[sp] = base[sp * 258 + 0];
        ls[sp] = base[sp * 258 + 1];
        if (ls[sp] > 0.0f) m_all = fmaxf(m_all, ms[sp]);
    }
    float ws[NC_MQA_SPLITS];
    float l_all = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < NC_MQA_SPLITS; ++sp) {
        ws[sp] = (ls[sp] > 0.0f) ? expf(ms[sp] - m_all) : 0.0f;
        l_all += ws[sp] * ls[sp];
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

    uint4 ou;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ou);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d0 = lane * 8 + 2 * i;
        int d1 = d0 + 1;
        float v0 = 0.0f, v1 = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < NC_MQA_SPLITS; ++sp) {
            if (ws[sp] > 0.0f) {
                v0 = fmaf(ws[sp], base[sp * 258 + 2 + d0], v0);
                v1 = fmaf(ws[sp], base[sp * 258 + 2 + d1], v1);
            }
        }
        ob[i] = __floats2bfloat162_rn(v0 * inv_l, v1 * inv_l);
    }
    reinterpret_cast<uint4*>(out + ((size_t)t * n_heads + h) * 256)[lane] = ou;
}

extern "C" int nemochonk_sparse_mqa_attn_bf16(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    const int32_t* topk_indices, void* out_bf16, float* split_scratch_f32,
    int S, int n_heads, int head_dim, int topk, float scale)
{
    if (S <= 0 || n_heads <= 0) return 0;
    if (head_dim != 256) {
        fprintf(stderr, "nemochonk_sparse_mqa_attn_bf16: unsupported head_dim=%d (expected 256)\n", head_dim);
        return -1;
    }
    if (S <= 16 && split_scratch_f32 != nullptr && topk >= 256) {
        dim3 g_sk(S, n_heads, NC_MQA_SPLITS);
        nc_sparse_mqa_d256_splitk_kernel<<<g_sk, 128, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_cache_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_cache_bf16),
            topk_indices, split_scratch_f32, n_heads, topk, scale);
        NC_CHECK_RET(cudaGetLastError());

        dim3 g_m(S, n_heads);
        nc_sparse_mqa_d256_merge_kernel<<<g_m, 32, 0, nc_stream()>>>(
            split_scratch_f32, reinterpret_cast<__nv_bfloat16*>(out_bf16), n_heads);
        NC_CHECK_RET(cudaGetLastError());
        return 0;
    }
    dim3 grid(S, n_heads);
    nc_sparse_mqa_d256_kernel<<<grid, 128, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_cache_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_cache_bf16),
        topk_indices,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        n_heads, topk, scale);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 6. Native Packed-MXFP4 2-Matrix Clamped-ReLU2 Latent MoE (SM 8.0 Optimized)
//    - Decode (S < 16):  128-bit uint4 vectorized W1 + parallel split-expert W2
//    - Prefill (S >= 16): Single-launch GPU-bucketed BF16 WMMA Tensor Core GEMM
// ============================================================================

// Zero-memory register-only OCP MX FP4 E2M1 decode (returns 2 * val in [-12, 12];
// caller folds 0.5f into the block UE8M0 scale once per 32 elements!).
// Eliminates SM 8.0 constant-cache serialization when 32 lanes have distinct nibbles.
static __device__ __forceinline__ float nc_fp4_to_f32_x2(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    uint32_t fbits = __float_as_uint((float)mag) | ((nib & 8u) << 28);
    return __uint_as_float(fbits);
}

static __device__ __forceinline__ float nc_dot8_u32_f32_x2(uint32_t word, const float* x) {
    float a = nc_fp4_to_f32_x2(word) * x[0];
    a = fmaf(nc_fp4_to_f32_x2(word >> 4),  x[1], a);
    a = fmaf(nc_fp4_to_f32_x2(word >> 8),  x[2], a);
    a = fmaf(nc_fp4_to_f32_x2(word >> 12), x[3], a);
    a = fmaf(nc_fp4_to_f32_x2(word >> 16), x[4], a);
    a = fmaf(nc_fp4_to_f32_x2(word >> 20), x[5], a);
    a = fmaf(nc_fp4_to_f32_x2(word >> 24), x[6], a);
    a = fmaf(nc_fp4_to_f32_x2(word >> 28), x[7], a);
    return a;
}

static __device__ __forceinline__ float nc_dot8_u32_bf16x8_x2(uint32_t word, uint4 xu) {
    // Fast exact-zero skip for clamped_relu2 sparsity (~80%+ zeros in W2 input!)
    if ((xu.x | xu.y | xu.z | xu.w) == 0u) return 0.0f;
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
    float2 f0 = __bfloat1622float2(xb[0]);
    float2 f1 = __bfloat1622float2(xb[1]);
    float2 f2 = __bfloat1622float2(xb[2]);
    float2 f3 = __bfloat1622float2(xb[3]);
    float a = nc_fp4_to_f32_x2(word) * f0.x;
    a = fmaf(nc_fp4_to_f32_x2(word >> 4),  f0.y, a);
    a = fmaf(nc_fp4_to_f32_x2(word >> 8),  f1.x, a);
    a = fmaf(nc_fp4_to_f32_x2(word >> 12), f1.y, a);
    a = fmaf(nc_fp4_to_f32_x2(word >> 16), f2.x, a);
    a = fmaf(nc_fp4_to_f32_x2(word >> 20), f2.y, a);
    a = fmaf(nc_fp4_to_f32_x2(word >> 24), f3.x, a);
    a = fmaf(nc_fp4_to_f32_x2(word >> 28), f3.y, a);
    return a;
}

static __device__ __forceinline__ void nc_dequant8_u32_to_bf162(uint32_t word, float half_sc, __nv_bfloat162* dst) {
    dst[0] = __floats2bfloat162_rn(nc_fp4_to_f32_x2(word)       * half_sc, nc_fp4_to_f32_x2(word >> 4)  * half_sc);
    dst[1] = __floats2bfloat162_rn(nc_fp4_to_f32_x2(word >> 8)  * half_sc, nc_fp4_to_f32_x2(word >> 12) * half_sc);
    dst[2] = __floats2bfloat162_rn(nc_fp4_to_f32_x2(word >> 16) * half_sc, nc_fp4_to_f32_x2(word >> 20) * half_sc);
    dst[3] = __floats2bfloat162_rn(nc_fp4_to_f32_x2(word >> 24) * half_sc, nc_fp4_to_f32_x2(word >> 28) * half_sc);
}

// --- Part A: Fast Vectorized uint4 Decode W1 & Parallel W2 (S < 16) ---

// 8 lanes per output row -> 4 rows/warp -> 16 rows per 128-thread CTA!
// For latent_dim=768 (24 MXFP4 blocks): each lane loads exactly 3 uint4s (100% coalesced!).
__global__ void nc_mxfp4_w1_vec_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ topk_idx,
    const uint8_t* const* __restrict__ w1_p_ptrs,
    const uint8_t* const* __restrict__ w1_s_ptrs,
    __nv_bfloat16* __restrict__ inter_out,
    int topk, int latent_dim, int inter_dim, float clamp_scale, float inv_scale)
{
    int tk = blockIdx.y;
    int t = tk / topk;
    int tid = threadIdx.x; // 0..127
    int warp = tid >> 5;
    int lane = tid & 31;
    int row_in_warp = lane >> 3; // 0..3
    int sub_lane = lane & 7;     // 0..7
    int row = blockIdx.x * 16 + warp * 4 + row_in_warp;

    extern __shared__ float s_x[];
    // Vectorized uint4 load of X[t, 0..latent_dim] (8 BF16s per thread)
    const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)t * latent_dim);
    int n_u4 = latent_dim >> 3;
    for (int i = tid; i < n_u4; i += 128) {
        uint4 v = __ldg(x4 + i);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(b[0]);
        float2 f1 = __bfloat1622float2(b[1]);
        float2 f2 = __bfloat1622float2(b[2]);
        float2 f3 = __bfloat1622float2(b[3]);
        int base = i * 8;
        s_x[base + 0] = f0.x; s_x[base + 1] = f0.y;
        s_x[base + 2] = f1.x; s_x[base + 3] = f1.y;
        s_x[base + 4] = f2.x; s_x[base + 5] = f2.y;
        s_x[base + 6] = f3.x; s_x[base + 7] = f3.y;
    }
    __syncthreads();

    if (row >= inter_dim) return;
    int e = topk_idx[tk];
    if (e < 0) {
        if (sub_lane == 0) inter_out[(size_t)tk * inter_dim + row] = __float2bfloat16(0.0f);
        return;
    }

    int n_blocks = latent_dim >> 5;
    const uint4* wp4 = reinterpret_cast<const uint4*>(w1_p_ptrs[e] + (size_t)row * (latent_dim >> 1));
    const uint8_t* ws = w1_s_ptrs[e] + (size_t)row * n_blocks;

    float acc = 0.0f;
    for (int b = sub_lane; b < n_blocks; b += 8) {
        float half_sc = 0.5f * nc_ue8m0_to_f32(__ldg(ws + b));
        uint4 pack = __ldg(wp4 + b);
        const float* xb = s_x + b * 32;
        float bsum = nc_dot8_u32_f32_x2(pack.x, xb)
                   + nc_dot8_u32_f32_x2(pack.y, xb + 8)
                   + nc_dot8_u32_f32_x2(pack.z, xb + 16)
                   + nc_dot8_u32_f32_x2(pack.w, xb + 24);
        acc = fmaf(half_sc, bsum, acc);
    }
    acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);

    if (sub_lane == 0) {
        float c = clamp_scale * tanhf(acc * inv_scale);
        float r = fmaxf(0.0f, c);
        inter_out[(size_t)tk * inter_dim + row] = __float2bfloat16(r * r);
    }
}

// Parallel split-expert W2: launches (latent_dim/8, S*topk) = 960 CTAs at S=1!
// 1 warp per output row; each lane owns inter_dim/1024 = 4 MXFP4 blocks (100% coalesced uint4!).
__global__ void nc_mxfp4_w2_vec_parallel_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const uint8_t* const* __restrict__ w2_p_ptrs,
    const uint8_t* const* __restrict__ w2_s_ptrs,
    float* __restrict__ partials_f32, // [S * topk, latent_dim]
    int latent_dim, int inter_dim)
{
    int tk = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= latent_dim) return;

    int e = topk_idx[tk];
    if (e < 0) {
        if (lane == 0) partials_f32[(size_t)tk * latent_dim + row] = 0.0f;
        return;
    }
    float ew = topk_w[tk];
    int n_blocks = inter_dim >> 5;
    const uint4* wp4 = reinterpret_cast<const uint4*>(w2_p_ptrs[e] + (size_t)row * (inter_dim >> 1));
    const uint8_t* ws = w2_s_ptrs[e] + (size_t)row * n_blocks;
    const uint4* x4 = reinterpret_cast<const uint4*>(inter + (size_t)tk * inter_dim);

    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        uint4 x0 = __ldg(x4 + b * 4 + 0);
        uint4 x1 = __ldg(x4 + b * 4 + 1);
        uint4 x2 = __ldg(x4 + b * 4 + 2);
        uint4 x3 = __ldg(x4 + b * 4 + 3);
        // Entire 32-element block zero -> skip W2 weight + scale HBM load completely!
        if (((x0.x | x0.y | x0.z | x0.w) | (x1.x | x1.y | x1.z | x1.w) |
             (x2.x | x2.y | x2.z | x2.w) | (x3.x | x3.y | x3.z | x3.w)) == 0u) {
            continue;
        }
        float half_sc = 0.5f * nc_ue8m0_to_f32(__ldg(ws + b));
        uint4 pack = __ldg(wp4 + b);
        float bsum = nc_dot8_u32_bf16x8_x2(pack.x, x0)
                   + nc_dot8_u32_bf16x8_x2(pack.y, x1)
                   + nc_dot8_u32_bf16x8_x2(pack.z, x2)
                   + nc_dot8_u32_bf16x8_x2(pack.w, x3);
        acc = fmaf(half_sc, bsum, acc);
    }
    acc = nc_warp_reduce_sum(acc);
    if (lane == 0) {
        partials_f32[(size_t)tk * latent_dim + row] = ew * acc;
    }
}

__global__ void nc_mxfp4_w2_reduce_kernel(
    const float* __restrict__ partials_f32,
    __nv_bfloat16* __restrict__ y_out,
    int S, int topk, int latent_dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * latent_dim;
    if (idx >= total) return;
    int t = idx / latent_dim;
    int d = idx - t * latent_dim;
    float sum = 0.0f;
    const float* base = partials_f32 + (size_t)t * topk * latent_dim + d;
    for (int k = 0; k < topk; ++k) {
        sum += base[(size_t)k * latent_dim];
    }
    y_out[idx] = __float2bfloat16(sum);
}

// --- Part B: Single-Launch GPU-Bucketed BF16 WMMA Tensor Core MXFP4 Prefill (S >= 16) ---

__global__ void nc_moe_build_tiles_kernel(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_w,
    int32_t* __restrict__ inv_perm,
    int32_t* __restrict__ tile_e,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_len,
    int32_t* __restrict__ d_num_tiles,
    int total_tk, int topk, int max_tile_m)
{
    int tid = threadIdx.x; // 0..511
    __shared__ int s_count[512];
    __shared__ int s_cur[512];

    s_count[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_tk; i += 512) {
        int e = topk_idx[i];
        if (e >= 0 && e < 512) atomicAdd(&s_count[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int nt = 0;
        for (int e = 0; e < 512; ++e) {
            int c = s_count[e];
            s_cur[e] = off;
            for (int s = 0; s < c; s += max_tile_m) {
                tile_e[nt] = e;
                tile_start[nt] = off + s;
                tile_len[nt] = (c - s < max_tile_m) ? (c - s) : max_tile_m;
                ++nt;
            }
            off += c;
        }
        *d_num_tiles = nt;
    }
    __syncthreads();

    for (int i = tid; i < total_tk; i += 512) {
        int e = topk_idx[i];
        if (e >= 0 && e < 512) {
            int pos = atomicAdd(&s_cur[e], 1);
            sorted_tok[pos] = i / topk;
            sorted_w[pos] = topk_w[i];
            inv_perm[i] = pos;
        } else {
            inv_perm[i] = -1;
        }
    }
}

// --- Part A2: Grouped Unique-Expert Vectorized MXFP4 for 2 <= S <= 15 (MTP Verify & B=2!) ---
// Reads each unique active MXFP4 expert ONCE from HBM across all tokens hitting it (up to 8/tile).
__global__ void nc_mxfp4_w1_grouped_small_s_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w1_p_ptrs,
    const uint8_t* const* __restrict__ w1_s_ptrs,
    __nv_bfloat16* __restrict__ inter_sorted,
    int latent_dim, int inter_dim, float clamp_scale, float inv_scale)
{
    int tile_id = blockIdx.y;
    if (tile_id >= *d_num_tiles) return;

    int tid = threadIdx.x; // 0..127
    int warp = tid >> 5;
    int lane = tid & 31;
    int row_in_warp = lane >> 3; // 0..3
    int sub_lane = lane & 7;     // 0..7
    int row = blockIdx.x * 16 + warp * 4 + row_in_warp;

    int e = tile_e[tile_id];
    int m_start = tile_start[tile_id];
    int m_len = tile_len[tile_id]; // 1..8

    extern __shared__ float s_x[]; // [m_len, latent_dim] (<= 8 * 768 * 4 = 24 KiB)
    int n_u4 = latent_dim >> 3;
    for (int m = 0; m < m_len; ++m) {
        int tok = sorted_tok[m_start + m];
        const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)tok * latent_dim);
        float* sm = s_x + (size_t)m * latent_dim;
        for (int i = tid; i < n_u4; i += 128) {
            uint4 v = __ldg(x4 + i);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
            float2 f0 = __bfloat1622float2(b[0]);
            float2 f1 = __bfloat1622float2(b[1]);
            float2 f2 = __bfloat1622float2(b[2]);
            float2 f3 = __bfloat1622float2(b[3]);
            int base = i * 8;
            sm[base + 0] = f0.x; sm[base + 1] = f0.y;
            sm[base + 2] = f1.x; sm[base + 3] = f1.y;
            sm[base + 4] = f2.x; sm[base + 5] = f2.y;
            sm[base + 6] = f3.x; sm[base + 7] = f3.y;
        }
    }
    __syncthreads();

    if (row >= inter_dim) return;
    int n_blocks = latent_dim >> 5;
    const uint4* wp4 = reinterpret_cast<const uint4*>(w1_p_ptrs[e] + (size_t)row * (latent_dim >> 1));
    const uint8_t* ws = w1_s_ptrs[e] + (size_t)row * n_blocks;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = sub_lane; b < n_blocks; b += 8) {
        float half_sc = 0.5f * nc_ue8m0_to_f32(__ldg(ws + b));
        uint4 pack = __ldg(wp4 + b);
        // Decode each 32-element MXFP4 weight block ONCE into registers, reuse across all m_len tokens!
        uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        float bsum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t w = words[wi];
            float d0 = nc_fp4_to_f32_x2(w);
            float d1 = nc_fp4_to_f32_x2(w >> 4);
            float d2 = nc_fp4_to_f32_x2(w >> 8);
            float d3 = nc_fp4_to_f32_x2(w >> 12);
            float d4 = nc_fp4_to_f32_x2(w >> 16);
            float d5 = nc_fp4_to_f32_x2(w >> 20);
            float d6 = nc_fp4_to_f32_x2(w >> 24);
            float d7 = nc_fp4_to_f32_x2(w >> 28);
            int xoff = b * 32 + wi * 8;
            for (int m = 0; m < m_len; ++m) {
                const float* xb = s_x + (size_t)m * latent_dim + xoff;
                bsum[m] = fmaf(d0, xb[0], fmaf(d1, xb[1], fmaf(d2, xb[2], fmaf(d3, xb[3],
                          fmaf(d4, xb[4], fmaf(d5, xb[5], fmaf(d6, xb[6], fmaf(d7, xb[7], bsum[m]))))))));
            }
        }
        for (int m = 0; m < m_len; ++m) {
            acc[m] = fmaf(half_sc, bsum[m], acc[m]);
        }
    }
    for (int m = 0; m < m_len; ++m) {
        float a = acc[m];
        a += __shfl_down_sync(0xffffffffu, a, 4, 8);
        a += __shfl_down_sync(0xffffffffu, a, 2, 8);
        a += __shfl_down_sync(0xffffffffu, a, 1, 8);
        if (sub_lane == 0) {
            float c = clamp_scale * tanhf(a * inv_scale);
            float r = fmaxf(0.0f, c);
            inter_sorted[(size_t)(m_start + m) * inter_dim + row] = __float2bfloat16(r * r);
        }
    }
}

__global__ void nc_mxfp4_w2_grouped_small_s_kernel(
    const __nv_bfloat16* __restrict__ inter_sorted,
    const float* __restrict__ sorted_w,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w2_p_ptrs,
    const uint8_t* const* __restrict__ w2_s_ptrs,
    float* __restrict__ y_sorted_f32,
    int latent_dim, int inter_dim)
{
    int tile_id = blockIdx.y;
    if (tile_id >= *d_num_tiles) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= latent_dim) return;

    int e = tile_e[tile_id];
    int m_start = tile_start[tile_id];
    int m_len = tile_len[tile_id]; // 1..8
    int n_blocks = inter_dim >> 5;
    const uint4* wp4 = reinterpret_cast<const uint4*>(w2_p_ptrs[e] + (size_t)row * (inter_dim >> 1));
    const uint8_t* ws = w2_s_ptrs[e] + (size_t)row * n_blocks;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = lane; b < n_blocks; b += 32) {
        uint32_t nz_mask = 0u;
        for (int m = 0; m < m_len; ++m) {
            const uint4* x4 = reinterpret_cast<const uint4*>(inter_sorted + (size_t)(m_start + m) * inter_dim);
            uint4 x0 = __ldg(x4 + b * 4 + 0);
            uint4 x1 = __ldg(x4 + b * 4 + 1);
            uint4 x2 = __ldg(x4 + b * 4 + 2);
            uint4 x3 = __ldg(x4 + b * 4 + 3);
            if (((x0.x | x0.y | x0.z | x0.w) | (x1.x | x1.y | x1.z | x1.w) |
                 (x2.x | x2.y | x2.z | x2.w) | (x3.x | x3.y | x3.z | x3.w)) != 0u) {
                nz_mask |= (1u << m);
            }
        }
        if (nz_mask == 0u) continue;
        float half_sc = 0.5f * nc_ue8m0_to_f32(__ldg(ws + b));
        uint4 pack = __ldg(wp4 + b);
        for (int m = 0; m < m_len; ++m) {
            if (!((nz_mask >> m) & 1u)) continue;
            const uint4* x4 = reinterpret_cast<const uint4*>(inter_sorted + (size_t)(m_start + m) * inter_dim);
            uint4 x0 = __ldg(x4 + b * 4 + 0);
            uint4 x1 = __ldg(x4 + b * 4 + 1);
            uint4 x2 = __ldg(x4 + b * 4 + 2);
            uint4 x3 = __ldg(x4 + b * 4 + 3);
            float bsum = nc_dot8_u32_bf16x8_x2(pack.x, x0)
                       + nc_dot8_u32_bf16x8_x2(pack.y, x1)
                       + nc_dot8_u32_bf16x8_x2(pack.z, x2)
                       + nc_dot8_u32_bf16x8_x2(pack.w, x3);
            acc[m] = fmaf(half_sc, bsum, acc[m]);
        }
    }
    for (int m = 0; m < m_len; ++m) {
        float a = nc_warp_reduce_sum(acc[m]);
        if (lane == 0) {
            y_sorted_f32[(size_t)(m_start + m) * latent_dim + row] = sorted_w[m_start + m] * a;
        }
    }
}

// Grouped W1 WMMA Tensor Core kernel: CTA = 16 tokens x 64 N-rows, TK = 32 (1 MXFP4 block)
__global__ void nc_mxfp4_grouped_w1_wmma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w1_p_ptrs,
    const uint8_t* const* __restrict__ w1_s_ptrs,
    __nv_bfloat16* __restrict__ inter_sorted,
    int latent_dim, int inter_dim, float clamp_scale, float inv_scale)
{
    int tile_id = blockIdx.y;
    if (tile_id >= *d_num_tiles) return;

    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int e = tile_e[tile_id];
    int m_start = tile_start[tile_id];
    int m_len = tile_len[tile_id];
    int n0 = blockIdx.x * 64;

    __shared__ __align__(16) __nv_bfloat16 s_A[16][32];
    __shared__ __align__(16) __nv_bfloat16 s_B[64][32];
    __shared__ __align__(16) float s_C[16][64];
    __shared__ int s_tok[16];

    if (tid < 16) {
        s_tok[tid] = (tid < m_len) ? sorted_tok[m_start + tid] : -1;
    }
    __syncthreads();

    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    int n_blocks = latent_dim >> 5;
    int half_k = latent_dim >> 1;
    const uint8_t* wp_e = w1_p_ptrs[e];
    const uint8_t* ws_e = w1_s_ptrs[e];

    int r_b = tid >> 1;    // 0..63
    int half_b = tid & 1;  // 0 or 1 (16 elements per thread)
    int n_row = n0 + r_b;

    for (int b = 0; b < n_blocks; ++b) {
        // 1. Load s_A[16][32] via 64 uint4 loads (threads 0..63)
        if (tid < 64) {
            int m = tid >> 2;
            int c4 = tid & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            int tok = s_tok[m];
            if (tok >= 0) {
                val = __ldg(reinterpret_cast<const uint4*>(X + (size_t)tok * latent_dim + b * 32) + c4);
            }
            reinterpret_cast<uint4*>(&s_A[m][0])[c4] = val;
        }
        // 2. Load & dequant s_B[64][32] (128 threads x 16 FP4 elements = 2048 elems)
        {
            float half_sc = 0.5f * nc_ue8m0_to_f32(__ldg(ws_e + (size_t)n_row * n_blocks + b));
            uint2 pack2 = __ldg(reinterpret_cast<const uint2*>(wp_e + (size_t)n_row * half_k + b * 16) + half_b);
            __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&s_B[r_b][half_b * 16]);
            nc_dequant8_u32_to_bf162(pack2.x, half_sc, dst);
            nc_dequant8_u32_to_bf162(pack2.y, half_sc, dst + 4);
        }
        __syncthreads();

        // 3. 2x WMMA 16x16x16 per warp
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a0, a1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b0, b1;
        wmma::load_matrix_sync(a0, &s_A[0][0], 32);
        wmma::load_matrix_sync(b0, &s_B[warp * 16][0], 32);
        wmma::mma_sync(acc, a0, b0, acc);
        wmma::load_matrix_sync(a1, &s_A[0][16], 32);
        wmma::load_matrix_sync(b1, &s_B[warp * 16][16], 32);
        wmma::mma_sync(acc, a1, b1, acc);
        __syncthreads();
    }

    wmma::store_matrix_sync(&s_C[0][warp * 16], acc, 64, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < m_len * 64; idx += 128) {
        int m = idx >> 6;
        int n = idx & 63;
        float c = clamp_scale * tanhf(s_C[m][n] * inv_scale);
        float r = fmaxf(0.0f, c);
        inter_sorted[(size_t)(m_start + m) * inter_dim + n0 + n] = __float2bfloat16(r * r);
    }
}

// Grouped W2 WMMA Tensor Core kernel: CTA = 16 tokens x 64 N-rows, TK = 32 (1 MXFP4 block)
__global__ void nc_mxfp4_grouped_w2_wmma_kernel(
    const __nv_bfloat16* __restrict__ inter_sorted,
    const float* __restrict__ sorted_w,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w2_p_ptrs,
    const uint8_t* const* __restrict__ w2_s_ptrs,
    float* __restrict__ y_sorted_f32,
    int latent_dim, int inter_dim)
{
    int tile_id = blockIdx.y;
    if (tile_id >= *d_num_tiles) return;

    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int e = tile_e[tile_id];
    int m_start = tile_start[tile_id];
    int m_len = tile_len[tile_id];
    int n0 = blockIdx.x * 64;

    __shared__ __align__(16) __nv_bfloat16 s_A[16][32];
    __shared__ __align__(16) __nv_bfloat16 s_B[64][32];
    __shared__ __align__(16) float s_C[16][64];
    __shared__ float s_w[16];

    if (tid < 16) {
        s_w[tid] = (tid < m_len) ? sorted_w[m_start + tid] : 0.0f;
    }
    __syncthreads();

    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    int n_blocks = inter_dim >> 5;
    int half_k = inter_dim >> 1;
    const uint8_t* wp_e = w2_p_ptrs[e];
    const uint8_t* ws_e = w2_s_ptrs[e];

    int r_b = tid >> 1;    // 0..63
    int half_b = tid & 1;  // 0 or 1
    int n_row = n0 + r_b;

    for (int b = 0; b < n_blocks; ++b) {
        // 1. Load s_A[16][32] contiguously from inter_sorted
        if (tid < 64) {
            int m = tid >> 2;
            int c4 = tid & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (m < m_len) {
                val = __ldg(reinterpret_cast<const uint4*>(inter_sorted + (size_t)(m_start + m) * inter_dim + b * 32) + c4);
            }
            reinterpret_cast<uint4*>(&s_A[m][0])[c4] = val;
        }
        // 2. Load & dequant s_B[64][32]
        {
            float half_sc = 0.5f * nc_ue8m0_to_f32(__ldg(ws_e + (size_t)n_row * n_blocks + b));
            uint2 pack2 = __ldg(reinterpret_cast<const uint2*>(wp_e + (size_t)n_row * half_k + b * 16) + half_b);
            __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&s_B[r_b][half_b * 16]);
            nc_dequant8_u32_to_bf162(pack2.x, half_sc, dst);
            nc_dequant8_u32_to_bf162(pack2.y, half_sc, dst + 4);
        }
        __syncthreads();

        // 3. 2x WMMA 16x16x16 per warp
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a0, a1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b0, b1;
        wmma::load_matrix_sync(a0, &s_A[0][0], 32);
        wmma::load_matrix_sync(b0, &s_B[warp * 16][0], 32);
        wmma::mma_sync(acc, a0, b0, acc);
        wmma::load_matrix_sync(a1, &s_A[0][16], 32);
        wmma::load_matrix_sync(b1, &s_B[warp * 16][16], 32);
        wmma::mma_sync(acc, a1, b1, acc);
        __syncthreads();
    }

    wmma::store_matrix_sync(&s_C[0][warp * 16], acc, 64, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < m_len * 64; idx += 128) {
        int m = idx >> 6;
        int n = idx & 63;
        y_sorted_f32[(size_t)(m_start + m) * latent_dim + n0 + n] = s_w[m] * s_C[m][n];
    }
}

__global__ void nc_moe_unsort_reduce_kernel(
    const float* __restrict__ y_sorted_f32,
    const int32_t* __restrict__ inv_perm,
    __nv_bfloat16* __restrict__ y_out,
    int S, int topk, int latent_dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * latent_dim;
    if (idx >= total) return;
    int t = idx / latent_dim;
    int d = idx - t * latent_dim;
    float sum = 0.0f;
    const int32_t* inv_t = inv_perm + (size_t)t * topk;
    for (int k = 0; k < topk; ++k) {
        int pos = inv_t[k];
        if (pos >= 0) sum += y_sorted_f32[(size_t)pos * latent_dim + d];
    }
    y_out[idx] = __float2bfloat16(sum);
}

extern "C" int nemochonk_moe_mxfp4_clamped_relu2_bf16(
    const void* x_bf16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    const uint8_t* const* d_w1_p_ptrs,
    const uint8_t* const* d_w1_s_ptrs,
    const uint8_t* const* d_w2_p_ptrs,
    const uint8_t* const* d_w2_s_ptrs,
    void* scratch_inter_bf16,
    float* scratch_partials_f32,
    int32_t* scratch_meta_i32,
    void* y_bf16,
    int S, int topk, int latent_dim, int inter_dim, float clamp_scale)
{
    if (S <= 0 || topk <= 0) return 0;
    if ((latent_dim & 31) != 0 || (inter_dim & 31) != 0) {
        fprintf(stderr, "nemochonk_moe_mxfp4: dims must be multiples of 32 (got %d, %d)\n", latent_dim, inter_dim);
        return -1;
    }

    // Prefill & medium-batch path (S >= 8): Single-launch GPU-bucketed BF16 WMMA Tensor Core GEMM!
    if (S >= 8 && (latent_dim & 63) == 0 && (inter_dim & 63) == 0 &&
        scratch_partials_f32 != nullptr && scratch_meta_i32 != nullptr) {
        int total_tk = S * topk;
        int max_tiles = (total_tk < (512 + total_tk / 16)) ? total_tk : (512 + total_tk / 16);

        int32_t* sorted_tok  = scratch_meta_i32;
        float*   sorted_w    = reinterpret_cast<float*>(scratch_meta_i32 + total_tk);
        int32_t* inv_perm    = scratch_meta_i32 + 2 * total_tk;
        int32_t* tile_e      = scratch_meta_i32 + 3 * total_tk;
        int32_t* tile_start  = scratch_meta_i32 + 4 * total_tk;
        int32_t* tile_len    = scratch_meta_i32 + 5 * total_tk;
        int32_t* d_num_tiles = scratch_meta_i32 + 6 * total_tk;

        nc_moe_build_tiles_kernel<<<1, 512, 0, nc_stream()>>>(
            d_topk_idx, d_topk_w, sorted_tok, sorted_w, inv_perm,
            tile_e, tile_start, tile_len, d_num_tiles, total_tk, topk, 16);
        NC_CHECK_RET(cudaGetLastError());

        dim3 g1(inter_dim / 64, max_tiles);
        nc_mxfp4_grouped_w1_wmma_kernel<<<g1, 128, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            sorted_tok, tile_e, tile_start, tile_len, d_num_tiles,
            d_w1_p_ptrs, d_w1_s_ptrs,
            reinterpret_cast<__nv_bfloat16*>(scratch_inter_bf16),
            latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale);
        NC_CHECK_RET(cudaGetLastError());

        dim3 g2(latent_dim / 64, max_tiles);
        nc_mxfp4_grouped_w2_wmma_kernel<<<g2, 128, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(scratch_inter_bf16),
            sorted_w, tile_e, tile_start, tile_len, d_num_tiles,
            d_w2_p_ptrs, d_w2_s_ptrs,
            scratch_partials_f32, latent_dim, inter_dim);
        NC_CHECK_RET(cudaGetLastError());

        int total_y = S * latent_dim;
        nc_moe_unsort_reduce_kernel<<<(total_y + 255) / 256, 256, 0, nc_stream()>>>(
            scratch_partials_f32, inv_perm,
            reinterpret_cast<__nv_bfloat16*>(y_bf16),
            S, topk, latent_dim);
        NC_CHECK_RET(cudaGetLastError());
        return 0;
    }

    // Grouped unique-expert path for 2 <= S <= 7 (MTP verify, 100% graph-safe!)
    if (S >= 2 && S < 8 && scratch_partials_f32 != nullptr && scratch_meta_i32 != nullptr) {
        int total_tk = S * topk;
        int32_t* sorted_tok  = scratch_meta_i32;
        float*   sorted_w    = reinterpret_cast<float*>(scratch_meta_i32 + total_tk);
        int32_t* inv_perm    = scratch_meta_i32 + 2 * total_tk;
        int32_t* tile_e      = scratch_meta_i32 + 3 * total_tk;
        int32_t* tile_start  = scratch_meta_i32 + 4 * total_tk;
        int32_t* tile_len    = scratch_meta_i32 + 5 * total_tk;
        int32_t* d_num_tiles = scratch_meta_i32 + 6 * total_tk;

        nc_moe_build_tiles_kernel<<<1, 512, 0, nc_stream()>>>(
            d_topk_idx, d_topk_w, sorted_tok, sorted_w, inv_perm,
            tile_e, tile_start, tile_len, d_num_tiles, total_tk, topk, 8);
        NC_CHECK_RET(cudaGetLastError());

        int max_m = (S < 8) ? S : 8;
        size_t smem1 = (size_t)max_m * latent_dim * sizeof(float);
        dim3 g1((inter_dim + 15) / 16, total_tk);
        nc_mxfp4_w1_grouped_small_s_kernel<<<g1, 128, smem1, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            sorted_tok, tile_e, tile_start, tile_len, d_num_tiles,
            d_w1_p_ptrs, d_w1_s_ptrs,
            reinterpret_cast<__nv_bfloat16*>(scratch_inter_bf16),
            latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale);
        NC_CHECK_RET(cudaGetLastError());

        dim3 g2((latent_dim + 7) / 8, total_tk);
        nc_mxfp4_w2_grouped_small_s_kernel<<<g2, 256, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(scratch_inter_bf16),
            sorted_w, tile_e, tile_start, tile_len, d_num_tiles,
            d_w2_p_ptrs, d_w2_s_ptrs,
            scratch_partials_f32, latent_dim, inter_dim);
        NC_CHECK_RET(cudaGetLastError());

        int total_y = S * latent_dim;
        nc_moe_unsort_reduce_kernel<<<(total_y + 255) / 256, 256, 0, nc_stream()>>>(
            scratch_partials_f32, inv_perm,
            reinterpret_cast<__nv_bfloat16*>(y_bf16),
            S, topk, latent_dim);
        NC_CHECK_RET(cudaGetLastError());
        return 0;
    }

    // Fast Decode path (S < 16): Vectorized uint4 W1 + parallel split-expert zero-skip W2!
    size_t smem1 = (size_t)latent_dim * sizeof(float);
    dim3 g1((inter_dim + 15) / 16, S * topk);
    nc_mxfp4_w1_vec_kernel<<<g1, 128, smem1, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        d_topk_idx, d_w1_p_ptrs, d_w1_s_ptrs,
        reinterpret_cast<__nv_bfloat16*>(scratch_inter_bf16),
        topk, latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale);
    NC_CHECK_RET(cudaGetLastError());

    dim3 g2((latent_dim + 7) / 8, S * topk);
    nc_mxfp4_w2_vec_parallel_kernel<<<g2, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(scratch_inter_bf16),
        d_topk_idx, d_topk_w, d_w2_p_ptrs, d_w2_s_ptrs,
        scratch_partials_f32, latent_dim, inter_dim);
    NC_CHECK_RET(cudaGetLastError());

    int total_y = S * latent_dim;
    nc_mxfp4_w2_reduce_kernel<<<(total_y + 255) / 256, 256, 0, nc_stream()>>>(
        scratch_partials_f32, reinterpret_cast<__nv_bfloat16*>(y_bf16),
        S, topk, latent_dim);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 7. Pixtral Vision ViT Kernels (GPU 0, BF16)
// ============================================================================

// Exact Pixtral 2D interleaved complex RoPE:
// freqs[k] = 1 / theta^(2k / D) for k = 0..D/2-1.
// Pair p in 0..D/4-1 uses row * freqs[2*p]; pair p in D/4..D/2-1 uses col * freqs[2*(p-D/4)+1].
__global__ void nc_vit_rope_2d_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    int ph, int pw, int n_heads, int head_dim, float theta)
{
    int tok = blockIdx.x;
    int h = blockIdx.y;
    int pair = threadIdx.x; // 0 .. head_dim/2 - 1
    int half_d = head_dim >> 1;
    if (pair >= half_d) return;

    int row = tok / pw;
    int col = tok - row * pw;
    int quarter_d = half_d >> 1;

    float pos;
    int freq_idx;
    if (pair < quarter_d) {
        pos = (float)row;
        freq_idx = 2 * pair;
    } else {
        pos = (float)col;
        freq_idx = 2 * (pair - quarter_d) + 1;
    }
    float angle = pos * powf(theta, -2.0f * (float)freq_idx / (float)head_dim);
    float cs, sn;
    sincosf(angle, &sn, &cs);

    size_t off = ((size_t)tok * n_heads + h) * head_dim + 2 * pair;
    float q0 = __bfloat162float(q[off]);
    float q1 = __bfloat162float(q[off + 1]);
    q[off]     = __float2bfloat16(q0 * cs - q1 * sn);
    q[off + 1] = __float2bfloat16(q0 * sn + q1 * cs);

    float k0 = __bfloat162float(k[off]);
    float k1 = __bfloat162float(k[off + 1]);
    k[off]     = __float2bfloat16(k0 * cs - k1 * sn);
    k[off + 1] = __float2bfloat16(k0 * sn + k1 * cs);
}

extern "C" int nemochonk_vit_rope_2d_bf16(
    void* q_bf16, void* k_bf16, int ph, int pw, int n_heads, int head_dim, float theta)
{
    int N = ph * pw;
    if (N <= 0 || n_heads <= 0) return 0;
    dim3 grid(N, n_heads);
    nc_vit_rope_2d_kernel<<<grid, head_dim / 2, 0, nc_stream()>>>(
        reinterpret_cast<__nv_bfloat16*>(q_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_bf16),
        ph, pw, n_heads, head_dim, theta);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Bidirectional MHA for ViT (head_dim=128):
// Grid: dim3(N, H), 128 threads/block (4 warps). Each lane owns 4 dims via uint2 loads.
__global__ void nc_vit_mha_d128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int N, int n_heads, float scale)
{
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int warp = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31; // 0..31 -> 4 dims/lane

    const uint2 qu = __ldg(reinterpret_cast<const uint2*>(q + ((size_t)qi * n_heads + h) * 128) + lane);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
    float2 qf0 = __bfloat1622float2(qb[0]);
    float2 qf1 = __bfloat1622float2(qb[1]);
    float q0 = qf0.x * scale, q1 = qf0.y * scale, q2 = qf1.x * scale, q3 = qf1.y * scale;

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;

    for (int kj = warp; kj < N; kj += 4) {
        size_t kv_base = ((size_t)kj * n_heads + h) * 128;
        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k + kv_base) + lane);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
        float2 kf0 = __bfloat1622float2(kb[0]);
        float2 kf1 = __bfloat1622float2(kb[1]);
        float dot = fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)));
        float logit = __shfl_sync(0xffffffffu, nc_warp_reduce_sum(dot), 0);

        float m_new = fmaxf(m_w, logit);
        float alpha = expf(m_w - m_new);
        float p = expf(logit - m_new);
        l_w = fmaf(l_w, alpha, p);
        m_w = m_new;

        const uint2 vu = __ldg(reinterpret_cast<const uint2*>(v + kv_base) + lane);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vu);
        float2 vf0 = __bfloat1622float2(vb[0]);
        float2 vf1 = __bfloat1622float2(vb[1]);
        a0 = fmaf(a0, alpha, p * vf0.x);
        a1 = fmaf(a1, alpha, p * vf0.y);
        a2 = fmaf(a2, alpha, p * vf1.x);
        a3 = fmaf(a3, alpha, p * vf1.y);
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][128];
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    s_acc[warp][lane * 4 + 0] = a0;
    s_acc[warp][lane * 4 + 1] = a1;
    s_acc[warp][lane * 4 + 2] = a2;
    s_acc[warp][lane * 4 + 3] = a3;
    __syncthreads();

    if (warp == 0) {
        float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = (s_l[0] > 0.f) ? expf(s_m[0] - m_all) : 0.f;
        float w1 = (s_l[1] > 0.f) ? expf(s_m[1] - m_all) : 0.f;
        float w2 = (s_l[2] > 0.f) ? expf(s_m[2] - m_all) : 0.f;
        float w3 = (s_l[3] > 0.f) ? expf(s_m[3] - m_all) : 0.f;
        float l_all = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
        float inv_l = (l_all > 0.f) ? (1.0f / l_all) : 0.f;

        int d0 = lane * 4;
        float o0 = (w0 * s_acc[0][d0 + 0] + w1 * s_acc[1][d0 + 0] + w2 * s_acc[2][d0 + 0] + w3 * s_acc[3][d0 + 0]) * inv_l;
        float o1 = (w0 * s_acc[0][d0 + 1] + w1 * s_acc[1][d0 + 1] + w2 * s_acc[2][d0 + 1] + w3 * s_acc[3][d0 + 1]) * inv_l;
        float o2 = (w0 * s_acc[0][d0 + 2] + w1 * s_acc[1][d0 + 2] + w2 * s_acc[2][d0 + 2] + w3 * s_acc[3][d0 + 2]) * inv_l;
        float o3 = (w0 * s_acc[0][d0 + 3] + w1 * s_acc[1][d0 + 3] + w2 * s_acc[2][d0 + 3] + w3 * s_acc[3][d0 + 3]) * inv_l;
        uint2 ou;
        reinterpret_cast<__nv_bfloat162*>(&ou)[0] = __floats2bfloat162_rn(o0, o1);
        reinterpret_cast<__nv_bfloat162*>(&ou)[1] = __floats2bfloat162_rn(o2, o3);
        reinterpret_cast<uint2*>(out + ((size_t)qi * n_heads + h) * 128)[lane] = ou;
    }
}

extern "C" int nemochonk_vit_mha_d128_bf16(
    const void* q_bf16, const void* k_bf16, const void* v_bf16, void* out_bf16,
    int N, int n_heads, float scale)
{
    if (N <= 0 || n_heads <= 0) return 0;
    dim3 grid(N, n_heads);
    nc_vit_mha_d128_kernel<<<grid, 128, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), N, n_heads, scale);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Exact Pixtral PatchMerger unfold permutation: [D, 2, 2] inner order!
// x: [ph * pw, D] -> out: [(ph/2) * (pw/2), D * 4]
__global__ void nc_patch_merger_unfold_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int ph, int pw, int D)
{
    int ht = ph >> 1;
    int wt = pw >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = ht * wt * D;
    if (idx >= total) return;
    int d = idx % D;
    int m = idx / D;
    int r = m / wt;
    int c = m - r * wt;

    int r0 = r * 2, c0 = c * 2;
    __nv_bfloat16* dst = out + (size_t)m * (4 * D) + (size_t)d * 4;
    dst[0] = x[(size_t)(r0 * pw + c0) * D + d];
    dst[1] = x[(size_t)(r0 * pw + (c0 + 1)) * D + d];
    dst[2] = x[(size_t)((r0 + 1) * pw + c0) * D + d];
    dst[3] = x[(size_t)((r0 + 1) * pw + (c0 + 1)) * D + d];
}

extern "C" int nemochonk_patch_merger_unfold_bf16(
    const void* x_bf16, void* out_bf16, int ph, int pw, int D)
{
    int total = (ph >> 1) * (pw >> 1) * D;
    if (total <= 0) return 0;
    nc_patch_merger_unfold_kernel<<<(total + 255) / 256, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), ph, pw, D);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void nc_gelu_tanh_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int n_elems)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float v = __bfloat162float(x[i]);
    float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    out[i] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
}

extern "C" int nemochonk_gelu_tanh_bf16(const void* x_bf16, void* out_bf16, int n_elems) {
    if (n_elems <= 0) return 0;
    nc_gelu_tanh_bf16_kernel<<<(n_elems + 255) / 256, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), n_elems);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void nc_scatter_img_embeds_kernel(
    __nv_bfloat16* __restrict__ emb,
    const __nv_bfloat16* __restrict__ img_embeds,
    const int32_t* __restrict__ img_idx,
    int S, int D)
{
    int t = blockIdx.x;
    if (t >= S) return;
    int src_row = img_idx[t];
    if (src_row < 0) return;
    __nv_bfloat16* dst = emb + (size_t)t * D;
    const __nv_bfloat16* src = img_embeds + (size_t)src_row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = src[d];
    }
}

extern "C" int nemochonk_scatter_img_embeds_bf16(
    void* emb_bf16, const void* img_embeds_bf16, const int32_t* d_img_idx, int S, int D)
{
    if (S <= 0 || D <= 0) return 0;
    nc_scatter_img_embeds_kernel<<<S, 256, 0, nc_stream()>>>(
        reinterpret_cast<__nv_bfloat16*>(emb_bf16),
        reinterpret_cast<const __nv_bfloat16*>(img_embeds_bf16),
        d_img_idx, S, D);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 8. Fused LM-Head Argmax (INT8 W8A16 for MTP Drafting & Exact BF16 for Target)
//    + Vectorized Split Kernels for Fused GDP/DSA Projections
// ============================================================================

__global__ void nc_quantize_bf16_to_i8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    int8_t* __restrict__ w_i8,
    float* __restrict__ scales_f32,
    int N, int K)
{
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const __nv_bfloat16* src = w_bf16 + (size_t)row * K;
    float mx = 0.0f;
    for (int c = tid; c < K; c += blockDim.x) {
        mx = fmaxf(mx, fabsf(__bfloat162float(src[c])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    }
    __shared__ float s_mx[8];
    if (lane == 0) s_mx[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_mx[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        }
        if (lane == 0) {
            float sc = (v > 1e-12f) ? (v / 127.0f) : 1.0f;
            scales_f32[row] = sc;
            s_mx[0] = 1.0f / sc;
        }
    }
    __syncthreads();
    float inv_sc = s_mx[0];
    int8_t* dst = w_i8 + (size_t)row * K;
    for (int c = tid; c < K; c += blockDim.x) {
        int q = __float2int_rn(__bfloat162float(src[c]) * inv_sc);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        dst[c] = (int8_t)q;
    }
}

extern "C" int nemochonk_quantize_bf16_to_i8_rowwise(
    const void* w_bf16, int8_t* w_i8, float* scales_f32, int N, int K)
{
    if (N <= 0 || K <= 0) return 0;
    nc_quantize_bf16_to_i8_rowwise_kernel<<<N, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16), w_i8, scales_f32, N, K);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

static constexpr int NC_LM_ARGMAX_BLOCKS = 1024;

// Pass 1: Hardware __dp4a INT8xINT8 LM-Head + block argmax!
// Quantizes X[t] on-the-fly to INT8 in 3 KiB smem (100% SM occupancy!) and runs 4x __dp4a/int4
// -> 0.55 ms HBM floor (3x+ faster than BF16 GEMM + argmax, zero 1 MiB logit write/read!).
__global__ void nc_lm_head_i8_argmax_p1_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ scales,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int N, int K)
{
    int t = blockIdx.y;
    int tid = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;
    int lane = tid & 31;

    extern __shared__ int8_t s_xq[]; // [K] INT8 (3 KiB for K=3072 -> full occupancy!)
    __shared__ float s_mx[8];

    const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)t * K);
    int n_u4 = K >> 3;
    float mx = 0.0f;
    for (int i = tid; i < n_u4; i += 256) {
        uint4 v = __ldg(x4 + i);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    }
    if (lane == 0) s_mx[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_mx[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        }
        if (lane == 0) s_mx[0] = (v > 1e-12f) ? (127.0f / v) : 1.0f;
    }
    __syncthreads();
    float inv_x = s_mx[0];
    for (int i = tid; i < n_u4; i += 256) {
        uint4 v = __ldg(x4 + i);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        int base = i * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b[j]);
            int q0 = max(-127, min(127, __float2int_rn(f.x * inv_x)));
            int q1 = max(-127, min(127, __float2int_rn(f.y * inv_x)));
            s_xq[base + 2 * j]     = (int8_t)q0;
            s_xq[base + 2 * j + 1] = (int8_t)q1;
        }
    }
    __syncthreads();

    const int4* xq4 = reinterpret_cast<const int4*>(s_xq);
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    int n_i4 = K >> 4; // 16 int8s per int4 load (192 for K=3072 -> 6 loads/lane!)
    int stride = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + warp; row < N; row += stride) {
        const int4* w4 = reinterpret_cast<const int4*>(W_i8 + (size_t)row * K);
        int32_t iacc = 0;
        for (int c = lane; c < n_i4; c += 32) {
            int4 qv = __ldg(w4 + c);
            int4 xv = xq4[c];
            iacc = __dp4a(qv.x, xv.x, iacc);
            iacc = __dp4a(qv.y, xv.y, iacc);
            iacc = __dp4a(qv.z, xv.z, iacc);
            iacc = __dp4a(qv.w, xv.w, iacc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            iacc += __shfl_down_sync(0xffffffffu, iacc, off);
        }
        if (lane == 0) {
            // Note: x_scale is constant across all rows of token t, so argmax only needs scales[row]!
            float val = (float)iacc * __ldg(scales + row);
            if (val > best_v) {
                best_v = val;
                best_i = row;
            }
        }
    }

    __shared__ float s_bv[8];
    __shared__ int32_t s_bi[8];
    if (lane == 0) {
        s_bv[warp] = best_v;
        s_bi[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_bv[0];
        int32_t bi = s_bi[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_bv[w] > bv) {
                bv = s_bv[w];
                bi = s_bi[w];
            }
        }
        block_vals[(size_t)t * gridDim.x + blockIdx.x] = bv;
        block_idxs[(size_t)t * gridDim.x + blockIdx.x] = bi;
    }
}

// Pass 2: Reduce 1024 block maxima -> 1 final argmax per token t
__global__ void nc_lm_head_argmax_p2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int32_t* __restrict__ out_argmax,
    int num_blocks)
{
    int t = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int warp = tid >> 5;
    int lane = tid & 31;
    const float* bv_row = block_vals + (size_t)t * num_blocks;
    const int32_t* bi_row = block_idxs + (size_t)t * num_blocks;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = tid; i < num_blocks; i += 256) {
        float v = bv_row[i];
        int32_t idx = bi_row[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0];
        int32_t bi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) {
                bv = s_v[w];
                bi = s_i[w];
            }
        }
        out_argmax[t] = bi;
    }
}

extern "C" int nemochonk_lm_head_i8_argmax_bf16(
    const void* x_bf16, const int8_t* w_i8, const float* scales_f32,
    void* scratch_buf, int32_t* out_argmax, int S, int N, int K)
{
    if (S <= 0 || N <= 0 || K <= 0) return 0;
    float* block_vals = reinterpret_cast<float*>(scratch_buf);
    int32_t* block_idxs = reinterpret_cast<int32_t*>(block_vals + (size_t)S * NC_LM_ARGMAX_BLOCKS);
    dim3 g1(NC_LM_ARGMAX_BLOCKS, S);
    nc_lm_head_i8_argmax_p1_kernel<<<g1, 256, (size_t)K, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), w_i8, scales_f32,
        block_vals, block_idxs, N, K);
    NC_CHECK_RET(cudaGetLastError());
    nc_lm_head_argmax_p2_kernel<<<S, 256, 0, nc_stream()>>>(
        block_vals, block_idxs, out_argmax, NC_LM_ARGMAX_BLOCKS);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Fused EXACT BF16 LM-Head + Argmax for S = 1..8 (reads output.weight ONCE across all S tokens!)
__global__ void nc_lm_head_bf16_argmax_p1_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_bf16,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int S, int N, int K)
{
    int tid = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;
    int lane = tid & 31;

    extern __shared__ __nv_bfloat16 s_xb[]; // [S, K] BF16 (<= 8 * 3072 * 2 = 48 KiB)
    int n_u4 = (S * K) >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    uint4* sx4 = reinterpret_cast<uint4*>(s_xb);
    for (int i = tid; i < n_u4; i += 256) {
        sx4[i] = __ldg(x4 + i);
    }
    __syncthreads();

    float best_v[8];
    int32_t best_i[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        best_v[t] = -FLT_MAX;
        best_i[t] = 0;
    }

    int k_u4 = K >> 3; // 8 BF16s per uint4
    int stride = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + warp; row < N; row += stride) {
        const uint4* w4 = reinterpret_cast<const uint4*>(W_bf16 + (size_t)row * K);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int c = lane; c < k_u4; c += 32) {
            uint4 wu = __ldg(w4 + c);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
            float2 w0 = __bfloat1622float2(wb[0]);
            float2 w1 = __bfloat1622float2(wb[1]);
            float2 w2 = __bfloat1622float2(wb[2]);
            float2 w3 = __bfloat1622float2(wb[3]);
            for (int t = 0; t < S; ++t) {
                uint4 xu = reinterpret_cast<const uint4*>(s_xb + (size_t)t * K)[c];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
                float2 x0 = __bfloat1622float2(xb[0]);
                float2 x1 = __bfloat1622float2(xb[1]);
                float2 x2 = __bfloat1622float2(xb[2]);
                float2 x3 = __bfloat1622float2(xb[3]);
                acc[t] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y,
                         fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                         fmaf(w2.x, x2.x, fmaf(w2.y, x2.y,
                         fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[t]))))))));
            }
        }
        for (int t = 0; t < S; ++t) {
            float val = nc_warp_reduce_sum(acc[t]);
            if (lane == 0 && val > best_v[t]) {
                best_v[t] = val;
                best_i[t] = row;
            }
        }
    }

    // Reuse first 64 bytes of s_xb after row loop -> 0 static smem, exact 48 KiB at S=8, graph-safe!
    __syncthreads();
    float* s_bv = reinterpret_cast<float*>(s_xb);
    int32_t* s_bi = reinterpret_cast<int32_t*>(s_bv + 8);
    for (int t = 0; t < S; ++t) {
        if (lane == 0) {
            s_bv[warp] = best_v[t];
            s_bi[warp] = best_i[t];
        }
        __syncthreads();
        if (tid == 0) {
            float bv = s_bv[0];
            int32_t bi = s_bi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_bv[w] > bv) {
                    bv = s_bv[w];
                    bi = s_bi[w];
                }
            }
            block_vals[(size_t)t * gridDim.x + blockIdx.x] = bv;
            block_idxs[(size_t)t * gridDim.x + blockIdx.x] = bi;
        }
        __syncthreads();
    }
}

extern "C" int nemochonk_lm_head_bf16_argmax(
    const void* x_bf16, const void* w_bf16,
    void* scratch_buf, int32_t* out_argmax, int S, int N, int K)
{
    if (S <= 0 || N <= 0 || K <= 0) return 0;
    // Max slice keeping cur_s * K * 2 <= 49152 (exact 48 KiB default smem, 100% graph-safe!)
    int max_slice = (int)((49152 / ((size_t)K * sizeof(__nv_bfloat16))));
    if (max_slice < 1) max_slice = 1;
    if (max_slice > 8) max_slice = 8;
    int off = 0;
    while (off < S) {
        int cur_s = (S - off > max_slice) ? max_slice : (S - off);
        size_t smem = (size_t)cur_s * K * sizeof(__nv_bfloat16);
        if (smem < 64) smem = 64;
        float* block_vals = reinterpret_cast<float*>(scratch_buf);
        int32_t* block_idxs = reinterpret_cast<int32_t*>(block_vals + (size_t)cur_s * NC_LM_ARGMAX_BLOCKS);
        const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_bf16) + (size_t)off * K;
        nc_lm_head_bf16_argmax_p1_kernel<<<NC_LM_ARGMAX_BLOCKS, 256, smem, nc_stream()>>>(
            x_ptr, reinterpret_cast<const __nv_bfloat16*>(w_bf16),
            block_vals, block_idxs, cur_s, N, K);
        NC_CHECK_RET(cudaGetLastError());
        nc_lm_head_argmax_p2_kernel<<<cur_s, 256, 0, nc_stream()>>>(
            block_vals, block_idxs, out_argmax + off, NC_LM_ARGMAX_BLOCKS);
        NC_CHECK_RET(cudaGetLastError());
        off += cur_s;
    }
    return 0;
}

// Vectorized split for fused GDP input projection [S, q+k+v+gate+decay+beta] (all dims div by 8!)
__global__ void nc_split_gdp_in_kernel(
    const __nv_bfloat16* __restrict__ fused,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ decay,
    __nv_bfloat16* __restrict__ beta,
    int q_u4, int k_u4, int v_u4, int o_u4, int d_u4, int b_u4, int total_u4)
{
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_u4) return;
    uint4 val = __ldg(reinterpret_cast<const uint4*>(fused) + (size_t)t * total_u4 + i);
    if (i < q_u4) {
        reinterpret_cast<uint4*>(q)[(size_t)t * q_u4 + i] = val;
    } else if (i < q_u4 + k_u4) {
        reinterpret_cast<uint4*>(k)[(size_t)t * k_u4 + (i - q_u4)] = val;
    } else if (i < q_u4 + k_u4 + v_u4) {
        reinterpret_cast<uint4*>(v)[(size_t)t * v_u4 + (i - q_u4 - k_u4)] = val;
    } else if (i < q_u4 + k_u4 + v_u4 + o_u4) {
        reinterpret_cast<uint4*>(gate)[(size_t)t * o_u4 + (i - q_u4 - k_u4 - v_u4)] = val;
    } else if (i < q_u4 + k_u4 + v_u4 + o_u4 + d_u4) {
        reinterpret_cast<uint4*>(decay)[(size_t)t * d_u4 + (i - q_u4 - k_u4 - v_u4 - o_u4)] = val;
    } else {
        reinterpret_cast<uint4*>(beta)[(size_t)t * b_u4 + (i - q_u4 - k_u4 - v_u4 - o_u4 - d_u4)] = val;
    }
}

extern "C" int nemochonk_split_gdp_in_bf16(
    const void* fused_bf16,
    void* q_bf16, void* k_bf16, void* v_bf16, void* gate_bf16, void* decay_bf16, void* beta_bf16,
    int S, int q_dim, int k_dim, int v_dim, int o_dim, int decay_dim, int beta_dim)
{
    if (S <= 0) return 0;
    int q_u4 = q_dim >> 3, k_u4 = k_dim >> 3, v_u4 = v_dim >> 3;
    int o_u4 = o_dim >> 3, d_u4 = decay_dim >> 3, b_u4 = beta_dim >> 3;
    int total_u4 = q_u4 + k_u4 + v_u4 + o_u4 + d_u4 + b_u4;
    dim3 grid((total_u4 + 255) / 256, S);
    nc_split_gdp_in_kernel<<<grid, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(fused_bf16),
        reinterpret_cast<__nv_bfloat16*>(q_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_bf16),
        reinterpret_cast<__nv_bfloat16*>(v_bf16),
        reinterpret_cast<__nv_bfloat16*>(gate_bf16),
        reinterpret_cast<__nv_bfloat16*>(decay_bf16),
        reinterpret_cast<__nv_bfloat16*>(beta_bf16),
        q_u4, k_u4, v_u4, o_u4, d_u4, b_u4, total_u4);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Vectorized split for fused DSA input projection [S, fused_stride] -> q, k, v, idx_k_raw, idx_w
__global__ void nc_split_dsa_in_kernel(
    const __nv_bfloat16* __restrict__ fused,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ idx_k_raw,
    __nv_bfloat16* __restrict__ idx_w,
    int q_dim, int kv_dim, int idx_d, int idx_h, int fused_stride)
{
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int active_dim = q_dim + kv_dim + kv_dim + idx_d + idx_h;
    if (i >= active_dim) return;
    __nv_bfloat16 val = __ldg(fused + (size_t)t * fused_stride + i);
    if (i < q_dim) {
        q[(size_t)t * q_dim + i] = val;
    } else if (i < q_dim + kv_dim) {
        k[(size_t)t * kv_dim + (i - q_dim)] = val;
    } else if (i < q_dim + 2 * kv_dim) {
        v[(size_t)t * kv_dim + (i - q_dim - kv_dim)] = val;
    } else if (i < q_dim + 2 * kv_dim + idx_d) {
        idx_k_raw[(size_t)t * idx_d + (i - q_dim - 2 * kv_dim)] = val;
    } else {
        idx_w[(size_t)t * idx_h + (i - q_dim - 2 * kv_dim - idx_d)] = val;
    }
}

extern "C" int nemochonk_split_dsa_in_bf16(
    const void* fused_bf16,
    void* q_bf16, void* k_bf16, void* v_bf16, void* idx_k_raw_bf16, void* idx_w_bf16,
    int S, int q_dim, int kv_dim, int idx_d, int idx_h, int fused_stride)
{
    if (S <= 0) return 0;
    int active_dim = q_dim + 2 * kv_dim + idx_d + idx_h;
    dim3 grid((active_dim + 255) / 256, S);
    nc_split_dsa_in_kernel<<<grid, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(fused_bf16),
        reinterpret_cast<__nv_bfloat16*>(q_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_bf16),
        reinterpret_cast<__nv_bfloat16*>(v_bf16),
        reinterpret_cast<__nv_bfloat16*>(idx_k_raw_bf16),
        reinterpret_cast<__nv_bfloat16*>(idx_w_bf16),
        q_dim, kv_dim, idx_d, idx_h, fused_stride);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}
