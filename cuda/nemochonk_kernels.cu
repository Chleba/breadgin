// Native SM 8.0 CUDA Kernels for NemoChonk-Nano-95B (Mistral Large 5).
// Exact numerical match to `crates/engine/src/nemochonk/cpu_oracle.rs` and
// `docs/NEMOCHONK_ARCH_SPEC.md`.

#include "glm5_kernels.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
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

    __shared__ float s_qk[128];
    __shared__ float s_warp_sq[4];
    const float l2_eps = 1e-6f;
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    for (int t = 0; t < S; ++t) {
        float decay = expf(g[(size_t)t * H + head]);

        // Apply num_hh Householder updates
        for (int u = 0; u < num_hh; ++u) {
            const __nv_bfloat16* k_ptr = k + (((size_t)t * H + head) * num_hh + u) * 128;
            float kv = __bfloat162float(k_ptr[tid]);
            float sq = nc_warp_reduce_sum(kv * kv);
            if (lane == 0) s_warp_sq[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? s_warp_sq[lane] : 0.0f;
                tot = nc_warp_reduce_sum(tot);
                if (lane == 0) s_warp_sq[0] = rsqrtf(tot + l2_eps);
            }
            __syncthreads();
            s_qk[tid] = kv * s_warp_sq[0];
            __syncthreads();

            float k0 = s_qk[i_lane + 0];
            float k1 = s_qk[i_lane + 1];
            float k2 = s_qk[i_lane + 2];
            float k3 = s_qk[i_lane + 3];

            if (u == 0) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    st[r][0] *= decay; st[r][1] *= decay; st[r][2] *= decay; st[r][3] *= decay;
                }
            }

            float b_val = beta[((size_t)t * H + head) * num_hh + u];
            const __nv_bfloat16* v_ptr = v + (((size_t)t * H + head) * num_hh + u) * 64 + j_warp;

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float dot = fmaf(st[r][0], k0, fmaf(st[r][1], k1, fmaf(st[r][2], k2, st[r][3] * k3)));
                float v_pred = __shfl_sync(0xffffffffu, nc_warp_reduce_sum(dot), 0);
                float vr = __bfloat162float(v_ptr[r]);
                float delta = b_val * (vr - v_pred);
                st[r][0] = fmaf(delta, k0, st[r][0]);
                st[r][1] = fmaf(delta, k1, st[r][1]);
                st[r][2] = fmaf(delta, k2, st[r][2]);
                st[r][3] = fmaf(delta, k3, st[r][3]);
            }
            __syncthreads();
        }

        // Load & L2-normalize q, scale by 1/sqrt(128), and read output
        const __nv_bfloat16* q_ptr = q + ((size_t)t * H + head) * 128;
        float qv = __bfloat162float(q_ptr[tid]);
        float sq = nc_warp_reduce_sum(qv * qv);
        if (lane == 0) s_warp_sq[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_warp_sq[lane] : 0.0f;
            tot = nc_warp_reduce_sum(tot);
            if (lane == 0) s_warp_sq[0] = q_scale * rsqrtf(tot + l2_eps);
        }
        __syncthreads();
        s_qk[tid] = qv * s_warp_sq[0];
        __syncthreads();

        float q0 = s_qk[i_lane + 0];
        float q1 = s_qk[i_lane + 1];
        float q2 = s_qk[i_lane + 2];
        float q3 = s_qk[i_lane + 3];

        __nv_bfloat16* out_ptr = out + ((size_t)t * H + head) * 64 + j_warp;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float dot = fmaf(st[r][0], q0, fmaf(st[r][1], q1, fmaf(st[r][2], q2, st[r][3] * q3)));
            float ov = nc_warp_reduce_sum(dot);
            if (lane == 0) out_ptr[r] = __float2bfloat16(ov);
        }
        __syncthreads();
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

// Fast-path trivial fill when past_len + S <= topk
__global__ void nc_dsa_topk_trivial_fill_kernel(int32_t* __restrict__ out, int S, int past_len, int topk) {
    int t = blockIdx.x;
    int valid = past_len + t + 1;
    int32_t* row = out + (size_t)t * topk;
    for (int i = threadIdx.x; i < topk; i += blockDim.x) {
        row[i] = (i < valid) ? i : -1;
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
    dim3 score_grid((max_valid + 7) / 8, S);
    nc_dsa_indexer_score_d128_kernel<<<score_grid, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_idx_bf16),
        reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_idx_cache_bf16),
        scratch_scores_f32, past_len, max_valid, n_heads, w_scale);
    NC_CHECK_RET(cudaGetLastError());

    nc_dsa_radix_topk_kernel<<<S, 256, 0, nc_stream()>>>(
        scratch_scores_f32, topk_indices_out, past_len, max_valid, topk);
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

extern "C" int nemochonk_sparse_mqa_attn_bf16(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    const int32_t* topk_indices, void* out_bf16,
    int S, int n_heads, int head_dim, int topk, float scale)
{
    if (S <= 0 || n_heads <= 0) return 0;
    if (head_dim != 256) {
        fprintf(stderr, "nemochonk_sparse_mqa_attn_bf16: unsupported head_dim=%d (expected 256)\n", head_dim);
        return -1;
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
// 6. Native Packed-MXFP4 2-Matrix Clamped-ReLU2 Latent MoE
// ============================================================================

// Stage 1: W1 [inter_dim, latent_dim/2] MXFP4 + clamped ReLU2 -> inter [S, topk, inter_dim] BF16
// Grid: dim3((inter_dim + 7) / 8, S * topk), 256 threads (8 warps, 1 warp/output row).
// Caches X[t, 0..latent_dim] in shared memory once per block.
__global__ void nc_mxfp4_w1_clamped_relu2_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ topk_idx,
    const uint8_t* const* __restrict__ w1_p_ptrs,
    const uint8_t* const* __restrict__ w1_s_ptrs,
    __nv_bfloat16* __restrict__ inter_out,
    int topk, int latent_dim, int inter_dim, float clamp_scale, float inv_scale)
{
    int tk = blockIdx.y; // 0 .. S*topk - 1
    int t = tk / topk;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;

    extern __shared__ float s_x[];
    const __nv_bfloat16* xt = X + (size_t)t * latent_dim;
    for (int d = threadIdx.x; d < latent_dim; d += blockDim.x) {
        s_x[d] = __bfloat162float(xt[d]);
    }
    __syncthreads();

    if (row >= inter_dim) return;
    int e = topk_idx[tk];
    if (e < 0) {
        if (lane == 0) inter_out[(size_t)tk * inter_dim + row] = __float2bfloat16(0.0f);
        return;
    }

    int half_k = latent_dim >> 1;
    int n_blocks = latent_dim >> 5; // 32 elements per MXFP4 block
    const uint8_t* wp = w1_p_ptrs[e] + (size_t)row * half_k;
    const uint8_t* ws = w1_s_ptrs[e] + (size_t)row * n_blocks;

    // 16 lanes per 32-element block -> 2 blocks per warp iteration!
    int blk_in_pair = lane >> 4;   // 0 or 1
    int byte_in_blk = lane & 15;   // 0..15 (2 nibbles = 2 elements)
    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 2) {
        int b = b0 + blk_in_pair;
        if (b < n_blocks) {
            float sc = nc_ue8m0_to_f32(__ldg(ws + b));
            uint8_t byte = __ldg(wp + b * 16 + byte_in_blk);
            int col = b * 32 + byte_in_blk * 2;
            float w0 = c_nc_fp4_lut[byte & 0xFu];
            float w1 = c_nc_fp4_lut[byte >> 4];
            acc = fmaf(sc, fmaf(w0, s_x[col], w1 * s_x[col + 1]), acc);
        }
    }
    acc = nc_warp_reduce_sum(acc);
    if (lane == 0) {
        float c = clamp_scale * tanhf(acc * inv_scale);
        float r = fmaxf(0.0f, c);
        inter_out[(size_t)tk * inter_dim + row] = __float2bfloat16(r * r);
    }
}

// Stage 2: W2 [latent_dim, inter_dim/2] MXFP4 weighted sum across topk -> Y [S, latent_dim] BF16
// Grid: dim3((latent_dim + 7) / 8, S), 256 threads (8 warps, 1 warp/output dim).
// 100% bit-deterministic, zero atomicAdd!
__global__ void nc_mxfp4_w2_weighted_accum_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const uint8_t* const* __restrict__ w2_p_ptrs,
    const uint8_t* const* __restrict__ w2_s_ptrs,
    __nv_bfloat16* __restrict__ y_out,
    int topk, int latent_dim, int inter_dim)
{
    int t = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= latent_dim) return;

    int half_k = inter_dim >> 1;
    int n_blocks = inter_dim >> 5;
    int blk_in_pair = lane >> 4;
    int byte_in_blk = lane & 15;

    float total = 0.0f;
    for (int k = 0; k < topk; ++k) {
        int tk = t * topk + k;
        int e = topk_idx[tk];
        if (e < 0) continue;
        float ew = topk_w[tk];
        const uint8_t* wp = w2_p_ptrs[e] + (size_t)row * half_k;
        const uint8_t* ws = w2_s_ptrs[e] + (size_t)row * n_blocks;
        const __nv_bfloat162* xk = reinterpret_cast<const __nv_bfloat162*>(inter + (size_t)tk * inter_dim);

        float acc = 0.0f;
        for (int b0 = 0; b0 < n_blocks; b0 += 2) {
            int b = b0 + blk_in_pair;
            if (b < n_blocks) {
                float sc = nc_ue8m0_to_f32(__ldg(ws + b));
                uint8_t byte = __ldg(wp + b * 16 + byte_in_blk);
                float2 xv = __bfloat1622float2(__ldg(xk + b * 16 + byte_in_blk));
                float w0 = c_nc_fp4_lut[byte & 0xFu];
                float w1 = c_nc_fp4_lut[byte >> 4];
                acc = fmaf(sc, fmaf(w0, xv.x, w1 * xv.y), acc);
            }
        }
        acc = nc_warp_reduce_sum(acc);
        if (lane == 0) total = fmaf(ew, acc, total);
    }
    if (lane == 0) {
        y_out[(size_t)t * latent_dim + row] = __float2bfloat16(total);
    }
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
    void* y_bf16,
    int S, int topk, int latent_dim, int inter_dim, float clamp_scale)
{
    if (S <= 0 || topk <= 0) return 0;
    if ((latent_dim & 31) != 0 || (inter_dim & 31) != 0) {
        fprintf(stderr, "nemochonk_moe_mxfp4: dims must be multiples of 32 (got %d, %d)\n", latent_dim, inter_dim);
        return -1;
    }
    size_t smem1 = (size_t)latent_dim * sizeof(float);
    dim3 g1((inter_dim + 7) / 8, S * topk);
    nc_mxfp4_w1_clamped_relu2_kernel<<<g1, 256, smem1, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        d_topk_idx, d_w1_p_ptrs, d_w1_s_ptrs,
        reinterpret_cast<__nv_bfloat16*>(scratch_inter_bf16),
        topk, latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale);
    NC_CHECK_RET(cudaGetLastError());

    dim3 g2((latent_dim + 7) / 8, S);
    nc_mxfp4_w2_weighted_accum_kernel<<<g2, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(scratch_inter_bf16),
        d_topk_idx, d_topk_w, d_w2_p_ptrs, d_w2_s_ptrs,
        reinterpret_cast<__nv_bfloat16*>(y_bf16),
        topk, latent_dim, inter_dim);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}
