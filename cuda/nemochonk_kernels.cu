// Native SM 8.0 CUDA Kernels for NemoChonk-Nano-95B (Mistral Large 5).
// Exact numerical match to `crates/engine/src/nemochonk/cpu_oracle.rs` and
// `docs/NEMOCHONK_ARCH_SPEC.md`.
//
// ----------------------------------------------------------------------------
// BACKWARD CONTRACT (Part 2A — plan docs/NEMOCHONK_ONLINE_JEPA_AND_TRAINING_PLAN.md §2.2):
//   nemochonk_mxfp4_grouped_gemm_dx_bf16 — frozen-expert latent-MoE backward
//   dX = dY @ W_e ONLY (all 512 routed MXFP4 experts are 100% frozen during
//   RFT -> backward NEVER computes dW). Single transposed dequant-in-register
//   FP16-WMMA kernel over CSR groups, launched on the breadgin stream (nc_stream()).
//
//   Inputs (all device pointers):
//     dY_sorted_bf16  [M, K] bf16 — grad wrt each CSR row's expert output.
//     h_sorted_bf16   [M, K] bf16 — saved forward pre-activation. NULL -> the
//                     clamped-ReLU^2 local derivative is SKIPPED (dY must then
//                     already contain it -> pure transposed GEMM).
//     w_packed        [E, K, N/2] u8 — MXFP4 E2M1, 2 nibbles/byte (low nibble =
//                     even N index), expert-major contiguous buffer.
//     w_scales        [E, K, N/32] u8 — UE8M0 block scales, one per 32 N-elements
//                     of each W row, expert-major contiguous.
//     csr_offsets     [E+1] i32 — CSR group boundaries: group g (= expert g)
//                     owns sorted rows [csr[g], csr[g+1]); csr[0] == 0, csr[E] == M.
//   Output: dX_sorted_bf16 [M, N] bf16.
//   clamp_scale: forward activation f(h) = (max(0, clamp_scale*tanh(h/clamp_scale)))^2
//     (cpu_oracle.rs `clamped_relu2`); the kernel fuses the exact derivative
//     f'(h) = 2*c*(1 - (c/clamp_scale)^2) for c > 0 else 0, with
//     c = clamp_scale*tanh(h/clamp_scale) (plan shorthand: 2*relu(h)*(h<clamp)).
//   Expected shapes (NemoChonk latent MoE): M = T*10 (tokens x top-10 routing,
//     CSR-sorted by expert), K = inter_dim (4096), N = latent_dim (768) —
//     i.e. [T*10, 768]-style grouped rows. Required: K % 32 == 0, N % 64 == 0.
// ----------------------------------------------------------------------------

#include "breadgin_kernels.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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
    return reinterpret_cast<cudaStream_t>(breadgin_get_stream());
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

// 2D-parallel K=4 causal conv1d + SiLU for prefill (parallelizes across BOTH channels C and tokens S!)
// Eliminates serial S-loop + STACK:64 in breadgin_causal_conv1d_silu_bf16 (~450 us -> ~30 us at S=512!).
__global__ void nc_causal_conv1d_silu_k4_prefill_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [S, C]
    const __nv_bfloat16* __restrict__ weight,     // [C, 4]
    const __nv_bfloat16* __restrict__ state_in,   // [C, 4] (uses slots 1,2,3 as history t=-3,-2,-1)
    __nv_bfloat16* __restrict__ x_out,            // [S, C]
    int S, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int t0 = blockIdx.y * 16;
    int t1 = min(S, t0 + 16);

    const __nv_bfloat16* wp = weight + (size_t)c * 4;
    float w0 = __bfloat162float(__ldg(wp + 0));
    float w1 = __bfloat162float(__ldg(wp + 1));
    float w2 = __bfloat162float(__ldg(wp + 2));
    float w3 = __bfloat162float(__ldg(wp + 3));

    const __nv_bfloat16* sp = state_in + (size_t)c * 4;
    auto load_x = [&](int idx) -> float {
        if (idx < 0) return __bfloat162float(__ldg(sp + (4 + idx)));
        return __bfloat162float(__ldg(x_in + (size_t)idx * C + c));
    };

    float x_m3 = load_x(t0 - 3);
    float x_m2 = load_x(t0 - 2);
    float x_m1 = load_x(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        float x0 = __bfloat162float(__ldg(x_in + (size_t)t * C + c));
        float acc = fmaf(x_m3, w0, fmaf(x_m2, w1, fmaf(x_m1, w2, x0 * w3)));
        float silu = acc / (1.0f + expf(-acc));
        x_out[(size_t)t * C + c] = __float2bfloat16(silu);
        x_m3 = x_m2;
        x_m2 = x_m1;
        x_m1 = x0;
    }
}

__global__ void nc_causal_conv1d_k4_update_state_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ conv_state,
    int S, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    __nv_bfloat16* sp = conv_state + (size_t)c * 4;
    // Shift existing state if S < 4, otherwise copy last 4 tokens of x_in
    __nv_bfloat16 next_s[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int src_t = S - 4 + j;
        if (src_t >= 0) {
            next_s[j] = __ldg(x_in + (size_t)src_t * C + c);
        } else {
            next_s[j] = sp[4 + src_t];
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) sp[j] = next_s[j];
}

extern "C" int nemochonk_causal_conv1d_silu_k4_prefill_bf16(
    const void* x_in_bf16, const void* weight_bf16, void* conv_state_bf16,
    void* x_out_bf16, int S, int C)
{
    if (S <= 0 || C <= 0) return 0;
    dim3 g((C + 255) / 256, (S + 15) / 16);
    nc_causal_conv1d_silu_k4_prefill_kernel<<<g, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(weight_bf16),
        reinterpret_cast<const __nv_bfloat16*>(conv_state_bf16),
        reinterpret_cast<__nv_bfloat16*>(x_out_bf16), S, C);
    NC_CHECK_RET(cudaGetLastError());
    nc_causal_conv1d_k4_update_state_kernel<<<(C + 255) / 256, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in_bf16),
        reinterpret_cast<__nv_bfloat16*>(conv_state_bf16), S, C);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Chunkwise Parallel WY Tensor-Core GDP Prefill:
// Supports BOTH HH=2 (C=32 tokens -> M=64 steps/chunk) and HH=3 (NemoChonk! C=16 tokens -> M=48 steps/chunk).
// Exact mathematical equivalence to nc_gdp_recurrent_dk128_dv64_kernel!
static constexpr size_t NC_GDP_WY_CHUNK_BYTES =
    (64 * 128 + 64 * 64 + 64 * 128 + 32 * 128 + 32 * 64) * 2 + 16; // 53,264 B per (head, chunk)

template <int HH>
__global__ void nc_gdp_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ q,    // [S, H, 128]
    const __nv_bfloat16* __restrict__ k,    // [S, H, HH, 128]
    const __nv_bfloat16* __restrict__ v,    // [S, H, HH, 64]
    const float* __restrict__ g,            // [S, H]
    const float* __restrict__ beta,         // [S, H, HH]
    uint8_t* __restrict__ wy_buf,           // [H, n_chunks, NC_GDP_WY_CHUNK_BYTES]
    int H, int n_chunks)
{
    constexpr int C = (HH == 2) ? 32 : 16;
    constexpr int M = C * HH; // 64 for HH=2, 48 for HH=3
    constexpr int M_TILES = M / 16; // 4 for HH=2, 3 for HH=3

    int head = blockIdx.x;
    int chunk = blockIdx.y;
    int t0 = chunk * C;
    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int lane = tid & 31;

    uint8_t* cbuf = wy_buf + ((size_t)head * n_chunks + chunk) * NC_GDP_WY_CHUNK_BYTES;
    __nv_bfloat16* wy_W    = reinterpret_cast<__nv_bfloat16*>(cbuf);
    __nv_bfloat16* wy_U    = wy_W + 64 * 128;
    __nv_bfloat16* wy_K    = wy_U + 64 * 64;
    __nv_bfloat16* wy_Q    = wy_K + 64 * 128;
    __nv_bfloat16* wy_M    = wy_Q + 32 * 128;
    float*         wy_gend = reinterpret_cast<float*>(wy_M + 32 * 64);

    __shared__ __align__(16) __nv_bfloat16 s_K[64][128];   // 16 KiB (reused for s_V[64][64] in Phase 5)
    __shared__ __align__(16) __nv_bfloat16 s_QT[64][64];   // 8 KiB  (s_Q[C][128] in P2, s_T[64][64] in P3-5)
    __shared__ __align__(16) float s_A[64][64];            // 16 KiB (QK, KK, L->T, WMMA accum)
    __shared__ float s_G[64];
    __shared__ float s_beta[64];

    const float l2_eps = 1e-6f;
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    // 0. Load g[C] & beta[M], compute cumulative log-decay G[M]
    if (tid < M) {
        int dt = tid / HH;
        int u = tid - dt * HH;
        s_beta[tid] = __ldg(beta + ((size_t)(t0 + dt) * H + head) * HH + u);
        if (u == 0) {
            s_G[dt] = __ldg(g + (size_t)(t0 + dt) * H + head);
        }
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        float g_tmp[32];
        for (int dt = 0; dt < C; ++dt) {
            acc += s_G[dt];
            g_tmp[dt] = acc;
        }
        for (int dt = 0; dt < C; ++dt) {
            #pragma unroll
            for (int u = 0; u < HH; ++u) s_G[dt * HH + u] = g_tmp[dt];
        }
        *wy_gend = expf(g_tmp[C - 1]);
    }
    __syncthreads();

    // 1. Load & L2-normalize K[M][128] (4 warps, 4 elems/lane via uint2)
    float G_end = s_G[M - 1];
    for (int m = warp; m < M; m += 4) {
        int dt = m / HH;
        int u = m - dt * HH;
        const __nv_bfloat16* k_ptr = k + (((size_t)(t0 + dt) * H + head) * HH + u) * 128;
        uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_ptr) + lane);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
        float2 f0 = __bfloat1622float2(kb[0]);
        float2 f1 = __bfloat1622float2(kb[1]);
        float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        float tot = __shfl_sync(0xffffffffu, nc_warp_reduce_sum(sq), 0);
        float inv = rsqrtf(tot + l2_eps);
        float k0 = f0.x * inv, k1 = f0.y * inv, k2 = f1.x * inv, k3 = f1.y * inv;

        reinterpret_cast<__nv_bfloat162*>(&s_K[m][0])[lane * 2 + 0] = __floats2bfloat162_rn(k0, k1);
        reinterpret_cast<__nv_bfloat162*>(&s_K[m][0])[lane * 2 + 1] = __floats2bfloat162_rn(k2, k3);

        float ksc = expf(G_end - s_G[m]);
        reinterpret_cast<__nv_bfloat162*>(wy_K + m * 128)[lane * 2 + 0] = __floats2bfloat162_rn(k0 * ksc, k1 * ksc);
        reinterpret_cast<__nv_bfloat162*>(wy_K + m * 128)[lane * 2 + 1] = __floats2bfloat162_rn(k2 * ksc, k3 * ksc);
    }

    // 2. Load & L2-normalize Q[C][128] into s_QT (aliased as [C][128]), write wy_Q
    __nv_bfloat16* s_Q_flat = &s_QT[0][0];
    for (int dt = warp; dt < C; dt += 4) {
        const __nv_bfloat16* q_ptr = q + ((size_t)(t0 + dt) * H + head) * 128;
        uint2 qu = __ldg(reinterpret_cast<const uint2*>(q_ptr) + lane);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
        float2 f0 = __bfloat1622float2(qb[0]);
        float2 f1 = __bfloat1622float2(qb[1]);
        float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        float tot = __shfl_sync(0xffffffffu, nc_warp_reduce_sum(sq), 0);
        float inv_q = q_scale * rsqrtf(tot + l2_eps);
        float q0 = f0.x * inv_q, q1 = f0.y * inv_q, q2 = f1.x * inv_q, q3 = f1.y * inv_q;

        reinterpret_cast<__nv_bfloat162*>(s_Q_flat + dt * 128)[lane * 2 + 0] = __floats2bfloat162_rn(q0, q1);
        reinterpret_cast<__nv_bfloat162*>(s_Q_flat + dt * 128)[lane * 2 + 1] = __floats2bfloat162_rn(q2, q3);

        float qsc = expf(s_G[dt * HH + (HH - 1)]);
        reinterpret_cast<__nv_bfloat162*>(wy_Q + dt * 128)[lane * 2 + 0] = __floats2bfloat162_rn(q0 * qsc, q1 * qsc);
        reinterpret_cast<__nv_bfloat162*>(wy_Q + dt * 128)[lane * 2 + 1] = __floats2bfloat162_rn(q2 * qsc, q3 * qsc);
    }
    __syncthreads();

    using namespace nvcuda;
    // 2b. M_attn[C][M] = causal(exp(G[dt*HH + HH - 1] - G[j]) * (Q[dt] . K[j])) via WMMA
    if (warp < M_TILES) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
        wmma::fill_fragment(c0, 0.0f);
        if constexpr (C == 32) wmma::fill_fragment(c1, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a0;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
            wmma::load_matrix_sync(b, &s_K[warp * 16][kk], 128);
            wmma::load_matrix_sync(a0, s_Q_flat + 0 * 128 + kk, 128);
            wmma::mma_sync(c0, a0, b, c0);
            if constexpr (C == 32) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a1;
                wmma::load_matrix_sync(a1, s_Q_flat + 16 * 128 + kk, 128);
                wmma::mma_sync(c1, a1, b, c1);
            }
        }
        wmma::store_matrix_sync(&s_A[0][warp * 16], c0, 64, wmma::mem_row_major);
        if constexpr (C == 32) {
            wmma::store_matrix_sync(&s_A[16][warp * 16], c1, 64, wmma::mem_row_major);
        }
    }
    __syncthreads();
    for (int idx = tid; idx < C * 64; idx += 128) {
        int dt = idx >> 6;
        int j = idx & 63;
        int max_j = dt * HH + (HH - 1);
        float val = (j <= max_j && j < M) ? (s_A[dt][j] * expf(s_G[max_j] - s_G[j])) : 0.0f;
        wy_M[idx] = __float2bfloat16(val);
    }
    __syncthreads();

    // 3. KK[M][M] = s_K @ s_K^T via WMMA -> L -> T = (I + L)^{-1} in s_A[M][M]
    if (warp < M_TILES) {
        #pragma unroll
        for (int nb = 0; nb < M_TILES; ++nb) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                wmma::load_matrix_sync(a, &s_K[warp * 16][kk], 128);
                wmma::load_matrix_sync(b, &s_K[nb * 16][kk], 128);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(&s_A[warp * 16][nb * 16], c, 64, wmma::mem_row_major);
        }
    }
    __syncthreads();

    for (int idx = tid; idx < M * 64; idx += 128) {
        int m = idx >> 6;
        int j = idx & 63;
        if (j < m) {
            s_A[m][j] = s_beta[m] * expf(s_G[m] - s_G[j]) * s_A[m][j];
        } else if (j == m) {
            s_A[m][j] = 1.0f;
        } else {
            s_A[m][j] = 0.0f;
        }
    }
    __syncthreads();

    for (int m = 1; m < M; ++m) {
        float val = 0.0f;
        if (tid < m) {
            val = -s_A[m][tid];
            for (int r = tid + 1; r < m; ++r) {
                val = fmaf(-s_A[m][r], s_A[r][tid], val);
            }
        }
        __syncthreads();
        if (tid < m) s_A[m][tid] = val;
        __syncthreads();
    }

    for (int idx = tid; idx < M * 64; idx += 128) {
        s_QT[idx >> 6][idx & 63] = __float2bfloat16(s_A[idx >> 6][idx & 63]);
    }
    for (int idx = tid; idx < M * 64; idx += 128) {
        int m = idx >> 6;
        int c2 = idx & 63;
        float sc = s_beta[m] * expf(s_G[m]);
        __nv_bfloat162 b = reinterpret_cast<__nv_bfloat162*>(&s_K[m][0])[c2];
        float2 f = __bfloat1622float2(b);
        reinterpret_cast<__nv_bfloat162*>(&s_K[m][0])[c2] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    }
    __syncthreads();

    // 4. W[M][128] = s_QT[M][M] @ s_K[M][128] via WMMA
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (warp < M_TILES) {
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
                wmma::fill_fragment(c, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < M; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                    wmma::load_matrix_sync(a, &s_QT[warp * 16][kk], 64);
                    wmma::load_matrix_sync(b, &s_K[kk][half * 64 + nb * 16], 128);
                    wmma::mma_sync(c, a, b, c);
                }
                wmma::store_matrix_sync(&s_A[warp * 16][nb * 16], c, 64, wmma::mem_row_major);
            }
        }
        __syncthreads();
        for (int idx = tid; idx < M * 64; idx += 128) {
            int m = idx >> 6;
            int c = idx & 63;
            wy_W[m * 128 + half * 64 + c] = __float2bfloat16(s_A[m][c]);
        }
        __syncthreads();
    }

    // 5. Load diag(beta)*V[M][64] into s_V (reusing s_K) -> U_rhs = T @ V
    __nv_bfloat16* s_V_flat = &s_K[0][0];
    for (int idx = tid; idx < M * 32; idx += 128) {
        int m = idx >> 5;
        int c2 = idx & 31;
        int dt = m / HH;
        int u = m - dt * HH;
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(
            v + (((size_t)(t0 + dt) * H + head) * HH + u) * 64);
        float2 f = __bfloat1622float2(__ldg(vp + c2));
        float bm = s_beta[m];
        reinterpret_cast<__nv_bfloat162*>(s_V_flat + m * 64)[c2] = __floats2bfloat162_rn(f.x * bm, f.y * bm);
    }
    __syncthreads();

    if (warp < M_TILES) {
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < M; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, &s_QT[warp * 16][kk], 64);
                wmma::load_matrix_sync(b, s_V_flat + kk * 64 + nb * 16, 64);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(&s_A[warp * 16][nb * 16], c, 64, wmma::mem_row_major);
        }
    }
    __syncthreads();
    for (int idx = tid; idx < M * 64; idx += 128) {
        wy_U[idx] = __float2bfloat16(s_A[idx >> 6][idx & 63]);
    }
}

// Inter-chunk state scan + output readout: dim3(H, 4) = 96 CTAs (each owns [16, 128] of state_f32!)
template <int HH>
__global__ void nc_gdp_wy_scan_kernel(
    const uint8_t* __restrict__ wy_buf,
    float* __restrict__ state_f32,          // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,        // [S, H, 64]
    int H, int n_chunks)
{
    constexpr int C = (HH == 2) ? 32 : 16;
    constexpr int M = C * HH;
    constexpr int M_TILES = M / 16;

    int head = blockIdx.x;
    int tile_v = blockIdx.y; // 0..3 -> dv rows [tile_v*16 .. tile_v*16 + 16)
    int dv0 = tile_v * 16;
    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;

    __shared__ __align__(16) float s_S_f32[16][128];          // 8 KiB
    __shared__ __align__(16) __nv_bfloat16 s_S_bf16[16][128]; // 4 KiB
    __shared__ __align__(16) __nv_bfloat16 s_mat[64][128];    // 16 KiB (W, then Q+M, then K)
    __shared__ __align__(16) __nv_bfloat16 s_U[64][16];       // 2 KiB
    __shared__ __align__(16) float s_C[16][128];              // 8 KiB

    float* st_ptr = state_f32 + ((size_t)head * 64 + dv0) * 128;
    for (int u = tid; u < 16 * 32; u += 128) {
        int r = u >> 5;
        int c4 = u & 31;
        reinterpret_cast<float4*>(&s_S_f32[r][0])[c4] =
            reinterpret_cast<const float4*>(st_ptr + r * 128)[c4];
    }
    __syncthreads();

    using namespace nvcuda;
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const uint8_t* cbuf = wy_buf + ((size_t)head * n_chunks + chunk) * NC_GDP_WY_CHUNK_BYTES;
        const __nv_bfloat16* wy_W    = reinterpret_cast<const __nv_bfloat16*>(cbuf);
        const __nv_bfloat16* wy_U    = wy_W + 64 * 128;
        const __nv_bfloat16* wy_K    = wy_U + 64 * 64;
        const __nv_bfloat16* wy_Q    = wy_K + 64 * 128;
        const __nv_bfloat16* wy_M    = wy_Q + 32 * 128;
        float g_end                  = *reinterpret_cast<const float*>(wy_M + 32 * 64);

        for (int idx = tid; idx < 16 * 64; idx += 128) {
            int r = idx >> 6;
            int c2 = idx & 63;
            s_S_bf16[r][c2 * 2 + 0] = __float2bfloat16(s_S_f32[r][c2 * 2 + 0]);
            s_S_bf16[r][c2 * 2 + 1] = __float2bfloat16(s_S_f32[r][c2 * 2 + 1]);
        }
        for (int u = tid; u < M * 16; u += 128) {
            reinterpret_cast<uint4*>(&s_mat[0][0])[u] =
                __ldg(reinterpret_cast<const uint4*>(wy_W) + u);
        }
        __syncthreads();

        // 1. U_corr[M][16] = U_rhs[:, dv0..dv0+16] - W[M][128] @ S_bf16^T[128][16]
        if (warp < M_TILES) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                wmma::load_matrix_sync(a, &s_mat[warp * 16][kk], 128);
                wmma::load_matrix_sync(b, &s_S_bf16[0][kk], 128);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&s_C[0][warp * 16], acc, 64, wmma::mem_row_major);
        }
        __syncthreads();
        for (int idx = tid; idx < M * 16; idx += 128) {
            int m = idx >> 4;
            int d = idx & 15;
            int w = m >> 4;
            int rm = m & 15;
            float u_rhs = __bfloat162float(__ldg(wy_U + m * 64 + dv0 + d));
            float ws = reinterpret_cast<float*>(&s_C[0][0])[rm * 64 + w * 16 + d];
            s_U[m][d] = __float2bfloat16(u_rhs - ws);
        }
        __syncthreads();

        // 2. Load Q_sc[C][128] and M_attn[C][64]
        for (int u = tid; u < C * 16; u += 128) {
            reinterpret_cast<uint4*>(&s_mat[0][0])[u] =
                __ldg(reinterpret_cast<const uint4*>(wy_Q) + u);
        }
        __nv_bfloat16* s_M_flat = &s_mat[32][0];
        for (int u = tid; u < C * 8; u += 128) {
            reinterpret_cast<uint4*>(s_M_flat)[u] =
                __ldg(reinterpret_cast<const uint4*>(wy_M) + u);
        }
        __syncthreads();

        // O[C][16] = Q_sc[C][128] @ S_bf16^T[128][16] + M_attn[C][M] @ U_corr[M][16]
        {
            constexpr int C_TILES = C / 16;
            if (warp < C_TILES) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                int r0 = warp * 16;
                #pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                    wmma::load_matrix_sync(a, &s_mat[r0][kk], 128);
                    wmma::load_matrix_sync(b, &s_S_bf16[0][kk], 128);
                    wmma::mma_sync(acc, a, b, acc);
                }
                wmma::store_matrix_sync(&s_C[0][warp * 16], acc, 64, wmma::mem_row_major);
            } else if (warp >= 2 && (warp - 2) < C_TILES) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                int r0 = (warp - 2) * 16;
                #pragma unroll
                for (int kk = 0; kk < M; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                    wmma::load_matrix_sync(a, s_M_flat + r0 * 64 + kk, 64);
                    wmma::load_matrix_sync(b, &s_U[kk][0], 16);
                    wmma::mma_sync(acc, a, b, acc);
                }
                wmma::store_matrix_sync(&s_C[0][warp * 16], acc, 64, wmma::mem_row_major);
            }
        }
        __syncthreads();
        int t0 = chunk * C;
        for (int idx = tid; idx < C * 16; idx += 128) {
            int dt = idx >> 4;
            int d = idx & 15;
            int w_q = dt >> 4;
            int rm = dt & 15;
            float* cf = reinterpret_cast<float*>(&s_C[0][0]);
            float o_val = cf[rm * 64 + w_q * 16 + d] + cf[rm * 64 + (w_q + 2) * 16 + d];
            out[((size_t)(t0 + dt) * H + head) * 64 + dv0 + d] = __float2bfloat16(o_val);
        }
        __syncthreads();

        // 3. Load K_sc[M][128] into s_mat and update s_S_f32[16][128] = g_end*S + U_corr^T[16][M] @ K_sc[M][128]
        for (int u = tid; u < M * 16; u += 128) {
            reinterpret_cast<uint4*>(&s_mat[0][0])[u] =
                __ldg(reinterpret_cast<const uint4*>(wy_K) + u);
        }
        __syncthreads();

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            int n0 = (half * 4 + warp) * 16;
            #pragma unroll
            for (int kk = 0; kk < M; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, &s_U[kk][0], 16);
                wmma::load_matrix_sync(b, &s_mat[kk][n0], 128);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&s_C[0][n0], acc, 128, wmma::mem_row_major);
        }
        __syncthreads();

        for (int idx = tid; idx < 16 * 128; idx += 128) {
            int r = idx >> 7;
            int c = idx & 127;
            s_S_f32[r][c] = fmaf(g_end, s_S_f32[r][c], s_C[r][c]);
        }
        __syncthreads();
    }

    for (int u = tid; u < 16 * 32; u += 128) {
        int r = u >> 5;
        int c4 = u & 31;
        reinterpret_cast<float4*>(st_ptr + r * 128)[c4] =
            reinterpret_cast<const float4*>(&s_S_f32[r][0])[c4];
    }
}

extern "C" int nemochonk_gdp_recurrent_wy_bf16(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, void* wy_scratch, int wy_max_chunks, void* out_bf16,
    int S, int H, int d_k, int d_v, int num_hh)
{
    if (S <= 0 || H <= 0) return 0;
    if (d_k != 128 || d_v != 64) {
        fprintf(stderr, "nemochonk_gdp_recurrent_wy_bf16: unsupported d_k=%d d_v=%d\n", d_k, d_v);
        return -1;
    }
    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(q_bf16);
    const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(k_bf16);
    const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(v_bf16);
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out_bf16);

    int done = 0;
    if ((num_hh == 2 || num_hh == 3) && wy_scratch != nullptr && wy_max_chunks > 0) {
        int chunk_toks = (num_hh == 2) ? 32 : 16;
        if (S >= chunk_toks) {
            int total_chunks = S / chunk_toks;
            int c_off = 0;
            while (c_off < total_chunks) {
                int nc = total_chunks - c_off;
                if (nc > wy_max_chunks) nc = wy_max_chunks;
                int tok_off = c_off * chunk_toks;
                dim3 g_prep(H, nc);
                dim3 g_scan(H, 4);
                if (num_hh == 2) {
                    nc_gdp_wy_prep_kernel<2><<<g_prep, 128, 0, nc_stream()>>>(
                        qp + (size_t)tok_off * H * 128,
                        kp + (size_t)tok_off * H * 2 * 128,
                        vp + (size_t)tok_off * H * 2 * 64,
                        g_f32 + (size_t)tok_off * H,
                        beta_f32 + (size_t)tok_off * H * 2,
                        reinterpret_cast<uint8_t*>(wy_scratch), H, nc);
                    NC_CHECK_RET(cudaGetLastError());
                    nc_gdp_wy_scan_kernel<2><<<g_scan, 128, 0, nc_stream()>>>(
                        reinterpret_cast<const uint8_t*>(wy_scratch),
                        state_f32, op + (size_t)tok_off * H * 64, H, nc);
                    NC_CHECK_RET(cudaGetLastError());
                } else {
                    nc_gdp_wy_prep_kernel<3><<<g_prep, 128, 0, nc_stream()>>>(
                        qp + (size_t)tok_off * H * 128,
                        kp + (size_t)tok_off * H * 3 * 128,
                        vp + (size_t)tok_off * H * 3 * 64,
                        g_f32 + (size_t)tok_off * H,
                        beta_f32 + (size_t)tok_off * H * 3,
                        reinterpret_cast<uint8_t*>(wy_scratch), H, nc);
                    NC_CHECK_RET(cudaGetLastError());
                    nc_gdp_wy_scan_kernel<3><<<g_scan, 128, 0, nc_stream()>>>(
                        reinterpret_cast<const uint8_t*>(wy_scratch),
                        state_f32, op + (size_t)tok_off * H * 64, H, nc);
                    NC_CHECK_RET(cudaGetLastError());
                }
                c_off += nc;
            }
            done = total_chunks * chunk_toks;
        }
    }

    int rem = S - done;
    if (rem > 0) {
        dim3 grid(H, 4);
        nc_gdp_recurrent_dk128_dv64_kernel<<<grid, 128, 0, nc_stream()>>>(
            qp + (size_t)done * H * 128,
            kp + (size_t)done * H * num_hh * 128,
            vp + (size_t)done * H * num_hh * 64,
            g_f32 + (size_t)done * H,
            beta_f32 + (size_t)done * H * num_hh,
            state_f32,
            op + (size_t)done * H * 64,
            rem, H, num_hh);
        NC_CHECK_RET(cudaGetLastError());
    }
    return 0;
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

// Tensor-Core BF16 WMMA DSA Indexer Score kernel for prefill (S >= 16, n_heads <= 4):
// CTA = 32 queries x 64 keys, 4 warps (each warp does 2x 16x16x16 WMMA across K=128).
// Loads s_K[64][128] ONCE per 32 queries across all 4 heads (128x HBM reduction + 150 TFLOPs!).
__global__ void nc_dsa_indexer_score_d128_wmma_kernel(
    const __nv_bfloat16* __restrict__ q_idx,   // [S, H_idx, 128]
    const __nv_bfloat16* __restrict__ w_raw,   // [S, H_idx]
    const __nv_bfloat16* __restrict__ k_cache, // [total_len, 128]
    float* __restrict__ scores,                // [S, stride_scores]
    int S, int past_len, int stride_scores, int n_heads, float w_scale)
{
    int t0 = blockIdx.y * 32;
    int t_cnt = min(32, S - t0);
    if (t_cnt <= 0) return;
    int j0 = blockIdx.x * 64;
    int max_valid = past_len + t0 + t_cnt;
    if (j0 >= max_valid) return;

    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;

    __shared__ __align__(16) __nv_bfloat16 s_K[64][128]; // 16 KiB
    __shared__ __align__(16) __nv_bfloat16 s_Q[32][128]; // 8 KiB
    __shared__ __align__(16) float s_tot[32][64];        // 8 KiB
    __shared__ __align__(16) float s_tmp[32][64];        // 8 KiB
    __shared__ float s_w[32][4];

    // Load s_w[32][4]
    if (tid < t_cnt * n_heads) {
        int dt = tid / n_heads;
        int h = tid - dt * n_heads;
        s_w[dt][h] = __bfloat162float(__ldg(w_raw + (size_t)(t0 + dt) * n_heads + h)) * w_scale;
    }

    // Load s_K[64][128] once (1024 uint4 loads across 128 threads -> 8 loads/thread)
    for (int u = tid; u < 64 * 16; u += 128) {
        int dj = u >> 4;
        int c8 = u & 15;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (j0 + dj < max_valid) {
            v = __ldg(reinterpret_cast<const uint4*>(k_cache + (size_t)(j0 + dj) * 128) + c8);
        }
        reinterpret_cast<uint4*>(&s_K[dj][0])[c8] = v;
    }
    __syncthreads();

    using namespace nvcuda;
    for (int h = 0; h < n_heads; ++h) {
        // Load s_Q[32][128] for head h (512 uint4 loads -> 4 loads/thread)
        for (int u = tid; u < 32 * 16; u += 128) {
            int dt = u >> 4;
            int c8 = u & 15;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (dt < t_cnt) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    q_idx + ((size_t)(t0 + dt) * n_heads + h) * 128) + c8);
            }
            reinterpret_cast<uint4*>(&s_Q[dt][0])[c8] = v;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.0f);
        wmma::fill_fragment(acc1, 0.0f);

        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a0, a1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
            wmma::load_matrix_sync(b, &s_K[warp * 16][k], 128);
            wmma::load_matrix_sync(a0, &s_Q[0][k], 128);
            wmma::mma_sync(acc0, a0, b, acc0);
            wmma::load_matrix_sync(a1, &s_Q[16][k], 128);
            wmma::mma_sync(acc1, a1, b, acc1);
        }
        wmma::store_matrix_sync(&s_tmp[0][warp * 16], acc0, 64, wmma::mem_row_major);
        wmma::store_matrix_sync(&s_tmp[16][warp * 16], acc1, 64, wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < t_cnt * 64; idx += 128) {
            int dt = idx >> 6;
            int dj = idx & 63;
            float contrib = s_w[dt][h] * fmaxf(0.0f, s_tmp[dt][dj]);
            s_tot[dt][dj] = (h == 0) ? contrib : (s_tot[dt][dj] + contrib);
        }
        __syncthreads();
    }

    // Write valid causal scores to global memory (coalesced across dj)
    for (int idx = tid; idx < t_cnt * 64; idx += 128) {
        int dt = idx >> 6;
        int dj = idx & 63;
        int j = j0 + dj;
        if (j < past_len + t0 + dt + 1) {
            scores[(size_t)(t0 + dt) * stride_scores + j] = s_tot[dt][dj];
        }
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

// Fast 2-pass 12-bit + 12-bit (24-bit precision, 3 vectorized float4 scans vs 6 scalar scans!)
// radix select top-K per query t for prefill (works up to 1M+ context, 16x less smem atomic contention).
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
    __shared__ int s_hist[4096]; // 16 KiB
    __shared__ uint32_t s_b0, s_b1;
    __shared__ int s_gt0, s_gt1, s_rem1;
    __shared__ int s_out_gt0, s_out_gt1, s_out_eq;

    // Pass 1: 12-bit MSB histogram (bits 31..20) using float4 loads when 16B-aligned
    for (int b = tid; b < 4096; b += 256) s_hist[b] = 0;
    __syncthreads();

    bool aligned16 = (((uintptr_t)sc & 15u) == 0u);
    int n4 = aligned16 ? (valid_len >> 2) : 0;
    const float4* sc4 = reinterpret_cast<const float4*>(sc);
    for (int i = tid; i < n4; i += 256) {
        float4 v = __ldg(sc4 + i);
        atomicAdd(&s_hist[nc_float_to_ordered_u32(v.x) >> 20], 1);
        atomicAdd(&s_hist[nc_float_to_ordered_u32(v.y) >> 20], 1);
        atomicAdd(&s_hist[nc_float_to_ordered_u32(v.z) >> 20], 1);
        atomicAdd(&s_hist[nc_float_to_ordered_u32(v.w) >> 20], 1);
    }
    for (int i = (n4 << 2) + tid; i < valid_len; i += 256) {
        atomicAdd(&s_hist[nc_float_to_ordered_u32(__ldg(sc + i)) >> 20], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        uint32_t chosen = 0;
        for (int b = 4095; b >= 0; --b) {
            int c = s_hist[b];
            if (acc + c >= topk) {
                chosen = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_b0 = chosen;
        s_gt0 = acc;
        s_rem1 = topk - acc;
        s_out_gt0 = 0;
    }
    __syncthreads();

    // Pass 2: Fused emit (bin0 > b0) into out_row[0..gt0) + 12-bit hist (bits 19..8) for bin0 == b0
    for (int b = tid; b < 4096; b += 256) s_hist[b] = 0;
    __syncthreads();

    uint32_t b0 = s_b0;
    for (int i = tid; i < n4; i += 256) {
        float4 v = __ldg(sc4 + i);
        float vals[4] = {v.x, v.y, v.z, v.w};
        int base = i << 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t key = nc_float_to_ordered_u32(vals[k]);
            uint32_t h0 = key >> 20;
            if (h0 > b0) {
                int pos = atomicAdd(&s_out_gt0, 1);
                if (pos < topk) out_row[pos] = base + k;
            } else if (h0 == b0) {
                atomicAdd(&s_hist[(key >> 8) & 0xFFFu], 1);
            }
        }
    }
    for (int i = (n4 << 2) + tid; i < valid_len; i += 256) {
        uint32_t key = nc_float_to_ordered_u32(__ldg(sc + i));
        uint32_t h0 = key >> 20;
        if (h0 > b0) {
            int pos = atomicAdd(&s_out_gt0, 1);
            if (pos < topk) out_row[pos] = i;
        } else if (h0 == b0) {
            atomicAdd(&s_hist[(key >> 8) & 0xFFFu], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int rem1 = s_rem1;
        int acc = 0;
        uint32_t chosen = 0;
        for (int b = 4095; b >= 0; --b) {
            int c = s_hist[b];
            if (acc + c >= rem1) {
                chosen = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_b1 = chosen;
        s_gt1 = acc;
        s_out_gt1 = s_gt0;
        s_out_eq = s_gt0 + acc;
    }
    __syncthreads();

    // Pass 3: Single-pass disjoint emit for bin0 == b0:
    //   bin1 > b1 -> [gt0 .. gt0 + gt1)
    //   bin1 == b1 -> [gt0 + gt1 .. topk)
    uint32_t b1 = s_b1;
    int gt01 = s_gt0 + s_gt1;
    for (int i = tid; i < n4; i += 256) {
        float4 v = __ldg(sc4 + i);
        float vals[4] = {v.x, v.y, v.z, v.w};
        int base = i << 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t key = nc_float_to_ordered_u32(vals[k]);
            if ((key >> 20) == b0) {
                uint32_t h1 = (key >> 8) & 0xFFFu;
                if (h1 > b1) {
                    int pos = atomicAdd(&s_out_gt1, 1);
                    if (pos < gt01) out_row[pos] = base + k;
                } else if (h1 == b1) {
                    int pos = atomicAdd(&s_out_eq, 1);
                    if (pos < topk) out_row[pos] = base + k;
                }
            }
        }
    }
    for (int i = (n4 << 2) + tid; i < valid_len; i += 256) {
        uint32_t key = nc_float_to_ordered_u32(__ldg(sc + i));
        if ((key >> 20) == b0) {
            uint32_t h1 = (key >> 8) & 0xFFFu;
            if (h1 > b1) {
                int pos = atomicAdd(&s_out_gt1, 1);
                if (pos < gt01) out_row[pos] = i;
            } else if (h1 == b1) {
                int pos = atomicAdd(&s_out_eq, 1);
                if (pos < topk) out_row[pos] = i;
            }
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
    int stride_scores = (max_valid + 3) & ~3; // 16-byte aligned row stride for float4 top-K!
    if (n_heads <= 4 && S >= 16) {
        dim3 score_grid((max_valid + 63) / 64, (S + 31) / 32);
        nc_dsa_indexer_score_d128_wmma_kernel<<<score_grid, 128, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_idx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_idx_cache_bf16),
            scratch_scores_f32, S, past_len, stride_scores, n_heads, w_scale);
    } else if (n_heads <= 4 && S >= 2) {
        dim3 score_grid((max_valid + 7) / 8, (S + 7) / 8);
        nc_dsa_indexer_score_d128_qtile_kernel<<<score_grid, 256, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_idx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_idx_cache_bf16),
            scratch_scores_f32, S, past_len, stride_scores, n_heads, w_scale);
    } else {
        dim3 score_grid((max_valid + 7) / 8, S);
        nc_dsa_indexer_score_d128_kernel<<<score_grid, 256, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_idx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_idx_cache_bf16),
            scratch_scores_f32, past_len, stride_scores, n_heads, w_scale);
    }
    NC_CHECK_RET(cudaGetLastError());

    nc_dsa_radix_topk_kernel<<<S, 256, 0, nc_stream()>>>(
        scratch_scores_f32, topk_indices_out, past_len, stride_scores, topk);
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

// Multi-block (32 CTAs/token) CUDA-Graph-safe 2-pass 12-bit+12-bit parallel radix top-K!
// Eliminates the 1-SM decode stall at 128K..1M context (~2.4 ms -> ~0.07 ms per DSA layer!).
static constexpr int NC_DSA_TOPK_DEV_BLOCKS = 32;
static constexpr int NC_DSA_TOPK_WORK_STRIDE = 4128; // 4096 hist + 32 meta ints per token

__global__ void nc_dsa_topk_dev_p0_zero_kernel(
    int32_t* __restrict__ work, const int32_t* __restrict__ d_past_len, int topk)
{
    int t = blockIdx.x;
    if (*d_past_len + t + 1 <= topk) return;
    int32_t* w = work + (size_t)t * NC_DSA_TOPK_WORK_STRIDE;
    for (int i = threadIdx.x; i < 4104; i += 256) w[i] = 0;
}

__global__ void nc_dsa_topk_dev_p1_hist0_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ out,
    int32_t* __restrict__ work, const int32_t* __restrict__ d_past_len,
    int stride_scores, int topk)
{
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int valid_len = *d_past_len + t + 1;
    if (valid_len <= topk) {
        if (blockIdx.x == 0) {
            int32_t* out_row = out + (size_t)t * topk;
            for (int i = tid; i < topk; i += 256) out_row[i] = (i < valid_len) ? i : -1;
        }
        return;
    }

    __shared__ int s_h[4096];
    for (int b = tid; b < 4096; b += 256) s_h[b] = 0;
    __syncthreads();

    const float* sc = scores + (size_t)t * stride_scores;
    bool aligned16 = (((uintptr_t)sc & 15u) == 0u);
    int n4 = aligned16 ? (valid_len >> 2) : 0;
    const float4* sc4 = reinterpret_cast<const float4*>(sc);
    int stride4 = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + tid; i < n4; i += stride4) {
        float4 v = __ldg(sc4 + i);
        atomicAdd(&s_h[nc_float_to_ordered_u32(v.x) >> 20], 1);
        atomicAdd(&s_h[nc_float_to_ordered_u32(v.y) >> 20], 1);
        atomicAdd(&s_h[nc_float_to_ordered_u32(v.z) >> 20], 1);
        atomicAdd(&s_h[nc_float_to_ordered_u32(v.w) >> 20], 1);
    }
    if (!aligned16) {
        for (int i = blockIdx.x * 256 + tid; i < valid_len; i += stride4) {
            atomicAdd(&s_h[nc_float_to_ordered_u32(__ldg(sc + i)) >> 20], 1);
        }
    } else if (blockIdx.x == 0) {
        for (int i = (n4 << 2) + tid; i < valid_len; i += 256) {
            atomicAdd(&s_h[nc_float_to_ordered_u32(__ldg(sc + i)) >> 20], 1);
        }
    }
    __syncthreads();

    int32_t* g_h = work + (size_t)t * NC_DSA_TOPK_WORK_STRIDE;
    for (int b = tid; b < 4096; b += 256) {
        int c = s_h[b];
        if (c) atomicAdd(&g_h[b], c);
    }
}

__global__ void nc_dsa_topk_dev_p1_thr_kernel(
    int32_t* __restrict__ work, const int32_t* __restrict__ d_past_len, int topk)
{
    int t = blockIdx.x;
    if (*d_past_len + t + 1 <= topk) return;
    int tid = threadIdx.x;
    int32_t* w = work + (size_t)t * NC_DSA_TOPK_WORK_STRIDE;
    __shared__ int s_h[4096];
    for (int b = tid; b < 4096; b += 256) {
        s_h[b] = w[b];
        w[b] = 0; // clear for pass 2 histogram!
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        int chosen = 0;
        for (int b = 4095; b >= 0; --b) {
            int c = s_h[b];
            if (acc + c >= topk) { chosen = b; break; }
            acc += c;
        }
        w[4096] = chosen;        // b0
        w[4097] = acc;           // gt0
        w[4098] = topk - acc;    // rem1
        w[4101] = 0;             // out_gt0
    }
}

__global__ void nc_dsa_topk_dev_p2_emit0_hist1_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ out,
    int32_t* __restrict__ work, const int32_t* __restrict__ d_past_len,
    int stride_scores, int topk)
{
    int t = blockIdx.y;
    int valid_len = *d_past_len + t + 1;
    if (valid_len <= topk) return;
    int tid = threadIdx.x;
    int32_t* w = work + (size_t)t * NC_DSA_TOPK_WORK_STRIDE;
    uint32_t b0 = (uint32_t)w[4096];
    int32_t* out_row = out + (size_t)t * topk;

    __shared__ int s_h[4096];
    for (int b = tid; b < 4096; b += 256) s_h[b] = 0;
    __syncthreads();

    const float* sc = scores + (size_t)t * stride_scores;
    bool aligned16 = (((uintptr_t)sc & 15u) == 0u);
    int n4 = aligned16 ? (valid_len >> 2) : 0;
    const float4* sc4 = reinterpret_cast<const float4*>(sc);
    int stride4 = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + tid; i < n4; i += stride4) {
        float4 v = __ldg(sc4 + i);
        float vals[4] = {v.x, v.y, v.z, v.w};
        int base = i << 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t key = nc_float_to_ordered_u32(vals[k]);
            uint32_t h0 = key >> 20;
            if (h0 > b0) {
                int pos = atomicAdd(&w[4101], 1);
                if (pos < topk) out_row[pos] = base + k;
            } else if (h0 == b0) {
                atomicAdd(&s_h[(key >> 8) & 0xFFFu], 1);
            }
        }
    }
    if (!aligned16) {
        for (int i = blockIdx.x * 256 + tid; i < valid_len; i += stride4) {
            uint32_t key = nc_float_to_ordered_u32(__ldg(sc + i));
            uint32_t h0 = key >> 20;
            if (h0 > b0) {
                int pos = atomicAdd(&w[4101], 1);
                if (pos < topk) out_row[pos] = i;
            } else if (h0 == b0) {
                atomicAdd(&s_h[(key >> 8) & 0xFFFu], 1);
            }
        }
    } else if (blockIdx.x == 0) {
        for (int i = (n4 << 2) + tid; i < valid_len; i += 256) {
            uint32_t key = nc_float_to_ordered_u32(__ldg(sc + i));
            uint32_t h0 = key >> 20;
            if (h0 > b0) {
                int pos = atomicAdd(&w[4101], 1);
                if (pos < topk) out_row[pos] = i;
            } else if (h0 == b0) {
                atomicAdd(&s_h[(key >> 8) & 0xFFFu], 1);
            }
        }
    }
    __syncthreads();

    for (int b = tid; b < 4096; b += 256) {
        int c = s_h[b];
        if (c) atomicAdd(&w[b], c);
    }
}

__global__ void nc_dsa_topk_dev_p2_thr_kernel(
    int32_t* __restrict__ work, const int32_t* __restrict__ d_past_len, int topk)
{
    int t = blockIdx.x;
    if (*d_past_len + t + 1 <= topk) return;
    int tid = threadIdx.x;
    int32_t* w = work + (size_t)t * NC_DSA_TOPK_WORK_STRIDE;
    __shared__ int s_h[4096];
    for (int b = tid; b < 4096; b += 256) s_h[b] = w[b];
    __syncthreads();
    if (tid == 0) {
        int gt0 = w[4097];
        int rem1 = w[4098];
        int acc = 0;
        int chosen = 0;
        for (int b = 4095; b >= 0; --b) {
            int c = s_h[b];
            if (acc + c >= rem1) { chosen = b; break; }
            acc += c;
        }
        w[4099] = chosen;     // b1
        w[4100] = acc;        // gt1
        w[4102] = gt0;        // out_gt1 starts at gt0
        w[4103] = gt0 + acc;  // out_eq starts at gt0 + gt1
    }
}

__global__ void nc_dsa_topk_dev_p3_emit1_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ out,
    int32_t* __restrict__ work, const int32_t* __restrict__ d_past_len,
    int stride_scores, int topk)
{
    int t = blockIdx.y;
    int valid_len = *d_past_len + t + 1;
    if (valid_len <= topk) return;
    int tid = threadIdx.x;
    int32_t* w = work + (size_t)t * NC_DSA_TOPK_WORK_STRIDE;
    uint32_t b0 = (uint32_t)w[4096];
    uint32_t b1 = (uint32_t)w[4099];
    int gt01 = w[4097] + w[4100];
    int32_t* out_row = out + (size_t)t * topk;

    const float* sc = scores + (size_t)t * stride_scores;
    bool aligned16 = (((uintptr_t)sc & 15u) == 0u);
    int n4 = aligned16 ? (valid_len >> 2) : 0;
    const float4* sc4 = reinterpret_cast<const float4*>(sc);
    int stride4 = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + tid; i < n4; i += stride4) {
        float4 v = __ldg(sc4 + i);
        float vals[4] = {v.x, v.y, v.z, v.w};
        int base = i << 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t key = nc_float_to_ordered_u32(vals[k]);
            if ((key >> 20) == b0) {
                uint32_t h1 = (key >> 8) & 0xFFFu;
                if (h1 > b1) {
                    int pos = atomicAdd(&w[4102], 1);
                    if (pos < gt01) out_row[pos] = base + k;
                } else if (h1 == b1) {
                    int pos = atomicAdd(&w[4103], 1);
                    if (pos < topk) out_row[pos] = base + k;
                }
            }
        }
    }
    if (!aligned16) {
        for (int i = blockIdx.x * 256 + tid; i < valid_len; i += stride4) {
            uint32_t key = nc_float_to_ordered_u32(__ldg(sc + i));
            if ((key >> 20) == b0) {
                uint32_t h1 = (key >> 8) & 0xFFFu;
                if (h1 > b1) {
                    int pos = atomicAdd(&w[4102], 1);
                    if (pos < gt01) out_row[pos] = i;
                } else if (h1 == b1) {
                    int pos = atomicAdd(&w[4103], 1);
                    if (pos < topk) out_row[pos] = i;
                }
            }
        }
    } else if (blockIdx.x == 0) {
        for (int i = (n4 << 2) + tid; i < valid_len; i += 256) {
            uint32_t key = nc_float_to_ordered_u32(__ldg(sc + i));
            if ((key >> 20) == b0) {
                uint32_t h1 = (key >> 8) & 0xFFFu;
                if (h1 > b1) {
                    int pos = atomicAdd(&w[4102], 1);
                    if (pos < gt01) out_row[pos] = i;
                } else if (h1 == b1) {
                    int pos = atomicAdd(&w[4103], 1);
                    if (pos < topk) out_row[pos] = i;
                }
            }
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
    int32_t* topk_indices_out, float* scratch_scores_f32, int32_t* scratch_work_i32,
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

    dim3 mg(NC_DSA_TOPK_DEV_BLOCKS, S);
    nc_dsa_topk_dev_p0_zero_kernel<<<S, 256, 0, nc_stream()>>>(scratch_work_i32, d_past_len, topk);
    NC_CHECK_RET(cudaGetLastError());
    nc_dsa_topk_dev_p1_hist0_kernel<<<mg, 256, 0, nc_stream()>>>(
        scratch_scores_f32, topk_indices_out, scratch_work_i32, d_past_len, stride_scores, topk);
    NC_CHECK_RET(cudaGetLastError());
    nc_dsa_topk_dev_p1_thr_kernel<<<S, 256, 0, nc_stream()>>>(scratch_work_i32, d_past_len, topk);
    NC_CHECK_RET(cudaGetLastError());
    nc_dsa_topk_dev_p2_emit0_hist1_kernel<<<mg, 256, 0, nc_stream()>>>(
        scratch_scores_f32, topk_indices_out, scratch_work_i32, d_past_len, stride_scores, topk);
    NC_CHECK_RET(cudaGetLastError());
    nc_dsa_topk_dev_p2_thr_kernel<<<S, 256, 0, nc_stream()>>>(scratch_work_i32, d_past_len, topk);
    NC_CHECK_RET(cudaGetLastError());
    nc_dsa_topk_dev_p3_emit1_kernel<<<mg, 256, 0, nc_stream()>>>(
        scratch_scores_f32, topk_indices_out, scratch_work_i32, d_past_len, stride_scores, topk);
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
        if (j < 0) break;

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
        if (j < 0) break;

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
//    - Decode & Spec Verify (S < 16): Zero-spill PRMT FP4->FP16 + __hfma2,
//      parallel warp-scan tile builder, smem-cached W2 with zero-block bitmask!
//    - Prefill (S >= 16): Single-launch GPU-bucketed BF16 WMMA Tensor Core GEMM
// ============================================================================

// Zero-memory register-only OCP MX FP4 E2M1 decode (returns 2 * val in [-12, 12];
// retained for WMMA BF16 dequant path).
// Ultra-fast register-only PRMT FP4 E2M1 -> exact IEEE FP16 (__half2) decoder (0 I2F, 0 bank conflicts!).
// Every FP4 magnitude {0, 0.5, 1, 1.5, 2, 3, 4, 6} has FP16 low byte == 0x00 and
// high byte in {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}.
// Decodes pair (nib[3:0], nib[19:16]) directly into __half2 in 5 integer instructions!
static __device__ __forceinline__ __half2 nc_fp4_pair04_to_h2(uint32_t w) {
    uint32_t sel = ((w << 4) & 0x0070u) | ((w >> 4) & 0x7000u);
    uint32_t h   = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    uint32_t sgn = (w & 0x00080008u) << 12;
    uint32_t out = h | sgn;
    return *reinterpret_cast<const __half2*>(&out);
}

// Pack 8 BF16 elements (x0..x7 in uint4) into 4 __half2 pairs: (x0,x4),(x1,x5),(x2,x6),(x3,x7)
static __device__ __forceinline__ uint4 nc_bf16x8_to_h2_pair04(uint4 v) {
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(b[0]);
    float2 f1 = __bfloat1622float2(b[1]);
    float2 f2 = __bfloat1622float2(b[2]);
    float2 f3 = __bfloat1622float2(b[3]);
    uint4 out;
    __half2* oh = reinterpret_cast<__half2*>(&out);
    oh[0] = __floats2half2_rn(f0.x, f2.x);
    oh[1] = __floats2half2_rn(f0.y, f2.y);
    oh[2] = __floats2half2_rn(f1.x, f3.x);
    oh[3] = __floats2half2_rn(f1.y, f3.y);
    return out;
}

static __device__ __forceinline__ __half2 nc_dot8_h2_acc(uint32_t word, uint4 xu, __half2 acc) {
    const __half2* xh = reinterpret_cast<const __half2*>(&xu);
    acc = __hfma2(nc_fp4_pair04_to_h2(word),       xh[0], acc);
    acc = __hfma2(nc_fp4_pair04_to_h2(word >> 4),  xh[1], acc);
    acc = __hfma2(nc_fp4_pair04_to_h2(word >> 8),  xh[2], acc);
    acc = __hfma2(nc_fp4_pair04_to_h2(word >> 12), xh[3], acc);
    return acc;
}

static __device__ __forceinline__ float nc_dot32_h2(uint4 pack, const uint4* __restrict__ sx4) {
    const __half2* x0 = reinterpret_cast<const __half2*>(sx4 + 0);
    __half2 a0 = __hmul2(nc_fp4_pair04_to_h2(pack.x),       x0[0]);
    a0 = __hfma2(nc_fp4_pair04_to_h2(pack.x >> 4),          x0[1], a0);
    a0 = __hfma2(nc_fp4_pair04_to_h2(pack.x >> 8),          x0[2], a0);
    a0 = __hfma2(nc_fp4_pair04_to_h2(pack.x >> 12),         x0[3], a0);
    a0 = nc_dot8_h2_acc(pack.y, sx4[1], a0);

    const __half2* x2 = reinterpret_cast<const __half2*>(sx4 + 2);
    __half2 a1 = __hmul2(nc_fp4_pair04_to_h2(pack.z),       x2[0]);
    a1 = __hfma2(nc_fp4_pair04_to_h2(pack.z >> 4),          x2[1], a1);
    a1 = __hfma2(nc_fp4_pair04_to_h2(pack.z >> 8),          x2[2], a1);
    a1 = __hfma2(nc_fp4_pair04_to_h2(pack.z >> 12),         x2[3], a1);
    a1 = nc_dot8_h2_acc(pack.w, sx4[3], a1);

    float2 f0 = __half22float2(a0);
    float2 f1 = __half22float2(a1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

// --- Part A: Fast S=1 Zero-Overhead PRMT+HFMA2 W1 & Smem-ZeroSkip W2 ---

// 8 warps (256 threads) -> 64 output rows/CTA (2 rows per 8-lane group -> 2x ILP & half s_x4 loads!).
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
    int tid = threadIdx.x; // 0..255
    int warp = tid >> 5;
    int lane = tid & 31;
    int row_in_warp = lane >> 3; // 0..3
    int sub_lane = lane & 7;     // 0..7
    int row0 = blockIdx.x * 64 + warp * 4 + row_in_warp;
    int row1 = row0 + 32;

    extern __shared__ uint4 s_x4[]; // [latent_dim / 8] uint4 (1.5 KiB for 768)
    const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)t * latent_dim);
    int n_u4 = latent_dim >> 3;
    for (int i = tid; i < n_u4; i += 256) {
        s_x4[i] = nc_bf16x8_to_h2_pair04(__ldg(x4 + i));
    }
    __syncthreads();

    if (row0 >= inter_dim) return;
    int e = topk_idx[tk];
    if (e < 0) {
        if (sub_lane == 0) {
            inter_out[(size_t)tk * inter_dim + row0] = __float2bfloat16(0.0f);
            if (row1 < inter_dim) inter_out[(size_t)tk * inter_dim + row1] = __float2bfloat16(0.0f);
        }
        return;
    }

    int n_blocks = latent_dim >> 5;
    size_t row_bytes = (size_t)(latent_dim >> 1);
    const uint4* wp4_0 = reinterpret_cast<const uint4*>(w1_p_ptrs[e] + (size_t)row0 * row_bytes);
    const uint8_t* ws_0 = w1_s_ptrs[e] + (size_t)row0 * n_blocks;
    bool has1 = (row1 < inter_dim);
    const uint4* wp4_1 = has1 ? reinterpret_cast<const uint4*>(w1_p_ptrs[e] + (size_t)row1 * row_bytes) : wp4_0;
    const uint8_t* ws_1 = has1 ? (w1_s_ptrs[e] + (size_t)row1 * n_blocks) : ws_0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = sub_lane; b < n_blocks; b += 8) {
        float sc0 = nc_ue8m0_to_f32(__ldg(ws_0 + b));
        uint4 pack0 = __ldg(wp4_0 + b);
        float sc1 = has1 ? nc_ue8m0_to_f32(__ldg(ws_1 + b)) : 0.0f;
        uint4 pack1 = has1 ? __ldg(wp4_1 + b) : pack0;
        const uint4* xb = s_x4 + b * 4;
        acc0 = fmaf(sc0, nc_dot32_h2(pack0, xb), acc0);
        if (has1) acc1 = fmaf(sc1, nc_dot32_h2(pack1, xb), acc1);
    }
    acc0 += __shfl_down_sync(0xffffffffu, acc0, 4, 8);
    acc0 += __shfl_down_sync(0xffffffffu, acc0, 2, 8);
    acc0 += __shfl_down_sync(0xffffffffu, acc0, 1, 8);
    if (has1) {
        acc1 += __shfl_down_sync(0xffffffffu, acc1, 4, 8);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, 2, 8);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, 1, 8);
    }

    if (sub_lane == 0) {
        float r0 = fmaxf(0.0f, clamp_scale * tanhf(acc0 * inv_scale));
        inter_out[(size_t)tk * inter_dim + row0] = __float2bfloat16(r0 * r0);
        if (has1) {
            float r1 = fmaxf(0.0f, clamp_scale * tanhf(acc1 * inv_scale));
            inter_out[(size_t)tk * inter_dim + row1] = __float2bfloat16(r1 * r1);
        }
    }
}

// Fast S=1 W2: 8 warps (256 threads) -> 16 output rows/CTA (2 simultaneous rows/warp).
// Loads inter[tk, 0..inter_dim] ONCE coalesced into smem (8 KiB) + builds 128-bit
// non-zero block bitmask so all 16 rows skip zero blocks with ZERO HBM reads!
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
    int tid = threadIdx.x; // 0..255
    int warp = tid >> 5;
    int lane = tid & 31;

    int e = topk_idx[tk];
    int row0 = blockIdx.x * 16 + warp;
    int row1 = row0 + 8;
    if (e < 0) {
        if (lane == 0) {
            if (row0 < latent_dim) partials_f32[(size_t)tk * latent_dim + row0] = 0.0f;
            if (row1 < latent_dim) partials_f32[(size_t)tk * latent_dim + row1] = 0.0f;
        }
        return;
    }

    extern __shared__ uint4 s_x4[]; // [inter_dim / 8] uint4 (8 KiB for 4096)
    __shared__ uint32_t s_nz_mask[4];
    if (tid < 4) s_nz_mask[tid] = 0u;
    __syncthreads();

    int n_u4 = inter_dim >> 3;
    int n_blocks = inter_dim >> 5;
    const uint4* x4 = reinterpret_cast<const uint4*>(inter + (size_t)tk * inter_dim);
    for (int u = tid; u < n_u4; u += 256) {
        uint4 v = __ldg(x4 + u);
        unsigned int nz = ((v.x | v.y | v.z | v.w) != 0u) ? 1u : 0u;
        s_x4[u] = nz ? nc_bf16x8_to_h2_pair04(v) : make_uint4(0u, 0u, 0u, 0u);
        nz |= __shfl_xor_sync(0xffffffffu, nz, 1);
        nz |= __shfl_xor_sync(0xffffffffu, nz, 2);
        if ((u & 3) == 0 && nz) {
            int b = u >> 2;
            atomicOr(&s_nz_mask[b >> 5], 1u << (b & 31));
        }
    }
    __syncthreads();

    if (row0 >= latent_dim) return;
    uint32_t nz0 = s_nz_mask[0], nz1 = s_nz_mask[1], nz2 = s_nz_mask[2], nz3 = s_nz_mask[3];
    float ew = topk_w[tk];
    size_t row_bytes = (size_t)(inter_dim >> 1);
    const uint4* wp4_0 = reinterpret_cast<const uint4*>(w2_p_ptrs[e] + (size_t)row0 * row_bytes);
    const uint8_t* ws_0 = w2_s_ptrs[e] + (size_t)row0 * n_blocks;
    bool has1 = (row1 < latent_dim);
    const uint4* wp4_1 = has1 ? reinterpret_cast<const uint4*>(w2_p_ptrs[e] + (size_t)row1 * row_bytes) : wp4_0;
    const uint8_t* ws_1 = has1 ? (w2_s_ptrs[e] + (size_t)row1 * n_blocks) : ws_0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        int w_idx = b >> 5;
        uint32_t m = (w_idx == 0) ? nz0 : ((w_idx == 1) ? nz1 : ((w_idx == 2) ? nz2 : nz3));
        if (!((m >> (b & 31)) & 1u)) continue;
        float sc0 = nc_ue8m0_to_f32(__ldg(ws_0 + b));
        uint4 pack0 = __ldg(wp4_0 + b);
        float sc1 = has1 ? nc_ue8m0_to_f32(__ldg(ws_1 + b)) : 0.0f;
        uint4 pack1 = has1 ? __ldg(wp4_1 + b) : pack0;
        const uint4* xb = s_x4 + b * 4;
        acc0 = fmaf(sc0, nc_dot32_h2(pack0, xb), acc0);
        if (has1) acc1 = fmaf(sc1, nc_dot32_h2(pack1, xb), acc1);
    }
    acc0 = nc_warp_reduce_sum(acc0);
    if (has1) acc1 = nc_warp_reduce_sum(acc1);
    if (lane == 0) {
        partials_f32[(size_t)tk * latent_dim + row0] = ew * acc0;
        if (has1) partials_f32[(size_t)tk * latent_dim + row1] = ew * acc1;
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

// --- Part B: Parallel Warp-Scan GPU Tile Builder (512 experts in < 2 us!) ---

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
    int tid = threadIdx.x; // 0..511 (16 warps, 1 thread per expert!)
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ int s_count[512];
    __shared__ int s_cur[512];
    __shared__ int s_warp_off[16];
    __shared__ int s_warp_nt[16];

    s_count[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_tk; i += 512) {
        int e = topk_idx[i];
        if (e >= 0 && e < 512) atomicAdd(&s_count[e], 1);
    }
    __syncthreads();

    int c = s_count[tid];
    int nt = (c > 0) ? ((c + max_tile_m - 1) / max_tile_m) : 0;

    // Warp-level inclusive scan of c and nt
    int inc_c = c;
    int inc_nt = nt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int oc = __shfl_up_sync(0xffffffffu, inc_c, d);
        int ont = __shfl_up_sync(0xffffffffu, inc_nt, d);
        if (lane >= d) {
            inc_c += oc;
            inc_nt += ont;
        }
    }
    if (lane == 31) {
        s_warp_off[warp] = inc_c;
        s_warp_nt[warp] = inc_nt;
    }
    __syncthreads();

    if (warp == 0) {
        int wc = (lane < 16) ? s_warp_off[lane] : 0;
        int wnt = (lane < 16) ? s_warp_nt[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            int oc = __shfl_up_sync(0xffffffffu, wc, d);
            int ont = __shfl_up_sync(0xffffffffu, wnt, d);
            if (lane >= d) {
                wc += oc;
                wnt += ont;
            }
        }
        if (lane < 16) {
            s_warp_off[lane] = wc;
            s_warp_nt[lane] = wnt;
        }
        if (lane == 15) {
            *d_num_tiles = wnt;
        }
    }
    __syncthreads();

    int warp_base_c = (warp > 0) ? s_warp_off[warp - 1] : 0;
    int warp_base_nt = (warp > 0) ? s_warp_nt[warp - 1] : 0;
    int off_e = warp_base_c + inc_c - c;
    int nt_e = warp_base_nt + inc_nt - nt;

    s_cur[tid] = off_e;
    for (int s = 0, ti = 0; s < c; s += max_tile_m, ++ti) {
        tile_e[nt_e + ti] = tid;
        tile_start[nt_e + ti] = off_e + s;
        tile_len[nt_e + ti] = (c - s < max_tile_m) ? (c - s) : max_tile_m;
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

// --- Part A2: Zero-Spill Grouped Unique-Expert PRMT+HFMA2 for 2 <= S <= 15 ---
// Compile-time unrolled MLEN ∈ {1, 2, 3, 4} -> 0 local-memory stack spills!

template <int MLEN>
static __device__ __forceinline__ void nc_w1_grouped_body(
    const uint4* __restrict__ s_x4,
    const uint4* __restrict__ wp4,
    const uint8_t* __restrict__ ws,
    __nv_bfloat16* __restrict__ inter_sorted,
    int m_start, int row, int n_u4, int n_blocks, int inter_dim,
    int sub_lane, float clamp_scale, float inv_scale)
{
    float acc[MLEN];
    #pragma unroll
    for (int m = 0; m < MLEN; ++m) acc[m] = 0.0f;

    for (int b = sub_lane; b < n_blocks; b += 8) {
        float sc = nc_ue8m0_to_f32(__ldg(ws + b));
        uint4 pack = __ldg(wp4 + b);
        if constexpr (MLEN == 1) {
            acc[0] = fmaf(sc, nc_dot32_h2(pack, s_x4 + b * 4), acc[0]);
        } else {
            __half2 a0[MLEN], a1[MLEN];
            {
                __half2 w0 = nc_fp4_pair04_to_h2(pack.x);
                __half2 w1 = nc_fp4_pair04_to_h2(pack.x >> 4);
                __half2 w2 = nc_fp4_pair04_to_h2(pack.x >> 8);
                __half2 w3 = nc_fp4_pair04_to_h2(pack.x >> 12);
                #pragma unroll
                for (int m = 0; m < MLEN; ++m) {
                    const __half2* xh = reinterpret_cast<const __half2*>(s_x4 + m * n_u4 + b * 4 + 0);
                    a0[m] = __hmul2(w0, xh[0]);
                    a0[m] = __hfma2(w1, xh[1], a0[m]);
                    a0[m] = __hfma2(w2, xh[2], a0[m]);
                    a0[m] = __hfma2(w3, xh[3], a0[m]);
                }
            }
            {
                __half2 w0 = nc_fp4_pair04_to_h2(pack.y);
                __half2 w1 = nc_fp4_pair04_to_h2(pack.y >> 4);
                __half2 w2 = nc_fp4_pair04_to_h2(pack.y >> 8);
                __half2 w3 = nc_fp4_pair04_to_h2(pack.y >> 12);
                #pragma unroll
                for (int m = 0; m < MLEN; ++m) {
                    const __half2* xh = reinterpret_cast<const __half2*>(s_x4 + m * n_u4 + b * 4 + 1);
                    a0[m] = __hfma2(w0, xh[0], a0[m]);
                    a0[m] = __hfma2(w1, xh[1], a0[m]);
                    a0[m] = __hfma2(w2, xh[2], a0[m]);
                    a0[m] = __hfma2(w3, xh[3], a0[m]);
                }
            }
            {
                __half2 w0 = nc_fp4_pair04_to_h2(pack.z);
                __half2 w1 = nc_fp4_pair04_to_h2(pack.z >> 4);
                __half2 w2 = nc_fp4_pair04_to_h2(pack.z >> 8);
                __half2 w3 = nc_fp4_pair04_to_h2(pack.z >> 12);
                #pragma unroll
                for (int m = 0; m < MLEN; ++m) {
                    const __half2* xh = reinterpret_cast<const __half2*>(s_x4 + m * n_u4 + b * 4 + 2);
                    a1[m] = __hmul2(w0, xh[0]);
                    a1[m] = __hfma2(w1, xh[1], a1[m]);
                    a1[m] = __hfma2(w2, xh[2], a1[m]);
                    a1[m] = __hfma2(w3, xh[3], a1[m]);
                }
            }
            {
                __half2 w0 = nc_fp4_pair04_to_h2(pack.w);
                __half2 w1 = nc_fp4_pair04_to_h2(pack.w >> 4);
                __half2 w2 = nc_fp4_pair04_to_h2(pack.w >> 8);
                __half2 w3 = nc_fp4_pair04_to_h2(pack.w >> 12);
                #pragma unroll
                for (int m = 0; m < MLEN; ++m) {
                    const __half2* xh = reinterpret_cast<const __half2*>(s_x4 + m * n_u4 + b * 4 + 3);
                    a1[m] = __hfma2(w0, xh[0], a1[m]);
                    a1[m] = __hfma2(w1, xh[1], a1[m]);
                    a1[m] = __hfma2(w2, xh[2], a1[m]);
                    a1[m] = __hfma2(w3, xh[3], a1[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < MLEN; ++m) {
                float2 f0 = __half22float2(a0[m]);
                float2 f1 = __half22float2(a1[m]);
                acc[m] = fmaf(sc, (f0.x + f0.y) + (f1.x + f1.y), acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MLEN; ++m) {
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

    int tid = threadIdx.x; // 0..255 (8 warps -> 32 rows/CTA)
    int warp = tid >> 5;
    int lane = tid & 31;
    int row_in_warp = lane >> 3; // 0..3
    int sub_lane = lane & 7;     // 0..7
    int row = blockIdx.x * 32 + warp * 4 + row_in_warp;

    int e = tile_e[tile_id];
    int m_start = tile_start[tile_id];
    int m_len = tile_len[tile_id]; // 1..4

    extern __shared__ uint4 s_x4[]; // [m_len, latent_dim / 8] uint4 (<= 6 KiB for m_len=4)
    int n_u4 = latent_dim >> 3;
    for (int m = 0; m < m_len; ++m) {
        int tok = sorted_tok[m_start + m];
        const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)tok * latent_dim);
        uint4* dst = s_x4 + (size_t)m * n_u4;
        for (int i = tid; i < n_u4; i += 256) {
            dst[i] = nc_bf16x8_to_h2_pair04(__ldg(x4 + i));
        }
    }
    __syncthreads();

    if (row >= inter_dim) return;
    int n_blocks = latent_dim >> 5;
    const uint4* wp4 = reinterpret_cast<const uint4*>(w1_p_ptrs[e] + (size_t)row * (latent_dim >> 1));
    const uint8_t* ws = w1_s_ptrs[e] + (size_t)row * n_blocks;

    if (m_len == 1) {
        nc_w1_grouped_body<1>(s_x4, wp4, ws, inter_sorted, m_start, row, n_u4, n_blocks, inter_dim, sub_lane, clamp_scale, inv_scale);
    } else if (m_len == 2) {
        nc_w1_grouped_body<2>(s_x4, wp4, ws, inter_sorted, m_start, row, n_u4, n_blocks, inter_dim, sub_lane, clamp_scale, inv_scale);
    } else if (m_len == 3) {
        nc_w1_grouped_body<3>(s_x4, wp4, ws, inter_sorted, m_start, row, n_u4, n_blocks, inter_dim, sub_lane, clamp_scale, inv_scale);
    } else {
        nc_w1_grouped_body<4>(s_x4, wp4, ws, inter_sorted, m_start, row, n_u4, n_blocks, inter_dim, sub_lane, clamp_scale, inv_scale);
    }
}

template <int MLEN>
static __device__ __forceinline__ void nc_w2_grouped_body(
    const uint4* __restrict__ s_x4,
    const uint32_t s_nz_mask[4][4],
    const uint8_t* __restrict__ wp_base,
    const uint8_t* __restrict__ ws_base,
    const float* __restrict__ sorted_w,
    float* __restrict__ y_sorted_f32,
    int m_start, int row0, int latent_dim, int inter_dim, int n_u4, int n_blocks, int lane)
{
    uint32_t any_nz[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t msk = 0u;
        #pragma unroll
        for (int m = 0; m < MLEN; ++m) msk |= s_nz_mask[m][w];
        any_nz[w] = msk;
    }

    size_t row_bytes = (size_t)(inter_dim >> 1);
    if constexpr (MLEN == 1) {
        if (row0 >= latent_dim) return;
        int row1 = row0 + 8;
        bool has1 = (row1 < latent_dim);
        const uint4* wp4_0 = reinterpret_cast<const uint4*>(wp_base + (size_t)row0 * row_bytes);
        const uint8_t* ws_0 = ws_base + (size_t)row0 * n_blocks;
        const uint4* wp4_1 = has1 ? reinterpret_cast<const uint4*>(wp_base + (size_t)row1 * row_bytes) : wp4_0;
        const uint8_t* ws_1 = has1 ? (ws_base + (size_t)row1 * n_blocks) : ws_0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = lane; b < n_blocks; b += 32) {
            int w_idx = b >> 5;
            uint32_t am = (w_idx == 0) ? any_nz[0] : ((w_idx == 1) ? any_nz[1] : ((w_idx == 2) ? any_nz[2] : any_nz[3]));
            if (!((am >> (b & 31)) & 1u)) continue;
            float sc0 = nc_ue8m0_to_f32(__ldg(ws_0 + b));
            uint4 pack0 = __ldg(wp4_0 + b);
            float sc1 = has1 ? nc_ue8m0_to_f32(__ldg(ws_1 + b)) : 0.0f;
            uint4 pack1 = has1 ? __ldg(wp4_1 + b) : pack0;
            const uint4* xb = s_x4 + b * 4;
            acc0 = fmaf(sc0, nc_dot32_h2(pack0, xb), acc0);
            if (has1) acc1 = fmaf(sc1, nc_dot32_h2(pack1, xb), acc1);
        }
        acc0 = nc_warp_reduce_sum(acc0);
        if (has1) acc1 = nc_warp_reduce_sum(acc1);
        if (lane == 0) {
            float ew = sorted_w[m_start];
            y_sorted_f32[(size_t)m_start * latent_dim + row0] = ew * acc0;
            if (has1) y_sorted_f32[(size_t)m_start * latent_dim + row1] = ew * acc1;
        }
        return;
    } else {
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            int row = row0 + ri * 8;
            if (row >= latent_dim) break;
            const uint4* wp4 = reinterpret_cast<const uint4*>(wp_base + (size_t)row * row_bytes);
            const uint8_t* ws = ws_base + (size_t)row * n_blocks;

            float acc[MLEN];
            #pragma unroll
            for (int m = 0; m < MLEN; ++m) acc[m] = 0.0f;

            for (int b = lane; b < n_blocks; b += 32) {
                int w_idx = b >> 5;
                uint32_t bit = 1u << (b & 31);
                uint32_t am = (w_idx == 0) ? any_nz[0] : ((w_idx == 1) ? any_nz[1] : ((w_idx == 2) ? any_nz[2] : any_nz[3]));
                if ((am & bit) == 0u) continue;

                float sc = nc_ue8m0_to_f32(__ldg(ws + b));
                uint4 pack = __ldg(wp4 + b);
                #pragma unroll
                for (int m = 0; m < MLEN; ++m) {
                    if (s_nz_mask[m][w_idx] & bit) {
                        acc[m] = fmaf(sc, nc_dot32_h2(pack, s_x4 + m * n_u4 + b * 4), acc[m]);
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < MLEN; ++m) {
                float a = nc_warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    y_sorted_f32[(size_t)(m_start + m) * latent_dim + row] = sorted_w[m_start + m] * a;
                }
            }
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

    int tid = threadIdx.x; // 0..255 (8 warps -> 16 rows/CTA)
    int warp = tid >> 5;
    int lane = tid & 31;

    int e = tile_e[tile_id];
    int m_start = tile_start[tile_id];
    int m_len = tile_len[tile_id]; // 1..4
    int n_u4 = inter_dim >> 3;
    int n_blocks = inter_dim >> 5;

    extern __shared__ uint4 s_x4[]; // [m_len, inter_dim / 8] uint4 (<= 32 KiB for m_len=4)
    __shared__ uint32_t s_nz_mask[4][4];
    if (tid < 16) s_nz_mask[tid >> 2][tid & 3] = 0u;
    __syncthreads();

    for (int m = 0; m < m_len; ++m) {
        const uint4* x4 = reinterpret_cast<const uint4*>(inter_sorted + (size_t)(m_start + m) * inter_dim);
        uint4* dst = s_x4 + (size_t)m * n_u4;
        for (int u = tid; u < n_u4; u += 256) {
            uint4 v = __ldg(x4 + u);
            unsigned int nz = ((v.x | v.y | v.z | v.w) != 0u) ? 1u : 0u;
            dst[u] = nz ? nc_bf16x8_to_h2_pair04(v) : make_uint4(0u, 0u, 0u, 0u);
            nz |= __shfl_xor_sync(0xffffffffu, nz, 1);
            nz |= __shfl_xor_sync(0xffffffffu, nz, 2);
            if ((u & 3) == 0 && nz) {
                int b = u >> 2;
                atomicOr(&s_nz_mask[m][b >> 5], 1u << (b & 31));
            }
        }
    }
    __syncthreads();

    int row0 = blockIdx.x * 16 + warp;
    const uint8_t* wp_base = w2_p_ptrs[e];
    const uint8_t* ws_base = w2_s_ptrs[e];

    if (m_len == 1) {
        nc_w2_grouped_body<1>(s_x4, s_nz_mask, wp_base, ws_base, sorted_w, y_sorted_f32, m_start, row0, latent_dim, inter_dim, n_u4, n_blocks, lane);
    } else if (m_len == 2) {
        nc_w2_grouped_body<2>(s_x4, s_nz_mask, wp_base, ws_base, sorted_w, y_sorted_f32, m_start, row0, latent_dim, inter_dim, n_u4, n_blocks, lane);
    } else if (m_len == 3) {
        nc_w2_grouped_body<3>(s_x4, s_nz_mask, wp_base, ws_base, sorted_w, y_sorted_f32, m_start, row0, latent_dim, inter_dim, n_u4, n_blocks, lane);
    } else {
        nc_w2_grouped_body<4>(s_x4, s_nz_mask, wp_base, ws_base, sorted_w, y_sorted_f32, m_start, row0, latent_dim, inter_dim, n_u4, n_blocks, lane);
    }
}

// Fast PRMT FP4->FP16 decode for 8 nibbles into 4x half2 in [0,4,1,5,2,6,3,7] layout, scaled by h_sc!
static __device__ __forceinline__ void nc_dequant8_u32_to_h2_pair04(
    uint32_t w, __half2 h_sc, __half2* dst)
{
    dst[0] = __hmul2(nc_fp4_pair04_to_h2(w),        h_sc);
    dst[1] = __hmul2(nc_fp4_pair04_to_h2(w >> 4),   h_sc);
    dst[2] = __hmul2(nc_fp4_pair04_to_h2(w >> 8),   h_sc);
    dst[3] = __hmul2(nc_fp4_pair04_to_h2(w >> 12),  h_sc);
}

// Grouped W1 FP16-WMMA Tensor Core kernel with register-only PRMT FP4->FP16 decode!
// CTA = 16 tokens x 64 N-rows, TK = 32 (1 MXFP4 block). Both s_A & s_B use pair04 K-permutation!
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

    __shared__ __align__(16) __half s_A[16][32];
    __shared__ __align__(16) __half s_B[64][32];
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
        // 1. Load s_A[16][32] in pair04 FP16 layout via 64 uint4 loads (threads 0..63)
        if (tid < 64) {
            int m = tid >> 2;
            int c4 = tid & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            int tok = s_tok[m];
            if (tok >= 0) {
                uint4 raw = __ldg(reinterpret_cast<const uint4*>(X + (size_t)tok * latent_dim + b * 32) + c4);
                val = nc_bf16x8_to_h2_pair04(raw);
            }
            reinterpret_cast<uint4*>(&s_A[m][0])[c4] = val;
        }
        // 2. Load & PRMT-dequant s_B[64][32] in pair04 FP16 layout (64x scale shift avoids FP16 subnormals)
        {
            float sc64 = 32.0f * nc_ue8m0_to_f32(__ldg(ws_e + (size_t)n_row * n_blocks + b)); // 64 * 0.5 * scale
            __half2 h_sc = __float2half2_rn(sc64);
            uint2 pack2 = __ldg(reinterpret_cast<const uint2*>(wp_e + (size_t)n_row * half_k + b * 16) + half_b);
            __half2* dst = reinterpret_cast<__half2*>(&s_B[r_b][half_b * 16]);
            nc_dequant8_u32_to_h2_pair04(pack2.x, h_sc, dst);
            nc_dequant8_u32_to_h2_pair04(pack2.y, h_sc, dst + 4);
        }
        __syncthreads();

        // 3. 2x FP16 WMMA 16x16x16 per warp
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0, b1;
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

    float inv_sc64 = inv_scale * (1.0f / 64.0f);
    for (int idx = tid; idx < m_len * 64; idx += 128) {
        int m = idx >> 6;
        int n = idx & 63;
        float c = clamp_scale * tanhf(s_C[m][n] * inv_sc64);
        float r = fmaxf(0.0f, c);
        inter_sorted[(size_t)(m_start + m) * inter_dim + n0 + n] = __float2bfloat16(r * r);
    }
}

// Grouped W2 FP16-WMMA Tensor Core kernel with PRMT FP4->FP16 decode + zero-K-block skip!
// Skips entire 32-K blocks when all active rows in inter_sorted are 0 (clamped ReLU^2 sparsity!).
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

    __shared__ __align__(16) __half s_A[16][32];
    __shared__ __align__(16) __half s_B[64][32];
    __shared__ __align__(16) float s_C[16][64];
    __shared__ float s_w[16];

    if (tid < 16) {
        s_w[tid] = (tid < m_len) ? (sorted_w[m_start + tid] * (1.0f / 64.0f)) : 0.0f;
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
        // 1. Load s_A[16][32] and detect all-zero K-block BEFORE touching HBM weights!
        int nz = 0;
        if (tid < 64) {
            int m = tid >> 2;
            int c4 = tid & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (m < m_len) {
                uint4 raw = __ldg(reinterpret_cast<const uint4*>(inter_sorted + (size_t)(m_start + m) * inter_dim + b * 32) + c4);
                if ((raw.x | raw.y | raw.z | raw.w) != 0u) {
                    nz = 1;
                    val = nc_bf16x8_to_h2_pair04(raw);
                }
            }
            reinterpret_cast<uint4*>(&s_A[m][0])[c4] = val;
        }
        if (!__syncthreads_or(nz)) continue;

        // 2. Load & PRMT-dequant s_B[64][32] in pair04 FP16 layout
        {
            float sc64 = 32.0f * nc_ue8m0_to_f32(__ldg(ws_e + (size_t)n_row * n_blocks + b));
            __half2 h_sc = __float2half2_rn(sc64);
            uint2 pack2 = __ldg(reinterpret_cast<const uint2*>(wp_e + (size_t)n_row * half_k + b * 16) + half_b);
            __half2* dst = reinterpret_cast<__half2*>(&s_B[r_b][half_b * 16]);
            nc_dequant8_u32_to_h2_pair04(pack2.x, h_sc, dst);
            nc_dequant8_u32_to_h2_pair04(pack2.y, h_sc, dst + 4);
        }
        __syncthreads();

        // 3. 2x FP16 WMMA 16x16x16 per warp
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0, b1;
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

    // Prefill path (S >= 16): Single-launch GPU-bucketed BF16 WMMA Tensor Core GEMM!
    if (S >= 16 && (latent_dim & 63) == 0 && (inter_dim & 63) == 0 &&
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

    // Grouped unique-expert zero-spill PRMT+HFMA2 path for 2 <= S <= 15 (MTP Verify & B=2!)
    if (S >= 2 && S < 16 && inter_dim <= 4096 &&
        scratch_partials_f32 != nullptr && scratch_meta_i32 != nullptr) {
        int total_tk = S * topk;
        int32_t* sorted_tok  = scratch_meta_i32;
        float*   sorted_w    = reinterpret_cast<float*>(scratch_meta_i32 + total_tk);
        int32_t* inv_perm    = scratch_meta_i32 + 2 * total_tk;
        int32_t* tile_e      = scratch_meta_i32 + 3 * total_tk;
        int32_t* tile_start  = scratch_meta_i32 + 4 * total_tk;
        int32_t* tile_len    = scratch_meta_i32 + 5 * total_tk;
        int32_t* d_num_tiles = scratch_meta_i32 + 6 * total_tk;

        int max_m = (S < 4) ? S : 4;
        nc_moe_build_tiles_kernel<<<1, 512, 0, nc_stream()>>>(
            d_topk_idx, d_topk_w, sorted_tok, sorted_w, inv_perm,
            tile_e, tile_start, tile_len, d_num_tiles, total_tk, topk, max_m);
        NC_CHECK_RET(cudaGetLastError());

        size_t smem1 = (size_t)max_m * latent_dim * sizeof(__half);
        dim3 g1((inter_dim + 31) / 32, total_tk);
        nc_mxfp4_w1_grouped_small_s_kernel<<<g1, 256, smem1, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            sorted_tok, tile_e, tile_start, tile_len, d_num_tiles,
            d_w1_p_ptrs, d_w1_s_ptrs,
            reinterpret_cast<__nv_bfloat16*>(scratch_inter_bf16),
            latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale);
        NC_CHECK_RET(cudaGetLastError());

        static volatile uint32_t s_w2_carveout_devs = 0u;
        int cur_dev = 0;
        cudaGetDevice(&cur_dev);
        uint32_t dev_bit = 1u << (cur_dev & 31);
        if ((s_w2_carveout_devs & dev_bit) == 0u) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(nc_stream(), &cap_st) == cudaSuccess &&
                cap_st == cudaStreamCaptureStatusNone) {
                cudaFuncSetAttribute(
                    nc_mxfp4_w2_grouped_small_s_kernel,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    100);
                s_w2_carveout_devs |= dev_bit;
            }
        }
        size_t smem2 = (size_t)max_m * inter_dim * sizeof(__half);
        dim3 g2((latent_dim + 15) / 16, total_tk);
        nc_mxfp4_w2_grouped_small_s_kernel<<<g2, 256, smem2, nc_stream()>>>(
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

    // Fast S=1 Decode path: PRMT+HFMA2 W1 (64 rows/CTA) + Smem-ZeroSkip W2 (16 rows/CTA)!
    size_t smem1 = (size_t)latent_dim * sizeof(__half);
    dim3 g1((inter_dim + 63) / 64, S * topk);
    nc_mxfp4_w1_vec_kernel<<<g1, 256, smem1, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        d_topk_idx, d_w1_p_ptrs, d_w1_s_ptrs,
        reinterpret_cast<__nv_bfloat16*>(scratch_inter_bf16),
        topk, latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale);
    NC_CHECK_RET(cudaGetLastError());

    size_t smem2 = (size_t)inter_dim * sizeof(__half);
    dim3 g2((latent_dim + 15) / 16, S * topk);
    nc_mxfp4_w2_vec_parallel_kernel<<<g2, 256, smem2, nc_stream()>>>(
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
// 6b. Backward dX for the Frozen-Expert MXFP4 Latent MoE (Part 2A, plan §2.2).
//     All 512 routed MXFP4 experts are frozen -> backward NEVER computes dW;
//     only dX = dY @ W_e is needed. Contract: see the file-top comment block.
// ============================================================================

// Natural-order OCP MX FP4 E2M1 decode: 8 nibbles (low -> high) into 4
// __nv_bfloat162, scaled by the exact UE8M0 block scale `sc`.
// Uses native SM80 BF16 WMMA Tensor Cores (8-bit exponent -> exact down to
// 2^-126 with zero FP16 subnormal underflow on tiny scales or tiny dY grads!).
static __device__ __forceinline__ void nc_fp4_nib8_to_bf16x2_natural(uint32_t w, float sc, __nv_bfloat162* dst) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = c_nc_fp4_lut[w & 0xFu] * sc;
        float b = c_nc_fp4_lut[(w >> 4) & 0xFu] * sc;
        dst[i] = __floats2bfloat162_rn(a, b);
        w >>= 8;
    }
}

// CSR-sorted Forward MXFP4 Grouped GEMM (Part 2A training op twin of dx):
//   Y_sorted [M, N] = X_sorted [M, K] @ W_e [N, K]^T   (CSR-sorted by expert).
// Uses native SM80 BF16 WMMA Tensor Cores + FP32 accumulation + zero-K-block
// sparsity skip. Full BF16 dynamic range (10^-38 .. 10^38) matches PyTorch
// BF16 linear + UE8M0 scales down to 2^-126 without overflow or underflow!
// When clamp_scale > 0.0f:
//   - writes clamped_relu2(h) to Y_sorted [M, N]
//   - if H_pre_sorted != nullptr, ALSO writes pre-activation h to H_pre_sorted [M, N]
//     in the exact same launch so backward has saved h with zero extra HBM read/GEMM!
// When clamp_scale <= 0.0f:
//   - writes raw h = X @ W^T to Y_sorted [M, N].
// Grid: (N/64, E), CTA = 128 threads (4 warps). Required: K % 32 == 0, N % 64 == 0.
__global__ void nc_mxfp4_fwd_grouped_kernel(
    const __nv_bfloat16* __restrict__ X_sorted,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    const int32_t* __restrict__ csr_offsets,
    __nv_bfloat16* __restrict__ Y_sorted,
    __nv_bfloat16* __restrict__ H_pre_sorted, // optional, only used when clamp_scale > 0
    int K, int N, float clamp_scale)
{
    int e = blockIdx.y;
    int m_start = csr_offsets[e];
    int m_end = csr_offsets[e + 1];
    if (m_start >= m_end) return;
    int n0 = blockIdx.x * 64;

    int tid = threadIdx.x; // 0..127
    int warp = tid >> 5;

    __shared__ __align__(16) __nv_bfloat16 s_A[16][32];
    __shared__ __align__(16) __nv_bfloat16 s_B[64][32];
    __shared__ __align__(16) float s_C[16][64];

    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;

    int n_blocks = K >> 5;
    int half_k = K >> 1;
    const uint8_t* wp_e = w_packed + (size_t)e * (size_t)N * (size_t)half_k;
    const uint8_t* ws_e = w_scales + (size_t)e * (size_t)N * (size_t)n_blocks;

    int r_b = tid >> 1;    // 0..63
    int half_b = tid & 1;  // 0 or 1
    int n_row = n0 + r_b;
    const bool apply_act = (clamp_scale > 0.0f);
    const float inv_cs = apply_act ? (1.0f / clamp_scale) : 0.0f;

    for (int m0 = m_start; m0 < m_end; m0 += 16) {
        int m_len = (m_end - m0 < 16) ? (m_end - m0) : 16;
        wmma::fill_fragment(acc, 0.0f);

        for (int b = 0; b < n_blocks; ++b) {
            // 1. Direct uint4 BF16 load into s_A[16][32] + detect all-zero K-block
            int nz = 0;
            if (tid < 64) {
                int m = tid >> 2;
                int c4 = tid & 3;
                uint4 val = make_uint4(0u, 0u, 0u, 0u);
                if (m < m_len) {
                    val = __ldg(reinterpret_cast<const uint4*>(
                        X_sorted + (size_t)(m0 + m) * (size_t)K + (size_t)(b * 32)) + c4);
                    if ((val.x | val.y | val.z | val.w) != 0u) {
                        nz = 1;
                    }
                }
                reinterpret_cast<uint4*>(&s_A[m][0])[c4] = val;
            }
            if (!__syncthreads_or(nz)) continue;

            // 2. Dequant W_e[n0..n0+64, b*32..b*32+32) directly into BF16 s_B[64][32]
            {
                float sc = nc_ue8m0_to_f32(__ldg(ws_e + (size_t)n_row * (size_t)n_blocks + (size_t)b));
                uint2 pack2 = __ldg(reinterpret_cast<const uint2*>(
                    wp_e + (size_t)n_row * (size_t)half_k + (size_t)(b * 16)) + half_b);
                __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&s_B[r_b][half_b * 16]);
                nc_fp4_nib8_to_bf16x2_natural(pack2.x, sc, dst);
                nc_fp4_nib8_to_bf16x2_natural(pack2.y, sc, dst + 4);
            }
            __syncthreads();

            // 3. 2x Native SM80 BF16 WMMA 16x16x16 per warp (FP32 accumulate)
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
            size_t out_off = (size_t)(m0 + m) * (size_t)N + (size_t)(n0 + n);
            float h_val = s_C[m][n];
            if (apply_act) {
                if (H_pre_sorted != nullptr) {
                    H_pre_sorted[out_off] = __float2bfloat16(h_val);
                }
                float c = clamp_scale * tanhf(h_val * inv_cs);
                float r = fmaxf(0.0f, c);
                Y_sorted[out_off] = __float2bfloat16(r * r);
            } else {
                Y_sorted[out_off] = __float2bfloat16(h_val);
            }
        }
        __syncthreads();
    }
}

extern "C" int nemochonk_mxfp4_grouped_gemm_fwd_bf16(
    const void* X_sorted_bf16,
    const uint8_t* w_packed,
    const uint8_t* w_scales,
    const int32_t* csr_offsets,
    void* Y_sorted_bf16,
    void* H_pre_sorted_bf16,
    int M, int E, int K, int N, float clamp_scale)
{
    if (M <= 0 || E <= 0) return 0;
    if (X_sorted_bf16 == nullptr || w_packed == nullptr || w_scales == nullptr ||
        csr_offsets == nullptr || Y_sorted_bf16 == nullptr) return -1;
    if ((K & 31) != 0 || (N & 63) != 0) {
        fprintf(stderr,
            "nemochonk_mxfp4_grouped_gemm_fwd: bad dims (M=%d E=%d K=%d N=%d); need K%%32==0, N%%64==0\n",
            M, E, K, N);
        return -1;
    }
    dim3 grid(N / 64, E);
    nc_mxfp4_fwd_grouped_kernel<<<grid, 128, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_sorted_bf16),
        w_packed, w_scales, csr_offsets,
        reinterpret_cast<__nv_bfloat16*>(Y_sorted_bf16),
        H_pre_sorted_bf16 != nullptr ? reinterpret_cast<__nv_bfloat16*>(H_pre_sorted_bf16) : nullptr,
        K, N, clamp_scale);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Exact derivative of the forward clamped-ReLU^2 activation
// (f(h) = (max(0, clamp_scale*tanh(h/clamp_scale)))^2 — cpu_oracle.rs
// `clamped_relu2`): f'(h) = 2*c*(1 - (c/clamp_scale)^2) for c > 0 else 0,
// c = clamp_scale*tanh(h/clamp_scale). (Plan shorthand: 2*relu(h)*(h<clamp).)
static __device__ __forceinline__ float nc_clamped_relu2_deriv(float h, float clamp_scale, float inv_scale) {
    float c = clamp_scale * tanhf(h * inv_scale);
    if (c <= 0.0f) return 0.0f;
    float t = c * inv_scale;
    return 2.0f * c * (1.0f - t * t);
}

// CTA = 128 threads (4 warps), 16 CSR rows x 64 N-cols, K-tile = 32.
// Grid: (N/64, E) — blockIdx.y = CSR group (= expert); rows looped in chunks
// of 16. A = dY_eff [M, K] (native BF16, derivative fused in-register);
// B = W_e [K, N] MXFP4 (dequant-in-register to BF16, row_major WMMA, ldm = 64);
// Native SM80 BF16 WMMA + FP32 accumulation (zero FP16 grad underflow!).
__global__ void nc_mxfp4_dx_grouped_kernel(
    const __nv_bfloat16* __restrict__ dY_sorted,
    const __nv_bfloat16* __restrict__ h_sorted,   // may be null -> skip derivative
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    const int32_t* __restrict__ csr_offsets,
    __nv_bfloat16* __restrict__ dX_sorted,
    int K, int N, float clamp_scale)
{
    int e = blockIdx.y;
    int m_start = csr_offsets[e];
    int m_end = csr_offsets[e + 1];
    if (m_start >= m_end) return;
    int n0 = blockIdx.x * 64;

    int tid = threadIdx.x; // 0..127
    int warp = tid >> 5;

    __shared__ __align__(16) __nv_bfloat16 s_A[16][32];
    __shared__ __align__(16) __nv_bfloat16 s_B[32][64];
    __shared__ __align__(16) float s_C[16][64];

    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;

    int n_blocks = K >> 5;
    int half_n = N >> 1;
    int n_blk = N >> 5;
    const uint8_t* wp_e = w_packed + (size_t)e * (size_t)K * (size_t)half_n;
    const uint8_t* ws_e = w_scales + (size_t)e * (size_t)K * (size_t)n_blk;
    float inv_cs = 1.0f / clamp_scale;

    for (int m0 = m_start; m0 < m_end; m0 += 16) {
        int m_len = (m_end - m0 < 16) ? (m_end - m0) : 16;
        wmma::fill_fragment(acc, 0.0f);

        for (int b = 0; b < n_blocks; ++b) {
            int k0 = b * 32;
            // 1. s_A[16][32] <- dY_eff tile (native BF16, derivative fused when h_sorted != null)
            int nz = 0;
            if (tid < 64) {
                int m = tid >> 2;
                int c4 = tid & 3;
                __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&s_A[m][c4 * 8]);
                if (m < m_len) {
                    size_t off = (size_t)(m0 + m) * (size_t)K + (size_t)k0 + (size_t)(c4 * 8);
                    uint4 dy = __ldg(reinterpret_cast<const uint4*>(dY_sorted + off));
                    if (h_sorted != nullptr) {
                        const __nv_bfloat162* dyb = reinterpret_cast<const __nv_bfloat162*>(&dy);
                        uint4 hh = __ldg(reinterpret_cast<const uint4*>(h_sorted + off));
                        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hh);
                        uint4 out_u4;
                        __nv_bfloat162* outb = reinterpret_cast<__nv_bfloat162*>(&out_u4);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 dyf = __bfloat1622float2(dyb[j]);
                            float2 hf = __bfloat1622float2(hb[j]);
                            float d0 = nc_clamped_relu2_deriv(hf.x, clamp_scale, inv_cs);
                            float d1 = nc_clamped_relu2_deriv(hf.y, clamp_scale, inv_cs);
                            outb[j] = __floats2bfloat162_rn(dyf.x * d0, dyf.y * d1);
                        }
                        if ((out_u4.x | out_u4.y | out_u4.z | out_u4.w) != 0u) nz = 1;
                        *reinterpret_cast<uint4*>(dst) = out_u4;
                    } else {
                        if ((dy.x | dy.y | dy.z | dy.w) != 0u) nz = 1;
                        *reinterpret_cast<uint4*>(dst) = dy;
                    }
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (!__syncthreads_or(nz)) continue;

            // 2. s_B[32][64] <- dequant W_e[k0+kl][n0..n0+64) directly to BF16
            {
                int kl = tid >> 2;   // 0..31 (W row within the K-tile)
                int ns = tid & 3;    // 0..3 (16-nibble slice)
                size_t row_off = (size_t)(k0 + kl) * (size_t)half_n + (size_t)(n0 >> 1) + (size_t)(ns * 8);
                uint2 pack2 = __ldg(reinterpret_cast<const uint2*>(wp_e + row_off));
                int sb = (n0 >> 5) + (ns >> 1);
                float sc = nc_ue8m0_to_f32(__ldg(ws_e + (size_t)(k0 + kl) * (size_t)n_blk + (size_t)sb));
                __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&s_B[kl][ns * 16]);
                nc_fp4_nib8_to_bf16x2_natural(pack2.x, sc, dst);
                nc_fp4_nib8_to_bf16x2_natural(pack2.y, sc, dst + 4);
            }
            __syncthreads();

            // 3. 2x Native SM80 BF16 WMMA 16x16x16 per warp (warp owns N-cols [warp*16, +16))
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a0, a1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b0, b1;
            wmma::load_matrix_sync(a0, &s_A[0][0], 32);
            wmma::load_matrix_sync(a1, &s_A[0][16], 32);
            wmma::load_matrix_sync(b0, &s_B[0][warp * 16], 64);
            wmma::load_matrix_sync(b1, &s_B[16][warp * 16], 64);
            wmma::mma_sync(acc, a0, b0, acc);
            wmma::mma_sync(acc, a1, b1, acc);
            __syncthreads();
        }

        wmma::store_matrix_sync(&s_C[0][warp * 16], acc, 64, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < m_len * 64; idx += 128) {
            int m = idx >> 6;
            int n = idx & 63;
            dX_sorted[(size_t)(m0 + m) * (size_t)N + (size_t)(n0 + n)] = __float2bfloat16(s_C[m][n]);
        }
        __syncthreads();
    }
}

extern "C" int nemochonk_mxfp4_grouped_gemm_dx_bf16(
    const void* dY_sorted_bf16,
    const void* h_sorted_bf16,
    const uint8_t* w_packed,
    const uint8_t* w_scales,
    const int32_t* csr_offsets,
    void* dX_sorted_bf16,
    int M, int E, int K, int N, float clamp_scale)
{
    if (M <= 0 || E <= 0) return 0;
    if (dY_sorted_bf16 == nullptr || w_packed == nullptr || w_scales == nullptr ||
        csr_offsets == nullptr || dX_sorted_bf16 == nullptr) return -1;
    if ((K & 31) != 0 || (N & 63) != 0 || clamp_scale <= 0.0f) {
        fprintf(stderr,
            "nemochonk_mxfp4_grouped_gemm_dx: bad dims (M=%d E=%d K=%d N=%d clamp_scale=%g); need K%%32==0, N%%64==0\n",
            M, E, K, N, clamp_scale);
        return -1;
    }
    dim3 grid(N / 64, E);
    nc_mxfp4_dx_grouped_kernel<<<grid, 128, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(dY_sorted_bf16),
        h_sorted_bf16 != nullptr ? reinterpret_cast<const __nv_bfloat16*>(h_sorted_bf16) : nullptr,
        w_packed, w_scales, csr_offsets,
        reinterpret_cast<__nv_bfloat16*>(dX_sorted_bf16),
        K, N, clamp_scale);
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

// ============================================================================
// 9. W4 Group-32 Hardware __dp4a Draft LM Head (453 MB vs 805 MB INT8 -> ~290 us!)
//    Used ONLY for MTP speculative drafting; target verification stays exact BF16.
// ============================================================================

// Quantize BF16 [N, K] (K % 32 == 0) -> packed symmetric INT4 (q + 8 in [1..15], 2 nibbles/byte)
// + FP16 group-32 scales [N, K/32].
__global__ void nc_quantize_bf16_to_w4_g32_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_q4,
    __half* __restrict__ scales_f16,
    int N, int K)
{
    int row = blockIdx.x;
    if (row >= N) return;
    int n_groups = K >> 5;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps_per_blk = blockDim.x >> 5;

    const __nv_bfloat16* src = w_bf16 + (size_t)row * K;
    uint8_t* dst = w_q4 + (size_t)row * (K >> 1);
    __half* sc_dst = scales_f16 + (size_t)row * n_groups;

    for (int g = warp; g < n_groups; g += warps_per_blk) {
        float v = __bfloat162float(src[g * 32 + lane]);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        float sc = (amax > 1e-12f) ? (amax / 7.0f) : 1.0f;
        float inv_sc = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
        if (lane == 0) sc_dst[g] = __float2half_rn(sc);

        int q = __float2int_rn(v * inv_sc);
        q = (q < -7) ? -7 : ((q > 7) ? 7 : q);
        uint32_t u = (uint32_t)(q + 8);
        uint32_t u_hi = __shfl_down_sync(0xffffffffu, u, 1);
        if ((lane & 1) == 0) {
            dst[g * 16 + (lane >> 1)] = (uint8_t)(u | (u_hi << 4));
        }
    }
}

extern "C" int nemochonk_quantize_bf16_to_w4_g32(
    const void* w_bf16, uint8_t* w_q4, void* scales_f16, int N, int K)
{
    if (N <= 0 || K <= 0 || (K & 31) != 0) return -1;
    nc_quantize_bf16_to_w4_g32_kernel<<<N, 256, 0, nc_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        w_q4, reinterpret_cast<__half*>(scales_f16), N, K);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Hardware __dp4a W4 Group-32 LM Head!
// Supports S=1..2 simultaneously (reads W_q4 ONCE for B=2 batched MTP draft!)
// WRITE_LOGITS=false: fused block argmax (for greedy MTP); WRITE_LOGITS=true: writes FP32 logits (for stochastic MTP).
// Layout: s_xq[t][8][96] with group `g` innermost -> ZERO shared-memory bank conflicts across lanes!
template <bool WRITE_LOGITS, int S_VAL>
__global__ void nc_lm_head_w4_g32_p1_kernel(
    const __nv_bfloat16* __restrict__ X, // [S_VAL, K] BF16 (S_VAL = 1 or 2)
    const uint8_t* __restrict__ W_q4,    // [N, K/2]
    const __half* __restrict__ W_s,      // [N, K/32]
    float* __restrict__ out_logits,      // [S_VAL, N] if WRITE_LOGITS
    float* __restrict__ block_vals,      // [S_VAL, gridDim.x] if !WRITE_LOGITS
    int32_t* __restrict__ block_idxs,    // [S_VAL, gridDim.x] if !WRITE_LOGITS
    int N, int K)
{
    int tid = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_groups = K >> 5; // 96 for K=3072

    // Transposed [S_VAL][8][96] -> lane reads [t][k][lane + 32*iter] = bank (lane % 32) -> 0 conflicts!
    __shared__ int32_t s_xq[S_VAL][8][96];
    __shared__ float s_xsc[S_VAL][96];
    __shared__ int32_t s_xsum8[S_VAL][96];

    #pragma unroll
    for (int t = 0; t < S_VAL; ++t) {
        const __nv_bfloat16* xt = X + (size_t)t * K;
        for (int g = warp; g < n_groups; g += 8) {
            float v = __bfloat162float(__ldg(xt + g * 32 + lane));
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            float xsc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float inv_x = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            int32_t q = max(-127, min(127, __float2int_rn(v * inv_x)));
            int32_t qsum = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
            }
            if (lane == 0) {
                s_xsc[t][g] = xsc;
                s_xsum8[t][g] = qsum * 8;
            }
            // Pack each 8-element chunk (lanes 8*c .. 8*c+7) into x_ev = [q0,q2,q4,q6] & x_od = [q1,q3,q5,q7]
            uint32_t qb = (uint32_t)(q & 0xFF);
            uint32_t q_p2 = __shfl_down_sync(0xffffffffu, qb, 2);
            uint32_t q_p4 = __shfl_down_sync(0xffffffffu, qb, 4);
            uint32_t q_p6 = __shfl_down_sync(0xffffffffu, qb, 6);
            int sub = lane & 7;
            int c = lane >> 3; // 0..3
            if (sub == 0) {
                s_xq[t][c * 2 + 0][g] = (int32_t)(qb | (q_p2 << 8) | (q_p4 << 16) | (q_p6 << 24));
            } else if (sub == 1) {
                s_xq[t][c * 2 + 1][g] = (int32_t)(qb | (q_p2 << 8) | (q_p4 << 16) | (q_p6 << 24));
            }
        }
    }
    __syncthreads();

    float best_v0 = -FLT_MAX, best_v1 = -FLT_MAX;
    int32_t best_i0 = 0, best_i1 = 0;

    int stride = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + warp; row < N; row += stride) {
        const uint4* wp4 = reinterpret_cast<const uint4*>(W_q4 + (size_t)row * (K >> 1));
        const __half* ws = W_s + (size_t)row * n_groups;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int g = lane; g < n_groups; g += 32) {
            uint4 pack = __ldg(wp4 + g);
            float wsc = __half2float(__ldg(ws + g));
            int32_t ev0 = (int32_t)(pack.x & 0x0F0F0F0Fu), od0 = (int32_t)((pack.x >> 4) & 0x0F0F0F0Fu);
            int32_t ev1 = (int32_t)(pack.y & 0x0F0F0F0Fu), od1 = (int32_t)((pack.y >> 4) & 0x0F0F0F0Fu);
            int32_t ev2 = (int32_t)(pack.z & 0x0F0F0F0Fu), od2 = (int32_t)((pack.z >> 4) & 0x0F0F0F0Fu);
            int32_t ev3 = (int32_t)(pack.w & 0x0F0F0F0Fu), od3 = (int32_t)((pack.w >> 4) & 0x0F0F0F0Fu);

            {
                int32_t ia = 0;
                ia = __dp4a(ev0, s_xq[0][0][g], ia); ia = __dp4a(od0, s_xq[0][1][g], ia);
                ia = __dp4a(ev1, s_xq[0][2][g], ia); ia = __dp4a(od1, s_xq[0][3][g], ia);
                ia = __dp4a(ev2, s_xq[0][4][g], ia); ia = __dp4a(od2, s_xq[0][5][g], ia);
                ia = __dp4a(ev3, s_xq[0][6][g], ia); ia = __dp4a(od3, s_xq[0][7][g], ia);
                acc0 = fmaf((float)(ia - s_xsum8[0][g]), wsc * s_xsc[0][g], acc0);
            }
            if constexpr (S_VAL == 2) {
                int32_t ia = 0;
                ia = __dp4a(ev0, s_xq[1][0][g], ia); ia = __dp4a(od0, s_xq[1][1][g], ia);
                ia = __dp4a(ev1, s_xq[1][2][g], ia); ia = __dp4a(od1, s_xq[1][3][g], ia);
                ia = __dp4a(ev2, s_xq[1][4][g], ia); ia = __dp4a(od2, s_xq[1][5][g], ia);
                ia = __dp4a(ev3, s_xq[1][6][g], ia); ia = __dp4a(od3, s_xq[1][7][g], ia);
                acc1 = fmaf((float)(ia - s_xsum8[1][g]), wsc * s_xsc[1][g], acc1);
            }
        }
        acc0 = nc_warp_reduce_sum(acc0);
        if constexpr (S_VAL == 2) acc1 = nc_warp_reduce_sum(acc1);

        if (lane == 0) {
            if constexpr (WRITE_LOGITS) {
                out_logits[row] = acc0;
                if constexpr (S_VAL == 2) out_logits[(size_t)N + row] = acc1;
            } else {
                if (acc0 > best_v0) { best_v0 = acc0; best_i0 = row; }
                if constexpr (S_VAL == 2) {
                    if (acc1 > best_v1) { best_v1 = acc1; best_i1 = row; }
                }
            }
        }
    }

    if constexpr (!WRITE_LOGITS) {
        __shared__ float s_bv[8];
        __shared__ int32_t s_bi[8];
        if (lane == 0) { s_bv[warp] = best_v0; s_bi[warp] = best_i0; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_bv[0]; int32_t bi = s_bi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_bv[w] > bv) { bv = s_bv[w]; bi = s_bi[w]; }
            }
            block_vals[blockIdx.x] = bv;
            block_idxs[blockIdx.x] = bi;
        }
        if constexpr (S_VAL == 2) {
            __syncthreads();
            if (lane == 0) { s_bv[warp] = best_v1; s_bi[warp] = best_i1; }
            __syncthreads();
            if (tid == 0) {
                float bv = s_bv[0]; int32_t bi = s_bi[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (s_bv[w] > bv) { bv = s_bv[w]; bi = s_bi[w]; }
                }
                block_vals[(size_t)gridDim.x + blockIdx.x] = bv;
                block_idxs[(size_t)gridDim.x + blockIdx.x] = bi;
            }
        }
    }
}

extern "C" int nemochonk_lm_head_w4_argmax_bf16(
    const void* x_bf16, const uint8_t* w_q4, const void* scales_f16,
    void* scratch_buf, int32_t* out_argmax, int S, int N, int K)
{
    if (S <= 0 || S > 2 || N <= 0 || K <= 0 || (K & 31) != 0 || K > 3072) return -1;
    float* block_vals = reinterpret_cast<float*>(scratch_buf);
    int32_t* block_idxs = reinterpret_cast<int32_t*>(block_vals + (size_t)S * NC_LM_ARGMAX_BLOCKS);
    if (S == 1) {
        nc_lm_head_w4_g32_p1_kernel<false, 1><<<NC_LM_ARGMAX_BLOCKS, 256, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), w_q4,
            reinterpret_cast<const __half*>(scales_f16),
            nullptr, block_vals, block_idxs, N, K);
    } else {
        nc_lm_head_w4_g32_p1_kernel<false, 2><<<NC_LM_ARGMAX_BLOCKS, 256, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), w_q4,
            reinterpret_cast<const __half*>(scales_f16),
            nullptr, block_vals, block_idxs, N, K);
    }
    NC_CHECK_RET(cudaGetLastError());
    nc_lm_head_argmax_p2_kernel<<<S, 256, 0, nc_stream()>>>(
        block_vals, block_idxs, out_argmax, NC_LM_ARGMAX_BLOCKS);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int nemochonk_lm_head_w4_logits_bf16(
    const void* x_bf16, const uint8_t* w_q4, const void* scales_f16,
    float* out_logits_f32, int S, int N, int K)
{
    if (S <= 0 || S > 2 || N <= 0 || K <= 0 || (K & 31) != 0 || K > 3072) return -1;
    if (S == 1) {
        nc_lm_head_w4_g32_p1_kernel<true, 1><<<NC_LM_ARGMAX_BLOCKS, 256, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), w_q4,
            reinterpret_cast<const __half*>(scales_f16),
            out_logits_f32, nullptr, nullptr, N, K);
    } else {
        nc_lm_head_w4_g32_p1_kernel<true, 2><<<NC_LM_ARGMAX_BLOCKS, 256, 0, nc_stream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), w_q4,
            reinterpret_cast<const __half*>(scales_f16),
            out_logits_f32, nullptr, nullptr, N, K);
    }
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// 10. GPU-Side Batch Sampler & Exact Stochastic Speculative Rejection Sampler
//     Eliminates 4.2 MiB PCIe Gen2 x4 logits D2H + CPU O(V*64) scan (~5-22 ms/step!)
// ============================================================================

static constexpr int NC_SAMPLE_BLOCKS = 256;
static constexpr int NC_SAMPLE_MAX_CANDS = 4096;

static __device__ __forceinline__ float nc_splitmix_u01(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (float)((z >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

// In-place O(recent_len) repetition penalty across S rows (recent_ids must be deduplicated per row;
// for verify row t > 0, extra_toks[0..t-1] are also penalized if not already in recent_ids).
__global__ void nc_apply_rep_penalty_kernel(
    float* __restrict__ logits,
    const int32_t* __restrict__ recent_ids, int recent_len,
    const int32_t* __restrict__ extra_toks, // optional [S] verify_toks (penalize 0..t-1 for row t)
    int V, float rep_penalty)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    if (tid >= recent_len + t) return;

    int32_t tok;
    if (tid < recent_len) {
        tok = recent_ids[tid];
    } else {
        int ei = tid - recent_len;
        if (extra_toks == nullptr) return;
        tok = extra_toks[ei];
        // Skip if already present in recent_ids or earlier extra_toks[0..ei-1]
        for (int i = 0; i < recent_len; ++i) {
            if (recent_ids[i] == tok) return;
        }
        for (int i = 0; i < ei; ++i) {
            if (extra_toks[i] == tok) return;
        }
    }
    if (tok < 0 || tok >= V) return;
    float* p = logits + (size_t)t * V + tok;
    float v = *p;
    *p = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
}

extern "C" int nemochonk_apply_rep_penalty_f32_dev(
    float* logits_f32, const int32_t* d_recent_ids, int recent_len,
    const int32_t* d_extra_toks, int S, int V, float rep_penalty)
{
    if (S <= 0 || V <= 0 || fabsf(rep_penalty - 1.0f) <= 1e-4f) return 0;
    if (recent_len <= 0 && (d_extra_toks == nullptr || S <= 1)) return 0;
    int threads = recent_len + S;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    nc_apply_rep_penalty_kernel<<<S, threads, 0, nc_stream()>>>(
        logits_f32, d_recent_ids, recent_len, d_extra_toks, V, rep_penalty);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

// Pass 1: find per-block max + argmax across V floats (vectorized float4 loads)
__global__ void nc_sample_max_p1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ block_max,
    int32_t* __restrict__ block_argmax,
    int32_t* __restrict__ cand_cnt,
    int V)
{
    int t = blockIdx.y;
    int bx = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int warp = tid >> 5;
    int lane = tid & 31;

    if (bx == 0 && tid == 0) cand_cnt[t] = 0;

    const float* row = logits + (size_t)t * V;
    float mv = -FLT_MAX;
    int32_t mi = 0;
    int v4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    int stride4 = gridDim.x * 256;
    for (int i4 = bx * 256 + tid; i4 < v4; i4 += stride4) {
        float4 f = __ldg(row4 + i4);
        int base = i4 << 2;
        if (f.x > mv) { mv = f.x; mi = base; }
        if (f.y > mv) { mv = f.y; mi = base + 1; }
        if (f.z > mv) { mv = f.z; mi = base + 2; }
        if (f.w > mv) { mv = f.w; mi = base + 3; }
    }
    if (bx == 0) {
        for (int i = (v4 << 2) + tid; i < V; i += 256) {
            float v = __ldg(row + i);
            if (v > mv) { mv = v; mi = i; }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, mv, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = mv; s_i[warp] = mi; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0]; int32_t bi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) { bv = s_v[w]; bi = s_i[w]; }
        }
        block_max[(size_t)t * gridDim.x + bx] = bv;
        block_argmax[(size_t)t * gridDim.x + bx] = bi;
    }
}

// Pass 2: compute global max_l, filter candidates v >= min_l into cand_id / cand_p (exp((v - max_l)/T))
__global__ void nc_sample_filter_p2_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ block_max,
    const int32_t* __restrict__ block_argmax,
    float* __restrict__ global_max_out,
    int32_t* __restrict__ global_argmax_out,
    int32_t* __restrict__ cand_cnt,
    int32_t* __restrict__ cand_id,
    float* __restrict__ cand_p,
    int V, float temp, float min_p)
{
    int t = blockIdx.y;
    int bx = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int warp = tid >> 5;
    int lane = tid & 31;

    // Reduce 256 block maxima to global max_l
    float mv = block_max[(size_t)t * NC_SAMPLE_BLOCKS + tid];
    int32_t mi = block_argmax[(size_t)t * NC_SAMPLE_BLOCKS + tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, mv, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = mv; s_i[warp] = mi; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0]; int32_t bi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) { bv = s_v[w]; bi = s_i[w]; }
        }
        s_v[0] = bv;
        s_i[0] = bi;
        if (bx == 0) {
            global_max_out[t] = bv;
            global_argmax_out[t] = bi;
        }
    }
    __syncthreads();

    float max_l = s_v[0];
    float inv_t = 1.0f / temp;
    float min_l = (min_p > 0.0f) ? (max_l + temp * logf(min_p)) : (max_l - 14.0f * temp);

    const float* row = logits + (size_t)t * V;
    int32_t* cid_row = cand_id + (size_t)t * NC_SAMPLE_MAX_CANDS;
    float* cp_row = cand_p + (size_t)t * NC_SAMPLE_MAX_CANDS;

    auto emit = [&](int idx, float v) {
        if (v >= min_l) {
            int pos = atomicAdd(&cand_cnt[t], 1);
            if (pos < NC_SAMPLE_MAX_CANDS) {
                cid_row[pos] = idx;
                cp_row[pos] = expf((v - max_l) * inv_t);
            }
        }
    };

    int v4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    int stride4 = gridDim.x * 256;
    for (int i4 = bx * 256 + tid; i4 < v4; i4 += stride4) {
        float4 f = __ldg(row4 + i4);
        int base = i4 << 2;
        emit(base,     f.x);
        emit(base + 1, f.y);
        emit(base + 2, f.z);
        emit(base + 3, f.w);
    }
    if (bx == 0) {
        for (int i = (v4 << 2) + tid; i < V; i += 256) {
            emit(i, __ldg(row + i));
        }
    }
}

// Pass 3 (normal sampling OR stochastic rejection sampling):
// - If d_draft_logits == nullptr: samples token from p_t, writes d_out_toks[t], and optionally
//   saves q_meta[t*4 + 0..3] = {max_l, unnorm_sum, thresh_logit, chosen_prob} + q_thresh_id[t].
// - If d_draft_logits != nullptr: for t < num_drafts, performs EXACT Leviathan rejection sampling
//   accept iff u_acc * q_prob[t] <= p_t(d_t); on rejection samples from norm(max(0, p_t - q_t))!
//   For t >= num_drafts (bonus token), samples normally from p_t.
__global__ void nc_sample_select_p3_kernel(
    const float* __restrict__ target_logits,
    const float* __restrict__ global_max,
    const int32_t* __restrict__ global_argmax,
    const int32_t* __restrict__ cand_cnt,
    const int32_t* __restrict__ cand_id,
    const float* __restrict__ cand_p,
    const float* __restrict__ draft_logits,   // nullable: [num_drafts, V]
    const int32_t* __restrict__ draft_ids,    // nullable: [num_drafts]
    const float* __restrict__ draft_q_meta,   // nullable: [num_drafts, 4]
    const int32_t* __restrict__ draft_q_tid,  // nullable: [num_drafts]
    int num_drafts,
    int V, float temp, float min_p, int top_k, float top_p,
    const uint64_t* __restrict__ seeds,
    int32_t* __restrict__ out_toks,           // [S]
    int32_t* __restrict__ out_accepted,       // nullable: [num_drafts] (1=accept, 0=reject)
    float* __restrict__ out_q_meta,           // nullable: [S, 4]
    int32_t* __restrict__ out_q_tid)          // nullable: [S]
{
    int t = blockIdx.x;
    int tid = threadIdx.x; // 0..255

    __shared__ float s_p[NC_SAMPLE_MAX_CANDS];
    __shared__ int32_t s_id[NC_SAMPLE_MAX_CANDS];
    __shared__ int s_keep_n;
    __shared__ float s_unnorm_sum;
    __shared__ float s_thresh_logit;
    __shared__ int32_t s_thresh_id;

    int raw_n = cand_cnt[t];
    int n = (raw_n > NC_SAMPLE_MAX_CANDS) ? NC_SAMPLE_MAX_CANDS : raw_n;
    float max_l = global_max[t];
    int32_t argmax_id = global_argmax[t];

    if (n <= 0) {
        if (tid == 0) {
            out_toks[t] = argmax_id;
            if (out_accepted != nullptr && t < num_drafts) {
                out_accepted[t] = (argmax_id == draft_ids[t]) ? 1 : 0;
            }
            if (out_q_meta != nullptr) {
                out_q_meta[t * 4 + 0] = max_l;
                out_q_meta[t * 4 + 1] = 1.0f;
                out_q_meta[t * 4 + 2] = max_l;
                out_q_meta[t * 4 + 3] = 1.0f;
                out_q_tid[t] = argmax_id;
            }
        }
        return;
    }

    const int32_t* cid_row = cand_id + (size_t)t * NC_SAMPLE_MAX_CANDS;
    const float* cp_row = cand_p + (size_t)t * NC_SAMPLE_MAX_CANDS;
    for (int i = tid; i < n; i += 256) {
        s_id[i] = cid_row[i];
        s_p[i] = cp_row[i];
    }
    __syncthreads();

    bool need_sort = (top_k > 0 && top_k < n) || (top_p < 0.9999f);
    if (need_sort && n > 1) {
        int pad_n = 1;
        while (pad_n < n) pad_n <<= 1;
        for (int i = n + tid; i < pad_n; i += 256) {
            s_p[i] = -1.0f;
            s_id[i] = 0x7FFFFFFF;
        }
        __syncthreads();

        for (int k = 2; k <= pad_n; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < pad_n; i += 256) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        bool desc = ((i & k) == 0);
                        float pi = s_p[i], pj = s_p[ixj];
                        int32_t idi = s_id[i], idj = s_id[ixj];
                        bool i_gt_j = (pi > pj) || (pi == pj && idi < idj);
                        if (desc ? !i_gt_j : i_gt_j) {
                            s_p[i] = pj; s_p[ixj] = pi;
                            s_id[i] = idj; s_id[ixj] = idi;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0) {
        int keep_n = n;
        if (top_k > 0 && keep_n > top_k) keep_n = top_k;
        float sum_all = 0.0f;
        for (int i = 0; i < keep_n; ++i) sum_all += s_p[i];
        float inv_sum = 1.0f / fmaxf(sum_all, 1e-20f);
        if (top_p < 0.9999f) {
            float cum = 0.0f;
            int cut = keep_n;
            for (int i = 0; i < keep_n; ++i) {
                cum += s_p[i] * inv_sum;
                if (cum >= top_p) {
                    cut = i + 1;
                    break;
                }
            }
            keep_n = cut;
            sum_all = 0.0f;
            for (int i = 0; i < keep_n; ++i) sum_all += s_p[i];
        }
        s_keep_n = keep_n;
        s_unnorm_sum = fmaxf(sum_all, 1e-20f);
        if (need_sort) {
            int32_t last_id = s_id[keep_n - 1];
            s_thresh_logit = target_logits[(size_t)t * V + last_id];
            s_thresh_id = last_id;
        } else {
            s_thresh_logit = (min_p > 0.0f) ? (max_l + temp * logf(min_p)) : (max_l - 14.0f * temp);
            s_thresh_id = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    int keep_n = s_keep_n;
    float inv_unnorm = 1.0f / s_unnorm_sum;
    for (int i = tid; i < keep_n; i += 256) {
        s_p[i] *= inv_unnorm;
    }
    __syncthreads();

    bool do_reject = (draft_logits != nullptr && draft_ids != nullptr && t < num_drafts);
    if (!do_reject) {
        if (tid == 0) {
            uint64_t rng = seeds[t];
            float u = nc_splitmix_u01(rng);
            float acc = 0.0f;
            int chosen_idx = keep_n - 1;
            for (int i = 0; i < keep_n; ++i) {
                acc += s_p[i];
                if (u <= acc) { chosen_idx = i; break; }
            }
            out_toks[t] = s_id[chosen_idx];
            if (out_q_meta != nullptr) {
                out_q_meta[t * 4 + 0] = max_l;
                out_q_meta[t * 4 + 1] = s_unnorm_sum;
                out_q_meta[t * 4 + 2] = s_thresh_logit;
                out_q_meta[t * 4 + 3] = s_p[chosen_idx];
                out_q_tid[t] = s_thresh_id;
            }
        }
        return;
    }

    // Exact Leviathan speculative rejection sampling for draft position t < num_drafts:
    int32_t d_tok = draft_ids[t];
    float q_max    = draft_q_meta[t * 4 + 0];
    float q_sum    = draft_q_meta[t * 4 + 1];
    float q_thresh = draft_q_meta[t * 4 + 2];
    float q_prob_d = draft_q_meta[t * 4 + 3];
    int32_t q_tid  = draft_q_tid[t];

    // Find p(d_tok) in parallel
    __shared__ float s_p_draft;
    if (tid == 0) s_p_draft = 0.0f;
    __syncthreads();
    for (int i = tid; i < keep_n; i += 256) {
        if (s_id[i] == d_tok) s_p_draft = s_p[i];
    }
    __syncthreads();

    __shared__ int s_acc_flag;
    if (tid == 0) {
        uint64_t rng = seeds[t];
        float u_acc = nc_splitmix_u01(rng);
        float p_d = s_p_draft;
        int acc = (p_d > 0.0f && (u_acc * q_prob_d <= p_d)) ? 1 : 0;
        s_acc_flag = acc;
        if (out_accepted != nullptr) out_accepted[t] = acc;
        if (acc) out_toks[t] = d_tok;
    }
    __syncthreads();

    if (s_acc_flag) return;

    // Rejected: compute residual s_p[i] = max(0, p(v) - q(v)) in parallel over p's support!
    const float* d_row = draft_logits + (size_t)t * V;
    float inv_t = 1.0f / temp;
    float inv_q_sum = 1.0f / fmaxf(q_sum, 1e-20f);
    for (int i = tid; i < keep_n; i += 256) {
        int32_t vid = s_id[i];
        float qv = __ldg(d_row + vid);
        bool in_q = (qv > q_thresh) || (qv == q_thresh && vid <= q_tid);
        float qp = in_q ? (expf((qv - q_max) * inv_t) * inv_q_sum) : 0.0f;
        s_p[i] = fmaxf(0.0f, s_p[i] - qp);
    }
    __syncthreads();

    if (tid == 0) {
        float rsum = 0.0f;
        for (int i = 0; i < keep_n; ++i) rsum += s_p[i];
        if (rsum <= 1e-12f) {
            // Numerical edge case where p == q identically: pick highest-prob candidate
            out_toks[t] = s_id[0];
            return;
        }
        uint64_t rng = seeds[t] ^ 0xA5A5A5A55A5A5A5AULL;
        float u_res = nc_splitmix_u01(rng) * rsum;
        float acc = 0.0f;
        int chosen_idx = keep_n - 1;
        for (int i = 0; i < keep_n; ++i) {
            acc += s_p[i];
            if (u_res <= acc) { chosen_idx = i; break; }
        }
        out_toks[t] = s_id[chosen_idx];
    }
}

// Scratch layout inside sample_scratch_buf (for up to S <= 16):
//   block_max    : S * 256 * 4 B
//   block_argmax : S * 256 * 4 B
//   global_max   : S * 4 B
//   global_argmax: S * 4 B
//   cand_cnt     : S * 4 B
//   cand_id      : S * 4096 * 4 B
//   cand_p       : S * 4096 * 4 B
// Total for S=16: ~560 KiB.
extern "C" int nemochonk_sample_batch_f32_dev(
    const float* logits_f32, void* sample_scratch_buf,
    int S, int V, float temp, float min_p, int top_k, float top_p,
    const uint64_t* d_seeds, int32_t* d_out_toks,
    float* d_out_q_meta, int32_t* d_out_q_tid)
{
    if (S <= 0 || V <= 0) return 0;
    float eff_temp = (temp < 1e-5f) ? 1e-5f : temp;
    float eff_min_p = (min_p < 0.0f) ? 0.0f : ((min_p > 0.99f) ? 0.99f : min_p);
    float eff_top_p = (top_p < 0.01f) ? 0.01f : ((top_p > 1.0f) ? 1.0f : top_p);

    uint8_t* ptr = reinterpret_cast<uint8_t*>(sample_scratch_buf);
    float*   block_max     = reinterpret_cast<float*>(ptr);   ptr += (size_t)S * NC_SAMPLE_BLOCKS * 4;
    int32_t* block_argmax  = reinterpret_cast<int32_t*>(ptr); ptr += (size_t)S * NC_SAMPLE_BLOCKS * 4;
    float*   global_max    = reinterpret_cast<float*>(ptr);   ptr += (size_t)S * 4;
    int32_t* global_argmax = reinterpret_cast<int32_t*>(ptr); ptr += (size_t)S * 4;
    int32_t* cand_cnt      = reinterpret_cast<int32_t*>(ptr); ptr += (size_t)S * 4;
    int32_t* cand_id       = reinterpret_cast<int32_t*>(ptr); ptr += (size_t)S * NC_SAMPLE_MAX_CANDS * 4;
    float*   cand_p        = reinterpret_cast<float*>(ptr);

    dim3 g2(NC_SAMPLE_BLOCKS, S);
    nc_sample_max_p1_kernel<<<g2, 256, 0, nc_stream()>>>(
        logits_f32, block_max, block_argmax, cand_cnt, V);
    NC_CHECK_RET(cudaGetLastError());

    nc_sample_filter_p2_kernel<<<g2, 256, 0, nc_stream()>>>(
        logits_f32, block_max, block_argmax, global_max, global_argmax,
        cand_cnt, cand_id, cand_p, V, eff_temp, eff_min_p);
    NC_CHECK_RET(cudaGetLastError());

    nc_sample_select_p3_kernel<<<S, 256, 0, nc_stream()>>>(
        logits_f32, global_max, global_argmax, cand_cnt, cand_id, cand_p,
        nullptr, nullptr, nullptr, nullptr, 0,
        V, eff_temp, eff_min_p, top_k, eff_top_p,
        d_seeds, d_out_toks, nullptr, d_out_q_meta, d_out_q_tid);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int nemochonk_spec_reject_sample_f32_dev(
    const float* target_logits_f32, const float* draft_logits_f32,
    const int32_t* d_draft_ids, const float* d_draft_q_meta, const int32_t* d_draft_q_tid,
    void* sample_scratch_buf,
    int S, int num_drafts, int V, float temp, float min_p, int top_k, float top_p,
    const uint64_t* d_seeds, int32_t* d_out_toks, int32_t* d_out_accepted)
{
    if (S <= 0 || V <= 0) return 0;
    float eff_temp = (temp < 1e-5f) ? 1e-5f : temp;
    float eff_min_p = (min_p < 0.0f) ? 0.0f : ((min_p > 0.99f) ? 0.99f : min_p);
    float eff_top_p = (top_p < 0.01f) ? 0.01f : ((top_p > 1.0f) ? 1.0f : top_p);

    uint8_t* ptr = reinterpret_cast<uint8_t*>(sample_scratch_buf);
    float*   block_max     = reinterpret_cast<float*>(ptr);   ptr += (size_t)S * NC_SAMPLE_BLOCKS * 4;
    int32_t* block_argmax  = reinterpret_cast<int32_t*>(ptr); ptr += (size_t)S * NC_SAMPLE_BLOCKS * 4;
    float*   global_max    = reinterpret_cast<float*>(ptr);   ptr += (size_t)S * 4;
    int32_t* global_argmax = reinterpret_cast<int32_t*>(ptr); ptr += (size_t)S * 4;
    int32_t* cand_cnt      = reinterpret_cast<int32_t*>(ptr); ptr += (size_t)S * 4;
    int32_t* cand_id       = reinterpret_cast<int32_t*>(ptr); ptr += (size_t)S * NC_SAMPLE_MAX_CANDS * 4;
    float*   cand_p        = reinterpret_cast<float*>(ptr);

    dim3 g2(NC_SAMPLE_BLOCKS, S);
    nc_sample_max_p1_kernel<<<g2, 256, 0, nc_stream()>>>(
        target_logits_f32, block_max, block_argmax, cand_cnt, V);
    NC_CHECK_RET(cudaGetLastError());

    nc_sample_filter_p2_kernel<<<g2, 256, 0, nc_stream()>>>(
        target_logits_f32, block_max, block_argmax, global_max, global_argmax,
        cand_cnt, cand_id, cand_p, V, eff_temp, eff_min_p);
    NC_CHECK_RET(cudaGetLastError());

    nc_sample_select_p3_kernel<<<S, 256, 0, nc_stream()>>>(
        target_logits_f32, global_max, global_argmax, cand_cnt, cand_id, cand_p,
        draft_logits_f32, d_draft_ids, d_draft_q_meta, d_draft_q_tid, num_drafts,
        V, eff_temp, eff_min_p, top_k, eff_top_p,
        d_seeds, d_out_toks, d_out_accepted, nullptr, nullptr);
    NC_CHECK_RET(cudaGetLastError());
    return 0;
}
