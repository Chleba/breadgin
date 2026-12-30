// Native SM80/SM120 Tensor-Core Chunked-WY Gated DeltaProduct (GDP) Forward + Backward
// Training Kernels for `breadgin_train_ops` & Stage-2B Native Trainer.
//
// Supports ALL BreadGin linear-attention model families via template <int HH, int DK, int DV>:
//   - HH=3, DK=64,  DV=32  (C=16, M=48): NVIDIA Dory 2.0-4B (`Breadory2.0`)
//   - HH=3, DK=128, DV=64  (C=16, M=48): NemoChonk-Nano-95B (`breadchonk`)
//   - HH=1, DK=128, DV=128 (C=32, M=32): Qwen4-35B-A3B (`breadwen` GDN)
//   - HH=3, DK=128, DV=32  (C=16, M=48): 3-HH wide-key compact-value
//   - HH=2, DK=128, DV=64  (C=32, M=64): 2-HH standard GDP
//   - HH=2, DK=64,  DV=32  (C=32, M=64): 2-HH compact GDP (Breadling-mini)
//
// Key design properties:
//   - 100% native BF16->FP32 WMMA Tensor Cores (portable sm_80 & sm_120, <= 45 KiB static SMEM).
//   - Zero atomicAdd -> 100% bit-for-bit deterministic backward (preserves Step-0 KL == 0.000000).
//   - Exact mathematical equivalence to `jepa_rsi/nemochonk_loader.py::gdp_chunked_wy` across
//     O, dQ, dK, dV, dG, and dBeta (including exact L2-norm backward for Q & K).

#include "breadgin_kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <type_traits>

#define GDP_CHECK_RET(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "GDP CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return (int)_e; \
    } \
} while (0)

static inline cudaStream_t gdp_stream() {
    return reinterpret_cast<cudaStream_t>(breadgin_get_stream());
}

static __device__ __forceinline__ float gdp_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

template <int HH>
struct GdpDims {
    static constexpr int C = (HH == 3) ? 16 : 32;
    static constexpr int M = C * HH; // HH=1: 32, HH=2: 64, HH=3: 48
    static constexpr int C_TILES = C / 16;
    static constexpr int M_TILES = M / 16;
};

template <int HH, int DK, int DV>
struct GdpWyLayout {
    static constexpr int C = GdpDims<HH>::C;
    static constexpr int M = GdpDims<HH>::M;
    static constexpr int DV_TILES = DV / 16;
    static constexpr int DK_HALVES = DK / 64; // 1 for DK=64, 2 for DK=128
    static constexpr int DK_U4 = DK / 8;      // uint4s per row of width DK (8 for DK=64, 16 for DK=128)
    // Per-(head, chunk) WY buffer layout (all 16-byte aligned BF16 blocks + 16B float trailer)
    static constexpr size_t OFF_W    = 0;
    static constexpr size_t OFF_U    = OFF_W + (size_t)M * DK * 2;
    static constexpr size_t OFF_K    = OFF_U + (size_t)M * DV * 2;
    static constexpr size_t OFF_Q    = OFF_K + (size_t)M * DK * 2;
    static constexpr size_t OFF_M    = OFF_Q + (size_t)C * DK * 2;
    static constexpr size_t OFF_T    = OFF_M + (size_t)C * 64 * 2;
    static constexpr size_t OFF_GEND = OFF_T + (size_t)M * 64 * 2;
    static constexpr size_t CHUNK_BYTES = OFF_GEND + 16;

    // Per-(head, chunk, dv_tile) backward partial layout (BF16 matrices + 16B FP32 dG_end)
    static constexpr size_t P_OFF_DQ   = 0;
    static constexpr size_t P_OFF_DW   = P_OFF_DQ + (size_t)C * DK * 2;
    static constexpr size_t P_OFF_DK   = P_OFF_DW + (size_t)M * DK * 2;
    static constexpr size_t P_OFF_DM   = P_OFF_DK + (size_t)M * DK * 2;
    static constexpr size_t P_OFF_DG   = P_OFF_DM + (size_t)C * 64 * 2;
    static constexpr size_t PARTIAL_TILE_BYTES = P_OFF_DG + 16;
};

// Helper: load DK elements per row across 32 lanes (2 elems/lane for DK=64, 4 elems/lane for DK=128)
template <int DK>
static __device__ __forceinline__ void load_dk_row(const __nv_bfloat16* ptr, int lane, float out[4]) {
    if constexpr (DK == 128) {
        uint2 u = __ldg(reinterpret_cast<const uint2*>(ptr) + lane);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(b[0]);
        float2 f1 = __bfloat1622float2(b[1]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    } else {
        __nv_bfloat162 b = __ldg(reinterpret_cast<const __nv_bfloat162*>(ptr) + lane);
        float2 f0 = __bfloat1622float2(b);
        out[0] = f0.x; out[1] = f0.y; out[2] = 0.0f; out[3] = 0.0f;
    }
}

template <int DK>
static __device__ __forceinline__ void load_dk_row_smem(const __nv_bfloat16* ptr, int lane, float out[4]) {
    if constexpr (DK == 128) {
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(ptr);
        float2 f0 = __bfloat1622float2(b[lane * 2 + 0]);
        float2 f1 = __bfloat1622float2(b[lane * 2 + 1]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    } else {
        float2 f0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(ptr)[lane]);
        out[0] = f0.x; out[1] = f0.y; out[2] = 0.0f; out[3] = 0.0f;
    }
}

template <int DK>
static __device__ __forceinline__ void store_dk_row(__nv_bfloat16* ptr, int lane, const float val[4]) {
    if constexpr (DK == 128) {
        reinterpret_cast<__nv_bfloat162*>(ptr)[lane * 2 + 0] = __floats2bfloat162_rn(val[0], val[1]);
        reinterpret_cast<__nv_bfloat162*>(ptr)[lane * 2 + 1] = __floats2bfloat162_rn(val[2], val[3]);
    } else {
        reinterpret_cast<__nv_bfloat162*>(ptr)[lane] = __floats2bfloat162_rn(val[0], val[1]);
    }
}

// ============================================================================
// Kernel 1: Parallel Intra-Chunk WY Prep (`dim3(H, n_chunks)`, 128 threads)
// ============================================================================
template <int HH, int DK, int DV>
__global__ void gdp_train_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ q,    // [S_pad, H, DK]
    const __nv_bfloat16* __restrict__ k,    // [S_pad, H, HH, DK]
    const __nv_bfloat16* __restrict__ v,    // [S_pad, H, HH, DV]
    const float* __restrict__ g,            // [S_pad, H]
    const float* __restrict__ beta,         // [S_pad, H, HH]
    uint8_t* __restrict__ wy_buf,           // [H, n_chunks, CHUNK_BYTES]
    int H, int n_chunks)
{
    using L = GdpWyLayout<HH, DK, DV>;
    constexpr int C = L::C;
    constexpr int M = L::M;
    constexpr int M_TILES = GdpDims<HH>::M_TILES;
    constexpr int DK_HALVES = L::DK_HALVES;

    int head = blockIdx.x;
    int chunk = blockIdx.y;
    int t0 = chunk * C;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    uint8_t* cbuf = wy_buf + ((size_t)head * n_chunks + chunk) * L::CHUNK_BYTES;
    __nv_bfloat16* wy_W    = reinterpret_cast<__nv_bfloat16*>(cbuf + L::OFF_W);
    __nv_bfloat16* wy_U    = reinterpret_cast<__nv_bfloat16*>(cbuf + L::OFF_U);
    __nv_bfloat16* wy_K    = reinterpret_cast<__nv_bfloat16*>(cbuf + L::OFF_K);
    __nv_bfloat16* wy_Q    = reinterpret_cast<__nv_bfloat16*>(cbuf + L::OFF_Q);
    __nv_bfloat16* wy_M    = reinterpret_cast<__nv_bfloat16*>(cbuf + L::OFF_M);
    __nv_bfloat16* wy_T    = reinterpret_cast<__nv_bfloat16*>(cbuf + L::OFF_T);
    float*         wy_gend = reinterpret_cast<float*>(cbuf + L::OFF_GEND);

    __shared__ __align__(16) __nv_bfloat16 s_K[64][DK];    // 8 or 16 KiB
    __shared__ __align__(16) __nv_bfloat16 s_QT[64][64];   // 8 KiB (aliased s_Q[C][DK] in P2)
    __shared__ __align__(16) float s_A[64][64];            // 16 KiB
    __shared__ float s_G[64];
    __shared__ float s_beta[64];

    const float q_scale = (DK == 128) ? 0.08838834764831845f : 0.125f;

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

    // 1. Load & L2-normalize K[M][DK] -> s_K and wy_K = exp(G_end - G) * K_hat
    float G_end = s_G[M - 1];
    for (int m = warp; m < M; m += 4) {
        int dt = m / HH;
        int u = m - dt * HH;
        const __nv_bfloat16* k_ptr = k + (((size_t)(t0 + dt) * H + head) * HH + u) * DK;
        float f[4];
        load_dk_row<DK>(k_ptr, lane, f);
        float sq = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
        float inv = rsqrtf(fmaxf(__shfl_sync(0xffffffffu, gdp_warp_reduce_sum(sq), 0), 1e-12f));
        float kh[4] = {f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv};
        store_dk_row<DK>(&s_K[m][0], lane, kh);
        float ksc = expf(fminf(G_end - s_G[m], 0.0f));
        float ks[4] = {kh[0] * ksc, kh[1] * ksc, kh[2] * ksc, kh[3] * ksc};
        store_dk_row<DK>(wy_K + m * DK, lane, ks);
    }

    // 2. Load & L2-normalize Q[C][DK] -> s_QT (aliased [C][DK]) and wy_Q = exp(G_tok) * Q_hat
    __nv_bfloat16* s_Q_flat = &s_QT[0][0];
    for (int dt = warp; dt < C; dt += 4) {
        const __nv_bfloat16* q_ptr = q + ((size_t)(t0 + dt) * H + head) * DK;
        float f[4];
        load_dk_row<DK>(q_ptr, lane, f);
        float sq = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
        float inv_q = q_scale * rsqrtf(fmaxf(__shfl_sync(0xffffffffu, gdp_warp_reduce_sum(sq), 0), 1e-12f));
        float qh[4] = {f[0] * inv_q, f[1] * inv_q, f[2] * inv_q, f[3] * inv_q};
        store_dk_row<DK>(s_Q_flat + dt * DK, lane, qh);
        float qsc = expf(s_G[dt * HH + (HH - 1)]);
        float qs[4] = {qh[0] * qsc, qh[1] * qsc, qh[2] * qsc, qh[3] * qsc};
        store_dk_row<DK>(wy_Q + dt * DK, lane, qs);
    }
    __syncthreads();

    using namespace nvcuda;
    // 2b. wy_M[C][64] = causal(exp(G_tok[dt] - G[j]) * (Q_hat[dt] . K_hat[j]))
    if (warp < M_TILES) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
        wmma::fill_fragment(c0, 0.0f);
        if constexpr (C == 32) wmma::fill_fragment(c1, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < DK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a0;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
            wmma::load_matrix_sync(b, &s_K[warp * 16][kk], DK);
            wmma::load_matrix_sync(a0, s_Q_flat + 0 * DK + kk, DK);
            wmma::mma_sync(c0, a0, b, c0);
            if constexpr (C == 32) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a1;
                wmma::load_matrix_sync(a1, s_Q_flat + 16 * DK + kk, DK);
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

    // 3. KK[M][M] = K_hat @ K_hat^T -> A_strict -> T = (I + A_strict)^{-1} in s_A[M][M]
    if (warp < M_TILES) {
        #pragma unroll
        for (int nb = 0; nb < M_TILES; ++nb) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                wmma::load_matrix_sync(a, &s_K[warp * 16][kk], DK);
                wmma::load_matrix_sync(b, &s_K[nb * 16][kk], DK);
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
        __nv_bfloat16 tb = __float2bfloat16(s_A[idx >> 6][idx & 63]);
        s_QT[idx >> 6][idx & 63] = tb;
        wy_T[idx] = tb;
    }
    // Scale s_K in place to R_k = beta * exp(G) * K_hat
    for (int idx = tid; idx < M * (DK / 2); idx += 128) {
        int m = idx / (DK / 2);
        int c2 = idx - m * (DK / 2);
        float sc = s_beta[m] * expf(s_G[m]);
        __nv_bfloat162 b = reinterpret_cast<__nv_bfloat162*>(&s_K[m][0])[c2];
        float2 f = __bfloat1622float2(b);
        reinterpret_cast<__nv_bfloat162*>(&s_K[m][0])[c2] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    }
    __syncthreads();

    // 4. wy_W[M][DK] = T[M][M] @ R_k[M][DK]
    #pragma unroll
    for (int half = 0; half < DK_HALVES; ++half) {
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
                    wmma::load_matrix_sync(b, &s_K[kk][half * 64 + nb * 16], DK);
                    wmma::mma_sync(c, a, b, c);
                }
                wmma::store_matrix_sync(&s_A[warp * 16][nb * 16], c, 64, wmma::mem_row_major);
            }
        }
        __syncthreads();
        for (int idx = tid; idx < M * 64; idx += 128) {
            int m = idx >> 6;
            int col = idx & 63;
            wy_W[m * DK + half * 64 + col] = __float2bfloat16(s_A[m][col]);
        }
        __syncthreads();
    }

    // 5. Load R_v = beta * V[M][DV] into s_K -> wy_U[M][DV] = T[M][M] @ R_v[M][DV]
    __nv_bfloat16* s_V_flat = &s_K[0][0];
    for (int idx = tid; idx < M * (DV / 2); idx += 128) {
        int m = idx / (DV / 2);
        int c2 = idx - m * (DV / 2);
        int dt = m / HH;
        int u = m - dt * HH;
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(
            v + (((size_t)(t0 + dt) * H + head) * HH + u) * DV);
        float2 f = __bfloat1622float2(__ldg(vp + c2));
        float bm = s_beta[m];
        reinterpret_cast<__nv_bfloat162*>(s_V_flat + m * DV)[c2] = __floats2bfloat162_rn(f.x * bm, f.y * bm);
    }
    __syncthreads();

    constexpr int DV_HALVES = (DV <= 64) ? 1 : (DV / 64);
    constexpr int COLS_PER_HALF = (DV <= 64) ? DV : 64;
    constexpr int NB_HALF = COLS_PER_HALF / 16;
    #pragma unroll
    for (int half = 0; half < DV_HALVES; ++half) {
        if (warp < M_TILES) {
            #pragma unroll
            for (int nb = 0; nb < NB_HALF; ++nb) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
                wmma::fill_fragment(c, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < M; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                    wmma::load_matrix_sync(a, &s_QT[warp * 16][kk], 64);
                    wmma::load_matrix_sync(b, s_V_flat + kk * DV + half * 64 + nb * 16, DV);
                    wmma::mma_sync(c, a, b, c);
                }
                wmma::store_matrix_sync(&s_A[warp * 16][nb * 16], c, 64, wmma::mem_row_major);
            }
        }
        __syncthreads();
        for (int idx = tid; idx < M * COLS_PER_HALF; idx += 128) {
            int m = idx / COLS_PER_HALF;
            int col = idx - m * COLS_PER_HALF;
            wy_U[m * DV + half * 64 + col] = __float2bfloat16(s_A[m][col]);
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 2: Forward Inter-Chunk Scan + S_ckpt Save (`dim3(H, DV/16)`, 128 thr)
// ============================================================================
template <int HH, int DK, int DV>
__global__ void gdp_train_fwd_scan_kernel(
    const uint8_t* __restrict__ wy_buf,
    __nv_bfloat16* __restrict__ s_ckpt,     // [n_chunks, H, DV, DK]
    __nv_bfloat16* __restrict__ out,        // [S_pad, H, DV]
    int H, int n_chunks)
{
    using L = GdpWyLayout<HH, DK, DV>;
    constexpr int C = L::C;
    constexpr int M = L::M;
    constexpr int C_TILES = GdpDims<HH>::C_TILES;
    constexpr int M_TILES = GdpDims<HH>::M_TILES;
    constexpr int DK_HALVES = L::DK_HALVES;
    constexpr int DK_U4 = L::DK_U4;

    int head = blockIdx.x;
    int tile_v = blockIdx.y;
    int dv0 = tile_v * 16;
    int tid = threadIdx.x;
    int warp = tid >> 5;

    __shared__ __align__(16) float s_S_f32[16][DK];          // 4 or 8 KiB
    __shared__ __align__(16) __nv_bfloat16 s_S_bf16[16][DK]; // 2 or 4 KiB
    __shared__ __align__(16) __nv_bfloat16 s_mat[64][DK];    // 8 or 16 KiB
    __shared__ __align__(16) __nv_bfloat16 s_U[64][16];      // 2 KiB
    __shared__ __align__(16) float s_C[16][128];             // 8 KiB

    for (int idx = tid; idx < 16 * DK; idx += 128) {
        s_S_f32[idx / DK][idx % DK] = 0.0f;
    }
    __syncthreads();

    using namespace nvcuda;
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const uint8_t* cbuf = wy_buf + ((size_t)head * n_chunks + chunk) * L::CHUNK_BYTES;
        const __nv_bfloat16* wy_W    = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_W);
        const __nv_bfloat16* wy_U    = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_U);
        const __nv_bfloat16* wy_K    = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_K);
        const __nv_bfloat16* wy_Q    = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_Q);
        const __nv_bfloat16* wy_M    = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_M);
        float g_end                  = *reinterpret_cast<const float*>(cbuf + L::OFF_GEND);

        __nv_bfloat16* ck_ptr = s_ckpt + (((size_t)chunk * H + head) * DV + dv0) * DK;
        for (int idx = tid; idx < 16 * (DK / 2); idx += 128) {
            int r = idx / (DK / 2);
            int c2 = idx - r * (DK / 2);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(s_S_f32[r][c2 * 2 + 0], s_S_f32[r][c2 * 2 + 1]);
            reinterpret_cast<__nv_bfloat162*>(&s_S_bf16[r][0])[c2] = b2;
            reinterpret_cast<__nv_bfloat162*>(ck_ptr + r * DK)[c2] = b2;
        }
        for (int u = tid; u < M * DK_U4; u += 128) {
            reinterpret_cast<uint4*>(&s_mat[0][0])[u] = __ldg(reinterpret_cast<const uint4*>(wy_W) + u);
        }
        __syncthreads();

        // 1. U_corr[M][16] = U_rhs[:, dv0..dv0+16] - W[M][DK] @ S_bf16^T[DK][16]
        if (warp < M_TILES) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                wmma::load_matrix_sync(a, &s_mat[warp * 16][kk], DK);
                wmma::load_matrix_sync(b, &s_S_bf16[0][kk], DK);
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
            float u_rhs = __bfloat162float(__ldg(wy_U + m * DV + dv0 + d));
            float ws = reinterpret_cast<float*>(&s_C[0][0])[rm * 64 + w * 16 + d];
            s_U[m][d] = __float2bfloat16(u_rhs - ws);
        }
        __syncthreads();

        // 2. O[C][16] = Q_sc[C][DK] @ S_bf16^T + M_attn[C][M] @ U_corr[M][16]
        for (int u = tid; u < C * DK_U4; u += 128) {
            reinterpret_cast<uint4*>(&s_mat[0][0])[u] = __ldg(reinterpret_cast<const uint4*>(wy_Q) + u);
        }
        __nv_bfloat16* s_M_flat = &s_mat[32][0];
        for (int u = tid; u < C * 8; u += 128) {
            reinterpret_cast<uint4*>(s_M_flat)[u] = __ldg(reinterpret_cast<const uint4*>(wy_M) + u);
        }
        __syncthreads();

        if (warp < C_TILES) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            int r0 = warp * 16;
            #pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                wmma::load_matrix_sync(a, &s_mat[r0][kk], DK);
                wmma::load_matrix_sync(b, &s_S_bf16[0][kk], DK);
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
        __syncthreads();
        int t0 = chunk * C;
        for (int idx = tid; idx < C * 16; idx += 128) {
            int dt = idx >> 4;
            int d = idx & 15;
            int w_q = dt >> 4;
            int rm = dt & 15;
            float* cf = reinterpret_cast<float*>(&s_C[0][0]);
            float o_val = cf[rm * 64 + w_q * 16 + d] + cf[rm * 64 + (w_q + 2) * 16 + d];
            out[((size_t)(t0 + dt) * H + head) * DV + dv0 + d] = __float2bfloat16(o_val);
        }
        __syncthreads();

        // 3. S_next = g_end * S + U_corr^T[16][M] @ K_sc[M][DK]
        for (int u = tid; u < M * DK_U4; u += 128) {
            reinterpret_cast<uint4*>(&s_mat[0][0])[u] = __ldg(reinterpret_cast<const uint4*>(wy_K) + u);
        }
        __syncthreads();

        #pragma unroll
        for (int half = 0; half < DK_HALVES; ++half) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            int n0 = (half * 4 + warp) * 16;
            #pragma unroll
            for (int kk = 0; kk < M; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, &s_U[kk][0], 16);
                wmma::load_matrix_sync(b, &s_mat[kk][n0], DK);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&s_C[0][n0], acc, 128, wmma::mem_row_major);
        }
        __syncthreads();

        for (int idx = tid; idx < 16 * DK; idx += 128) {
            int r = idx / DK;
            int col = idx - r * DK;
            s_S_f32[r][col] = fmaf(g_end, s_S_f32[r][col], s_C[r][col]);
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 3: Reverse Inter-Chunk Backward Scan (`dim3(H, DV/16)`, 128 threads)
// ============================================================================
template <int HH, int DK, int DV>
__global__ void gdp_train_bwd_scan_kernel(
    const uint8_t* __restrict__ wy_buf,
    const __nv_bfloat16* __restrict__ s_ckpt,  // [n_chunks, H, DV, DK]
    const __nv_bfloat16* __restrict__ dO,      // [S_pad, H, DV]
    __nv_bfloat16* __restrict__ dU_rhs,        // [H, n_chunks, M, DV]
    uint8_t* __restrict__ partials,            // [H, n_chunks, DV_TILES, PARTIAL_TILE_BYTES]
    int H, int n_chunks)
{
    using L = GdpWyLayout<HH, DK, DV>;
    constexpr int C = L::C;
    constexpr int M = L::M;
    constexpr int C_TILES = GdpDims<HH>::C_TILES;
    constexpr int M_TILES = GdpDims<HH>::M_TILES;
    constexpr int DV_TILES = L::DV_TILES;
    constexpr int DK_HALVES = L::DK_HALVES;
    constexpr int DK_U4 = L::DK_U4;

    int head = blockIdx.x;
    int tile_v = blockIdx.y;
    int dv0 = tile_v * 16;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ __align__(16) float s_dS_f32[16][DK];          // 4 or 8 KiB
    __shared__ __align__(16) __nv_bfloat16 s_S_bf16[16][DK];  // 2 or 4 KiB
    __shared__ __align__(16) __nv_bfloat16 s_dS_bf16[16][DK]; // 2 or 4 KiB
    __shared__ __align__(16) __nv_bfloat16 s_mat[64][DK];     // 8 or 16 KiB
    __shared__ __align__(16) __nv_bfloat16 s_U[64][16];       // 2 KiB
    __shared__ __align__(16) __nv_bfloat16 s_dU[64][16];      // 2 KiB
    __shared__ __align__(16) __nv_bfloat16 s_dO[32][16];      // 1 KiB
    __shared__ __align__(16) float s_C[16][128];              // 8 KiB
    __shared__ float s_wred[4];

    for (int idx = tid; idx < 16 * DK; idx += 128) {
        s_dS_f32[idx / DK][idx % DK] = 0.0f;
    }
    __syncthreads();

    using namespace nvcuda;
    for (int chunk = n_chunks - 1; chunk >= 0; --chunk) {
        const uint8_t* cbuf = wy_buf + ((size_t)head * n_chunks + chunk) * L::CHUNK_BYTES;
        const __nv_bfloat16* wy_W    = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_W);
        const __nv_bfloat16* wy_U    = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_U);
        const __nv_bfloat16* wy_K    = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_K);
        const __nv_bfloat16* wy_Q    = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_Q);
        const __nv_bfloat16* wy_M    = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_M);
        float g_end                  = *reinterpret_cast<const float*>(cbuf + L::OFF_GEND);

        uint8_t* pbuf = partials + (((size_t)head * n_chunks + chunk) * DV_TILES + tile_v) * L::PARTIAL_TILE_BYTES;
        __nv_bfloat16* p_dQ = reinterpret_cast<__nv_bfloat16*>(pbuf + L::P_OFF_DQ);
        __nv_bfloat16* p_dW = reinterpret_cast<__nv_bfloat16*>(pbuf + L::P_OFF_DW);
        __nv_bfloat16* p_dK = reinterpret_cast<__nv_bfloat16*>(pbuf + L::P_OFF_DK);
        __nv_bfloat16* p_dM = reinterpret_cast<__nv_bfloat16*>(pbuf + L::P_OFF_DM);
        float*         p_dG = reinterpret_cast<float*>(pbuf + L::P_OFF_DG);

        const __nv_bfloat16* ck_ptr = s_ckpt + (((size_t)chunk * H + head) * DV + dv0) * DK;
        float dot_sg = 0.0f;
        for (int idx = tid; idx < 16 * (DK / 2); idx += 128) {
            int r = idx / (DK / 2);
            int c2 = idx - r * (DK / 2);
            __nv_bfloat162 sb = __ldg(reinterpret_cast<const __nv_bfloat162*>(ck_ptr + r * DK) + c2);
            reinterpret_cast<__nv_bfloat162*>(&s_S_bf16[r][0])[c2] = sb;
            float2 sf = __bfloat1622float2(sb);
            float d0 = s_dS_f32[r][c2 * 2 + 0];
            float d1 = s_dS_f32[r][c2 * 2 + 1];
            reinterpret_cast<__nv_bfloat162*>(&s_dS_bf16[r][0])[c2] = __floats2bfloat162_rn(d0, d1);
            dot_sg = fmaf(sf.x, d0, fmaf(sf.y, d1, dot_sg));
        }
        dot_sg = gdp_warp_reduce_sum(dot_sg);
        if (lane == 0) s_wred[warp] = dot_sg;

        int t0 = chunk * C;
        for (int idx = tid; idx < C * 16; idx += 128) {
            int dt = idx >> 4;
            int d = idx & 15;
            s_dO[dt][d] = __ldg(dO + ((size_t)(t0 + dt) * H + head) * DV + dv0 + d);
        }
        for (int u = tid; u < M * DK_U4; u += 128) {
            reinterpret_cast<uint4*>(&s_mat[0][0])[u] = __ldg(reinterpret_cast<const uint4*>(wy_W) + u);
        }
        __syncthreads();
        if (tid == 0) {
            *p_dG = g_end * (s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3]);
        }

        // Pass 1: Recompute s_U[M][16] = wy_U - wy_W @ S_c^T
        if (warp < M_TILES) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                wmma::load_matrix_sync(a, &s_mat[warp * 16][kk], DK);
                wmma::load_matrix_sync(b, &s_S_bf16[0][kk], DK);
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
            float u_rhs = __bfloat162float(__ldg(wy_U + m * DV + dv0 + d));
            float ws = reinterpret_cast<float*>(&s_C[0][0])[rm * 64 + w * 16 + d];
            s_U[m][d] = __float2bfloat16(u_rhs - ws);
        }
        __syncthreads();

        // Pass 2: Load wy_K -> p_dK[M][DK] = s_U @ dS_next AND dU_part1 = wy_K @ dS_next^T
        for (int u = tid; u < M * DK_U4; u += 128) {
            reinterpret_cast<uint4*>(&s_mat[0][0])[u] = __ldg(reinterpret_cast<const uint4*>(wy_K) + u);
        }
        __syncthreads();

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            #pragma unroll
            for (int half = 0; half < DK_HALVES; ++half) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                int n0 = (half * 4 + warp) * 16;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, &s_U[mt * 16][0], 16);
                wmma::load_matrix_sync(b, &s_dS_bf16[0][n0], DK);
                wmma::mma_sync(acc, a, b, acc);
                wmma::store_matrix_sync(&s_C[0][n0], acc, 128, wmma::mem_row_major);
            }
            __syncthreads();
            for (int idx = tid; idx < 16 * (DK / 2); idx += 128) {
                int r = idx / (DK / 2);
                int c2 = idx - r * (DK / 2);
                reinterpret_cast<__nv_bfloat162*>(p_dK + (mt * 16 + r) * DK)[c2] =
                    __floats2bfloat162_rn(s_C[r][c2 * 2 + 0], s_C[r][c2 * 2 + 1]);
            }
            __syncthreads();
        }

        if (warp < M_TILES) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                wmma::load_matrix_sync(a, &s_mat[warp * 16][kk], DK);
                wmma::load_matrix_sync(b, &s_dS_bf16[0][kk], DK);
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
            s_dU[m][d] = __float2bfloat16(reinterpret_cast<float*>(&s_C[0][0])[rm * 64 + w * 16 + d]);
        }
        __syncthreads();

        // Pass 3: Load wy_Q[C][DK] and wy_M[C][64]
        for (int u = tid; u < C * DK_U4; u += 128) {
            reinterpret_cast<uint4*>(&s_mat[0][0])[u] = __ldg(reinterpret_cast<const uint4*>(wy_Q) + u);
        }
        __nv_bfloat16* s_M_flat = &s_mat[32][0];
        for (int u = tid; u < C * 8; u += 128) {
            reinterpret_cast<uint4*>(s_M_flat)[u] = __ldg(reinterpret_cast<const uint4*>(wy_M) + u);
        }
        __syncthreads();

        if (warp < M_TILES) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < C; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, s_M_flat + kk * 64 + warp * 16, 64);
                wmma::load_matrix_sync(b, &s_dO[kk][0], 16);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&s_C[0][warp * 16], acc, 64, wmma::mem_row_major);
        }
        __syncthreads();
        __nv_bfloat16* du_out = dU_rhs + ((size_t)head * n_chunks + chunk) * M * DV;
        for (int idx = tid; idx < M * 16; idx += 128) {
            int m = idx >> 4;
            int d = idx & 15;
            int w = m >> 4;
            int rm = m & 15;
            float v_tot = __bfloat162float(s_dU[m][d]) + reinterpret_cast<float*>(&s_C[0][0])[rm * 64 + w * 16 + d];
            __nv_bfloat16 vb = __float2bfloat16(v_tot);
            s_dU[m][d] = vb;
            du_out[m * DV + dv0 + d] = vb;
        }
        __syncthreads();

        // 3b. p_dM[C][64] = s_dO[C][16] @ s_U^T[16][M]
        #pragma unroll
        for (int ct = 0; ct < C_TILES; ++ct) {
            if (warp < M_TILES) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                wmma::load_matrix_sync(a, &s_dO[ct * 16][0], 16);
                wmma::load_matrix_sync(b, &s_U[warp * 16][0], 16);
                wmma::mma_sync(acc, a, b, acc);
                wmma::store_matrix_sync(&s_C[0][warp * 16], acc, 64, wmma::mem_row_major);
            }
            __syncthreads();
            for (int idx = tid; idx < 16 * 64; idx += 128) {
                int r = idx >> 6;
                int col = idx & 63;
                float val = (col < M) ? reinterpret_cast<float*>(&s_C[0][0])[r * 64 + col] : 0.0f;
                p_dM[(ct * 16 + r) * 64 + col] = __float2bfloat16(val);
            }
            __syncthreads();
        }

        // 3c. p_dQ[C][DK] = s_dO[C][16] @ s_S_bf16[16][DK]
        #pragma unroll
        for (int ct = 0; ct < C_TILES; ++ct) {
            #pragma unroll
            for (int half = 0; half < DK_HALVES; ++half) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                int n0 = (half * 4 + warp) * 16;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, &s_dO[ct * 16][0], 16);
                wmma::load_matrix_sync(b, &s_S_bf16[0][n0], DK);
                wmma::mma_sync(acc, a, b, acc);
                wmma::store_matrix_sync(&s_C[0][n0], acc, 128, wmma::mem_row_major);
            }
            __syncthreads();
            for (int idx = tid; idx < 16 * (DK / 2); idx += 128) {
                int r = idx / (DK / 2);
                int c2 = idx - r * (DK / 2);
                reinterpret_cast<__nv_bfloat162*>(p_dQ + (ct * 16 + r) * DK)[c2] =
                    __floats2bfloat162_rn(s_C[r][c2 * 2 + 0], s_C[r][c2 * 2 + 1]);
            }
            __syncthreads();
        }

        // 3d. s_dS_f32 = g_end * s_dS_f32 + s_dO^T[16][C] @ wy_Q[C][DK]
        #pragma unroll
        for (int half = 0; half < DK_HALVES; ++half) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            int n0 = (half * 4 + warp) * 16;
            #pragma unroll
            for (int kk = 0; kk < C; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, &s_dO[kk][0], 16);
                wmma::load_matrix_sync(b, &s_mat[kk][n0], DK);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&s_C[0][n0], acc, 128, wmma::mem_row_major);
        }
        __syncthreads();
        for (int idx = tid; idx < 16 * DK; idx += 128) {
            int r = idx / DK;
            int col = idx - r * DK;
            s_dS_f32[r][col] = fmaf(g_end, s_dS_f32[r][col], s_C[r][col]);
        }
        __syncthreads();

        // Pass 4: Reload wy_W -> p_dW[M][DK] = -s_dU @ S_c  AND  s_dS_f32 -= s_dU^T @ wy_W
        for (int u = tid; u < M * DK_U4; u += 128) {
            reinterpret_cast<uint4*>(&s_mat[0][0])[u] = __ldg(reinterpret_cast<const uint4*>(wy_W) + u);
        }
        __syncthreads();

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            #pragma unroll
            for (int half = 0; half < DK_HALVES; ++half) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                int n0 = (half * 4 + warp) * 16;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, &s_dU[mt * 16][0], 16);
                wmma::load_matrix_sync(b, &s_S_bf16[0][n0], DK);
                wmma::mma_sync(acc, a, b, acc);
                wmma::store_matrix_sync(&s_C[0][n0], acc, 128, wmma::mem_row_major);
            }
            __syncthreads();
            for (int idx = tid; idx < 16 * (DK / 2); idx += 128) {
                int r = idx / (DK / 2);
                int c2 = idx - r * (DK / 2);
                reinterpret_cast<__nv_bfloat162*>(p_dW + (mt * 16 + r) * DK)[c2] =
                    __floats2bfloat162_rn(-s_C[r][c2 * 2 + 0], -s_C[r][c2 * 2 + 1]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int half = 0; half < DK_HALVES; ++half) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            int n0 = (half * 4 + warp) * 16;
            #pragma unroll
            for (int kk = 0; kk < M; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, &s_dU[kk][0], 16);
                wmma::load_matrix_sync(b, &s_mat[kk][n0], DK);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&s_C[0][n0], acc, 128, wmma::mem_row_major);
        }
        __syncthreads();
        for (int idx = tid; idx < 16 * DK; idx += 128) {
            int r = idx / DK;
            int col = idx - r * DK;
            s_dS_f32[r][col] -= s_C[r][col];
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 4: Parallel Intra-Chunk WY Backward (`dim3(H, n_chunks)`, 128 thr)
// ============================================================================
template <int HH, int DK, int DV>
__global__ void gdp_train_wy_bwd_kernel(
    const __nv_bfloat16* __restrict__ q,      // [S_pad, H, DK]
    const __nv_bfloat16* __restrict__ k,      // [S_pad, H, HH, DK]
    const __nv_bfloat16* __restrict__ v,      // [S_pad, H, HH, DV]
    const float* __restrict__ g,              // [S_pad, H]
    const float* __restrict__ beta,           // [S_pad, H, HH]
    const uint8_t* __restrict__ wy_buf,       // [H, n_chunks, CHUNK_BYTES]
    const __nv_bfloat16* __restrict__ dU_rhs, // [H, n_chunks, M, DV]
    const uint8_t* __restrict__ partials,     // [H, n_chunks, DV_TILES, PARTIAL_TILE_BYTES]
    __nv_bfloat16* __restrict__ dQ,           // [S_pad, H, DK]
    __nv_bfloat16* __restrict__ dK,           // [S_pad, H, HH, DK]
    __nv_bfloat16* __restrict__ dV,           // [S_pad, H, HH, DV]
    float* __restrict__ dG,                   // [S_pad, H]
    float* __restrict__ dBeta,                // [S_pad, H, HH]
    int H, int n_chunks)
{
    using L = GdpWyLayout<HH, DK, DV>;
    constexpr int C = L::C;
    constexpr int M = L::M;
    constexpr int C_TILES = GdpDims<HH>::C_TILES;
    constexpr int M_TILES = GdpDims<HH>::M_TILES;
    constexpr int DV_TILES = L::DV_TILES;
    constexpr int DK_HALVES = L::DK_HALVES;
    constexpr int M_ROWS_PER_WARP = M / 4;
    constexpr int C_ROWS_PER_WARP = C / 4;
    constexpr int DA_PER_THR = (M * 64) / 128;

    int head = blockIdx.x;
    int chunk = blockIdx.y;
    int t0 = chunk * C;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const uint8_t* cbuf = wy_buf + ((size_t)head * n_chunks + chunk) * L::CHUNK_BYTES;
    const __nv_bfloat16* wy_W = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_W);
    const __nv_bfloat16* wy_U = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_U);
    const __nv_bfloat16* wy_M = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_M);
    const __nv_bfloat16* wy_T = reinterpret_cast<const __nv_bfloat16*>(cbuf + L::OFF_T);

    const __nv_bfloat16* du_in = dU_rhs + ((size_t)head * n_chunks + chunk) * M * DV;
    const uint8_t* p_base = partials + ((size_t)head * n_chunks + chunk) * DV_TILES * L::PARTIAL_TILE_BYTES;

    __shared__ __align__(16) __nv_bfloat16 s_K[64][128];  // 16 KiB (always stride 128 for dual-64 scratch!)
    __shared__ __align__(16) __nv_bfloat16 s_T[64][64];   // 8 KiB  (T[M][64], then S_sym, then Q_hat[C][DK])
    __shared__ __align__(16) float s_F[64][64];           // 16 KiB
    __shared__ float s_G[64];
    __shared__ float s_beta[64];
    __shared__ float s_dG[64];
    __shared__ float s_dG_tok[32];
    __shared__ float s_dbeta[64];
    __shared__ float s_dG_end;

    // Register accumulators (for DK=64 only [0..1] are used, for DK=128 [0..3] are used)
    float reg_dK[M_ROWS_PER_WARP][4];
    float reg_dQ[C_ROWS_PER_WARP][4];
    float reg_dA[DA_PER_THR];

    #pragma unroll
    for (int i = 0; i < M_ROWS_PER_WARP; ++i) {
        reg_dK[i][0] = reg_dK[i][1] = reg_dK[i][2] = reg_dK[i][3] = 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < C_ROWS_PER_WARP; ++i) {
        reg_dQ[i][0] = reg_dQ[i][1] = reg_dQ[i][2] = reg_dQ[i][3] = 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < DA_PER_THR; ++i) reg_dA[i] = 0.0f;

    const float q_scale = (DK == 128) ? 0.08838834764831845f : 0.125f;

    if (tid < M) {
        int dt = tid / HH;
        int u = tid - dt * HH;
        s_beta[tid] = __ldg(beta + ((size_t)(t0 + dt) * H + head) * HH + u);
        s_dG[tid] = 0.0f;
        s_dbeta[tid] = 0.0f;
        if (u == 0) {
            s_G[dt] = __ldg(g + (size_t)(t0 + dt) * H + head);
            s_dG_tok[dt] = 0.0f;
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
        float dg_e = 0.0f;
        #pragma unroll
        for (int tv = 0; tv < DV_TILES; ++tv) {
            dg_e += *reinterpret_cast<const float*>(p_base + tv * L::PARTIAL_TILE_BYTES + L::P_OFF_DG);
        }
        s_dG_end = dg_e;
    }
    for (int idx = tid; idx < M * 64; idx += 128) {
        s_T[idx >> 6][idx & 63] = __ldg(wy_T + idx);
    }
    __syncthreads();
    float G_end = s_G[M - 1];

    using namespace nvcuda;

    // Step 1: WY U_rhs branch
    constexpr int DV_HALVES = (DV <= 64) ? 1 : (DV / 64);
    constexpr int COLS_PER_HALF = (DV <= 64) ? DV : 64;
    constexpr int NB_HALF = COLS_PER_HALF / 16;

    #pragma unroll
    for (int half = 0; half < DV_HALVES; ++half) {
        for (int idx = tid; idx < M * COLS_PER_HALF; idx += 128) {
            int m = idx / COLS_PER_HALF;
            int col = idx - m * COLS_PER_HALF;
            s_K[m][col] = __ldg(du_in + m * DV + half * 64 + col);
        }
        __syncthreads();

        if (warp < M_TILES) {
            #pragma unroll
            for (int nb = 0; nb < NB_HALF; ++nb) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
                wmma::fill_fragment(c, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < M; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                    wmma::load_matrix_sync(a, &s_T[kk][warp * 16], 64);
                    wmma::load_matrix_sync(b, &s_K[kk][nb * 16], 128);
                    wmma::mma_sync(c, a, b, c);
                }
                wmma::store_matrix_sync(&s_F[warp * 16][nb * 16], c, 64, wmma::mem_row_major);
            }
        }
        __syncthreads();

        for (int m = warp; m < M; m += 4) {
            int dt = m / HH;
            int u = m - dt * HH;
            float bm = s_beta[m];
            const __nv_bfloat16* v_ptr = v + (((size_t)(t0 + dt) * H + head) * HH + u) * DV + half * 64;
            __nv_bfloat16* dv_ptr = dV + (((size_t)(t0 + dt) * H + head) * HH + u) * DV + half * 64;
            float dot_v = 0.0f;
            for (int col = lane; col < COLS_PER_HALF; col += 32) {
                float drv = s_F[m][col];
                float vv = __bfloat162float(__ldg(v_ptr + col));
                dot_v = fmaf(drv, vv, dot_v);
                dv_ptr[col] = __float2bfloat16(bm * drv);
                s_K[m][col] = __float2bfloat16(drv);
                s_K[m][64 + col] = __ldg(wy_U + m * DV + half * 64 + col);
            }
            dot_v = gdp_warp_reduce_sum(dot_v);
            if (lane == 0) s_dbeta[m] += dot_v;
        }
        __syncthreads();

        if (warp < M_TILES) {
            #pragma unroll
            for (int nb = 0; nb < M_TILES; ++nb) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
                wmma::fill_fragment(c, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < COLS_PER_HALF; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                    wmma::load_matrix_sync(a, &s_K[warp * 16][kk], 128);
                    wmma::load_matrix_sync(b, &s_K[nb * 16][64 + kk], 128);
                    wmma::mma_sync(c, a, b, c);
                }
                wmma::store_matrix_sync(&s_F[warp * 16][nb * 16], c, 64, wmma::mem_row_major);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < DA_PER_THR; ++s) {
            int idx = tid + s * 128;
            if (idx < M * 64) {
                reg_dA[s] -= s_F[idx >> 6][idx & 63];
            }
        }
        __syncthreads();
    }

    // Step 2: WY W branch (1 half for DK=64, 2 halves for DK=128)
    #pragma unroll
    for (int half = 0; half < DK_HALVES; ++half) {
        int col0 = half * 64;
        for (int idx = tid; idx < M * 64; idx += 128) {
            int m = idx >> 6;
            int col = idx & 63;
            float sum_w = 0.0f;
            #pragma unroll
            for (int tv = 0; tv < DV_TILES; ++tv) {
                const __nv_bfloat16* pw = reinterpret_cast<const __nv_bfloat16*>(
                    p_base + tv * L::PARTIAL_TILE_BYTES + L::P_OFF_DW);
                sum_w += __bfloat162float(__ldg(pw + m * DK + col0 + col));
            }
            s_K[m][col] = __float2bfloat16(sum_w);
        }
        __syncthreads();

        if (warp < M_TILES) {
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
                wmma::fill_fragment(c, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < M; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                    wmma::load_matrix_sync(a, &s_T[kk][warp * 16], 64);
                    wmma::load_matrix_sync(b, &s_K[kk][nb * 16], 128);
                    wmma::mma_sync(c, a, b, c);
                }
                wmma::store_matrix_sync(&s_F[warp * 16][nb * 16], c, 64, wmma::mem_row_major);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ms = 0; ms < M_ROWS_PER_WARP; ++ms) {
            int m = warp + ms * 4;
            int dt = m / HH;
            int u = m - dt * HH;
            const __nv_bfloat16* k_ptr = k + (((size_t)(t0 + dt) * H + head) * HH + u) * DK;
            float f[4];
            load_dk_row<DK>(k_ptr, lane, f);
            float sq = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
            float inv = rsqrtf(fmaxf(__shfl_sync(0xffffffffu, gdp_warp_reduce_sum(sq), 0), 1e-12f));
            float dot_k = 0.0f;
            float eg = expf(s_G[m]);
            float b_eg = s_beta[m] * eg;
            if constexpr (DK == 128) {
                if ((lane >> 4) == half) {
                    int c0 = (lane & 15) * 4;
                    float r0 = s_F[m][c0 + 0], r1 = s_F[m][c0 + 1], r2 = s_F[m][c0 + 2], r3 = s_F[m][c0 + 3];
                    reg_dK[ms][0] += b_eg * r0;
                    reg_dK[ms][1] += b_eg * r1;
                    reg_dK[ms][2] += b_eg * r2;
                    reg_dK[ms][3] += b_eg * r3;
                    dot_k = (r0 * f[0] + r1 * f[1] + r2 * f[2] + r3 * f[3]) * inv;
                }
            } else {
                int c0 = lane * 2;
                float r0 = s_F[m][c0 + 0], r1 = s_F[m][c0 + 1];
                reg_dK[ms][0] += b_eg * r0;
                reg_dK[ms][1] += b_eg * r1;
                dot_k = (r0 * f[0] + r1 * f[1]) * inv;
            }
            dot_k = gdp_warp_reduce_sum(dot_k);
            if (lane == 0) {
                s_dbeta[m] += eg * dot_k;
                s_dG[m] += b_eg * dot_k;
            }
        }

        for (int idx = tid; idx < M * 64; idx += 128) {
            int m = idx >> 6;
            int col = idx & 63;
            s_K[m][col] = __float2bfloat16(s_F[m][col]);
            s_K[m][64 + col] = __ldg(wy_W + m * DK + col0 + col);
        }
        __syncthreads();

        if (warp < M_TILES) {
            #pragma unroll
            for (int nb = 0; nb < M_TILES; ++nb) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
                wmma::fill_fragment(c, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                    wmma::load_matrix_sync(a, &s_K[warp * 16][kk], 128);
                    wmma::load_matrix_sync(b, &s_K[nb * 16][64 + kk], 128);
                    wmma::mma_sync(c, a, b, c);
                }
                wmma::store_matrix_sync(&s_F[warp * 16][nb * 16], c, 64, wmma::mem_row_major);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < DA_PER_THR; ++s) {
            int idx = tid + s * 128;
            if (idx < M * 64) {
                reg_dA[s] -= s_F[idx >> 6][idx & 63];
            }
        }
        __syncthreads();
    }

    // Step 3: Load K_hat[M][DK] into s_K[0..M-1][0..DK-1] (stride 128!) -> backprop through A_{ij}
    #pragma unroll
    for (int ms = 0; ms < M_ROWS_PER_WARP; ++ms) {
        int m = warp + ms * 4;
        int dt = m / HH;
        int u = m - dt * HH;
        const __nv_bfloat16* k_ptr = k + (((size_t)(t0 + dt) * H + head) * HH + u) * DK;
        float f[4];
        load_dk_row<DK>(k_ptr, lane, f);
        float sq = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
        float inv = rsqrtf(fmaxf(__shfl_sync(0xffffffffu, gdp_warp_reduce_sum(sq), 0), 1e-12f));
        float kh[4] = {f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv};
        store_dk_row<DK>(&s_K[m][0], lane, kh);
    }
    __syncthreads();

    if (warp < M_TILES) {
        #pragma unroll
        for (int nb = 0; nb < M_TILES; ++nb) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                wmma::load_matrix_sync(a, &s_K[warp * 16][kk], 128);
                wmma::load_matrix_sync(b, &s_K[nb * 16][kk], 128);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(&s_F[warp * 16][nb * 16], c, 64, wmma::mem_row_major);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < DA_PER_THR; ++s) {
        int idx = tid + s * 128;
        if (idx < M * 64) {
            int i = idx >> 6;
            int j = idx & 63;
            s_F[i][j] = (i > j && j < M) ? (reg_dA[s] * expf(s_G[i] - s_G[j]) * s_F[i][j]) : 0.0f;
        }
    }
    __syncthreads();

    if (tid < M) {
        float row_s = 0.0f;
        for (int j = 0; j < tid; ++j) row_s += s_F[tid][j];
        float col_s = 0.0f;
        for (int i = tid + 1; i < M; ++i) col_s = fmaf(s_beta[i], s_F[i][tid], col_s);
        s_dbeta[tid] += row_s;
        s_dG[tid] += s_beta[tid] * row_s - col_s;
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < DA_PER_THR; ++s) {
        int idx = tid + s * 128;
        if (idx < M * 64) {
            int i = idx >> 6;
            int j = idx & 63;
            s_F[i][j] = (i > j && j < M) ? (reg_dA[s] * s_beta[i] * expf(s_G[i] - s_G[j])) : 0.0f;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < M * 64; idx += 128) {
        int i = idx >> 6;
        int j = idx & 63;
        float val = (j < M) ? ((i > j) ? s_F[i][j] : ((j > i) ? s_F[j][i] : 0.0f)) : 0.0f;
        s_T[i][j] = __float2bfloat16(val);
    }
    __syncthreads();

    #pragma unroll
    for (int half = 0; half < DK_HALVES; ++half) {
        if (warp < M_TILES) {
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
                wmma::fill_fragment(c, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < M; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                    wmma::load_matrix_sync(a, &s_T[warp * 16][kk], 64);
                    wmma::load_matrix_sync(b, &s_K[kk][half * 64 + nb * 16], 128);
                    wmma::mma_sync(c, a, b, c);
                }
                wmma::store_matrix_sync(&s_F[warp * 16][nb * 16], c, 64, wmma::mem_row_major);
            }
        }
        __syncthreads();
        if constexpr (DK == 128) {
            if ((lane >> 4) == half) {
                int c0 = (lane & 15) * 4;
                #pragma unroll
                for (int ms = 0; ms < M_ROWS_PER_WARP; ++ms) {
                    int m = warp + ms * 4;
                    reg_dK[ms][0] += s_F[m][c0 + 0];
                    reg_dK[ms][1] += s_F[m][c0 + 1];
                    reg_dK[ms][2] += s_F[m][c0 + 2];
                    reg_dK[ms][3] += s_F[m][c0 + 3];
                }
            }
        } else {
            int c0 = lane * 2;
            #pragma unroll
            for (int ms = 0; ms < M_ROWS_PER_WARP; ++ms) {
                int m = warp + ms * 4;
                reg_dK[ms][0] += s_F[m][c0 + 0];
                reg_dK[ms][1] += s_F[m][c0 + 1];
            }
        }
        __syncthreads();
    }

    // Step 4: K_sc branch
    float dG_end_k = 0.0f;
    #pragma unroll
    for (int ms = 0; ms < M_ROWS_PER_WARP; ++ms) {
        int m = warp + ms * 4;
        float ksc = expf(fminf(G_end - s_G[m], 0.0f));
        float dk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int tv = 0; tv < DV_TILES; ++tv) {
            const __nv_bfloat16* pk = reinterpret_cast<const __nv_bfloat16*>(
                p_base + tv * L::PARTIAL_TILE_BYTES + L::P_OFF_DK) + m * DK;
            float tmp[4];
            load_dk_row<DK>(pk, lane, tmp);
            dk[0] += tmp[0]; dk[1] += tmp[1]; dk[2] += tmp[2]; dk[3] += tmp[3];
        }
        reg_dK[ms][0] += ksc * dk[0];
        reg_dK[ms][1] += ksc * dk[1];
        if constexpr (DK == 128) {
            reg_dK[ms][2] += ksc * dk[2];
            reg_dK[ms][3] += ksc * dk[3];
        }
        float kh[4];
        load_dk_row_smem<DK>(&s_K[m][0], lane, kh);
        float dot_ks = ksc * (dk[0] * kh[0] + dk[1] * kh[1] + dk[2] * kh[2] + dk[3] * kh[3]);
        dot_ks = gdp_warp_reduce_sum(dot_ks);
        if (lane == 0) {
            s_dG[m] -= dot_ks;
            dG_end_k += dot_ks;
        }
    }
    if (lane == 0) s_F[0][warp] = dG_end_k;
    __syncthreads();
    if (tid == 0) {
        s_dG_end += s_F[0][0] + s_F[0][1] + s_F[0][2] + s_F[0][3];
    }
    __syncthreads();

    // Step 5: Q_hat -> s_T (aliased [C][DK]), Q_sc branch, and M_attn branch
    __nv_bfloat16* s_Q_flat = &s_T[0][0];
    #pragma unroll
    for (int ds = 0; ds < C_ROWS_PER_WARP; ++ds) {
        int dt = warp + ds * 4;
        const __nv_bfloat16* q_ptr = q + ((size_t)(t0 + dt) * H + head) * DK;
        float f[4];
        load_dk_row<DK>(q_ptr, lane, f);
        float sq = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
        float inv_q = q_scale * rsqrtf(fmaxf(__shfl_sync(0xffffffffu, gdp_warp_reduce_sum(sq), 0), 1e-12f));
        float qh[4] = {f[0] * inv_q, f[1] * inv_q, f[2] * inv_q, f[3] * inv_q};
        store_dk_row<DK>(s_Q_flat + dt * DK, lane, qh);

        float qsc = expf(s_G[dt * HH + (HH - 1)]);
        float dq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int tv = 0; tv < DV_TILES; ++tv) {
            const __nv_bfloat16* pq = reinterpret_cast<const __nv_bfloat16*>(
                p_base + tv * L::PARTIAL_TILE_BYTES + L::P_OFF_DQ) + dt * DK;
            float tmp[4];
            load_dk_row<DK>(pq, lane, tmp);
            dq[0] += tmp[0]; dq[1] += tmp[1]; dq[2] += tmp[2]; dq[3] += tmp[3];
        }
        reg_dQ[ds][0] += qsc * dq[0];
        reg_dQ[ds][1] += qsc * dq[1];
        if constexpr (DK == 128) {
            reg_dQ[ds][2] += qsc * dq[2];
            reg_dQ[ds][3] += qsc * dq[3];
        }
        float dot_qs = qsc * (dq[0] * qh[0] + dq[1] * qh[1] + dq[2] * qh[2] + dq[3] * qh[3]);
        dot_qs = gdp_warp_reduce_sum(dot_qs);
        if (lane == 0) s_dG_tok[dt] += dot_qs;
    }
    __syncthreads();

    for (int idx = tid; idx < C * 64; idx += 128) {
        int dt = idx >> 6;
        int j = idx & 63;
        int max_j = dt * HH + (HH - 1);
        float dm = 0.0f;
        if (j <= max_j && j < M) {
            #pragma unroll
            for (int tv = 0; tv < DV_TILES; ++tv) {
                const __nv_bfloat16* pm = reinterpret_cast<const __nv_bfloat16*>(
                    p_base + tv * L::PARTIAL_TILE_BYTES + L::P_OFF_DM);
                dm += __bfloat162float(__ldg(pm + idx));
            }
            float mv = __bfloat162float(__ldg(wy_M + idx));
            s_F[dt][j] = dm * mv;
            s_F[32 + dt][j] = dm * expf(s_G[max_j] - s_G[j]);
        } else {
            s_F[dt][j] = 0.0f;
            s_F[32 + dt][j] = 0.0f;
        }
    }
    __syncthreads();

    if (tid < C) {
        float rs = 0.0f;
        for (int j = 0; j < M; ++j) rs += s_F[tid][j];
        s_dG_tok[tid] += rs;
    }
    if (tid < M) {
        float cs = 0.0f;
        for (int dt = 0; dt < C; ++dt) cs += s_F[dt][tid];
        s_dG[tid] -= cs;
    }
    __syncthreads();

    __nv_bfloat16* s_Mt = reinterpret_cast<__nv_bfloat16*>(&s_F[32][0]);
    for (int idx = tid; idx < C * 64; idx += 128) {
        int dt = idx >> 6;
        int j = idx & 63;
        s_F[dt][j] = s_F[32 + dt][j];
    }
    __syncthreads();
    for (int idx = tid; idx < C * 64; idx += 128) {
        s_Mt[idx] = __float2bfloat16(s_F[idx >> 6][idx & 63]);
    }
    __syncthreads();

    // 5c. reg_dQ += M_tilde[C][M] @ K_hat[M][DK]
    #pragma unroll
    for (int half = 0; half < DK_HALVES; ++half) {
        if (warp < C_TILES) {
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
                wmma::fill_fragment(c, 0.0f);
                #pragma unroll
                for (int kk = 0; kk < M; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                    wmma::load_matrix_sync(a, s_Mt + warp * 16 * 64 + kk, 64);
                    wmma::load_matrix_sync(b, &s_K[kk][half * 64 + nb * 16], 128);
                    wmma::mma_sync(c, a, b, c);
                }
                wmma::store_matrix_sync(&s_F[warp * 16][nb * 16], c, 64, wmma::mem_row_major);
            }
        }
        __syncthreads();
        if constexpr (DK == 128) {
            if ((lane >> 4) == half) {
                int c0 = (lane & 15) * 4;
                #pragma unroll
                for (int ds = 0; ds < C_ROWS_PER_WARP; ++ds) {
                    int dt = warp + ds * 4;
                    reg_dQ[ds][0] += s_F[dt][c0 + 0];
                    reg_dQ[ds][1] += s_F[dt][c0 + 1];
                    reg_dQ[ds][2] += s_F[dt][c0 + 2];
                    reg_dQ[ds][3] += s_F[dt][c0 + 3];
                }
            }
        } else {
            int c0 = lane * 2;
            #pragma unroll
            for (int ds = 0; ds < C_ROWS_PER_WARP; ++ds) {
                int dt = warp + ds * 4;
                reg_dQ[ds][0] += s_F[dt][c0 + 0];
                reg_dQ[ds][1] += s_F[dt][c0 + 1];
            }
        }
        __syncthreads();
    }

    // 5d. reg_dK += M_tilde^T[M][C] @ Q_hat[C][DK]
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int half = 0; half < DK_HALVES; ++half) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.0f);
            int n0 = half * 64 + warp * 16;
            #pragma unroll
            for (int kk = 0; kk < C; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, s_Mt + kk * 64 + mt * 16, 64);
                wmma::load_matrix_sync(b, s_Q_flat + kk * DK + n0, DK);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(&s_F[0][warp * 16], c, 64, wmma::mem_row_major);
            __syncthreads();
            if constexpr (DK == 128) {
                if ((lane >> 4) == half) {
                    int c0 = (lane & 15) * 4;
                    #pragma unroll
                    for (int r_step = 0; r_step < 4; ++r_step) {
                        int ms = mt * 4 + r_step;
                        int r = warp + r_step * 4;
                        reg_dK[ms][0] += s_F[r][c0 + 0];
                        reg_dK[ms][1] += s_F[r][c0 + 1];
                        reg_dK[ms][2] += s_F[r][c0 + 2];
                        reg_dK[ms][3] += s_F[r][c0 + 3];
                    }
                }
            } else {
                int c0 = lane * 2;
                #pragma unroll
                for (int r_step = 0; r_step < 4; ++r_step) {
                    int ms = mt * 4 + r_step;
                    int r = warp + r_step * 4;
                    reg_dK[ms][0] += s_F[r][c0 + 0];
                    reg_dK[ms][1] += s_F[r][c0 + 1];
                }
            }
            __syncthreads();
        }
    }

    // Step 6: Reverse cumsum -> dG, write dBeta, L2-norm backward -> dQ & dK
    if (tid == 0) {
        for (int dt = 0; dt < C; ++dt) {
            float sum_u = 0.0f;
            #pragma unroll
            for (int u = 0; u < HH; ++u) sum_u += s_dG[dt * HH + u];
            s_dG_tok[dt] += sum_u;
        }
        s_dG_tok[C - 1] += s_dG_end;
        float acc = 0.0f;
        for (int dt = C - 1; dt >= 0; --dt) {
            acc += s_dG_tok[dt];
            dG[(size_t)(t0 + dt) * H + head] = acc;
        }
    }
    if (tid < M) {
        int dt = tid / HH;
        int u = tid - dt * HH;
        dBeta[((size_t)(t0 + dt) * H + head) * HH + u] = s_dbeta[tid];
    }

    // L2-norm backward for Q
    #pragma unroll
    for (int ds = 0; ds < C_ROWS_PER_WARP; ++ds) {
        int dt = warp + ds * 4;
        const __nv_bfloat16* q_ptr = q + ((size_t)(t0 + dt) * H + head) * DK;
        float f[4];
        load_dk_row<DK>(q_ptr, lane, f);
        float sq = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
        float tot = __shfl_sync(0xffffffffu, gdp_warp_reduce_sum(sq), 0);
        float inv = rsqrtf(fmaxf(tot, 1e-12f));
        float inv_q = q_scale * inv;
        float dot = (reg_dQ[ds][0] * f[0] + reg_dQ[ds][1] * f[1] +
                     reg_dQ[ds][2] * f[2] + reg_dQ[ds][3] * f[3]) * inv_q;
        dot = __shfl_sync(0xffffffffu, gdp_warp_reduce_sum(dot), 0);
        float proj = (tot > 1e-12f) ? (dot * inv * inv) : 0.0f;
        float out[4] = {
            inv_q * reg_dQ[ds][0] - proj * f[0],
            inv_q * reg_dQ[ds][1] - proj * f[1],
            inv_q * reg_dQ[ds][2] - proj * f[2],
            inv_q * reg_dQ[ds][3] - proj * f[3],
        };
        store_dk_row<DK>(dQ + ((size_t)(t0 + dt) * H + head) * DK, lane, out);
    }

    // L2-norm backward for K
    #pragma unroll
    for (int ms = 0; ms < M_ROWS_PER_WARP; ++ms) {
        int m = warp + ms * 4;
        int dt = m / HH;
        int u = m - dt * HH;
        const __nv_bfloat16* k_ptr = k + (((size_t)(t0 + dt) * H + head) * HH + u) * DK;
        float f[4];
        load_dk_row<DK>(k_ptr, lane, f);
        float sq = f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
        float tot = __shfl_sync(0xffffffffu, gdp_warp_reduce_sum(sq), 0);
        float inv = rsqrtf(fmaxf(tot, 1e-12f));
        float dot = (reg_dK[ms][0] * f[0] + reg_dK[ms][1] * f[1] +
                     reg_dK[ms][2] * f[2] + reg_dK[ms][3] * f[3]) * inv;
        dot = __shfl_sync(0xffffffffu, gdp_warp_reduce_sum(dot), 0);
        float proj = (tot > 1e-12f) ? (dot * inv * inv) : 0.0f;
        float out[4] = {
            inv * reg_dK[ms][0] - proj * f[0],
            inv * reg_dK[ms][1] - proj * f[1],
            inv * reg_dK[ms][2] - proj * f[2],
            inv * reg_dK[ms][3] - proj * f[3],
        };
        store_dk_row<DK>(dK + (((size_t)(t0 + dt) * H + head) * HH + u) * DK, lane, out);
    }
}

// ============================================================================
// C-ABI Dispatch Entry Points
// ============================================================================
template <int HH, int DK, int DV>
static int launch_gdp_fwd(
    const void* q, const void* k, const void* v, const float* g, const float* beta,
    void* wy_scratch, void* s_ckpt, void* out, int S_pad, int H)
{
    constexpr int C = GdpDims<HH>::C;
    if (S_pad % C != 0) return -2;
    int n_chunks = S_pad / C;
    dim3 g_prep(H, n_chunks);
    dim3 g_scan(H, DV / 16);
    gdp_train_wy_prep_kernel<HH, DK, DV><<<g_prep, 128, 0, gdp_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q),
        reinterpret_cast<const __nv_bfloat16*>(k),
        reinterpret_cast<const __nv_bfloat16*>(v),
        g, beta, reinterpret_cast<uint8_t*>(wy_scratch), H, n_chunks);
    GDP_CHECK_RET(cudaGetLastError());
    gdp_train_fwd_scan_kernel<HH, DK, DV><<<g_scan, 128, 0, gdp_stream()>>>(
        reinterpret_cast<const uint8_t*>(wy_scratch),
        reinterpret_cast<__nv_bfloat16*>(s_ckpt),
        reinterpret_cast<__nv_bfloat16*>(out), H, n_chunks);
    GDP_CHECK_RET(cudaGetLastError());
    return 0;
}

template <int HH, int DK, int DV>
static int launch_gdp_bwd(
    const void* q, const void* k, const void* v, const float* g, const float* beta,
    const void* s_ckpt, const void* dO,
    void* wy_scratch, void* dU_rhs_buf, void* partials_buf,
    void* dQ, void* dK, void* dV, float* dG, float* dBeta,
    int S_pad, int H)
{
    constexpr int C = GdpDims<HH>::C;
    if (S_pad % C != 0) return -2;
    int n_chunks = S_pad / C;
    dim3 g_prep(H, n_chunks);
    dim3 g_scan(H, DV / 16);

    gdp_train_wy_prep_kernel<HH, DK, DV><<<g_prep, 128, 0, gdp_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q),
        reinterpret_cast<const __nv_bfloat16*>(k),
        reinterpret_cast<const __nv_bfloat16*>(v),
        g, beta, reinterpret_cast<uint8_t*>(wy_scratch), H, n_chunks);
    GDP_CHECK_RET(cudaGetLastError());

    gdp_train_bwd_scan_kernel<HH, DK, DV><<<g_scan, 128, 0, gdp_stream()>>>(
        reinterpret_cast<const uint8_t*>(wy_scratch),
        reinterpret_cast<const __nv_bfloat16*>(s_ckpt),
        reinterpret_cast<const __nv_bfloat16*>(dO),
        reinterpret_cast<__nv_bfloat16*>(dU_rhs_buf),
        reinterpret_cast<uint8_t*>(partials_buf), H, n_chunks);
    GDP_CHECK_RET(cudaGetLastError());

    gdp_train_wy_bwd_kernel<HH, DK, DV><<<g_prep, 128, 0, gdp_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q),
        reinterpret_cast<const __nv_bfloat16*>(k),
        reinterpret_cast<const __nv_bfloat16*>(v),
        g, beta,
        reinterpret_cast<const uint8_t*>(wy_scratch),
        reinterpret_cast<const __nv_bfloat16*>(dU_rhs_buf),
        reinterpret_cast<const uint8_t*>(partials_buf),
        reinterpret_cast<__nv_bfloat16*>(dQ),
        reinterpret_cast<__nv_bfloat16*>(dK),
        reinterpret_cast<__nv_bfloat16*>(dV),
        dG, dBeta, H, n_chunks);
    GDP_CHECK_RET(cudaGetLastError());
    return 0;
}

#define DISPATCH_GDP_CONFIGS(CALL) \
    if (num_hh == 3 && d_k == 64  && d_v == 32)  CALL(3, 64, 32); \
    else if (num_hh == 3 && d_k == 128 && d_v == 64)  CALL(3, 128, 64); \
    else if (num_hh == 1 && d_k == 128 && d_v == 128) CALL(1, 128, 128); \
    else if (num_hh == 3 && d_k == 128 && d_v == 32)  CALL(3, 128, 32); \
    else if (num_hh == 2 && d_k == 128 && d_v == 64)  CALL(2, 128, 64); \
    else if (num_hh == 2 && d_k == 64  && d_v == 32)  CALL(2, 64, 32);

extern "C" void breadgin_gdp_wy_scratch_sizes(
    int H, int S_pad, int d_k, int d_v, int num_hh,
    size_t* out_wy_bytes, size_t* out_du_bytes, size_t* out_partials_bytes, int* out_chunk_toks)
{
    *out_wy_bytes = 0;
    *out_du_bytes = 0;
    *out_partials_bytes = 0;
    *out_chunk_toks = 0;
    #define FILL_SZ(HH, DK, DV) do { \
        using L = GdpWyLayout<HH, DK, DV>; \
        int nc = (S_pad + L::C - 1) / L::C; \
        *out_chunk_toks = L::C; \
        *out_wy_bytes = (size_t)H * nc * L::CHUNK_BYTES; \
        *out_du_bytes = (size_t)H * nc * L::M * DV * 2; \
        *out_partials_bytes = (size_t)H * nc * L::DV_TILES * L::PARTIAL_TILE_BYTES; \
    } while (0)
    DISPATCH_GDP_CONFIGS(FILL_SZ)
    #undef FILL_SZ
}

extern "C" int breadgin_gdp_wy_fwd_bf16(
    const void* q, const void* k, const void* v, const float* g, const float* beta,
    void* wy_scratch, void* s_ckpt, void* out,
    int S_pad, int H, int d_k, int d_v, int num_hh)
{
    if (S_pad <= 0 || H <= 0) return 0;
    #define CALL_FWD(HH, DK, DV) return launch_gdp_fwd<HH, DK, DV>(q, k, v, g, beta, wy_scratch, s_ckpt, out, S_pad, H)
    DISPATCH_GDP_CONFIGS(CALL_FWD)
    #undef CALL_FWD
    fprintf(stderr, "breadgin_gdp_wy_fwd_bf16: unsupported HH=%d d_k=%d d_v=%d\n", num_hh, d_k, d_v);
    return -1;
}

extern "C" int breadgin_gdp_wy_bwd_bf16(
    const void* q, const void* k, const void* v, const float* g, const float* beta,
    const void* s_ckpt, const void* dO,
    void* wy_scratch, void* dU_rhs_buf, void* partials_buf,
    void* dQ, void* dK, void* dV, float* dG, float* dBeta,
    int S_pad, int H, int d_k, int d_v, int num_hh)
{
    if (S_pad <= 0 || H <= 0) return 0;
    #define CALL_BWD(HH, DK, DV) return launch_gdp_bwd<HH, DK, DV>(q, k, v, g, beta, s_ckpt, dO, wy_scratch, dU_rhs_buf, partials_buf, dQ, dK, dV, dG, dBeta, S_pad, H)
    DISPATCH_GDP_CONFIGS(CALL_BWD)
    #undef CALL_BWD
    fprintf(stderr, "breadgin_gdp_wy_bwd_bf16: unsupported HH=%d d_k=%d d_v=%d\n", num_hh, d_k, d_v);
    return -1;
}
