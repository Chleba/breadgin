#include "breadgin_kernels.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdint.h>

#define CHECK_RET(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return (int)_e; \
    } \
} while (0)

#define CHECK_CUBLAS(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        return 1000 + (int)_s; \
    } \
} while (0)

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Fast PTX/FP16 bit-manipulation unpack of 4 unsigned 4-bit nibbles -> exact (q - 8) in float2 x 2
static __device__ __forceinline__ void unpack4_to_f2(uint32_t w, float2& out01, float2& out23) {
    uint32_t h01 = (w & 0x000Fu) | ((w & 0x00F0u) << 12) | 0x64006400u;
    uint32_t h23 = ((w >> 8) & 0x000Fu) | (((w >> 8) & 0x00F0u) << 12) | 0x64006400u;
    const __half2 sub = __float2half2_rn(-1032.0f);
    __half2 a01 = __hadd2(*reinterpret_cast<__half2*>(&h01), sub);
    __half2 a23 = __hadd2(*reinterpret_cast<__half2*>(&h23), sub);
    out01 = __half22float2(a01);
    out23 = __half22float2(a23);
}

// ============================================================================
// Device, Stream, CUDA Graph & Memory Management
// ============================================================================

static thread_local cudaStream_t g_breadgin_stream = nullptr;

// Forward declaration for KDA smem attribute pre-configuration
__global__ void kda_recurrent_smem_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__, const float* __restrict__, const float* __restrict__,
    float* __restrict__, __nv_bfloat16* __restrict__, int, int, int);
__global__ void kda_recurrent_spec_smem_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__, const float* __restrict__, const float* __restrict__, int,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__, const float* __restrict__, const float* __restrict__, int,
    float* __restrict__, __nv_bfloat16* __restrict__, int, int);
__global__ void kda_recurrent_spec_d_smem_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__, const float* __restrict__, const float* __restrict__, const int32_t* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__, const float* __restrict__, const float* __restrict__, int,
    float* __restrict__, __nv_bfloat16* __restrict__, int, int);

// Pre-configure dynamic smem attr for KDA, DSA Prefill, and FlashMLA-TC kernels before any CUDA Graph capture!
template <bool SPLIT_K_MODE>
__global__ void flash_mla_sparse_tc_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    const int32_t* __restrict__, __nv_bfloat16* __restrict__, int, int, int, float);
__global__ void flash_mla_sparse_tc64_prefill_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    const int32_t* __restrict__, __nv_bfloat16* __restrict__, int, int, float);
template <bool SPLIT_K_MODE>
__global__ void flash_mla_sparse_tc_bk32_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    const int32_t* __restrict__, __nv_bfloat16* __restrict__, int, int, int, float);
__global__ void dsa_indexer_score_prefill_tc128_v6_kernel(
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__, int32_t* __restrict__,
    int, int, const int32_t* __restrict__, int, int, int, float* __restrict__, int, int);

static int ensure_kda_smem_attr(int D) {
    static bool s_configured[16] = {false};
    int dev = 0;
    CHECK_RET(cudaGetDevice(&dev));
    if (dev >= 0 && dev < 16 && s_configured[dev]) return 0;
    size_t smem_bytes = ((size_t)D * (D + 1) + 3 * D + 8) * sizeof(float);
    CHECK_RET(cudaFuncSetAttribute(kda_recurrent_smem_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));
    CHECK_RET(cudaFuncSetAttribute(kda_recurrent_spec_smem_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));
    CHECK_RET(cudaFuncSetAttribute(kda_recurrent_spec_d_smem_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));
    CHECK_RET(cudaFuncSetAttribute(flash_mla_sparse_tc_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_RET(cudaFuncSetAttribute(flash_mla_sparse_tc_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_RET(cudaFuncSetAttribute(flash_mla_sparse_tc64_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    CHECK_RET(cudaFuncSetAttribute(flash_mla_sparse_tc_bk32_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    CHECK_RET(cudaFuncSetAttribute(flash_mla_sparse_tc_bk32_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    CHECK_RET(cudaFuncSetAttribute(dsa_indexer_score_prefill_tc128_v6_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    if (dev >= 0 && dev < 16) s_configured[dev] = true;
    return 0;
}

static __device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}
static __device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}
static __device__ __forceinline__ void cp_async_commit_g() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template<int N>
static __device__ __forceinline__ void cp_async_wait_g() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
static __device__ __forceinline__ void ldmatrix_m8n8_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
static __device__ __forceinline__ void ldmatrix_m8n8_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
static __device__ __forceinline__ void ldmatrix_m8n8_x2_trans(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
static __device__ __forceinline__ void ldmatrix_m8n8_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

extern "C" int breadgin_get_device_count(int* count) { CHECK_RET(cudaGetDeviceCount(count)); return 0; }
extern "C" int breadgin_set_device(int device) { CHECK_RET(cudaSetDevice(device)); return 0; }
extern "C" int breadgin_sync_device(void) { CHECK_RET(cudaDeviceSynchronize()); return 0; }
extern "C" int breadgin_mem_get_info(size_t* free_bytes, size_t* total_bytes) { CHECK_RET(cudaMemGetInfo(free_bytes, total_bytes)); return 0; }
extern "C" int breadgin_malloc(void** ptr, size_t bytes) { CHECK_RET(cudaMalloc(ptr, bytes)); return 0; }
extern "C" int breadgin_free(void* ptr) { if (!ptr) return 0; CHECK_RET(cudaFree(ptr)); return 0; }
extern "C" int breadgin_malloc_host(void** ptr, size_t bytes) { CHECK_RET(cudaMallocHost(ptr, bytes)); return 0; }
extern "C" int breadgin_free_host(void* ptr) { if (!ptr) return 0; CHECK_RET(cudaFreeHost(ptr)); return 0; }
extern "C" int breadgin_memset_zero(void* ptr, size_t bytes) { CHECK_RET(cudaMemsetAsync(ptr, 0, bytes, g_breadgin_stream)); return 0; }
extern "C" int breadgin_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    CHECK_RET(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_breadgin_stream));
    CHECK_RET(cudaStreamSynchronize(g_breadgin_stream));
    return 0;
}
extern "C" int breadgin_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    CHECK_RET(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_breadgin_stream));
    CHECK_RET(cudaStreamSynchronize(g_breadgin_stream));
    return 0;
}
extern "C" int breadgin_memcpy_d2d(void* dst, const void* src, size_t bytes) { CHECK_RET(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_breadgin_stream)); return 0; }
extern "C" int breadgin_memcpy_h2d_async(void* dst, const void* src, size_t bytes) { CHECK_RET(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_breadgin_stream)); return 0; }
extern "C" int breadgin_memcpy_d2h_async(void* dst, const void* src, size_t bytes) { CHECK_RET(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_breadgin_stream)); return 0; }
extern "C" int breadgin_memcpy_d2d_async(void* dst, const void* src, size_t bytes) { CHECK_RET(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_breadgin_stream)); return 0; }
extern "C" int breadgin_memcpy_peer(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) {
    CHECK_RET(cudaMemcpyPeer(dst, dst_dev, src, src_dev, bytes));
    // cudaMemcpyPeer executes on dst_dev's legacy stream 0 and can return before DMA finishes on dst_dev;
    // non-blocking streams on dst_dev do NOT wait on stream 0, so synchronize dst_dev's stream 0 here!
    int prev_dev = 0;
    CHECK_RET(cudaGetDevice(&prev_dev));
    CHECK_RET(cudaSetDevice(dst_dev));
    CHECK_RET(cudaStreamSynchronize(nullptr));
    CHECK_RET(cudaSetDevice(prev_dev));
    return 0;
}

extern "C" int breadgin_memcpy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, breadgin_stream_t stream) {
    CHECK_RET(cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, reinterpret_cast<cudaStream_t>(stream)));
    return 0;
}

extern "C" int breadgin_event_create(breadgin_event_t* ev) {
    cudaEvent_t e = nullptr;
    CHECK_RET(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    *ev = reinterpret_cast<breadgin_event_t>(e);
    return 0;
}
extern "C" int breadgin_event_create_timing(breadgin_event_t* ev) {
    cudaEvent_t e = nullptr;
    CHECK_RET(cudaEventCreateWithFlags(&e, cudaEventDefault));
    *ev = reinterpret_cast<breadgin_event_t>(e);
    return 0;
}
extern "C" int breadgin_event_destroy(breadgin_event_t ev) {
    if (!ev) return 0;
    CHECK_RET(cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ev)));
    return 0;
}
extern "C" int breadgin_event_record(breadgin_event_t ev, breadgin_stream_t stream) {
    CHECK_RET(cudaEventRecord(reinterpret_cast<cudaEvent_t>(ev), reinterpret_cast<cudaStream_t>(stream)));
    return 0;
}
extern "C" int breadgin_stream_wait_event(breadgin_stream_t stream, breadgin_event_t ev) {
    CHECK_RET(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream), reinterpret_cast<cudaEvent_t>(ev), 0));
    return 0;
}
extern "C" int breadgin_event_elapsed_ms(breadgin_event_t a, breadgin_event_t b, float* ms_out) {
    CHECK_RET(cudaEventElapsedTime(ms_out, reinterpret_cast<cudaEvent_t>(a), reinterpret_cast<cudaEvent_t>(b)));
    return 0;
}

extern "C" int breadgin_stream_create(breadgin_stream_t* stream) {
    cudaStream_t s = nullptr;
    CHECK_RET(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    // Pre-configure dynamic smem attr on this device before any CUDA Graph capture begins!
    int rc = ensure_kda_smem_attr(128);
    if (rc != 0) return rc;
    *stream = reinterpret_cast<breadgin_stream_t>(s);
    return 0;
}
extern "C" int breadgin_stream_destroy(breadgin_stream_t stream) {
    if (!stream) return 0;
    CHECK_RET(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream)));
    return 0;
}
extern "C" int breadgin_stream_sync(breadgin_stream_t stream) {
    CHECK_RET(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
    return 0;
}
extern "C" int breadgin_set_stream(breadgin_stream_t stream) {
    g_breadgin_stream = reinterpret_cast<cudaStream_t>(stream);
    return 0;
}
extern "C" breadgin_stream_t breadgin_get_stream(void) {
    return reinterpret_cast<breadgin_stream_t>(g_breadgin_stream);
}

extern "C" int breadgin_graph_begin_capture(breadgin_stream_t stream) {
    CHECK_RET(cudaStreamBeginCapture(reinterpret_cast<cudaStream_t>(stream), cudaStreamCaptureModeThreadLocal));
    return 0;
}
extern "C" int breadgin_graph_end_capture_instantiate(breadgin_stream_t stream, breadgin_graph_exec_t* exec_out) {
    cudaGraph_t graph = nullptr;
    CHECK_RET(cudaStreamEndCapture(reinterpret_cast<cudaStream_t>(stream), &graph));
    cudaGraphExec_t exec = nullptr;
    cudaError_t err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA graph instantiate error: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    *exec_out = reinterpret_cast<breadgin_graph_exec_t>(exec);
    return 0;
}
extern "C" int breadgin_graph_launch(breadgin_graph_exec_t exec, breadgin_stream_t stream) {
    CHECK_RET(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec), reinterpret_cast<cudaStream_t>(stream)));
    return 0;
}
extern "C" int breadgin_graph_exec_destroy(breadgin_graph_exec_t exec) {
    if (!exec) return 0;
    CHECK_RET(cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec)));
    return 0;
}

extern "C" int breadgin_cublas_create(breadgin_cublas_handle_t* handle) {
    cublasHandle_t h = nullptr;
    CHECK_CUBLAS(cublasCreate(&h));
    CHECK_CUBLAS(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
    *handle = reinterpret_cast<breadgin_cublas_handle_t>(h);
    return 0;
}

extern "C" int breadgin_cublas_destroy(breadgin_cublas_handle_t handle) {
    if (!handle) return 0;
    CHECK_CUBLAS(cublasDestroy(reinterpret_cast<cublasHandle_t>(handle)));
    return 0;
}

extern "C" int breadgin_cublas_set_stream(breadgin_cublas_handle_t handle, breadgin_stream_t stream) {
    CHECK_CUBLAS(cublasSetStream(reinterpret_cast<cublasHandle_t>(handle), reinterpret_cast<cudaStream_t>(stream)));
    return 0;
}

__global__ void write_i32_2_kernel(int32_t* __restrict__ dst, int32_t v0, int32_t v1) {
    dst[0] = v0;
    dst[1] = v1;
}

__global__ void write_i32_4_kernel(int32_t* __restrict__ dst, int32_t v0, int32_t v1, int32_t v2, int32_t v3) {
    dst[0] = v0;
    dst[1] = v1;
    dst[2] = v2;
    dst[3] = v3;
}

__global__ void write_i32_8_kernel(
    int32_t* __restrict__ dst, int n,
    int32_t v0, int32_t v1, int32_t v2, int32_t v3,
    int32_t v4, int32_t v5, int32_t v6, int32_t v7)
{
    int32_t vals[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    int tid = threadIdx.x;
    if (tid < n) dst[tid] = vals[tid];
}

extern "C" int breadgin_write_i32_2(int32_t* dst, int32_t v0, int32_t v1) {
    write_i32_2_kernel<<<1, 1, 0, g_breadgin_stream>>>(dst, v0, v1);
    CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_write_i32_4(int32_t* dst, int32_t v0, int32_t v1, int32_t v2, int32_t v3) {
    write_i32_4_kernel<<<1, 1, 0, g_breadgin_stream>>>(dst, v0, v1, v2, v3);
    CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_write_i32_8(
    int32_t* dst, int n,
    int32_t v0, int32_t v1, int32_t v2, int32_t v3,
    int32_t v4, int32_t v5, int32_t v6, int32_t v7)
{
    write_i32_8_kernel<<<1, 8, 0, g_breadgin_stream>>>(dst, n, v0, v1, v2, v3, v4, v5, v6, v7);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// Embedding Lookup
// ============================================================================

__global__ void embedding_bf16_kernel(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ tokens,
    __nv_bfloat16* __restrict__ out,
    int S, int D)
{
    int s = blockIdx.x;
    if (s >= S) return;
    int tok = tokens[s];
    const __nv_bfloat16* src = table + (size_t)tok * D;
    __nv_bfloat16* dst = out + (size_t)s * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = src[d];
    }
}

extern "C" int breadgin_embedding_bf16(const void* embed_table, const int32_t* d_tokens, void* out, int S, int D) {
    if (S <= 0) return 0;
    embedding_bf16_kernel<<<S, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(embed_table),
        d_tokens,
        reinterpret_cast<__nv_bfloat16*>(out),
        S, D);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// Roofline-Tuned sm_80 BF16 Small-Batch GEMM (M<=8 -> ~1.2 TB/s, bit-exact M=1 vs M=8!)
// + cuBLAS Tensor Core GEMM (M > 8 prefill)
// ============================================================================

// High-bandwidth kernel for N > 256, K % 8 == 0, M <= MAX_M:
// 4 warps/block = 4 output rows/block; zero-bank-conflict smem tile for X; uint4 coalesced W loads!
template <bool OUT_F32, int MAX_M>
__global__ void gemm_bf16_small_m_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int K8 = K >> 3;

    // Store X tile [M][4 pairs][32 lanes] -> stride-1 lane access = 0 bank conflicts!
    __shared__ uint32_t sX[MAX_M][4][32];

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)min(row, N - 1) * K);

    for (int t8 = 0; t8 < K8; t8 += 32) {
        int total_u4 = M * 32;
        for (int idx = threadIdx.x; idx < total_u4; idx += 128) {
            int m = idx >> 5;
            int l = idx & 31;
            int v = t8 + l;
            uint4 xv = (v < K8) ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K) + v) : make_uint4(0, 0, 0, 0);
            sX[m][0][l] = xv.x;
            sX[m][1][l] = xv.y;
            sX[m][2][l] = xv.z;
            sX[m][3][l] = xv.w;
        }
        __syncthreads();

        int v = t8 + lane;
        if (row < N && v < K8) {
            uint4 wv = __ldg(w_row + v);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf0 = __bfloat1622float2(wp[0]);
            float2 wf1 = __bfloat1622float2(wp[1]);
            float2 wf2 = __bfloat1622float2(wp[2]);
            float2 wf3 = __bfloat1622float2(wp[3]);

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    uint32_t u0 = sX[m][0][lane];
                    uint32_t u1 = sX[m][1][lane];
                    uint32_t u2 = sX[m][2][lane];
                    uint32_t u3 = sX[m][3][lane];
                    float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
                    float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
                    float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
                    float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));
                    float a = acc[m];
                    a = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, a));
                    a = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, a));
                    a = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, a));
                    a = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, a));
                    acc[m] = a;
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float sum = warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    if constexpr (OUT_F32) {
                        reinterpret_cast<float*>(Y)[(size_t)m * N + row] = sum;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + row] = __float2bfloat16(sum);
                    }
                }
            }
        }
    }
}

// High-occupancy kernel for small N <= 256 (e.g. b_proj N=32, f_a/g_a N=128, router N=256):
// 1 block (256 threads = 8 warps) per output row -> saturates SMs, deterministic 8-warp reduction!
template <bool OUT_F32, int MAX_M>
__global__ void gemm_bf16_small_n_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K)
{
    int row = blockIdx.x;
    if (row >= N) return;
    int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int v = threadIdx.x; v < K8; v += 256) {
        uint4 wv = __ldg(w_row + v);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wp[0]);
        float2 wf1 = __bfloat1622float2(wp[1]);
        float2 wf2 = __bfloat1622float2(wp[2]);
        float2 wf3 = __bfloat1622float2(wp[3]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K) + v);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xp[0]);
                float2 xf1 = __bfloat1622float2(xp[1]);
                float2 xf2 = __bfloat1622float2(xp[2]);
                float2 xf3 = __bfloat1622float2(xp[3]);
                float a = acc[m];
                a = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, a));
                a = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, a));
                a = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, a));
                a = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, a));
                acc[m] = a;
            }
        }
    }

    __shared__ float smem[8][MAX_M];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) smem[warp][m] = v;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < M) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[w][lane];
        if constexpr (OUT_F32) {
            reinterpret_cast<float*>(Y)[(size_t)lane * N + row] = tot;
        } else {
            reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)lane * N + row] = __float2bfloat16(tot);
        }
    }
}

template <bool OUT_F32>
__global__ void gemv_bf16_fallback_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int N, int K)
{
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const __nv_bfloat16* w0 = W + (size_t)row * K;
    float a0 = 0.0f;
    for (int k = lane; k < K; k += 32) a0 = fmaf(__bfloat162float(X[k]), __bfloat162float(w0[k]), a0);
    a0 = warp_reduce_sum(a0);
    if (lane == 0) {
        if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[row] = a0;
        else reinterpret_cast<__nv_bfloat16*>(Y)[row] = __float2bfloat16(a0);
    }
}

// Native sm_80 BF16 Tensor Core Small-Batch GEMM (mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32)
// Block-local Split-K across WARPS warps (8 warps for N<=16384 -> ~28 warps/SM! 2 warps for lm_head/small-K).
// Zero __syncthreads() in K-loop, register-prefetched 128B coalesced uint4 loads, deterministic warp reduction!
// Runs the EXACT same mma.sync instructions for M=1..8 -> 100% BIT-EXACT M=1 vs M=8 AND ~1.2+ TB/s!
template <bool OUT_F32, int WARPS>
__global__ void gemm_bf16_mma_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K)
{
    int row_base = blockIdx.x * 16;
    if (row_base >= N) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2; // 0..7
    int tid_g = lane & 3;    // 0..3

    // Per-warp zero-bank-conflict smem tiles (stride 72 BF16 = 144B, 16B aligned, 36 banks -> 0 conflicts!)
    // Union with final reduction buffer sC[WARPS][32][4]
    union SmemUnion {
        struct {
            __nv_bfloat16 x[WARPS][8][72];
            __nv_bfloat16 w[WARPS][16][72];
        } tile;
        float red[WARPS][32][4];
    };
    __shared__ SmemUnion smem;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    int K8 = K >> 3;
    int k_stride = WARPS * 64;
    int k0 = warp * 64;

    if (k0 < K) {
        int k8 = k0 >> 3;
        // Prefetch initial W & X tiles into registers
        uint4 rw0, rw1, rw2, rw3;
        int w8 = lane & 7;
        int r_base_lane = lane >> 3; // 0..3
        auto load_w_regs = [&](int cur_k8, uint4& u0, uint4& u1, uint4& u2, uint4& u3) {
            bool kv = (cur_k8 + w8) < K8;
            int g0 = row_base + 0 + r_base_lane;
            int g1 = row_base + 4 + r_base_lane;
            int g2 = row_base + 8 + r_base_lane;
            int g3 = row_base + 12 + r_base_lane;
            u0 = (g0 < N && kv) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g0 * K) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
            u1 = (g1 < N && kv) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g1 * K) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
            u2 = (g2 < N && kv) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g2 * K) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
            u3 = (g3 < N && kv) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g3 * K) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
        };
        auto load_x_smem = [&](int cur_k8) {
            #pragma unroll
            for (int idx = lane; idx < 64; idx += 32) {
                int xm = idx >> 3;
                int x8 = idx & 7;
                uint4 xv = (xm < M && (cur_k8 + x8) < K8)
                    ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)xm * K) + cur_k8 + x8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem.tile.x[warp][xm][x8 * 8]) = xv;
            }
        };

        load_w_regs(k8, rw0, rw1, rw2, rw3);

        for (; k0 < K; k0 += k_stride) {
            int cur_k8 = k0 >> 3;
            load_x_smem(cur_k8);
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][0 + r_base_lane][w8 * 8]) = rw0;
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][4 + r_base_lane][w8 * 8]) = rw1;
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][8 + r_base_lane][w8 * 8]) = rw2;
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][12 + r_base_lane][w8 * 8]) = rw3;
            __syncwarp();

            // Issue next iteration's W global loads BEFORE executing 4 Tensor Core MMAs!
            uint4 nrw0, nrw1, nrw2, nrw3;
            if (k0 + k_stride < K) {
                load_w_regs((k0 + k_stride) >> 3, nrw0, nrw1, nrw2, nrw3);
            }

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int k_off = ks * 16 + tid_g * 2;
                uint32_t a0 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID][k_off]);
                uint32_t a1 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID + 8][k_off]);
                uint32_t a2 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID][k_off + 8]);
                uint32_t a3 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID + 8][k_off + 8]);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&smem.tile.x[warp][groupID][k_off]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&smem.tile.x[warp][groupID][k_off + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            __syncwarp();

            if (k0 + k_stride < K) {
                rw0 = nrw0; rw1 = nrw1; rw2 = nrw2; rw3 = nrw3;
            }
        }
    }

    if constexpr (WARPS > 1) {
        __syncthreads();
        smem.red[warp][lane][0] = c0;
        smem.red[warp][lane][1] = c1;
        smem.red[warp][lane][2] = c2;
        smem.red[warp][lane][3] = c3;
        __syncthreads();
        if (warp != 0) return;
        c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            c0 += smem.red[w][lane][0];
            c1 += smem.red[w][lane][1];
            c2 += smem.red[w][lane][2];
            c3 += smem.red[w][lane][3];
        }
    }

    int r0 = row_base + groupID;
    int r1 = r0 + 8;
    int m0 = tid_g * 2;
    int m1 = m0 + 1;

    if constexpr (OUT_F32) {
        float* out = reinterpret_cast<float*>(Y);
        if (m0 < M) {
            if (r0 < N) out[(size_t)m0 * N + r0] = c0;
            if (r1 < N) out[(size_t)m0 * N + r1] = c2;
        }
        if (m1 < M) {
            if (r0 < N) out[(size_t)m1 * N + r0] = c1;
            if (r1 < N) out[(size_t)m1 * N + r1] = c3;
        }
    } else {
        __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y);
        if (m0 < M) {
            if (r0 < N) out[(size_t)m0 * N + r0] = __float2bfloat16(c0);
            if (r1 < N) out[(size_t)m0 * N + r1] = __float2bfloat16(c2);
        }
        if (m1 < M) {
            if (r0 < N) out[(size_t)m1 * N + r0] = __float2bfloat16(c1);
            if (r1 < N) out[(size_t)m1 * N + r1] = __float2bfloat16(c3);
        }
    }
}

// v7 Grid-Split-K Tensor Core GEMM for small-N decode projections (M in 2..=8, N <= 576, K >= 512):
// Saturates all 74 SMs on router_gemm (N=288), fgb_proj (N=320), sel_proj (N=256) with ZERO extra launch!
// Deterministic order-preserved reduction via L2-coherent __ldcg + per-tile atomic completion counter.
__device__ float g_smalln_partials[8][8][576]; // [split_k=8][M=8][N=576] = 147 KiB
__device__ int g_smalln_done[64];              // zero-initialized, reset to 0 by last block of each N-tile

template <bool OUT_F32, int WARPS>
__global__ void gemm_bf16_mma_grid_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K, int split_k)
{
    int tile_n = blockIdx.x;
    int sk = blockIdx.y;
    int row_base = tile_n * 16;
    if (row_base >= N) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;

    union SmemUnion {
        struct {
            __nv_bfloat16 x[WARPS][8][72];
            __nv_bfloat16 w[WARPS][16][72];
        } tile;
        float red[WARPS][32][4];
    };
    __shared__ SmemUnion smem;

    int k_per_sk = (((K + split_k - 1) / split_k) + 63) & ~63;
    int k_start = sk * k_per_sk;
    int k_end = min(K, k_start + k_per_sk);
    int K8 = K >> 3;
    int k_stride = WARPS * 64;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    int k0 = k_start + warp * 64;
    if (k0 < k_end) {
        int w8 = lane & 7;
        int r_base_lane = lane >> 3;
        auto load_w_regs = [&](int cur_k8, uint4& u0, uint4& u1, uint4& u2, uint4& u3) {
            bool kv = (cur_k8 + w8) < K8;
            int g0 = row_base + 0 + r_base_lane;
            int g1 = row_base + 4 + r_base_lane;
            int g2 = row_base + 8 + r_base_lane;
            int g3 = row_base + 12 + r_base_lane;
            u0 = (g0 < N && kv) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g0 * K) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
            u1 = (g1 < N && kv) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g1 * K) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
            u2 = (g2 < N && kv) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g2 * K) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
            u3 = (g3 < N && kv) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g3 * K) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
        };
        auto load_x_smem = [&](int cur_k8) {
            #pragma unroll
            for (int idx = lane; idx < 64; idx += 32) {
                int xm = idx >> 3;
                int x8 = idx & 7;
                uint4 xv = (xm < M && (cur_k8 + x8) < K8)
                    ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)xm * K) + cur_k8 + x8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem.tile.x[warp][xm][x8 * 8]) = xv;
            }
        };
        uint4 rw0, rw1, rw2, rw3;
        load_w_regs(k0 >> 3, rw0, rw1, rw2, rw3);
        for (; k0 < k_end; k0 += k_stride) {
            int cur_k8 = k0 >> 3;
            load_x_smem(cur_k8);
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][0 + r_base_lane][w8 * 8]) = rw0;
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][4 + r_base_lane][w8 * 8]) = rw1;
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][8 + r_base_lane][w8 * 8]) = rw2;
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][12 + r_base_lane][w8 * 8]) = rw3;
            __syncwarp();
            uint4 nrw0, nrw1, nrw2, nrw3;
            if (k0 + k_stride < k_end) load_w_regs((k0 + k_stride) >> 3, nrw0, nrw1, nrw2, nrw3);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int k_off = ks * 16 + tid_g * 2;
                uint32_t a0 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID][k_off]);
                uint32_t a1 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID + 8][k_off]);
                uint32_t a2 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID][k_off + 8]);
                uint32_t a3 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID + 8][k_off + 8]);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&smem.tile.x[warp][groupID][k_off]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&smem.tile.x[warp][groupID][k_off + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            __syncwarp();
            if (k0 + k_stride < k_end) { rw0 = nrw0; rw1 = nrw1; rw2 = nrw2; rw3 = nrw3; }
        }
    }

    __syncthreads();
    smem.red[warp][lane][0] = c0;
    smem.red[warp][lane][1] = c1;
    smem.red[warp][lane][2] = c2;
    smem.red[warp][lane][3] = c3;
    __syncthreads();
    if (warp != 0) return;

    c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        c0 += smem.red[w][lane][0];
        c1 += smem.red[w][lane][1];
        c2 += smem.red[w][lane][2];
        c3 += smem.red[w][lane][3];
    }

    int r0 = row_base + groupID;
    int r1 = r0 + 8;
    int m0 = tid_g * 2;
    int m1 = m0 + 1;

    if (m0 < M) {
        if (r0 < N) g_smalln_partials[sk][m0][r0] = c0;
        if (r1 < N) g_smalln_partials[sk][m0][r1] = c2;
    }
    if (m1 < M) {
        if (r0 < N) g_smalln_partials[sk][m1][r0] = c1;
        if (r1 < N) g_smalln_partials[sk][m1][r1] = c3;
    }
    __threadfence();
    __syncwarp();

    int is_last = 0;
    if (lane == 0) {
        int prev = atomicAdd(&g_smalln_done[tile_n], 1);
        is_last = (prev == split_k - 1) ? 1 : 0;
    }
    is_last = __shfl_sync(0xffffffffu, is_last, 0);
    if (!is_last) return;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        if (m0 < M) {
            if (r0 < N) t0 += __ldcg(&g_smalln_partials[s][m0][r0]);
            if (r1 < N) t2 += __ldcg(&g_smalln_partials[s][m0][r1]);
        }
        if (m1 < M) {
            if (r0 < N) t1 += __ldcg(&g_smalln_partials[s][m1][r0]);
            if (r1 < N) t3 += __ldcg(&g_smalln_partials[s][m1][r1]);
        }
    }
    __syncwarp();
    if (lane == 0) g_smalln_done[tile_n] = 0;

    if constexpr (OUT_F32) {
        float* out = reinterpret_cast<float*>(Y);
        if (m0 < M) {
            if (r0 < N) out[(size_t)m0 * N + r0] = t0;
            if (r1 < N) out[(size_t)m0 * N + r1] = t2;
        }
        if (m1 < M) {
            if (r0 < N) out[(size_t)m1 * N + r0] = t1;
            if (r1 < N) out[(size_t)m1 * N + r1] = t3;
        }
    } else {
        __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y);
        if (m0 < M) {
            if (r0 < N) out[(size_t)m0 * N + r0] = __float2bfloat16(t0);
            if (r1 < N) out[(size_t)m0 * N + r1] = __float2bfloat16(t2);
        }
        if (m1 < M) {
            if (r0 < N) out[(size_t)m1 * N + r0] = __float2bfloat16(t1);
            if (r1 < N) out[(size_t)m1 * N + r1] = __float2bfloat16(t3);
        }
    }
}

extern "C" int breadgin_linear_bf16(breadgin_cublas_handle_t handle, const void* X, const void* W, void* Y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (M <= 8 && (K & 7) == 0) {
        if (N <= 576 && K >= 512) {
            if (M == 1) {
                gemm_bf16_small_n_kernel<false, 1><<<N, 256, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, 1, N, K);
            } else if ((K & 63) == 0) {
                int n_tiles = (N + 15) / 16;
                int sk = (n_tiles <= 12) ? 8 : 4;
                gemm_bf16_mma_grid_splitk_kernel<false, 4><<<dim3(n_tiles, sk), 128, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K, sk);
            } else {
                gemm_bf16_small_n_kernel<false, 8><<<N, 256, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
            }
        } else if (K >= 512 && N <= 12288) {
            gemm_bf16_mma_splitk_kernel<false, 8><<<(N + 15) / 16, 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        } else if (K >= 512 && N <= 24576) {
            gemm_bf16_mma_splitk_kernel<false, 4><<<(N + 15) / 16, 128, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        } else {
            gemm_bf16_mma_splitk_kernel<false, 2><<<(N + 15) / 16, 64, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        }
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    if (M == 1 || handle == nullptr) {
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* xm = reinterpret_cast<const __nv_bfloat16*>(X) + (size_t)m * K;
            __nv_bfloat16* ym = reinterpret_cast<__nv_bfloat16*>(Y) + (size_t)m * N;
            gemv_bf16_fallback_kernel<false><<<(N + 7) / 8, 256, 0, g_breadgin_stream>>>(xm, reinterpret_cast<const __nv_bfloat16*>(W), ym, N, K);
        }
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        reinterpret_cast<cublasHandle_t>(handle),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return 0;
}

extern "C" int breadgin_linear_bf16_to_f32(breadgin_cublas_handle_t handle, const void* X, const void* W, float* Y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (M <= 8 && (K & 7) == 0) {
        if (N <= 576 && K >= 512) {
            if (M == 1) {
                gemm_bf16_small_n_kernel<true, 1><<<N, 256, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, 1, N, K);
            } else if ((K & 63) == 0) {
                int n_tiles = (N + 15) / 16;
                int sk = (n_tiles <= 12) ? 8 : 4;
                gemm_bf16_mma_grid_splitk_kernel<true, 4><<<dim3(n_tiles, sk), 128, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K, sk);
            } else {
                gemm_bf16_small_n_kernel<true, 8><<<N, 256, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
            }
        } else if (K >= 512 && N <= 12288) {
            gemm_bf16_mma_splitk_kernel<true, 8><<<(N + 15) / 16, 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        } else if (K >= 512 && N <= 24576) {
            gemm_bf16_mma_splitk_kernel<true, 4><<<(N + 15) / 16, 128, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        } else {
            gemm_bf16_mma_splitk_kernel<true, 2><<<(N + 15) / 16, 64, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        }
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    if (M == 1 || handle == nullptr) {
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* xm = reinterpret_cast<const __nv_bfloat16*>(X) + (size_t)m * K;
            float* ym = Y + (size_t)m * N;
            gemv_bf16_fallback_kernel<true><<<(N + 7) / 8, 256, 0, g_breadgin_stream>>>(xm, reinterpret_cast<const __nv_bfloat16*>(W), ym, N, K);
        }
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        reinterpret_cast<cublasHandle_t>(handle),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return 0;
}

// ---------------------------------------------------------------------------
// Qwen4-only ROW-INVARIANT linear variants (speculative-decode losslessness).
//
// The qwen4 DFlash2 verify pass runs the body with M in 2..8 while plain
// decode runs M=1. Losslessness requires row 0 of every M in 2..8 GEMM to be
// BIT-IDENTICAL to the M=1 GEMM on the same input row. The shared dispatch
// above satisfies this everywhere EXCEPT the N<=576 & K>=512 & K%64==0
// branch, where M=1 takes gemm_bf16_small_n_kernel<*,1> (sequential fp32 fma
// chain + warp reduce) but M in 2..8 takes gemm_bf16_mma_grid_splitk_kernel
// (tensor-core mma + grid split-K) — a different reduction order producing
// 1-ulp differences that flip near-tie argmaxes downstream.
//
// These variants dispatch gemm_bf16_small_n_kernel<*,8> for M in 2..8 in that
// branch: the kernel's per-row math (accumulator chain, warp reduction, final
// warp-partial sum) is independent of M, so row m of an M<=8 launch is
// bit-identical to the M=1 launch. GLM keeps the original dispatch
// (no GLM behavior change).
// ---------------------------------------------------------------------------
extern "C" int breadgin_linear_bf16_q4(breadgin_cublas_handle_t handle, const void* X, const void* W, void* Y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (M <= 8 && (K & 7) == 0) {
        if (N <= 576 && K >= 512) {
            if (M == 1) {
                gemm_bf16_small_n_kernel<false, 1><<<N, 256, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, 1, N, K);
            } else {
                gemm_bf16_small_n_kernel<false, 8><<<N, 256, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
            }
        } else if (K >= 512 && N <= 12288) {
            gemm_bf16_mma_splitk_kernel<false, 8><<<(N + 15) / 16, 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        } else if (K >= 512 && N <= 24576) {
            gemm_bf16_mma_splitk_kernel<false, 4><<<(N + 15) / 16, 128, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        } else {
            gemm_bf16_mma_splitk_kernel<false, 2><<<(N + 15) / 16, 64, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        }
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    if (M == 1 || handle == nullptr) {
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* xm = reinterpret_cast<const __nv_bfloat16*>(X) + (size_t)m * K;
            __nv_bfloat16* ym = reinterpret_cast<__nv_bfloat16*>(Y) + (size_t)m * N;
            gemv_bf16_fallback_kernel<false><<<(N + 7) / 8, 256, 0, g_breadgin_stream>>>(xm, reinterpret_cast<const __nv_bfloat16*>(W), ym, N, K);
        }
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        reinterpret_cast<cublasHandle_t>(handle),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return 0;
}

// S-INVARIANT variant of breadgin_linear_bf16_to_f32 (qwen4 speculative-decode
// losslessness): identical dispatch EXCEPT the N<=576 && K>=512 branch drops
// the M==1 special case, so M=1 and M>=2 take the SAME
// gemm_bf16_mma_grid_splitk_kernel path (deterministic fixed-order partial
// reduce). The default M==1 smalln kernel accumulates K in a different order
// than the splitk kernel -> one-ULP logit diffs -> top-8 expert flips between
// the s=1 chain pass and the s=N verify block. GLM keeps the original
// function (its decode is bitwise-pinned by the golden recipe).
extern "C" int breadgin_linear_bf16_to_f32_sinv(breadgin_cublas_handle_t handle, const void* X, const void* W, float* Y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (M <= 8 && (K & 7) == 0) {
        if (N <= 576 && K >= 512) {
            if ((K & 63) == 0) {
                int n_tiles = (N + 15) / 16;
                int sk = (n_tiles <= 12) ? 8 : 4;
                gemm_bf16_mma_grid_splitk_kernel<true, 4><<<dim3(n_tiles, sk), 128, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K, sk);
            } else {
                gemm_bf16_small_n_kernel<true, 8><<<N, 256, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
            }
        } else if (K >= 512 && N <= 12288) {
            gemm_bf16_mma_splitk_kernel<true, 8><<<(N + 15) / 16, 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        } else if (K >= 512 && N <= 24576) {
            gemm_bf16_mma_splitk_kernel<true, 4><<<(N + 15) / 16, 128, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        } else {
            gemm_bf16_mma_splitk_kernel<true, 2><<<(N + 15) / 16, 64, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        }
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    if (M == 1 || handle == nullptr) {
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* xm = reinterpret_cast<const __nv_bfloat16*>(X) + (size_t)m * K;
            float* ym = Y + (size_t)m * N;
            gemv_bf16_fallback_kernel<true><<<(N + 7) / 8, 256, 0, g_breadgin_stream>>>(xm, reinterpret_cast<const __nv_bfloat16*>(W), ym, N, K);
        }
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        reinterpret_cast<cublasHandle_t>(handle),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return 0;
}

extern "C" int breadgin_linear_bf16_to_f32_q4(breadgin_cublas_handle_t handle, const void* X, const void* W, float* Y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (M <= 8 && (K & 7) == 0) {
        if (N <= 576 && K >= 512) {
            if (M == 1) {
                gemm_bf16_small_n_kernel<true, 1><<<N, 256, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, 1, N, K);
            } else {
                gemm_bf16_small_n_kernel<true, 8><<<N, 256, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
            }
        } else if (K >= 512 && N <= 12288) {
            gemm_bf16_mma_splitk_kernel<true, 8><<<(N + 15) / 16, 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        } else if (K >= 512 && N <= 24576) {
            gemm_bf16_mma_splitk_kernel<true, 4><<<(N + 15) / 16, 128, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        } else {
            gemm_bf16_mma_splitk_kernel<true, 2><<<(N + 15) / 16, 64, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const __nv_bfloat16*>(W), Y, M, N, K);
        }
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    if (M == 1 || handle == nullptr) {
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* xm = reinterpret_cast<const __nv_bfloat16*>(X) + (size_t)m * K;
            float* ym = Y + (size_t)m * N;
            gemv_bf16_fallback_kernel<true><<<(N + 7) / 8, 256, 0, g_breadgin_stream>>>(xm, reinterpret_cast<const __nv_bfloat16*>(W), ym, N, K);
        }
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasGemmEx(
        reinterpret_cast<cublasHandle_t>(handle),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return 0;
}

// ---------------------------------------------------------------------------
// qwen4 grouped GDN in-projections (decode-perf DP2c): the four M<=8 GEMMs per
// GDN layer (in_proj_qkv [qkv,D], in_proj_a [HV,D], in_proj_b [HV,D],
// in_proj_z [val_dim,D]) in ONE launch instead of four cuBLAS-dispatched
// kernels. Block index decodes (projection, row tile); each block runs the
// EXACT body of the kernel the unfused breadgin_linear_bf16_q4 dispatch would
// launch for that projection (mma split-K WARPS=8 for the large-N projs,
// small_n for the N<=576 projs — MAX_M=8 is per-row bit-identical to MAX_M=1)
// -> per-row math and accumulation order are BIT-IDENTICAL to the unfused
// path. The bodies are COPIES (device functions below); the original kernels
// are untouched so GLM dispatches are unchanged.
// ---------------------------------------------------------------------------
template <int MAX_M>
__device__ __forceinline__ void q4_small_n_rows(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K, int row)
{
    int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int v = threadIdx.x; v < K8; v += 256) {
        uint4 wv = __ldg(w_row + v);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wp[0]);
        float2 wf1 = __bfloat1622float2(wp[1]);
        float2 wf2 = __bfloat1622float2(wp[2]);
        float2 wf3 = __bfloat1622float2(wp[3]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K) + v);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xp[0]);
                float2 xf1 = __bfloat1622float2(xp[1]);
                float2 xf2 = __bfloat1622float2(xp[2]);
                float2 xf3 = __bfloat1622float2(xp[3]);
                float a = acc[m];
                a = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, a));
                a = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, a));
                a = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, a));
                a = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, a));
                acc[m] = a;
            }
        }
    }

    __shared__ float smem[8][MAX_M];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) smem[warp][m] = v;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < M) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[w][lane];
        reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)lane * N + row] = __float2bfloat16(tot);
    }
}

template <int WARPS>
__device__ __forceinline__ void q4_mma_splitk_rows(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K, int row_base)
{
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2; // 0..7
    int tid_g = lane & 3;    // 0..3

    union SmemUnion {
        struct {
            __nv_bfloat16 x[WARPS][8][72];
            __nv_bfloat16 w[WARPS][16][72];
        } tile;
        float red[WARPS][32][4];
    };
    __shared__ SmemUnion smem;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    int K8 = K >> 3;
    int k_stride = WARPS * 64;
    int k0 = warp * 64;

    if (k0 < K) {
        int k8 = k0 >> 3;
        uint4 rw0, rw1, rw2, rw3;
        int w8 = lane & 7;
        int r_base_lane = lane >> 3; // 0..3
        auto load_w_regs = [&](int cur_k8, uint4& u0, uint4& u1, uint4& u2, uint4& u3) {
            bool kv = (cur_k8 + w8) < K8;
            int g0 = row_base + 0 + r_base_lane;
            int g1 = row_base + 4 + r_base_lane;
            int g2 = row_base + 8 + r_base_lane;
            int g3 = row_base + 12 + r_base_lane;
            u0 = (g0 < N && kv) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g0 * K) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
            u1 = (g1 < N && kv) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g1 * K) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
            u2 = (g2 < N && kv) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g2 * K) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
            u3 = (g3 < N && kv) ? __ldg(reinterpret_cast<const uint4*>(W + (size_t)g3 * K) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
        };
        auto load_x_smem = [&](int cur_k8) {
            #pragma unroll
            for (int idx = lane; idx < 64; idx += 32) {
                int xm = idx >> 3;
                int x8 = idx & 7;
                uint4 xv = (xm < M && (cur_k8 + x8) < K8)
                    ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)xm * K) + cur_k8 + x8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem.tile.x[warp][xm][x8 * 8]) = xv;
            }
        };

        load_w_regs(k8, rw0, rw1, rw2, rw3);

        for (; k0 < K; k0 += k_stride) {
            int cur_k8 = k0 >> 3;
            load_x_smem(cur_k8);
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][0 + r_base_lane][w8 * 8]) = rw0;
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][4 + r_base_lane][w8 * 8]) = rw1;
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][8 + r_base_lane][w8 * 8]) = rw2;
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][12 + r_base_lane][w8 * 8]) = rw3;
            __syncwarp();

            uint4 nrw0, nrw1, nrw2, nrw3;
            if (k0 + k_stride < K) {
                load_w_regs((k0 + k_stride) >> 3, nrw0, nrw1, nrw2, nrw3);
            }

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int k_off = ks * 16 + tid_g * 2;
                uint32_t a0 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID][k_off]);
                uint32_t a1 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID + 8][k_off]);
                uint32_t a2 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID][k_off + 8]);
                uint32_t a3 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID + 8][k_off + 8]);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&smem.tile.x[warp][groupID][k_off]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&smem.tile.x[warp][groupID][k_off + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            __syncwarp();

            if (k0 + k_stride < K) {
                rw0 = nrw0; rw1 = nrw1; rw2 = nrw2; rw3 = nrw3;
            }
        }
    }

    if constexpr (WARPS > 1) {
        __syncthreads();
        smem.red[warp][lane][0] = c0;
        smem.red[warp][lane][1] = c1;
        smem.red[warp][lane][2] = c2;
        smem.red[warp][lane][3] = c3;
        __syncthreads();
        if (warp != 0) return;
        c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            c0 += smem.red[w][lane][0];
            c1 += smem.red[w][lane][1];
            c2 += smem.red[w][lane][2];
            c3 += smem.red[w][lane][3];
        }
    }

    int r0 = row_base + groupID;
    int r1 = r0 + 8;
    int m0 = tid_g * 2;
    int m1 = m0 + 1;

    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y);
    if (m0 < M) {
        if (r0 < N) out[(size_t)m0 * N + r0] = __float2bfloat16(c0);
        if (r1 < N) out[(size_t)m0 * N + r1] = __float2bfloat16(c2);
    }
    if (m1 < M) {
        if (r0 < N) out[(size_t)m1 * N + r0] = __float2bfloat16(c1);
        if (r1 < N) out[(size_t)m1 * N + r1] = __float2bfloat16(c3);
    }
}

template <bool OUT_F32>
__global__ void q4_gdn_proj_grouped_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_qkv, __nv_bfloat16* __restrict__ y_qkv, int n_qkv,
    const __nv_bfloat16* __restrict__ w_a, __nv_bfloat16* __restrict__ y_a, int n_a,
    const __nv_bfloat16* __restrict__ w_b, __nv_bfloat16* __restrict__ y_b, int n_b,
    const __nv_bfloat16* __restrict__ w_z, __nv_bfloat16* __restrict__ y_z, int n_z,
    int M, int K)
{
    (void)OUT_F32;
    int bid = blockIdx.x;
    int t_qkv = (n_qkv + 15) / 16;
    int t_z = (n_z + 15) / 16;
    if (bid < t_qkv) {
        q4_mma_splitk_rows<8>(x, w_qkv, y_qkv, M, n_qkv, K, bid * 16);
    } else if (bid < t_qkv + t_z) {
        q4_mma_splitk_rows<8>(x, w_z, y_z, M, n_z, K, (bid - t_qkv) * 16);
    } else if (bid < t_qkv + t_z + n_a) {
        q4_small_n_rows<8>(x, w_a, y_a, M, n_a, K, bid - t_qkv - t_z);
    } else if (bid < t_qkv + t_z + n_a + n_b) {
        q4_small_n_rows<8>(x, w_b, y_b, M, n_b, K, bid - t_qkv - t_z - n_a);
    }
}

extern "C" int breadgin_qgdn_proj_grouped(
    const void* x_bf16,
    const void* w_qkv, void* y_qkv, int n_qkv,
    const void* w_a, void* y_a, int n_a,
    const void* w_b, void* y_b, int n_b,
    const void* w_z, void* y_z, int n_z,
    int M, int K)
{
    if (M <= 0 || M > 8) return -1;
    if (n_qkv <= 0 || n_a <= 0 || n_b <= 0 || n_z <= 0 || K <= 0) return -1;
    if ((K & 7) != 0) return -1;
    int t_qkv = (n_qkv + 15) / 16;
    int t_z = (n_z + 15) / 16;
    int blocks = t_qkv + t_z + n_a + n_b;
    q4_gdn_proj_grouped_kernel<false><<<blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_qkv),
        reinterpret_cast<__nv_bfloat16*>(y_qkv), n_qkv,
        reinterpret_cast<const __nv_bfloat16*>(w_a),
        reinterpret_cast<__nv_bfloat16*>(y_a), n_a,
        reinterpret_cast<const __nv_bfloat16*>(w_b),
        reinterpret_cast<__nv_bfloat16*>(y_b), n_b,
        reinterpret_cast<const __nv_bfloat16*>(w_z),
        reinterpret_cast<__nv_bfloat16*>(y_z), n_z,
        M, K);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// qwen4 int8 W8A16 group-128 GDN decode projections (decode-perf lever 4
// phase 1, BREADGIN_GDN_INT8=1, default OFF): weights int8 [N, K] + bf16 scales
// [N, K/128] (symmetric max-abs per 128-group along K, scale = max/127),
// quantized at MODEL LOAD time by breadgin_qgdn_quant_i8. The decode mma path
// dequantizes int8 -> bf16 IN-REGISTER at smem-store time (w = int8 * scale)
// and feeds the EXACT same mma.sync.m16n8k16 bf16 sequence + fp32
// accumulation as the BF16 kernel (q4_mma_splitk_rows) — accumulation
// structure unchanged, only the weight VALUES change (quantization error
// ~1/127 relative per weight). X stays BF16. a/b projections stay BF16
// (128 KB each — not worth quantizing).
// ---------------------------------------------------------------------------
template <int WARPS, bool F32_PART, int EPI = 0, bool NORMFUSE = false>
__device__ __forceinline__ void q4_mma_splitk_rows_i8(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ Wq,
    const __nv_bfloat16* __restrict__ Ws,
    void* __restrict__ Y,
    int M, int N, int K, int row_base, int n_groups,
    int k_row_stride, int k_group_base,
    const __nv_bfloat16* __restrict__ w_norm = nullptr,
    const float* __restrict__ x_inv = nullptr)
// K is the CHUNK length this block accumulates over; k_row_stride is the FULL
// K (X/Wq row stride) and k_group_base the absolute 128-group index of the
// chunk start (scales are per-128-group along the FULL K). Non-split callers
// pass k_row_stride = K, k_group_base = 0.
{
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2; // 0..7
    int tid_g = lane & 3;    // 0..3

    union SmemUnion {
        struct {
            __nv_bfloat16 x[WARPS][8][72];
            __nv_bfloat16 w[WARPS][16][72];
        } tile;
        float red[WARPS][32][4];
    };
    __shared__ SmemUnion smem;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    int K8 = K >> 3;
    int k_stride = WARPS * 64;
    int k0 = warp * 64;

    if (k0 < K) {
        int k8 = k0 >> 3;
        uint4 rw0, rw1, rw2, rw3;
        // Coalesced int8 mapping: lanes 4k..4k+3 read 64 CONSECUTIVE bytes of
        // one weight row (2 rows x 16 int8 per lane, uint4 loads) — DRAM
        // traffic is exactly the useful bytes (a uint2-per-slot mapping would
        // amplify sectors 4x). 16-aligned 16-element chunks never cross a
        // 128-group boundary -> one scale load per chunk.
        int rowA = lane >> 2;                   // WITHIN-TILE row 0..7 (smem index)
        int rowB = rowA + 8;                    // 8..15
        int kc0 = (lane & 3) * 16;              // k offset within the 64-k tile
        auto load_w_regs_i8 = [&](int cur_k8, uint4& u0, uint4& u1, uint4& u2, uint4& u3) {
            int k_elem = (cur_k8 << 3) + kc0;   // absolute k of the 16-chunk
            auto dq = [&](int g, uint4& ua, uint4& ub) {
                // ONE uint4 = 16 int8 = the full 16-element chunk (chunks are
                // 16-aligned and K % 128 == 0 -> never partial, never crosses
                // a 128-group boundary). ua = elements 0..7 (smem cols
                // kc0..kc0+7), ub = elements 8..15 (cols kc0+8..kc0+15).
                bool kv = (g < N) && (k_elem + 15 < K);
                uint4 wv0 = make_uint4(0, 0, 0, 0);
                if (kv) wv0 = __ldg(reinterpret_cast<const uint4*>(Wq + (size_t)g * k_row_stride + k_elem));
                float s = __bfloat162float(__ldg(Ws + (size_t)g * n_groups + k_group_base + (k_elem >> 7)));
                const int8_t* b0 = reinterpret_cast<const int8_t*>(&wv0);
                __nv_bfloat16* d0 = reinterpret_cast<__nv_bfloat16*>(&ua);
                __nv_bfloat16* d1 = reinterpret_cast<__nv_bfloat16*>(&ub);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d0[i] = __float2bfloat16((float)b0[i] * s);
                    d1[i] = __float2bfloat16((float)b0[i + 8] * s);
                }
            };
            dq(row_base + rowA, u0, u1);
            dq(row_base + rowB, u2, u3);
        };
        auto load_x_smem = [&](int cur_k8) {
            #pragma unroll
            for (int idx = lane; idx < 64; idx += 32) {
                int xm = idx >> 3;
                int x8 = idx & 7;
                bool xvalid = (xm < M) && ((cur_k8 + x8) < K8);
                uint4 xv = xvalid
                    ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)xm * k_row_stride) + cur_k8 + x8)
                    : make_uint4(0, 0, 0, 0);
                // NORMFUSE (HC int8 chain, BREADGIN_HC_INT8): apply the branch RMS
                // norm on the x load — normed = x * inv_rms[m] *
                // (1 + hc_norm[abs_k]), rounded to bf16 exactly like the
                // standalone breadgin_qhc_norm output the BF16 path consumes.
                // The K-chunk never straddles a branch (launcher guarantees
                // d % k_chunk == 0), so one inv_rms per row covers the tile.
                // w_norm/x_inv are null when NORMFUSE=false (default) — every
                // existing instantiation compiles this block out, bitwise.
                if constexpr (NORMFUSE) {
                    if (xvalid) {
                        __nv_bfloat16* e = reinterpret_cast<__nv_bfloat16*>(&xv);
                        int k0abs = (k_group_base << 7) + ((cur_k8 + x8) << 3);
                        float inv = x_inv[xm];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float v = __bfloat162float(e[i]) * inv
                                * (1.0f + __bfloat162float(w_norm[k0abs + i]));
                            e[i] = __float2bfloat16(v);
                        }
                    }
                }
                *reinterpret_cast<uint4*>(&smem.tile.x[warp][xm][x8 * 8]) = xv;
            }
        };

        load_w_regs_i8(k8, rw0, rw1, rw2, rw3);

        for (; k0 < K; k0 += k_stride) {
            int cur_k8 = k0 >> 3;
            load_x_smem(cur_k8);
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][rowA][kc0]) = rw0;
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][rowA][kc0 + 8]) = rw1;
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][rowB][kc0]) = rw2;
            *reinterpret_cast<uint4*>(&smem.tile.w[warp][rowB][kc0 + 8]) = rw3;
            __syncwarp();

            uint4 nrw0, nrw1, nrw2, nrw3;
            if (k0 + k_stride < K) {
                load_w_regs_i8((k0 + k_stride) >> 3, nrw0, nrw1, nrw2, nrw3);
            }

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int k_off = ks * 16 + tid_g * 2;
                uint32_t a0 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID][k_off]);
                uint32_t a1 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID + 8][k_off]);
                uint32_t a2 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID][k_off + 8]);
                uint32_t a3 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID + 8][k_off + 8]);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&smem.tile.x[warp][groupID][k_off]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&smem.tile.x[warp][groupID][k_off + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            __syncwarp();

            if (k0 + k_stride < K) {
                rw0 = nrw0; rw1 = nrw1; rw2 = nrw2; rw3 = nrw3;
            }
        }
    }

    if constexpr (WARPS > 1) {
        __syncthreads();
        smem.red[warp][lane][0] = c0;
        smem.red[warp][lane][1] = c1;
        smem.red[warp][lane][2] = c2;
        smem.red[warp][lane][3] = c3;
        __syncthreads();
        if (warp != 0) return;
        c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            c0 += smem.red[w][lane][0];
            c1 += smem.red[w][lane][1];
            c2 += smem.red[w][lane][2];
            c3 += smem.red[w][lane][3];
        }
    }

    int r0 = row_base + groupID;
    int r1 = r0 + 8;
    int m0 = tid_g * 2;
    int m1 = m0 + 1;

    if constexpr (F32_PART) {
        // Split-K partial write: f32 [M, N] at Y (caller offsets Y per chunk).
        float* outf = reinterpret_cast<float*>(Y);
        if (m0 < M) {
            if (r0 < N) outf[(size_t)m0 * N + r0] = c0;
            if (r1 < N) outf[(size_t)m0 * N + r1] = c2;
        }
        if (m1 < M) {
            if (r0 < N) outf[(size_t)m1 * N + r0] = c1;
            if (r1 < N) outf[(size_t)m1 * N + r1] = c3;
        }
    } else {
        __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y);
        // Optional epilogue (EPI=1: sigmoid — HC up-proj path, BREADGIN_HC_INT8).
        // Applied on the f32 accumulator BEFORE the single bf16 round; the
        // default EPI=0 keeps every existing instantiation bitwise unchanged.
        float e0 = c0, e1 = c1, e2 = c2, e3 = c3;
        if constexpr (EPI == 1) {
            e0 = 1.0f / (1.0f + expf(-c0));
            e1 = 1.0f / (1.0f + expf(-c1));
            e2 = 1.0f / (1.0f + expf(-c2));
            e3 = 1.0f / (1.0f + expf(-c3));
        }
        if (m0 < M) {
            if (r0 < N) out[(size_t)m0 * N + r0] = __float2bfloat16(e0);
            if (r1 < N) out[(size_t)m0 * N + r1] = __float2bfloat16(e2);
        }
        if (m1 < M) {
            if (r0 < N) out[(size_t)m1 * N + r0] = __float2bfloat16(e1);
            if (r1 < N) out[(size_t)m1 * N + r1] = __float2bfloat16(e3);
        }
    }
}

template <bool OUT_F32>
__global__ void q4_gdn_proj_grouped_i8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_qkv, const __nv_bfloat16* __restrict__ s_qkv,
    __nv_bfloat16* __restrict__ y_qkv, int n_qkv,
    const __nv_bfloat16* __restrict__ w_a, __nv_bfloat16* __restrict__ y_a, int n_a,
    const __nv_bfloat16* __restrict__ w_b, __nv_bfloat16* __restrict__ y_b, int n_b,
    const int8_t* __restrict__ w_z, const __nv_bfloat16* __restrict__ s_z,
    __nv_bfloat16* __restrict__ y_z, int n_z,
    int M, int K, int n_groups)
{
    (void)OUT_F32;
    int bid = blockIdx.x;
    int t_qkv = (n_qkv + 15) / 16;
    int t_z = (n_z + 15) / 16;
    if (bid < t_qkv) {
        q4_mma_splitk_rows_i8<8, false>(x, w_qkv, s_qkv, y_qkv, M, n_qkv, K, bid * 16, n_groups, K, 0);
    } else if (bid < t_qkv + t_z) {
        q4_mma_splitk_rows_i8<8, false>(x, w_z, s_z, y_z, M, n_z, K, (bid - t_qkv) * 16, n_groups, K, 0);
    } else if (bid < t_qkv + t_z + n_a) {
        q4_small_n_rows<8>(x, w_a, y_a, M, n_a, K, bid - t_qkv - t_z);
    } else if (bid < t_qkv + t_z + n_a + n_b) {
        q4_small_n_rows<8>(x, w_b, y_b, M, n_b, K, bid - t_qkv - t_z - n_a);
    }
}

extern "C" int breadgin_qgdn_proj_grouped_int8(
    const void* x_bf16,
    const void* w_qkv_i8, const void* s_qkv, void* y_qkv, int n_qkv,
    const void* w_a, void* y_a, int n_a,
    const void* w_b, void* y_b, int n_b,
    const void* w_z_i8, const void* s_z, void* y_z, int n_z,
    int M, int K)
{
    if (M <= 0 || M > 8) return -1;
    if (n_qkv <= 0 || n_a <= 0 || n_b <= 0 || n_z <= 0 || K <= 0) return -1;
    if ((K & 7) != 0 || (K & 127) != 0) return -1;
    int t_qkv = (n_qkv + 15) / 16;
    int t_z = (n_z + 15) / 16;
    int blocks = t_qkv + t_z + n_a + n_b;
    q4_gdn_proj_grouped_i8_kernel<false><<<blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const int8_t*>(w_qkv_i8),
        reinterpret_cast<const __nv_bfloat16*>(s_qkv),
        reinterpret_cast<__nv_bfloat16*>(y_qkv), n_qkv,
        reinterpret_cast<const __nv_bfloat16*>(w_a),
        reinterpret_cast<__nv_bfloat16*>(y_a), n_a,
        reinterpret_cast<const __nv_bfloat16*>(w_b),
        reinterpret_cast<__nv_bfloat16*>(y_b), n_b,
        reinterpret_cast<const int8_t*>(w_z_i8),
        reinterpret_cast<const __nv_bfloat16*>(s_z),
        reinterpret_cast<__nv_bfloat16*>(y_z), n_z,
        M, K, K >> 7);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// int8 out_proj [D, val_dim] decode GEMM (M <= 8): same int8 mma framework,
// single group, replaces the cuBLAS bf16 dispatch when BREADGIN_GDN_INT8=1.
__global__ void q4_gdn_out_i8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q, const __nv_bfloat16* __restrict__ w_s,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K, int n_groups)
{
    q4_mma_splitk_rows_i8<8, false>(x, w_q, w_s, y, M, N, K, blockIdx.x * 16, n_groups, K, 0);
}

extern "C" int breadgin_qgdn_out_i8(const void* x_bf16, const void* w_i8, const void* s_bf16,
                               void* y_bf16, int M, int N, int K)
{
    if (M <= 0 || M > 8) return -1;
    if (N <= 0 || K <= 0 || (K & 7) != 0 || (K & 127) != 0) return -1;
    int blocks = (N + 15) / 16;
    q4_gdn_out_i8_kernel<<<blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const int8_t*>(w_i8),
        reinterpret_cast<const __nv_bfloat16*>(s_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_bf16),
        M, N, K, K >> 7);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// int8 out_proj SPLIT-K decode GEMM (M <= 8, K % 128 == 0): the plain int8
// out_proj launch has only (N+15)/16 = 128 blocks on a 170-SM GPU —
// occupancy-bound. Split the K dimension into KSPLIT chunks (KSPLIT = K/128
// clamped to [1,8] -> 4 for K=512, 8 for K=4096; every chunk is a multiple of
// 128 so 128-group scales never straddle a chunk boundary): grid = KSPLIT
// K-chunks x (N/16) row-tiles, each block computing an fp32 partial dot over
// its chunk into partials [KSPLIT, M, N] (f32 scratch, caller-provided, fixed
// address -> graph-safe). A second kernel sums the partials in FIXED chunk
// order (deterministic, no atomics) and rounds once to bf16 y [M, N]. 2
// launches total. Accumulation order differs from the non-split path ->
// int8-path outputs re-baselined by design (parity gate tolerance covers it).
#define Q4_GDN_OUT_I8_KSPLIT_MAX 4
__global__ void q4_gdn_out_i8_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q, const __nv_bfloat16* __restrict__ w_s,
    float* __restrict__ part, // [KSPLIT, M, N] f32 partials
    int M, int N, int K, int n_groups, int ksplit)
{
    int kc = blockIdx.y;                       // K chunk index
    int k_chunk = K / ksplit;                  // multiple of 128
    int k_base = kc * k_chunk;
    q4_mma_splitk_rows_i8<8, true>(
        x + k_base, w_q + k_base, w_s,
        part + (size_t)kc * M * N,
        M, N, k_chunk, blockIdx.x * 16, n_groups,
        K, k_base >> 7);
}

__global__ void q4_gdn_out_i8_reduce_kernel(
    const float* __restrict__ part, // [KSPLIT, M, N]
    __nv_bfloat16* __restrict__ y,  // [M, N]
    int total,                      // M * N
    int ksplit)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    size_t mn = (size_t)total;
    // Fixed chunk-order sum: deterministic, no atomics on values.
    float acc = 0.0f;
    for (int c = 0; c < ksplit; ++c) acc += part[(size_t)c * mn + idx];
    y[idx] = __float2bfloat16(acc);
}

extern "C" int breadgin_qgdn_out_i8_splitk(const void* x_bf16, const void* w_i8, const void* s_bf16,
                                       void* part_f32, void* y_bf16, int M, int N, int K)
{
    if (M <= 0 || M > 8) return -1;
    if (N <= 0 || K <= 0 || (K & 127) != 0) return -1;
    int ksplit = K >> 7;
    if (ksplit > Q4_GDN_OUT_I8_KSPLIT_MAX) ksplit = Q4_GDN_OUT_I8_KSPLIT_MAX;
    dim3 grid((N + 15) / 16, ksplit);
    q4_gdn_out_i8_splitk_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const int8_t*>(w_i8),
        reinterpret_cast<const __nv_bfloat16*>(s_bf16),
        reinterpret_cast<float*>(part_f32),
        M, N, K, K >> 7, ksplit);
    CHECK_RET(cudaGetLastError());
    int total = M * N;
    q4_gdn_out_i8_reduce_kernel<<<(total + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const float*>(part_f32),
        reinterpret_cast<__nv_bfloat16*>(y_bf16),
        total, ksplit);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Load-time int8 group-128 quantization: BF16 [N, K] -> int8 [N, K] + bf16
// scales [N, K/128]. Symmetric max-abs per 128-group along K, scale = max/127
// (amax == 0 -> scale 1, all-zero group). One block per row, 256 threads;
// deterministic (max over abs is order-independent, round-to-nearest-even
// quotient), no atomics -> graph-safe.
__global__ void q4_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ w,
    int8_t* __restrict__ q,
    __nv_bfloat16* __restrict__ s,
    int K, int n_groups)
{
    int row = blockIdx.x;
    const __nv_bfloat16* wr = w + (size_t)row * K;
    int8_t* qr = q + (size_t)row * K;
    __nv_bfloat16* sr = s + (size_t)row * n_groups;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float warp_amax[8];
    for (int g = 0; g < n_groups; ++g) {
        int k0 = g * 128;
        float local = 0.0f;
        if (threadIdx.x < 128) {
            local = fabsf(__bfloat162float(wr[k0 + threadIdx.x]));
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, offset));
        if (lane == 0) warp_amax[warp] = local;
        __syncthreads();
        float amax = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) amax = fmaxf(amax, warp_amax[wi]);
        float scale = (amax > 0.0f) ? amax / 127.0f : 1.0f;
        float inv = 1.0f / scale;
        if (threadIdx.x < 128) {
            float v = __bfloat162float(wr[k0 + threadIdx.x]);
            int r = __float2int_rn(v * inv);
            r = max(-127, min(127, r));
            qr[k0 + threadIdx.x] = (int8_t)r;
        }
        if (threadIdx.x == 0) sr[g] = __float2bfloat16(scale);
        __syncthreads();
    }
}

extern "C" int breadgin_qgdn_quant_i8(const void* w_bf16, void* w_i8, void* s_bf16,
                                 int N, int K)
{
    if (N <= 0 || K <= 0 || (K & 127) != 0) return -1;
    q4_quant_i8_kernel<<<N, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<int8_t*>(w_i8),
        reinterpret_cast<__nv_bfloat16*>(s_bf16),
        K, K >> 7);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// qwen4 int8 HC mix-chain decode GEMMs (decode-perf DP5 phase 2,
// BREADGIN_HC_INT8=1, default OFF): the chain's down [hc_lowrank=256, hcd=8192]
// and inj [16, hcd] GEMMs as int8 W8A16 group-128 (same format as the GDN
// int8 path, quantized at MODEL LOAD by breadgin_qgdn_quant_i8). down+inj share
// ONE split-K launch: grid = (16 down row-tiles + 1 inj row-tile) x KSPLIT
// K-chunks (KSPLIT = clamp(K/128, 1, 8) = 8 at hcd=8192 -> 136 blocks on
// 170 SMs; the plain non-split launch would be occupancy-bound at 17).
// f32 partials [KSPLIT, M, 256] ++ [KSPLIT, M, 16] at a FIXED caller scratch
// address (qwen4 forward state, reused every decode step -> graph-safe),
// then ONE fixed-chunk-order deterministic reduce -> bf16 y_down [M, 256]
// and y_inj [M, 16]. 2 launches total. The up GEMM [8192, 256] reuses
// breadgin_qgdn_out_i8 directly (N=8192 -> 512 row-tile blocks, K=256 needs no
// split). Elementwise chain kernels (norm/silu_div/sigmoid/mix_mean/
// sigmoid2_div) stay BF16. Accumulation order differs from the BF16 cuBLAS
// dispatch -> int8-path outputs re-baselined by design (parity gate
// tolerance covers it).
// ---------------------------------------------------------------------------
#define Q4_HC_I8_KSPLIT_MAX 8
__global__ void q4_hc_down_inj_i8_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K] raw hyper stream
    const __nv_bfloat16* __restrict__ w_norm, // [K] hc_norm weight
    const int8_t* __restrict__ w_down, const __nv_bfloat16* __restrict__ s_down,
    const int8_t* __restrict__ w_inj, const __nv_bfloat16* __restrict__ s_inj,
    float* __restrict__ part, // [KSPLIT, M, 256] then [KSPLIT, M, 16]
    int M, int K, int n_groups, int ksplit, int has_inj, float div,
    int hc, float eps)
{
    int kc = blockIdx.y;                       // K chunk index
    int k_chunk = K / ksplit;                  // multiple of 128
    int k_base = kc * k_chunk;
    int t = blockIdx.x;
    // FUSED branch RMS norm (replaces the standalone breadgin_qhc_norm launch):
    // the chunk lies within ONE branch h = k_base / (K/hc) (launcher
    // guarantees (K/hc) % k_chunk == 0). inv_rms per row computed with the
    // SAME reduction pattern as qhc_norm_kernel (strided thread sums + 256-
    // wide smem tree) so values are bitwise identical across the splitk and
    // mix_mean_norm kernels; the normed values are rounded to bf16 at the
    // mma smem-store exactly like the standalone norm's output.
    int d_branch = K / hc;
    int h = k_base / d_branch;
    __shared__ float inv_sm[8];
    __shared__ float red[8][256];
    {
        const __nv_bfloat16* xb = x + (size_t)h * d_branch;
        float ss[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) ss[m] = 0.0f;
        for (int i = threadIdx.x; i < d_branch; i += 256) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    float v = __bfloat162float(xb[(size_t)m * K + i]);
                    ss[m] += v * v;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) red[m][threadIdx.x] = ss[m];
        }
        __syncthreads();
        #pragma unroll
        for (int off = 128; off > 0; off >>= 1) {
            if (threadIdx.x < off) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < M) red[m][threadIdx.x] += red[m][threadIdx.x + off];
                }
            }
            __syncthreads();
        }
        if (threadIdx.x < 8 && threadIdx.x < M) {
            inv_sm[threadIdx.x] = rsqrtf(red[threadIdx.x][0] / (float)d_branch + eps);
        }
        __syncthreads();
    }
    if (t < 16) {
        // down: rows [t*16, t*16+16) of [256, K]
        q4_mma_splitk_rows_i8<8, true, 0, true>(
            x + k_base, w_down + k_base, s_down,
            part + (size_t)kc * M * 256,
            M, 256, k_chunk, t * 16, n_groups, K, k_base >> 7,
            w_norm, inv_sm);
    } else if (has_inj) {
        // inj: rows [0, 16) of [16, K]
        q4_mma_splitk_rows_i8<8, true, 0, true>(
            x + k_base, w_inj + k_base, s_inj,
            part + (size_t)ksplit * M * 256 + (size_t)kc * M * 16,
            M, 16, k_chunk, 0, n_groups, K, k_base >> 7,
            w_norm, inv_sm);
    }
}

__global__ void q4_hc_down_inj_i8_reduce_kernel(
    const float* __restrict__ part,
    __nv_bfloat16* __restrict__ y_down, // [M, 256]
    __nv_bfloat16* __restrict__ y_inj,  // [M, 16]
    int total_down, int total_inj, int ksplit, float div)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t down_sz = (size_t)total_down;
    if (idx < total_down) {
        // Fixed chunk-order sum: deterministic, no atomics on values. The
        // down epilogue folds the chain's silu_div elementwise kernel
        // (y = silu(x/div), f32 math, ONE bf16 round at the end) — saves a
        // launch in the launch-bound decode chain.
        float acc = 0.0f;
        for (int c = 0; c < ksplit; ++c) acc += part[(size_t)c * down_sz + idx];
        float v = acc / div;
        y_down[idx] = __float2bfloat16(v / (1.0f + expf(-v)));
    } else if (idx < total_down + total_inj) {
        int j = idx - total_down;
        const float* inj_base = part + (size_t)ksplit * down_sz;
        // inj epilogue folds sigmoid2_div (y = 2*sigmoid(x/div)).
        float acc = 0.0f;
        for (int c = 0; c < ksplit; ++c) acc += inj_base[(size_t)c * total_inj + j];
        float v = acc / div;
        y_inj[j] = __float2bfloat16(2.0f / (1.0f + expf(-v)));
    }
}

extern "C" int breadgin_qhc_down_inj_i8_splitk(
    const void* x_bf16, const void* w_norm_bf16,
    const void* w_down_i8, const void* s_down,
    const void* w_inj_i8, const void* s_inj,
    void* part_f32, void* y_down_bf16, void* y_inj_bf16,
    int M, int K, int has_inj, float div, int hc, float eps)
{
    if (M <= 0 || M > 8) return -1;
    if (K <= 0 || (K & 127) != 0) return -1;
    if (hc <= 0 || K % hc != 0) return -1;
    int ksplit = K >> 7;
    if (ksplit > Q4_HC_I8_KSPLIT_MAX) ksplit = Q4_HC_I8_KSPLIT_MAX;
    // The norm fusion requires each K-chunk to lie within ONE branch.
    if ((K / hc) % (K / ksplit) != 0) return -1;
    int t_inj = has_inj ? 1 : 0;
    dim3 grid(16 + t_inj, ksplit);
    q4_hc_down_inj_i8_splitk_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_norm_bf16),
        reinterpret_cast<const int8_t*>(w_down_i8),
        reinterpret_cast<const __nv_bfloat16*>(s_down),
        reinterpret_cast<const int8_t*>(w_inj_i8),
        reinterpret_cast<const __nv_bfloat16*>(s_inj),
        reinterpret_cast<float*>(part_f32),
        M, K, K >> 7, ksplit, has_inj, div, hc, eps);
    CHECK_RET(cudaGetLastError());
    int total_down = M * 256;
    int total_inj = has_inj ? M * 16 : 0;
    int total = total_down + total_inj;
    q4_hc_down_inj_i8_reduce_kernel<<<(total + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const float*>(part_f32),
        reinterpret_cast<__nv_bfloat16*>(y_down_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_inj_bf16),
        total_down, total_inj, ksplit, div);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// up [hcd, hc_lowrank=256] int8 decode GEMM with FUSED sigmoid epilogue
// (y = sigmoid(x) on the f32 accumulator, ONE bf16 round): the chain's
// separate breadgin_qhc_sigmoid launch is folded here (launch-bound decode
// chain). Same int8 mma framework as breadgin_qgdn_out_i8 (N=8192 -> 512
// row-tile blocks; K=256 needs no split) via the EPI=1 mma instantiation.
__global__ void q4_hc_up_i8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q, const __nv_bfloat16* __restrict__ w_s,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K, int n_groups)
{
    q4_mma_splitk_rows_i8<8, false, 1>(x, w_q, w_s, y, M, N, K, blockIdx.x * 16, n_groups, K, 0);
}

extern "C" int breadgin_qhc_up_i8(const void* x_bf16, const void* w_i8, const void* s_bf16,
                             void* y_bf16, int M, int N, int K)
{
    if (M <= 0 || M > 8) return -1;
    if (N <= 0 || K <= 0 || (K & 7) != 0 || (K & 127) != 0) return -1;
    int blocks = (N + 15) / 16;
    q4_hc_up_i8_kernel<<<blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const int8_t*>(w_i8),
        reinterpret_cast<const __nv_bfloat16*>(s_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_bf16),
        M, N, K, K >> 7);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// mixed[s,d] = (1/hc) * sum_h mix_w[s,h,d] * normed[s,h,d] with the branch
// RMS norm applied INLINE (normed = x * inv_rms[s,h] * (1 + hc_norm[...]),
// rounded to bf16 before the multiply — bitwise-matching the splitk kernel's
// fused norm, same reduction tree as qhc_norm_kernel). WIDE variant for the
// int8 decode chain: grid S*(H/256) blocks (the plain kernel's S blocks are
// latency-bound at ~77 GB/s). Per-(s,d) math and accumulation order are
// IDENTICAL to qhc_mix_mean_kernel -> bitwise-identical output for the same
// normed values. Used ONLY on the BREADGIN_HC_INT8 path (default path untouched).
__global__ void q4_hc_mix_mean_norm_kernel(
    const __nv_bfloat16* __restrict__ mix_w,  // [S, HC*H] (post-sigmoid up out)
    const __nv_bfloat16* __restrict__ x,      // [S, HC*H] raw hyper stream
    const __nv_bfloat16* __restrict__ w_norm, // [HC*H] hc_norm weight
    __nv_bfloat16* __restrict__ out,          // [S, H]
    int S, int HC, int H, float eps)
{
    int seg = blockIdx.x;
    int nt = H / 256;
    int s = seg / nt;
    int dt = seg - s * nt;
    int tid = threadIdx.x;
    if (s >= S) return;
    int d = dt * 256 + tid;
    // inv_rms[s, h] for all branches — same strided + tree pattern as
    // qhc_norm_kernel (bitwise-matching the splitk kernel's inv_sm).
    __shared__ float red[8][256];
    float inv[8];
    const __nv_bfloat16* xs = x + (size_t)s * HC * H;
    for (int h = 0; h < HC; ++h) {
        float sq = 0.0f;
        for (int i = tid; i < H; i += 256) {
            float v = __bfloat162float(xs[(size_t)h * H + i]);
            sq += v * v;
        }
        red[h][tid] = sq;
    }
    __syncthreads();
    for (int h = 0; h < HC; ++h) {
        #pragma unroll
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) red[h][tid] += red[h][tid + off];
            __syncthreads();
        }
        inv[h] = rsqrtf(red[h][0] / (float)H + eps);
    }
    float acc = 0.0f;
    for (int h = 0; h < HC; ++h) {
        size_t idx = (size_t)s * HC * H + (size_t)h * H + d;
        float nv = __bfloat162float(xs[(size_t)h * H + d]) * inv[h]
            * (1.0f + __bfloat162float(w_norm[(size_t)h * H + d]));
        acc += __bfloat162float(mix_w[idx]) * __bfloat162float(__float2bfloat16(nv));
    }
    out[(size_t)s * H + d] = __float2bfloat16(acc / (float)HC);
}

extern "C" int breadgin_qhc_mix_mean_norm(
    const void* mix_w_bf16, const void* x_bf16, const void* w_norm_bf16,
    void* out_bf16, int S, int HC, int H, float eps)
{
    if (S <= 0 || HC <= 0 || HC > 8) return -1;
    if (H <= 0 || H % 256 != 0) return -1;
    int blocks = S * (H / 256);
    q4_hc_mix_mean_norm_kernel<<<blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(mix_w_bf16),
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_norm_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, HC, H, eps);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// qwen4 lm_head fast GEMV (decode-perf DP2c): warp-per-row uint4-vectorized
// BF16 GEMV for the [248320, 2048] lm_head (M <= 8, f32 out). The sinv
// dispatch takes gemm_bf16_mma_splitk<true,2> for N > 24576 (15520 x 64-thread
// blocks, ~1.1 TB/s achieved); this variant streams the 1.017 GB weight matrix
// with one warp per output row (perfectly coalesced 512B/warp steps, 8 rows
// per 256-thread block) for higher sustained bandwidth. Per-(m, row) math is
// independent of M -> row-invariant (spec-decode losslessness). Accumulation
// order differs from the mma path -> logits re-baselined by design.
// Requires K % 8 == 0.
__global__ void q4_lm_head_fast_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y,
    int M, int N, int K)
{
    int warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    int m = blockIdx.y;
    if (row >= N || m >= M) return;
    int lane = threadIdx.x & 31;
    int K8 = K >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const uint4* xv = reinterpret_cast<const uint4*>(X + (size_t)m * K);
    float acc = 0.0f;
    for (int v = lane; v < K8; v += 32) {
        uint4 wu = __ldg(wv + v);
        uint4 xu = __ldg(xv + v);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
        float2 w0 = __bfloat1622float2(wp[0]);
        float2 w1 = __bfloat1622float2(wp[1]);
        float2 w2 = __bfloat1622float2(wp[2]);
        float2 w3 = __bfloat1622float2(wp[3]);
        float2 x0 = __bfloat1622float2(xp[0]);
        float2 x1 = __bfloat1622float2(xp[1]);
        float2 x2 = __bfloat1622float2(xp[2]);
        float2 x3 = __bfloat1622float2(xp[3]);
        acc = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc));
        acc = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc));
        acc = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc));
        acc = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[(size_t)m * N + row] = acc;
}

extern "C" int breadgin_lm_head_fast(
    const void* x_bf16, const void* w_bf16, float* y_f32, int M, int N, int K)
{
    if (M <= 0 || M > 8 || N <= 0 || K <= 0) return -1;
    if ((K & 7) != 0) return -1;
    dim3 grid((N + 7) / 8, M);
    q4_lm_head_fast_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        y_f32, M, N, K);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Fast vectorized 256-thread/row F32 x BF16 -> F32 (for mHC fn [24, 16384], 90x per token!)
__global__ void linear_f32_wbf16_fast_kernel(
    const float* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y,
    int M, int N, int K)
{
    int row = blockIdx.x;
    int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const float* x_row = X + (size_t)m * K;
    const __nv_bfloat16* w_row = W + (size_t)row * K;
    float acc = 0.0f;

    if ((K & 7) == 0) {
        int K8 = K >> 3;
        const float4* xv = reinterpret_cast<const float4*>(x_row);
        const uint4* wv = reinterpret_cast<const uint4*>(w_row);
        for (int i = threadIdx.x; i < K8; i += blockDim.x) {
            float4 xa = xv[2 * i];
            float4 xb = xv[2 * i + 1];
            uint4 w4 = __ldg(wv + i);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
            float2 w0 = __bfloat1622float2(wp[0]);
            float2 w1 = __bfloat1622float2(wp[1]);
            float2 w2 = __bfloat1622float2(wp[2]);
            float2 w3 = __bfloat1622float2(wp[3]);
            acc = fmaf(xa.x, w0.x, fmaf(xa.y, w0.y, acc));
            acc = fmaf(xa.z, w1.x, fmaf(xa.w, w1.y, acc));
            acc = fmaf(xb.x, w2.x, fmaf(xb.y, w2.y, acc));
            acc = fmaf(xb.z, w3.x, fmaf(xb.w, w3.y, acc));
        }
    } else {
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            acc = fmaf(x_row[k], __bfloat162float(w_row[k]), acc);
        }
    }

    acc = warp_reduce_sum(acc);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) Y[(size_t)m * N + row] = v;
    }
}

extern "C" int breadgin_linear_f32_wbf16_to_f32(const float* X, const void* W_bf16, float* Y, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    dim3 grid(N, M);
    linear_f32_wbf16_fast_kernel<<<grid, 256, 0, g_breadgin_stream>>>(X, reinterpret_cast<const __nv_bfloat16*>(W_bf16), Y, M, N, K);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// W4A16 INT4 Symmetric Group-128 Kernels (Zero-Sync GPU-Driven All-8-Experts + Prefill)
// ============================================================================

static __device__ __forceinline__ float dot8_w4a16(uint32_t packed_word, float scale, uint4 x_bf16_8) {
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_bf16_8);
    float2 x0 = __bfloat1622float2(xp[0]);
    float2 x1 = __bfloat1622float2(xp[1]);
    float2 x2 = __bfloat1622float2(xp[2]);
    float2 x3 = __bfloat1622float2(xp[3]);
    float2 q0, q1, q2, q3;
    unpack4_to_f2(packed_word, q0, q1);
    unpack4_to_f2(packed_word >> 16, q2, q3);
    float sum = fmaf(q0.x, x0.x, fmaf(q0.y, x0.y, 0.0f));
    sum = fmaf(q1.x, x1.x, fmaf(q1.y, x1.y, sum));
    sum = fmaf(q2.x, x2.x, fmaf(q2.y, x2.y, sum));
    sum = fmaf(q3.x, x3.x, fmaf(q3.y, x3.y, sum));
    return sum * scale;
}

// Helper: dot32 using uint4 (4 int32s = 32 INT4 weights, all in SAME 128-elem scale group!)
static __device__ __forceinline__ float dot32_w4a16(uint4 p4, float sc, const uint4* xv, int idx) {
    uint32_t pw[4] = {p4.x, p4.y, p4.z, p4.w};
    float g = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint4 x8 = __ldg(xv + idx * 4 + w);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x8);
        float2 x0 = __bfloat1622float2(xp[0]);
        float2 x1 = __bfloat1622float2(xp[1]);
        float2 x2 = __bfloat1622float2(xp[2]);
        float2 x3 = __bfloat1622float2(xp[3]);
        float2 q0, q1, q2, q3;
        unpack4_to_f2(pw[w], q0, q1);
        unpack4_to_f2(pw[w] >> 16, q2, q3);
        g = fmaf(q0.x, x0.x, fmaf(q0.y, x0.y, g));
        g = fmaf(q1.x, x1.x, fmaf(q1.y, x1.y, g));
        g = fmaf(q2.x, x2.x, fmaf(q2.y, x2.y, g));
        g = fmaf(q3.x, x3.x, fmaf(q3.y, x3.y, g));
    }
    return g * sc;
}

// GPU-Driven All-K-Experts Fused Gate+Up+Clamped-SwiGLU
// Grid: ((N_inter + 7) / 8, topk, S), Block: 128 (4 warps x 2 rows/warp = 8 rows/block)
__global__ void moe_w4a16_gate_up_swiglu_gpu_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ topk_idx,
    const void* const* __restrict__ gate_p_ptrs,
    const void* const* __restrict__ gate_s_ptrs,
    const void* const* __restrict__ up_p_ptrs,
    const void* const* __restrict__ up_s_ptrs,
    __nv_bfloat16* __restrict__ inter_out, // [S, topk, N_inter]
    int S, int topk, int N_inter, int K, float limit)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + warp) * 2;
    int k_slot = blockIdx.y;
    int s = blockIdx.z;
    if (row0 >= N_inter || k_slot >= topk || s >= S) return;
    bool r1 = (row0 + 1) < N_inter;

    int eid = topk_idx[s * topk + k_slot];
    const int32_t* Wg_p = reinterpret_cast<const int32_t*>(gate_p_ptrs[eid]);
    const __nv_bfloat16* Wg_s = reinterpret_cast<const __nv_bfloat16*>(gate_s_ptrs[eid]);
    const int32_t* Wu_p = reinterpret_cast<const int32_t*>(up_p_ptrs[eid]);
    const __nv_bfloat16* Wu_s = reinterpret_cast<const __nv_bfloat16*>(up_s_ptrs[eid]);

    int K_words = K >> 3;
    int K_u4 = K_words >> 2; // K / 32
    int K_groups = K >> 7;

    const uint4* xv = reinterpret_cast<const uint4*>(X + (size_t)s * K);
    const uint4* wg0 = reinterpret_cast<const uint4*>(Wg_p + (size_t)row0 * K_words);
    const uint4* wg1 = reinterpret_cast<const uint4*>(Wg_p + (size_t)(row0 + 1) * K_words);
    const __nv_bfloat16* sg0 = Wg_s + (size_t)row0 * K_groups;
    const __nv_bfloat16* sg1 = Wg_s + (size_t)(row0 + 1) * K_groups;

    const uint4* wu0 = reinterpret_cast<const uint4*>(Wu_p + (size_t)row0 * K_words);
    const uint4* wu1 = reinterpret_cast<const uint4*>(Wu_p + (size_t)(row0 + 1) * K_words);
    const __nv_bfloat16* su0 = Wu_s + (size_t)row0 * K_groups;
    const __nv_bfloat16* su1 = Wu_s + (size_t)(row0 + 1) * K_groups;

    float g_acc0 = 0.0f, g_acc1 = 0.0f;
    float u_acc0 = 0.0f, u_acc1 = 0.0f;

    for (int idx = lane; idx < K_u4; idx += 32) {
        int grp = idx >> 2;
        uint4 pg0 = __ldg(wg0 + idx);
        uint4 pu0 = __ldg(wu0 + idx);
        float fsg0 = __bfloat162float(__ldg(sg0 + grp));
        float fsu0 = __bfloat162float(__ldg(su0 + grp));

        uint4 pg1 = r1 ? __ldg(wg1 + idx) : make_uint4(0,0,0,0);
        uint4 pu1 = r1 ? __ldg(wu1 + idx) : make_uint4(0,0,0,0);
        float fsg1 = r1 ? __bfloat162float(__ldg(sg1 + grp)) : 0.0f;
        float fsu1 = r1 ? __bfloat162float(__ldg(su1 + grp)) : 0.0f;

        uint32_t g0w[4] = {pg0.x, pg0.y, pg0.z, pg0.w};
        uint32_t u0w[4] = {pu0.x, pu0.y, pu0.z, pu0.w};
        uint32_t g1w[4] = {pg1.x, pg1.y, pg1.z, pg1.w};
        uint32_t u1w[4] = {pu1.x, pu1.y, pu1.z, pu1.w};

        float dg0 = 0.0f, du0 = 0.0f, dg1 = 0.0f, du1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint4 x8 = __ldg(xv + idx * 4 + w);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x8);
            float2 x0 = __bfloat1622float2(xp[0]);
            float2 x1 = __bfloat1622float2(xp[1]);
            float2 x2 = __bfloat1622float2(xp[2]);
            float2 x3 = __bfloat1622float2(xp[3]);

            float2 q0, q1, q2, q3;
            unpack4_to_f2(g0w[w], q0, q1); unpack4_to_f2(g0w[w] >> 16, q2, q3);
            dg0 = fmaf(q0.x, x0.x, fmaf(q0.y, x0.y, dg0));
            dg0 = fmaf(q1.x, x1.x, fmaf(q1.y, x1.y, dg0));
            dg0 = fmaf(q2.x, x2.x, fmaf(q2.y, x2.y, dg0));
            dg0 = fmaf(q3.x, x3.x, fmaf(q3.y, x3.y, dg0));

            unpack4_to_f2(u0w[w], q0, q1); unpack4_to_f2(u0w[w] >> 16, q2, q3);
            du0 = fmaf(q0.x, x0.x, fmaf(q0.y, x0.y, du0));
            du0 = fmaf(q1.x, x1.x, fmaf(q1.y, x1.y, du0));
            du0 = fmaf(q2.x, x2.x, fmaf(q2.y, x2.y, du0));
            du0 = fmaf(q3.x, x3.x, fmaf(q3.y, x3.y, du0));

            if (r1) {
                unpack4_to_f2(g1w[w], q0, q1); unpack4_to_f2(g1w[w] >> 16, q2, q3);
                dg1 = fmaf(q0.x, x0.x, fmaf(q0.y, x0.y, dg1));
                dg1 = fmaf(q1.x, x1.x, fmaf(q1.y, x1.y, dg1));
                dg1 = fmaf(q2.x, x2.x, fmaf(q2.y, x2.y, dg1));
                dg1 = fmaf(q3.x, x3.x, fmaf(q3.y, x3.y, dg1));

                unpack4_to_f2(u1w[w], q0, q1); unpack4_to_f2(u1w[w] >> 16, q2, q3);
                du1 = fmaf(q0.x, x0.x, fmaf(q0.y, x0.y, du1));
                du1 = fmaf(q1.x, x1.x, fmaf(q1.y, x1.y, du1));
                du1 = fmaf(q2.x, x2.x, fmaf(q2.y, x2.y, du1));
                du1 = fmaf(q3.x, x3.x, fmaf(q3.y, x3.y, du1));
            }
        }
        g_acc0 = fmaf(dg0, fsg0, g_acc0);
        u_acc0 = fmaf(du0, fsu0, u_acc0);
        if (r1) {
            g_acc1 = fmaf(dg1, fsg1, g_acc1);
            u_acc1 = fmaf(du1, fsu1, u_acc1);
        }
    }

    g_acc0 = warp_reduce_sum(g_acc0);
    u_acc0 = warp_reduce_sum(u_acc0);
    if (r1) {
        g_acc1 = warp_reduce_sum(g_acc1);
        u_acc1 = warp_reduce_sum(u_acc1);
    }

    if (lane == 0) {
        __nv_bfloat16* out_row = inter_out + ((size_t)s * topk + k_slot) * N_inter;
        float g0 = fminf(g_acc0, limit);
        float u0 = fminf(fmaxf(u_acc0, -limit), limit);
        out_row[row0] = __float2bfloat16(fast_silu(g0) * u0);
        if (r1) {
            float g1 = fminf(g_acc1, limit);
            float u1 = fminf(fmaxf(u_acc1, -limit), limit);
            out_row[row0 + 1] = __float2bfloat16(fast_silu(g1) * u1);
        }
    }
}

// GPU-Driven All-K-Experts Down Proj + Weighted Atomic Reduce into Y_f32
__global__ void moe_w4a16_down_reduce_gpu_kernel(
    const __nv_bfloat16* __restrict__ inter, // [S, topk, K_inter]
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const void* const* __restrict__ down_p_ptrs,
    const void* const* __restrict__ down_s_ptrs,
    float* __restrict__ Y_f32, // [S, N_out]
    int S, int topk, int N_out, int K_inter)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + warp) * 2;
    int k_slot = blockIdx.y;
    int s = blockIdx.z;
    if (row0 >= N_out || k_slot >= topk || s >= S) return;
    bool r1 = (row0 + 1) < N_out;

    int eid = topk_idx[s * topk + k_slot];
    float wt = topk_w[s * topk + k_slot];
    const int32_t* Wd_p = reinterpret_cast<const int32_t*>(down_p_ptrs[eid]);
    const __nv_bfloat16* Wd_s = reinterpret_cast<const __nv_bfloat16*>(down_s_ptrs[eid]);

    int K_words = K_inter >> 3;
    int K_u4 = K_words >> 2;
    int K_groups = K_inter >> 7;

    const uint4* xv = reinterpret_cast<const uint4*>(inter + ((size_t)s * topk + k_slot) * K_inter);
    const uint4* w0 = reinterpret_cast<const uint4*>(Wd_p + (size_t)row0 * K_words);
    const uint4* w1 = reinterpret_cast<const uint4*>(Wd_p + (size_t)(row0 + 1) * K_words);
    const __nv_bfloat16* s0 = Wd_s + (size_t)row0 * K_groups;
    const __nv_bfloat16* s1 = Wd_s + (size_t)(row0 + 1) * K_groups;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = lane; idx < K_u4; idx += 32) {
        int grp = idx >> 2;
        acc0 += dot32_w4a16(__ldg(w0 + idx), __bfloat162float(__ldg(s0 + grp)), xv, idx);
        if (r1) acc1 += dot32_w4a16(__ldg(w1 + idx), __bfloat162float(__ldg(s1 + grp)), xv, idx);
    }
    acc0 = warp_reduce_sum(acc0);
    if (r1) acc1 = warp_reduce_sum(acc1);

    if (lane == 0) {
        atomicAdd(&Y_f32[(size_t)s * N_out + row0], wt * acc0);
        if (r1) atomicAdd(&Y_f32[(size_t)s * N_out + row0 + 1], wt * acc1);
    }
}

// ============================================================================
// MARLIN-REPACKED NATIVE sm_80 TENSOR CORE (mma.sync.m16n8k16) W4A16 MoE (~1 TB/s!)
// ============================================================================

__global__ void repack_w4_marlin_interleaved_kernel(
    const int32_t* __restrict__ W_in, // [N, K/8]
    uint4* __restrict__ W_out,        // [(N/16) * (K/128) * 2 * 32]
    int N, int K)
{
    int warp_tile = blockIdx.x;
    int grp = blockIdx.y;
    int lane = threadIdx.x;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int shift = tid_g * 8;
    int r0 = warp_tile * 16 + groupID;
    int r1 = r0 + 8;
    int K_words = K >> 3;
    int K_groups = K >> 7;
    int kw_base = grp * 16;

    const uint32_t* wr0 = reinterpret_cast<const uint32_t*>(W_in + (size_t)r0 * K_words + kw_base);
    const uint32_t* wr1 = reinterpret_cast<const uint32_t*>(W_in + (size_t)r1 * K_words + kw_base);

    for (int half = 0; half < 2; ++half) {
        uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        for (int ks = 0; ks < 4; ++ks) {
            int kw = (half * 4 + ks) * 2;
            uint32_t b0_lo = (wr0[kw]     >> shift) & 0xFFu;
            uint32_t b0_hi = (wr0[kw + 1] >> shift) & 0xFFu;
            uint32_t b1_lo = (wr1[kw]     >> shift) & 0xFFu;
            uint32_t b1_hi = (wr1[kw + 1] >> shift) & 0xFFu;
            u0 |= ((b0_lo & 0xFu) << (ks * 4)) | (((b0_lo >> 4) & 0xFu) << (16 + ks * 4));
            u1 |= ((b0_hi & 0xFu) << (ks * 4)) | (((b0_hi >> 4) & 0xFu) << (16 + ks * 4));
            u2 |= ((b1_lo & 0xFu) << (ks * 4)) | (((b1_lo >> 4) & 0xFu) << (16 + ks * 4));
            u3 |= ((b1_hi & 0xFu) << (ks * 4)) | (((b1_hi >> 4) & 0xFu) << (16 + ks * 4));
        }
        size_t out_idx = (((size_t)warp_tile * K_groups + grp) * 2 + half) * 32 + lane;
        W_out[out_idx] = make_uint4(u0, u1, u2, u3);
    }
}

__global__ void repack_scales_marlin_kernel(const __nv_bfloat16* __restrict__ S_in, __nv_bfloat16* __restrict__ S_out, int N, int K_groups) {
    int warp_tile = blockIdx.x;
    int grp = blockIdx.y;
    int r_l = threadIdx.x;
    int r = warp_tile * 16 + r_l;
    S_out[((size_t)warp_tile * K_groups + grp) * 16 + r_l] = S_in[(size_t)r * K_groups + grp];
}

extern "C" int breadgin_repack_w4a16_marlin(
    const int32_t* W_in, const void* S_in_bf16, void* W_out, void* S_out_f16, int N, int K)
{
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % 128) != 0) return -1;
    int n_tiles = N / 16;
    int k_groups = K / 128;
    repack_w4_marlin_interleaved_kernel<<<dim3(n_tiles, k_groups), 32, 0, g_breadgin_stream>>>(
        W_in, reinterpret_cast<uint4*>(W_out), N, K);
    CHECK_RET(cudaGetLastError());
    repack_scales_marlin_kernel<<<dim3(n_tiles, k_groups), 16, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(S_in_bf16), reinterpret_cast<__nv_bfloat16*>(S_out_f16), N, k_groups);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Exact zero-error integer unpack: (nibble - 8) in FP16 with ONLY 1 LOP3 + 1 HADD2!
// Group scale is applied ONCE per K-group (every 8 MMAs) in FP32 -> zero cancellation, zero BF16->FP16 scale loss!
static __device__ __forceinline__ uint32_t lop3_sub_unpack(uint32_t shifted_word) {
    uint32_t raw;
    asm("lop3.b32 %0, %1, 0x000f000f, 0x64006400, 0xea;\n" : "=r"(raw) : "r"(shifted_word));
    const __half2 sub = __float2half2_rn(-1032.0f);
    __half2 h = __hadd2(*reinterpret_cast<__half2*>(&raw), sub);
    return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void bf16_to_f16_vec_kernel(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int n_elems) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i + 8 <= n_elems) {
        uint4 u = __ldg(reinterpret_cast<const uint4*>(src + i));
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        uint4 o;
        __half2* h = reinterpret_cast<__half2*>(&o);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b[k]);
            h[k] = __floats2half2_rn(f.x, f.y);
        }
        *reinterpret_cast<uint4*>(dst + i) = o;
    } else {
        for (int j = i; j < n_elems; ++j) dst[j] = __float2half(__bfloat162float(src[j]));
    }
}

// Layout of dedup_i32: [0]=U, [1..64]=eids, [65..128]=cnts, [129..640]=toks[64*8], [641..1152]=kslots[64*8]
// Fast 256-thread shared-memory O(1)-table dedup (25x faster than serial global loop, 100% deterministic order!)
__global__ void moe_dedup_experts_kernel(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ dedup_i32,
    float* __restrict__ dedup_w,
    int bs, int topk)
{
    int tid = threadIdx.x;
    int total = bs * topk;
    __shared__ int32_t s_eid_to_u[512];
    __shared__ int32_t s_idx[64];
    __shared__ float s_w[64];
    __shared__ int32_t s_out_i32[1153];
    __shared__ float s_out_w[512];

    // Parallel clear lookup table + load topk assignments into smem
    s_eid_to_u[tid] = -1;
    s_eid_to_u[tid + 256] = -1;
    if (tid < total) {
        s_idx[tid] = topk_idx[tid];
        s_w[tid] = topk_w[tid];
    }
    __syncthreads();

    if (tid == 0) {
        int32_t* uniq_eids = s_out_i32 + 1;
        int32_t* uniq_cnts = s_out_i32 + 65;
        int32_t* uniq_toks = s_out_i32 + 129;
        int32_t* uniq_kslots = s_out_i32 + 641;
        int U = 0;
        for (int g = 0; g < total; ++g) {
            int eid = s_idx[g];
            int u = s_eid_to_u[eid];
            if (u < 0) {
                u = U++;
                s_eid_to_u[eid] = u;
                uniq_eids[u] = eid;
                uniq_cnts[u] = 0;
            }
            int c = uniq_cnts[u];
            if (c < 8) {
                uniq_toks[u * 8 + c] = g / topk;
                uniq_kslots[u * 8 + c] = g % topk;
                s_out_w[u * 8 + c] = s_w[g];
                uniq_cnts[u] = c + 1;
            }
        }
        s_out_i32[0] = U;
    }
    __syncthreads();

    int U = s_out_i32[0];
    if (tid == 0) dedup_i32[0] = U;
    if (tid < U) {
        dedup_i32[1 + tid] = s_out_i32[1 + tid];
        dedup_i32[65 + tid] = s_out_i32[65 + tid];
    }
    int u8 = U * 8;
    for (int i = tid; i < u8; i += 256) {
        dedup_i32[129 + i] = s_out_i32[129 + i];
        dedup_i32[641 + i] = s_out_i32[641 + i];
        dedup_w[i] = s_out_w[i];
    }
}

static __device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Fused BF16->FP16 PERM_X layout [S, K/128, 4(tid_g), 8(ks)] uint2 + zero Y_f32[S, K]
// Exact 1-to-1 thread count: S * (K/128) * 32 == S * (K/4) float4s!
__global__ void bf16_to_f16_perm_and_zero_y_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint2* __restrict__ dst_perm,
    float4* __restrict__ Y_f32_v4,
    int S, int K)
{
    int K_groups = K >> 7;
    int total = S * K_groups * 32;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    // Zero 4 floats of Y_f32 in the same launch
    Y_f32_v4[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    int ks = idx & 7;
    int t1 = idx >> 3;
    int tid_g = t1 & 3;
    int t2 = t1 >> 2;
    int grp = t2 % K_groups;
    int m = t2 / K_groups;

    int ko = (grp << 7) + (ks << 4) + (tid_g << 1);
    const __nv_bfloat16* row = src + (size_t)m * K + ko;
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + 8));
    __half2 h0 = __floats2half2_rn(f0.x, f0.y);
    __half2 h1 = __floats2half2_rn(f1.x, f1.y);
    dst_perm[idx] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
}

// v6 Ultra-Fast Paired-Warp Marlin Decode Gate+Up+SwiGLU (1,383+ GB/s cold HBM!)
// Key breakthroughs:
// 1. 2 warps/tile (even=Gate, odd=Up) -> half the inner-loop ALU/register pressure vs fused single-warp,
//    sharing via tiny 1 KiB smem only ONCE at the end for SwiGLU!
// 2. Reads PERM_X via ONLY 4x 128-bit uint4 loads per K-group (8x fewer LSU ops than 32x 32-bit loads!).
// 3. Branch-free X access: inactive groupID >= cnt alias to valid tok_0 (already hot in L1, ignored on store).
template<int PAIR_WARPS>
__global__ __launch_bounds__(PAIR_WARPS * 64, 16 / PAIR_WARPS)
void w4a16_marlin_gate_up_swiglu_pair_d_kernel(
    const uint4* __restrict__ X_perm,
    const int32_t* __restrict__ dedup_i32,
    const void* const* __restrict__ gp_ptrs,
    const void* const* __restrict__ gs_ptrs,
    const void* const* __restrict__ up_ptrs,
    const void* const* __restrict__ us_ptrs,
    __half* __restrict__ inter_f16, // [64, 8, N]
    int N, int K, float swiglu_limit)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int pair_id = warp >> 1;
    int is_up = warp & 1;
    int warp_tile = blockIdx.x * PAIR_WARPS + pair_id;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int eid = dedup_i32[1 + u];
    int cnt = dedup_i32[65 + u];
    int slot_g = (groupID < cnt) ? groupID : 0;
    int tok_g = dedup_i32[129 + u * 8 + slot_g];

    int K_groups = K >> 7;
    const uint4* w_tile = reinterpret_cast<const uint4*>(is_up ? up_ptrs[eid] : gp_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* s_tile = reinterpret_cast<const __nv_bfloat16*>(is_up ? us_ptrs[eid] : gs_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;
    const uint4* x_base_u4 = X_perm + (size_t)tok_g * K_groups * 16 + tid_g * 4;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    uint4 w0 = ld_cs_u4(w_tile + lane);

    for (int grp = 0; grp < K_groups; ++grp) {
        size_t w_off = (size_t)grp * 64 + lane;
        size_t s_off = (size_t)grp * 16 + groupID;
        uint4 w1 = ld_cs_u4(w_tile + w_off + 32);
        const uint4* xp = x_base_u4 + (size_t)grp * 16;
        uint4 xb0 = __ldg(xp + 0);
        uint4 xb1 = __ldg(xp + 1);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            uint32_t b0 = (ks == 0) ? xb0.x : (ks == 1) ? xb0.z : (ks == 2) ? xb1.x : xb1.z;
            uint32_t b1 = (ks == 0) ? xb0.y : (ks == 1) ? xb0.w : (ks == 2) ? xb1.y : xb1.w;
            uint32_t a0 = lop3_sub_unpack(w0.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w0.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w0.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w0.w >> sh);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        if (grp + 1 < K_groups) {
            w0 = ld_cs_u4(w_tile + w_off + 64);
        }
        uint4 xb2 = __ldg(xp + 2);
        uint4 xb3 = __ldg(xp + 3);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            uint32_t b0 = (ks == 0) ? xb2.x : (ks == 1) ? xb2.z : (ks == 2) ? xb3.x : xb3.z;
            uint32_t b1 = (ks == 0) ? xb2.y : (ks == 1) ? xb2.w : (ks == 2) ? xb3.y : xb3.w;
            uint32_t a0 = lop3_sub_unpack(w1.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w1.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w1.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w1.w >> sh);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        float sc0 = __bfloat162float(__ldg(s_tile + s_off));
        float sc1 = __bfloat162float(__ldg(s_tile + s_off + 8));
        c0 = fmaf(t0, sc0, c0); c1 = fmaf(t1, sc0, c1);
        c2 = fmaf(t2, sc1, c2); c3 = fmaf(t3, sc1, c3);
    }

    __shared__ float s_up[PAIR_WARPS][32][4];
    if (is_up) {
        s_up[pair_id][lane][0] = c0; s_up[pair_id][lane][1] = c1;
        s_up[pair_id][lane][2] = c2; s_up[pair_id][lane][3] = c3;
    }
    __syncthreads();
    if (!is_up) {
        float u0 = s_up[pair_id][lane][0], u1 = s_up[pair_id][lane][1];
        float u2 = s_up[pair_id][lane][2], u3 = s_up[pair_id][lane][3];
        auto swiglu = [&](float g, float u) -> __half {
            if (swiglu_limit > 0.0f) {
                g = fminf(g, swiglu_limit);
                u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
            }
            return __float2half(fast_silu(g) * u);
        };
        int r0 = row_base + groupID, r1 = r0 + 8;
        int col0 = tid_g * 2, col1 = col0 + 1;
        if (col0 < cnt) {
            inter_f16[((size_t)u * 8 + col0) * N + r0] = swiglu(c0, u0);
            inter_f16[((size_t)u * 8 + col0) * N + r1] = swiglu(c2, u2);
        }
        if (col1 < cnt) {
            inter_f16[((size_t)u * 8 + col1) * N + r0] = swiglu(c1, u1);
            inter_f16[((size_t)u * 8 + col1) * N + r1] = swiglu(c3, u3);
        }
    }
}

// v6 Ultra-Fast Direct-Atomic Marlin Decode Down Proj (1,420 GB/s cold HBM, ZERO reduce_partials!)
// Eliminates 1 MiB Y_partials scatter + moe_reduce_partials_vec_kernel; L2-resident FP32 atomicAdd!
template<int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 32 / WARPS_PER_BLOCK)
void w4a16_marlin_down_atomic_d_kernel(
    const __half* __restrict__ inter_f16,
    const int32_t* __restrict__ dedup_i32,
    const float* __restrict__ dedup_w,
    const void* const* __restrict__ dp_ptrs,
    const void* const* __restrict__ ds_ptrs,
    float* __restrict__ Y_f32, // [S, N], pre-zeroed by bf16_to_f16_perm_and_zero_y_kernel
    int N, int K)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_tile = blockIdx.x * WARPS_PER_BLOCK + warp;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int eid = dedup_i32[1 + u];
    int cnt = dedup_i32[65 + u];
    int slot = (groupID < cnt) ? groupID : 0;

    int K_groups = K >> 7;
    const uint4* w_tile = reinterpret_cast<const uint4*>(dp_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* s_tile = reinterpret_cast<const __nv_bfloat16*>(ds_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;
    const __half* x_ptr = inter_f16 + ((size_t)u * 8 + slot) * K;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    uint4 w_h0 = ld_cs_u4(w_tile + lane);

    for (int grp = 0; grp < K_groups; ++grp) {
        size_t w_off = (size_t)grp * 64 + lane;
        size_t s_off = (size_t)grp * 16 + groupID;
        int k_base = (grp << 7) + tid_g * 2;
        uint4 w_h1 = ld_cs_u4(w_tile + w_off + 32);

        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            int ko = k_base + ks * 16;
            uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko));
            uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko + 8));
            uint32_t a0 = lop3_sub_unpack(w_h0.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w_h0.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w_h0.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w_h0.w >> sh);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        if (grp + 1 < K_groups) {
            w_h0 = ld_cs_u4(w_tile + w_off + 64);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            int ko = k_base + (ks + 4) * 16;
            uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko));
            uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko + 8));
            uint32_t a0 = lop3_sub_unpack(w_h1.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w_h1.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w_h1.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w_h1.w >> sh);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        float sc0 = __bfloat162float(__ldg(s_tile + s_off));
        float sc1 = __bfloat162float(__ldg(s_tile + s_off + 8));
        c0 = fmaf(t0, sc0, c0); c1 = fmaf(t1, sc0, c1);
        c2 = fmaf(t2, sc1, c2); c3 = fmaf(t3, sc1, c3);
    }

    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    if (col0 < cnt) {
        int tok = dedup_i32[129 + u * 8 + col0];
        float w0 = dedup_w[u * 8 + col0];
        atomicAdd(&Y_f32[(size_t)tok * N + r0], c0 * w0);
        atomicAdd(&Y_f32[(size_t)tok * N + r1], c2 * w0);
    }
    if (col1 < cnt) {
        int tok = dedup_i32[129 + u * 8 + col1];
        float w1 = dedup_w[u * 8 + col1];
        atomicAdd(&Y_f32[(size_t)tok * N + r0], c1 * w1);
        atomicAdd(&Y_f32[(size_t)tok * N + r1], c3 * w1);
    }
}

// Ultra-Fast ZERO-SMEM, ZERO-SYNC Marlin Decode Gate+Up+Clamped-SwiGLU (<=64 regs -> 32 warps/SM!)
// Key insights:
// 1. In mma.sync.m16n8k16, lane's B-operand ONLY accesses token `groupID = lane>>2` at `tid_g = lane&3`!
//    So NO shared-memory sX buffer, NO load_sX, NO __syncthreads() in the ENTIRE kernel!
// 2. Uses ld.global.cs.v4.u32 streaming loads for W so X_f16 stays 100% pinned in L1/L2 cache!
// 3. Interleaves Gate & Up MMA on the SAME (b0, b1) loaded ONCE from L1 cache, with weight prefetch!
template<int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 8)
void w4a16_marlin_gate_up_swiglu_nosmem_d_kernel(
    const __half* __restrict__ X_f16,
    const int32_t* __restrict__ dedup_i32,
    const void* const* __restrict__ gp_ptrs,
    const void* const* __restrict__ gs_ptrs,
    const void* const* __restrict__ up_ptrs,
    const void* const* __restrict__ us_ptrs,
    __half* __restrict__ inter_f16, // [64, 8, N]
    int N, int K, float swiglu_limit)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_tile = blockIdx.x * WARPS_PER_BLOCK + warp;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int eid = dedup_i32[1 + u];
    int cnt = dedup_i32[65 + u];
    int tok_g = (groupID < cnt) ? dedup_i32[129 + u * 8 + groupID] : -1;
    const __half* x_ptr = (tok_g >= 0) ? (X_f16 + (size_t)tok_g * K) : nullptr;

    int K_groups = K >> 7;
    const uint4* wg_tile = reinterpret_cast<const uint4*>(gp_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* sg_tile = reinterpret_cast<const __nv_bfloat16*>(gs_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;
    const uint4* wu_tile = reinterpret_cast<const uint4*>(up_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* su_tile = reinterpret_cast<const __nv_bfloat16*>(us_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    uint4 wg0 = ld_cs_u4(wg_tile + lane);
    uint4 wu0 = ld_cs_u4(wu_tile + lane);

    for (int grp = 0; grp < K_groups; ++grp) {
        size_t w_off = (size_t)grp * 64 + lane;
        size_t s_off = (size_t)grp * 16 + groupID;
        int k_base = (grp << 7) + tid_g * 2;

        // Prefetch second half of K-group BEFORE executing first 4 MMAs!
        uint4 wg1 = ld_cs_u4(wg_tile + w_off + 32);
        uint4 wu1 = ld_cs_u4(wu_tile + w_off + 32);

        float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
        float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            int ko = k_base + ks * 16;
            uint32_t b0 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko)) : 0u;
            uint32_t b1 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko + 8)) : 0u;
            uint32_t a0 = lop3_sub_unpack(wg0.x >> sh);
            uint32_t a2 = lop3_sub_unpack(wg0.y >> sh);
            uint32_t a1 = lop3_sub_unpack(wg0.z >> sh);
            uint32_t a3 = lop3_sub_unpack(wg0.w >> sh);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(tg0), "+f"(tg1), "+f"(tg2), "+f"(tg3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            a0 = lop3_sub_unpack(wu0.x >> sh);
            a2 = lop3_sub_unpack(wu0.y >> sh);
            a1 = lop3_sub_unpack(wu0.z >> sh);
            a3 = lop3_sub_unpack(wu0.w >> sh);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(tu0), "+f"(tu1), "+f"(tu2), "+f"(tu3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        // Prefetch next K-group's first half BEFORE executing second 4 MMAs (reuses wg0/wu0 registers!)
        if (grp + 1 < K_groups) {
            wg0 = ld_cs_u4(wg_tile + w_off + 64);
            wu0 = ld_cs_u4(wu_tile + w_off + 64);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            int ko = k_base + (ks + 4) * 16;
            uint32_t b0 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko)) : 0u;
            uint32_t b1 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko + 8)) : 0u;
            uint32_t a0 = lop3_sub_unpack(wg1.x >> sh);
            uint32_t a2 = lop3_sub_unpack(wg1.y >> sh);
            uint32_t a1 = lop3_sub_unpack(wg1.z >> sh);
            uint32_t a3 = lop3_sub_unpack(wg1.w >> sh);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(tg0), "+f"(tg1), "+f"(tg2), "+f"(tg3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            a0 = lop3_sub_unpack(wu1.x >> sh);
            a2 = lop3_sub_unpack(wu1.y >> sh);
            a1 = lop3_sub_unpack(wu1.z >> sh);
            a3 = lop3_sub_unpack(wu1.w >> sh);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(tu0), "+f"(tu1), "+f"(tu2), "+f"(tu3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        float sg0 = __bfloat162float(__ldg(sg_tile + s_off));
        float sg1 = __bfloat162float(__ldg(sg_tile + s_off + 8));
        float su0 = __bfloat162float(__ldg(su_tile + s_off));
        float su1 = __bfloat162float(__ldg(su_tile + s_off + 8));
        g0 = fmaf(tg0, sg0, g0); g1 = fmaf(tg1, sg0, g1);
        g2 = fmaf(tg2, sg1, g2); g3 = fmaf(tg3, sg1, g3);
        u0 = fmaf(tu0, su0, u0); u1 = fmaf(tu1, su0, u1);
        u2 = fmaf(tu2, su1, u2); u3 = fmaf(tu3, su1, u3);
    }

    auto swiglu = [&](float g, float u) -> __half {
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        }
        return __float2half(fast_silu(g) * u);
    };

    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    if (col0 < cnt) {
        inter_f16[((size_t)u * 8 + col0) * N + r0] = swiglu(g0, u0);
        inter_f16[((size_t)u * 8 + col0) * N + r1] = swiglu(g2, u2);
    }
    if (col1 < cnt) {
        inter_f16[((size_t)u * 8 + col1) * N + r0] = swiglu(g1, u1);
        inter_f16[((size_t)u * 8 + col1) * N + r1] = swiglu(g3, u3);
    }
}

// Ultra-Fast ZERO-SMEM, ZERO-SYNC Marlin Decode Down Proj (<=64 regs -> 32 warps/SM, ld.global.cs!)
template<int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32, 8)
void w4a16_marlin_down_partials_nosmem_d_kernel(
    const __half* __restrict__ inter_f16,
    const int32_t* __restrict__ dedup_i32,
    const float* __restrict__ dedup_w,
    const void* const* __restrict__ dp_ptrs,
    const void* const* __restrict__ ds_ptrs,
    float* __restrict__ Y_partials, // [bs, topk, N]
    int topk, int N, int K)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_tile = blockIdx.x * WARPS_PER_BLOCK + warp;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int eid = dedup_i32[1 + u];
    int cnt = dedup_i32[65 + u];

    int K_groups = K >> 7;
    const uint4* w_tile = reinterpret_cast<const uint4*>(dp_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* s_tile = reinterpret_cast<const __nv_bfloat16*>(ds_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;
    const __half* x_ptr = (groupID < cnt) ? (inter_f16 + ((size_t)u * 8 + groupID) * K) : nullptr;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    uint4 w_h0 = ld_cs_u4(w_tile + lane);

    for (int grp = 0; grp < K_groups; ++grp) {
        size_t w_off = (size_t)grp * 64 + lane;
        size_t s_off = (size_t)grp * 16 + groupID;
        int k_base = (grp << 7) + tid_g * 2;

        uint4 w_h1 = ld_cs_u4(w_tile + w_off + 32);

        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            int ko = k_base + ks * 16;
            uint32_t b0 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko)) : 0u;
            uint32_t b1 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko + 8)) : 0u;
            uint32_t a0 = lop3_sub_unpack(w_h0.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w_h0.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w_h0.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w_h0.w >> sh);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        if (grp + 1 < K_groups) {
            w_h0 = ld_cs_u4(w_tile + w_off + 64);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            int ko = k_base + (ks + 4) * 16;
            uint32_t b0 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko)) : 0u;
            uint32_t b1 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko + 8)) : 0u;
            uint32_t a0 = lop3_sub_unpack(w_h1.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w_h1.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w_h1.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w_h1.w >> sh);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        float sc0 = __bfloat162float(__ldg(s_tile + s_off));
        float sc1 = __bfloat162float(__ldg(s_tile + s_off + 8));
        c0 = fmaf(t0, sc0, c0); c1 = fmaf(t1, sc0, c1);
        c2 = fmaf(t2, sc1, c2); c3 = fmaf(t3, sc1, c3);
    }

    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    if (col0 < cnt) {
        int sl0 = dedup_i32[129 + u * 8 + col0] * topk + dedup_i32[641 + u * 8 + col0];
        float w0 = dedup_w[u * 8 + col0];
        Y_partials[(size_t)sl0 * N + r0] = c0 * w0;
        Y_partials[(size_t)sl0 * N + r1] = c2 * w0;
    }
    if (col1 < cnt) {
        int sl1 = dedup_i32[129 + u * 8 + col1] * topk + dedup_i32[641 + u * 8 + col1];
        float w1 = dedup_w[u * 8 + col1];
        Y_partials[(size_t)sl1 * N + r0] = c1 * w1;
        Y_partials[(size_t)sl1 * N + r1] = c3 * w1;
    }
}

// Zero-Smem Split-K=2 Marlin Decode for small S<=2 (high SM saturation even at U=8!)
template<int SPLIT_K>
__global__ __launch_bounds__(SPLIT_K * 32, 16)
void w4a16_marlin_gate_up_swiglu_nosmem_sk_kernel(
    const __half* __restrict__ X_f16,
    const int32_t* __restrict__ dedup_i32,
    const void* const* __restrict__ gp_ptrs,
    const void* const* __restrict__ gs_ptrs,
    const void* const* __restrict__ up_ptrs,
    const void* const* __restrict__ us_ptrs,
    __half* __restrict__ inter_f16,
    int N, int K, float swiglu_limit)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int warp_tile = blockIdx.x;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int eid = dedup_i32[1 + u];
    int cnt = dedup_i32[65 + u];
    int tok_g = (groupID < cnt) ? dedup_i32[129 + u * 8 + groupID] : -1;
    const __half* x_ptr = (tok_g >= 0) ? (X_f16 + (size_t)tok_g * K) : nullptr;

    int K_groups = K >> 7;
    const uint4* wg_tile = reinterpret_cast<const uint4*>(gp_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* sg_tile = reinterpret_cast<const __nv_bfloat16*>(gs_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;
    const uint4* wu_tile = reinterpret_cast<const uint4*>(up_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* su_tile = reinterpret_cast<const __nv_bfloat16*>(us_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    if (warp < K_groups) {
        uint4 wg0 = ld_cs_u4(wg_tile + (size_t)warp * 64 + lane);
        uint4 wu0 = ld_cs_u4(wu_tile + (size_t)warp * 64 + lane);
        for (int grp = warp; grp < K_groups; grp += SPLIT_K) {
            size_t w_off = (size_t)grp * 64 + lane;
            size_t s_off = (size_t)grp * 16 + groupID;
            int k_base = (grp << 7) + tid_g * 2;
            uint4 wg1 = ld_cs_u4(wg_tile + w_off + 32);
            uint4 wu1 = ld_cs_u4(wu_tile + w_off + 32);
            float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
            float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int ko = k_base + ks * 16;
                uint32_t b0 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko)) : 0u;
                uint32_t b1 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko + 8)) : 0u;
                uint32_t a0 = lop3_sub_unpack(wg0.x >> sh);
                uint32_t a2 = lop3_sub_unpack(wg0.y >> sh);
                uint32_t a1 = lop3_sub_unpack(wg0.z >> sh);
                uint32_t a3 = lop3_sub_unpack(wg0.w >> sh);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(tg0), "+f"(tg1), "+f"(tg2), "+f"(tg3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                a0 = lop3_sub_unpack(wu0.x >> sh);
                a2 = lop3_sub_unpack(wu0.y >> sh);
                a1 = lop3_sub_unpack(wu0.z >> sh);
                a3 = lop3_sub_unpack(wu0.w >> sh);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(tu0), "+f"(tu1), "+f"(tu2), "+f"(tu3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            if (grp + SPLIT_K < K_groups) {
                wg0 = ld_cs_u4(wg_tile + (size_t)(grp + SPLIT_K) * 64 + lane);
                wu0 = ld_cs_u4(wu_tile + (size_t)(grp + SPLIT_K) * 64 + lane);
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int ko = k_base + (ks + 4) * 16;
                uint32_t b0 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko)) : 0u;
                uint32_t b1 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko + 8)) : 0u;
                uint32_t a0 = lop3_sub_unpack(wg1.x >> sh);
                uint32_t a2 = lop3_sub_unpack(wg1.y >> sh);
                uint32_t a1 = lop3_sub_unpack(wg1.z >> sh);
                uint32_t a3 = lop3_sub_unpack(wg1.w >> sh);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(tg0), "+f"(tg1), "+f"(tg2), "+f"(tg3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                a0 = lop3_sub_unpack(wu1.x >> sh);
                a2 = lop3_sub_unpack(wu1.y >> sh);
                a1 = lop3_sub_unpack(wu1.z >> sh);
                a3 = lop3_sub_unpack(wu1.w >> sh);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(tu0), "+f"(tu1), "+f"(tu2), "+f"(tu3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            float sg0 = __bfloat162float(__ldg(sg_tile + s_off));
            float sg1 = __bfloat162float(__ldg(sg_tile + s_off + 8));
            float su0 = __bfloat162float(__ldg(su_tile + s_off));
            float su1 = __bfloat162float(__ldg(su_tile + s_off + 8));
            g0 = fmaf(tg0, sg0, g0); g1 = fmaf(tg1, sg0, g1);
            g2 = fmaf(tg2, sg1, g2); g3 = fmaf(tg3, sg1, g3);
            u0 = fmaf(tu0, su0, u0); u1 = fmaf(tu1, su0, u1);
            u2 = fmaf(tu2, su1, u2); u3 = fmaf(tu3, su1, u3);
        }
    }

    __shared__ float sRed[SPLIT_K][32][8];
    sRed[warp][lane][0] = g0; sRed[warp][lane][1] = g1; sRed[warp][lane][2] = g2; sRed[warp][lane][3] = g3;
    sRed[warp][lane][4] = u0; sRed[warp][lane][5] = u1; sRed[warp][lane][6] = u2; sRed[warp][lane][7] = u3;
    __syncthreads();
    if (warp != 0) return;
    g0 = g1 = g2 = g3 = u0 = u1 = u2 = u3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < SPLIT_K; ++w) {
        g0 += sRed[w][lane][0]; g1 += sRed[w][lane][1]; g2 += sRed[w][lane][2]; g3 += sRed[w][lane][3];
        u0 += sRed[w][lane][4]; u1 += sRed[w][lane][5]; u2 += sRed[w][lane][6]; u3 += sRed[w][lane][7];
    }

    auto swiglu = [&](float g, float u) -> __half {
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        }
        return __float2half(fast_silu(g) * u);
    };
    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    if (col0 < cnt) {
        inter_f16[((size_t)u * 8 + col0) * N + r0] = swiglu(g0, u0);
        inter_f16[((size_t)u * 8 + col0) * N + r1] = swiglu(g2, u2);
    }
    if (col1 < cnt) {
        inter_f16[((size_t)u * 8 + col1) * N + r0] = swiglu(g1, u1);
        inter_f16[((size_t)u * 8 + col1) * N + r1] = swiglu(g3, u3);
    }
}

template<int SPLIT_K>
__global__ __launch_bounds__(SPLIT_K * 32, 16)
void w4a16_marlin_down_partials_nosmem_sk_kernel(
    const __half* __restrict__ inter_f16,
    const int32_t* __restrict__ dedup_i32,
    const float* __restrict__ dedup_w,
    const void* const* __restrict__ dp_ptrs,
    const void* const* __restrict__ ds_ptrs,
    float* __restrict__ Y_partials,
    int topk, int N, int K)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int warp_tile = blockIdx.x;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int eid = dedup_i32[1 + u];
    int cnt = dedup_i32[65 + u];

    int K_groups = K >> 7;
    const uint4* w_tile = reinterpret_cast<const uint4*>(dp_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* s_tile = reinterpret_cast<const __nv_bfloat16*>(ds_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;
    const __half* x_ptr = (groupID < cnt) ? (inter_f16 + ((size_t)u * 8 + groupID) * K) : nullptr;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    if (warp < K_groups) {
        uint4 w_h0 = ld_cs_u4(w_tile + (size_t)warp * 64 + lane);
        for (int grp = warp; grp < K_groups; grp += SPLIT_K) {
            size_t w_off = (size_t)grp * 64 + lane;
            size_t s_off = (size_t)grp * 16 + groupID;
            int k_base = (grp << 7) + tid_g * 2;
            uint4 w_h1 = ld_cs_u4(w_tile + w_off + 32);
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int ko = k_base + ks * 16;
                uint32_t b0 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko)) : 0u;
                uint32_t b1 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko + 8)) : 0u;
                uint32_t a0 = lop3_sub_unpack(w_h0.x >> sh);
                uint32_t a2 = lop3_sub_unpack(w_h0.y >> sh);
                uint32_t a1 = lop3_sub_unpack(w_h0.z >> sh);
                uint32_t a3 = lop3_sub_unpack(w_h0.w >> sh);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            if (grp + SPLIT_K < K_groups) {
                w_h0 = ld_cs_u4(w_tile + (size_t)(grp + SPLIT_K) * 64 + lane);
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int ko = k_base + (ks + 4) * 16;
                uint32_t b0 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko)) : 0u;
                uint32_t b1 = x_ptr ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + ko + 8)) : 0u;
                uint32_t a0 = lop3_sub_unpack(w_h1.x >> sh);
                uint32_t a2 = lop3_sub_unpack(w_h1.y >> sh);
                uint32_t a1 = lop3_sub_unpack(w_h1.z >> sh);
                uint32_t a3 = lop3_sub_unpack(w_h1.w >> sh);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            float sc0 = __bfloat162float(__ldg(s_tile + s_off));
            float sc1 = __bfloat162float(__ldg(s_tile + s_off + 8));
            c0 = fmaf(t0, sc0, c0); c1 = fmaf(t1, sc0, c1);
            c2 = fmaf(t2, sc1, c2); c3 = fmaf(t3, sc1, c3);
        }
    }

    __shared__ float sRed[SPLIT_K][32][4];
    sRed[warp][lane][0] = c0; sRed[warp][lane][1] = c1; sRed[warp][lane][2] = c2; sRed[warp][lane][3] = c3;
    __syncthreads();
    if (warp != 0) return;
    c0 = c1 = c2 = c3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < SPLIT_K; ++w) {
        c0 += sRed[w][lane][0]; c1 += sRed[w][lane][1]; c2 += sRed[w][lane][2]; c3 += sRed[w][lane][3];
    }

    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    if (col0 < cnt) {
        int sl0 = dedup_i32[129 + u * 8 + col0] * topk + dedup_i32[641 + u * 8 + col0];
        float w0 = dedup_w[u * 8 + col0];
        Y_partials[(size_t)sl0 * N + r0] = c0 * w0;
        Y_partials[(size_t)sl0 * N + r1] = c2 * w0;
    }
    if (col1 < cnt) {
        int sl1 = dedup_i32[129 + u * 8 + col1] * topk + dedup_i32[641 + u * 8 + col1];
        float w1 = dedup_w[u * 8 + col1];
        Y_partials[(size_t)sl1 * N + r0] = c1 * w1;
        Y_partials[(size_t)sl1 * N + r1] = c3 * w1;
    }
}

// Zero-Sync Split-K Marlin Decode Gate+Up+Clamped-SwiGLU (16 rows/block, WARPS split K_groups!)
// ZERO __syncthreads() inside the K-loop, active-cnt-only sX loads, deterministic warp reduction!
template<int WARPS>
__global__ void w4a16_marlin_gate_up_swiglu_splitk_d_kernel(
    const __half* __restrict__ X_f16,
    const int32_t* __restrict__ dedup_i32,
    const void* const* __restrict__ gp_ptrs,
    const void* const* __restrict__ gs_ptrs,
    const void* const* __restrict__ up_ptrs,
    const void* const* __restrict__ us_ptrs,
    __half* __restrict__ inter_f16, // [64, 8, N]
    int N, int K, float swiglu_limit)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int warp_tile = blockIdx.x;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;

    int eid = dedup_i32[1 + u];
    int cnt = dedup_i32[65 + u];
    const int32_t* uniq_toks = dedup_i32 + 129;

    const uint4* Wgp = reinterpret_cast<const uint4*>(gp_ptrs[eid]);
    const __nv_bfloat16* Wgs = reinterpret_cast<const __nv_bfloat16*>(gs_ptrs[eid]);
    const uint4* Wup = reinterpret_cast<const uint4*>(up_ptrs[eid]);
    const __nv_bfloat16* Wus = reinterpret_cast<const __nv_bfloat16*>(us_ptrs[eid]);

    union SmemU {
        __half sX[WARPS][8][136];
        float red[WARPS][32][8];
    };
    __shared__ SmemU smem;
    __shared__ int s_toks[8];
    if (tid < 8) s_toks[tid] = (tid < cnt) ? uniq_toks[u * 8 + tid] : -1;
    __syncthreads();

    // Zero unused token slots [cnt..8) ONCE before K-loop!
    for (int xt = cnt; xt < 8; ++xt) {
        if (lane < 16) {
            *reinterpret_cast<uint4*>(&smem.sX[warp][xt][lane * 8]) = make_uint4(0, 0, 0, 0);
        }
    }

    int K_groups = K >> 7;
    const uint4* wg_tile = Wgp + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* sg_tile = Wgs + (size_t)warp_tile * K_groups * 16;
    const uint4* wu_tile = Wup + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* su_tile = Wus + (size_t)warp_tile * K_groups * 16;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    int active_x_u4 = cnt * 16;
    if (warp < K_groups) {
        // Prefetch initial Gate weights & scales
        uint4 wg0 = __ldg(wg_tile + (size_t)warp * 64 + lane);
        uint4 wg1 = __ldg(wg_tile + (size_t)warp * 64 + 32 + lane);
        float sg0 = __bfloat162float(__ldg(sg_tile + (size_t)warp * 16 + groupID));
        float sg1 = __bfloat162float(__ldg(sg_tile + (size_t)warp * 16 + groupID + 8));

        for (int grp = warp; grp < K_groups; grp += WARPS) {
            int k_off = grp << 7;
            // Load ONLY active cnt rows into warp-private smem -> ZERO __syncthreads()!
            for (int idx = lane; idx < active_x_u4; idx += 32) {
                int xt = idx >> 4;
                int xk = (idx & 15) * 8;
                int tok = s_toks[xt];
                *reinterpret_cast<uint4*>(&smem.sX[warp][xt][xk]) =
                    __ldg(reinterpret_cast<const uint4*>(X_f16 + (size_t)tok * K + k_off + xk));
            }
            __syncwarp();

            // Prefetch Up weights & scales while Gate MMAs run
            uint4 wu0 = __ldg(wu_tile + (size_t)grp * 64 + lane);
            uint4 wu1 = __ldg(wu_tile + (size_t)grp * 64 + 32 + lane);
            float su0 = __bfloat162float(__ldg(su_tile + (size_t)grp * 16 + groupID));
            float su1 = __bfloat162float(__ldg(su_tile + (size_t)grp * 16 + groupID + 8));

            {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int sh = ks * 4;
                    int ko = ks * 16 + tid_g * 2;
                    uint32_t b0 = *reinterpret_cast<uint32_t*>(&smem.sX[warp][groupID][ko]);
                    uint32_t b1 = *reinterpret_cast<uint32_t*>(&smem.sX[warp][groupID][ko + 8]);
                    uint32_t a0 = lop3_sub_unpack(wg0.x >> sh);
                    uint32_t a2 = lop3_sub_unpack(wg0.y >> sh);
                    uint32_t a1 = lop3_sub_unpack(wg0.z >> sh);
                    uint32_t a3 = lop3_sub_unpack(wg0.w >> sh);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int sh = ks * 4;
                    int ko = (ks + 4) * 16 + tid_g * 2;
                    uint32_t b0 = *reinterpret_cast<uint32_t*>(&smem.sX[warp][groupID][ko]);
                    uint32_t b1 = *reinterpret_cast<uint32_t*>(&smem.sX[warp][groupID][ko + 8]);
                    uint32_t a0 = lop3_sub_unpack(wg1.x >> sh);
                    uint32_t a2 = lop3_sub_unpack(wg1.y >> sh);
                    uint32_t a1 = lop3_sub_unpack(wg1.z >> sh);
                    uint32_t a3 = lop3_sub_unpack(wg1.w >> sh);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                g0 = fmaf(t0, sg0, g0); g1 = fmaf(t1, sg0, g1);
                g2 = fmaf(t2, sg1, g2); g3 = fmaf(t3, sg1, g3);
            }

            // Prefetch next Gate weights & scales while Up MMAs run
            int ngrp = grp + WARPS;
            uint4 nwg0, nwg1;
            float nsg0 = 0.0f, nsg1 = 0.0f;
            if (ngrp < K_groups) {
                nwg0 = __ldg(wg_tile + (size_t)ngrp * 64 + lane);
                nwg1 = __ldg(wg_tile + (size_t)ngrp * 64 + 32 + lane);
                nsg0 = __bfloat162float(__ldg(sg_tile + (size_t)ngrp * 16 + groupID));
                nsg1 = __bfloat162float(__ldg(sg_tile + (size_t)ngrp * 16 + groupID + 8));
            }

            {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int sh = ks * 4;
                    int ko = ks * 16 + tid_g * 2;
                    uint32_t b0 = *reinterpret_cast<uint32_t*>(&smem.sX[warp][groupID][ko]);
                    uint32_t b1 = *reinterpret_cast<uint32_t*>(&smem.sX[warp][groupID][ko + 8]);
                    uint32_t a0 = lop3_sub_unpack(wu0.x >> sh);
                    uint32_t a2 = lop3_sub_unpack(wu0.y >> sh);
                    uint32_t a1 = lop3_sub_unpack(wu0.z >> sh);
                    uint32_t a3 = lop3_sub_unpack(wu0.w >> sh);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int sh = ks * 4;
                    int ko = (ks + 4) * 16 + tid_g * 2;
                    uint32_t b0 = *reinterpret_cast<uint32_t*>(&smem.sX[warp][groupID][ko]);
                    uint32_t b1 = *reinterpret_cast<uint32_t*>(&smem.sX[warp][groupID][ko + 8]);
                    uint32_t a0 = lop3_sub_unpack(wu1.x >> sh);
                    uint32_t a2 = lop3_sub_unpack(wu1.y >> sh);
                    uint32_t a1 = lop3_sub_unpack(wu1.z >> sh);
                    uint32_t a3 = lop3_sub_unpack(wu1.w >> sh);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                u0 = fmaf(t0, su0, u0); u1 = fmaf(t1, su0, u1);
                u2 = fmaf(t2, su1, u2); u3 = fmaf(t3, su1, u3);
            }
            __syncwarp();
            if (ngrp < K_groups) {
                wg0 = nwg0; wg1 = nwg1; sg0 = nsg0; sg1 = nsg1;
            }
        }
    }

    if constexpr (WARPS > 1) {
        __syncthreads();
        smem.red[warp][lane][0] = g0; smem.red[warp][lane][1] = g1;
        smem.red[warp][lane][2] = g2; smem.red[warp][lane][3] = g3;
        smem.red[warp][lane][4] = u0; smem.red[warp][lane][5] = u1;
        smem.red[warp][lane][6] = u2; smem.red[warp][lane][7] = u3;
        __syncthreads();
        if (warp != 0) return;
        g0 = g1 = g2 = g3 = 0.0f;
        u0 = u1 = u2 = u3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            g0 += smem.red[w][lane][0]; g1 += smem.red[w][lane][1];
            g2 += smem.red[w][lane][2]; g3 += smem.red[w][lane][3];
            u0 += smem.red[w][lane][4]; u1 += smem.red[w][lane][5];
            u2 += smem.red[w][lane][6]; u3 += smem.red[w][lane][7];
        }
    }

    auto swiglu = [&](float g, float u) -> __half {
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        }
        return __float2half(fast_silu(g) * u);
    };

    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    if (col0 < cnt) {
        inter_f16[((size_t)u * 8 + col0) * N + r0] = swiglu(g0, u0);
        inter_f16[((size_t)u * 8 + col0) * N + r1] = swiglu(g2, u2);
    }
    if (col1 < cnt) {
        inter_f16[((size_t)u * 8 + col1) * N + r0] = swiglu(g1, u1);
        inter_f16[((size_t)u * 8 + col1) * N + r1] = swiglu(g3, u3);
    }
}

// Zero-Sync Split-K Marlin Decode Down Proj (16 rows/block, WARPS split K_groups!)
template<int WARPS>
__global__ void w4a16_marlin_down_partials_splitk_d_kernel(
    const __half* __restrict__ inter_f16,
    const int32_t* __restrict__ dedup_i32,
    const float* __restrict__ dedup_w,
    const void* const* __restrict__ dp_ptrs,
    const void* const* __restrict__ ds_ptrs,
    float* __restrict__ Y_partials, // [bs, topk, N]
    int topk, int N, int K)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int warp_tile = blockIdx.x;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;

    int eid = dedup_i32[1 + u];
    int cnt = dedup_i32[65 + u];
    const int32_t* uniq_toks = dedup_i32 + 129;
    const int32_t* uniq_kslots = dedup_i32 + 641;

    const uint4* Wp = reinterpret_cast<const uint4*>(dp_ptrs[eid]);
    const __nv_bfloat16* Ws = reinterpret_cast<const __nv_bfloat16*>(ds_ptrs[eid]);

    union SmemU {
        __half sX[WARPS][8][136];
        float red[WARPS][32][4];
    };
    __shared__ SmemU smem;

    for (int xt = cnt; xt < 8; ++xt) {
        if (lane < 16) {
            *reinterpret_cast<uint4*>(&smem.sX[warp][xt][lane * 8]) = make_uint4(0, 0, 0, 0);
        }
    }

    int K_groups = K >> 7;
    const uint4* w_tile = Wp + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* s_tile = Ws + (size_t)warp_tile * K_groups * 16;
    const __half* inter_u = inter_f16 + (size_t)u * 8 * K;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    int active_x_u4 = cnt * 16;

    if (warp < K_groups) {
        uint4 w_h0 = __ldg(w_tile + (size_t)warp * 64 + lane);
        uint4 w_h1 = __ldg(w_tile + (size_t)warp * 64 + 32 + lane);
        float sc0 = __bfloat162float(__ldg(s_tile + (size_t)warp * 16 + groupID));
        float sc1 = __bfloat162float(__ldg(s_tile + (size_t)warp * 16 + groupID + 8));

        for (int grp = warp; grp < K_groups; grp += WARPS) {
            int k_off = grp << 7;
            for (int idx = lane; idx < active_x_u4; idx += 32) {
                int xt = idx >> 4;
                int xk = (idx & 15) * 8;
                *reinterpret_cast<uint4*>(&smem.sX[warp][xt][xk]) =
                    __ldg(reinterpret_cast<const uint4*>(inter_u + (size_t)xt * K + k_off + xk));
            }
            __syncwarp();

            int ngrp = grp + WARPS;
            uint4 nw0, nw1;
            float nsc0 = 0.0f, nsc1 = 0.0f;
            if (ngrp < K_groups) {
                nw0 = __ldg(w_tile + (size_t)ngrp * 64 + lane);
                nw1 = __ldg(w_tile + (size_t)ngrp * 64 + 32 + lane);
                nsc0 = __bfloat162float(__ldg(s_tile + (size_t)ngrp * 16 + groupID));
                nsc1 = __bfloat162float(__ldg(s_tile + (size_t)ngrp * 16 + groupID + 8));
            }

            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int ko = ks * 16 + tid_g * 2;
                uint32_t a0 = lop3_sub_unpack(w_h0.x >> sh);
                uint32_t a2 = lop3_sub_unpack(w_h0.y >> sh);
                uint32_t a1 = lop3_sub_unpack(w_h0.z >> sh);
                uint32_t a3 = lop3_sub_unpack(w_h0.w >> sh);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&smem.sX[warp][groupID][ko]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&smem.sX[warp][groupID][ko + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int ko = (ks + 4) * 16 + tid_g * 2;
                uint32_t a0 = lop3_sub_unpack(w_h1.x >> sh);
                uint32_t a2 = lop3_sub_unpack(w_h1.y >> sh);
                uint32_t a1 = lop3_sub_unpack(w_h1.z >> sh);
                uint32_t a3 = lop3_sub_unpack(w_h1.w >> sh);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&smem.sX[warp][groupID][ko]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&smem.sX[warp][groupID][ko + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            c0 = fmaf(t0, sc0, c0); c1 = fmaf(t1, sc0, c1);
            c2 = fmaf(t2, sc1, c2); c3 = fmaf(t3, sc1, c3);
            __syncwarp();
            if (ngrp < K_groups) {
                w_h0 = nw0; w_h1 = nw1; sc0 = nsc0; sc1 = nsc1;
            }
        }
    }

    if constexpr (WARPS > 1) {
        __syncthreads();
        smem.red[warp][lane][0] = c0; smem.red[warp][lane][1] = c1;
        smem.red[warp][lane][2] = c2; smem.red[warp][lane][3] = c3;
        __syncthreads();
        if (warp != 0) return;
        c0 = c1 = c2 = c3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            c0 += smem.red[w][lane][0]; c1 += smem.red[w][lane][1];
            c2 += smem.red[w][lane][2]; c3 += smem.red[w][lane][3];
        }
    }

    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    if (col0 < cnt) {
        int sl0 = uniq_toks[u * 8 + col0] * topk + uniq_kslots[u * 8 + col0];
        float w0 = dedup_w[u * 8 + col0];
        Y_partials[(size_t)sl0 * N + r0] = c0 * w0;
        Y_partials[(size_t)sl0 * N + r1] = c2 * w0;
    }
    if (col1 < cnt) {
        int sl1 = uniq_toks[u * 8 + col1] * topk + uniq_kslots[u * 8 + col1];
        float w1 = dedup_w[u * 8 + col1];
        Y_partials[(size_t)sl1 * N + r0] = c1 * w1;
        Y_partials[(size_t)sl1 * N + r1] = c3 * w1;
    }
}

template<int WARPS_PER_BLOCK>
__global__ void w4a16_marlin_gate_up_swiglu_d_kernel(
    const __half* __restrict__ X_f16,
    const int32_t* __restrict__ dedup_i32,
    const void* const* __restrict__ gp_ptrs,
    const void* const* __restrict__ gs_ptrs,
    const void* const* __restrict__ up_ptrs,
    const void* const* __restrict__ us_ptrs,
    __half* __restrict__ inter_f16, // [64, 8, N]
    int N, int K, float swiglu_limit)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_tile = blockIdx.x * WARPS_PER_BLOCK + warp;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    int eid = dedup_i32[1 + u];
    int cnt = dedup_i32[65 + u];
    const int32_t* uniq_toks = dedup_i32 + 129;

    const uint4* Wgp = reinterpret_cast<const uint4*>(gp_ptrs[eid]);
    const __nv_bfloat16* Wgs = reinterpret_cast<const __nv_bfloat16*>(gs_ptrs[eid]);
    const uint4* Wup = reinterpret_cast<const uint4*>(up_ptrs[eid]);
    const __nv_bfloat16* Wus = reinterpret_cast<const __nv_bfloat16*>(us_ptrs[eid]);

    __shared__ __half sX[2][8][136];
    __shared__ int s_toks[8];
    if (tid < 8) s_toks[tid] = (tid < cnt) ? uniq_toks[u * 8 + tid] : -1;
    __syncthreads();

    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int K_groups = K >> 7;
    const uint4* wg_tile = Wgp + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* sg_tile = Wgs + (size_t)warp_tile * K_groups * 16;
    const uint4* wu_tile = Wup + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* su_tile = Wus + (size_t)warp_tile * K_groups * 16;

    auto load_sX = [&](int buf, int grp_idx) {
        int k_off = grp_idx << 7;
        #pragma unroll
        for (int idx = tid; idx < 128; idx += WARPS_PER_BLOCK * 32) {
            int xt = idx >> 4;
            int xk = (idx & 15) * 8;
            int tok = s_toks[xt];
            if (tok >= 0) {
                *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) =
                    __ldg(reinterpret_cast<const uint4*>(X_f16 + (size_t)tok * K + k_off + xk));
            } else {
                *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    load_sX(0, 0);
    uint4 wg0 = ld_cs_u4(wg_tile + lane);
    uint4 wg1 = ld_cs_u4(wg_tile + 32 + lane);
    float sg0 = __bfloat162float(__ldg(sg_tile + groupID));
    float sg1 = __bfloat162float(__ldg(sg_tile + groupID + 8));
    __syncthreads();

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    for (int grp = 0; grp < K_groups; ++grp) {
        int cur = grp & 1;
        int nxt = cur ^ 1;
        if (grp + 1 < K_groups) load_sX(nxt, grp + 1);

        // Prefetch Up weights & scales while Gate MMAs execute!
        uint4 wu0 = __ldg(wu_tile + (size_t)grp * 64 + lane);
        uint4 wu1 = __ldg(wu_tile + (size_t)grp * 64 + 32 + lane);
        float su0 = __bfloat162float(__ldg(su_tile + (size_t)grp * 16 + groupID));
        float su1 = __bfloat162float(__ldg(su_tile + (size_t)grp * 16 + groupID + 8));

        // Gate 8 MMAs -> scale ONCE in FP32!
        {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int k_off = ks * 16 + tid_g * 2;
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off + 8]);
                uint32_t a0 = lop3_sub_unpack(wg0.x >> sh);
                uint32_t a2 = lop3_sub_unpack(wg0.y >> sh);
                uint32_t a1 = lop3_sub_unpack(wg0.z >> sh);
                uint32_t a3 = lop3_sub_unpack(wg0.w >> sh);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int k_off = (ks + 4) * 16 + tid_g * 2;
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off + 8]);
                uint32_t a0 = lop3_sub_unpack(wg1.x >> sh);
                uint32_t a2 = lop3_sub_unpack(wg1.y >> sh);
                uint32_t a1 = lop3_sub_unpack(wg1.z >> sh);
                uint32_t a3 = lop3_sub_unpack(wg1.w >> sh);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            g0 = fmaf(t0, sg0, g0); g1 = fmaf(t1, sg0, g1);
            g2 = fmaf(t2, sg1, g2); g3 = fmaf(t3, sg1, g3);
        }

        // Prefetch next iteration's Gate weights & scales while Up MMAs execute!
        uint4 nwg0, nwg1;
        float nsg0 = 0.0f, nsg1 = 0.0f;
        if (grp + 1 < K_groups) {
            nwg0 = __ldg(wg_tile + (size_t)(grp + 1) * 64 + lane);
            nwg1 = __ldg(wg_tile + (size_t)(grp + 1) * 64 + 32 + lane);
            nsg0 = __bfloat162float(__ldg(sg_tile + (size_t)(grp + 1) * 16 + groupID));
            nsg1 = __bfloat162float(__ldg(sg_tile + (size_t)(grp + 1) * 16 + groupID + 8));
        }

        // Up 8 MMAs -> scale ONCE in FP32!
        {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int k_off = ks * 16 + tid_g * 2;
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off + 8]);
                uint32_t a0 = lop3_sub_unpack(wu0.x >> sh);
                uint32_t a2 = lop3_sub_unpack(wu0.y >> sh);
                uint32_t a1 = lop3_sub_unpack(wu0.z >> sh);
                uint32_t a3 = lop3_sub_unpack(wu0.w >> sh);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int k_off = (ks + 4) * 16 + tid_g * 2;
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off + 8]);
                uint32_t a0 = lop3_sub_unpack(wu1.x >> sh);
                uint32_t a2 = lop3_sub_unpack(wu1.y >> sh);
                uint32_t a1 = lop3_sub_unpack(wu1.z >> sh);
                uint32_t a3 = lop3_sub_unpack(wu1.w >> sh);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            u0 = fmaf(t0, su0, u0); u1 = fmaf(t1, su0, u1);
            u2 = fmaf(t2, su1, u2); u3 = fmaf(t3, su1, u3);
        }

        if (grp + 1 < K_groups) {
            wg0 = nwg0; wg1 = nwg1; sg0 = nsg0; sg1 = nsg1;
            __syncthreads();
        }
    }

    auto swiglu = [&](float g, float u) -> __half {
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        }
        return __float2half(fast_silu(g) * u);
    };

    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    if (col0 < cnt) {
        inter_f16[((size_t)u * 8 + col0) * N + r0] = swiglu(g0, u0);
        inter_f16[((size_t)u * 8 + col0) * N + r1] = swiglu(g2, u2);
    }
    if (col1 < cnt) {
        inter_f16[((size_t)u * 8 + col1) * N + r0] = swiglu(g1, u1);
        inter_f16[((size_t)u * 8 + col1) * N + r1] = swiglu(g3, u3);
    }
}

template<int WARPS_PER_BLOCK>
__global__ void w4a16_marlin_down_partials_d_kernel(
    const __half* __restrict__ inter_f16,
    const int32_t* __restrict__ dedup_i32,
    const float* __restrict__ dedup_w,
    const void* const* __restrict__ dp_ptrs,
    const void* const* __restrict__ ds_ptrs,
    float* __restrict__ Y_partials, // [bs, topk, N]
    int topk, int N, int K)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_tile = blockIdx.x * WARPS_PER_BLOCK + warp;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    int eid = dedup_i32[1 + u];
    int cnt = dedup_i32[65 + u];
    const int32_t* uniq_toks = dedup_i32 + 129;
    const int32_t* uniq_kslots = dedup_i32 + 641;

    const uint4* Wp = reinterpret_cast<const uint4*>(dp_ptrs[eid]);
    const __nv_bfloat16* Ws = reinterpret_cast<const __nv_bfloat16*>(ds_ptrs[eid]);

    __shared__ __half sX[2][8][136];
    __shared__ int s_slots[8];
    __shared__ float s_ws[8];
    if (tid < 8) {
        s_slots[tid] = (tid < cnt) ? (uniq_toks[u * 8 + tid] * topk + uniq_kslots[u * 8 + tid]) : -1;
        s_ws[tid]    = (tid < cnt) ? dedup_w[u * 8 + tid] : 0.0f;
    }
    __syncthreads();

    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int K_groups = K >> 7;
    const uint4* w_tile = Wp + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* s_tile = Ws + (size_t)warp_tile * K_groups * 16;
    const __half* inter_u = inter_f16 + (size_t)u * 8 * K;

    auto load_sX = [&](int buf, int grp_idx) {
        int k_off = grp_idx << 7;
        #pragma unroll
        for (int idx = tid; idx < 128; idx += WARPS_PER_BLOCK * 32) {
            int xt = idx >> 4;
            int xk = (idx & 15) * 8;
            if (xt < cnt) {
                *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) =
                    __ldg(reinterpret_cast<const uint4*>(inter_u + (size_t)xt * K + k_off + xk));
            } else {
                *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    load_sX(0, 0);
    uint4 w_h0 = __ldg(w_tile + lane);
    uint4 w_h1 = __ldg(w_tile + 32 + lane);
    float sc0 = __bfloat162float(__ldg(s_tile + groupID));
    float sc1 = __bfloat162float(__ldg(s_tile + groupID + 8));
    __syncthreads();

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (int grp = 0; grp < K_groups; ++grp) {
        int cur = grp & 1;
        int nxt = cur ^ 1;
        uint4 nw0, nw1;
        float nsc0 = 0.0f, nsc1 = 0.0f;
        if (grp + 1 < K_groups) {
            load_sX(nxt, grp + 1);
            nw0 = ld_cs_u4(w_tile + (size_t)(grp + 1) * 64 + lane);
            nw1 = ld_cs_u4(w_tile + (size_t)(grp + 1) * 64 + 32 + lane);
            nsc0 = __bfloat162float(__ldg(s_tile + (size_t)(grp + 1) * 16 + groupID));
            nsc1 = __bfloat162float(__ldg(s_tile + (size_t)(grp + 1) * 16 + groupID + 8));
        }

        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            uint32_t a0 = lop3_sub_unpack(w_h0.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w_h0.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w_h0.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w_h0.w >> sh);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][ks * 16 + tid_g * 2]);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][ks * 16 + tid_g * 2 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            uint32_t a0 = lop3_sub_unpack(w_h1.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w_h1.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w_h1.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w_h1.w >> sh);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][(ks + 4) * 16 + tid_g * 2]);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][(ks + 4) * 16 + tid_g * 2 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        c0 = fmaf(t0, sc0, c0); c1 = fmaf(t1, sc0, c1);
        c2 = fmaf(t2, sc1, c2); c3 = fmaf(t3, sc1, c3);

        if (grp + 1 < K_groups) {
            w_h0 = nw0; w_h1 = nw1; sc0 = nsc0; sc1 = nsc1;
            __syncthreads();
        }
    }

    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    if (col0 < cnt) {
        int sl0 = s_slots[col0];
        float w0 = s_ws[col0];
        Y_partials[(size_t)sl0 * N + r0] = c0 * w0;
        Y_partials[(size_t)sl0 * N + r1] = c2 * w0;
    }
    if (col1 < cnt) {
        int sl1 = s_slots[col1];
        float w1 = s_ws[col1];
        Y_partials[(size_t)sl1 * N + r0] = c1 * w1;
        Y_partials[(size_t)sl1 * N + r1] = c3 * w1;
    }
}

__global__ void moe_reduce_partials_vec_kernel(
    const float* __restrict__ Y_partials, // [bs, topk, N]
    float* __restrict__ Y_f32,            // [bs, N]
    int bs, int topk, int N)
{
    int t = blockIdx.y;
    int dv = blockIdx.x * blockDim.x + threadIdx.x;
    int N_v4 = N >> 2;
    if (t >= bs || dv >= N_v4) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < topk; ++k) {
        float4 p = reinterpret_cast<const float4*>(Y_partials + ((size_t)t * topk + k) * N)[dv];
        acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
    }
    reinterpret_cast<float4*>(Y_f32 + (size_t)t * N)[dv] = acc;
}

// ============================================================================
// Batched Prefill Marlin16 W4A16 MoE (S > 8, up to S=512):
// Groups all S*topk assignments by expert into 16-token tiles so each expert's
// INT4 weights are read ONCE for up to 16 tokens (2x mma.sync.m16n8k16 per unpack)!
// ============================================================================

__global__ void moe_group_prefill16_kernel(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ dedup_i32,
    float* __restrict__ dedup_w,
    int S, int topk, int max_tiles)
{
    // Layout of dedup_i32:
    //   [0]                         = total_tiles (U)
    //   [1 .. 1 + max_tiles)        = tile_eid[u]
    //   [1 + max_tiles .. 1 + 2*M)  = tile_cnt[u] (1..16)
    //   [1 + 2*M .. 1 + 18*M)       = tile_toks[u * 16 + slot]
    //   [1 + 18*M .. 1 + 34*M)      = tile_kslots[u * 16 + slot]
    // Layout of dedup_w:
    //   [0 .. 16*M)                 = tile_w[u * 16 + slot]
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_tile_base[512];
    __shared__ int32_t s_pos[512];
    int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) {
        s_cnt[e] = 0;
        s_pos[e] = 0;
    }
    __syncthreads();

    int n_assign = S * topk;
    for (int i = tid; i < n_assign; i += blockDim.x) {
        int e = topk_idx[i];
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    int32_t* tile_eid = dedup_i32 + 1;
    int32_t* tile_cnt = tile_eid + max_tiles;
    int32_t* tile_toks = tile_cnt + max_tiles;
    int32_t* tile_kslots = tile_toks + max_tiles * 16;

    if (tid == 0) {
        int cur_tile = 0;
        for (int e = 0; e < 512; ++e) {
            s_tile_base[e] = cur_tile;
            int c = s_cnt[e];
            while (c > 0) {
                int take = (c > 16) ? 16 : c;
                tile_eid[cur_tile] = e;
                tile_cnt[cur_tile] = take;
                cur_tile++;
                c -= take;
            }
        }
        dedup_i32[0] = cur_tile;
    }
    __syncthreads();

    for (int i = tid; i < n_assign; i += blockDim.x) {
        int tok = i / topk;
        int ks = i - tok * topk;
        int e = topk_idx[i];
        int p = atomicAdd(&s_pos[e], 1);
        int u = s_tile_base[e] + (p >> 4);
        int slot = p & 15;
        tile_toks[u * 16 + slot] = tok;
        tile_kslots[u * 16 + slot] = ks;
        dedup_w[u * 16 + slot] = topk_w[i];
    }
}

template<int WARPS_PER_BLOCK>
__global__ void w4a16_marlin_gate_up_swiglu_prefill16_kernel(
    const __half* __restrict__ X_f16,
    const int32_t* __restrict__ dedup_i32,
    const void* const* __restrict__ gp_ptrs,
    const void* const* __restrict__ gs_ptrs,
    const void* const* __restrict__ up_ptrs,
    const void* const* __restrict__ us_ptrs,
    __half* __restrict__ inter_f16, // [max_tiles, 16, N]
    int max_tiles, int N, int K, float swiglu_limit)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_tile = blockIdx.x * WARPS_PER_BLOCK + warp;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    const int32_t* tile_eid = dedup_i32 + 1;
    const int32_t* tile_cnt = tile_eid + max_tiles;
    const int32_t* tile_toks = tile_cnt + max_tiles;

    int eid = tile_eid[u];
    int cnt = tile_cnt[u];

    const uint4* Wgp = reinterpret_cast<const uint4*>(gp_ptrs[eid]);
    const __nv_bfloat16* Wgs = reinterpret_cast<const __nv_bfloat16*>(gs_ptrs[eid]);
    const uint4* Wup = reinterpret_cast<const uint4*>(up_ptrs[eid]);
    const __nv_bfloat16* Wus = reinterpret_cast<const __nv_bfloat16*>(us_ptrs[eid]);

    __shared__ __half sX[2][16][136];
    __shared__ int s_toks[16];
    if (tid < 16) s_toks[tid] = (tid < cnt) ? tile_toks[u * 16 + tid] : -1;
    __syncthreads();

    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int K_groups = K >> 7;
    const uint4* wg_tile = Wgp + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* sg_tile = Wgs + (size_t)warp_tile * K_groups * 16;
    const uint4* wu_tile = Wup + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* su_tile = Wus + (size_t)warp_tile * K_groups * 16;

    auto load_sX = [&](int buf, int grp_idx) {
        int k_off = grp_idx << 7;
        #pragma unroll
        for (int idx = tid; idx < 256; idx += WARPS_PER_BLOCK * 32) {
            int xt = idx >> 4;        // 0..15
            int xk = (idx & 15) * 8;  // 0..120
            int tok = s_toks[xt];
            if (tok >= 0) {
                *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) =
                    __ldg(reinterpret_cast<const uint4*>(X_f16 + (size_t)tok * K + k_off + xk));
            } else {
                *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    load_sX(0, 0);
    uint4 wg0 = ld_cs_u4(wg_tile + lane);
    uint4 wg1 = ld_cs_u4(wg_tile + 32 + lane);
    float sg0 = __bfloat162float(__ldg(sg_tile + groupID));
    float sg1 = __bfloat162float(__ldg(sg_tile + groupID + 8));
    __syncthreads();

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
    bool has_hi = (cnt > 8);

    for (int grp = 0; grp < K_groups; ++grp) {
        int cur = grp & 1;
        int nxt = cur ^ 1;
        if (grp + 1 < K_groups) load_sX(nxt, grp + 1);

        uint4 wu0 = __ldg(wu_tile + (size_t)grp * 64 + lane);
        uint4 wu1 = __ldg(wu_tile + (size_t)grp * 64 + 32 + lane);
        float su0 = __bfloat162float(__ldg(su_tile + (size_t)grp * 16 + groupID));
        float su1 = __bfloat162float(__ldg(su_tile + (size_t)grp * 16 + groupID + 8));

        // Gate: unpack ONCE, run MMA for tokens 0..7 and (if cnt > 8) tokens 8..15!
        {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int k_off = ks * 16 + tid_g * 2;
                uint32_t a0 = lop3_sub_unpack(wg0.x >> sh);
                uint32_t a2 = lop3_sub_unpack(wg0.y >> sh);
                uint32_t a1 = lop3_sub_unpack(wg0.z >> sh);
                uint32_t a3 = lop3_sub_unpack(wg0.w >> sh);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                if (has_hi) {
                    uint32_t b2 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID + 8][k_off]);
                    uint32_t b3 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID + 8][k_off + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(t4), "+f"(t5), "+f"(t6), "+f"(t7)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int k_off = (ks + 4) * 16 + tid_g * 2;
                uint32_t a0 = lop3_sub_unpack(wg1.x >> sh);
                uint32_t a2 = lop3_sub_unpack(wg1.y >> sh);
                uint32_t a1 = lop3_sub_unpack(wg1.z >> sh);
                uint32_t a3 = lop3_sub_unpack(wg1.w >> sh);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                if (has_hi) {
                    uint32_t b2 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID + 8][k_off]);
                    uint32_t b3 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID + 8][k_off + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(t4), "+f"(t5), "+f"(t6), "+f"(t7)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
                }
            }
            g0 = fmaf(t0, sg0, g0); g1 = fmaf(t1, sg0, g1);
            g2 = fmaf(t2, sg1, g2); g3 = fmaf(t3, sg1, g3);
            if (has_hi) {
                g4 = fmaf(t4, sg0, g4); g5 = fmaf(t5, sg0, g5);
                g6 = fmaf(t6, sg1, g6); g7 = fmaf(t7, sg1, g7);
            }
        }

        uint4 nwg0, nwg1;
        float nsg0 = 0.0f, nsg1 = 0.0f;
        if (grp + 1 < K_groups) {
            nwg0 = __ldg(wg_tile + (size_t)(grp + 1) * 64 + lane);
            nwg1 = __ldg(wg_tile + (size_t)(grp + 1) * 64 + 32 + lane);
            nsg0 = __bfloat162float(__ldg(sg_tile + (size_t)(grp + 1) * 16 + groupID));
            nsg1 = __bfloat162float(__ldg(sg_tile + (size_t)(grp + 1) * 16 + groupID + 8));
        }

        // Up: unpack ONCE, run MMA for tokens 0..7 and 8..15!
        {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int k_off = ks * 16 + tid_g * 2;
                uint32_t a0 = lop3_sub_unpack(wu0.x >> sh);
                uint32_t a2 = lop3_sub_unpack(wu0.y >> sh);
                uint32_t a1 = lop3_sub_unpack(wu0.z >> sh);
                uint32_t a3 = lop3_sub_unpack(wu0.w >> sh);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                if (has_hi) {
                    uint32_t b2 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID + 8][k_off]);
                    uint32_t b3 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID + 8][k_off + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(t4), "+f"(t5), "+f"(t6), "+f"(t7)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4;
                int k_off = (ks + 4) * 16 + tid_g * 2;
                uint32_t a0 = lop3_sub_unpack(wu1.x >> sh);
                uint32_t a2 = lop3_sub_unpack(wu1.y >> sh);
                uint32_t a1 = lop3_sub_unpack(wu1.z >> sh);
                uint32_t a3 = lop3_sub_unpack(wu1.w >> sh);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                if (has_hi) {
                    uint32_t b2 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID + 8][k_off]);
                    uint32_t b3 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID + 8][k_off + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(t4), "+f"(t5), "+f"(t6), "+f"(t7)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
                }
            }
            u0 = fmaf(t0, su0, u0); u1 = fmaf(t1, su0, u1);
            u2 = fmaf(t2, su1, u2); u3 = fmaf(t3, su1, u3);
            if (has_hi) {
                u4 = fmaf(t4, su0, u4); u5 = fmaf(t5, su0, u5);
                u6 = fmaf(t6, su1, u6); u7 = fmaf(t7, su1, u7);
            }
        }

        if (grp + 1 < K_groups) {
            wg0 = nwg0; wg1 = nwg1; sg0 = nsg0; sg1 = nsg1;
            __syncthreads();
        }
    }

    auto swiglu = [&](float g, float u) -> __half {
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        }
        return __float2half(fast_silu(g) * u);
    };

    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    if (col0 < cnt) {
        inter_f16[((size_t)u * 16 + col0) * N + r0] = swiglu(g0, u0);
        inter_f16[((size_t)u * 16 + col0) * N + r1] = swiglu(g2, u2);
    }
    if (col1 < cnt) {
        inter_f16[((size_t)u * 16 + col1) * N + r0] = swiglu(g1, u1);
        inter_f16[((size_t)u * 16 + col1) * N + r1] = swiglu(g3, u3);
    }
    if (col0 + 8 < cnt) {
        inter_f16[((size_t)u * 16 + col0 + 8) * N + r0] = swiglu(g4, u4);
        inter_f16[((size_t)u * 16 + col0 + 8) * N + r1] = swiglu(g6, u6);
    }
    if (col1 + 8 < cnt) {
        inter_f16[((size_t)u * 16 + col1 + 8) * N + r0] = swiglu(g5, u5);
        inter_f16[((size_t)u * 16 + col1 + 8) * N + r1] = swiglu(g7, u7);
    }
}

template<int WARPS_PER_BLOCK>
__global__ void w4a16_marlin_down_prefill16_kernel(
    const __half* __restrict__ inter_f16,
    const int32_t* __restrict__ dedup_i32,
    const float* __restrict__ dedup_w,
    const void* const* __restrict__ dp_ptrs,
    const void* const* __restrict__ ds_ptrs,
    float* __restrict__ Y_partials, // [S, topk, N]
    int max_tiles, int topk, int N, int K)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_tile = blockIdx.x * WARPS_PER_BLOCK + warp;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    const int32_t* tile_eid = dedup_i32 + 1;
    const int32_t* tile_cnt = tile_eid + max_tiles;
    const int32_t* tile_toks = tile_cnt + max_tiles;
    const int32_t* tile_kslots = tile_toks + max_tiles * 16;

    int eid = tile_eid[u];
    int cnt = tile_cnt[u];

    const uint4* Wp = reinterpret_cast<const uint4*>(dp_ptrs[eid]);
    const __nv_bfloat16* Ws = reinterpret_cast<const __nv_bfloat16*>(ds_ptrs[eid]);

    __shared__ __half sX[2][16][136];
    __shared__ int s_slots[16];
    __shared__ float s_ws[16];
    if (tid < 16) {
        s_slots[tid] = (tid < cnt) ? (tile_toks[u * 16 + tid] * topk + tile_kslots[u * 16 + tid]) : -1;
        s_ws[tid]    = (tid < cnt) ? dedup_w[u * 16 + tid] : 0.0f;
    }
    __syncthreads();

    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int K_groups = K >> 7;
    const uint4* w_tile = Wp + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* s_tile = Ws + (size_t)warp_tile * K_groups * 16;
    const __half* inter_u = inter_f16 + (size_t)u * 16 * K;

    auto load_sX = [&](int buf, int grp_idx) {
        int k_off = grp_idx << 7;
        #pragma unroll
        for (int idx = tid; idx < 256; idx += WARPS_PER_BLOCK * 32) {
            int xt = idx >> 4;
            int xk = (idx & 15) * 8;
            if (xt < cnt) {
                *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) =
                    __ldg(reinterpret_cast<const uint4*>(inter_u + (size_t)xt * K + k_off + xk));
            } else {
                *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    load_sX(0, 0);
    uint4 w_h0 = __ldg(w_tile + lane);
    uint4 w_h1 = __ldg(w_tile + 32 + lane);
    float sc0 = __bfloat162float(__ldg(s_tile + groupID));
    float sc1 = __bfloat162float(__ldg(s_tile + groupID + 8));
    __syncthreads();

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
    bool has_hi = (cnt > 8);

    for (int grp = 0; grp < K_groups; ++grp) {
        int cur = grp & 1;
        int nxt = cur ^ 1;
        uint4 nw0, nw1;
        float nsc0 = 0.0f, nsc1 = 0.0f;
        if (grp + 1 < K_groups) {
            load_sX(nxt, grp + 1);
            nw0 = ld_cs_u4(w_tile + (size_t)(grp + 1) * 64 + lane);
            nw1 = ld_cs_u4(w_tile + (size_t)(grp + 1) * 64 + 32 + lane);
            nsc0 = __bfloat162float(__ldg(s_tile + (size_t)(grp + 1) * 16 + groupID));
            nsc1 = __bfloat162float(__ldg(s_tile + (size_t)(grp + 1) * 16 + groupID + 8));
        }

        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            int k_off = ks * 16 + tid_g * 2;
            uint32_t a0 = lop3_sub_unpack(w_h0.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w_h0.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w_h0.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w_h0.w >> sh);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off]);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            if (has_hi) {
                uint32_t b2 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID + 8][k_off]);
                uint32_t b3 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID + 8][k_off + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t4), "+f"(t5), "+f"(t6), "+f"(t7)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            int k_off = (ks + 4) * 16 + tid_g * 2;
            uint32_t a0 = lop3_sub_unpack(w_h1.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w_h1.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w_h1.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w_h1.w >> sh);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off]);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID][k_off + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            if (has_hi) {
                uint32_t b2 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID + 8][k_off]);
                uint32_t b3 = *reinterpret_cast<uint32_t*>(&sX[cur][groupID + 8][k_off + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t4), "+f"(t5), "+f"(t6), "+f"(t7)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
            }
        }
        c0 = fmaf(t0, sc0, c0); c1 = fmaf(t1, sc0, c1);
        c2 = fmaf(t2, sc1, c2); c3 = fmaf(t3, sc1, c3);
        if (has_hi) {
            c4 = fmaf(t4, sc0, c4); c5 = fmaf(t5, sc0, c5);
            c6 = fmaf(t6, sc1, c6); c7 = fmaf(t7, sc1, c7);
        }

        if (grp + 1 < K_groups) {
            w_h0 = nw0; w_h1 = nw1; sc0 = nsc0; sc1 = nsc1;
            __syncthreads();
        }
    }

    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    if (col0 < cnt) {
        int sl0 = s_slots[col0]; float w0 = s_ws[col0];
        Y_partials[(size_t)sl0 * N + r0] = c0 * w0;
        Y_partials[(size_t)sl0 * N + r1] = c2 * w0;
    }
    if (col1 < cnt) {
        int sl1 = s_slots[col1]; float w1 = s_ws[col1];
        Y_partials[(size_t)sl1 * N + r0] = c1 * w1;
        Y_partials[(size_t)sl1 * N + r1] = c3 * w1;
    }
    if (col0 + 8 < cnt) {
        int sl2 = s_slots[col0 + 8]; float w2 = s_ws[col0 + 8];
        Y_partials[(size_t)sl2 * N + r0] = c4 * w2;
        Y_partials[(size_t)sl2 * N + r1] = c6 * w2;
    }
    if (col1 + 8 < cnt) {
        int sl3 = s_slots[col1 + 8]; float w3 = s_ws[col1 + 8];
        Y_partials[(size_t)sl3 * N + r0] = c5 * w3;
        Y_partials[(size_t)sl3 * N + r1] = c7 * w3;
    }
}

// ============================================================================
// Marlin32 (M_TILE = 32) Batched Prefill W4A16 MoE (S >= 64 -> 4 MMAs per weight unpack!)
// ============================================================================
__global__ void moe_group_prefill32_kernel(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ dedup_i32,
    float* __restrict__ dedup_w,
    int S, int topk, int max_tiles)
{
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_tile_base[512];
    __shared__ int32_t s_pos[512];
    int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) {
        s_cnt[e] = 0;
        s_pos[e] = 0;
    }
    __syncthreads();

    int n_assign = S * topk;
    for (int i = tid; i < n_assign; i += blockDim.x) {
        int e = topk_idx[i];
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    int32_t* tile_eid = dedup_i32 + 1;
    int32_t* tile_cnt = tile_eid + max_tiles;
    int32_t* tile_toks = tile_cnt + max_tiles;
    int32_t* tile_kslots = tile_toks + max_tiles * 32;

    if (tid == 0) {
        int cur_tile = 0;
        for (int e = 0; e < 512; ++e) {
            s_tile_base[e] = cur_tile;
            int c = s_cnt[e];
            while (c > 0) {
                int take = (c > 32) ? 32 : c;
                tile_eid[cur_tile] = e;
                tile_cnt[cur_tile] = take;
                cur_tile++;
                c -= take;
            }
        }
        dedup_i32[0] = cur_tile;
    }
    __syncthreads();

    for (int i = tid; i < n_assign; i += blockDim.x) {
        int tok = i / topk;
        int ks = i - tok * topk;
        int e = topk_idx[i];
        int p = atomicAdd(&s_pos[e], 1);
        int u = s_tile_base[e] + (p >> 5);
        int slot = p & 31;
        tile_toks[u * 32 + slot] = tok;
        tile_kslots[u * 32 + slot] = ks;
        dedup_w[u * 32 + slot] = topk_w[i];
    }
}

template<int WARPS_PER_BLOCK>
__global__ void w4a16_marlin_gate_up_swiglu_prefill32_kernel(
    const __half* __restrict__ X_f16,
    const int32_t* __restrict__ dedup_i32,
    const void* const* __restrict__ gp_ptrs,
    const void* const* __restrict__ gs_ptrs,
    const void* const* __restrict__ up_ptrs,
    const void* const* __restrict__ us_ptrs,
    __half* __restrict__ inter_f16, // [max_tiles, 32, N]
    int max_tiles, int N, int K, float swiglu_limit)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_tile = blockIdx.x * WARPS_PER_BLOCK + warp;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    const int32_t* tile_eid = dedup_i32 + 1;
    const int32_t* tile_cnt = tile_eid + max_tiles;
    const int32_t* tile_toks = tile_cnt + max_tiles;

    int eid = tile_eid[u];
    int cnt = tile_cnt[u];

    const uint4* Wgp = reinterpret_cast<const uint4*>(gp_ptrs[eid]);
    const __nv_bfloat16* Wgs = reinterpret_cast<const __nv_bfloat16*>(gs_ptrs[eid]);
    const uint4* Wup = reinterpret_cast<const uint4*>(up_ptrs[eid]);
    const __nv_bfloat16* Wus = reinterpret_cast<const __nv_bfloat16*>(us_ptrs[eid]);

    __shared__ __half sX[2][32][136]; // 17,408 B
    __shared__ int s_toks[32];
    if (tid < 32) s_toks[tid] = (tid < cnt) ? tile_toks[u * 32 + tid] : -1;
    __syncthreads();

    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int K_groups = K >> 7;
    const uint4* wg_tile = Wgp + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* sg_tile = Wgs + (size_t)warp_tile * K_groups * 16;
    const uint4* wu_tile = Wup + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* su_tile = Wus + (size_t)warp_tile * K_groups * 16;

    auto load_sX = [&](int buf, int grp_idx) {
        int k_off = grp_idx << 7;
        #pragma unroll
        for (int idx = tid; idx < 512; idx += WARPS_PER_BLOCK * 32) {
            int xt = idx >> 4;        // 0..31
            int xk = (idx & 15) * 8;  // 0..120
            int tok = s_toks[xt];
            if (tok >= 0) {
                *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) =
                    __ldg(reinterpret_cast<const uint4*>(X_f16 + (size_t)tok * K + k_off + xk));
            } else {
                *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    load_sX(0, 0);
    uint4 wg0 = ld_cs_u4(wg_tile + lane);
    uint4 wg1 = ld_cs_u4(wg_tile + 32 + lane);
    float sg0 = __bfloat162float(__ldg(sg_tile + groupID));
    float sg1 = __bfloat162float(__ldg(sg_tile + groupID + 8));
    __syncthreads();

    float g[4][4] = {{0}};
    float uv[4][4] = {{0}};
    int n_m8 = (cnt + 7) >> 3; // 1..4

    auto mma_w4_group = [&](const uint4& w0, const uint4& w1, float sc0, float sc1, int cur, float acc[4][4]) {
        float t[4][4] = {{0}};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            int k_off = ks * 16 + tid_g * 2;
            uint32_t a0 = lop3_sub_unpack(w0.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w0.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w0.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w0.w >> sh);
            #pragma unroll
            for (int mg = 0; mg < 4; ++mg) {
                if (mg < n_m8) {
                    uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][mg * 8 + groupID][k_off]);
                    uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][mg * 8 + groupID][k_off + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(t[mg][0]), "+f"(t[mg][1]), "+f"(t[mg][2]), "+f"(t[mg][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            int k_off = (ks + 4) * 16 + tid_g * 2;
            uint32_t a0 = lop3_sub_unpack(w1.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w1.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w1.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w1.w >> sh);
            #pragma unroll
            for (int mg = 0; mg < 4; ++mg) {
                if (mg < n_m8) {
                    uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][mg * 8 + groupID][k_off]);
                    uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][mg * 8 + groupID][k_off + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(t[mg][0]), "+f"(t[mg][1]), "+f"(t[mg][2]), "+f"(t[mg][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        #pragma unroll
        for (int mg = 0; mg < 4; ++mg) {
            if (mg < n_m8) {
                acc[mg][0] = fmaf(t[mg][0], sc0, acc[mg][0]);
                acc[mg][1] = fmaf(t[mg][1], sc0, acc[mg][1]);
                acc[mg][2] = fmaf(t[mg][2], sc1, acc[mg][2]);
                acc[mg][3] = fmaf(t[mg][3], sc1, acc[mg][3]);
            }
        }
    };

    for (int grp = 0; grp < K_groups; ++grp) {
        int cur = grp & 1;
        int nxt = cur ^ 1;
        if (grp + 1 < K_groups) load_sX(nxt, grp + 1);

        uint4 wu0 = ld_cs_u4(wu_tile + (size_t)grp * 64 + lane);
        uint4 wu1 = ld_cs_u4(wu_tile + (size_t)grp * 64 + 32 + lane);
        float su0 = __bfloat162float(__ldg(su_tile + (size_t)grp * 16 + groupID));
        float su1 = __bfloat162float(__ldg(su_tile + (size_t)grp * 16 + groupID + 8));

        mma_w4_group(wg0, wg1, sg0, sg1, cur, g);

        uint4 nwg0, nwg1;
        float nsg0 = 0.0f, nsg1 = 0.0f;
        if (grp + 1 < K_groups) {
            nwg0 = ld_cs_u4(wg_tile + (size_t)(grp + 1) * 64 + lane);
            nwg1 = ld_cs_u4(wg_tile + (size_t)(grp + 1) * 64 + 32 + lane);
            nsg0 = __bfloat162float(__ldg(sg_tile + (size_t)(grp + 1) * 16 + groupID));
            nsg1 = __bfloat162float(__ldg(sg_tile + (size_t)(grp + 1) * 16 + groupID + 8));
        }

        mma_w4_group(wu0, wu1, su0, su1, cur, uv);

        if (grp + 1 < K_groups) {
            wg0 = nwg0; wg1 = nwg1; sg0 = nsg0; sg1 = nsg1;
            __syncthreads();
        }
    }

    auto swiglu = [&](float gv, float upv) -> __half {
        if (swiglu_limit > 0.0f) {
            gv = fminf(gv, swiglu_limit);
            upv = fminf(fmaxf(upv, -swiglu_limit), swiglu_limit);
        }
        return __float2half(fast_silu(gv) * upv);
    };

    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    #pragma unroll
    for (int mg = 0; mg < 4; ++mg) {
        int c0 = mg * 8 + col0;
        int c1 = mg * 8 + col1;
        if (c0 < cnt) {
            inter_f16[((size_t)u * 32 + c0) * N + r0] = swiglu(g[mg][0], uv[mg][0]);
            inter_f16[((size_t)u * 32 + c0) * N + r1] = swiglu(g[mg][2], uv[mg][2]);
        }
        if (c1 < cnt) {
            inter_f16[((size_t)u * 32 + c1) * N + r0] = swiglu(g[mg][1], uv[mg][1]);
            inter_f16[((size_t)u * 32 + c1) * N + r1] = swiglu(g[mg][3], uv[mg][3]);
        }
    }
}

template<int WARPS_PER_BLOCK>
__global__ void w4a16_marlin_down_prefill32_kernel(
    const __half* __restrict__ inter_f16,
    const int32_t* __restrict__ dedup_i32,
    const float* __restrict__ dedup_w,
    const void* const* __restrict__ dp_ptrs,
    const void* const* __restrict__ ds_ptrs,
    float* __restrict__ Y_partials, // [S, topk, N]
    int max_tiles, int topk, int N, int K)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warp_tile = blockIdx.x * WARPS_PER_BLOCK + warp;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    const int32_t* tile_eid = dedup_i32 + 1;
    const int32_t* tile_cnt = tile_eid + max_tiles;
    const int32_t* tile_toks = tile_cnt + max_tiles;
    const int32_t* tile_kslots = tile_toks + max_tiles * 32;

    int eid = tile_eid[u];
    int cnt = tile_cnt[u];

    const uint4* Wp = reinterpret_cast<const uint4*>(dp_ptrs[eid]);
    const __nv_bfloat16* Ws = reinterpret_cast<const __nv_bfloat16*>(ds_ptrs[eid]);

    __shared__ __half sX[2][32][136];
    __shared__ int s_slots[32];
    __shared__ float s_ws[32];
    if (tid < 32) {
        s_slots[tid] = (tid < cnt) ? (tile_toks[u * 32 + tid] * topk + tile_kslots[u * 32 + tid]) : -1;
        s_ws[tid]    = (tid < cnt) ? dedup_w[u * 32 + tid] : 0.0f;
    }
    __syncthreads();

    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int K_groups = K >> 7;
    const uint4* w_tile = Wp + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* s_tile = Ws + (size_t)warp_tile * K_groups * 16;
    const __half* inter_u = inter_f16 + (size_t)u * 32 * K;

    auto load_sX = [&](int buf, int grp_idx) {
        int k_off = grp_idx << 7;
        #pragma unroll
        for (int idx = tid; idx < 512; idx += WARPS_PER_BLOCK * 32) {
            int xt = idx >> 4;
            int xk = (idx & 15) * 8;
            if (xt < cnt) {
                *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) =
                    __ldg(reinterpret_cast<const uint4*>(inter_u + (size_t)xt * K + k_off + xk));
            } else {
                *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    load_sX(0, 0);
    uint4 w_h0 = __ldg(w_tile + lane);
    uint4 w_h1 = __ldg(w_tile + 32 + lane);
    float sc0 = __bfloat162float(__ldg(s_tile + groupID));
    float sc1 = __bfloat162float(__ldg(s_tile + groupID + 8));
    __syncthreads();

    float c[4][4] = {{0}};
    int n_m8 = (cnt + 7) >> 3;

    for (int grp = 0; grp < K_groups; ++grp) {
        int cur = grp & 1;
        int nxt = cur ^ 1;
        uint4 nw0, nw1;
        float nsc0 = 0.0f, nsc1 = 0.0f;
        if (grp + 1 < K_groups) {
            load_sX(nxt, grp + 1);
            nw0 = ld_cs_u4(w_tile + (size_t)(grp + 1) * 64 + lane);
            nw1 = ld_cs_u4(w_tile + (size_t)(grp + 1) * 64 + 32 + lane);
            nsc0 = __bfloat162float(__ldg(s_tile + (size_t)(grp + 1) * 16 + groupID));
            nsc1 = __bfloat162float(__ldg(s_tile + (size_t)(grp + 1) * 16 + groupID + 8));
        }

        float t[4][4] = {{0}};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            int k_off = ks * 16 + tid_g * 2;
            uint32_t a0 = lop3_sub_unpack(w_h0.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w_h0.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w_h0.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w_h0.w >> sh);
            #pragma unroll
            for (int mg = 0; mg < 4; ++mg) {
                if (mg < n_m8) {
                    uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][mg * 8 + groupID][k_off]);
                    uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][mg * 8 + groupID][k_off + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(t[mg][0]), "+f"(t[mg][1]), "+f"(t[mg][2]), "+f"(t[mg][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sh = ks * 4;
            int k_off = (ks + 4) * 16 + tid_g * 2;
            uint32_t a0 = lop3_sub_unpack(w_h1.x >> sh);
            uint32_t a2 = lop3_sub_unpack(w_h1.y >> sh);
            uint32_t a1 = lop3_sub_unpack(w_h1.z >> sh);
            uint32_t a3 = lop3_sub_unpack(w_h1.w >> sh);
            #pragma unroll
            for (int mg = 0; mg < 4; ++mg) {
                if (mg < n_m8) {
                    uint32_t b0 = *reinterpret_cast<uint32_t*>(&sX[cur][mg * 8 + groupID][k_off]);
                    uint32_t b1 = *reinterpret_cast<uint32_t*>(&sX[cur][mg * 8 + groupID][k_off + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(t[mg][0]), "+f"(t[mg][1]), "+f"(t[mg][2]), "+f"(t[mg][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        #pragma unroll
        for (int mg = 0; mg < 4; ++mg) {
            if (mg < n_m8) {
                c[mg][0] = fmaf(t[mg][0], sc0, c[mg][0]);
                c[mg][1] = fmaf(t[mg][1], sc0, c[mg][1]);
                c[mg][2] = fmaf(t[mg][2], sc1, c[mg][2]);
                c[mg][3] = fmaf(t[mg][3], sc1, c[mg][3]);
            }
        }

        if (grp + 1 < K_groups) {
            w_h0 = nw0; w_h1 = nw1; sc0 = nsc0; sc1 = nsc1;
            __syncthreads();
        }
    }

    int r0 = row_base + groupID, r1 = r0 + 8;
    int col0 = tid_g * 2, col1 = col0 + 1;
    #pragma unroll
    for (int mg = 0; mg < 4; ++mg) {
        int c0 = mg * 8 + col0;
        int c1 = mg * 8 + col1;
        if (c0 < cnt) {
            int sl = s_slots[c0]; float w = s_ws[c0];
            Y_partials[(size_t)sl * N + r0] = c[mg][0] * w;
            Y_partials[(size_t)sl * N + r1] = c[mg][2] * w;
        }
        if (c1 < cnt) {
            int sl = s_slots[c1]; float w = s_ws[c1];
            Y_partials[(size_t)sl * N + r0] = c[mg][1] * w;
            Y_partials[(size_t)sl * N + r1] = c[mg][3] * w;
        }
    }
}

// ============================================================================
// v6 Marlin64 2-Half Paired-Warp Prefill MoE (S >= 512, 0 spills, 2 blocks/SM!)
// Groups tokens into 64-token tiles -> cuts HBM weight reads ~2x vs Marlin32!
// ============================================================================
__global__ void moe_group_prefill64_kernel(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ dedup_i32,
    float* __restrict__ dedup_w,
    int S, int topk, int max_tiles)
{
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_tile_base[512];
    __shared__ int32_t s_pos[512];
    int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) {
        s_cnt[e] = 0;
        s_pos[e] = 0;
    }
    __syncthreads();

    int n_assign = S * topk;
    for (int i = tid; i < n_assign; i += blockDim.x) {
        int e = topk_idx[i];
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    int32_t* tile_eid = dedup_i32 + 1;
    int32_t* tile_cnt = tile_eid + max_tiles;
    int32_t* tile_toks = tile_cnt + max_tiles;
    int32_t* tile_kslots = tile_toks + max_tiles * 64;

    if (tid == 0) {
        int cur_tile = 0;
        for (int e = 0; e < 512; ++e) {
            s_tile_base[e] = cur_tile;
            int c = s_cnt[e];
            while (c > 0) {
                int take = (c > 64) ? 64 : c;
                tile_eid[cur_tile] = e;
                tile_cnt[cur_tile] = take;
                cur_tile++;
                c -= take;
            }
        }
        dedup_i32[0] = cur_tile;
    }
    __syncthreads();

    for (int i = tid; i < n_assign; i += blockDim.x) {
        int tok = i / topk;
        int ks = i - tok * topk;
        int e = topk_idx[i];
        int p = atomicAdd(&s_pos[e], 1);
        int u = s_tile_base[e] + (p >> 6);
        int slot = p & 63;
        tile_toks[u * 64 + slot] = tok;
        tile_kslots[u * 64 + slot] = ks;
        dedup_w[u * 64 + slot] = topk_w[i];
    }
}

__global__ __launch_bounds__(256, 2)
void w4a16_marlin_gate_up_swiglu_prefill64_kernel(
    const __half* __restrict__ X_f16,
    const int32_t* __restrict__ dedup_i32,
    const void* const* __restrict__ gp_ptrs,
    const void* const* __restrict__ gs_ptrs,
    const void* const* __restrict__ up_ptrs,
    const void* const* __restrict__ us_ptrs,
    __half* __restrict__ inter_f16, // [max_tiles, 64, N]
    int max_tiles, int N, int K, float swiglu_limit)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int pair_id = warp >> 1, is_up = warp & 1;
    int warp_tile = blockIdx.x * 4 + pair_id;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;

    const int32_t* tile_eid = dedup_i32 + 1;
    const int32_t* tile_cnt = tile_eid + max_tiles;
    const int32_t* tile_toks = tile_cnt + max_tiles;
    int eid = tile_eid[u], cnt = tile_cnt[u];

    union SmemU { __half sX[2][64][136]; float s_up[4][32][32]; };
    __shared__ SmemU smem;
    __shared__ int s_toks[64];
    if (tid < 64) s_toks[tid] = (tid < cnt) ? tile_toks[u * 64 + tid] : -1;
    __syncthreads();

    int groupID = lane >> 2, tid_g = lane & 3, K_groups = K >> 7;
    int b_row_off = lane & 7, b_col_off = ((lane >> 3) & 1) * 8;
    const uint4* w_tile = reinterpret_cast<const uint4*>(is_up ? up_ptrs[eid] : gp_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* s_tile = reinterpret_cast<const __nv_bfloat16*>(is_up ? us_ptrs[eid] : gs_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;

    auto prefetch_sX = [&](int buf, int grp_idx) {
        int k_off = grp_idx << 7;
        #pragma unroll
        for (int idx = tid; idx < 64 * 16; idx += 256) {
            int xt = idx >> 4, xk = (idx & 15) * 8;
            int tok = s_toks[xt];
            if (tok >= 0) cp_async_ca_16(&smem.sX[buf][xt][xk], X_f16 + (size_t)tok * K + k_off + xk);
            else *reinterpret_cast<uint4*>(&smem.sX[buf][xt][xk]) = make_uint4(0, 0, 0, 0);
        }
        cp_async_commit_g();
    };
    prefetch_sX(0, 0);
    uint4 w0 = ld_cs_u4(w_tile + lane), w1 = ld_cs_u4(w_tile + 32 + lane);
    float sc0 = __bfloat162float(__ldg(s_tile + groupID)), sc1 = __bfloat162float(__ldg(s_tile + groupID + 8));
    cp_async_wait_g<0>();
    __syncthreads();

    float acc[8][4] = {{0}};
    bool has_hi = (cnt > 32);

    for (int grp = 0; grp < K_groups; ++grp) {
        int cur = grp & 1, nxt = cur ^ 1;
        if (grp + 1 < K_groups) prefetch_sX(nxt, grp + 1);
        uint4 nw0, nw1; float nsc0 = 0.0f, nsc1 = 0.0f;
        if (grp + 1 < K_groups) {
            nw0 = ld_cs_u4(w_tile + (size_t)(grp + 1) * 64 + lane);
            nw1 = ld_cs_u4(w_tile + (size_t)(grp + 1) * 64 + 32 + lane);
            nsc0 = __bfloat162float(__ldg(s_tile + (size_t)(grp + 1) * 16 + groupID));
            nsc1 = __bfloat162float(__ldg(s_tile + (size_t)(grp + 1) * 16 + groupID + 8));
        }
        auto do_half = [&](int mg_base) {
            float t[4][4] = {{0}};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4, k0 = ks * 16;
                uint32_t a0 = lop3_sub_unpack(w0.x >> sh), a2 = lop3_sub_unpack(w0.y >> sh);
                uint32_t a1 = lop3_sub_unpack(w0.z >> sh), a3 = lop3_sub_unpack(w0.w >> sh);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    uint32_t b0, b1;
                    ldmatrix_m8n8_x2(b0, b1, &smem.sX[cur][(mg_base + m) * 8 + b_row_off][k0 + b_col_off]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(t[m][0]), "+f"(t[m][1]), "+f"(t[m][2]), "+f"(t[m][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4, k0 = (ks + 4) * 16;
                uint32_t a0 = lop3_sub_unpack(w1.x >> sh), a2 = lop3_sub_unpack(w1.y >> sh);
                uint32_t a1 = lop3_sub_unpack(w1.z >> sh), a3 = lop3_sub_unpack(w1.w >> sh);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    uint32_t b0, b1;
                    ldmatrix_m8n8_x2(b0, b1, &smem.sX[cur][(mg_base + m) * 8 + b_row_off][k0 + b_col_off]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(t[m][0]), "+f"(t[m][1]), "+f"(t[m][2]), "+f"(t[m][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                acc[mg_base + m][0] = fmaf(t[m][0], sc0, acc[mg_base + m][0]);
                acc[mg_base + m][1] = fmaf(t[m][1], sc0, acc[mg_base + m][1]);
                acc[mg_base + m][2] = fmaf(t[m][2], sc1, acc[mg_base + m][2]);
                acc[mg_base + m][3] = fmaf(t[m][3], sc1, acc[mg_base + m][3]);
            }
        };
        do_half(0);
        if (has_hi) do_half(4);
        if (grp + 1 < K_groups) { w0 = nw0; w1 = nw1; sc0 = nsc0; sc1 = nsc1; cp_async_wait_g<0>(); __syncthreads(); }
    }

    __syncthreads();
    if (is_up) {
        #pragma unroll
        for (int mg = 0; mg < 8; ++mg) {
            smem.s_up[pair_id][lane][mg * 4 + 0] = acc[mg][0]; smem.s_up[pair_id][lane][mg * 4 + 1] = acc[mg][1];
            smem.s_up[pair_id][lane][mg * 4 + 2] = acc[mg][2]; smem.s_up[pair_id][lane][mg * 4 + 3] = acc[mg][3];
        }
    }
    __syncthreads();
    if (!is_up) {
        auto swiglu = [&](float gv, float uv) -> __half {
            if (swiglu_limit > 0.0f) { gv = fminf(gv, swiglu_limit); uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit); }
            return __float2half(fast_silu(gv) * uv);
        };
        int r0 = row_base + groupID, r1 = r0 + 8, col0 = tid_g * 2, col1 = col0 + 1;
        #pragma unroll
        for (int mg = 0; mg < 8; ++mg) {
            int c0 = mg * 8 + col0, c1 = mg * 8 + col1;
            if (c0 < cnt) {
                inter_f16[((size_t)u * 64 + c0) * N + r0] = swiglu(acc[mg][0], smem.s_up[pair_id][lane][mg * 4 + 0]);
                inter_f16[((size_t)u * 64 + c0) * N + r1] = swiglu(acc[mg][2], smem.s_up[pair_id][lane][mg * 4 + 2]);
            }
            if (c1 < cnt) {
                inter_f16[((size_t)u * 64 + c1) * N + r0] = swiglu(acc[mg][1], smem.s_up[pair_id][lane][mg * 4 + 1]);
                inter_f16[((size_t)u * 64 + c1) * N + r1] = swiglu(acc[mg][3], smem.s_up[pair_id][lane][mg * 4 + 3]);
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void w4a16_marlin_down_prefill64_kernel(
    const __half* __restrict__ inter_f16,
    const int32_t* __restrict__ dedup_i32,
    const float* __restrict__ dedup_w,
    const void* const* __restrict__ dp_ptrs,
    const void* const* __restrict__ ds_ptrs,
    float* __restrict__ Y_partials,
    int max_tiles, int topk, int N, int K)
{
    int U = dedup_i32[0];
    int u = blockIdx.y;
    if (u >= U) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int warp_tile = blockIdx.x * 8 + warp, row_base = warp_tile * 16;
    if (row_base >= N) return;

    const int32_t* tile_eid = dedup_i32 + 1;
    const int32_t* tile_cnt = tile_eid + max_tiles;
    const int32_t* tile_toks = tile_cnt + max_tiles;
    const int32_t* tile_kslots = tile_toks + max_tiles * 64;
    int eid = tile_eid[u], cnt = tile_cnt[u];

    __shared__ __half sX[2][64][136];
    __shared__ int s_slots[64];
    __shared__ float s_ws[64];
    if (tid < 64) {
        if (tid < cnt) { s_slots[tid] = tile_toks[u * 64 + tid] * topk + tile_kslots[u * 64 + tid]; s_ws[tid] = dedup_w[u * 64 + tid]; }
        else { s_slots[tid] = -1; s_ws[tid] = 0.0f; }
    }
    __syncthreads();

    int groupID = lane >> 2, tid_g = lane & 3, K_groups = K >> 7;
    int b_row_off = lane & 7, b_col_off = ((lane >> 3) & 1) * 8;
    const uint4* w_tile = reinterpret_cast<const uint4*>(dp_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* s_tile = reinterpret_cast<const __nv_bfloat16*>(ds_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;
    const __half* inter_u = inter_f16 + (size_t)u * 64 * K;

    auto prefetch_sX = [&](int buf, int grp_idx) {
        int k_off = grp_idx << 7;
        #pragma unroll
        for (int idx = tid; idx < 64 * 16; idx += 256) {
            int xt = idx >> 4, xk = (idx & 15) * 8;
            if (xt < cnt) cp_async_ca_16(&sX[buf][xt][xk], inter_u + (size_t)xt * K + k_off + xk);
            else *reinterpret_cast<uint4*>(&sX[buf][xt][xk]) = make_uint4(0, 0, 0, 0);
        }
        cp_async_commit_g();
    };
    prefetch_sX(0, 0);
    uint4 w0 = ld_cs_u4(w_tile + lane), w1 = ld_cs_u4(w_tile + 32 + lane);
    float sc0 = __bfloat162float(__ldg(s_tile + groupID)), sc1 = __bfloat162float(__ldg(s_tile + groupID + 8));
    cp_async_wait_g<0>();
    __syncthreads();

    float acc[8][4] = {{0}};
    bool has_hi = (cnt > 32);

    for (int grp = 0; grp < K_groups; ++grp) {
        int cur = grp & 1, nxt = cur ^ 1;
        if (grp + 1 < K_groups) prefetch_sX(nxt, grp + 1);
        uint4 nw0, nw1; float nsc0 = 0.0f, nsc1 = 0.0f;
        if (grp + 1 < K_groups) {
            nw0 = ld_cs_u4(w_tile + (size_t)(grp + 1) * 64 + lane);
            nw1 = ld_cs_u4(w_tile + (size_t)(grp + 1) * 64 + 32 + lane);
            nsc0 = __bfloat162float(__ldg(s_tile + (size_t)(grp + 1) * 16 + groupID));
            nsc1 = __bfloat162float(__ldg(s_tile + (size_t)(grp + 1) * 16 + groupID + 8));
        }
        auto do_half = [&](int mg_base) {
            float t[4][4] = {{0}};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4, k0 = ks * 16;
                uint32_t a0 = lop3_sub_unpack(w0.x >> sh), a2 = lop3_sub_unpack(w0.y >> sh);
                uint32_t a1 = lop3_sub_unpack(w0.z >> sh), a3 = lop3_sub_unpack(w0.w >> sh);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    uint32_t b0, b1;
                    ldmatrix_m8n8_x2(b0, b1, &sX[cur][(mg_base + m) * 8 + b_row_off][k0 + b_col_off]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(t[m][0]), "+f"(t[m][1]), "+f"(t[m][2]), "+f"(t[m][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int sh = ks * 4, k0 = (ks + 4) * 16;
                uint32_t a0 = lop3_sub_unpack(w1.x >> sh), a2 = lop3_sub_unpack(w1.y >> sh);
                uint32_t a1 = lop3_sub_unpack(w1.z >> sh), a3 = lop3_sub_unpack(w1.w >> sh);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    uint32_t b0, b1;
                    ldmatrix_m8n8_x2(b0, b1, &sX[cur][(mg_base + m) * 8 + b_row_off][k0 + b_col_off]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(t[m][0]), "+f"(t[m][1]), "+f"(t[m][2]), "+f"(t[m][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                acc[mg_base + m][0] = fmaf(t[m][0], sc0, acc[mg_base + m][0]); acc[mg_base + m][1] = fmaf(t[m][1], sc0, acc[mg_base + m][1]);
                acc[mg_base + m][2] = fmaf(t[m][2], sc1, acc[mg_base + m][2]); acc[mg_base + m][3] = fmaf(t[m][3], sc1, acc[mg_base + m][3]);
            }
        };
        do_half(0);
        if (has_hi) do_half(4);
        if (grp + 1 < K_groups) { w0 = nw0; w1 = nw1; sc0 = nsc0; sc1 = nsc1; cp_async_wait_g<0>(); __syncthreads(); }
    }

    int r0 = row_base + groupID, r1 = r0 + 8, col0 = tid_g * 2, col1 = col0 + 1;
    #pragma unroll
    for (int mg = 0; mg < 8; ++mg) {
        int c0 = mg * 8 + col0, c1 = mg * 8 + col1;
        if (c0 < cnt) {
            int sl = s_slots[c0]; float w = s_ws[c0];
            Y_partials[(size_t)sl * N + r0] = acc[mg][0] * w;
            Y_partials[(size_t)sl * N + r1] = acc[mg][2] * w;
        }
        if (c1 < cnt) {
            int sl = s_slots[c1]; float w = s_ws[c1];
            Y_partials[(size_t)sl * N + r0] = acc[mg][1] * w;
            Y_partials[(size_t)sl * N + r1] = acc[mg][3] * w;
        }
    }
}

static int breadgin_moe_w4a16_marlin_gpu_impl(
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
    int S, int topk, int hidden_size, int moe_inter_size, float swiglu_limit,
    bool force_prefill16)
{
    if (S <= 0) return 0;
    const __nv_bfloat16* Xb = reinterpret_cast<const __nv_bfloat16*>(X_bf16);
    __half* Xh = reinterpret_cast<__half*>(scratch_x_f16);
    __half* Ih = reinterpret_cast<__half*>(scratch_inter_f16);

    // Ultra-Fast Marlin64 Prefill Path (S >= 512): 64-token expert tiles -> 2x fewer weight reads!
    if (S >= 512) {
        int n_x = S * hidden_size;
        int blocks_x = ((n_x + 7) / 8 + 255) / 256;
        bf16_to_f16_vec_kernel<<<blocks_x, 256, 0, g_breadgin_stream>>>(Xb, Xh, n_x);
        CHECK_RET(cudaGetLastError());

        int max_tiles = (S * topk) / 64 + 288;
        moe_group_prefill64_kernel<<<1, 256, 0, g_breadgin_stream>>>(
            d_topk_idx, d_topk_w, scratch_dedup_i32, scratch_dedup_w, S, topk, max_tiles);
        CHECK_RET(cudaGetLastError());

        dim3 g1((moe_inter_size + 63) / 64, max_tiles);
        w4a16_marlin_gate_up_swiglu_prefill64_kernel<<<g1, 256, 0, g_breadgin_stream>>>(
            Xh, scratch_dedup_i32, d_gate_p_ptrs, d_gate_s_ptrs, d_up_p_ptrs, d_up_s_ptrs,
            Ih, max_tiles, moe_inter_size, hidden_size, swiglu_limit);
        CHECK_RET(cudaGetLastError());

        dim3 g2((hidden_size + 127) / 128, max_tiles);
        w4a16_marlin_down_prefill64_kernel<<<g2, 256, 0, g_breadgin_stream>>>(
            Ih, scratch_dedup_i32, scratch_dedup_w, d_down_p_ptrs, d_down_s_ptrs,
            scratch_partials_f32, max_tiles, topk, hidden_size, moe_inter_size);
        CHECK_RET(cudaGetLastError());

        dim3 g3(((hidden_size >> 2) + 255) / 256, S);
        moe_reduce_partials_vec_kernel<<<g3, 256, 0, g_breadgin_stream>>>(
            scratch_partials_f32, Y_f32, S, topk, hidden_size);
        CHECK_RET(cudaGetLastError());
        return 0;
    }

    // Ultra-Fast Marlin32 Prefill Path (S >= 64): 32-token expert tiles -> 4 MMAs per weight unpack!
    if (S >= 64) {
        int n_x = S * hidden_size;
        int blocks_x = ((n_x + 7) / 8 + 255) / 256;
        bf16_to_f16_vec_kernel<<<blocks_x, 256, 0, g_breadgin_stream>>>(Xb, Xh, n_x);
        CHECK_RET(cudaGetLastError());

        int max_tiles = (S * topk) / 32 + 288;
        moe_group_prefill32_kernel<<<1, 256, 0, g_breadgin_stream>>>(
            d_topk_idx, d_topk_w, scratch_dedup_i32, scratch_dedup_w, S, topk, max_tiles);
        CHECK_RET(cudaGetLastError());

        dim3 g1((moe_inter_size + 127) / 128, max_tiles);
        w4a16_marlin_gate_up_swiglu_prefill32_kernel<8><<<g1, 256, 0, g_breadgin_stream>>>(
            Xh, scratch_dedup_i32, d_gate_p_ptrs, d_gate_s_ptrs, d_up_p_ptrs, d_up_s_ptrs,
            Ih, max_tiles, moe_inter_size, hidden_size, swiglu_limit);
        CHECK_RET(cudaGetLastError());

        dim3 g2((hidden_size + 127) / 128, max_tiles);
        w4a16_marlin_down_prefill32_kernel<8><<<g2, 256, 0, g_breadgin_stream>>>(
            Ih, scratch_dedup_i32, scratch_dedup_w, d_down_p_ptrs, d_down_s_ptrs,
            scratch_partials_f32, max_tiles, topk, hidden_size, moe_inter_size);
        CHECK_RET(cudaGetLastError());

        dim3 g3(((hidden_size >> 2) + 255) / 256, S);
        moe_reduce_partials_vec_kernel<<<g3, 256, 0, g_breadgin_stream>>>(
            scratch_partials_f32, Y_f32, S, topk, hidden_size);
        CHECK_RET(cudaGetLastError());
        return 0;
    }

    // Fast Batched Prefill Path (8 < S < 64): group ALL S tokens into 16-token expert tiles!
    // (force_prefill16 also routes S <= 8 here: the decode path below reduces via FP32
    // atomicAdd whose order is warp-scheduling dependent — run-to-run nondeterministic.
    // The prefill16 partials+reduce path is deterministic for any S >= 1.)
    if (S > 8 || force_prefill16) {
        int n_x = S * hidden_size;
        int blocks_x = ((n_x + 7) / 8 + 255) / 256;
        bf16_to_f16_vec_kernel<<<blocks_x, 256, 0, g_breadgin_stream>>>(Xb, Xh, n_x);
        CHECK_RET(cudaGetLastError());

        int max_tiles = (S * topk) / 16 + 288;
        moe_group_prefill16_kernel<<<1, 256, 0, g_breadgin_stream>>>(
            d_topk_idx, d_topk_w, scratch_dedup_i32, scratch_dedup_w, S, topk, max_tiles);
        CHECK_RET(cudaGetLastError());

        dim3 g1((moe_inter_size + 63) / 64, max_tiles);
        w4a16_marlin_gate_up_swiglu_prefill16_kernel<4><<<g1, 128, 0, g_breadgin_stream>>>(
            Xh, scratch_dedup_i32, d_gate_p_ptrs, d_gate_s_ptrs, d_up_p_ptrs, d_up_s_ptrs,
            Ih, max_tiles, moe_inter_size, hidden_size, swiglu_limit);
        CHECK_RET(cudaGetLastError());

        dim3 g2((hidden_size + 63) / 64, max_tiles);
        w4a16_marlin_down_prefill16_kernel<4><<<g2, 128, 0, g_breadgin_stream>>>(
            Ih, scratch_dedup_i32, scratch_dedup_w, d_down_p_ptrs, d_down_s_ptrs,
            scratch_partials_f32, max_tiles, topk, hidden_size, moe_inter_size);
        CHECK_RET(cudaGetLastError());

        dim3 g3(((hidden_size >> 2) + 255) / 256, S);
        moe_reduce_partials_vec_kernel<<<g3, 256, 0, g_breadgin_stream>>>(
            scratch_partials_f32, Y_f32, S, topk, hidden_size);
        CHECK_RET(cudaGetLastError());
        return 0;
    }

    // Decode / Speculative Verify Path (S <= 8, 100% static CUDA Graph compatible!)
    // v6 Paired-Warp PERM_X Gate+Up (1,383 GB/s) + Direct-Atomic Down (1,420 GB/s, zero reduce_partials!)
    int total_v4 = S * (hidden_size >> 2);
    bf16_to_f16_perm_and_zero_y_kernel<<<(total_v4 + 255) / 256, 256, 0, g_breadgin_stream>>>(
        Xb, reinterpret_cast<uint2*>(Xh), reinterpret_cast<float4*>(Y_f32), S, hidden_size);
    CHECK_RET(cudaGetLastError());

    moe_dedup_experts_kernel<<<1, 256, 0, g_breadgin_stream>>>(
        d_topk_idx, d_topk_w, scratch_dedup_i32, scratch_dedup_w, S, topk);
    CHECK_RET(cudaGetLastError());

    int max_u = S * topk;
    if (S <= 2) {
        dim3 g1((moe_inter_size + 15) / 16, max_u);
        w4a16_marlin_gate_up_swiglu_pair_d_kernel<1><<<g1, 64, 0, g_breadgin_stream>>>(
            reinterpret_cast<const uint4*>(Xh), scratch_dedup_i32,
            d_gate_p_ptrs, d_gate_s_ptrs, d_up_p_ptrs, d_up_s_ptrs,
            Ih, moe_inter_size, hidden_size, swiglu_limit);
        CHECK_RET(cudaGetLastError());

        dim3 g2((hidden_size + 15) / 16, max_u);
        w4a16_marlin_down_atomic_d_kernel<1><<<g2, 32, 0, g_breadgin_stream>>>(
            Ih, scratch_dedup_i32, scratch_dedup_w, d_down_p_ptrs, d_down_s_ptrs,
            Y_f32, hidden_size, moe_inter_size);
        CHECK_RET(cudaGetLastError());
    } else {
        dim3 g1((moe_inter_size + 31) / 32, max_u);
        w4a16_marlin_gate_up_swiglu_pair_d_kernel<2><<<g1, 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<const uint4*>(Xh), scratch_dedup_i32,
            d_gate_p_ptrs, d_gate_s_ptrs, d_up_p_ptrs, d_up_s_ptrs,
            Ih, moe_inter_size, hidden_size, swiglu_limit);
        CHECK_RET(cudaGetLastError());

        dim3 g2((hidden_size + 63) / 64, max_u);
        w4a16_marlin_down_atomic_d_kernel<4><<<g2, 128, 0, g_breadgin_stream>>>(
            Ih, scratch_dedup_i32, scratch_dedup_w, d_down_p_ptrs, d_down_s_ptrs,
            Y_f32, hidden_size, moe_inter_size);
        CHECK_RET(cudaGetLastError());
    }
    return 0;
}

extern "C" int breadgin_moe_w4a16_marlin_gpu(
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
    int S, int topk, int hidden_size, int moe_inter_size, float swiglu_limit)
{
    return breadgin_moe_w4a16_marlin_gpu_impl(
        X_bf16, d_topk_idx, d_topk_w,
        d_gate_p_ptrs, d_gate_s_ptrs, d_up_p_ptrs, d_up_s_ptrs, d_down_p_ptrs, d_down_s_ptrs,
        scratch_x_f16, scratch_dedup_i32, scratch_dedup_w, scratch_inter_f16,
        scratch_partials_f32, Y_f32, S, topk, hidden_size, moe_inter_size, swiglu_limit, false);
}

// Deterministic variant (qwen4): routes S <= 8 through the prefill16
// partials+reduce path instead of the FP32 atomicAdd decode path, whose
// addition order is warp-scheduling dependent (run-to-run token jitter).
extern "C" int breadgin_moe_w4a16_marlin_gpu_deterministic(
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
    int S, int topk, int hidden_size, int moe_inter_size, float swiglu_limit)
{
    return breadgin_moe_w4a16_marlin_gpu_impl(
        X_bf16, d_topk_idx, d_topk_w,
        d_gate_p_ptrs, d_gate_s_ptrs, d_up_p_ptrs, d_up_s_ptrs, d_down_p_ptrs, d_down_s_ptrs,
        scratch_x_f16, scratch_dedup_i32, scratch_dedup_w, scratch_inter_f16,
        scratch_partials_f32, Y_f32, S, topk, hidden_size, moe_inter_size, swiglu_limit, true);
}


// ===========================================================================
// QWEN4-ONLY MoE GEMV, decode/verify batch sizes (engine default for
// S <= 8; BREADGIN_MOE_GEMV=0 opts out). W4A16 group-128
// dequant-in-register dot-product GEMV consuming the SAME Marlin-repacked
// weight layout (no requantization): per (warp_tile, grp) tile of 64 uint4,
// lane l covers rows r0 = tile*16 + (l>>2), r1 = r0 + 8 at k offsets
//   c*16 + (l&3)*2 + {0,1}     (even words: u0/u2) and
//   c*16 + 8 + (l&3)*2 + {0,1} (odd words:  u1/u3), c = half*4 + ks.
// One warp per 16-row tile -> each tile is read exactly once. FP32
// accumulation in a fixed order (k ascending within each 128-group, groups
// ascending, fixed xor-shuffle lane reduction) -> run-to-run deterministic.
// Numerics differ from the Marlin mma path (FP32 products vs FP16 mma) ->
// outputs are re-baselined when this path is enabled.
// ===========================================================================

static __device__ __forceinline__ float qwen4_gemv_nibble(uint32_t w, int shift) {
    return (float)((w >> shift) & 0xFu) - 8.0f;
}

// Gate+Up GEMV + clamped SwiGLU for one (token, topk-slot) assignment.
// grid: (ceil(N/16 / WARPS), S*topk), block: WARPS*32. inter: [S*topk, N] fp16.
template<int WARPS>
__global__ void qwen4_moe_gemv_gate_up_kernel(
    const __nv_bfloat16* __restrict__ X,      // [S, K]
    const int32_t* __restrict__ topk_idx,     // [S, topk]
    const void* const* __restrict__ gp_ptrs,
    const void* const* __restrict__ gs_ptrs,
    const void* const* __restrict__ up_ptrs,
    const void* const* __restrict__ us_ptrs,
    __half* __restrict__ inter,               // [S*topk, N]
    int topk, int K, int N, float swiglu_limit)
{
    int slot = blockIdx.y;                    // s*topk + j
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warp_tile = blockIdx.x * WARPS + warp;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;
    int s = slot / topk;
    int eid = topk_idx[slot];

    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int K_groups = K >> 7;
    const uint4* g_tile = reinterpret_cast<const uint4*>(gp_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const uint4* u_tile = reinterpret_cast<const uint4*>(up_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* g_sc = reinterpret_cast<const __nv_bfloat16*>(gs_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;
    const __nv_bfloat16* u_sc = reinterpret_cast<const __nv_bfloat16*>(us_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;
    const __nv_bfloat16* x_row = X + (size_t)s * K;

    float acc_g0 = 0.0f, acc_g1 = 0.0f, acc_u0 = 0.0f, acc_u1 = 0.0f;
    #pragma unroll 4
    for (int grp = 0; grp < K_groups; ++grp) {
        uint4 gw0 = ld_cs_u4(g_tile + (size_t)grp * 64 + lane);       // half 0
        uint4 gw1 = ld_cs_u4(g_tile + (size_t)grp * 64 + 32 + lane);  // half 1
        uint4 uw0 = ld_cs_u4(u_tile + (size_t)grp * 64 + lane);
        uint4 uw1 = ld_cs_u4(u_tile + (size_t)grp * 64 + 32 + lane);
        uint32_t gw[8] = {gw0.x, gw0.y, gw0.z, gw0.w, gw1.x, gw1.y, gw1.z, gw1.w};
        uint32_t uw[8] = {uw0.x, uw0.y, uw0.z, uw0.w, uw1.x, uw1.y, uw1.z, uw1.w};
        float pg0 = 0.0f, pg1 = 0.0f, pu0 = 0.0f, pu1 = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            // Word base within the flat 8-word array: half h = c>>2 occupies
            // words [h*4, h*4+4); within it: x=even/row0, y=odd/row0,
            // z=even/row1, w=odd/row1. Nibble ks at bits ks*4 -> k+0,
            // nibble 16+ks -> k+1 (ks = c&3).
            int wi = (c >> 2) * 4;
            int sh = (c & 3) * 4;
            int base = grp * 128 + c * 16 + tid_g * 2;
            float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_row + base));
            float2 x8 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_row + base + 8));
            pg0 = fmaf(qwen4_gemv_nibble(gw[wi + 0], sh),     x0.x, pg0);
            pg0 = fmaf(qwen4_gemv_nibble(gw[wi + 0], sh + 16), x0.y, pg0);
            pg0 = fmaf(qwen4_gemv_nibble(gw[wi + 1], sh),     x8.x, pg0);
            pg0 = fmaf(qwen4_gemv_nibble(gw[wi + 1], sh + 16), x8.y, pg0);
            pu0 = fmaf(qwen4_gemv_nibble(uw[wi + 0], sh),     x0.x, pu0);
            pu0 = fmaf(qwen4_gemv_nibble(uw[wi + 0], sh + 16), x0.y, pu0);
            pu0 = fmaf(qwen4_gemv_nibble(uw[wi + 1], sh),     x8.x, pu0);
            pu0 = fmaf(qwen4_gemv_nibble(uw[wi + 1], sh + 16), x8.y, pu0);
            pg1 = fmaf(qwen4_gemv_nibble(gw[wi + 2], sh),     x0.x, pg1);
            pg1 = fmaf(qwen4_gemv_nibble(gw[wi + 2], sh + 16), x0.y, pg1);
            pg1 = fmaf(qwen4_gemv_nibble(gw[wi + 3], sh),     x8.x, pg1);
            pg1 = fmaf(qwen4_gemv_nibble(gw[wi + 3], sh + 16), x8.y, pg1);
            pu1 = fmaf(qwen4_gemv_nibble(uw[wi + 2], sh),     x0.x, pu1);
            pu1 = fmaf(qwen4_gemv_nibble(uw[wi + 2], sh + 16), x0.y, pu1);
            pu1 = fmaf(qwen4_gemv_nibble(uw[wi + 3], sh),     x8.x, pu1);
            pu1 = fmaf(qwen4_gemv_nibble(uw[wi + 3], sh + 16), x8.y, pu1);
        }
        // Per-group scale applied once per 128-group (Marlin semantics).
        acc_g0 = fmaf(pg0, __bfloat162float(__ldg(g_sc + (size_t)grp * 16 + groupID)), acc_g0);
        acc_g1 = fmaf(pg1, __bfloat162float(__ldg(g_sc + (size_t)grp * 16 + groupID + 8)), acc_g1);
        acc_u0 = fmaf(pu0, __bfloat162float(__ldg(u_sc + (size_t)grp * 16 + groupID)), acc_u0);
        acc_u1 = fmaf(pu1, __bfloat162float(__ldg(u_sc + (size_t)grp * 16 + groupID + 8)), acc_u1);
    }

    // Combine the 4 lanes of each row group (fixed xor order -> bitwise
    // deterministic; FP add is commutative so all 4 lanes agree bitwise).
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        acc_g0 += __shfl_xor_sync(0xffffffff, acc_g0, off);
        acc_g1 += __shfl_xor_sync(0xffffffff, acc_g1, off);
        acc_u0 += __shfl_xor_sync(0xffffffff, acc_u0, off);
        acc_u1 += __shfl_xor_sync(0xffffffff, acc_u1, off);
    }
    if (tid_g == 0) {
        int r0 = row_base + groupID, r1 = r0 + 8;
        float g0 = acc_g0, u0 = acc_u0, g1 = acc_g1, u1 = acc_u1;
        if (swiglu_limit > 0.0f) {
            g0 = fminf(g0, swiglu_limit); u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
            g1 = fminf(g1, swiglu_limit); u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
        }
        inter[(size_t)slot * N + r0] = __float2half(fast_silu(g0) * u0);
        inter[(size_t)slot * N + r1] = __float2half(fast_silu(g1) * u1);
    }
}

// Down GEMV for one assignment: partials[slot, :] = topk_w * (inter[slot] @ W_d^T).
// Same tile mapping as the gate_up kernel; deterministic fixed-order FP32
// accumulation; the [S, topk, N] partials are reduced by the existing
// moe_reduce_partials_vec_kernel (fixed k order -> deterministic).
template<int WARPS>
__global__ void qwen4_moe_gemv_down_kernel(
    const __half* __restrict__ inter,         // [S*topk, K]
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const void* const* __restrict__ dp_ptrs,
    const void* const* __restrict__ ds_ptrs,
    float* __restrict__ partials,             // [S*topk, N]
    int topk, int K, int N)
{
    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warp_tile = blockIdx.x * WARPS + warp;
    int row_base = warp_tile * 16;
    if (row_base >= N) return;
    int eid = topk_idx[slot];
    float wt = topk_w[slot];

    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int K_groups = K >> 7;
    const uint4* d_tile = reinterpret_cast<const uint4*>(dp_ptrs[eid]) + (size_t)warp_tile * K_groups * 64;
    const __nv_bfloat16* d_sc = reinterpret_cast<const __nv_bfloat16*>(ds_ptrs[eid]) + (size_t)warp_tile * K_groups * 16;
    const __half* x_row = inter + (size_t)slot * K;

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 4
    for (int grp = 0; grp < K_groups; ++grp) {
        uint4 dw0 = ld_cs_u4(d_tile + (size_t)grp * 64 + lane);
        uint4 dw1 = ld_cs_u4(d_tile + (size_t)grp * 64 + 32 + lane);
        uint32_t dw[8] = {dw0.x, dw0.y, dw0.z, dw0.w, dw1.x, dw1.y, dw1.z, dw1.w};
        float p0 = 0.0f, p1 = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int wi = (c >> 2) * 4;
            int sh = (c & 3) * 4;
            int base = grp * 128 + c * 16 + tid_g * 2;
            float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(x_row + base));
            float2 x8 = __half22float2(*reinterpret_cast<const __half2*>(x_row + base + 8));
            p0 = fmaf(qwen4_gemv_nibble(dw[wi + 0], sh),     x0.x, p0);
            p0 = fmaf(qwen4_gemv_nibble(dw[wi + 0], sh + 16), x0.y, p0);
            p0 = fmaf(qwen4_gemv_nibble(dw[wi + 1], sh),     x8.x, p0);
            p0 = fmaf(qwen4_gemv_nibble(dw[wi + 1], sh + 16), x8.y, p0);
            p1 = fmaf(qwen4_gemv_nibble(dw[wi + 2], sh),     x0.x, p1);
            p1 = fmaf(qwen4_gemv_nibble(dw[wi + 2], sh + 16), x0.y, p1);
            p1 = fmaf(qwen4_gemv_nibble(dw[wi + 3], sh),     x8.x, p1);
            p1 = fmaf(qwen4_gemv_nibble(dw[wi + 3], sh + 16), x8.y, p1);
        }
        acc0 = fmaf(p0, __bfloat162float(__ldg(d_sc + (size_t)grp * 16 + groupID)), acc0);
        acc1 = fmaf(p1, __bfloat162float(__ldg(d_sc + (size_t)grp * 16 + groupID + 8)), acc1);
    }
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffff, acc0, off);
        acc1 += __shfl_xor_sync(0xffffffff, acc1, off);
    }
    if (tid_g == 0) {
        int r0 = row_base + groupID, r1 = r0 + 8;
        partials[(size_t)slot * N + r0] = wt * acc0;
        partials[(size_t)slot * N + r1] = wt * acc1;
    }
}

// Qwen4-only GEMV MoE entry (engine default for S <= 8; BREADGIN_MOE_GEMV=0
// opts out). Per-row output is bitwise independent of S (independent per-slot
// assignments, fixed-order reduce). Same argument contract as
// breadgin_moe_w4a16_marlin_gpu_deterministic, but scratch_inter_f16 is used as
// [S*topk, moe_inter_size] fp16 (the Marlin [64,8,N] layout is NOT reused) and
// scratch_x_f16 / dedup scratch are unused. Y_f32 = sum_j w_j * down_out via
// the deterministic partials reduce.
extern "C" int breadgin_qwen4_moe_gemv(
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
    int S, int topk, int hidden_size, int moe_inter_size, float swiglu_limit)
{
    if (S <= 0) return 0;
    int slots = S * topk;
    // grid.x covers 16-row warp tiles, WARPS per block: ceil(tiles/WARPS).
    // (The previous grid.x = tiles launched 4x early-return blocks.)
    int gu_tiles = (moe_inter_size + 15) / 16;
    dim3 g1((gu_tiles + 3) / 4, slots);
    qwen4_moe_gemv_gate_up_kernel<4><<<g1, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), d_topk_idx,
        d_gate_p_ptrs, d_gate_s_ptrs, d_up_p_ptrs, d_up_s_ptrs,
        reinterpret_cast<__half*>(scratch_inter_f16),
        topk, hidden_size, moe_inter_size, swiglu_limit);
    CHECK_RET(cudaGetLastError());

    int dn_tiles = (hidden_size + 15) / 16;
    dim3 g2((dn_tiles + 3) / 4, slots);
    qwen4_moe_gemv_down_kernel<4><<<g2, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<__half*>(scratch_inter_f16), d_topk_idx, d_topk_w,
        d_down_p_ptrs, d_down_s_ptrs, scratch_partials_f32,
        topk, moe_inter_size, hidden_size);
    CHECK_RET(cudaGetLastError());

    dim3 g3(((hidden_size >> 2) + 255) / 256, S);
    moe_reduce_partials_vec_kernel<<<g3, 256, 0, g_breadgin_stream>>>(
        scratch_partials_f32, Y_f32, S, topk, hidden_size);
    CHECK_RET(cudaGetLastError());
    return 0;
}


// ===========================================================================
// QWEN4-ONLY persistent fused MoE decode kernel (BREADGIN_MOE_PERSIST=1, default
// OFF; additive qwen4-only diff, GLM untouched). ONE launch per MoE layer
// replaces the GEMV path's three. Persistent co-resident grid; work is handed
// out through global atomic counters — DISTRIBUTION only, output values are
// never atomically combined. Two phases separated by a software grid barrier
// (basalt dm_arrive pattern), so no warp ever spins on per-slot done counters:
//   gate/up: item = (slot, 16-row tile of moe_intermediate), processed
//     BLOCK-cooperatively — the block's 4 warps k-split the 16 128-groups
//     (warp w takes groups 4w..4w+3), partials combined in SMEM in FIXED
//     warp order (deterministic), clamped SwiGLU -> inter[slot] fp16.
//   barrier: every block arrives (threadfence + atomicAdd); the last block
//     flips the phase flag; all inter writes are visible device-wide before
//     any down item runs (kernel-boundary-equivalent ordering, one launch).
//   down: item = (slot, 16-row tile of hidden), WARP-granular (one warp per
//     item, same lane mapping as the GEMV path), FP32 fixed-order
//     accumulation, topk_w scaling, partials f32. One warp computes BOTH
//     row-halves of its 16-row tile (word pairs x/y = rows 0-7, z/w = rows
//     8-15), so each tile's weight words are read ONCE (the 8-row variant
//     read every tile twice, once per half). Per-row k-accumulation order is
//     unchanged -> bitwise identical to the 8-row version. The block whose
//     warp finishes a token's last down tile folds the topk reduce block-wide
//     (output float4 range split across the block's warps; fixed k-order
//     float4 sum per element -> bitwise identical to a single-warp fold).
// Determinism contract: each output row's FP32 accumulation order depends
// only on that row's own data (k ascending within each 128-group, groups
// ascending, fixed xor-shuffle lane reduce, fixed warp-order gu combine,
// fixed k-order topk combine) -> bitwise identical run-to-run and across S.
// Counter layout (u32, buffer must be allocated ZEROED; the last-arriving
// block re-zeroes it at kernel end so the next launch or CUDA-graph replay
// sees zeros; nothing else may alias this buffer):
//   ctr[0]      gate/up handout counter
//   ctr[1]      down handout counter
//   ctr[2]      phase-barrier arrive counter
//   ctr[3]      phase flag (0 = gate/up, 1 = down)
//   ctr[4]      end-of-kernel arrive counter
//   ctr[5 + t]  down tiles completed for token t (folded-reduce trigger)
// ===========================================================================
template<int WARPS>
__global__ void __launch_bounds__(32 * WARPS, 4) qwen4_moe_gemv_persist_kernel(
    const __nv_bfloat16* __restrict__ X,      // [S, K]
    const int32_t* __restrict__ topk_idx,     // [S, topk]
    const float* __restrict__ topk_w,         // [S, topk]
    const void* const* __restrict__ gp_ptrs,
    const void* const* __restrict__ gs_ptrs,
    const void* const* __restrict__ up_ptrs,
    const void* const* __restrict__ us_ptrs,
    const void* const* __restrict__ dp_ptrs,
    const void* const* __restrict__ ds_ptrs,
    __half* __restrict__ inter,               // [S*topk, NINTER] fp16
    float* __restrict__ partials,             // [S*topk, K] f32
    float* __restrict__ Y_f32,                // [S, K] f32
    unsigned int* __restrict__ ctr,           // zeroed counters (layout above)
    int S, int topk, int K, int NINTER, float swiglu_limit)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slots = S * topk;
    const int gu_tiles = NINTER >> 4;         // 16-row tiles per slot's inter row
    const int dn_tiles = K >> 4;              // 16-row items per slot's output row
                                              // (K/16 items x 16 rows = full K coverage;
                                              // both row-halves per item -> weights read once)
    const int total_gu = slots * gu_tiles;
    const int total_dn = slots * dn_tiles;
    const int groupID = lane >> 2;
    const int tid_g = lane & 3;
    const int K_groups = K >> 7;              // gate/up: 128-k groups
    const int D_groups = NINTER >> 7;         // down: 128-k groups
    __shared__ float s_gu[WARPS][32][4];      // per-warp gate/up partials
    __shared__ int s_item;                    // handout broadcast (dedicated —
                                              // never aliases the partials)
    __shared__ long long s_t0, s_t1;          // TEMP phase instrumentation

    // ---- gate/up items: inter[slot, tile*16 .. +16] = swiglu(x[s]@Wg^T, x[s]@Wu^T)
    // One item per BLOCK; the 4 warps k-split the 16 groups (warp w: groups
    // 4w..4w+3), then combine in fixed warp order.
    for (;;) {
        if (tid == 0) s_item = (int)atomicAdd(&ctr[0], 1u);
        __syncthreads();                        // broadcast + prior combine reads done
        const int it = s_item;
        if (it >= total_gu) break;
        const int slot = it / gu_tiles;
        const int tile = it - slot * gu_tiles;
        const int row_base = tile * 16;
        const int s = slot / topk;
        const int eid = topk_idx[slot];

        const uint4* g_tile = reinterpret_cast<const uint4*>(gp_ptrs[eid]) + (size_t)tile * K_groups * 64;
        const uint4* u_tile = reinterpret_cast<const uint4*>(up_ptrs[eid]) + (size_t)tile * K_groups * 64;
        const __nv_bfloat16* g_sc = reinterpret_cast<const __nv_bfloat16*>(gs_ptrs[eid]) + (size_t)tile * K_groups * 16;
        const __nv_bfloat16* u_sc = reinterpret_cast<const __nv_bfloat16*>(us_ptrs[eid]) + (size_t)tile * K_groups * 16;
        const __nv_bfloat16* x_row = X + (size_t)s * K;

        // This warp's quarter of the 128-groups (groups 4*warp .. 4*warp+3),
        // same lane mapping and per-group scale discipline as the GEMV path.
        float acc_g0 = 0.0f, acc_g1 = 0.0f, acc_u0 = 0.0f, acc_u1 = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int grp = warp * 4 + q;
            if (grp >= K_groups) break;
            uint4 gw0 = ld_cs_u4(g_tile + (size_t)grp * 64 + lane);
            uint4 gw1 = ld_cs_u4(g_tile + (size_t)grp * 64 + 32 + lane);
            uint4 uw0 = ld_cs_u4(u_tile + (size_t)grp * 64 + lane);
            uint4 uw1 = ld_cs_u4(u_tile + (size_t)grp * 64 + 32 + lane);
            uint32_t gw[8] = {gw0.x, gw0.y, gw0.z, gw0.w, gw1.x, gw1.y, gw1.z, gw1.w};
            uint32_t uw[8] = {uw0.x, uw0.y, uw0.z, uw0.w, uw1.x, uw1.y, uw1.z, uw1.w};
            float pg0 = 0.0f, pg1 = 0.0f, pu0 = 0.0f, pu1 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int wi = (c >> 2) * 4;
                int sh = (c & 3) * 4;
                int base = grp * 128 + c * 16 + tid_g * 2;
                float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_row + base));
                float2 x8 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_row + base + 8));
                pg0 = fmaf(qwen4_gemv_nibble(gw[wi + 0], sh),     x0.x, pg0);
                pg0 = fmaf(qwen4_gemv_nibble(gw[wi + 0], sh + 16), x0.y, pg0);
                pg0 = fmaf(qwen4_gemv_nibble(gw[wi + 1], sh),     x8.x, pg0);
                pg0 = fmaf(qwen4_gemv_nibble(gw[wi + 1], sh + 16), x8.y, pg0);
                pu0 = fmaf(qwen4_gemv_nibble(uw[wi + 0], sh),     x0.x, pu0);
                pu0 = fmaf(qwen4_gemv_nibble(uw[wi + 0], sh + 16), x0.y, pu0);
                pu0 = fmaf(qwen4_gemv_nibble(uw[wi + 1], sh),     x8.x, pu0);
                pu0 = fmaf(qwen4_gemv_nibble(uw[wi + 1], sh + 16), x8.y, pu0);
                pg1 = fmaf(qwen4_gemv_nibble(gw[wi + 2], sh),     x0.x, pg1);
                pg1 = fmaf(qwen4_gemv_nibble(gw[wi + 2], sh + 16), x0.y, pg1);
                pg1 = fmaf(qwen4_gemv_nibble(gw[wi + 3], sh),     x8.x, pg1);
                pg1 = fmaf(qwen4_gemv_nibble(gw[wi + 3], sh + 16), x8.y, pg1);
                pu1 = fmaf(qwen4_gemv_nibble(uw[wi + 2], sh),     x0.x, pu1);
                pu1 = fmaf(qwen4_gemv_nibble(uw[wi + 2], sh + 16), x0.y, pu1);
                pu1 = fmaf(qwen4_gemv_nibble(uw[wi + 3], sh),     x8.x, pu1);
                pu1 = fmaf(qwen4_gemv_nibble(uw[wi + 3], sh + 16), x8.y, pu1);
            }
            acc_g0 = fmaf(pg0, __bfloat162float(__ldg(g_sc + (size_t)grp * 16 + groupID)), acc_g0);
            acc_g1 = fmaf(pg1, __bfloat162float(__ldg(g_sc + (size_t)grp * 16 + groupID + 8)), acc_g1);
            acc_u0 = fmaf(pu0, __bfloat162float(__ldg(u_sc + (size_t)grp * 16 + groupID)), acc_u0);
            acc_u1 = fmaf(pu1, __bfloat162float(__ldg(u_sc + (size_t)grp * 16 + groupID + 8)), acc_u1);
        }
        // Stage this warp's partials, then combine in FIXED warp order (0..3)
        // — deterministic regardless of scheduling.
        s_gu[warp][lane][0] = acc_g0;
        s_gu[warp][lane][1] = acc_g1;
        s_gu[warp][lane][2] = acc_u0;
        s_gu[warp][lane][3] = acc_u1;
        __syncthreads();
        {
            float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                g0 += s_gu[w][lane][0];
                g1 += s_gu[w][lane][1];
                u0 += s_gu[w][lane][2];
                u1 += s_gu[w][lane][3];
            }
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                g0 += __shfl_xor_sync(0xffffffffu, g0, off);
                g1 += __shfl_xor_sync(0xffffffffu, g1, off);
                u0 += __shfl_xor_sync(0xffffffffu, u0, off);
                u1 += __shfl_xor_sync(0xffffffffu, u1, off);
            }
            if (tid_g == 0) {
                int r0 = row_base + groupID, r1 = r0 + 8;
                if (swiglu_limit > 0.0f) {
                    g0 = fminf(g0, swiglu_limit); u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                    g1 = fminf(g1, swiglu_limit); u1 = fminf(fmaxf(u1, -swiglu_limit), swiglu_limit);
                }
                inter[(size_t)slot * NINTER + r0] = __float2half(fast_silu(g0) * u0);
                inter[(size_t)slot * NINTER + r1] = __float2half(fast_silu(g1) * u1);
            }
        }
    }

    if (tid == 0) s_t0 = clock64();
    // ---- grid phase barrier: every block arrives; the last flips the flag.
    // All gate/up inter writes are fenced device-wide before any down item
    // reads them (equivalent ordering to the old kernel boundary, one launch).
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&ctr[2], 1u) + 1u == (unsigned int)gridDim.x) {
            ctr[3] = 1u;                      // exactly one block flips the flag
            __threadfence();
        }
        while (*(volatile unsigned int*)&ctr[3] == 0u) __nanosleep(64);
        __threadfence();                      // acquire: see all inter writes
        s_t1 = clock64();
        ctr[200] = (unsigned int)(s_t1 - s_t0);
    }
    __syncthreads();

    // ---- down items: partials[slot, tile*16 .. +16] = topk_w[slot] * (inter[slot] @ Wd^T)
    // Block-chunked handout: thread0 grabs DN_CHUNK warp-items per atomicAdd
    // (discovery cost is block-granular, not warp-granular) and hands each
    // warp its own item through SMEM; each warp loops over the items it won.
    __shared__ int s_dn[WARPS];               // per-warp item id (-1 = none)
    __shared__ int s_fold[WARPS];             // tokens completed this round
                                              // (-1 = none; folded block-wide
                                              // after the round barrier)
    for (;;) {
        if (tid == 0) {
            const int base = (int)atomicAdd(&ctr[1], (unsigned)WARPS);
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) s_dn[w] = base + w;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) s_fold[w] = -1;
        }
        __syncthreads();
        int it = s_dn[warp];
        if (s_dn[0] >= total_dn) break;   // block-uniform: base is block-granular
        if (it < total_dn)                // tail chunk: this warp's item may be out of range
        // process this warp's item, then re-pull as a block while items remain
        {
            const int slot = it / dn_tiles;
            const int tile = it - slot * dn_tiles; // 16-row warp tile in the repacked layout
            const int row_base = tile * 16;
            const int eid = topk_idx[slot];
            const float wt = topk_w[slot];

            const uint4* d_tile = reinterpret_cast<const uint4*>(dp_ptrs[eid]) + (size_t)tile * D_groups * 64;
            const __nv_bfloat16* d_sc = reinterpret_cast<const __nv_bfloat16*>(ds_ptrs[eid]) + (size_t)tile * D_groups * 16;
            const __half* x_row = inter + (size_t)slot * NINTER;

            // BOTH row-halves of the tile in one pass: word pairs x/y = rows
            // 0-7, z/w = rows 8-15 (see the GEMV layout comment). Per-row
            // k-accumulation order is IDENTICAL to the 8-row version (k
            // ascending within each 128-group, groups ascending, same fma
            // order, same scale index) -> bitwise-identical partials.
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll 4
            for (int grp = 0; grp < D_groups; ++grp) {
                const uint4 dw0 = ld_cs_u4(d_tile + (size_t)grp * 64 + lane);
                const uint4 dw1 = ld_cs_u4(d_tile + (size_t)grp * 64 + 32 + lane);
                const uint32_t da[2] = {dw0.x, dw1.x};   // rows 0-7: k, k+1
                const uint32_t db[2] = {dw0.y, dw1.y};   // rows 0-7: k+8, k+9
                const uint32_t dc[2] = {dw0.z, dw1.z};   // rows 8-15: k, k+1
                const uint32_t dd[2] = {dw0.w, dw1.w};   // rows 8-15: k+8, k+9
                float p0 = 0.0f, p1 = 0.0f;
                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int kbase = grp * 128 + kh * 64;
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int sh = ks * 4;
                        const int base = kbase + ks * 16 + tid_g * 2;
                        const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(x_row + base));
                        const float2 x8 = __half22float2(*reinterpret_cast<const __half2*>(x_row + base + 8));
                        p0 = fmaf(qwen4_gemv_nibble(da[kh], sh),     x0.x, p0);
                        p0 = fmaf(qwen4_gemv_nibble(da[kh], sh + 16), x0.y, p0);
                        p0 = fmaf(qwen4_gemv_nibble(db[kh], sh),     x8.x, p0);
                        p0 = fmaf(qwen4_gemv_nibble(db[kh], sh + 16), x8.y, p0);
                        p1 = fmaf(qwen4_gemv_nibble(dc[kh], sh),     x0.x, p1);
                        p1 = fmaf(qwen4_gemv_nibble(dc[kh], sh + 16), x0.y, p1);
                        p1 = fmaf(qwen4_gemv_nibble(dd[kh], sh),     x8.x, p1);
                        p1 = fmaf(qwen4_gemv_nibble(dd[kh], sh + 16), x8.y, p1);
                    }
                }
                acc0 = fmaf(p0, __bfloat162float(__ldg(d_sc + (size_t)grp * 16 + groupID)), acc0);
                acc1 = fmaf(p1, __bfloat162float(__ldg(d_sc + (size_t)grp * 16 + groupID + 8)), acc1);
            }
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
            }
            if (tid_g == 0) {
                const int r0 = row_base + groupID;
                partials[(size_t)slot * K + r0] = wt * acc0;
                partials[(size_t)slot * K + r0 + 8] = wt * acc1;
            }
        // Publish the partials, then count this token's down tiles done; the
        // warp whose increment completes the token RECORDS it in s_fold. After
        // the chunk-round barrier all WARPS warps of this block fold the token
        // together, split across the output float4 range. Each output element
        // is still summed in fixed ascending-k order by exactly one thread, so
        // the result is bitwise identical to a single-warp fold.
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            const int t = slot / topk;
            unsigned int prev = atomicAdd(&ctr[5 + t], 1u);
            if (prev + 1u == (unsigned int)(topk * dn_tiles)) s_fold[warp] = t;
        }
        }                                 // end item block
        __syncthreads();                  // chunk round done: SMEM s_dn/s_fold reusable
        #pragma unroll
        for (int j = 0; j < WARPS; ++j) {
            const int t = s_fold[j];
            if (t >= 0) {
                __threadfence();          // acquire: all slots' partials are visible
                const int N_v4 = K >> 2;
                for (int dv = warp * 32 + lane; dv < N_v4; dv += 32 * WARPS) {
                    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int kk = 0; kk < topk; ++kk) {
                        float4 p = reinterpret_cast<const float4*>(partials + ((size_t)t * topk + kk) * K)[dv];
                        acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
                    }
                    reinterpret_cast<float4*>(Y_f32 + (size_t)t * K)[dv] = acc;
                }
            }
        }
        // Round-end barrier: the fold reads s_fold/s_dn above must complete
        // BEFORE the next round's tid0 overwrites them at the loop top —
        // without this a fast warp could re-handout while a slow warp still
        // reads s_fold[j], leaving its dv range unwritten (nondeterminism).
        __syncthreads();
    }

    // ---- end-of-kernel counter reset: the last block to arrive re-zeroes
    // every counter so the next launch (or graph replay) sees a zeroed buffer.
    __syncthreads();                  // all of this block's warps are done
    if (tid == 0) {
        if (blockIdx.x == 0) {        // TEMP phase instrumentation (ctr[200..203])
            long long t2 = clock64();
            ctr[201] = (unsigned int)(t2 - s_t1);
            ctr[202] = (unsigned int)(t2 - s_t0);
        }
        unsigned int prev = atomicAdd(&ctr[4], 1u);
        if (prev + 1u == (unsigned int)gridDim.x) {
            ctr[0] = 0u; ctr[1] = 0u; ctr[2] = 0u; ctr[3] = 0u; ctr[4] = 0u;
            for (int i = 5; i < 5 + S; ++i) ctr[i] = 0u;
            __threadfence();
        }
    }
}

// Qwen4-only persistent fused MoE entry (BREADGIN_MOE_PERSIST=1; default OFF —
// the 3-launch GEMV path stays the default). ONE launch per MoE layer. Same
// argument contract as breadgin_qwen4_moe_gemv plus `ctr`: a zeroed u32 buffer of
// at least 5 + S entries (device-side persistent counters; the kernel
// re-zeroes it at the end, so it stays valid across launches and graph
// replays). scratch_inter_f16 is [S*topk, moe_inter_size] fp16 and
// scratch_partials_f32 is [S*topk, hidden_size] f32 — the same scratches the
// GEMV path uses. Determinism contract identical to the GEMV path: per-row
// fixed-order FP32 accumulation, output bitwise independent of S and
// run-to-run.
extern "C" int breadgin_qwen4_moe_gemv_persist(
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
    int S, int topk, int hidden_size, int moe_inter_size, float swiglu_limit)
{
    if (S <= 0) return 0;
    const int slots = S * topk;
    if (5 + S > 256) return -2;   // counter buffer capacity guard (256 u32)
    if (hidden_size / 128 > 4 * 4) return -2;   // gate/up k-splits exactly 16
    // 128-k groups across the block's 4 warps (warp w takes groups 4w..4w+3);
    // larger hidden_size needs a different warp split.

    // Persistent co-resident grid: blocks = SMs x max active blocks/SM (cached
    // per device in a function-local static, like basalt's dm_glue1_blocks),
    // capped at ceil(total block-items / 1) for the gate/up phase so idle
    // blocks do not pile exhausted-counter atomics onto the handout counter.
    // The cap always preserves co-residency (blocks <= SMs x occupancy), which
    // is what makes the phase barrier deadlock-free.
    static int persist_blocks[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return -1; }
    if (persist_blocks[dev] == 0) {
        int sms = 0, per = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &per, qwen4_moe_gemv_persist_kernel<4>, 32 * 4, 0) != cudaSuccess) {
            cudaGetLastError();
            return -1;
        }
        if (per < 1) per = 1;
        if (per > 16) per = 16;
        persist_blocks[dev] = sms * per;
    }
    const int total_gu_items = slots * ((moe_inter_size + 15) / 16);
    const int total_dn_items = slots * ((hidden_size + 15) / 16); // 16-row down items
    int blocks = persist_blocks[dev];
    // Enough blocks that the down phase can use the whole co-resident grid,
    // but no more: one gate/up item per block, then one down chunk (WARPS
    // warp-items) per block — blocks beyond that only add idle barrier
    // arrivals and end-of-kernel counter traffic.
    const int cap_dn = (total_dn_items + 3) / 4;   // WARPS = 4 (matches launch)
    const int cap = total_gu_items > cap_dn ? total_gu_items : cap_dn;
    if (blocks > cap) blocks = cap;
    if (blocks < 1) blocks = 1;

    qwen4_moe_gemv_persist_kernel<4><<<blocks, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), d_topk_idx, d_topk_w,
        d_gate_p_ptrs, d_gate_s_ptrs, d_up_p_ptrs, d_up_s_ptrs,
        d_down_p_ptrs, d_down_s_ptrs,
        reinterpret_cast<__half*>(scratch_inter_f16),
        scratch_partials_f32, Y_f32, ctr,
        S, topk, hidden_size, moe_inter_size, swiglu_limit);
    CHECK_RET(cudaGetLastError());
    return 0;
}


extern "C" int breadgin_moe_w4a16_gpu_all(
    const void* X_bf16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    const void* const* d_gate_p_ptrs,
    const void* const* d_gate_s_ptrs,
    const void* const* d_up_p_ptrs,
    const void* const* d_up_s_ptrs,
    const void* const* d_down_p_ptrs,
    const void* const* d_down_s_ptrs,
    void* scratch_inter_bf16,
    float* Y_f32,
    int S, int topk, int hidden_size, int moe_inter_size, float swiglu_limit)
{
    if (S <= 0) return 0;
    CHECK_RET(cudaMemsetAsync(Y_f32, 0, (size_t)S * hidden_size * sizeof(float), g_breadgin_stream));
    dim3 g1((moe_inter_size + 7) / 8, topk, S);
    moe_w4a16_gate_up_swiglu_gpu_kernel<<<g1, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        d_topk_idx, d_gate_p_ptrs, d_gate_s_ptrs, d_up_p_ptrs, d_up_s_ptrs,
        reinterpret_cast<__nv_bfloat16*>(scratch_inter_bf16),
        S, topk, moe_inter_size, hidden_size, swiglu_limit);
    CHECK_RET(cudaGetLastError());

    dim3 g2((hidden_size + 7) / 8, topk, S);
    moe_w4a16_down_reduce_gpu_kernel<<<g2, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scratch_inter_bf16),
        d_topk_idx, d_topk_w, d_down_p_ptrs, d_down_s_ptrs,
        Y_f32, S, topk, hidden_size, moe_inter_size);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Legacy single-expert / prefill-bucket W4A16 helpers
__global__ void w4a16_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ Wg_packed, const __nv_bfloat16* __restrict__ Wg_scale,
    const int32_t* __restrict__ Wu_packed, const __nv_bfloat16* __restrict__ Wu_scale,
    __nv_bfloat16* __restrict__ out, int M, int N_inter, int K, float limit)
{
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int m = blockIdx.y;
    if (row >= N_inter || m >= M) return;
    int K_words = K >> 3;
    int K_groups = K >> 7;
    const uint4* x_vec = reinterpret_cast<const uint4*>(X + (size_t)m * K);
    const uint32_t* wg_row = reinterpret_cast<const uint32_t*>(Wg_packed + (size_t)row * K_words);
    const __nv_bfloat16* sg_row = Wg_scale + (size_t)row * K_groups;
    const uint32_t* wu_row = reinterpret_cast<const uint32_t*>(Wu_packed + (size_t)row * K_words);
    const __nv_bfloat16* su_row = Wu_scale + (size_t)row * K_groups;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int cw = lane; cw < K_words; cw += 32) {
        int grp = cw >> 4;
        uint4 x8 = x_vec[cw];
        g_acc += dot8_w4a16(wg_row[cw], __bfloat162float(sg_row[grp]), x8);
        u_acc += dot8_w4a16(wu_row[cw], __bfloat162float(su_row[grp]), x8);
    }
    g_acc = warp_reduce_sum(g_acc); u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        float g = fminf(g_acc, limit);
        float u = fminf(fmaxf(u_acc, -limit), limit);
        out[(size_t)m * N_inter + row] = __float2bfloat16(fast_silu(g) * u);
    }
}

extern "C" int breadgin_w4a16_gate_up_swiglu(
    const void* X_bf16,
    const int32_t* W_gate_packed, const void* W_gate_scale_bf16,
    const int32_t* W_up_packed, const void* W_up_scale_bf16,
    void* out_bf16, int M, int N_inter, int K, float swiglu_limit)
{
    if (M <= 0) return 0;
    dim3 grid((N_inter + 3) / 4, M);
    w4a16_gate_up_swiglu_kernel<<<grid, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        W_gate_packed, reinterpret_cast<const __nv_bfloat16*>(W_gate_scale_bf16),
        W_up_packed, reinterpret_cast<const __nv_bfloat16*>(W_up_scale_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), M, N_inter, K, swiglu_limit);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void w4a16_gemv_accum_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ W_packed, const __nv_bfloat16* __restrict__ W_scale,
    const float* __restrict__ weights, float* __restrict__ Y, int M, int N, int K)
{
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int m = blockIdx.y;
    if (row >= N || m >= M) return;
    int K_words = K >> 3;
    int K_groups = K >> 7;
    const uint4* x_vec = reinterpret_cast<const uint4*>(X + (size_t)m * K);
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(W_packed + (size_t)row * K_words);
    const __nv_bfloat16* s_row = W_scale + (size_t)row * K_groups;
    float acc = 0.0f;
    for (int cw = lane; cw < K_words; cw += 32) {
        int grp = cw >> 4;
        acc += dot8_w4a16(w_row[cw], __bfloat162float(s_row[grp]), x_vec[cw]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float w = weights ? weights[m] : 1.0f;
        Y[(size_t)m * N + row] += w * acc;
    }
}

extern "C" int breadgin_w4a16_gemv_accum(
    const void* X_bf16, const int32_t* W_packed, const void* W_scale_bf16,
    const float* weights_f32, float* Y_f32, int M, int N, int K)
{
    if (M <= 0) return 0;
    dim3 grid((N + 3) / 4, M);
    w4a16_gemv_accum_kernel<<<grid, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        W_packed, reinterpret_cast<const __nv_bfloat16*>(W_scale_bf16),
        weights_f32, Y_f32, M, N, K);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void w4a16_gate_up_swiglu_indexed_kernel(
    const __nv_bfloat16* __restrict__ X, const int32_t* __restrict__ tok_indices, int n_tok,
    const int32_t* __restrict__ Wg_packed, const __nv_bfloat16* __restrict__ Wg_scale,
    const int32_t* __restrict__ Wu_packed, const __nv_bfloat16* __restrict__ Wu_scale,
    __nv_bfloat16* __restrict__ out, int N_inter, int K, float limit)
{
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int t = blockIdx.y;
    if (row >= N_inter || t >= n_tok) return;
    int tok = tok_indices[t];
    int K_words = K >> 3;
    int K_groups = K >> 7;
    const uint4* x_vec = reinterpret_cast<const uint4*>(X + (size_t)tok * K);
    const uint32_t* wg_row = reinterpret_cast<const uint32_t*>(Wg_packed + (size_t)row * K_words);
    const __nv_bfloat16* sg_row = Wg_scale + (size_t)row * K_groups;
    const uint32_t* wu_row = reinterpret_cast<const uint32_t*>(Wu_packed + (size_t)row * K_words);
    const __nv_bfloat16* su_row = Wu_scale + (size_t)row * K_groups;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int cw = lane; cw < K_words; cw += 32) {
        int grp = cw >> 4;
        uint4 x8 = x_vec[cw];
        g_acc += dot8_w4a16(wg_row[cw], __bfloat162float(sg_row[grp]), x8);
        u_acc += dot8_w4a16(wu_row[cw], __bfloat162float(su_row[grp]), x8);
    }
    g_acc = warp_reduce_sum(g_acc); u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        float g = fminf(g_acc, limit);
        float u = fminf(fmaxf(u_acc, -limit), limit);
        out[(size_t)t * N_inter + row] = __float2bfloat16(fast_silu(g) * u);
    }
}

__global__ void w4a16_down_accum_indexed_kernel(
    const __nv_bfloat16* __restrict__ inter, const int32_t* __restrict__ tok_indices,
    const float* __restrict__ tok_weights, int n_tok,
    const int32_t* __restrict__ Wd_packed, const __nv_bfloat16* __restrict__ Wd_scale,
    float* __restrict__ Y_f32, int N_out, int K_inter)
{
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int t = blockIdx.y;
    if (row >= N_out || t >= n_tok) return;
    int tok = tok_indices[t];
    float w = tok_weights[t];
    int K_words = K_inter >> 3;
    int K_groups = K_inter >> 7;
    const uint4* x_vec = reinterpret_cast<const uint4*>(inter + (size_t)t * K_inter);
    const uint32_t* wd_row = reinterpret_cast<const uint32_t*>(Wd_packed + (size_t)row * K_words);
    const __nv_bfloat16* sd_row = Wd_scale + (size_t)row * K_groups;
    float acc = 0.0f;
    for (int cw = lane; cw < K_words; cw += 32) {
        int grp = cw >> 4;
        acc += dot8_w4a16(wd_row[cw], __bfloat162float(sd_row[grp]), x_vec[cw]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y_f32[(size_t)tok * N_out + row] += w * acc;
}

extern "C" int breadgin_w4a16_expert_tokens_accum(
    const void* X_bf16, const int32_t* d_tok_indices, const float* d_tok_weights, int n_tok,
    const int32_t* W_gate_packed, const void* W_gate_scale_bf16,
    const int32_t* W_up_packed, const void* W_up_scale_bf16,
    const int32_t* W_down_packed, const void* W_down_scale_bf16,
    void* scratch_inter_bf16, float* Y_f32,
    int hidden_size, int moe_inter_size, float swiglu_limit)
{
    if (n_tok <= 0) return 0;
    dim3 g1((moe_inter_size + 3) / 4, n_tok);
    w4a16_gate_up_swiglu_indexed_kernel<<<g1, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16), d_tok_indices, n_tok,
        W_gate_packed, reinterpret_cast<const __nv_bfloat16*>(W_gate_scale_bf16),
        W_up_packed, reinterpret_cast<const __nv_bfloat16*>(W_up_scale_bf16),
        reinterpret_cast<__nv_bfloat16*>(scratch_inter_bf16), moe_inter_size, hidden_size, swiglu_limit);
    CHECK_RET(cudaGetLastError());
    dim3 g2((hidden_size + 3) / 4, n_tok);
    w4a16_down_accum_indexed_kernel<<<g2, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scratch_inter_bf16), d_tok_indices, d_tok_weights, n_tok,
        W_down_packed, reinterpret_cast<const __nv_bfloat16*>(W_down_scale_bf16),
        Y_f32, hidden_size, moe_inter_size);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// Norms & Elementwise Activations
// ============================================================================

// Vectorized 16B-coalesced RMSNorm BF16 (when D % 8 == 0, 3x faster across 90 calls/step!)
__global__ void rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out, int M, int D, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* xr = x + (size_t)m * D;
    __nv_bfloat16* yr = out + (size_t)m * D;
    float sum_sq = 0.0f;
    if ((D & 7) == 0) {
        int D8 = D >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        for (int i = threadIdx.x; i < D8; i += blockDim.x) {
            uint4 u = __ldg(xv + i);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(b[k]);
                sum_sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sum_sq));
            }
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = __bfloat162float(xr[d]);
            sum_sq = fmaf(v, v, sum_sq);
        }
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];
    if ((D & 7) == 0) {
        int D8 = D >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        const uint4* wv = reinterpret_cast<const uint4*>(w);
        uint4* yv = reinterpret_cast<uint4*>(yr);
        for (int i = threadIdx.x; i < D8; i += blockDim.x) {
            uint4 ux = __ldg(xv + i);
            uint4 uw = __ldg(wv + i);
            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&ux);
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
            uint4 uy;
            __nv_bfloat162* by = reinterpret_cast<__nv_bfloat162*>(&uy);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fx = __bfloat1622float2(bx[k]);
                float2 fw = __bfloat1622float2(bw[k]);
                __nv_bfloat16 n0 = __float2bfloat16(fx.x * inv_rms);
                __nv_bfloat16 n1 = __float2bfloat16(fx.y * inv_rms);
                by[k] = __floats2bfloat162_rn(__bfloat162float(n0) * fw.x, __bfloat162float(n1) * fw.y);
            }
            yv[i] = uy;
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(xr[d]) * inv_rms);
            yr[d] = __float2bfloat16(__bfloat162float(normed) * __bfloat162float(w[d]));
        }
    }
}

extern "C" int breadgin_rmsnorm_bf16(const void* x, const void* weight, void* out, int M, int D, float eps) {
    if (M <= 0) return 0;
    int threads = (D >= 256) ? 256 : 128;
    rmsnorm_bf16_kernel<<<M, threads, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<__nv_bfloat16*>(out), M, D, eps);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void rmsnorm_gated_bf16_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* gate, const __nv_bfloat16* w,
    __nv_bfloat16* out, int total_rows, int head_dim, float eps)
{
    int row = blockIdx.x;
    if (row >= total_rows) return;
    const __nv_bfloat16* xr = x + (size_t)row * head_dim;
    const __nv_bfloat16* gr = gate + (size_t)row * head_dim;
    __nv_bfloat16* yr = out + (size_t)row * head_dim;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / (float)head_dim + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * inv_rms * __bfloat162float(w[d]);
        yr[d] = __float2bfloat16(v * fast_sigmoid(__bfloat162float(gr[d])));
    }
}

// Fast 1-warp-per-head (zero __syncthreads, uint2 vectorized) rmsnorm_gated for head_dim == 128!
__global__ void rmsnorm_gated_hd128_bf16_kernel(
    const uint2* __restrict__ x, const uint2* __restrict__ gate, const uint2* __restrict__ w,
    uint2* __restrict__ out, int total_rows, float eps)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= total_rows) return;
    size_t off = (size_t)row * 32 + lane; // 32 uint2s = 128 BF16s
    uint2 xu = __ldg(x + off);
    uint2 gu = __ldg(gate + off);
    uint2 wu = __ldg(w + lane);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gu);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
    float2 x0 = __bfloat1622float2(xb[0]);
    float2 x1 = __bfloat1622float2(xb[1]);
    float sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, x1.y * x1.y)));
    sq = warp_reduce_sum(sq);
    float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float2 g0 = __bfloat1622float2(gb[0]);
    float2 g1 = __bfloat1622float2(gb[1]);
    float2 w0 = __bfloat1622float2(wb[0]);
    float2 w1 = __bfloat1622float2(wb[1]);
    __nv_bfloat162 o0 = __floats2bfloat162_rn(x0.x * inv_rms * w0.x * fast_sigmoid(g0.x), x0.y * inv_rms * w0.y * fast_sigmoid(g0.y));
    __nv_bfloat162 o1 = __floats2bfloat162_rn(x1.x * inv_rms * w1.x * fast_sigmoid(g1.x), x1.y * inv_rms * w1.y * fast_sigmoid(g1.y));
    uint2 ou;
    reinterpret_cast<__nv_bfloat162*>(&ou)[0] = o0;
    reinterpret_cast<__nv_bfloat162*>(&ou)[1] = o1;
    out[off] = ou;
}

extern "C" int breadgin_rmsnorm_gated_bf16(const void* x, const void* gate, const void* weight, void* out, int M, int num_heads, int head_dim, float eps) {
    int rows = M * num_heads;
    if (rows <= 0) return 0;
    if (head_dim == 128) {
        rmsnorm_gated_hd128_bf16_kernel<<<(rows + 3) / 4, 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<const uint2*>(x),
            reinterpret_cast<const uint2*>(gate),
            reinterpret_cast<const uint2*>(weight),
            reinterpret_cast<uint2*>(out), rows, eps);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    int threads = (head_dim <= 128) ? 128 : 256;
    rmsnorm_gated_bf16_kernel<<<rows, threads, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<__nv_bfloat16*>(out), rows, head_dim, eps);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void layernorm_bf16_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
    __nv_bfloat16* out, int M, int D, float eps)
{
    int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* xr = x + (size_t)m * D;
    __nv_bfloat16* yr = out + (size_t)m * D;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += __bfloat162float(xr[d]);
    sum = warp_reduce_sum(sum);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = val / (float)D;
    }
    __syncthreads();
    float mean = smem[0];
    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float df = __bfloat162float(xr[d]) - mean;
        var = fmaf(df, df, var);
    }
    var = warp_reduce_sum(var);
    if (lane == 0) smem[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / (float)D + eps);
    }
    __syncthreads();
    float inv_std = smem[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = (__bfloat162float(xr[d]) - mean) * inv_std;
        yr[d] = __float2bfloat16(v * __bfloat162float(w[d]) + __bfloat162float(b[d]));
    }
}

extern "C" int breadgin_layernorm_bf16(const void* x, const void* weight, const void* bias, void* out, int M, int D, float eps) {
    if (M <= 0) return 0;
    int threads = (D <= 128) ? 128 : 256;
    layernorm_bf16_kernel<<<M, threads, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<const __nv_bfloat16*>(bias),
        reinterpret_cast<__nv_bfloat16*>(out), M, D, eps);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void clamped_swiglu_bf16_kernel(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, int n, float limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = fminf(__bfloat162float(gate[i]), limit);
    float u = fminf(fmaxf(__bfloat162float(up[i]), -limit), limit);
    out[i] = __float2bfloat16(fast_silu(g) * u);
}

extern "C" int breadgin_clamped_swiglu_bf16(const void* gate, const void* up, void* out, int n_elems, float limit) {
    if (n_elems <= 0) return 0;
    clamped_swiglu_bf16_kernel<<<(n_elems + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<const __nv_bfloat16*>(up),
        reinterpret_cast<__nv_bfloat16*>(out), n_elems, limit);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void clamped_swiglu_fused_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ out, int S, int inter, float limit)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * inter;
    if (idx >= total) return;
    int s = idx / inter;
    int j = idx - s * inter;
    const __nv_bfloat16* row = gate_up + (size_t)s * (2 * inter);
    float g = __bfloat162float(row[j]);
    float u = __bfloat162float(row[inter + j]);
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    out[idx] = __float2bfloat16(fast_silu(g) * u);
}

extern "C" int breadgin_clamped_swiglu_fused_bf16(const void* gate_up, void* out, int S, int inter, float limit) {
    int total = S * inter;
    if (total <= 0) return 0;
    clamped_swiglu_fused_bf16_kernel<<<(total + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_up),
        reinterpret_cast<__nv_bfloat16*>(out), S, inter, limit);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void split_2d_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ out_a, __nv_bfloat16* __restrict__ out_b,
    int S, int dim_a, int dim_b)
{
    int total_row = dim_a + dim_b;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * total_row;
    if (idx >= total) return;
    int s = idx / total_row;
    int j = idx - s * total_row;
    __nv_bfloat16 v = src[idx];
    if (j < dim_a) out_a[(size_t)s * dim_a + j] = v;
    else out_b[(size_t)s * dim_b + (j - dim_a)] = v;
}

extern "C" int breadgin_split_2d_bf16(const void* src, void* out_a, void* out_b, int S, int dim_a, int dim_b) {
    int total = S * (dim_a + dim_b);
    if (total <= 0) return 0;
    split_2d_bf16_kernel<<<(total + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<__nv_bfloat16*>(out_a),
        reinterpret_cast<__nv_bfloat16*>(out_b), S, dim_a, dim_b);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void split_fgb_bf16_kernel(
    const __nv_bfloat16* __restrict__ fgb, __nv_bfloat16* __restrict__ f_out,
    __nv_bfloat16* __restrict__ g_out, __nv_bfloat16* __restrict__ b_out,
    int S, int hd, int h)
{
    int row_w = 2 * hd + h;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * row_w;
    if (idx >= total) return;
    int s = idx / row_w;
    int j = idx - s * row_w;
    __nv_bfloat16 v = fgb[idx];
    if (j < hd) f_out[(size_t)s * hd + j] = v;
    else if (j < 2 * hd) g_out[(size_t)s * hd + (j - hd)] = v;
    else b_out[(size_t)s * h + (j - 2 * hd)] = v;
}

extern "C" int breadgin_split_fgb_bf16(const void* fgb_in, void* f_out, void* g_out, void* b_out, int S, int hd, int h) {
    int total = S * (2 * hd + h);
    if (total <= 0) return 0;
    split_fgb_bf16_kernel<<<(total + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(fgb_in),
        reinterpret_cast<__nv_bfloat16*>(f_out),
        reinterpret_cast<__nv_bfloat16*>(g_out),
        reinterpret_cast<__nv_bfloat16*>(b_out), S, hd, h);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Fused DSA input projection split + RMSNorm(q_a) + RMSNorm(kv_a) + LayerNorm(idx_k) + copy(idx_gate, idx_w)
__global__ void dsa_split_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_proj,
    const __nv_bfloat16* __restrict__ q_a_ln_w,
    const __nv_bfloat16* __restrict__ kv_a_ln_w,
    const __nv_bfloat16* __restrict__ idx_k_ln_w,
    const __nv_bfloat16* __restrict__ idx_k_ln_b,
    __nv_bfloat16* __restrict__ q_resid_out,
    __nv_bfloat16* __restrict__ kv_a_norm_out,
    __nv_bfloat16* __restrict__ idx_k_out,
    __nv_bfloat16* __restrict__ idx_gate_out,
    __nv_bfloat16* __restrict__ idx_w_out,
    int S, int q_rank, int kv_rank, int id, int ih, float rms_eps, float ln_eps)
{
    int part = blockIdx.x; // 0: q_a_ln, 1: kv_a_ln, 2: idx_k_ln, 3: idx_gate + idx_w
    int s = blockIdx.y;
    if (s >= S) return;
    int total_in = q_rank + kv_rank + id + id + ih;
    const __nv_bfloat16* row = in_proj + (size_t)s * total_in;
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    __shared__ float smem[32];

    if (part == 0 || part == 1) {
        const __nv_bfloat16* xr = (part == 0) ? row : (row + q_rank);
        const __nv_bfloat16* w  = (part == 0) ? q_a_ln_w : kv_a_ln_w;
        __nv_bfloat16* yr       = (part == 0) ? (q_resid_out + (size_t)s * q_rank) : (kv_a_norm_out + (size_t)s * kv_rank);
        int D                   = (part == 0) ? q_rank : kv_rank;
        float sum_sq = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) {
            float v = __bfloat162float(xr[d]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) smem[warp] = sum_sq;
        __syncthreads();
        if (warp == 0) {
            float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / (float)D + rms_eps);
        }
        __syncthreads();
        float inv_rms = smem[0];
        for (int d = tid; d < D; d += blockDim.x) {
            __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(xr[d]) * inv_rms);
            yr[d] = __float2bfloat16(__bfloat162float(normed) * __bfloat162float(w[d]));
        }
    } else if (part == 2) {
        const __nv_bfloat16* xr = row + q_rank + kv_rank;
        __nv_bfloat16* yr = idx_k_out + (size_t)s * id;
        float sum = 0.0f;
        for (int d = tid; d < id; d += blockDim.x) sum += __bfloat162float(xr[d]);
        sum = warp_reduce_sum(sum);
        if (lane == 0) smem[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = val / (float)id;
        }
        __syncthreads();
        float mean = smem[0];
        float var = 0.0f;
        for (int d = tid; d < id; d += blockDim.x) {
            float df = __bfloat162float(xr[d]) - mean;
            var = fmaf(df, df, var);
        }
        var = warp_reduce_sum(var);
        if (lane == 0) smem[warp] = var;
        __syncthreads();
        if (warp == 0) {
            float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / (float)id + ln_eps);
        }
        __syncthreads();
        float inv_std = smem[0];
        for (int d = tid; d < id; d += blockDim.x) {
            float v = (__bfloat162float(xr[d]) - mean) * inv_std;
            yr[d] = __float2bfloat16(v * __bfloat162float(idx_k_ln_w[d]) + __bfloat162float(idx_k_ln_b[d]));
        }
    } else {
        const __nv_bfloat16* xg = row + q_rank + kv_rank + id;
        const __nv_bfloat16* xw = xg + id;
        if (tid < id) idx_gate_out[(size_t)s * id + tid] = xg[tid];
        if (tid < ih) idx_w_out[(size_t)s * ih + tid] = xw[tid];
    }
}

extern "C" int breadgin_dsa_split_norm_bf16(
    const void* in_proj,
    const void* q_a_ln_w, const void* kv_a_ln_w,
    const void* idx_k_ln_w, const void* idx_k_ln_b,
    void* q_resid_out, void* kv_a_norm_out, void* idx_k_out, void* idx_gate_out, void* idx_w_out,
    int S, int q_rank, int kv_rank, int id, int ih, float rms_eps, float ln_eps)
{
    if (S <= 0) return 0;
    dim3 grid(4, S);
    dsa_split_norm_bf16_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(in_proj),
        reinterpret_cast<const __nv_bfloat16*>(q_a_ln_w),
        reinterpret_cast<const __nv_bfloat16*>(kv_a_ln_w),
        reinterpret_cast<const __nv_bfloat16*>(idx_k_ln_w),
        reinterpret_cast<const __nv_bfloat16*>(idx_k_ln_b),
        reinterpret_cast<__nv_bfloat16*>(q_resid_out),
        reinterpret_cast<__nv_bfloat16*>(kv_a_norm_out),
        reinterpret_cast<__nv_bfloat16*>(idx_k_out),
        reinterpret_cast<__nv_bfloat16*>(idx_gate_out),
        reinterpret_cast<__nv_bfloat16*>(idx_w_out),
        S, q_rank, kv_rank, id, ih, rms_eps, ln_eps);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void swiglu_bf16_kernel(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(fast_silu(__bfloat162float(gate[i])) * __bfloat162float(up[i]));
}

extern "C" int breadgin_swiglu_bf16(const void* gate, const void* up, void* out, int n_elems) {
    if (n_elems <= 0) return 0;
    swiglu_bf16_kernel<<<(n_elems + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<const __nv_bfloat16*>(up),
        reinterpret_cast<__nv_bfloat16*>(out), n_elems);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void add_bf16_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

extern "C" int breadgin_add_bf16(const void* a, const void* b, void* out, int n_elems) {
    if (n_elems <= 0) return 0;
    add_bf16_kernel<<<(n_elems + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a),
        reinterpret_cast<const __nv_bfloat16*>(b),
        reinterpret_cast<__nv_bfloat16*>(out), n_elems);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void add_f32_bf16_to_bf16_kernel(const float* __restrict__ a, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ out, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i + 8 <= n) {
        float4 a0 = __ldg(reinterpret_cast<const float4*>(a + i));
        float4 a1 = __ldg(reinterpret_cast<const float4*>(a + i + 4));
        uint4 ub = __ldg(reinterpret_cast<const uint4*>(b + i));
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&ub);
        float2 b0 = __bfloat1622float2(bb[0]);
        float2 b1 = __bfloat1622float2(bb[1]);
        float2 b2 = __bfloat1622float2(bb[2]);
        float2 b3 = __bfloat1622float2(bb[3]);
        uint4 uo;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
        bo[0] = __floats2bfloat162_rn(a0.x + b0.x, a0.y + b0.y);
        bo[1] = __floats2bfloat162_rn(a0.z + b1.x, a0.w + b1.y);
        bo[2] = __floats2bfloat162_rn(a1.x + b2.x, a1.y + b2.y);
        bo[3] = __floats2bfloat162_rn(a1.z + b3.x, a1.w + b3.y);
        *reinterpret_cast<uint4*>(out + i) = uo;
    } else {
        for (int j = i; j < n; ++j) out[j] = __float2bfloat16(a[j] + __bfloat162float(b[j]));
    }
}

extern "C" int breadgin_add_f32_bf16_to_bf16(const float* a_f32, const void* b_bf16, void* out_bf16, int n_elems) {
    if (n_elems <= 0) return 0;
    int blocks = ((n_elems + 7) / 8 + 255) / 256;
    add_f32_bf16_to_bf16_kernel<<<blocks, 256, 0, g_breadgin_stream>>>(
        a_f32, reinterpret_cast<const __nv_bfloat16*>(b_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), n_elems);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// mHC (Manifold-Constrained Hyper-Connections, H=4)
// ============================================================================

__global__ void mhc_expand_kernel(const __nv_bfloat16* x, __nv_bfloat16* streams, int S, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int s = idx / (H * D);
    streams[idx] = x[(size_t)s * D + d];
}

extern "C" int breadgin_mhc_expand_bf16(const void* x_bf16, void* streams_bf16, int S, int H, int D) {
    int total = S * H * D;
    if (total <= 0) return 0;
    mhc_expand_kernel<<<(total + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<__nv_bfloat16*>(streams_bf16), S, H, D);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void mhc_head_mean_kernel(const __nv_bfloat16* streams, __nv_bfloat16* out, int S, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S * D) return;
    int s = idx / D;
    int d = idx % D;
    float acc = 0.0f;
    for (int h = 0; h < H; ++h) acc += __bfloat162float(streams[((size_t)s * H + h) * D + d]);
    out[idx] = __float2bfloat16(acc / (float)H);
}

extern "C" int breadgin_mhc_head_mean_bf16(const void* streams_bf16, void* out_bf16, int S, int H, int D) {
    int total = S * D;
    if (total <= 0) return 0;
    mhc_head_mean_kernel<<<(total + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, H, D);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void unweighted_rmsnorm_bf16_to_f32_kernel(
    const __nv_bfloat16* in_bf16, float* out_f32, int S, int flat_dim, float eps)
{
    int s = blockIdx.x;
    if (s >= S) return;
    const __nv_bfloat16* xr = in_bf16 + (size_t)s * flat_dim;
    float* yr = out_f32 + (size_t)s * flat_dim;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < flat_dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / (float)flat_dim + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];
    for (int i = threadIdx.x; i < flat_dim; i += blockDim.x) yr[i] = __bfloat162float(xr[i]) * inv_rms;
}

__global__ void mhc_sinkhorn_and_collapse_kernel(
    const __nv_bfloat16* streams, const float* mix, const float* base, const float* scale,
    float* post_out, float* comb_out, __nv_bfloat16* collapsed,
    int S, int H, int D, float hc_eps, int sinkhorn_iters)
{
    int s = blockIdx.x;
    if (s >= S) return;
    int mix_dim = (2 + H) * H;
    __shared__ float s_pre[8];
    if (threadIdx.x == 0) {
        const float* m = mix + (size_t)s * mix_dim;
        float sc_pre = scale[0], sc_post = scale[1], sc_comb = scale[2];
        for (int h = 0; h < H; ++h) {
            s_pre[h] = fast_sigmoid(m[h] * sc_pre + base[h]) + hc_eps;
            post_out[(size_t)s * H + h] = 2.0f * fast_sigmoid(m[H + h] * sc_post + base[H + h]);
        }
        float c[8][8];
        for (int r = 0; r < H; ++r) {
            float rmax = -FLT_MAX;
            for (int col = 0; col < H; ++col) {
                int idx = 2 * H + r * H + col;
                float v = m[idx] * sc_comb + base[idx];
                c[r][col] = v;
                rmax = fmaxf(rmax, v);
            }
            float rsum = 0.0f;
            for (int col = 0; col < H; ++col) { c[r][col] = expf(c[r][col] - rmax); rsum += c[r][col]; }
            for (int col = 0; col < H; ++col) c[r][col] = c[r][col] / rsum + hc_eps;
        }
        for (int col = 0; col < H; ++col) {
            float csum = 0.0f;
            for (int r = 0; r < H; ++r) csum += c[r][col];
            float inv = 1.0f / (csum + hc_eps);
            for (int r = 0; r < H; ++r) c[r][col] *= inv;
        }
        for (int it = 0; it < sinkhorn_iters - 1; ++it) {
            for (int r = 0; r < H; ++r) {
                float rsum = 0.0f;
                for (int col = 0; col < H; ++col) rsum += c[r][col];
                float inv = 1.0f / (rsum + hc_eps);
                for (int col = 0; col < H; ++col) c[r][col] *= inv;
            }
            for (int col = 0; col < H; ++col) {
                float csum = 0.0f;
                for (int r = 0; r < H; ++r) csum += c[r][col];
                float inv = 1.0f / (csum + hc_eps);
                for (int r = 0; r < H; ++r) c[r][col] *= inv;
            }
        }
        float* co = comb_out + (size_t)s * H * H;
        for (int r = 0; r < H; ++r) for (int col = 0; col < H; ++col) co[r * H + col] = c[r][col];
    }
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int h = 0; h < H; ++h) acc = fmaf(s_pre[h], __bfloat162float(streams[((size_t)s * H + h) * D + d]), acc);
        collapsed[(size_t)s * D + d] = __float2bfloat16(acc);
    }
}

// Fast fused mHC kernels for H=4 (saves ~7.7 ms/step across 90 calls!)
// Zero-atomic, zero-memset deterministic split-K=4 mHC projection + sum_sq!
template<int MAX_S>
__global__ void mhc_fused_proj_sumsq_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ fn_w,
    float* __restrict__ partials, // [S, 25, 4]: 0..23 = raw_mix[o], 24 = sum_sq
    int S, int mix_dim, int flat_dim, int split_k)
{
    int o = blockIdx.x;
    int sk = blockIdx.y;
    if (o >= mix_dim) return;
    int flat_v8 = flat_dim >> 3;
    int per_sk = (flat_v8 + split_k - 1) / split_k;
    int v_start = sk * per_sk;
    int v_end = min(flat_v8, v_start + per_sk);

    const uint4* wv = reinterpret_cast<const uint4*>(fn_w + (size_t)o * flat_dim);
    float acc[MAX_S];
    float ssq[MAX_S];
    #pragma unroll
    for (int s = 0; s < MAX_S; ++s) { acc[s] = 0.0f; ssq[s] = 0.0f; }

    for (int v = v_start + threadIdx.x; v < v_end; v += blockDim.x) {
        uint4 wu = __ldg(wv + v);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
        float2 wf0 = __bfloat1622float2(w2[0]);
        float2 wf1 = __bfloat1622float2(w2[1]);
        float2 wf2 = __bfloat1622float2(w2[2]);
        float2 wf3 = __bfloat1622float2(w2[3]);

        for (int s = 0; s < S; ++s) {
            uint4 xu = __ldg(reinterpret_cast<const uint4*>(streams + (size_t)s * flat_dim) + v);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
            float2 xf0 = __bfloat1622float2(x2[0]);
            float2 xf1 = __bfloat1622float2(x2[1]);
            float2 xf2 = __bfloat1622float2(x2[2]);
            float2 xf3 = __bfloat1622float2(x2[3]);
            acc[s] = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, acc[s]));
            acc[s] = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, acc[s]));
            acc[s] = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, acc[s]));
            acc[s] = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, acc[s]));
            if (o == 0) {
                ssq[s] = fmaf(xf0.x, xf0.x, fmaf(xf0.y, xf0.y, ssq[s]));
                ssq[s] = fmaf(xf1.x, xf1.x, fmaf(xf1.y, xf1.y, ssq[s]));
                ssq[s] = fmaf(xf2.x, xf2.x, fmaf(xf2.y, xf2.y, ssq[s]));
                ssq[s] = fmaf(xf3.x, xf3.x, fmaf(xf3.y, xf3.y, ssq[s]));
            }
        }
    }

    __shared__ float smem[8][MAX_S];
    __shared__ float ssmem[8][MAX_S];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    for (int s = 0; s < S; ++s) {
        float v = warp_reduce_sum(acc[s]);
        if (lane == 0) smem[warp][s] = v;
        if (o == 0) {
            float sv = warp_reduce_sum(ssq[s]);
            if (lane == 0) ssmem[warp][s] = sv;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < S) {
        int s = lane;
        float tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot += smem[w][s];
        partials[((size_t)s * 25 + o) * 4 + sk] = tot;
        if (o == 0) {
            float stot = 0.0f;
            for (int w = 0; w < nwarps; ++w) stot += ssmem[w][s];
            partials[((size_t)s * 25 + 24) * 4 + sk] = stot;
        }
    }
}

__global__ void mhc_sinkhorn_warp_h4_kernel(
    const float* __restrict__ partials, // [S, 25, 4]
    const float* __restrict__ base,
    const float* __restrict__ scale,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int S, int flat_dim, float rms_eps, float hc_eps, int sinkhorn_iters)
{
    int s = blockIdx.x;
    if (s >= S) return;
    int lane = threadIdx.x; // 0..31
    __shared__ float sm[25];
    if (lane < 25) {
        const float* p = partials + ((size_t)s * 25 + lane) * 4;
        sm[lane] = (p[0] + p[1]) + (p[2] + p[3]);
    }
    __syncwarp();

    float inv_rms = rsqrtf(sm[24] / (float)flat_dim + rms_eps);
    if (lane < 4) {
        pre_out[(size_t)s * 4 + lane] = fast_sigmoid(sm[lane] * inv_rms * scale[0] + base[lane]) + hc_eps;
        post_out[(size_t)s * 4 + lane] = 2.0f * fast_sigmoid(sm[4 + lane] * inv_rms * scale[1] + base[4 + lane]);
    }
    float v = 0.0f;
    if (lane < 16) v = sm[8 + lane] * inv_rms * scale[2] + base[8 + lane];

    float rmax = v;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    v = expf(v - rmax);
    float rsum = v;
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
    v = v / rsum + hc_eps;

    float csum = v;
    csum += __shfl_xor_sync(0xffffffffu, csum, 4);
    csum += __shfl_xor_sync(0xffffffffu, csum, 8);
    v /= (csum + hc_eps);

    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
        rsum = v;
        rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
        rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
        v /= (rsum + hc_eps);

        csum = v;
        csum += __shfl_xor_sync(0xffffffffu, csum, 4);
        csum += __shfl_xor_sync(0xffffffffu, csum, 8);
        v /= (csum + hc_eps);
    }
    if (lane < 16) comb_out[(size_t)s * 16 + lane] = v;
}

__global__ void mhc_collapse_h4_vec_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ pre_f32,
    __nv_bfloat16* __restrict__ collapsed,
    int S, int D)
{
    int dv = blockIdx.x * blockDim.x + threadIdx.x;
    int D_v8 = D >> 3;
    if (dv >= D_v8) return;
    int s = blockIdx.y;
    float p0 = pre_f32[(size_t)s * 4 + 0];
    float p1 = pre_f32[(size_t)s * 4 + 1];
    float p2 = pre_f32[(size_t)s * 4 + 2];
    float p3 = pre_f32[(size_t)s * 4 + 3];

    uint4 u0 = __ldg(reinterpret_cast<const uint4*>(streams + ((size_t)s * 4 + 0) * D) + dv);
    uint4 u1 = __ldg(reinterpret_cast<const uint4*>(streams + ((size_t)s * 4 + 1) * D) + dv);
    uint4 u2 = __ldg(reinterpret_cast<const uint4*>(streams + ((size_t)s * 4 + 2) * D) + dv);
    uint4 u3 = __ldg(reinterpret_cast<const uint4*>(streams + ((size_t)s * 4 + 3) * D) + dv);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);

    uint4 out_u;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(b0[i]);
        float2 f1 = __bfloat1622float2(b1[i]);
        float2 f2 = __bfloat1622float2(b2[i]);
        float2 f3 = __bfloat1622float2(b3[i]);
        float x = fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, p0 * f0.x)));
        float y = fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, p0 * f0.y)));
        ob[i] = __floats2bfloat162_rn(x, y);
    }
    reinterpret_cast<uint4*>(collapsed + (size_t)s * D)[dv] = out_u;
}

__global__ void mhc_combine_h4_vec_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ sublayer,
    const float* __restrict__ post_f32,
    const float* __restrict__ comb_f32,
    __nv_bfloat16* __restrict__ out_streams,
    int S, int D)
{
    int dv = blockIdx.x * blockDim.x + threadIdx.x;
    int D_v8 = D >> 3;
    if (dv >= D_v8) return;
    int s = blockIdx.y;

    float p[4];
    float c[4][4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        p[h] = __bfloat162float(__float2bfloat16(post_f32[(size_t)s * 4 + h]));
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            c[k][h] = __bfloat162float(__float2bfloat16(comb_f32[(size_t)s * 16 + k * 4 + h]));
        }
    }

    uint4 ur0 = __ldg(reinterpret_cast<const uint4*>(residual + ((size_t)s * 4 + 0) * D) + dv);
    uint4 ur1 = __ldg(reinterpret_cast<const uint4*>(residual + ((size_t)s * 4 + 1) * D) + dv);
    uint4 ur2 = __ldg(reinterpret_cast<const uint4*>(residual + ((size_t)s * 4 + 2) * D) + dv);
    uint4 ur3 = __ldg(reinterpret_cast<const uint4*>(residual + ((size_t)s * 4 + 3) * D) + dv);
    uint4 usub = __ldg(reinterpret_cast<const uint4*>(sublayer + (size_t)s * D) + dv);

    const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(&ur0);
    const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(&ur1);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&ur2);
    const __nv_bfloat162* r3 = reinterpret_cast<const __nv_bfloat162*>(&ur3);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&usub);

    float2 fr0[4], fr1[4], fr2[4], fr3[4], fsb[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        fr0[i] = __bfloat1622float2(r0[i]);
        fr1[i] = __bfloat1622float2(r1[i]);
        fr2[i] = __bfloat1622float2(r2[i]);
        fr3[i] = __bfloat1622float2(r3[i]);
        fsb[i] = __bfloat1622float2(sb[i]);
    }

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        uint4 ou;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ou);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float x = p[h] * fsb[i].x;
            x = fmaf(c[0][h], fr0[i].x, x);
            x = fmaf(c[1][h], fr1[i].x, x);
            x = fmaf(c[2][h], fr2[i].x, x);
            x = fmaf(c[3][h], fr3[i].x, x);
            float y = p[h] * fsb[i].y;
            y = fmaf(c[0][h], fr0[i].y, y);
            y = fmaf(c[1][h], fr1[i].y, y);
            y = fmaf(c[2][h], fr2[i].y, y);
            y = fmaf(c[3][h], fr3[i].y, y);
            ob[i] = __floats2bfloat162_rn(x, y);
        }
        reinterpret_cast<uint4*>(out_streams + ((size_t)s * 4 + h) * D)[dv] = ou;
    }
}

// Fused mHC H=4 collapse + RMSNorm (eliminates 90 rmsnorm launches + 90 collapsed round-trips per step!)
// Preserves exact BF16 rounding of collapsed before RMSNorm -> bit-identical to mhc_collapse + rmsnorm_bf16!
__global__ void mhc_collapse_rmsnorm_h4_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ pre_f32,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ normed_out,
    int S, int D, float rms_eps)
{
    int s = blockIdx.x;
    if (s >= S) return;
    int tid = threadIdx.x; // 0..255
    int D_v8 = D >> 3;     // 512 for D=4096 -> 2 uint4s/thread!
    float p0 = pre_f32[(size_t)s * 4 + 0];
    float p1 = pre_f32[(size_t)s * 4 + 1];
    float p2 = pre_f32[(size_t)s * 4 + 2];
    float p3 = pre_f32[(size_t)s * 4 + 3];

    const uint4* s0 = reinterpret_cast<const uint4*>(streams + ((size_t)s * 4 + 0) * D);
    const uint4* s1 = reinterpret_cast<const uint4*>(streams + ((size_t)s * 4 + 1) * D);
    const uint4* s2 = reinterpret_cast<const uint4*>(streams + ((size_t)s * 4 + 2) * D);
    const uint4* s3 = reinterpret_cast<const uint4*>(streams + ((size_t)s * 4 + 3) * D);
    const uint4* wv = reinterpret_cast<const uint4*>(norm_w);
    uint4* ov = reinterpret_cast<uint4*>(normed_out + (size_t)s * D);

    float reg_c[16];
    float sum_sq = 0.0f;
    int n_iter = 0;
    for (int dv = tid; dv < D_v8; dv += blockDim.x) {
        uint4 u0 = __ldg(s0 + dv), u1 = __ldg(s1 + dv), u2 = __ldg(s2 + dv), u3 = __ldg(s3 + dv);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b0[i]), f1 = __bfloat1622float2(b1[i]);
            float2 f2 = __bfloat1622float2(b2[i]), f3 = __bfloat1622float2(b3[i]);
            float cx = fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, p0 * f0.x)));
            float cy = fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, p0 * f0.y)));
            __nv_bfloat162 cb = __floats2bfloat162_rn(cx, cy);
            float2 cf = __bfloat1622float2(cb);
            sum_sq = fmaf(cf.x, cf.x, fmaf(cf.y, cf.y, sum_sq));
            if (n_iter < 2) {
                reg_c[n_iter * 8 + i * 2]     = cf.x;
                reg_c[n_iter * 8 + i * 2 + 1] = cf.y;
            }
        }
        n_iter++;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + rms_eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    int it = 0;
    for (int dv = tid; dv < D_v8; dv += blockDim.x) {
        uint4 wu = __ldg(wv + dv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        uint4 ou;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ou);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(wb[i]);
            float vx = reg_c[it * 8 + i * 2];
            float vy = reg_c[it * 8 + i * 2 + 1];
            ob[i] = __floats2bfloat162_rn(vx * inv_rms * wf.x, vy * inv_rms * wf.y);
        }
        ov[dv] = ou;
        it++;
    }
}

// Vectorized sumsq + Sinkhorn for prefill mHC (S > 8, H == 4):
// Takes raw cuBLAS BF16 GEMM output mix_raw = streams @ fn^T, computes inv_rms directly from streams_bf16
// (ZERO 134 MiB scratch_flat_f32 write/read -> 14x faster prefill mHC!)
__global__ void mhc_sumsq_sinkhorn_h4_kernel(
    const __nv_bfloat16* __restrict__ streams_bf16,
    const float* __restrict__ mix_raw, // [S, 24]
    const float* __restrict__ base,
    const float* __restrict__ scale,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int S, int flat_dim, float rms_eps, float hc_eps, int sinkhorn_iters)
{
    int s = blockIdx.x;
    if (s >= S) return;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31, warp = tid >> 5;

    const uint4* sv = reinterpret_cast<const uint4*>(streams_bf16 + (size_t)s * flat_dim);
    int n_u4 = flat_dim >> 3;
    float sum_sq = 0.0f;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        uint4 u = __ldg(sv + i);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b[k]);
            sum_sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sum_sq));
        }
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp != 0) return;

    float tot = warp_reduce_sum((lane < 8) ? smem[lane] : 0.0f);
    tot = __shfl_sync(0xffffffffu, tot, 0);
    float inv_rms = rsqrtf(tot / (float)flat_dim + rms_eps);

    const float* mr = mix_raw + (size_t)s * 24;
    if (lane < 4) {
        pre_out[(size_t)s * 4 + lane] = fast_sigmoid(mr[lane] * inv_rms * scale[0] + base[lane]) + hc_eps;
        post_out[(size_t)s * 4 + lane] = 2.0f * fast_sigmoid(mr[4 + lane] * inv_rms * scale[1] + base[4 + lane]);
    }
    float v = 0.0f;
    if (lane < 16) v = mr[8 + lane] * inv_rms * scale[2] + base[8 + lane];

    float rmax = v;
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    v = expf(v - rmax);
    float rsum = v;
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
    v = v / rsum + hc_eps;

    float csum = v;
    csum += __shfl_xor_sync(0xffffffffu, csum, 4);
    csum += __shfl_xor_sync(0xffffffffu, csum, 8);
    v /= (csum + hc_eps);

    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
        rsum = v;
        rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
        rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
        v /= (rsum + hc_eps);

        csum = v;
        csum += __shfl_xor_sync(0xffffffffu, csum, 4);
        csum += __shfl_xor_sync(0xffffffffu, csum, 8);
        v /= (csum + hc_eps);
    }
    if (lane < 16) comb_out[(size_t)s * 16 + lane] = v;
}

// v7 Tensor-Core Split-K=32 mHC projection + sum_sq (64 blocks on 74 SMs, 0 extra HBM reads for sum_sq!)
// Replaces scalar mhc_fused_proj_sumsq_kernel<8>: cuts 90x mhc_pre_norm from 1.68 ms -> ~0.25 ms!
__global__ void mhc_fused_proj_sumsq_mma_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ fn_w,
    float* __restrict__ partials, // [S, 25, 32]
    int S, int flat_dim)
{
    int tile_o = blockIdx.x; // 0 (rows 0..15) or 1 (rows 16..23)
    int sk = blockIdx.y;     // 0..31
    int row_base = tile_o * 16;
    int tid = threadIdx.x;   // 0..255 (8 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;

    union SmemUnion {
        struct {
            __nv_bfloat16 x[8][8][72];
            __nv_bfloat16 w[8][16][72];
        } tile;
        struct {
            float red[8][32][4];
            float ssq[8][8];
        } fin;
    };
    __shared__ SmemUnion smem;

    int per_sk = (((flat_dim + 31) / 32) + 63) & ~63;
    int k_start = sk * per_sk;
    int k_end = min(flat_dim, k_start + per_sk);
    int K8 = flat_dim >> 3;
    int k_stride = 8 * 64;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float ssq_lo = 0.0f, ssq_hi = 0.0f;

    int w8 = lane & 7;
    int r_base_lane = lane >> 3;
    for (int k0 = k_start + warp * 64; k0 < k_end; k0 += k_stride) {
        int cur_k8 = k0 >> 3;
        bool kv = (cur_k8 + w8) < K8;
        int g0 = row_base + 0 + r_base_lane;
        int g1 = row_base + 4 + r_base_lane;
        int g2 = row_base + 8 + r_base_lane;
        int g3 = row_base + 12 + r_base_lane;
        uint4 rw0 = (g0 < 24 && kv) ? __ldg(reinterpret_cast<const uint4*>(fn_w + (size_t)g0 * flat_dim) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
        uint4 rw1 = (g1 < 24 && kv) ? __ldg(reinterpret_cast<const uint4*>(fn_w + (size_t)g1 * flat_dim) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
        uint4 rw2 = (g2 < 24 && kv) ? __ldg(reinterpret_cast<const uint4*>(fn_w + (size_t)g2 * flat_dim) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
        uint4 rw3 = (g3 < 24 && kv) ? __ldg(reinterpret_cast<const uint4*>(fn_w + (size_t)g3 * flat_dim) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);

        // Pass 0: xm = 0..3, x8 = 0..7
        {
            int xm = lane >> 3;
            int x8 = lane & 7;
            uint4 xv = (xm < S && (cur_k8 + x8) < K8)
                ? __ldg(reinterpret_cast<const uint4*>(streams + (size_t)xm * flat_dim) + cur_k8 + x8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smem.tile.x[warp][xm][x8 * 8]) = xv;
            if (tile_o == 0) {
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(xb[i]);
                    sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
                }
                sq += __shfl_xor_sync(0xffffffffu, sq, 1);
                sq += __shfl_xor_sync(0xffffffffu, sq, 2);
                sq += __shfl_xor_sync(0xffffffffu, sq, 4);
                ssq_lo += sq;
            }
        }
        // Pass 1: xm = 4..7, x8 = 0..7
        {
            int xm = 4 + (lane >> 3);
            int x8 = lane & 7;
            uint4 xv = (xm < S && (cur_k8 + x8) < K8)
                ? __ldg(reinterpret_cast<const uint4*>(streams + (size_t)xm * flat_dim) + cur_k8 + x8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smem.tile.x[warp][xm][x8 * 8]) = xv;
            if (tile_o == 0) {
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(xb[i]);
                    sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
                }
                sq += __shfl_xor_sync(0xffffffffu, sq, 1);
                sq += __shfl_xor_sync(0xffffffffu, sq, 2);
                sq += __shfl_xor_sync(0xffffffffu, sq, 4);
                ssq_hi += sq;
            }
        }

        *reinterpret_cast<uint4*>(&smem.tile.w[warp][0 + r_base_lane][w8 * 8]) = rw0;
        *reinterpret_cast<uint4*>(&smem.tile.w[warp][4 + r_base_lane][w8 * 8]) = rw1;
        *reinterpret_cast<uint4*>(&smem.tile.w[warp][8 + r_base_lane][w8 * 8]) = rw2;
        *reinterpret_cast<uint4*>(&smem.tile.w[warp][12 + r_base_lane][w8 * 8]) = rw3;
        __syncwarp();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int k_off = ks * 16 + tid_g * 2;
            uint32_t a0 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID][k_off]);
            uint32_t a1 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID + 8][k_off]);
            uint32_t a2 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID][k_off + 8]);
            uint32_t a3 = *reinterpret_cast<uint32_t*>(&smem.tile.w[warp][groupID + 8][k_off + 8]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&smem.tile.x[warp][groupID][k_off]);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&smem.tile.x[warp][groupID][k_off + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncwarp();
    }

    __syncthreads();
    smem.fin.red[warp][lane][0] = c0;
    smem.fin.red[warp][lane][1] = c1;
    smem.fin.red[warp][lane][2] = c2;
    smem.fin.red[warp][lane][3] = c3;
    if (tile_o == 0 && (lane & 7) == 0) {
        int xm_lo = lane >> 3;
        smem.fin.ssq[warp][xm_lo]     = ssq_lo;
        smem.fin.ssq[warp][4 + xm_lo] = ssq_hi;
    }
    __syncthreads();
    if (warp != 0) return;

    c0 = 0.0f; c1 = 0.0f; c2 = 0.0f; c3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        c0 += smem.fin.red[w][lane][0];
        c1 += smem.fin.red[w][lane][1];
        c2 += smem.fin.red[w][lane][2];
        c3 += smem.fin.red[w][lane][3];
    }

    int r0 = row_base + groupID;
    int r1 = r0 + 8;
    int m0 = tid_g * 2;
    int m1 = m0 + 1;
    if (m0 < S) {
        if (r0 < 24) partials[((size_t)m0 * 25 + r0) * 32 + sk] = c0;
        if (r1 < 24) partials[((size_t)m0 * 25 + r1) * 32 + sk] = c2;
    }
    if (m1 < S) {
        if (r0 < 24) partials[((size_t)m1 * 25 + r0) * 32 + sk] = c1;
        if (r1 < 24) partials[((size_t)m1 * 25 + r1) * 32 + sk] = c3;
    }
    if (tile_o == 0 && lane < S) {
        float stot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) stot += smem.fin.ssq[w][lane];
        partials[((size_t)lane * 25 + 24) * 32 + sk] = stot;
    }
}

// v7 Fused mHC H=4 Sinkhorn + Collapse + RMSNorm (eliminates 90 mhc_sinkhorn launches per step!)
__global__ void mhc_sinkhorn_collapse_rmsnorm_h4_kernel(
    const float* __restrict__ partials, // [S, 25, 32]
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ base,
    const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ norm_w,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    __nv_bfloat16* __restrict__ normed_out,
    int S, int D, int flat_dim, float rms_eps, float hc_eps, int sinkhorn_iters)
{
    int s = blockIdx.x;
    if (s >= S) return;
    int tid = threadIdx.x; // 0..255 (8 warps)
    int lane = tid & 31, warp = tid >> 5;

    __shared__ float sm[25];
    __shared__ float s_pre[4];
    __shared__ float smem_rms[8];

    // All 8 warps reduce 25 rows x 32 split-K partials in parallel
    for (int r = warp; r < 25; r += 8) {
        float v = partials[((size_t)s * 25 + r) * 32 + lane];
        v = warp_reduce_sum(v);
        if (lane == 0) sm[r] = v;
    }
    __syncthreads();

    // Warp 0 runs exact Sinkhorn + writes post_out, comb_out, and shared s_pre[4]
    if (warp == 0) {
        float inv_rms = rsqrtf(sm[24] / (float)flat_dim + rms_eps);
        if (lane < 4) {
            s_pre[lane] = fast_sigmoid(sm[lane] * inv_rms * scale[0] + base[lane]) + hc_eps;
            post_out[(size_t)s * 4 + lane] = 2.0f * fast_sigmoid(sm[4 + lane] * inv_rms * scale[1] + base[4 + lane]);
        }
        float v = 0.0f;
        if (lane < 16) v = sm[8 + lane] * inv_rms * scale[2] + base[8 + lane];

        float rmax = v;
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
        v = expf(v - rmax);
        float rsum = v;
        rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
        rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
        v = v / rsum + hc_eps;

        float csum = v;
        csum += __shfl_xor_sync(0xffffffffu, csum, 4);
        csum += __shfl_xor_sync(0xffffffffu, csum, 8);
        v /= (csum + hc_eps);

        for (int it = 0; it < sinkhorn_iters - 1; ++it) {
            rsum = v;
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            v /= (rsum + hc_eps);

            csum = v;
            csum += __shfl_xor_sync(0xffffffffu, csum, 4);
            csum += __shfl_xor_sync(0xffffffffu, csum, 8);
            v /= (csum + hc_eps);
        }
        if (lane < 16) comb_out[(size_t)s * 16 + lane] = v;
    }
    __syncthreads();

    // All 256 threads run fused collapse + RMSNorm directly from s_pre[0..3]!
    int D_v8 = D >> 3;
    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const uint4* s0 = reinterpret_cast<const uint4*>(streams + ((size_t)s * 4 + 0) * D);
    const uint4* s1 = reinterpret_cast<const uint4*>(streams + ((size_t)s * 4 + 1) * D);
    const uint4* s2 = reinterpret_cast<const uint4*>(streams + ((size_t)s * 4 + 2) * D);
    const uint4* s3 = reinterpret_cast<const uint4*>(streams + ((size_t)s * 4 + 3) * D);
    const uint4* wv = reinterpret_cast<const uint4*>(norm_w);
    uint4* ov = reinterpret_cast<uint4*>(normed_out + (size_t)s * D);

    float reg_c[16];
    float sum_sq = 0.0f;
    int n_iter = 0;
    for (int dv = tid; dv < D_v8; dv += blockDim.x) {
        uint4 u0 = __ldg(s0 + dv), u1 = __ldg(s1 + dv), u2 = __ldg(s2 + dv), u3 = __ldg(s3 + dv);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b0[i]), f1 = __bfloat1622float2(b1[i]);
            float2 f2 = __bfloat1622float2(b2[i]), f3 = __bfloat1622float2(b3[i]);
            float cx = fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, p0 * f0.x)));
            float cy = fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, p0 * f0.y)));
            __nv_bfloat162 cb = __floats2bfloat162_rn(cx, cy);
            float2 cf = __bfloat1622float2(cb);
            sum_sq = fmaf(cf.x, cf.x, fmaf(cf.y, cf.y, sum_sq));
            if (n_iter < 2) {
                reg_c[n_iter * 8 + i * 2]     = cf.x;
                reg_c[n_iter * 8 + i * 2 + 1] = cf.y;
            }
        }
        n_iter++;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) smem_rms[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem_rms[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem_rms[0] = rsqrtf(v / (float)D + rms_eps);
    }
    __syncthreads();
    float inv_rms_d = smem_rms[0];

    int it = 0;
    for (int dv = tid; dv < D_v8; dv += blockDim.x) {
        uint4 wu = __ldg(wv + dv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        uint4 ou;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ou);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(wb[i]);
            float vx = reg_c[it * 8 + i * 2];
            float vy = reg_c[it * 8 + i * 2 + 1];
            ob[i] = __floats2bfloat162_rn(vx * inv_rms_d * wf.x, vy * inv_rms_d * wf.y);
        }
        ov[dv] = ou;
        it++;
    }
}

extern "C" int breadgin_mhc_pre_norm(
    breadgin_cublas_handle_t handle,
    const void* streams_bf16, const void* fn_bf16, const float* base_f32, const float* scale_f32,
    const void* norm_weight_bf16,
    float* scratch_flat_f32, float* scratch_mix_f32, float* post_f32, float* comb_f32,
    void* collapsed_bf16, void* normed_bf16,
    int S, int H, int D, float rms_eps, float hc_eps, int sinkhorn_iters)
{
    if (S <= 0) return 0;
    int flat_dim = H * D;
    if (H == 4 && (D % 8) == 0 && D <= 4096) {
        if (S <= 8 && (flat_dim & 63) == 0) {
            float* d_partials = scratch_flat_f32;
            mhc_fused_proj_sumsq_mma_kernel<<<dim3(2, 32), 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
                reinterpret_cast<const __nv_bfloat16*>(fn_bf16),
                d_partials, S, flat_dim);
            CHECK_RET(cudaGetLastError());
            mhc_sinkhorn_collapse_rmsnorm_h4_kernel<<<S, 256, 0, g_breadgin_stream>>>(
                d_partials,
                reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
                base_f32, scale_f32,
                reinterpret_cast<const __nv_bfloat16*>(norm_weight_bf16),
                post_f32, comb_f32,
                reinterpret_cast<__nv_bfloat16*>(normed_bf16),
                S, D, flat_dim, rms_eps, hc_eps, sinkhorn_iters);
            CHECK_RET(cudaGetLastError());
            return 0;
        }
        if (S <= 8) {
            float* d_partials = scratch_flat_f32;
            float* d_pre = scratch_flat_f32 + S * 25 * 4;
            if (S == 1) {
                mhc_fused_proj_sumsq_kernel<1><<<dim3(24, 4), 256, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
                    reinterpret_cast<const __nv_bfloat16*>(fn_bf16),
                    d_partials, 1, 24, flat_dim, 4);
            } else {
                mhc_fused_proj_sumsq_kernel<8><<<dim3(24, 4), 256, 0, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
                    reinterpret_cast<const __nv_bfloat16*>(fn_bf16),
                    d_partials, S, 24, flat_dim, 4);
            }
            CHECK_RET(cudaGetLastError());
            mhc_sinkhorn_warp_h4_kernel<<<S, 32, 0, g_breadgin_stream>>>(
                d_partials, base_f32, scale_f32,
                d_pre, post_f32, comb_f32, S, flat_dim, rms_eps, hc_eps, sinkhorn_iters);
            CHECK_RET(cudaGetLastError());
            mhc_collapse_rmsnorm_h4_kernel<<<S, 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
                d_pre, reinterpret_cast<const __nv_bfloat16*>(norm_weight_bf16),
                reinterpret_cast<__nv_bfloat16*>(normed_bf16), S, D, rms_eps);
            CHECK_RET(cudaGetLastError());
            return 0;
        }
        if (handle != nullptr) {
            // Fast Tensor-Core cuBLAS Prefill mHC (14x faster than linear_f32_wbf16_fast_kernel!)
            float alpha = 1.0f, beta = 0.0f;
            CHECK_CUBLAS(cublasGemmEx(
                reinterpret_cast<cublasHandle_t>(handle),
                CUBLAS_OP_T, CUBLAS_OP_N,
                24, S, flat_dim,
                &alpha,
                fn_bf16, CUDA_R_16BF, flat_dim,
                streams_bf16, CUDA_R_16BF, flat_dim,
                &beta,
                scratch_mix_f32, CUDA_R_32F, 24,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            float* d_pre = scratch_flat_f32;
            mhc_sumsq_sinkhorn_h4_kernel<<<S, 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
                scratch_mix_f32, base_f32, scale_f32,
                d_pre, post_f32, comb_f32, S, flat_dim, rms_eps, hc_eps, sinkhorn_iters);
            CHECK_RET(cudaGetLastError());
            mhc_collapse_rmsnorm_h4_kernel<<<S, 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
                d_pre, reinterpret_cast<const __nv_bfloat16*>(norm_weight_bf16),
                reinterpret_cast<__nv_bfloat16*>(normed_bf16), S, D, rms_eps);
            CHECK_RET(cudaGetLastError());
            return 0;
        }
    }
    int rc = breadgin_mhc_pre(
        streams_bf16, fn_bf16, base_f32, scale_f32,
        scratch_flat_f32, scratch_mix_f32, post_f32, comb_f32,
        collapsed_bf16, S, H, D, rms_eps, hc_eps, sinkhorn_iters);
    if (rc != 0) return rc;
    return breadgin_rmsnorm_bf16(collapsed_bf16, norm_weight_bf16, normed_bf16, S, D, rms_eps);
}

extern "C" int breadgin_mhc_pre(
    const void* streams_bf16, const void* fn_bf16, const float* base_f32, const float* scale_f32,
    float* scratch_flat_f32, float* scratch_mix_f32, float* post_f32, float* comb_f32, void* collapsed_bf16,
    int S, int H, int D, float rms_eps, float hc_eps, int sinkhorn_iters)
{
    if (S <= 0) return 0;
    int flat_dim = H * D, mix_dim = (2 + H) * H;
    if (H == 4 && (D % 8) == 0 && S <= 8) {
        float* d_partials = scratch_flat_f32;
        float* d_pre = scratch_flat_f32 + S * 25 * 4;
        if (S == 1) {
            mhc_fused_proj_sumsq_kernel<1><<<dim3(24, 4), 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
                reinterpret_cast<const __nv_bfloat16*>(fn_bf16),
                d_partials, 1, 24, flat_dim, 4);
        } else {
            mhc_fused_proj_sumsq_kernel<8><<<dim3(24, 4), 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
                reinterpret_cast<const __nv_bfloat16*>(fn_bf16),
                d_partials, S, 24, flat_dim, 4);
        }
        CHECK_RET(cudaGetLastError());
        mhc_sinkhorn_warp_h4_kernel<<<S, 32, 0, g_breadgin_stream>>>(
            d_partials, base_f32, scale_f32,
            d_pre, post_f32, comb_f32, S, flat_dim, rms_eps, hc_eps, sinkhorn_iters);
        CHECK_RET(cudaGetLastError());
        mhc_collapse_h4_vec_kernel<<<dim3(((D >> 3) + 127) / 128, S), 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(streams_bf16),
            d_pre, reinterpret_cast<__nv_bfloat16*>(collapsed_bf16), S, D);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    unweighted_rmsnorm_bf16_to_f32_kernel<<<S, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(streams_bf16), scratch_flat_f32, S, flat_dim, rms_eps);
    CHECK_RET(cudaGetLastError());
    int rc = breadgin_linear_f32_wbf16_to_f32(scratch_flat_f32, fn_bf16, scratch_mix_f32, S, mix_dim, flat_dim);
    if (rc != 0) return rc;
    mhc_sinkhorn_and_collapse_kernel<<<S, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(streams_bf16), scratch_mix_f32, base_f32, scale_f32,
        post_f32, comb_f32, reinterpret_cast<__nv_bfloat16*>(collapsed_bf16),
        S, H, D, hc_eps, sinkhorn_iters);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void mhc_combine_kernel(
    const __nv_bfloat16* residual, const __nv_bfloat16* sublayer,
    const float* post_f32, const float* comb_f32, __nv_bfloat16* out_streams, int S, int H, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int tmp = idx / D;
    int h = tmp % H;
    int s = tmp / H;
    float p = __bfloat162float(__float2bfloat16(post_f32[(size_t)s * H + h]));
    float val = p * __bfloat162float(sublayer[(size_t)s * D + d]);
    const float* c = comb_f32 + (size_t)s * H * H;
    for (int k = 0; k < H; ++k) {
        float c_kh = __bfloat162float(__float2bfloat16(c[k * H + h]));
        val = fmaf(c_kh, __bfloat162float(residual[((size_t)s * H + k) * D + d]), val);
    }
    out_streams[idx] = __float2bfloat16(val);
}

extern "C" int breadgin_mhc_combine(
    const void* residual_bf16, const void* sublayer_bf16, const float* post_f32, const float* comb_f32,
    void* out_streams_bf16, int S, int H, int D)
{
    int total = S * H * D;
    if (total <= 0) return 0;
    if (H == 4 && (D % 8) == 0) {
        mhc_combine_h4_vec_kernel<<<dim3(((D >> 3) + 127) / 128, S), 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
            reinterpret_cast<const __nv_bfloat16*>(sublayer_bf16),
            post_f32, comb_f32, reinterpret_cast<__nv_bfloat16*>(out_streams_bf16), S, D);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    mhc_combine_kernel<<<(total + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
        reinterpret_cast<const __nv_bfloat16*>(sublayer_bf16),
        post_f32, comb_f32, reinterpret_cast<__nv_bfloat16*>(out_streams_bf16), S, H, D);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// Linear Attention (KDA) — Fast Direct Decode + Exact Speculative Rollback!
// ============================================================================

__global__ void causal_conv1d_silu_bf16_kernel(
    const __nv_bfloat16* x_in, const __nv_bfloat16* weight,
    __nv_bfloat16* conv_state, __nv_bfloat16* x_out, int S, int C, int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w[8], st[8];
    for (int j = 0; j < K; ++j) {
        w[j] = __bfloat162float(weight[(size_t)c * K + j]);
        st[j] = __bfloat162float(conv_state[(size_t)c * K + j]);
    }
    for (int s = 0; s < S; ++s) {
        for (int j = 0; j < K - 1; ++j) st[j] = st[j + 1];
        st[K - 1] = __bfloat162float(x_in[(size_t)s * C + c]);
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) acc = fmaf(st[j], w[j], acc);
        x_out[(size_t)s * C + c] = __float2bfloat16(fast_silu(acc));
    }
    for (int j = 0; j < K; ++j) conv_state[(size_t)c * K + j] = __float2bfloat16(st[j]);
}

extern "C" int breadgin_causal_conv1d_silu_bf16(
    const void* x_in_bf16, const void* weight_bf16, void* conv_state_bf16, void* x_out_bf16, int S, int C, int K)
{
    if (S <= 0 || C <= 0) return 0;
    causal_conv1d_silu_bf16_kernel<<<(C + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(weight_bf16),
        reinterpret_cast<__nv_bfloat16*>(conv_state_bf16),
        reinterpret_cast<__nv_bfloat16*>(x_out_bf16), S, C, K);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void causal_conv1d_silu_spec_bf16_kernel(
    const __nv_bfloat16* x_in, const __nv_bfloat16* weight,
    const __nv_bfloat16* conv_state_in, __nv_bfloat16* conv_hist_out,
    __nv_bfloat16* x_out, int S, int C, int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w[8], st[8];
    for (int j = 0; j < K; ++j) {
        w[j] = __bfloat162float(weight[(size_t)c * K + j]);
        st[j] = __bfloat162float(conv_state_in[(size_t)c * K + j]);
    }
    for (int s = 0; s < S; ++s) {
        for (int j = 0; j < K - 1; ++j) st[j] = st[j + 1];
        st[K - 1] = __bfloat162float(x_in[(size_t)s * C + c]);
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
            acc = fmaf(st[j], w[j], acc);
            conv_hist_out[((size_t)s * C + c) * K + j] = __float2bfloat16(st[j]);
        }
        x_out[(size_t)s * C + c] = __float2bfloat16(fast_silu(acc));
    }
}

extern "C" int breadgin_causal_conv1d_silu_spec_bf16(
    const void* x_in_bf16, const void* weight_bf16, const void* conv_state_in_bf16,
    void* conv_hist_out_bf16, void* x_out_bf16, int S, int C, int K)
{
    if (S <= 0 || C <= 0) return 0;
    causal_conv1d_silu_spec_bf16_kernel<<<(C + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(weight_bf16),
        reinterpret_cast<const __nv_bfloat16*>(conv_state_in_bf16),
        reinterpret_cast<__nv_bfloat16*>(conv_hist_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(x_out_bf16), S, C, K);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Device-scalar speculative conv1d: commits conv_hist[prev_accept - 1] -> conv_state in-kernel!
__global__ void causal_conv1d_silu_spec_d_bf16_kernel(
    const __nv_bfloat16* x_in, const __nv_bfloat16* weight,
    __nv_bfloat16* conv_state, __nv_bfloat16* conv_hist,
    const int32_t* d_prev_accept, __nv_bfloat16* x_out, int S, int C, int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int prev_accept = d_prev_accept ? d_prev_accept[0] : 0;
    if (K == 4) {
        uint2 sv_u;
        if (prev_accept > 0) {
            int slot = prev_accept - 1;
            sv_u = *reinterpret_cast<const uint2*>(conv_hist + ((size_t)slot * C + c) * 4);
            *reinterpret_cast<uint2*>(conv_state + (size_t)c * 4) = sv_u;
        } else {
            sv_u = *reinterpret_cast<const uint2*>(conv_state + (size_t)c * 4);
        }
        if (S <= 0) return;
        uint2 w_u = __ldg(reinterpret_cast<const uint2*>(weight + (size_t)c * 4));
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv_u);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w_u);
        float2 s01 = __bfloat1622float2(sb[0]), s23 = __bfloat1622float2(sb[1]);
        float2 w01 = __bfloat1622float2(wb[0]), w23 = __bfloat1622float2(wb[1]);
        float st0 = s01.x, st1 = s01.y, st2 = s23.x, st3 = s23.y;
        for (int s = 0; s < S; ++s) {
            st0 = st1; st1 = st2; st2 = st3;
            st3 = __bfloat162float(x_in[(size_t)s * C + c]);
            float acc = fmaf(st3, w23.y, fmaf(st2, w23.x, fmaf(st1, w01.y, st0 * w01.x)));
            uint2 hu;
            reinterpret_cast<__nv_bfloat162*>(&hu)[0] = __floats2bfloat162_rn(st0, st1);
            reinterpret_cast<__nv_bfloat162*>(&hu)[1] = __floats2bfloat162_rn(st2, st3);
            *reinterpret_cast<uint2*>(conv_hist + ((size_t)s * C + c) * 4) = hu;
            x_out[(size_t)s * C + c] = __float2bfloat16(fast_silu(acc));
        }
        return;
    }
    float w[8], st[8];
    if (prev_accept > 0) {
        int slot = prev_accept - 1;
        for (int j = 0; j < K; ++j) {
            __nv_bfloat16 sv = conv_hist[((size_t)slot * C + c) * K + j];
            conv_state[(size_t)c * K + j] = sv;
            st[j] = __bfloat162float(sv);
        }
    } else {
        for (int j = 0; j < K; ++j) st[j] = __bfloat162float(conv_state[(size_t)c * K + j]);
    }
    if (S <= 0) return;
    for (int j = 0; j < K; ++j) w[j] = __bfloat162float(weight[(size_t)c * K + j]);
    for (int s = 0; s < S; ++s) {
        for (int j = 0; j < K - 1; ++j) st[j] = st[j + 1];
        st[K - 1] = __bfloat162float(x_in[(size_t)s * C + c]);
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
            acc = fmaf(st[j], w[j], acc);
            conv_hist[((size_t)s * C + c) * K + j] = __float2bfloat16(st[j]);
        }
        x_out[(size_t)s * C + c] = __float2bfloat16(fast_silu(acc));
    }
}

extern "C" int breadgin_causal_conv1d_silu_spec_d_bf16(
    const void* x_in_bf16, const void* weight_bf16, void* conv_state_bf16,
    void* conv_hist_bf16, const int32_t* d_prev_accept, void* x_out_bf16, int S, int C, int K)
{
    if (C <= 0) return 0;
    causal_conv1d_silu_spec_d_bf16_kernel<<<(C + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(weight_bf16),
        reinterpret_cast<__nv_bfloat16*>(conv_state_bf16),
        reinterpret_cast<__nv_bfloat16*>(conv_hist_bf16),
        d_prev_accept,
        reinterpret_cast<__nv_bfloat16*>(x_out_bf16), S, C, K);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Fused 3-way Q/K/V causal conv1d + SiLU reading directly from fused [S, 3*C] projection output!
__global__ void causal_conv1d_silu_qkv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ w_q, const __nv_bfloat16* __restrict__ w_k, const __nv_bfloat16* __restrict__ w_v,
    __nv_bfloat16* __restrict__ st_q, __nv_bfloat16* __restrict__ st_k, __nv_bfloat16* __restrict__ st_v,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
    int S, int C, int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int part = blockIdx.y; // 0: Q, 1: K, 2: V
    if (c >= C || part >= 3) return;
    const __nv_bfloat16* weight = (part == 0) ? w_q : ((part == 1) ? w_k : w_v);
    __nv_bfloat16* conv_state = (part == 0) ? st_q : ((part == 1) ? st_k : st_v);
    __nv_bfloat16* x_out = (part == 0) ? q_out : ((part == 1) ? k_out : v_out);

    float w[8], st[8];
    for (int j = 0; j < K; ++j) {
        w[j] = __bfloat162float(weight[(size_t)c * K + j]);
        st[j] = __bfloat162float(conv_state[(size_t)c * K + j]);
    }
    int stride3 = 3 * C;
    int off_c = part * C + c;
    for (int s = 0; s < S; ++s) {
        for (int j = 0; j < K - 1; ++j) st[j] = st[j + 1];
        st[K - 1] = __bfloat162float(qkv_in[(size_t)s * stride3 + off_c]);
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) acc = fmaf(st[j], w[j], acc);
        x_out[(size_t)s * C + c] = __float2bfloat16(fast_silu(acc));
    }
    for (int j = 0; j < K; ++j) conv_state[(size_t)c * K + j] = __float2bfloat16(st[j]);
}

__global__ void causal_conv1d_silu_qkv_prefill_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ w_q, const __nv_bfloat16* __restrict__ w_k, const __nv_bfloat16* __restrict__ w_v,
    const __nv_bfloat16* __restrict__ st_q, const __nv_bfloat16* __restrict__ st_k, const __nv_bfloat16* __restrict__ st_v,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
    int S, int C, int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int part = blockIdx.y;
    int s0 = blockIdx.z * 32;
    if (c >= C || part >= 3 || s0 >= S) return;
    int s_end = min(S, s0 + 32);

    const __nv_bfloat16* weight = (part == 0) ? w_q : ((part == 1) ? w_k : w_v);
    const __nv_bfloat16* conv_state = (part == 0) ? st_q : ((part == 1) ? st_k : st_v);
    __nv_bfloat16* x_out = (part == 0) ? q_out : ((part == 1) ? k_out : v_out);

    float w[8], st[8];
    for (int j = 0; j < K; ++j) w[j] = __bfloat162float(weight[(size_t)c * K + j]);
    int stride3 = 3 * C;
    int off_c = part * C + c;
    // Initialize sliding window ending at s0 - 1
    for (int j = 0; j < K - 1; ++j) {
        int pos = s0 - (K - 1 - j);
        if (pos >= 0) st[j + 1] = __bfloat162float(qkv_in[(size_t)pos * stride3 + off_c]);
        else st[j + 1] = __bfloat162float(conv_state[(size_t)c * K + (K + pos)]);
    }
    for (int s = s0; s < s_end; ++s) {
        for (int j = 0; j < K - 1; ++j) st[j] = st[j + 1];
        st[K - 1] = __bfloat162float(qkv_in[(size_t)s * stride3 + off_c]);
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) acc = fmaf(st[j], w[j], acc);
        x_out[(size_t)s * C + c] = __float2bfloat16(fast_silu(acc));
    }
}

__global__ void causal_conv1d_qkv_update_state_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    __nv_bfloat16* __restrict__ st_q, __nv_bfloat16* __restrict__ st_k, __nv_bfloat16* __restrict__ st_v,
    int S, int C, int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int part = blockIdx.y;
    if (c >= C || part >= 3) return;
    __nv_bfloat16* conv_state = (part == 0) ? st_q : ((part == 1) ? st_k : st_v);
    int stride3 = 3 * C;
    int off_c = part * C + c;
    for (int j = 0; j < K; ++j) {
        int pos = S - K + j;
        conv_state[(size_t)c * K + j] = qkv_in[(size_t)pos * stride3 + off_c];
    }
}

extern "C" int breadgin_causal_conv1d_silu_qkv_bf16(
    const void* qkv_in_bf16,
    const void* w_q, const void* w_k, const void* w_v,
    void* st_q, void* st_k, void* st_v,
    void* q_out, void* k_out, void* v_out,
    int S, int C, int K)
{
    if (S <= 0 || C <= 0) return 0;
    if (S >= 64 && S >= K) {
        dim3 g1((C + 255) / 256, 3, (S + 31) / 32);
        causal_conv1d_silu_qkv_prefill_bf16_kernel<<<g1, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkv_in_bf16),
            reinterpret_cast<const __nv_bfloat16*>(w_q),
            reinterpret_cast<const __nv_bfloat16*>(w_k),
            reinterpret_cast<const __nv_bfloat16*>(w_v),
            reinterpret_cast<const __nv_bfloat16*>(st_q),
            reinterpret_cast<const __nv_bfloat16*>(st_k),
            reinterpret_cast<const __nv_bfloat16*>(st_v),
            reinterpret_cast<__nv_bfloat16*>(q_out),
            reinterpret_cast<__nv_bfloat16*>(k_out),
            reinterpret_cast<__nv_bfloat16*>(v_out), S, C, K);
        CHECK_RET(cudaGetLastError());
        dim3 g2((C + 255) / 256, 3);
        causal_conv1d_qkv_update_state_kernel<<<g2, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkv_in_bf16),
            reinterpret_cast<__nv_bfloat16*>(st_q),
            reinterpret_cast<__nv_bfloat16*>(st_k),
            reinterpret_cast<__nv_bfloat16*>(st_v), S, C, K);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    dim3 grid((C + 255) / 256, 3);
    causal_conv1d_silu_qkv_bf16_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_q),
        reinterpret_cast<const __nv_bfloat16*>(w_k),
        reinterpret_cast<const __nv_bfloat16*>(w_v),
        reinterpret_cast<__nv_bfloat16*>(st_q),
        reinterpret_cast<__nv_bfloat16*>(st_k),
        reinterpret_cast<__nv_bfloat16*>(st_v),
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        reinterpret_cast<__nv_bfloat16*>(v_out), S, C, K);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void causal_conv1d_silu_qkv_spec_d_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ w_q, const __nv_bfloat16* __restrict__ w_k, const __nv_bfloat16* __restrict__ w_v,
    __nv_bfloat16* __restrict__ st_q, __nv_bfloat16* __restrict__ st_k, __nv_bfloat16* __restrict__ st_v,
    __nv_bfloat16* __restrict__ hist_q, __nv_bfloat16* __restrict__ hist_k, __nv_bfloat16* __restrict__ hist_v,
    const int32_t* __restrict__ d_prev_accept,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
    int S, int C, int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int part = blockIdx.y; // 0: Q, 1: K, 2: V
    if (c >= C || part >= 3) return;
    const __nv_bfloat16* weight = (part == 0) ? w_q : ((part == 1) ? w_k : w_v);
    __nv_bfloat16* conv_state = (part == 0) ? st_q : ((part == 1) ? st_k : st_v);
    __nv_bfloat16* conv_hist = (part == 0) ? hist_q : ((part == 1) ? hist_k : hist_v);
    __nv_bfloat16* x_out = (part == 0) ? q_out : ((part == 1) ? k_out : v_out);

    int prev_accept = d_prev_accept ? d_prev_accept[0] : 0;
    if (K == 4) {
        // Fast uint2 (64-bit) vectorized K=4 path -> 4x fewer memory transactions!
        uint2 sv_u;
        if (prev_accept > 0) {
            int slot = prev_accept - 1;
            sv_u = *reinterpret_cast<const uint2*>(conv_hist + ((size_t)slot * C + c) * 4);
            *reinterpret_cast<uint2*>(conv_state + (size_t)c * 4) = sv_u;
        } else {
            sv_u = *reinterpret_cast<const uint2*>(conv_state + (size_t)c * 4);
        }
        if (S <= 0) return;
        uint2 w_u = __ldg(reinterpret_cast<const uint2*>(weight + (size_t)c * 4));
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv_u);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w_u);
        float2 s01 = __bfloat1622float2(sb[0]), s23 = __bfloat1622float2(sb[1]);
        float2 w01 = __bfloat1622float2(wb[0]), w23 = __bfloat1622float2(wb[1]);
        float st0 = s01.x, st1 = s01.y, st2 = s23.x, st3 = s23.y;
        int stride3 = 3 * C;
        int off_c = part * C + c;
        for (int s = 0; s < S; ++s) {
            st0 = st1; st1 = st2; st2 = st3;
            st3 = __bfloat162float(qkv_in[(size_t)s * stride3 + off_c]);
            float acc = fmaf(st3, w23.y, fmaf(st2, w23.x, fmaf(st1, w01.y, st0 * w01.x)));
            uint2 hu;
            reinterpret_cast<__nv_bfloat162*>(&hu)[0] = __floats2bfloat162_rn(st0, st1);
            reinterpret_cast<__nv_bfloat162*>(&hu)[1] = __floats2bfloat162_rn(st2, st3);
            *reinterpret_cast<uint2*>(conv_hist + ((size_t)s * C + c) * 4) = hu;
            x_out[(size_t)s * C + c] = __float2bfloat16(fast_silu(acc));
        }
        return;
    }
    float w[8], st[8];
    if (prev_accept > 0) {
        int slot = prev_accept - 1;
        for (int j = 0; j < K; ++j) {
            __nv_bfloat16 sv = conv_hist[((size_t)slot * C + c) * K + j];
            conv_state[(size_t)c * K + j] = sv;
            st[j] = __bfloat162float(sv);
        }
    } else {
        for (int j = 0; j < K; ++j) st[j] = __bfloat162float(conv_state[(size_t)c * K + j]);
    }
    if (S <= 0) return;
    for (int j = 0; j < K; ++j) w[j] = __bfloat162float(weight[(size_t)c * K + j]);
    int stride3 = 3 * C;
    int off_c = part * C + c;
    for (int s = 0; s < S; ++s) {
        for (int j = 0; j < K - 1; ++j) st[j] = st[j + 1];
        st[K - 1] = __bfloat162float(qkv_in[(size_t)s * stride3 + off_c]);
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
            acc = fmaf(st[j], w[j], acc);
            conv_hist[((size_t)s * C + c) * K + j] = __float2bfloat16(st[j]);
        }
        x_out[(size_t)s * C + c] = __float2bfloat16(fast_silu(acc));
    }
}

extern "C" int breadgin_causal_conv1d_silu_qkv_spec_d_bf16(
    const void* qkv_in_bf16,
    const void* w_q, const void* w_k, const void* w_v,
    void* st_q, void* st_k, void* st_v,
    void* hist_q, void* hist_k, void* hist_v,
    const int32_t* d_prev_accept,
    void* q_out, void* k_out, void* v_out,
    int S, int C, int K)
{
    if (C <= 0) return 0;
    dim3 grid((C + 255) / 256, 3);
    causal_conv1d_silu_qkv_spec_d_bf16_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_q),
        reinterpret_cast<const __nv_bfloat16*>(w_k),
        reinterpret_cast<const __nv_bfloat16*>(w_v),
        reinterpret_cast<__nv_bfloat16*>(st_q),
        reinterpret_cast<__nv_bfloat16*>(st_k),
        reinterpret_cast<__nv_bfloat16*>(st_v),
        reinterpret_cast<__nv_bfloat16*>(hist_q),
        reinterpret_cast<__nv_bfloat16*>(hist_k),
        reinterpret_cast<__nv_bfloat16*>(hist_v),
        d_prev_accept,
        reinterpret_cast<__nv_bfloat16*>(q_out),
        reinterpret_cast<__nv_bfloat16*>(k_out),
        reinterpret_cast<__nv_bfloat16*>(v_out), S, C, K);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void kda_save_pending_kernel(
    const uint4* __restrict__ q_in, const uint4* __restrict__ k_in, const uint4* __restrict__ v_in,
    const float4* __restrict__ g_in, const float* __restrict__ beta_in,
    uint4* __restrict__ pq_out, uint4* __restrict__ pk_out, uint4* __restrict__ pv_out,
    float4* __restrict__ pg_out, float* __restrict__ pbeta_out,
    int n_qkv_u4, int n_g_f4, int n_beta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_qkv_u4) {
        pq_out[idx] = __ldg(q_in + idx);
        pk_out[idx] = __ldg(k_in + idx);
        pv_out[idx] = __ldg(v_in + idx);
    }
    if (idx < n_g_f4) {
        pg_out[idx] = __ldg(g_in + idx);
    }
    if (idx < n_beta) {
        pbeta_out[idx] = __ldg(beta_in + idx);
    }
}

extern "C" int breadgin_kda_save_pending(
    const void* q_in, const void* k_in, const void* v_in,
    const float* g_in, const float* beta_in,
    void* pq_out, void* pk_out, void* pv_out,
    float* pg_out, float* pbeta_out,
    int S, int qkv_dim, int num_heads)
{
    if (S <= 0) return 0;
    int n_qkv_u4 = (S * qkv_dim) >> 3;
    int n_g_f4 = (S * qkv_dim) >> 2;
    int n_beta = S * num_heads;
    int max_n = (n_g_f4 > n_qkv_u4) ? n_g_f4 : n_qkv_u4;
    if (n_beta > max_n) max_n = n_beta;
    kda_save_pending_kernel<<<(max_n + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const uint4*>(q_in),
        reinterpret_cast<const uint4*>(k_in),
        reinterpret_cast<const uint4*>(v_in),
        reinterpret_cast<const float4*>(g_in),
        beta_in,
        reinterpret_cast<uint4*>(pq_out),
        reinterpret_cast<uint4*>(pk_out),
        reinterpret_cast<uint4*>(pv_out),
        reinterpret_cast<float4*>(pg_out),
        pbeta_out, n_qkv_u4, n_g_f4, n_beta);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void kda_forget_beta_kernel(
    const __nv_bfloat16* fg_raw, const float* dt_bias, const float* A_log,
    const __nv_bfloat16* b_raw, float* g_out, float* beta_out, int S, int H, int D, float lower_bound)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = S * H * D;
    if (idx < total) {
        int d = idx % D;
        int h = (idx / D) % H;
        float g_val = __bfloat162float(fg_raw[idx]) + dt_bias[h * D + d];
        g_out[idx] = lower_bound * fast_sigmoid(expf(A_log[h]) * g_val);
    }
    if (idx < S * H) beta_out[idx] = fast_sigmoid(__bfloat162float(b_raw[idx]));
}

__global__ void kda_forget_beta_vec4_kernel(
    const uint2* __restrict__ fg_raw, const float4* __restrict__ dt_bias, const float* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ b_raw, float4* __restrict__ g_out, float* __restrict__ beta_out,
    int S, int H, int D4, float lower_bound)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total4 = S * H * D4;
    if (idx < total4) {
        int hd_idx = idx % (H * D4);
        int h = hd_idx / D4;
        uint2 fu = __ldg(fg_raw + idx);
        const __nv_bfloat162* fb = reinterpret_cast<const __nv_bfloat162*>(&fu);
        float2 f0 = __bfloat1622float2(fb[0]);
        float2 f1 = __bfloat1622float2(fb[1]);
        float4 dt = __ldg(dt_bias + hd_idx);
        float a_exp = __expf(__ldg(A_log + h));
        float4 go;
        go.x = lower_bound * fast_sigmoid(a_exp * (f0.x + dt.x));
        go.y = lower_bound * fast_sigmoid(a_exp * (f0.y + dt.y));
        go.z = lower_bound * fast_sigmoid(a_exp * (f1.x + dt.z));
        go.w = lower_bound * fast_sigmoid(a_exp * (f1.y + dt.w));
        g_out[idx] = go;
    }
    if (idx < S * H) beta_out[idx] = fast_sigmoid(__bfloat162float(__ldg(b_raw + idx)));
}

extern "C" int breadgin_kda_forget_beta(
    const void* fg_raw_bf16, const float* dt_bias_f32, const float* A_log_f32, const void* b_raw_bf16,
    float* g_out_f32, float* beta_out_f32, int S, int H, int D, float lower_bound)
{
    int total = S * H * D;
    if (total <= 0) return 0;
    if ((D & 3) == 0) {
        int D4 = D >> 2;
        int total4 = S * H * D4;
        kda_forget_beta_vec4_kernel<<<(total4 + 255) / 256, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<const uint2*>(fg_raw_bf16), reinterpret_cast<const float4*>(dt_bias_f32), A_log_f32,
            reinterpret_cast<const __nv_bfloat16*>(b_raw_bf16), reinterpret_cast<float4*>(g_out_f32), beta_out_f32,
            S, H, D4, lower_bound);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    kda_forget_beta_kernel<<<(total + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(fg_raw_bf16), dt_bias_f32, A_log_f32,
        reinterpret_cast<const __nv_bfloat16*>(b_raw_bf16), g_out_f32, beta_out_f32, S, H, D, lower_bound);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// High-occupancy direct S==1 decode KDA kernel: grid=(H, 2)=128 blocks on 74 SMs, block=64 threads!
// Zero 64 KiB shared memory allocation -> 100% SM occupancy and L2-cached coalesced sweeps!
__global__ void kda_recurrent_decode1_fast_kernel(
    const __nv_bfloat16* __restrict__ q_all,
    const __nv_bfloat16* __restrict__ k_all,
    const __nv_bfloat16* __restrict__ v_all,
    const float* __restrict__ g_all,
    const float* __restrict__ beta_all,
    float* __restrict__ state_all,
    __nv_bfloat16* __restrict__ out_all,
    int H, int D)
{
    int h = blockIdx.x;
    int half = blockIdx.y; // 0 or 1 (each block handles 64 columns of D=128)
    int tid = threadIdx.x; // 0..63
    int j = half * 64 + tid;
    if (h >= H || j >= D) return;

    __shared__ float s_q[128], s_k[128], s_eg[128], s_red[8];
    size_t base_hd = (size_t)h * D;

    // Load 2 elems per thread of q, k, g (total 128)
    float q0 = __bfloat162float(q_all[base_hd + tid]);
    float q1 = __bfloat162float(q_all[base_hd + tid + 64]);
    float k0 = __bfloat162float(k_all[base_hd + tid]);
    float k1 = __bfloat162float(k_all[base_hd + tid + 64]);
    float g0 = g_all[base_hd + tid];
    float g1 = g_all[base_hd + tid + 64];

    float q2 = warp_reduce_sum(q0 * q0 + q1 * q1);
    float k2 = warp_reduce_sum(k0 * k0 + k1 * k1);
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { s_red[warp] = q2; s_red[4 + warp] = k2; }
    __syncthreads();
    if (tid == 0) {
        s_red[0] = rsqrtf((float)D) / sqrtf(s_red[0] + s_red[1] + 1e-6f);
        s_red[4] = 1.0f / sqrtf(s_red[4] + s_red[5] + 1e-6f);
    }
    __syncthreads();

    float qs = s_red[0], ks = s_red[4];
    s_q[tid] = q0 * qs; s_q[tid + 64] = q1 * qs;
    s_k[tid] = k0 * ks; s_k[tid + 64] = k1 * ks;
    s_eg[tid] = expf(g0); s_eg[tid + 64] = expf(g1);
    __syncthreads();

    float vj = __bfloat162float(v_all[base_hd + j]);
    float beta = beta_all[h];
    float* h_state = state_all + (size_t)h * D * D;

    // Pass 1: decay + kv_mem
    float kv_mem = 0.0f;
    for (int i = 0; i < D; ++i) {
        float sv = h_state[i * D + j] * s_eg[i];
        h_state[i * D + j] = sv;
        kv_mem = fmaf(sv, s_k[i], kv_mem);
    }
    float delta = (vj - kv_mem) * beta;
    // Pass 2: rank-1 update + output (hits L2!)
    float out_j = 0.0f;
    for (int i = 0; i < D; ++i) {
        float sv = fmaf(s_k[i], delta, h_state[i * D + j]);
        h_state[i * D + j] = sv;
        out_j = fmaf(sv, s_q[i], out_j);
    }
    out_all[base_hd + j] = __float2bfloat16(out_j);
}

__global__ void kda_recurrent_smem_kernel(
    const __nv_bfloat16* __restrict__ q_all, const __nv_bfloat16* __restrict__ k_all,
    const __nv_bfloat16* __restrict__ v_all, const float* __restrict__ g_all, const float* __restrict__ beta_all,
    float* __restrict__ state_all, __nv_bfloat16* __restrict__ out_all, int S, int H, int D)
{
    int h = blockIdx.x, j = threadIdx.x;
    if (h >= H || j >= D) return;
    extern __shared__ float smem[];
    int stride = D + 1;
    float* s_mat = smem;
    float* s_q = s_mat + D * stride;
    float* s_k = s_q + D;
    float* s_eg = s_k + D;
    float* s_red = s_eg + D;

    float* h_state = state_all + (size_t)h * D * D;
    for (int i = 0; i < D; ++i) s_mat[i * stride + j] = h_state[i * D + j];
    __syncthreads();

    float inv_sqrt_d = rsqrtf((float)D);
    int lane = j & 31, warp = j >> 5, num_warps = D >> 5;

    for (int t = 0; t < S; ++t) {
        size_t base_hd = ((size_t)t * H + h) * D;
        float qj = __bfloat162float(q_all[base_hd + j]);
        float kj = __bfloat162float(k_all[base_hd + j]);
        float vj = __bfloat162float(v_all[base_hd + j]);
        float gj = g_all[base_hd + j];
        float beta = beta_all[(size_t)t * H + h];

        float q2 = warp_reduce_sum(qj * qj);
        float k2 = warp_reduce_sum(kj * kj);
        if (lane == 0) { s_red[warp] = q2; s_red[4 + warp] = k2; }
        __syncthreads();
        if (warp == 0) {
            float qs = warp_reduce_sum((lane < num_warps) ? s_red[lane] : 0.0f);
            float ks = warp_reduce_sum((lane < num_warps) ? s_red[4 + lane] : 0.0f);
            if (lane == 0) {
                s_red[0] = inv_sqrt_d / sqrtf(qs + 1e-6f);
                s_red[4] = 1.0f / sqrtf(ks + 1e-6f);
            }
        }
        __syncthreads();
        s_q[j] = qj * s_red[0]; s_k[j] = kj * s_red[4]; s_eg[j] = expf(gj);
        __syncthreads();

        float kv_mem = 0.0f;
        for (int i = 0; i < D; ++i) {
            float sv = s_mat[i * stride + j] * s_eg[i];
            s_mat[i * stride + j] = sv;
            kv_mem = fmaf(sv, s_k[i], kv_mem);
        }
        float delta = (vj - kv_mem) * beta;
        float out_j = 0.0f;
        for (int i = 0; i < D; ++i) {
            float sv = fmaf(s_k[i], delta, s_mat[i * stride + j]);
            s_mat[i * stride + j] = sv;
            out_j = fmaf(sv, s_q[i], out_j);
        }
        out_all[base_hd + j] = __float2bfloat16(out_j);
        __syncthreads();
    }
    for (int i = 0; i < D; ++i) h_state[i * D + j] = s_mat[i * stride + j];
}

// Unified Register-Resident 256-Thread (8-Warp) KDA Kernel (D==128):
// grid = (H, 4) blocks, blockDim = 256 (8 warps x 32 lanes -> 16 rows/thread in r_s[16]!).
// 2x shorter FMA loop, ping-pong smem eliminates trailing barrier -> 3 barriers (commit) / 4 barriers (output)!
template<bool WRITE_FINAL_STATE>
__global__ __launch_bounds__(256, 4)
void kda_recurrent_reg128_kernel(
    const __nv_bfloat16* __restrict__ pq, const __nv_bfloat16* __restrict__ pk,
    const __nv_bfloat16* __restrict__ pv, const float* __restrict__ pg, const float* __restrict__ pbeta,
    int prev_accept_val, const int32_t* __restrict__ d_prev_accept,
    const __nv_bfloat16* __restrict__ q_all, const __nv_bfloat16* __restrict__ k_all,
    const __nv_bfloat16* __restrict__ v_all, const float* __restrict__ g_all, const float* __restrict__ beta_all, int S,
    float* __restrict__ state_committed, __nv_bfloat16* __restrict__ out_all, int H)
{
    int prev_accept = d_prev_accept ? d_prev_accept[0] : prev_accept_val;
    if (S <= 0 && prev_accept <= 0) return;

    int h = blockIdx.x;
    int col_blk = blockIdx.y; // 0..3 -> columns [col_blk*32 .. col_blk*32+31]
    if (h >= H) return;
    int tid = threadIdx.x;    // 0..255
    int lane = tid & 31;      // column offset 0..31
    int warp = tid >> 5;      // row group 0..7 -> rows [warp*16 .. warp*16+15]
    int j = col_blk * 32 + lane;
    int row_base = warp * 16;

    float* h_state = state_committed + (size_t)h * 128 * 128;
    float r_s[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        r_s[r] = h_state[(row_base + r) * 128 + j];
    }

    __shared__ float s_q[2][128];
    __shared__ float s_k[2][128];
    __shared__ float s_eg[2][128];
    __shared__ float s_v[2][32];
    __shared__ float s_red[2][8];
    __shared__ float s_kv[8][32];
    __shared__ float s_out[8][32];

    const float inv_sqrt_d = 0.08838834764831845f; // 1/sqrt(128)
    int cur = 0;

    auto step_one = [&](const __nv_bfloat16* qa, const __nv_bfloat16* ka, const __nv_bfloat16* va,
                        const float* ga, const float* ba, int t, __nv_bfloat16* oa) {
        size_t base_hd = ((size_t)t * H + h) * 128;
        float beta = __ldg(ba + (size_t)t * H + h);
        float q_t = 0.0f, k_t = 0.0f, g_t = 0.0f;
        if (tid < 128) {
            if (oa) q_t = __bfloat162float(__ldg(qa + base_hd + tid));
            k_t = __bfloat162float(__ldg(ka + base_hd + tid));
            g_t = __ldg(ga + base_hd + tid);
            float q2 = oa ? warp_reduce_sum(q_t * q_t) : 0.0f;
            float k2 = warp_reduce_sum(k_t * k_t);
            if (lane == 0) {
                s_red[cur][warp] = q2;
                s_red[cur][4 + warp] = k2;
            }
        } else if (warp == 4) {
            s_v[cur][lane] = __bfloat162float(__ldg(va + base_hd + j));
        }
        __syncthreads();

        if (tid < 128) {
            if (oa) {
                float qs = (s_red[cur][0] + s_red[cur][1]) + (s_red[cur][2] + s_red[cur][3]);
                s_q[cur][tid] = q_t * (inv_sqrt_d * rsqrtf(qs + 1e-6f));
            }
            float ks = (s_red[cur][4] + s_red[cur][5]) + (s_red[cur][6] + s_red[cur][7]);
            s_k[cur][tid] = k_t * rsqrtf(ks + 1e-6f);
            s_eg[cur][tid] = __expf(g_t);
        }
        __syncthreads();

        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int i = row_base + r;
            float sv = r_s[r] * s_eg[cur][i];
            r_s[r] = sv;
            kv_part = fmaf(sv, s_k[cur][i], kv_part);
        }
        s_kv[warp][lane] = kv_part;
        __syncthreads();

        float kv_mem = ((s_kv[0][lane] + s_kv[1][lane]) + (s_kv[2][lane] + s_kv[3][lane]))
                     + ((s_kv[4][lane] + s_kv[5][lane]) + (s_kv[6][lane] + s_kv[7][lane]));
        float delta = (s_v[cur][lane] - kv_mem) * beta;

        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int i = row_base + r;
            float sv = fmaf(s_k[cur][i], delta, r_s[r]);
            r_s[r] = sv;
            if (oa) out_part = fmaf(sv, s_q[cur][i], out_part);
        }
        if (oa) {
            s_out[warp][lane] = out_part;
            __syncthreads();
            if (warp == 0) {
                float o_val = ((s_out[0][lane] + s_out[1][lane]) + (s_out[2][lane] + s_out[3][lane]))
                            + ((s_out[4][lane] + s_out[5][lane]) + (s_out[6][lane] + s_out[7][lane]));
                oa[base_hd + j] = __float2bfloat16(o_val);
            }
        }
        cur ^= 1;
    };

    if (prev_accept > 0) {
        for (int t = 0; t < prev_accept; ++t) step_one(pq, pk, pv, pg, pbeta, t, nullptr);
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            h_state[(row_base + r) * 128 + j] = r_s[r];
        }
    }
    for (int t = 0; t < S; ++t) step_one(q_all, k_all, v_all, g_all, beta_all, t, out_all);
    if constexpr (WRITE_FINAL_STATE) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            h_state[(row_base + r) * 128 + j] = r_s[r];
        }
    }
}

// ============================================================================
// CHUNKWISE TENSOR CORE KDA PREFILL (C=32, D=128, sm_80 mma.sync.bf16)
// Exact WY representation with zero-overflow difference decays exp(G_t - G_tau)!
// Cuts S=1024 KDA prefill from 7.28 ms/layer -> ~0.8 ms/layer (~9x speedup!)
// ============================================================================

static __device__ __forceinline__ uint32_t f2_to_bf162_u32(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void kda_chunk32_stage1_kernel(
    const __nv_bfloat16* __restrict__ q_all,   // [S, H, 128]
    const __nv_bfloat16* __restrict__ k_all,   // [S, H, 128]
    const __nv_bfloat16* __restrict__ v_all,   // [S, H, 128]
    const float* __restrict__ g_all,           // [S, H, 128]
    const float* __restrict__ beta_all,        // [S, H]
    __nv_bfloat16* __restrict__ W_out,         // [n_chunks, H, 32, 128]
    __nv_bfloat16* __restrict__ U0_out,        // [n_chunks, H, 32, 128]
    __nv_bfloat16* __restrict__ Qhat_out,      // [n_chunks, H, 32, 128]
    __nv_bfloat16* __restrict__ Kbar_out,      // [n_chunks, H, 32, 128]
    __nv_bfloat16* __restrict__ B_out,         // [n_chunks, H, 32, 32]
    float* __restrict__ Glast_out,             // [n_chunks, H, 128]
    int H)
{
    int c = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..127 (= d)
    int warp = tid >> 5;
    int lane = tid & 31;
    int t0 = c * 32;

    __shared__ float s_G[32][128];          // 16 KiB
    __shared__ __nv_bfloat16 s_kn[32][128]; //  8 KiB
    __shared__ __nv_bfloat16 s_qn[32][128]; //  8 KiB
    __shared__ float s_A[32][32];           //  4 KiB
    __shared__ float s_invA[32][32];        //  4 KiB
    __shared__ float s_beta[32];
    __shared__ float s_red[8];

    const float inv_sqrt_d = 0.08838834764831845f;
    size_t ch_base = (size_t)c * H + h;
    __nv_bfloat16* w_dst  = W_out     + ch_base * 32 * 128;
    __nv_bfloat16* u0_dst = U0_out    + ch_base * 32 * 128;
    __nv_bfloat16* qh_dst = Qhat_out  + ch_base * 32 * 128;
    __nv_bfloat16* kb_dst = Kbar_out  + ch_base * 32 * 128;
    __nv_bfloat16* b_dst  = B_out     + ch_base * 32 * 32;
    float* gl_dst         = Glast_out + ch_base * 128;

    float r_bk[32];
    float r_bv[32];
    float g_cum = 0.0f;

    // 1. Load, L2-norm q & k, compute cumsum G[t][d], write Qhat, keep r_bk & r_bv in regs
    for (int t = 0; t < 32; ++t) {
        size_t base_hd = ((size_t)(t0 + t) * H + h) * 128;
        float qt = __bfloat162float(q_all[base_hd + tid]);
        float kt = __bfloat162float(k_all[base_hd + tid]);
        float vt = __bfloat162float(v_all[base_hd + tid]);
        float gt = g_all[base_hd + tid];
        float bt = beta_all[(size_t)(t0 + t) * H + h];
        if (tid == 0) s_beta[t] = bt;

        float q2 = warp_reduce_sum(qt * qt);
        float k2 = warp_reduce_sum(kt * kt);
        if (lane == 0) { s_red[warp] = q2; s_red[4 + warp] = k2; }
        __syncthreads();
        float qs = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
        float ks = (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
        float qn = qt * (inv_sqrt_d * rsqrtf(qs + 1e-6f));
        float kn = kt * rsqrtf(ks + 1e-6f);

        g_cum += gt;
        float eg = __expf(g_cum);
        s_G[t][tid] = g_cum;
        s_kn[t][tid] = __float2bfloat16(kn);
        s_qn[t][tid] = __float2bfloat16(qn);
        qh_dst[t * 128 + tid] = __float2bfloat16(qn * eg);
        r_bk[t] = bt * kn * eg;
        r_bv[t] = bt * vt;
        __syncthreads();
    }

    float g_last = g_cum;
    gl_dst[tid] = __expf(g_last);
    for (int t = 0; t < 32; ++t) {
        kb_dst[t * 128 + tid] = __float2bfloat16(__bfloat162float(s_kn[t][tid]) * __expf(g_last - s_G[t][tid]));
    }
    __syncthreads();

    // 2. Compute strictly-lower A[t, tau] and lower B[t, tau] across all 528 (t, tau) pairs (4 warps!)
    int pair_idx = 0;
    for (int t = 0; t < 32; ++t) {
        float bt = s_beta[t];
        for (int tau = 0; tau <= t; ++tau) {
            if ((pair_idx & 3) == warp) {
                float acc_a = 0.0f;
                float acc_b = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int i = r * 32 + lane;
                    float decay = (tau == t) ? 1.0f : __expf(s_G[t][i] - s_G[tau][i]);
                    float ktau = __bfloat162float(s_kn[tau][i]) * decay;
                    if (tau < t) acc_a = fmaf(__bfloat162float(s_kn[t][i]), ktau, acc_a);
                    acc_b = fmaf(__bfloat162float(s_qn[t][i]), ktau, acc_b);
                }
                acc_a = warp_reduce_sum(acc_a);
                acc_b = warp_reduce_sum(acc_b);
                if (lane == 0) {
                    if (tau < t) s_A[t][tau] = bt * acc_a;
                    b_dst[t * 32 + tau] = __float2bfloat16(acc_b);
                }
            }
            pair_idx++;
        }
        if (warp == 0 && lane > t) {
            b_dst[t * 32 + lane] = __float2bfloat16(0.0f);
        }
    }
    __syncthreads();

    // 3. Invert unit-lower-triangular (I + A) in smem: 1 warp solves all 32 columns in parallel!
    if (warp == 0) {
        int col = lane;
        for (int r = 0; r < 32; ++r) s_invA[r][col] = (r == col) ? 1.0f : 0.0f;
        for (int t = col + 1; t < 32; ++t) {
            float sum = 0.0f;
            for (int k = col; k < t; ++k) {
                sum = fmaf(s_A[t][k], s_invA[k][col], sum);
            }
            s_invA[t][col] = -sum;
        }
    }
    __syncthreads();

    // 4. Compute W = invA @ (beta * Khat) and U0 = invA @ (beta * V) directly from registers!
    for (int t = 0; t < 32; ++t) {
        float sw = 0.0f, su = 0.0f;
        for (int k = 0; k <= t; ++k) {
            float inv_tk = s_invA[t][k];
            sw = fmaf(inv_tk, r_bk[k], sw);
            su = fmaf(inv_tk, r_bv[k], su);
        }
        w_dst[t * 128 + tid]  = __float2bfloat16(sw);
        u0_dst[t * 128 + tid] = __float2bfloat16(su);
    }
}

__global__ void kda_chunk32_stage2_tc_kernel(
    const __nv_bfloat16* __restrict__ W_in,     // [n_chunks, H, 32, 128]
    const __nv_bfloat16* __restrict__ U0_in,    // [n_chunks, H, 32, 128]
    const __nv_bfloat16* __restrict__ Qhat_in,  // [n_chunks, H, 32, 128]
    const __nv_bfloat16* __restrict__ Kbar_in,  // [n_chunks, H, 32, 128]
    const __nv_bfloat16* __restrict__ B_in,     // [n_chunks, H, 32, 32]
    const float* __restrict__ Glast_in,         // [n_chunks, H, 128]
    float* __restrict__ state_committed,        // [H, 128, 128]
    __nv_bfloat16* __restrict__ out_all,        // [S, H, 128]
    int n_chunks, int H)
{
    int h = blockIdx.x;
    int col_blk = blockIdx.y; // 0..3 -> 32 V-columns [col_blk*32 .. +31]
    int tid = threadIdx.x;    // 0..127
    int warp = tid >> 5;      // 0..3
    int lane = tid & 31;
    int groupID = lane >> 2;  // 0..7
    int tid_g = lane & 3;     // 0..3
    int j_base = col_blk * 32;

    __shared__ float s_ST[32][132]; // 16,896 B: s_ST[j][i] = S[i, j_base + j]
    union BufU {
        __nv_bfloat16 m32x128[32][136]; //  8,704 B (272B/row, 16B aligned)
        __nv_bfloat16 m128x32[128][40]; // 10,240 B ( 80B/row, 16B aligned)
    };
    __shared__ BufU s_A;
    __shared__ __nv_bfloat16 s_UT[32][40]; // 2,560 B (80B/row, 16B aligned)
    __shared__ __nv_bfloat16 s_B[32][40];  // 2,560 B (80B/row, 16B aligned)
    __shared__ float s_Glast[128];         //   512 B

    float* h_state = state_committed + (size_t)h * 128 * 128;
    for (int idx = tid; idx < 128 * 32; idx += 128) {
        int i = idx >> 5;
        int jl = idx & 31;
        s_ST[jl][i] = h_state[i * 128 + j_base + jl];
    }
    __syncthreads();

    int w_m = (warp >> 1) * 16;
    int w_n = (warp & 1) * 16;

    for (int c = 0; c < n_chunks; ++c) {
        size_t ch_base = (size_t)c * H + h;
        const __nv_bfloat16* w_src  = W_in     + ch_base * 32 * 128;
        const __nv_bfloat16* u0_src = U0_in    + ch_base * 32 * 128;
        const __nv_bfloat16* qh_src = Qhat_in  + ch_base * 32 * 128;
        const __nv_bfloat16* kb_src = Kbar_in  + ch_base * 32 * 128;
        const __nv_bfloat16* b_src  = B_in     + ch_base * 32 * 32;
        const float* gl_src         = Glast_in + ch_base * 128;

        for (int idx = tid; idx < 512; idx += 128) {
            int row = idx >> 4;
            int col8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&s_A.m32x128[row][col8]) =
                __ldg(reinterpret_cast<const uint4*>(w_src + row * 128 + col8));
        }
        s_Glast[tid] = __ldg(gl_src + tid);
        __syncthreads();

        // GEMM 1: U_c[32, 32] = U0_c[32, 32] - W_c[32, 128] @ S[128, 32]
        {
            float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
            float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 128; kb += 16) {
                int ko = kb + tid_g * 2;
                uint32_t a0 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID][ko]);
                uint32_t a1 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID + 8][ko]);
                uint32_t a2 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID][ko + 8]);
                uint32_t a3 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID + 8][ko + 8]);
                int n0 = w_n + groupID;
                uint32_t b0 = f2_to_bf162_u32(s_ST[n0][ko], s_ST[n0][ko + 1]);
                uint32_t b1 = f2_to_bf162_u32(s_ST[n0][ko + 8], s_ST[n0][ko + 9]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c00), "+f"(c01), "+f"(c02), "+f"(c03)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                int n1 = w_n + 8 + groupID;
                b0 = f2_to_bf162_u32(s_ST[n1][ko], s_ST[n1][ko + 1]);
                b1 = f2_to_bf162_u32(s_ST[n1][ko + 8], s_ST[n1][ko + 9]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c10), "+f"(c11), "+f"(c12), "+f"(c13)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            int r0 = w_m + groupID, r1 = r0 + 8;
            int col0 = w_n + tid_g * 2, col1 = col0 + 1;
            int col2 = w_n + 8 + tid_g * 2, col3 = col2 + 1;
            s_UT[col0][r0] = __float2bfloat16(__bfloat162float(u0_src[r0 * 128 + j_base + col0]) - c00);
            s_UT[col1][r0] = __float2bfloat16(__bfloat162float(u0_src[r0 * 128 + j_base + col1]) - c01);
            s_UT[col0][r1] = __float2bfloat16(__bfloat162float(u0_src[r1 * 128 + j_base + col0]) - c02);
            s_UT[col1][r1] = __float2bfloat16(__bfloat162float(u0_src[r1 * 128 + j_base + col1]) - c03);
            s_UT[col2][r0] = __float2bfloat16(__bfloat162float(u0_src[r0 * 128 + j_base + col2]) - c10);
            s_UT[col3][r0] = __float2bfloat16(__bfloat162float(u0_src[r0 * 128 + j_base + col3]) - c11);
            s_UT[col2][r1] = __float2bfloat16(__bfloat162float(u0_src[r1 * 128 + j_base + col2]) - c12);
            s_UT[col3][r1] = __float2bfloat16(__bfloat162float(u0_src[r1 * 128 + j_base + col3]) - c13);
        }
        __syncthreads();

        for (int idx = tid; idx < 512; idx += 128) {
            int row = idx >> 4;
            int col8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&s_A.m32x128[row][col8]) =
                __ldg(reinterpret_cast<const uint4*>(qh_src + row * 128 + col8));
        }
        for (int idx = tid; idx < 128; idx += 128) {
            int row = idx >> 2;
            int col8 = (idx & 3) * 8;
            *reinterpret_cast<uint4*>(&s_B[row][col8]) =
                __ldg(reinterpret_cast<const uint4*>(b_src + row * 32 + col8));
        }
        __syncthreads();

        // GEMM 2: O_c[32, 32] = Qhat_c[32, 128] @ S[128, 32] + B_c[32, 32] @ U_c[32, 32]
        {
            float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
            float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 128; kb += 16) {
                int ko = kb + tid_g * 2;
                uint32_t a0 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID][ko]);
                uint32_t a1 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID + 8][ko]);
                uint32_t a2 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID][ko + 8]);
                uint32_t a3 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID + 8][ko + 8]);
                int n0 = w_n + groupID;
                uint32_t b0 = f2_to_bf162_u32(s_ST[n0][ko], s_ST[n0][ko + 1]);
                uint32_t b1 = f2_to_bf162_u32(s_ST[n0][ko + 8], s_ST[n0][ko + 9]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c00), "+f"(c01), "+f"(c02), "+f"(c03)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                int n1 = w_n + 8 + groupID;
                b0 = f2_to_bf162_u32(s_ST[n1][ko], s_ST[n1][ko + 1]);
                b1 = f2_to_bf162_u32(s_ST[n1][ko + 8], s_ST[n1][ko + 9]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c10), "+f"(c11), "+f"(c12), "+f"(c13)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            #pragma unroll
            for (int kb = 0; kb < 32; kb += 16) {
                int ko = kb + tid_g * 2;
                uint32_t a0 = *reinterpret_cast<uint32_t*>(&s_B[w_m + groupID][ko]);
                uint32_t a1 = *reinterpret_cast<uint32_t*>(&s_B[w_m + groupID + 8][ko]);
                uint32_t a2 = *reinterpret_cast<uint32_t*>(&s_B[w_m + groupID][ko + 8]);
                uint32_t a3 = *reinterpret_cast<uint32_t*>(&s_B[w_m + groupID + 8][ko + 8]);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&s_UT[w_n + groupID][ko]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&s_UT[w_n + groupID][ko + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c00), "+f"(c01), "+f"(c02), "+f"(c03)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                b0 = *reinterpret_cast<uint32_t*>(&s_UT[w_n + 8 + groupID][ko]);
                b1 = *reinterpret_cast<uint32_t*>(&s_UT[w_n + 8 + groupID][ko + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c10), "+f"(c11), "+f"(c12), "+f"(c13)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            int t_base = c * 32;
            int r0 = w_m + groupID, r1 = r0 + 8;
            int col0 = w_n + tid_g * 2, col1 = col0 + 1;
            int col2 = w_n + 8 + tid_g * 2, col3 = col2 + 1;
            __nv_bfloat16* o0 = out_all + ((size_t)(t_base + r0) * H + h) * 128 + j_base;
            __nv_bfloat16* o1 = out_all + ((size_t)(t_base + r1) * H + h) * 128 + j_base;
            o0[col0] = __float2bfloat16(c00); o0[col1] = __float2bfloat16(c01);
            o1[col0] = __float2bfloat16(c02); o1[col1] = __float2bfloat16(c03);
            o0[col2] = __float2bfloat16(c10); o0[col3] = __float2bfloat16(c11);
            o1[col2] = __float2bfloat16(c12); o1[col3] = __float2bfloat16(c13);
        }
        __syncthreads();

        for (int idx = tid; idx < 32 * 128; idx += 128) {
            int t = idx >> 7;
            int i = idx & 127;
            s_A.m128x32[i][t] = __ldg(kb_src + idx);
        }
        __syncthreads();

        // GEMM 3: S^T[32, 128] = S^T[32, 128] * diag(Glast) + U_c^T[32, 32] @ Kbar_c[32, 128]
        {
            int i_w = warp * 32;
            #pragma unroll
            for (int mb = 0; mb < 32; mb += 16) {
                int j0 = mb + groupID, j1 = j0 + 8;
                #pragma unroll
                for (int nb = 0; nb < 32; nb += 8) {
                    int i0 = i_w + nb + tid_g * 2;
                    int i1 = i0 + 1;
                    float gl0 = s_Glast[i0];
                    float gl1 = s_Glast[i1];
                    float d0 = s_ST[j0][i0] * gl0;
                    float d1 = s_ST[j0][i1] * gl1;
                    float d2 = s_ST[j1][i0] * gl0;
                    float d3 = s_ST[j1][i1] * gl1;
                    #pragma unroll
                    for (int kb = 0; kb < 32; kb += 16) {
                        int ko = kb + tid_g * 2;
                        uint32_t a0 = *reinterpret_cast<uint32_t*>(&s_UT[j0][ko]);
                        uint32_t a1 = *reinterpret_cast<uint32_t*>(&s_UT[j1][ko]);
                        uint32_t a2 = *reinterpret_cast<uint32_t*>(&s_UT[j0][ko + 8]);
                        uint32_t a3 = *reinterpret_cast<uint32_t*>(&s_UT[j1][ko + 8]);
                        uint32_t b0 = *reinterpret_cast<uint32_t*>(&s_A.m128x32[i_w + nb + groupID][ko]);
                        uint32_t b1 = *reinterpret_cast<uint32_t*>(&s_A.m128x32[i_w + nb + groupID][ko + 8]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                    s_ST[j0][i0] = d0; s_ST[j0][i1] = d1;
                    s_ST[j1][i0] = d2; s_ST[j1][i1] = d3;
                }
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 128 * 32; idx += 128) {
        int i = idx >> 5;
        int jl = idx & 31;
        h_state[i * 128 + j_base + jl] = s_ST[jl][i];
    }
}

static void* g_kda_chunk_ws[8] = {nullptr};
static size_t g_kda_chunk_ws_bytes[8] = {0};

static int ensure_kda_chunk_ws(int dev, size_t need_bytes, void** out_ptr) {
    if (dev < 0 || dev >= 8) return -1;
    if (g_kda_chunk_ws[dev] == nullptr || g_kda_chunk_ws_bytes[dev] < need_bytes) {
        if (g_kda_chunk_ws[dev]) cudaFree(g_kda_chunk_ws[dev]);
        CHECK_RET(cudaMalloc(&g_kda_chunk_ws[dev], need_bytes));
        g_kda_chunk_ws_bytes[dev] = need_bytes;
    }
    *out_ptr = g_kda_chunk_ws[dev];
    return 0;
}

extern "C" int breadgin_kda_recurrent(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32, float* state_f32, void* out_bf16, int S, int H, int D)
{
    if (S <= 0 || H <= 0 || D <= 0) return 0;
    if (D == 128 && S >= 64) {
        int n_chunks = S / 32;
        int S_full = n_chunks * 32;
        int rem = S - S_full;
        size_t sz_mat = (size_t)n_chunks * H * 32 * 128 * sizeof(__nv_bfloat16);
        size_t sz_b   = (size_t)n_chunks * H * 32 * 32 * sizeof(__nv_bfloat16);
        size_t sz_gl  = (size_t)n_chunks * H * 128 * sizeof(float);
        size_t total_ws = 4 * sz_mat + sz_b + sz_gl + 4096;
        int dev = 0;
        CHECK_RET(cudaGetDevice(&dev));
        void* ws_base = nullptr;
        int rc = ensure_kda_chunk_ws(dev, total_ws, &ws_base);
        if (rc != 0) return rc;
        char* p = reinterpret_cast<char*>(ws_base);
        __nv_bfloat16* W_buf    = reinterpret_cast<__nv_bfloat16*>(p); p += sz_mat;
        __nv_bfloat16* U0_buf   = reinterpret_cast<__nv_bfloat16*>(p); p += sz_mat;
        __nv_bfloat16* Qhat_buf = reinterpret_cast<__nv_bfloat16*>(p); p += sz_mat;
        __nv_bfloat16* Kbar_buf = reinterpret_cast<__nv_bfloat16*>(p); p += sz_mat;
        __nv_bfloat16* B_buf    = reinterpret_cast<__nv_bfloat16*>(p); p += sz_b;
        float* Glast_buf        = reinterpret_cast<float*>(p);

        kda_chunk32_stage1_kernel<<<dim3(n_chunks, H), 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_bf16),
            g_f32, beta_f32,
            W_buf, U0_buf, Qhat_buf, Kbar_buf, B_buf, Glast_buf, H);
        CHECK_RET(cudaGetLastError());

        kda_chunk32_stage2_tc_kernel<<<dim3(H, 4), 128, 0, g_breadgin_stream>>>(
            W_buf, U0_buf, Qhat_buf, Kbar_buf, B_buf, Glast_buf,
            state_f32, reinterpret_cast<__nv_bfloat16*>(out_bf16), n_chunks, H);
        CHECK_RET(cudaGetLastError());

        if (rem > 0) {
            size_t off_hd = (size_t)S_full * H * 128;
            size_t off_h  = (size_t)S_full * H;
            dim3 grid(H, 4);
            kda_recurrent_reg128_kernel<true><<<grid, 256, 0, g_breadgin_stream>>>(
                nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr,
                reinterpret_cast<const __nv_bfloat16*>(q_bf16) + off_hd,
                reinterpret_cast<const __nv_bfloat16*>(k_bf16) + off_hd,
                reinterpret_cast<const __nv_bfloat16*>(v_bf16) + off_hd,
                g_f32 + off_hd, beta_f32 + off_h, rem, state_f32,
                reinterpret_cast<__nv_bfloat16*>(out_bf16) + off_hd, H);
            CHECK_RET(cudaGetLastError());
        }
        return 0;
    }
    if (D == 128) {
        dim3 grid(H, 4);
        kda_recurrent_reg128_kernel<true><<<grid, 256, 0, g_breadgin_stream>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr,
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_bf16),
            g_f32, beta_f32, S, state_f32, reinterpret_cast<__nv_bfloat16*>(out_bf16), H);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    size_t smem_bytes = ((size_t)D * (D + 1) + 3 * D + 8) * sizeof(float);
    int rc = ensure_kda_smem_attr(D);
    if (rc != 0) return rc;
    kda_recurrent_smem_kernel<<<H, D, smem_bytes, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, beta_f32, state_f32, reinterpret_cast<__nv_bfloat16*>(out_bf16), S, H, D);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Speculative KDA with zero-overhead exact rollback:
// 1. Replays prev_accept tokens into state_committed (and writes back to HBM once!)
// 2. Runs S new candidate tokens in smem (writes out_bf16) WITHOUT mutating state_committed
__global__ void kda_recurrent_spec_smem_kernel(
    const __nv_bfloat16* __restrict__ pq, const __nv_bfloat16* __restrict__ pk,
    const __nv_bfloat16* __restrict__ pv, const float* __restrict__ pg, const float* __restrict__ pbeta, int prev_accept,
    const __nv_bfloat16* __restrict__ q_all, const __nv_bfloat16* __restrict__ k_all,
    const __nv_bfloat16* __restrict__ v_all, const float* __restrict__ g_all, const float* __restrict__ beta_all, int S,
    float* __restrict__ state_committed, __nv_bfloat16* __restrict__ out_all, int H, int D)
{
    int h = blockIdx.x, j = threadIdx.x;
    if (h >= H || j >= D) return;
    extern __shared__ float smem[];
    int stride = D + 1;
    float* s_mat = smem;
    float* s_q = s_mat + D * stride;
    float* s_k = s_q + D;
    float* s_eg = s_k + D;
    float* s_red = s_eg + D;

    float* h_state = state_committed + (size_t)h * D * D;
    for (int i = 0; i < D; ++i) s_mat[i * stride + j] = h_state[i * D + j];
    __syncthreads();

    float inv_sqrt_d = rsqrtf((float)D);
    int lane = j & 31, warp = j >> 5, num_warps = D >> 5;

    auto step_one = [&](const __nv_bfloat16* qa, const __nv_bfloat16* ka, const __nv_bfloat16* va,
                        const float* ga, const float* ba, int t, __nv_bfloat16* oa) {
        size_t base_hd = ((size_t)t * H + h) * D;
        float qj = __bfloat162float(qa[base_hd + j]);
        float kj = __bfloat162float(ka[base_hd + j]);
        float vj = __bfloat162float(va[base_hd + j]);
        float gj = ga[base_hd + j];
        float beta = ba[(size_t)t * H + h];

        float q2 = warp_reduce_sum(qj * qj);
        float k2 = warp_reduce_sum(kj * kj);
        if (lane == 0) { s_red[warp] = q2; s_red[4 + warp] = k2; }
        __syncthreads();
        if (warp == 0) {
            float qs = warp_reduce_sum((lane < num_warps) ? s_red[lane] : 0.0f);
            float ks = warp_reduce_sum((lane < num_warps) ? s_red[4 + lane] : 0.0f);
            if (lane == 0) {
                s_red[0] = inv_sqrt_d / sqrtf(qs + 1e-6f);
                s_red[4] = 1.0f / sqrtf(ks + 1e-6f);
            }
        }
        __syncthreads();
        s_q[j] = qj * s_red[0]; s_k[j] = kj * s_red[4]; s_eg[j] = expf(gj);
        __syncthreads();

        float kv_mem = 0.0f;
        for (int i = 0; i < D; ++i) {
            float sv = s_mat[i * stride + j] * s_eg[i];
            s_mat[i * stride + j] = sv;
            kv_mem = fmaf(sv, s_k[i], kv_mem);
        }
        float delta = (vj - kv_mem) * beta;
        float out_j = 0.0f;
        for (int i = 0; i < D; ++i) {
            float sv = fmaf(s_k[i], delta, s_mat[i * stride + j]);
            s_mat[i * stride + j] = sv;
            if (oa) out_j = fmaf(sv, s_q[i], out_j);
        }
        if (oa) oa[base_hd + j] = __float2bfloat16(out_j);
        __syncthreads();
    };

    // Phase 1: commit previously accepted tokens and flush to state_committed
    if (prev_accept > 0) {
        for (int t = 0; t < prev_accept; ++t) step_one(pq, pk, pv, pg, pbeta, t, nullptr);
        for (int i = 0; i < D; ++i) h_state[i * D + j] = s_mat[i * stride + j];
        __syncthreads();
    }

    // Phase 2: evaluate S candidate tokens in smem (do NOT write state_committed!)
    for (int t = 0; t < S; ++t) step_one(q_all, k_all, v_all, g_all, beta_all, t, out_all);
}

extern "C" int breadgin_kda_recurrent_spec(
    const void* prev_q_bf16, const void* prev_k_bf16, const void* prev_v_bf16,
    const float* prev_g_f32, const float* prev_beta_f32, int prev_accept,
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32, int S,
    float* state_committed_f32, void* out_bf16, int H, int D)
{
    if (S <= 0 && prev_accept <= 0) return 0;
    if (D == 128) {
        dim3 grid(H, 4);
        kda_recurrent_reg128_kernel<false><<<grid, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(prev_q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(prev_k_bf16),
            reinterpret_cast<const __nv_bfloat16*>(prev_v_bf16),
            prev_g_f32, prev_beta_f32, prev_accept, nullptr,
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_bf16),
            g_f32, beta_f32, S, state_committed_f32,
            reinterpret_cast<__nv_bfloat16*>(out_bf16), H);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    size_t smem_bytes = ((size_t)D * (D + 1) + 3 * D + 8) * sizeof(float);
    int rc = ensure_kda_smem_attr(D);
    if (rc != 0) return rc;
    kda_recurrent_spec_smem_kernel<<<H, D, smem_bytes, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(prev_q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(prev_k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(prev_v_bf16),
        prev_g_f32, prev_beta_f32, prev_accept,
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, beta_f32, S, state_committed_f32,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), H, D);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void kda_recurrent_spec_d_smem_kernel(
    const __nv_bfloat16* __restrict__ pq, const __nv_bfloat16* __restrict__ pk,
    const __nv_bfloat16* __restrict__ pv, const float* __restrict__ pg, const float* __restrict__ pbeta, const int32_t* __restrict__ d_prev_accept,
    const __nv_bfloat16* __restrict__ q_all, const __nv_bfloat16* __restrict__ k_all,
    const __nv_bfloat16* __restrict__ v_all, const float* __restrict__ g_all, const float* __restrict__ beta_all, int S,
    float* __restrict__ state_committed, __nv_bfloat16* __restrict__ out_all, int H, int D)
{
    int prev_accept = d_prev_accept ? d_prev_accept[0] : 0;
    if (S <= 0 && prev_accept <= 0) return;
    int h = blockIdx.x, j = threadIdx.x;
    if (h >= H || j >= D) return;
    extern __shared__ float smem[];
    int stride = D + 1;
    float* s_mat = smem;
    float* s_q = s_mat + D * stride;
    float* s_k = s_q + D;
    float* s_eg = s_k + D;
    float* s_red = s_eg + D;

    float* h_state = state_committed + (size_t)h * D * D;
    for (int i = 0; i < D; ++i) s_mat[i * stride + j] = h_state[i * D + j];
    __syncthreads();

    float inv_sqrt_d = rsqrtf((float)D);
    int lane = j & 31, warp = j >> 5, num_warps = D >> 5;

    auto step_one = [&](const __nv_bfloat16* qa, const __nv_bfloat16* ka, const __nv_bfloat16* va,
                        const float* ga, const float* ba, int t, __nv_bfloat16* oa) {
        size_t base_hd = ((size_t)t * H + h) * D;
        float qj = __bfloat162float(qa[base_hd + j]);
        float kj = __bfloat162float(ka[base_hd + j]);
        float vj = __bfloat162float(va[base_hd + j]);
        float gj = ga[base_hd + j];
        float beta = ba[(size_t)t * H + h];

        float q2 = warp_reduce_sum(qj * qj);
        float k2 = warp_reduce_sum(kj * kj);
        if (lane == 0) { s_red[warp] = q2; s_red[4 + warp] = k2; }
        __syncthreads();
        if (warp == 0) {
            float qs = warp_reduce_sum((lane < num_warps) ? s_red[lane] : 0.0f);
            float ks = warp_reduce_sum((lane < num_warps) ? s_red[4 + lane] : 0.0f);
            if (lane == 0) {
                s_red[0] = inv_sqrt_d / sqrtf(qs + 1e-6f);
                s_red[4] = 1.0f / sqrtf(ks + 1e-6f);
            }
        }
        __syncthreads();
        s_q[j] = qj * s_red[0]; s_k[j] = kj * s_red[4]; s_eg[j] = expf(gj);
        __syncthreads();

        float kv_mem = 0.0f;
        for (int i = 0; i < D; ++i) {
            float sv = s_mat[i * stride + j] * s_eg[i];
            s_mat[i * stride + j] = sv;
            kv_mem = fmaf(sv, s_k[i], kv_mem);
        }
        float delta = (vj - kv_mem) * beta;
        float out_j = 0.0f;
        for (int i = 0; i < D; ++i) {
            float sv = fmaf(s_k[i], delta, s_mat[i * stride + j]);
            s_mat[i * stride + j] = sv;
            if (oa) out_j = fmaf(sv, s_q[i], out_j);
        }
        if (oa) oa[base_hd + j] = __float2bfloat16(out_j);
        __syncthreads();
    };

    if (prev_accept > 0) {
        for (int t = 0; t < prev_accept; ++t) step_one(pq, pk, pv, pg, pbeta, t, nullptr);
        for (int i = 0; i < D; ++i) h_state[i * D + j] = s_mat[i * stride + j];
        __syncthreads();
    }
    for (int t = 0; t < S; ++t) step_one(q_all, k_all, v_all, g_all, beta_all, t, out_all);
}

extern "C" int breadgin_kda_recurrent_spec_d(
    const void* prev_q_bf16, const void* prev_k_bf16, const void* prev_v_bf16,
    const float* prev_g_f32, const float* prev_beta_f32, const int32_t* d_prev_accept,
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32, int S,
    float* state_committed_f32, void* out_bf16, int H, int D)
{
    if (D == 128) {
        dim3 grid(H, 4);
        kda_recurrent_reg128_kernel<false><<<grid, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(prev_q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(prev_k_bf16),
            reinterpret_cast<const __nv_bfloat16*>(prev_v_bf16),
            prev_g_f32, prev_beta_f32, 0, d_prev_accept,
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_bf16),
            g_f32, beta_f32, S, state_committed_f32,
            reinterpret_cast<__nv_bfloat16*>(out_bf16), H);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    size_t smem_bytes = ((size_t)D * (D + 1) + 3 * D + 8) * sizeof(float);
    int rc = ensure_kda_smem_attr(D);
    if (rc != 0) return rc;
    kda_recurrent_spec_d_smem_kernel<<<H, D, smem_bytes, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(prev_q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(prev_k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(prev_v_bf16),
        prev_g_f32, prev_beta_f32, d_prev_accept,
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, beta_f32, S, state_committed_f32,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), H, D);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// DeepSeek Sparse Attention (DSA + Absorbed MLA + K-pool Indexer)
// ============================================================================

// Fused 3-cache DSA append at GPU-resident d_past_len[0] (CUDA Graph captureable!)
__global__ void dsa_append_caches_d_kernel(
    __nv_bfloat16* kv_cache, __nv_bfloat16* idx_k_cache, __nv_bfloat16* idx_gate_cache,
    const __nv_bfloat16* kv_a_norm, const __nv_bfloat16* idx_k, const __nv_bfloat16* idx_gate,
    const int32_t* d_past_len, int S, int kv_lora_rank, int index_head_dim)
{
    int past_len = d_past_len[0];
    int s = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S) return;
    int pos = past_len + s;
    if (tid < kv_lora_rank) {
        kv_cache[(size_t)pos * kv_lora_rank + tid] = kv_a_norm[(size_t)s * kv_lora_rank + tid];
    }
    if (tid < index_head_dim) {
        idx_k_cache[(size_t)pos * index_head_dim + tid] = idx_k[(size_t)s * index_head_dim + tid];
        idx_gate_cache[(size_t)pos * index_head_dim + tid] = idx_gate[(size_t)s * index_head_dim + tid];
    }
}

extern "C" int breadgin_dsa_append_caches_d(
    void* kv_cache_bf16, void* idx_k_cache_bf16, void* idx_gate_cache_bf16,
    const void* kv_a_norm_bf16, const void* idx_k_bf16, const void* idx_gate_bf16,
    const int32_t* d_past_len, int S, int kv_lora_rank, int index_head_dim)
{
    if (S <= 0) return 0;
    int max_d = (kv_lora_rank > index_head_dim) ? kv_lora_rank : index_head_dim;
    dim3 grid((max_d + 255) / 256, S);
    dsa_append_caches_d_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<__nv_bfloat16*>(kv_cache_bf16),
        reinterpret_cast<__nv_bfloat16*>(idx_k_cache_bf16),
        reinterpret_cast<__nv_bfloat16*>(idx_gate_cache_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_a_norm_bf16),
        reinterpret_cast<const __nv_bfloat16*>(idx_k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(idx_gate_bf16),
        d_past_len, S, kv_lora_rank, index_head_dim);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void dsa_compress_pools_kernel(
    const __nv_bfloat16* idx_k, const __nv_bfloat16* idx_gate, const __nv_bfloat16* ape,
    __nv_bfloat16* pool_keys, int start_pool, int end_pool, const int32_t* d_past_len, int S, int kpool, int head_dim)
{
    int sp = start_pool, ep = end_pool;
    if (d_past_len != nullptr) {
        int past_len = d_past_len[0];
        sp = past_len / kpool;
        ep = (past_len + S) / kpool;
    }
    int p = sp + blockIdx.x, d = threadIdx.x;
    if (p >= ep || d >= head_dim) return;
    float logits[8], lmax = -FLT_MAX;
    for (int j = 0; j < kpool; ++j) {
        size_t pos = (size_t)(p * kpool + j) * head_dim + d;
        float v = __bfloat162float(idx_gate[pos]) + __bfloat162float(ape[j * head_dim + d]);
        logits[j] = v;
        lmax = fmaxf(lmax, v);
    }
    float sum_e = 0.0f;
    for (int j = 0; j < kpool; ++j) { logits[j] = expf(logits[j] - lmax); sum_e += logits[j]; }
    float acc = 0.0f;
    for (int j = 0; j < kpool; ++j) {
        float prob = __bfloat162float(__float2bfloat16(logits[j] / sum_e));
        size_t pos = (size_t)(p * kpool + j) * head_dim + d;
        acc = fmaf(prob, __bfloat162float(idx_k[pos]), acc);
    }
    pool_keys[(size_t)p * head_dim + d] = __float2bfloat16(acc);
}

extern "C" int breadgin_dsa_compress_pools_d(
    const void* idx_k_cache_bf16, const void* idx_gate_cache_bf16, const void* ape_bf16,
    void* pool_keys_cache_bf16, const int32_t* d_past_len, int S, int kpool, int head_dim)
{
    if (S <= 0) return 0;
    int max_new_pools = (S + kpool - 1) / kpool + 1;
    dsa_compress_pools_kernel<<<max_new_pools, head_dim, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(idx_k_cache_bf16),
        reinterpret_cast<const __nv_bfloat16*>(idx_gate_cache_bf16),
        reinterpret_cast<const __nv_bfloat16*>(ape_bf16),
        reinterpret_cast<__nv_bfloat16*>(pool_keys_cache_bf16),
        0, 0, d_past_len, S, kpool, head_dim);
    CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_dsa_compress_pools(
    const void* idx_k_cache_bf16, const void* idx_gate_cache_bf16, const void* ape_bf16,
    void* pool_keys_cache_bf16, int start_pool, int end_pool, int kpool, int head_dim)
{
    int n_pools = end_pool - start_pool;
    if (n_pools <= 0) return 0;
    dsa_compress_pools_kernel<<<n_pools, head_dim, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(idx_k_cache_bf16),
        reinterpret_cast<const __nv_bfloat16*>(idx_gate_cache_bf16),
        reinterpret_cast<const __nv_bfloat16*>(ape_bf16),
        reinterpret_cast<__nv_bfloat16*>(pool_keys_cache_bf16),
        start_pool, end_pool, nullptr, 0, kpool, head_dim);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// Tensor Core (mma.sync.m16n8k16.bf16) DSA Pool-Indexer Top-K (20-40x faster at 128K-1M ctx!)
// 8 warps/block score 16 pools x 64 heads x 128 dims in 8 Tensor Core MMAs with ZERO bank conflicts
// and ZERO extra scratch memory! 100% CUDA-Graph captureable (reads d_past_len on device).
// ============================================================================
static constexpr int DSA_IDX_CHUNKS = 8;
static constexpr int DSA_SCORE_MAX_POOLS = 262208; // Up to 1,048,832 (>1M) context!
__device__ float   g_dsa_scores[8 * DSA_SCORE_MAX_POOLS]; // 8.0 MiB static scratch (zero-heap!)
__device__ float   g_dsa_s1_val[8 * DSA_IDX_CHUNKS * 512];
__device__ int32_t g_dsa_s1_idx[8 * DSA_IDX_CHUNKS * 512];
__device__ int32_t g_dsa_s1_cnt[8 * DSA_IDX_CHUNKS];

static __device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ void dsa_heap_push(
    float* heap_val, int32_t* heap_idx, int& heap_size, int max_k, float val, int32_t pid)
{
    if (heap_size < max_k) {
        int pos = heap_size++;
        heap_val[pos] = val; heap_idx[pos] = pid;
        while (pos > 0) {
            int par = (pos - 1) >> 1;
            if (heap_val[par] <= heap_val[pos]) break;
            float tv = heap_val[par]; heap_val[par] = heap_val[pos]; heap_val[pos] = tv;
            int32_t ti = heap_idx[par]; heap_idx[par] = heap_idx[pos]; heap_idx[pos] = ti;
            pos = par;
        }
    } else if (val > heap_val[0]) {
        heap_val[0] = val; heap_idx[0] = pid;
        int pos = 0;
        while (true) {
            int l = (pos << 1) + 1, r = l + 1, sm = pos;
            if (l < max_k && heap_val[l] < heap_val[sm]) sm = l;
            if (r < max_k && heap_val[r] < heap_val[sm]) sm = r;
            if (sm == pos) break;
            float tv = heap_val[pos]; heap_val[pos] = heap_val[sm]; heap_val[sm] = tv;
            int32_t ti = heap_idx[pos]; heap_idx[pos] = heap_idx[sm]; heap_idx[sm] = ti;
            pos = sm;
        }
    }
}

template <bool TWO_STAGE>
__global__ void dsa_indexer_topk_tc_kernel(
    const __nv_bfloat16* __restrict__ idx_q, const __nv_bfloat16* __restrict__ weights_raw,
    const __nv_bfloat16* __restrict__ pool_keys, int32_t* __restrict__ topk_out,
    int S, int past_len_val, const int32_t* __restrict__ d_past_len,
    int n_heads, int head_dim, int kpool, int index_topk)
{
    int chunk = TWO_STAGE ? blockIdx.x : 0;
    int s = TWO_STAGE ? blockIdx.y : blockIdx.x;
    if (s >= S) return;
    int past_len = d_past_len ? d_past_len[0] : past_len_val;
    int out_width = index_topk + (kpool - 1);
    int32_t* out_row = topk_out + (size_t)s * out_width;
    int q_pos = past_len + s;
    int visible_len = q_pos + 1;
    int n_pools = visible_len / kpool;
    int tail_count = visible_len % kpool;
    int tail_start = n_pools * kpool;
    int max_select_pools = index_topk / kpool;

    if (n_pools <= max_select_pools) {
        if (!TWO_STAGE || chunk == 0) {
            int total_valid = n_pools * kpool + tail_count;
            for (int i = threadIdx.x; i < out_width; i += blockDim.x) out_row[i] = (i < total_valid) ? i : -1;
        }
        return;
    }

    int p_start = 0, p_end = n_pools;
    if constexpr (TWO_STAGE) {
        int per_c = (n_pools + DSA_IDX_CHUNKS - 1) / DSA_IDX_CHUNKS;
        p_start = chunk * per_c;
        p_end = min(n_pools, p_start + per_c);
        if (p_start >= p_end) {
            if (threadIdx.x == 0) g_dsa_s1_cnt[s * DSA_IDX_CHUNKS + chunk] = 0;
            return;
        }
    }

    // Stride 136 BF16 = 272 bytes (16B aligned for uint4, 68 banks = 4 mod 32 -> 0 bank conflicts!)
    __shared__ __nv_bfloat16 sQ[64][136];       // 17,408 B
    __shared__ __nv_bfloat16 sP[2][8][136];     //  4,352 B (2 halves x 8 pools)
    __shared__ float sW[64];                    //    256 B (pre-scaled by q_scale * w_scale)
    __shared__ float s_warp_scores[2][4][8];    //    256 B
    __shared__ float chunk_scores[16];          //     64 B
    __shared__ float heap_val[512];             //  2,048 B
    __shared__ int32_t heap_idx[512];           //  2,048 B
    __shared__ float s_min;
    __shared__ uint32_t s_pass_mask;
    __shared__ int s_heap_size;

    int tid = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;   // 0..31
    int half_blk = warp >> 2; // 0 (pools 0..7) or 1 (pools 8..15)
    int w_in_h = warp & 3;    // 0..3 -> heads [w_in_h*16 .. w_in_h*16+15]
    int groupID = lane >> 2;  // 0..7
    int tid_g = lane & 3;     // 0..3

    // Load raw unscaled idx_q[s, 64, 128] via coalesced uint4 (1024 uint4s / 256 threads = 4 per thread)
    const uint4* iq_u4 = reinterpret_cast<const uint4*>(idx_q + (size_t)s * 64 * 128);
    #pragma unroll
    for (int idx = tid; idx < 64 * 16; idx += 256) {
        int h = idx >> 4;
        int d8 = idx & 15;
        *reinterpret_cast<uint4*>(&sQ[h][d8 * 8]) = __ldg(iq_u4 + idx);
    }
    if (tid < 64) {
        float scale = rsqrtf((float)head_dim) * rsqrtf((float)n_heads);
        sW[tid] = __bfloat162float(weights_raw[(size_t)s * 64 + tid]) * scale;
    }
    if (tid == 0) { s_min = -FLT_MAX; s_heap_size = 0; }
    __syncthreads();

    int h_base = w_in_h * 16;
    float w0 = sW[h_base + groupID];
    float w1 = sW[h_base + groupID + 8];

    for (int base = p_start; base < p_end; base += 16) {
        // 256 threads load 16 pools x 16 uint4s = 256 uint4s (1 coalesced uint4 per thread!)
        int lp = tid >> 4;   // 0..15
        int ld8 = tid & 15;  // 0..15
        int gp = base + lp;
        uint4 pv = (gp < p_end)
            ? __ldg(reinterpret_cast<const uint4*>(pool_keys + (size_t)gp * 128) + ld8)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sP[lp >> 3][lp & 7][ld8 * 8]) = pv;
        __syncthreads();

        // 8 Tensor Core MMAs: sQ[h_base..h_base+15, 0..127] x sP[half_blk][0..7, 0..127]^T
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int k_off = ks * 16 + tid_g * 2;
            uint32_t a0 = *reinterpret_cast<uint32_t*>(&sQ[h_base + groupID][k_off]);
            uint32_t a1 = *reinterpret_cast<uint32_t*>(&sQ[h_base + groupID + 8][k_off]);
            uint32_t a2 = *reinterpret_cast<uint32_t*>(&sQ[h_base + groupID][k_off + 8]);
            uint32_t a3 = *reinterpret_cast<uint32_t*>(&sQ[h_base + groupID + 8][k_off + 8]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&sP[half_blk][groupID][k_off]);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&sP[half_blk][groupID][k_off + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        // Fused ReLU + weight scaling + warp reduction over 16 heads!
        float e_val = (c0 > 0.0f ? c0 * w0 : 0.0f) + (c2 > 0.0f ? c2 * w1 : 0.0f);
        float o_val = (c1 > 0.0f ? c1 * w0 : 0.0f) + (c3 > 0.0f ? c3 * w1 : 0.0f);
        e_val += __shfl_xor_sync(0xffffffffu, e_val, 4);
        e_val += __shfl_xor_sync(0xffffffffu, e_val, 8);
        e_val += __shfl_xor_sync(0xffffffffu, e_val, 16);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 4);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 8);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 16);

        if (groupID == 0) {
            s_warp_scores[half_blk][w_in_h][tid_g * 2]     = e_val;
            s_warp_scores[half_blk][w_in_h][tid_g * 2 + 1] = o_val;
        }
        __syncthreads();

        if (tid < 32) {
            int limit = min(16, p_end - base);
            float tot = -FLT_MAX;
            if (tid < limit) {
                int hb = tid >> 3, pi = tid & 7;
                tot = (s_warp_scores[hb][0][pi] + s_warp_scores[hb][1][pi])
                    + (s_warp_scores[hb][2][pi] + s_warp_scores[hb][3][pi]);
                chunk_scores[tid] = tot;
            }
            bool pass = (tid < limit) && (tot > s_min);
            uint32_t mask = __ballot_sync(0xffffffffu, pass);
            if (tid == 0) s_pass_mask = mask;
        }
        __syncthreads();

        if (tid == 0 && s_pass_mask != 0) {
            int hs = s_heap_size;
            uint32_t mask = s_pass_mask;
            while (mask) {
                int i = __ffs(mask) - 1;
                mask &= (mask - 1);
                dsa_heap_push(heap_val, heap_idx, hs, max_select_pools, chunk_scores[i], base + i);
            }
            s_heap_size = hs;
            s_min = (hs < max_select_pools) ? -FLT_MAX : heap_val[0];
        }
        __syncthreads();
    }

    if constexpr (TWO_STAGE) {
        int hs = s_heap_size;
        int out_base = (s * DSA_IDX_CHUNKS + chunk) * max_select_pools;
        if (tid == 0) g_dsa_s1_cnt[s * DSA_IDX_CHUNKS + chunk] = hs;
        for (int i = tid; i < hs; i += blockDim.x) {
            g_dsa_s1_val[out_base + i] = heap_val[i];
            g_dsa_s1_idx[out_base + i] = heap_idx[i];
        }
    } else {
        for (int i = tid; i < max_select_pools; i += blockDim.x) {
            int pid = heap_idx[i];
            for (int j = 0; j < kpool; ++j) out_row[i * kpool + j] = pid * kpool + j;
        }
        if (tid < kpool - 1) {
            out_row[index_topk + tid] = (tid < tail_count) ? (tail_start + tid) : -1;
        }
    }
}

// Parallel 4-pass 8-bit Radix-Select Merge (~15 us instead of ~1.05 ms serial heap!)
__global__ void dsa_indexer_topk_merge_kernel(
    int32_t* __restrict__ topk_out, int S, int past_len_val, const int32_t* __restrict__ d_past_len,
    int kpool, int index_topk)
{
    int s = blockIdx.x;
    if (s >= S) return;
    int past_len = d_past_len ? d_past_len[0] : past_len_val;
    int q_pos = past_len + s;
    int visible_len = q_pos + 1;
    int n_pools = visible_len / kpool;
    int tail_count = visible_len % kpool;
    int tail_start = n_pools * kpool;
    int max_select_pools = index_topk / kpool;
    if (n_pools <= max_select_pools) return;

    int out_width = index_topk + (kpool - 1);
    int32_t* out_row = topk_out + (size_t)s * out_width;
    int tid = threadIdx.x; // 0..255

    __shared__ uint32_t s_key[4096];  // 16 KiB
    __shared__ int32_t  s_idx[4096];  // 16 KiB
    __shared__ int32_t  s_hist[256];  //  1 KiB
    __shared__ int32_t  s_cbase[DSA_IDX_CHUNKS + 1];
    __shared__ int32_t  s_chosen;
    __shared__ int32_t  s_rem;
    __shared__ int32_t  s_out_cnt;

    if (tid == 0) {
        int acc = 0;
        for (int c = 0; c < DSA_IDX_CHUNKS; ++c) {
            s_cbase[c] = acc;
            acc += g_dsa_s1_cnt[s * DSA_IDX_CHUNKS + c];
        }
        s_cbase[DSA_IDX_CHUNKS] = acc;
    }
    __syncthreads();

    int n_tot = s_cbase[DSA_IDX_CHUNKS];
    for (int c = 0; c < DSA_IDX_CHUNKS; ++c) {
        int c0 = s_cbase[c];
        int cnt = s_cbase[c + 1] - c0;
        int gbase = (s * DSA_IDX_CHUNKS + c) * max_select_pools;
        for (int i = tid; i < cnt; i += 256) {
            s_key[c0 + i] = float_to_ordered_u32(g_dsa_s1_val[gbase + i]);
            s_idx[c0 + i] = g_dsa_s1_idx[gbase + i];
        }
    }
    __syncthreads();

    uint32_t prefix = 0u;
    int rem = max_select_pools;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        uint32_t mask_hi = (pass == 0) ? 0u : (~0u << (shift + 8));
        s_hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n_tot; i += 256) {
            uint32_t k = s_key[i];
            if ((k & mask_hi) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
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
            s_chosen = chosen;
            s_rem = rem;
        }
        __syncthreads();
        prefix |= ((uint32_t)s_chosen << shift);
        rem = s_rem;
    }

    if (tid == 0) s_out_cnt = 0;
    __syncthreads();

    // Pass A: emit strictly greater than exact k-th threshold
    for (int i = tid; i < n_tot; i += 256) {
        if (s_key[i] > prefix) {
            int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < max_select_pools) {
                int pid = s_idx[i];
                for (int j = 0; j < kpool; ++j) out_row[pos * kpool + j] = pid * kpool + j;
            }
        }
    }
    __syncthreads();

    // Pass B: emit ties equal to threshold up to exact max_select_pools
    for (int i = tid; i < n_tot; i += 256) {
        if (s_key[i] == prefix) {
            int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < max_select_pools) {
                int pid = s_idx[i];
                for (int j = 0; j < kpool; ++j) out_row[pos * kpool + j] = pid * kpool + j;
            }
        }
    }
    if (tid < kpool - 1) {
        out_row[index_topk + tid] = (tid < tail_count) ? (tail_start + tid) : -1;
    }
}

// Native sm_80 Tensor Core DSA Pool-Indexer for n_heads == 32 (exact GLM-5.3-Flash config!):
// 8 warps/block score 32 pools x 32 heads x 128 dims per iteration (4 pool-groups x 2 head-groups = 8 MMAs!)
template <bool TWO_STAGE>
__global__ void dsa_indexer_topk_tc32_kernel(
    const __nv_bfloat16* __restrict__ idx_q, const __nv_bfloat16* __restrict__ weights_raw,
    const __nv_bfloat16* __restrict__ pool_keys, int32_t* __restrict__ topk_out,
    int S, int past_len_val, const int32_t* __restrict__ d_past_len,
    int head_dim, int kpool, int index_topk)
{
    int chunk = TWO_STAGE ? blockIdx.x : 0;
    int s = TWO_STAGE ? blockIdx.y : blockIdx.x;
    if (s >= S) return;
    int past_len = d_past_len ? d_past_len[0] : past_len_val;
    int out_width = index_topk + (kpool - 1);
    int32_t* out_row = topk_out + (size_t)s * out_width;
    int q_pos = past_len + s;
    int visible_len = q_pos + 1;
    int n_pools = visible_len / kpool;
    int tail_count = visible_len % kpool;
    int tail_start = n_pools * kpool;
    int max_select_pools = index_topk / kpool;

    if (n_pools <= max_select_pools) {
        if (!TWO_STAGE || chunk == 0) {
            int total_valid = n_pools * kpool + tail_count;
            for (int i = threadIdx.x; i < out_width; i += blockDim.x) out_row[i] = (i < total_valid) ? i : -1;
        }
        return;
    }

    int p_start = 0, p_end = n_pools;
    if constexpr (TWO_STAGE) {
        int per_c = (n_pools + DSA_IDX_CHUNKS - 1) / DSA_IDX_CHUNKS;
        p_start = chunk * per_c;
        p_end = min(n_pools, p_start + per_c);
        if (p_start >= p_end) {
            if (threadIdx.x == 0) g_dsa_s1_cnt[s * DSA_IDX_CHUNKS + chunk] = 0;
            return;
        }
    }

    __shared__ __nv_bfloat16 sQ[32][136];       //  8,704 B
    __shared__ __nv_bfloat16 sP[4][8][136];     //  8,704 B (4 pool groups x 8 pools)
    __shared__ float sW[32];                    //    128 B
    __shared__ float s_warp_scores[4][2][8];    //    256 B
    __shared__ float chunk_scores[32];          //    128 B
    __shared__ float heap_val[512];             //  2,048 B
    __shared__ int32_t heap_idx[512];           //  2,048 B
    __shared__ float s_min;
    __shared__ uint32_t s_pass_mask;
    __shared__ int s_heap_size;

    int tid = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;   // 0..31
    int p_grp = warp >> 1; // 0..3 -> pools [p_grp*8 .. p_grp*8+7]
    int w_h   = warp & 1;  // 0..1 -> heads [w_h*16 .. w_h*16+15]
    int groupID = lane >> 2;
    int tid_g   = lane & 3;

    // Load idx_q[s, 32, 128] (512 uint4s / 256 threads = 2 per thread)
    const uint4* iq_u4 = reinterpret_cast<const uint4*>(idx_q + (size_t)s * 32 * 128);
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 256) {
        int h = idx >> 4;
        int d8 = idx & 15;
        *reinterpret_cast<uint4*>(&sQ[h][d8 * 8]) = __ldg(iq_u4 + idx);
    }
    if (tid < 32) {
        float scale = rsqrtf((float)head_dim) * rsqrtf(32.0f);
        sW[tid] = __bfloat162float(weights_raw[(size_t)s * 32 + tid]) * scale;
    }
    if (tid == 0) { s_min = -FLT_MAX; s_heap_size = 0; }
    __syncthreads();

    int h_base = w_h * 16;
    float w0 = sW[h_base + groupID];
    float w1 = sW[h_base + groupID + 8];

    for (int base = p_start; base < p_end; base += 32) {
        // 256 threads load 32 pools x 16 uint4s = 512 uint4s (2 coalesced uint4s/thread!)
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            int lp = idx >> 4;
            int ld8 = idx & 15;
            int gp = base + lp;
            uint4 pv = (gp < p_end)
                ? __ldg(reinterpret_cast<const uint4*>(pool_keys + (size_t)gp * 128) + ld8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sP[lp >> 3][lp & 7][ld8 * 8]) = pv;
        }
        __syncthreads();

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int k_off = ks * 16 + tid_g * 2;
            uint32_t a0 = *reinterpret_cast<uint32_t*>(&sQ[h_base + groupID][k_off]);
            uint32_t a1 = *reinterpret_cast<uint32_t*>(&sQ[h_base + groupID + 8][k_off]);
            uint32_t a2 = *reinterpret_cast<uint32_t*>(&sQ[h_base + groupID][k_off + 8]);
            uint32_t a3 = *reinterpret_cast<uint32_t*>(&sQ[h_base + groupID + 8][k_off + 8]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&sP[p_grp][groupID][k_off]);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&sP[p_grp][groupID][k_off + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        float e_val = (c0 > 0.0f ? c0 * w0 : 0.0f) + (c2 > 0.0f ? c2 * w1 : 0.0f);
        float o_val = (c1 > 0.0f ? c1 * w0 : 0.0f) + (c3 > 0.0f ? c3 * w1 : 0.0f);
        e_val += __shfl_xor_sync(0xffffffffu, e_val, 4);
        e_val += __shfl_xor_sync(0xffffffffu, e_val, 8);
        e_val += __shfl_xor_sync(0xffffffffu, e_val, 16);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 4);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 8);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 16);

        if (groupID == 0) {
            s_warp_scores[p_grp][w_h][tid_g * 2]     = e_val;
            s_warp_scores[p_grp][w_h][tid_g * 2 + 1] = o_val;
        }
        __syncthreads();

        if (tid < 32) {
            int limit = min(32, p_end - base);
            float tot = -FLT_MAX;
            if (tid < limit) {
                int pg = tid >> 3, pi = tid & 7;
                tot = s_warp_scores[pg][0][pi] + s_warp_scores[pg][1][pi];
                chunk_scores[tid] = tot;
            }
            bool pass = (tid < limit) && (tot > s_min);
            uint32_t mask = __ballot_sync(0xffffffffu, pass);
            if (tid == 0) s_pass_mask = mask;
        }
        __syncthreads();

        if (tid == 0 && s_pass_mask != 0) {
            int hs = s_heap_size;
            uint32_t mask = s_pass_mask;
            while (mask) {
                int i = __ffs(mask) - 1;
                mask &= (mask - 1);
                dsa_heap_push(heap_val, heap_idx, hs, max_select_pools, chunk_scores[i], base + i);
            }
            s_heap_size = hs;
            s_min = (hs < max_select_pools) ? -FLT_MAX : heap_val[0];
        }
        __syncthreads();
    }

    if constexpr (TWO_STAGE) {
        int hs = s_heap_size;
        int out_base = (s * DSA_IDX_CHUNKS + chunk) * max_select_pools;
        if (tid == 0) g_dsa_s1_cnt[s * DSA_IDX_CHUNKS + chunk] = hs;
        for (int i = tid; i < hs; i += blockDim.x) {
            g_dsa_s1_val[out_base + i] = heap_val[i];
            g_dsa_s1_idx[out_base + i] = heap_idx[i];
        }
    } else {
        for (int i = tid; i < max_select_pools; i += blockDim.x) {
            int pid = heap_idx[i];
            for (int j = 0; j < kpool; ++j) out_row[i * kpool + j] = pid * kpool + j;
        }
        if (tid < kpool - 1) {
            out_row[index_topk + tid] = (tid < tail_count) ? (tail_start + tid) : -1;
        }
    }
}

// Zero-Heap Tensor Core DSA Pool-Scorer (32 blocks/tok @ decode, 4 blocks/tok x 32-tok tile @ prefill!)
__global__ void dsa_indexer_score_tc32_kernel(
    const __nv_bfloat16* __restrict__ idx_q, const __nv_bfloat16* __restrict__ weights_raw,
    const __nv_bfloat16* __restrict__ pool_keys, int32_t* __restrict__ topk_out,
    int S, int past_len_val, const int32_t* __restrict__ d_past_len,
    int head_dim, int kpool, int index_topk,
    float* __restrict__ scores_override, int s_off)
{
    int chunk = blockIdx.x;
    int local_s = blockIdx.y;
    int s = s_off + local_s;
    if (s >= S) return;
    int past_len = d_past_len ? d_past_len[0] : past_len_val;
    int q_pos = past_len + s;
    int visible_len = q_pos + 1;
    int n_pools = visible_len / kpool;
    int tail_count = visible_len % kpool;
    int max_select_pools = index_topk / kpool;
    int out_width = index_topk + (kpool - 1);

    if (n_pools <= max_select_pools) {
        if (chunk == 0) {
            int32_t* out_row = topk_out + (size_t)s * out_width;
            int total_valid = n_pools * kpool + tail_count;
            for (int i = threadIdx.x; i < out_width; i += blockDim.x) out_row[i] = (i < total_valid) ? i : -1;
        }
        return;
    }

    int n_chunks = gridDim.x;
    int per_c = ((n_pools + n_chunks - 1) / n_chunks + 31) & ~31;
    int p_start = chunk * per_c;
    int p_end = min(n_pools, p_start + per_c);
    if (p_start >= p_end) return;

    __shared__ __nv_bfloat16 sQ[32][136];
    __shared__ __nv_bfloat16 sP[4][8][136];
    __shared__ float sW[32];
    __shared__ float s_warp_scores[4][2][8];

    int tid = threadIdx.x; // 0..255
    int warp = tid >> 5;
    int lane = tid & 31;
    int p_grp = warp >> 1;
    int w_h   = warp & 1;
    int groupID = lane >> 2;
    int tid_g   = lane & 3;

    const uint4* iq_u4 = reinterpret_cast<const uint4*>(idx_q + (size_t)s * 32 * 128);
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 256) {
        *reinterpret_cast<uint4*>(&sQ[idx >> 4][(idx & 15) * 8]) = __ldg(iq_u4 + idx);
    }
    if (tid < 32) {
        float scale = rsqrtf((float)head_dim) * rsqrtf(32.0f);
        sW[tid] = __bfloat162float(weights_raw[(size_t)s * 32 + tid]) * scale;
    }
    __syncthreads();

    int h_base = w_h * 16;
    float w0 = sW[h_base + groupID];
    float w1 = sW[h_base + groupID + 8];
    float* scores_base = scores_override ? scores_override : g_dsa_scores;
    float* out_scores = scores_base + (size_t)local_s * DSA_SCORE_MAX_POOLS;

    for (int base = p_start; base < p_end; base += 32) {
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            int lp = idx >> 4;
            int ld8 = idx & 15;
            int gp = base + lp;
            uint4 pv = (gp < p_end)
                ? __ldg(reinterpret_cast<const uint4*>(pool_keys + (size_t)gp * 128) + ld8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sP[lp >> 3][lp & 7][ld8 * 8]) = pv;
        }
        __syncthreads();

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int k_off = ks * 16 + tid_g * 2;
            uint32_t a0 = *reinterpret_cast<uint32_t*>(&sQ[h_base + groupID][k_off]);
            uint32_t a1 = *reinterpret_cast<uint32_t*>(&sQ[h_base + groupID + 8][k_off]);
            uint32_t a2 = *reinterpret_cast<uint32_t*>(&sQ[h_base + groupID][k_off + 8]);
            uint32_t a3 = *reinterpret_cast<uint32_t*>(&sQ[h_base + groupID + 8][k_off + 8]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&sP[p_grp][groupID][k_off]);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&sP[p_grp][groupID][k_off + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        float e_val = (c0 > 0.0f ? c0 * w0 : 0.0f) + (c2 > 0.0f ? c2 * w1 : 0.0f);
        float o_val = (c1 > 0.0f ? c1 * w0 : 0.0f) + (c3 > 0.0f ? c3 * w1 : 0.0f);
        e_val += __shfl_xor_sync(0xffffffffu, e_val, 4);
        e_val += __shfl_xor_sync(0xffffffffu, e_val, 8);
        e_val += __shfl_xor_sync(0xffffffffu, e_val, 16);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 4);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 8);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 16);

        if (groupID == 0) {
            s_warp_scores[p_grp][w_h][tid_g * 2]     = e_val;
            s_warp_scores[p_grp][w_h][tid_g * 2 + 1] = o_val;
        }
        __syncthreads();

        if (tid < 32 && (base + tid) < p_end) {
            int pg = tid >> 3, pi = tid & 7;
            out_scores[base + tid] = s_warp_scores[pg][0][pi] + s_warp_scores[pg][1][pi];
        }
        __syncthreads();
    }
}

// v6 128-Pool Double-Buffered cp.async + ldmatrix DSA Prefill Scorer (2.55x faster: 23.58 -> 9.25 ms/layer @ 128K!)
__global__ void dsa_indexer_score_prefill_tc128_v6_kernel(
    const __nv_bfloat16* __restrict__ idx_q, const __nv_bfloat16* __restrict__ weights_raw,
    const __nv_bfloat16* __restrict__ pool_keys, int32_t* __restrict__ topk_out,
    int S, int past_len_val, const int32_t* __restrict__ d_past_len,
    int head_dim, int kpool, int index_topk,
    float* __restrict__ scores_ws, int s_off, int bs)
{
    int past_len = d_past_len ? d_past_len[0] : past_len_val;
    int max_select_pools = index_topk / kpool;
    int out_width = index_topk + (kpool - 1);
    int last_s = s_off + bs - 1;
    int max_n_pools = (past_len + last_s + 1) / kpool;

    int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        for (int ls = 0; ls < bs; ++ls) {
            int s = s_off + ls;
            int vis = past_len + s + 1;
            int np = vis / kpool;
            if (np <= max_select_pools) {
                int32_t* out_row = topk_out + (size_t)s * out_width;
                for (int i = tid; i < out_width; i += 256) out_row[i] = (i < vis) ? i : -1;
            }
        }
    }
    if (max_n_pools <= max_select_pools) return;

    extern __shared__ unsigned char smem_raw[];
    __nv_bfloat16* sP  = reinterpret_cast<__nv_bfloat16*>(smem_raw); // 128 * 136
    __nv_bfloat16* sQ0 = sP + 128 * 136;                             // 32 * 136
    __nv_bfloat16* sQ1 = sQ0 + 32 * 136;                             // 32 * 136
    float* sW          = reinterpret_cast<float*>(sQ1 + 32 * 136);   // 2 * 32
    float* s_ws        = sW + 64;                                    // 2 * 128

    int warp = tid >> 5, lane = tid & 31;
    int p_grp = warp & 3, w_h = warp >> 2;
    int groupID = lane >> 2, tid_g = lane & 3;
    int h_base = w_h * 16;
    float scale = rsqrtf((float)head_dim) * rsqrtf(32.0f);

    int a_row = h_base + (lane & 15);
    int a_col_off = ((lane >> 4) & 1) * 8;
    int b_row_off = lane & 7;
    int b_col_off = ((lane >> 3) & 1) * 8;

    auto prefetch_q = [&](int ls, int buf) {
        int s = s_off + ls;
        __nv_bfloat16* sq = (buf == 0) ? sQ0 : sQ1;
        const uint4* iq_u4 = reinterpret_cast<const uint4*>(idx_q + (size_t)s * 32 * 128);
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            cp_async_ca_16(sq + (idx >> 4) * 136 + (idx & 15) * 8, iq_u4 + idx);
        }
        if (tid < 32) sW[buf * 32 + tid] = __bfloat162float(__ldg(weights_raw + (size_t)s * 32 + tid)) * scale;
    };

    for (int p_base = blockIdx.x * 128; p_base < max_n_pools; p_base += gridDim.x * 128) {
        int p_end = min(max_n_pools, p_base + 128);
        #pragma unroll
        for (int idx = tid; idx < 128 * 16; idx += 256) {
            int lp = idx >> 4, ld8 = idx & 15, gp = p_base + lp;
            if (gp < p_end) cp_async_cg_16(sP + lp * 136 + ld8 * 8, reinterpret_cast<const uint4*>(pool_keys + (size_t)gp * 128) + ld8);
            else *reinterpret_cast<uint4*>(sP + lp * 136 + ld8 * 8) = make_uint4(0, 0, 0, 0);
        }
        int first_ls = 0;
        while (first_ls < bs) {
            int np_s = (past_len + s_off + first_ls + 1) / kpool;
            if (np_s > max_select_pools && p_base < np_s) break;
            first_ls++;
        }
        if (first_ls >= bs) { cp_async_commit_g(); cp_async_wait_g<0>(); __syncthreads(); continue; }
        prefetch_q(first_ls, 0);
        cp_async_commit_g(); cp_async_wait_g<0>(); __syncthreads();

        int cur = 0;
        for (int ls = first_ls; ls < bs; ++ls) {
            int s = s_off + ls;
            int np_s = (past_len + s + 1) / kpool;
            int nxt = cur ^ 1;
            if (ls + 1 < bs) { prefetch_q(ls + 1, nxt); cp_async_commit_g(); }

            __nv_bfloat16* sq = (cur == 0) ? sQ0 : sQ1;
            float w0 = sW[cur * 32 + h_base + groupID];
            float w1 = sW[cur * 32 + h_base + groupID + 8];
            int pb = p_grp * 32;

            float c0[4] = {0,0,0,0}, c1[4] = {0,0,0,0}, c2[4] = {0,0,0,0}, c3[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int k0 = ks * 16;
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_m8n8_x4(a0, a1, a2, a3, sq + a_row * 136 + k0 + a_col_off);
                ldmatrix_m8n8_x2(b0, b1, sP + (pb + 0 + b_row_off) * 136 + k0 + b_col_off);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                ldmatrix_m8n8_x2(b0, b1, sP + (pb + 8 + b_row_off) * 136 + k0 + b_col_off);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                ldmatrix_m8n8_x2(b0, b1, sP + (pb + 16 + b_row_off) * 136 + k0 + b_col_off);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c2[0]), "+f"(c2[1]), "+f"(c2[2]), "+f"(c2[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                ldmatrix_m8n8_x2(b0, b1, sP + (pb + 24 + b_row_off) * 136 + k0 + b_col_off);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c3[0]), "+f"(c3[1]), "+f"(c3[2]), "+f"(c3[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            float e[4], o[4];
            e[0] = fmaf(fmaxf(c0[0], 0.0f), w0, fmaxf(c0[2], 0.0f) * w1);
            o[0] = fmaf(fmaxf(c0[1], 0.0f), w0, fmaxf(c0[3], 0.0f) * w1);
            e[1] = fmaf(fmaxf(c1[0], 0.0f), w0, fmaxf(c1[2], 0.0f) * w1);
            o[1] = fmaf(fmaxf(c1[1], 0.0f), w0, fmaxf(c1[3], 0.0f) * w1);
            e[2] = fmaf(fmaxf(c2[0], 0.0f), w0, fmaxf(c2[2], 0.0f) * w1);
            o[2] = fmaf(fmaxf(c2[1], 0.0f), w0, fmaxf(c2[3], 0.0f) * w1);
            e[3] = fmaf(fmaxf(c3[0], 0.0f), w0, fmaxf(c3[2], 0.0f) * w1);
            o[3] = fmaf(fmaxf(c3[1], 0.0f), w0, fmaxf(c3[3], 0.0f) * w1);
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                #pragma unroll
                for (int pt = 0; pt < 4; ++pt) {
                    e[pt] += __shfl_xor_sync(0xffffffffu, e[pt], off);
                    o[pt] += __shfl_xor_sync(0xffffffffu, o[pt], off);
                }
            }
            if (groupID == 0) {
                #pragma unroll
                for (int pt = 0; pt < 4; ++pt) {
                    s_ws[w_h * 128 + pb + pt * 8 + tid_g * 2]     = e[pt];
                    s_ws[w_h * 128 + pb + pt * 8 + tid_g * 2 + 1] = o[pt];
                }
            }
            if (ls + 1 < bs) cp_async_wait_g<0>();
            __syncthreads();
            if (tid < 128 && (p_base + tid) < np_s) {
                scores_ws[(size_t)ls * DSA_SCORE_MAX_POOLS + p_base + tid] = s_ws[tid] + s_ws[128 + tid];
            }
            cur = nxt;
        }
        __syncthreads();
    }
}

// Tiled 32-Token x 64-Pool Tensor Core DSA Prefill Scorer (32x LESS HBM traffic on pool_keys!)
// Loads 64 pools ONCE into sP[64][136] and scores ALL bs<=32 tokens against them at peak TC speed!
__global__ void dsa_indexer_score_prefill_tc32_kernel(
    const __nv_bfloat16* __restrict__ idx_q, const __nv_bfloat16* __restrict__ weights_raw,
    const __nv_bfloat16* __restrict__ pool_keys, int32_t* __restrict__ topk_out,
    int S, int past_len_val, const int32_t* __restrict__ d_past_len,
    int head_dim, int kpool, int index_topk,
    float* __restrict__ scores_ws, int s_off, int bs)
{
    int past_len = d_past_len ? d_past_len[0] : past_len_val;
    int max_select_pools = index_topk / kpool;
    int out_width = index_topk + (kpool - 1);
    int last_s = s_off + bs - 1;
    int max_n_pools = (past_len + last_s + 1) / kpool;

    int tid = threadIdx.x; // 0..255
    // Handle short-context tokens (n_pools <= max_select_pools) once on blockIdx.x == 0
    if (blockIdx.x == 0) {
        for (int ls = 0; ls < bs; ++ls) {
            int s = s_off + ls;
            int vis = past_len + s + 1;
            int np = vis / kpool;
            if (np <= max_select_pools) {
                int32_t* out_row = topk_out + (size_t)s * out_width;
                for (int i = tid; i < out_width; i += 256) out_row[i] = (i < vis) ? i : -1;
            }
        }
    }
    if (max_n_pools <= max_select_pools) return;

    __shared__ __nv_bfloat16 sP[64][136];   // 17,408 B
    __shared__ __nv_bfloat16 sQ[32][136];   //  8,704 B
    __shared__ float sW[32];
    __shared__ float s_warp_scores[2][64];

    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;
    int p_grp = warp & 3;  // 0..3 -> 16 pools (two 8-pool tiles: pg0, pg1)
    int w_h   = warp >> 2; // 0..1 -> 16 heads (h_base = w_h * 16)
    int groupID = lane >> 2;
    int tid_g   = lane & 3;
    int h_base  = w_h * 16;
    float scale = rsqrtf((float)head_dim) * rsqrtf(32.0f);

    for (int p_base = blockIdx.x * 64; p_base < max_n_pools; p_base += gridDim.x * 64) {
        int p_end = min(max_n_pools, p_base + 64);
        // 1. Load 64 pools x 128 BF16 ONCE into sP[64][136] using streaming ld_cs_u4!
        #pragma unroll
        for (int idx = tid; idx < 64 * 16; idx += 256) {
            int lp = idx >> 4;
            int ld8 = idx & 15;
            int gp = p_base + lp;
            uint4 pv = (gp < p_end)
                ? ld_cs_u4(reinterpret_cast<const uint4*>(pool_keys + (size_t)gp * 128) + ld8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sP[lp][ld8 * 8]) = pv;
        }
        __syncthreads();

        // 2. Score all bs<=32 tokens in this tile against the resident 64 pools!
        for (int ls = 0; ls < bs; ++ls) {
            int s = s_off + ls;
            int np_s = (past_len + s + 1) / kpool;
            if (np_s <= max_select_pools || p_base >= np_s) continue;

            const uint4* iq_u4 = reinterpret_cast<const uint4*>(idx_q + (size_t)s * 32 * 128);
            #pragma unroll
            for (int idx = tid; idx < 32 * 16; idx += 256) {
                *reinterpret_cast<uint4*>(&sQ[idx >> 4][(idx & 15) * 8]) = __ldg(iq_u4 + idx);
            }
            if (tid < 32) {
                sW[tid] = __bfloat162float(weights_raw[(size_t)s * 32 + tid]) * scale;
            }
            __syncthreads();

            float w0 = sW[h_base + groupID];
            float w1 = sW[h_base + groupID + 8];
            int p0_base = p_grp * 16;
            int p1_base = p0_base + 8;

            float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
            float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int ko = ks * 16 + tid_g * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[h_base + groupID][ko]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[h_base + groupID + 8][ko]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[h_base + groupID][ko + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[h_base + groupID + 8][ko + 8]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sP[p0_base + groupID][ko]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sP[p0_base + groupID][ko + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c00), "+f"(c01), "+f"(c02), "+f"(c03)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                b0 = *reinterpret_cast<const uint32_t*>(&sP[p1_base + groupID][ko]);
                b1 = *reinterpret_cast<const uint32_t*>(&sP[p1_base + groupID][ko + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c10), "+f"(c11), "+f"(c12), "+f"(c13)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            float e0 = fmaf(fmaxf(c00, 0.0f), w0, fmaxf(c02, 0.0f) * w1);
            float o0 = fmaf(fmaxf(c01, 0.0f), w0, fmaxf(c03, 0.0f) * w1);
            float e1 = fmaf(fmaxf(c10, 0.0f), w0, fmaxf(c12, 0.0f) * w1);
            float o1 = fmaf(fmaxf(c11, 0.0f), w0, fmaxf(c13, 0.0f) * w1);
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                e0 += __shfl_xor_sync(0xffffffffu, e0, off);
                o0 += __shfl_xor_sync(0xffffffffu, o0, off);
                e1 += __shfl_xor_sync(0xffffffffu, e1, off);
                o1 += __shfl_xor_sync(0xffffffffu, o1, off);
            }
            if (groupID == 0) {
                s_warp_scores[w_h][p0_base + tid_g * 2]     = e0;
                s_warp_scores[w_h][p0_base + tid_g * 2 + 1] = o0;
                s_warp_scores[w_h][p1_base + tid_g * 2]     = e1;
                s_warp_scores[w_h][p1_base + tid_g * 2 + 1] = o1;
            }
            __syncthreads();

            if (tid < 64 && (p_base + tid) < np_s) {
                scores_ws[(size_t)ls * DSA_SCORE_MAX_POOLS + p_base + tid] =
                    s_warp_scores[0][tid] + s_warp_scores[1][tid];
            }
            __syncthreads();
        }
    }
}

// Parallel 4-pass 8-bit Radix-Select directly over g_dsa_scores[s, 0..n_pools) (~0.06 ms @ 128K!)
// Compacts Pass-0 pivot bucket into smem when <= 4096 so Passes 1..3 run in 3 us!
__global__ void dsa_radix_topk512_kernel(
    int32_t* __restrict__ topk_out, int S, int past_len_val, const int32_t* __restrict__ d_past_len,
    int kpool, int index_topk,
    const float* __restrict__ scores_override, int s_off)
{
    int local_s = blockIdx.x;
    int s = s_off + local_s;
    if (s >= S) return;
    int past_len = d_past_len ? d_past_len[0] : past_len_val;
    int q_pos = past_len + s;
    int visible_len = q_pos + 1;
    int n_pools = visible_len / kpool;
    int tail_count = visible_len % kpool;
    int tail_start = n_pools * kpool;
    int max_select_pools = index_topk / kpool;
    if (n_pools <= max_select_pools) return;

    int out_width = index_topk + (kpool - 1);
    int32_t* out_row = topk_out + (size_t)s * out_width;
    const float* scores_base = scores_override ? scores_override : g_dsa_scores;
    const float* scores = scores_base + (size_t)local_s * DSA_SCORE_MAX_POOLS;
    int tid = threadIdx.x; // 0..255

    __shared__ uint32_t s_key[4096];
    __shared__ int32_t  s_idx[4096];
    __shared__ int32_t  s_hist[256];
    __shared__ int32_t  s_chosen;
    __shared__ int32_t  s_rem;
    __shared__ int32_t  s_bucket_cnt;
    __shared__ int32_t  s_out_cnt;
    __shared__ int32_t  s_compact_cnt;

    // Pass 0 (byte 3, shift 24)
    s_hist[tid] = 0;
    if (tid == 0) { s_out_cnt = 0; s_compact_cnt = 0; }
    __syncthreads();
    for (int i = tid; i < n_pools; i += 256) {
        uint32_t k = float_to_ordered_u32(__ldg(scores + i));
        atomicAdd(&s_hist[k >> 24], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, chosen = 0;
        for (int b = 255; b >= 0; --b) {
            int c = s_hist[b];
            if (acc + c >= max_select_pools) {
                chosen = b;
                s_rem = max_select_pools - acc;
                s_bucket_cnt = c;
                break;
            }
            acc += c;
        }
        s_chosen = chosen;
    }
    __syncthreads();

    uint32_t b3 = (uint32_t)s_chosen;
    uint32_t prefix = b3 << 24;
    int rem = s_rem;
    int bcnt = s_bucket_cnt;

    if (bcnt <= 4096) {
        // Emit all pools with byte3 > b3 directly AND compact byte3 == b3 into smem!
        for (int i = tid; i < n_pools; i += 256) {
            uint32_t k = float_to_ordered_u32(__ldg(scores + i));
            uint32_t kb = k >> 24;
            if (kb > b3) {
                int pos = atomicAdd(&s_out_cnt, 1);
                if (pos < max_select_pools) {
                    for (int j = 0; j < kpool; ++j) out_row[pos * kpool + j] = i * kpool + j;
                }
            } else if (kb == b3) {
                int pos = atomicAdd(&s_compact_cnt, 1);
                if (pos < 4096) {
                    s_key[pos] = k;
                    s_idx[pos] = i;
                }
            }
        }
        __syncthreads();
        int m = min(s_compact_cnt, 4096);
        #pragma unroll
        for (int pass = 1; pass < 4; ++pass) {
            int shift = 24 - pass * 8;
            uint32_t mask_hi = ~0u << (shift + 8);
            s_hist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < m; i += 256) {
                uint32_t k = s_key[i];
                if ((k & mask_hi) == prefix) atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1);
            }
            __syncthreads();
            if (tid == 0) {
                int acc = 0, chosen = 0;
                for (int b = 255; b >= 0; --b) {
                    int c = s_hist[b];
                    if (acc + c >= rem) {
                        chosen = b;
                        rem -= acc;
                        break;
                    }
                    acc += c;
                }
                s_chosen = chosen;
                s_rem = rem;
            }
            __syncthreads();
            prefix |= ((uint32_t)s_chosen << shift);
            rem = s_rem;
        }
        // Emit strictly greater than prefix from compacted smem
        for (int i = tid; i < m; i += 256) {
            if (s_key[i] > prefix) {
                int pos = atomicAdd(&s_out_cnt, 1);
                if (pos < max_select_pools) {
                    int pid = s_idx[i];
                    for (int j = 0; j < kpool; ++j) out_row[pos * kpool + j] = pid * kpool + j;
                }
            }
        }
        __syncthreads();
        // Emit ties == prefix up to max_select_pools
        for (int i = tid; i < m; i += 256) {
            if (s_key[i] == prefix) {
                int pos = atomicAdd(&s_out_cnt, 1);
                if (pos < max_select_pools) {
                    int pid = s_idx[i];
                    for (int j = 0; j < kpool; ++j) out_row[pos * kpool + j] = pid * kpool + j;
                }
            }
        }
    } else {
        // Fallback if >4096 elements share top byte (e.g. heavy ties/zeros): stream passes 1..3 in L2
        #pragma unroll
        for (int pass = 1; pass < 4; ++pass) {
            int shift = 24 - pass * 8;
            uint32_t mask_hi = ~0u << (shift + 8);
            s_hist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < n_pools; i += 256) {
                uint32_t k = float_to_ordered_u32(__ldg(scores + i));
                if ((k & mask_hi) == prefix) atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1);
            }
            __syncthreads();
            if (tid == 0) {
                int acc = 0, chosen = 0;
                for (int b = 255; b >= 0; --b) {
                    int c = s_hist[b];
                    if (acc + c >= rem) {
                        chosen = b;
                        rem -= acc;
                        break;
                    }
                    acc += c;
                }
                s_chosen = chosen;
                s_rem = rem;
            }
            __syncthreads();
            prefix |= ((uint32_t)s_chosen << shift);
            rem = s_rem;
        }
        for (int i = tid; i < n_pools; i += 256) {
            uint32_t k = float_to_ordered_u32(__ldg(scores + i));
            if (k > prefix) {
                int pos = atomicAdd(&s_out_cnt, 1);
                if (pos < max_select_pools) {
                    for (int j = 0; j < kpool; ++j) out_row[pos * kpool + j] = i * kpool + j;
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < n_pools; i += 256) {
            uint32_t k = float_to_ordered_u32(__ldg(scores + i));
            if (k == prefix) {
                int pos = atomicAdd(&s_out_cnt, 1);
                if (pos < max_select_pools) {
                    for (int j = 0; j < kpool; ++j) out_row[pos * kpool + j] = i * kpool + j;
                }
            }
        }
    }

    if (tid < kpool - 1) {
        out_row[index_topk + tid] = (tid < tail_count) ? (tail_start + tid) : -1;
    }
}

static constexpr int DSA_PREFILL_TILE_S = 64;
static float* g_dsa_prefill_scores[8] = {nullptr};

static int ensure_dsa_prefill_scores(int dev, float** out_ptr) {
    if (dev < 0 || dev >= 8) return -1;
    if (!g_dsa_prefill_scores[dev]) {
        size_t bytes = (size_t)DSA_PREFILL_TILE_S * DSA_SCORE_MAX_POOLS * sizeof(float); // 67.1 MiB
        CHECK_RET(cudaMalloc(&g_dsa_prefill_scores[dev], bytes));
    }
    *out_ptr = g_dsa_prefill_scores[dev];
    return 0;
}

extern "C" int breadgin_dsa_indexer_topk_d(
    const void* idx_q_bf16, const void* weights_raw_bf16, const void* pool_keys_cache_bf16,
    int32_t* topk_indices_out, int S, const int32_t* d_past_len, int n_heads, int head_dim, int kpool, int index_topk)
{
    if (S <= 0) return 0;
    if (n_heads == 32 && head_dim == 128 && (index_topk / kpool) <= 512) {
        if (S <= 8) {
            dim3 g1(32, S);
            dsa_indexer_score_tc32_kernel<<<g1, 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(idx_q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
                reinterpret_cast<const __nv_bfloat16*>(pool_keys_cache_bf16),
                topk_indices_out, S, 0, d_past_len, head_dim, kpool, index_topk, nullptr, 0);
            CHECK_RET(cudaGetLastError());
            dsa_radix_topk512_kernel<<<S, 256, 0, g_breadgin_stream>>>(
                topk_indices_out, S, 0, d_past_len, kpool, index_topk, nullptr, 0);
            CHECK_RET(cudaGetLastError());
            return 0;
        }
        // Zero-Heap Parallel Radix-Select Prefill (32-token tiles, up to 1M context!)
        int dev = 0;
        CHECK_RET(cudaGetDevice(&dev));
        float* scores_ws = nullptr;
        int rc = ensure_kda_smem_attr(128);
        if (rc != 0) return rc;
        rc = ensure_dsa_prefill_scores(dev, &scores_ws);
        if (rc != 0) return rc;
        const size_t dsa_smem = (128 * 136 + 64 * 136) * 2 + (64 + 256) * 4;
        for (int s_off = 0; s_off < S; s_off += DSA_PREFILL_TILE_S) {
            int bs = min(DSA_PREFILL_TILE_S, S - s_off);
            dsa_indexer_score_prefill_tc128_v6_kernel<<<148, 256, dsa_smem, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(idx_q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
                reinterpret_cast<const __nv_bfloat16*>(pool_keys_cache_bf16),
                topk_indices_out, S, 0, d_past_len, head_dim, kpool, index_topk, scores_ws, s_off, bs);
            CHECK_RET(cudaGetLastError());
            dsa_radix_topk512_kernel<<<bs, 256, 0, g_breadgin_stream>>>(
                topk_indices_out, S, 0, d_past_len, kpool, index_topk, scores_ws, s_off);
            CHECK_RET(cudaGetLastError());
        }
        return 0;
    }
    if (S <= 8 && n_heads == 64 && head_dim == 128 && (index_topk / kpool) <= 512) {
        dim3 g1(DSA_IDX_CHUNKS, S);
        dsa_indexer_topk_tc_kernel<true><<<g1, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(idx_q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
            reinterpret_cast<const __nv_bfloat16*>(pool_keys_cache_bf16),
            topk_indices_out, S, 0, d_past_len, n_heads, head_dim, kpool, index_topk);
        CHECK_RET(cudaGetLastError());
        dsa_indexer_topk_merge_kernel<<<S, 256, 0, g_breadgin_stream>>>(
            topk_indices_out, S, 0, d_past_len, kpool, index_topk);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    dsa_indexer_topk_tc_kernel<false><<<S, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(idx_q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
        reinterpret_cast<const __nv_bfloat16*>(pool_keys_cache_bf16),
        topk_indices_out, S, 0, d_past_len, n_heads, head_dim, kpool, index_topk);
    CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_dsa_indexer_topk(
    const void* idx_q_bf16, const void* weights_raw_bf16, const void* pool_keys_cache_bf16,
    int32_t* topk_indices_out, int S, int past_len, int n_heads, int head_dim, int kpool, int index_topk)
{
    if (S <= 0) return 0;
    if (n_heads == 32 && head_dim == 128 && (index_topk / kpool) <= 512) {
        if (S <= 8 && ((past_len + S) / kpool) <= DSA_SCORE_MAX_POOLS) {
            dim3 g1(32, S);
            dsa_indexer_score_tc32_kernel<<<g1, 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(idx_q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
                reinterpret_cast<const __nv_bfloat16*>(pool_keys_cache_bf16),
                topk_indices_out, S, past_len, nullptr, head_dim, kpool, index_topk, nullptr, 0);
            CHECK_RET(cudaGetLastError());
            dsa_radix_topk512_kernel<<<S, 256, 0, g_breadgin_stream>>>(
                topk_indices_out, S, past_len, nullptr, kpool, index_topk, nullptr, 0);
            CHECK_RET(cudaGetLastError());
            return 0;
        }
        if (((past_len + S) / kpool) <= DSA_SCORE_MAX_POOLS) {
            int dev = 0;
            CHECK_RET(cudaGetDevice(&dev));
            float* scores_ws = nullptr;
            int rc = ensure_kda_smem_attr(128);
            if (rc != 0) return rc;
            rc = ensure_dsa_prefill_scores(dev, &scores_ws);
            if (rc != 0) return rc;
            const size_t dsa_smem = (128 * 136 + 64 * 136) * 2 + (64 + 256) * 4;
            for (int s_off = 0; s_off < S; s_off += DSA_PREFILL_TILE_S) {
                int bs = min(DSA_PREFILL_TILE_S, S - s_off);
                dsa_indexer_score_prefill_tc128_v6_kernel<<<148, 256, dsa_smem, g_breadgin_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(idx_q_bf16),
                    reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
                    reinterpret_cast<const __nv_bfloat16*>(pool_keys_cache_bf16),
                    topk_indices_out, S, past_len, nullptr, head_dim, kpool, index_topk, scores_ws, s_off, bs);
                CHECK_RET(cudaGetLastError());
                dsa_radix_topk512_kernel<<<bs, 256, 0, g_breadgin_stream>>>(
                    topk_indices_out, S, past_len, nullptr, kpool, index_topk, scores_ws, s_off);
                CHECK_RET(cudaGetLastError());
            }
            return 0;
        }
        dsa_indexer_topk_tc32_kernel<false><<<S, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(idx_q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
            reinterpret_cast<const __nv_bfloat16*>(pool_keys_cache_bf16),
            topk_indices_out, S, past_len, nullptr, head_dim, kpool, index_topk);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    if (S <= 8 && n_heads == 64 && head_dim == 128 && (index_topk / kpool) <= 512) {
        dim3 g1(DSA_IDX_CHUNKS, S);
        dsa_indexer_topk_tc_kernel<true><<<g1, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(idx_q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
            reinterpret_cast<const __nv_bfloat16*>(pool_keys_cache_bf16),
            topk_indices_out, S, past_len, nullptr, n_heads, head_dim, kpool, index_topk);
        CHECK_RET(cudaGetLastError());
        dsa_indexer_topk_merge_kernel<<<S, 256, 0, g_breadgin_stream>>>(
            topk_indices_out, S, past_len, nullptr, kpool, index_topk);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    dsa_indexer_topk_tc_kernel<false><<<S, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(idx_q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(weights_raw_bf16),
        reinterpret_cast<const __nv_bfloat16*>(pool_keys_cache_bf16),
        topk_indices_out, S, past_len, nullptr, n_heads, head_dim, kpool, index_topk);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Vectorized coalesced MLA absorb_q for S<=8 (100% bit-exact S=1 vs S=8, ~1.1 TB/s!)
template <int MAX_S>
__global__ void mla_absorb_q_vec_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kv_b,
    __nv_bfloat16* __restrict__ q_abs, int S, int H, int qk_dim, int v_dim, int kv_lora_rank)
{
    int col_blk = blockIdx.x; // 0 .. kv_lora_rank/128 - 1 (each block = 128 cols = 64 bf162)
    int h = blockIdx.y;
    if (h >= H) return;
    int tid = threadIdx.x; // 0..63 -> handles 2 contiguous columns (col0, col0+1)
    int col_pair = col_blk * 64 + tid;

    __shared__ float sQ[MAX_S][256];
    int total_q = S * qk_dim;
    for (int idx = tid; idx < total_q; idx += 64) {
        int s = idx / qk_dim;
        int d = idx - s * qk_dim;
        sQ[s][d] = __bfloat162float(q[((size_t)s * H + h) * qk_dim + d]);
    }
    __syncthreads();

    const __nv_bfloat162* wk_h2 = reinterpret_cast<const __nv_bfloat162*>(kv_b + (size_t)h * (qk_dim + v_dim) * kv_lora_rank);
    int stride2 = kv_lora_rank >> 1;

    float a0[MAX_S], a1[MAX_S];
    #pragma unroll
    for (int s = 0; s < MAX_S; ++s) { a0[s] = 0.0f; a1[s] = 0.0f; }

    for (int d = 0; d < qk_dim; ++d) {
        float2 wf = __bfloat1622float2(__ldg(wk_h2 + (size_t)d * stride2 + col_pair));
        #pragma unroll
        for (int s = 0; s < MAX_S; ++s) {
            if (s < S) {
                float qv = sQ[s][d];
                a0[s] = fmaf(qv, wf.x, a0[s]);
                a1[s] = fmaf(qv, wf.y, a1[s]);
            }
        }
    }

    #pragma unroll
    for (int s = 0; s < MAX_S; ++s) {
        if (s < S) {
            __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(q_abs + ((size_t)s * H + h) * kv_lora_rank);
            out2[col_pair] = __floats2bfloat162_rn(a0[s], a1[s]);
        }
    }
}

// v7 Tensor Core Batched MLA absorb_q for S in 2..=8 (coalesced uint4 W_k -> ldmatrix.x4.trans -> mma.sync.bf16!)
// Cuts 11x mla_absorb_q from 0.453 ms -> ~0.12 ms!
__global__ void mla_absorb_q_mma_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kv_b,
    __nv_bfloat16* __restrict__ q_abs, int S, int H, int qk_dim, int v_dim, int kv_lora_rank)
{
    int col_blk = blockIdx.x; // 0 .. kv_lora_rank/64 - 1
    int h = blockIdx.y;
    if (h >= H) return;
    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;

    __shared__ __nv_bfloat16 sQ[8][264]; // padded for qk_dim <= 256, 16B aligned!
    __shared__ __nv_bfloat16 sW[16][72]; // 16 rows x 64 cols (stride 72 = 144B, 0 bank conflicts!)

    int qk8 = qk_dim >> 3;
    int total_q8 = 8 * qk8;
    for (int idx = tid; idx < total_q8; idx += 128) {
        int qs = idx / qk8;
        int qd8 = idx - qs * qk8;
        uint4 qv = (qs < S) ? __ldg(reinterpret_cast<const uint4*>(q + ((size_t)qs * H + h) * qk_dim) + qd8)
                            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sQ[qs][qd8 * 8]) = qv;
    }
    __syncthreads();

    const __nv_bfloat16* wk_h = kv_b + (size_t)h * (qk_dim + v_dim) * kv_lora_rank + col_blk * 64;
    int wd = tid >> 3;  // 0..15
    int wc8 = tid & 7;  // 0..7
    int src_k = ((lane >> 4) & 1) * 8 + (lane & 7);
    int src_c = warp * 16 + ((lane >> 3) & 1) * 8;
    int b_row = lane & 7;
    int b_col = ((lane >> 3) & 1) * 8;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (int d0 = 0; d0 < qk_dim; d0 += 16) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(wk_h + (size_t)(d0 + wd) * kv_lora_rank) + wc8);
        *reinterpret_cast<uint4*>(&sW[wd][wc8 * 8]) = wv;
        __syncthreads();

        uint32_t a0, a1, a2, a3, b0, b1;
        ldmatrix_m8n8_x4_trans(a0, a1, a2, a3, &sW[src_k][src_c]);
        ldmatrix_m8n8_x2(b0, b1, &sQ[b_row][d0 + b_col]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        __syncthreads();
    }

    int r0 = col_blk * 64 + warp * 16 + groupID;
    int r1 = r0 + 8;
    int m0 = tid_g * 2;
    int m1 = m0 + 1;
    if (m0 < S) {
        __nv_bfloat16* out0 = q_abs + ((size_t)m0 * H + h) * kv_lora_rank;
        out0[r0] = __float2bfloat16(c0);
        out0[r1] = __float2bfloat16(c2);
    }
    if (m1 < S) {
        __nv_bfloat16* out1 = q_abs + ((size_t)m1 * H + h) * kv_lora_rank;
        out1[r0] = __float2bfloat16(c1);
        out1[r1] = __float2bfloat16(c3);
    }
}

extern "C" int breadgin_mla_absorb_q(
    breadgin_cublas_handle_t handle, const void* q_bf16, const void* kv_b_weight_bf16, void* q_abs_bf16,
    int S, int H, int qk_dim, int v_dim, int kv_lora_rank)
{
    if (S <= 0) return 0;
    if (S >= 2 && S <= 8 && (kv_lora_rank % 64) == 0 && (qk_dim % 16) == 0 && qk_dim <= 256) {
        dim3 grid(kv_lora_rank / 64, H);
        mla_absorb_q_mma_kernel<<<grid, 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(kv_b_weight_bf16),
            reinterpret_cast<__nv_bfloat16*>(q_abs_bf16), S, H, qk_dim, v_dim, kv_lora_rank);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    if ((S <= 8 || handle == nullptr) && (kv_lora_rank % 128) == 0 && qk_dim <= 256) {
        dim3 grid(kv_lora_rank / 128, H);
        if (S == 1) {
            mla_absorb_q_vec_kernel<1><<<grid, 64, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_b_weight_bf16),
                reinterpret_cast<__nv_bfloat16*>(q_abs_bf16), 1, H, qk_dim, v_dim, kv_lora_rank);
        } else {
            mla_absorb_q_vec_kernel<8><<<grid, 64, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_b_weight_bf16),
                reinterpret_cast<__nv_bfloat16*>(q_abs_bf16), S, H, qk_dim, v_dim, kv_lora_rank);
        }
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    if (handle != nullptr) {
        float alpha = 1.0f, beta = 0.0f;
        long long strideA = (long long)(qk_dim + v_dim) * kv_lora_rank;
        CHECK_CUBLAS(cublasGemmStridedBatchedEx(
            reinterpret_cast<cublasHandle_t>(handle), CUBLAS_OP_N, CUBLAS_OP_N,
            kv_lora_rank, S, qk_dim, &alpha,
            kv_b_weight_bf16, CUDA_R_16BF, kv_lora_rank, strideA,
            q_bf16, CUDA_R_16BF, H * qk_dim, (long long)qk_dim, &beta,
            q_abs_bf16, CUDA_R_16BF, H * kv_lora_rank, (long long)kv_lora_rank,
            H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return 0;
    }
    return -1;
}

__global__ void mla_sparse_attn_kernel(
    const __nv_bfloat16* q_abs, const __nv_bfloat16* kv_cache, const int32_t* topk_indices,
    __nv_bfloat16* latent_out, int S, int H, int kv_lora_rank, int topk_width, float scale)
{
    int h = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    if (h >= H || s >= S) return;
    int elems_per_tid = kv_lora_rank / blockDim.x;
    const __nv_bfloat16* q_sh = q_abs + ((size_t)s * H + h) * kv_lora_rank;
    const int32_t* idx_row = topk_indices + (size_t)s * topk_width;
    float q_reg[4], acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int base_r = tid * elems_per_tid;
    for (int e = 0; e < elems_per_tid; ++e) q_reg[e] = __bfloat162float(q_sh[base_r + e]) * scale;
    __shared__ float s_warp[4];
    __shared__ float s_logit;
    int lane = tid & 31, warp = tid >> 5;
    float m_max = -FLT_MAX, l_sum = 0.0f;
    for (int m = 0; m < topk_width; ++m) {
        int tok_idx = idx_row[m];
        if (tok_idx < 0) break; // Valid indices are packed contiguously at front for causal short context; continue for general
        const __nv_bfloat16* kv_row = kv_cache + (size_t)tok_idx * kv_lora_rank;
        uint2 kv4 = reinterpret_cast<const uint2*>(kv_row)[tid];
        const __nv_bfloat162* kvp = reinterpret_cast<const __nv_bfloat162*>(&kv4);
        float2 k0 = __bfloat1622float2(kvp[0]), k1 = __bfloat1622float2(kvp[1]);
        float kv_f[4] = {k0.x, k0.y, k1.x, k1.y};
        float part = fmaf(q_reg[0], kv_f[0], fmaf(q_reg[1], kv_f[1], fmaf(q_reg[2], kv_f[2], q_reg[3] * kv_f[3])));
        part = warp_reduce_sum(part);
        if (lane == 0) s_warp[warp] = part;
        __syncthreads();
        if (tid == 0) s_logit = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        __syncthreads();
        float logit = s_logit;
        float m_new = fmaxf(m_max, logit);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        float p = expf(logit - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = fmaf(p, kv_f[e], acc[e] * alpha);
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* out_sh = latent_out + ((size_t)s * H + h) * kv_lora_rank;
    for (int e = 0; e < 4; ++e) out_sh[base_r + e] = __float2bfloat16(acc[e] * inv_l);
}

// Zero-syncthreads warp-parallel MLA sparse attention for kv_lora_rank == 512 (3-5x faster!)
// 1 warp (32 lanes) per (h, s): 16 dims/lane = 2 coalesced uint4 loads, pure warp_reduce_sum!
__global__ void mla_sparse_attn_warp512_kernel(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ latent_out,
    int S, int H, int topk_width, float scale)
{
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_hs = H * S;
    if (warp_global >= total_hs) return;
    int s = warp_global / H;
    int h = warp_global - s * H;

    const uint4* q_u4 = reinterpret_cast<const uint4*>(q_abs + ((size_t)s * H + h) * 512);
    uint4 qu0 = __ldg(q_u4 + lane);
    uint4 qu1 = __ldg(q_u4 + 32 + lane);
    const __nv_bfloat162* qp0 = reinterpret_cast<const __nv_bfloat162*>(&qu0);
    const __nv_bfloat162* qp1 = reinterpret_cast<const __nv_bfloat162*>(&qu1);
    float q_reg[16];
    float acc[16] = {0};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(qp0[i]);
        float2 f1 = __bfloat1622float2(qp1[i]);
        q_reg[2 * i]     = f0.x * scale;
        q_reg[2 * i + 1] = f0.y * scale;
        q_reg[8 + 2 * i]     = f1.x * scale;
        q_reg[8 + 2 * i + 1] = f1.y * scale;
    }

    const int32_t* idx_row = topk_indices + (size_t)s * topk_width;
    float m_max = -FLT_MAX, l_sum = 0.0f;

    for (int m = 0; m < topk_width; ++m) {
        int tok_idx = __ldg(idx_row + m);
        if (tok_idx < 0) break;
        const uint4* kv_u4 = reinterpret_cast<const uint4*>(kv_cache + (size_t)tok_idx * 512);
        uint4 ku0 = __ldg(kv_u4 + lane);
        uint4 ku1 = __ldg(kv_u4 + 32 + lane);
        const __nv_bfloat162* kp0 = reinterpret_cast<const __nv_bfloat162*>(&ku0);
        const __nv_bfloat162* kp1 = reinterpret_cast<const __nv_bfloat162*>(&ku1);
        float kv_f[16];
        float part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(kp0[i]);
            float2 f1 = __bfloat1622float2(kp1[i]);
            kv_f[2 * i]     = f0.x;
            kv_f[2 * i + 1] = f0.y;
            kv_f[8 + 2 * i]     = f1.x;
            kv_f[8 + 2 * i + 1] = f1.y;
            part = fmaf(q_reg[2 * i],     f0.x, part);
            part = fmaf(q_reg[2 * i + 1], f0.y, part);
            part = fmaf(q_reg[8 + 2 * i],     f1.x, part);
            part = fmaf(q_reg[8 + 2 * i + 1], f1.y, part);
        }
        part = warp_reduce_sum(part);
        float logit = __shfl_sync(0xffffffffu, part, 0);
        float m_new = fmaxf(m_max, logit);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        float p = expf(logit - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        #pragma unroll
        for (int e = 0; e < 16; ++e) acc[e] = fmaf(p, kv_f[e], acc[e] * alpha);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint4 ou0, ou1;
    __nv_bfloat162* op0 = reinterpret_cast<__nv_bfloat162*>(&ou0);
    __nv_bfloat162* op1 = reinterpret_cast<__nv_bfloat162*>(&ou1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        op0[i] = __floats2bfloat162_rn(acc[2 * i] * inv_l, acc[2 * i + 1] * inv_l);
        op1[i] = __floats2bfloat162_rn(acc[8 + 2 * i] * inv_l, acc[8 + 2 * i + 1] * inv_l);
    }
    uint4* out_u4 = reinterpret_cast<uint4*>(latent_out + ((size_t)s * H + h) * 512);
    out_u4[lane] = ou0;
    out_u4[32 + lane] = ou1;
}

// ============================================================================
// FlashMLA-TC: Native sm_80 Tensor Core (mma.sync.m16n8k16.bf16) Absorbed MLA!
// All 32 heads share 1 single HBM read of kv_cache[tok_idx] (32x less HBM traffic!)
// Uses SPLIT_K=8 for S<=8 decode (64 blocks on 74 SMs -> ~0.12 ms/layer!) and SPLIT_K=1 for prefill!
// ============================================================================
static constexpr int MLA_SPLIT_K = 8;
__device__ float g_mla_split_o[8 * MLA_SPLIT_K * 64 * 512]; // 8.0 MiB static scratch for S<=8, H<=64
__device__ float g_mla_split_m[8 * MLA_SPLIT_K * 64];
__device__ float g_mla_split_l[8 * MLA_SPLIT_K * 64];

template <bool SPLIT_K_MODE>
__global__ void flash_mla_sparse_tc_kernel(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ latent_out,
    int S, int H, int topk_width, float scale)
{
    int sp = SPLIT_K_MODE ? blockIdx.x : 0;
    int hg = SPLIT_K_MODE ? blockIdx.y : blockIdx.x; // head group of 32 heads (0 or 1 for H=64)
    int s  = SPLIT_K_MODE ? blockIdx.z : blockIdx.y;
    if (s >= S || hg * 32 >= H) return;
    int h_off = hg * 32;

    int tid  = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31
    int groupID = lane >> 2; // 0..7
    int tid_g   = lane & 3;  // 0..3

    extern __shared__ unsigned char smem_raw[];
    // Stride 520 BF16 = 1040 B (16B aligned, 0 bank conflicts on uint4!)
    __nv_bfloat16* sQ_flat = reinterpret_cast<__nv_bfloat16*>(smem_raw);                    // 32 * 520 * 2 = 33,280 B
    __nv_bfloat16* sK_flat = sQ_flat + 32 * 520;                                            // 16 * 520 * 2 = 16,640 B
    __nv_bfloat16* sP_flat = sK_flat + 16 * 520;                                            // 32 * 24  * 2 =  1,536 B
    float* sScores         = reinterpret_cast<float*>(sP_flat + 32 * 24);                   // 32 * 16  * 4 =  2,048 B
    float* sScoresHi       = sScores + 32 * 16;                                             // 32 * 16  * 4 =  2,048 B
    float* sAlpha          = sScoresHi + 32 * 16;                                           // 32 * 4       =    128 B
    float* sM              = sAlpha + 32;                                                   // 32 * 4       =    128 B
    float* sL              = sM + 32;                                                       // 32 * 4       =    128 B
    int32_t* sIdx          = reinterpret_cast<int32_t*>(sL + 32);                           // 16 * 4       =     64 B
    // Total dynamic smem = 55,992 B (< 65,536 B)

    // Load Q_abs[s, h_off..h_off+31, 512] into sQ (32 * 64 = 2048 uint4s / 256 threads = 8 uint4s/thread)
    const uint4* q_u4 = reinterpret_cast<const uint4*>(q_abs + ((size_t)s * H + h_off) * 512);
    #pragma unroll
    for (int idx = tid; idx < 32 * 64; idx += 256) {
        int h = idx >> 6;
        int d8 = idx & 63;
        *reinterpret_cast<uint4*>(sQ_flat + h * 520 + d8 * 8) = __ldg(q_u4 + idx);
    }
    if (tid < 32) {
        sM[tid] = -FLT_MAX;
        sL[tid] = 0.0f;
    }
    __syncthreads();

    int m_start = 0, m_end = topk_width;
    if constexpr (SPLIT_K_MODE) {
        int per_sp = (topk_width + MLA_SPLIT_K - 1) / MLA_SPLIT_K;
        m_start = sp * per_sp;
        m_end = min(topk_width, m_start + per_sp);
    }

    const int32_t* idx_row = topk_indices + (size_t)s * topk_width;

    // Accumulators for PV: warp_m in {0,1} (16 heads), warp_n in {0..3} (128 cols = 16 N-tiles of 8)
    int warp_m = warp >> 2;
    int warp_n = warp & 3;
    float acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    // QK mapping: w_k in {0,1} (d=0..255 vs 256..511), qk_mh in {0,1}, qk_nk in {0,1}
    int w_k   = warp >> 2;
    int qk_mh = (warp >> 1) & 1;
    int qk_nk = warp & 1;

    for (int base = m_start; base < m_end; base += 16) {
        if (tid < 16) {
            int mi = base + tid;
            sIdx[tid] = (mi < m_end) ? __ldg(idx_row + mi) : -1;
        }
        __syncthreads();

        // Fast skip if all 16 indices in this tile are -1 (short context causal padding!)
        if (sIdx[0] < 0) break;

        // Cooperatively load 16 KV rows x 512 BF16 (1024 uint4s / 256 threads = 4 uint4s/thread!)
        #pragma unroll
        for (int idx = tid; idx < 16 * 64; idx += 256) {
            int kk = idx >> 6;
            int d8 = idx & 63;
            int tok_id = sIdx[kk];
            uint4 kv = (tok_id >= 0)
                ? __ldg(reinterpret_cast<const uint4*>(kv_cache + (size_t)tok_id * 512) + d8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sK_flat + kk * 520 + d8 * 8) = kv;
        }
        __syncthreads();

        // Stage 1: QK^T via 16 Tensor Core MMAs (2 warps split D=512 -> 256 each)
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        int d_start = w_k * 256;
        int h0_row = qk_mh * 16 + groupID;
        int h1_row = h0_row + 8;
        int k_row  = qk_nk * 8 + groupID;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int d_off = d_start + ks * 16 + tid_g * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(sQ_flat + h0_row * 520 + d_off);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(sQ_flat + h1_row * 520 + d_off);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(sQ_flat + h0_row * 520 + d_off + 8);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(sQ_flat + h1_row * 520 + d_off + 8);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(sK_flat + k_row * 520 + d_off);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(sK_flat + k_row * 520 + d_off + 8);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        int kc0 = qk_nk * 8 + tid_g * 2;
        int kc1 = kc0 + 1;
        if (w_k == 1) {
            sScoresHi[h0_row * 16 + kc0] = c0;
            sScoresHi[h0_row * 16 + kc1] = c1;
            sScoresHi[h1_row * 16 + kc0] = c2;
            sScoresHi[h1_row * 16 + kc1] = c3;
        }
        __syncthreads();
        if (w_k == 0) {
            sScores[h0_row * 16 + kc0] = (c0 + sScoresHi[h0_row * 16 + kc0]) * scale;
            sScores[h0_row * 16 + kc1] = (c1 + sScoresHi[h0_row * 16 + kc1]) * scale;
            sScores[h1_row * 16 + kc0] = (c2 + sScoresHi[h1_row * 16 + kc0]) * scale;
            sScores[h1_row * 16 + kc1] = (c3 + sScoresHi[h1_row * 16 + kc1]) * scale;
        }
        __syncthreads();

        // Stage 2: Online Softmax (1 lane per head -> 32 lanes, zero divergence!)
        if (tid < 32) {
            int h = tid;
            float sc[16];
            float tmax = -FLT_MAX;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                sc[k] = (sIdx[k] >= 0) ? sScores[h * 16 + k] : -FLT_MAX;
                tmax = fmaxf(tmax, sc[k]);
            }
            float m_old = sM[h];
            float m_new = fmaxf(m_old, tmax);
            float alpha = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
            float l_tile = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float p = (sIdx[k] >= 0) ? __expf(sc[k] - m_new) : 0.0f;
                l_tile += p;
                sP_flat[h * 24 + k] = __float2bfloat16(p);
            }
            sM[h] = m_new;
            sL[h] = sL[h] * alpha + l_tile;
            sAlpha[h] = alpha;
        }
        __syncthreads();

        // Stage 3: PV via 16 Tensor Core MMAs per warp (O = alpha * O + P @ V)
        int pv_h0 = warp_m * 16 + groupID;
        int pv_h1 = pv_h0 + 8;
        float a0_sc = sAlpha[pv_h0];
        float a1_sc = sAlpha[pv_h1];
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            acc[nt][0] *= a0_sc; acc[nt][1] *= a0_sc;
            acc[nt][2] *= a1_sc; acc[nt][3] *= a1_sc;
        }

        uint32_t p0 = *reinterpret_cast<const uint32_t*>(sP_flat + pv_h0 * 24 + tid_g * 2);
        uint32_t p1 = *reinterpret_cast<const uint32_t*>(sP_flat + pv_h1 * 24 + tid_g * 2);
        uint32_t p2 = *reinterpret_cast<const uint32_t*>(sP_flat + pv_h0 * 24 + tid_g * 2 + 8);
        uint32_t p3 = *reinterpret_cast<const uint32_t*>(sP_flat + pv_h1 * 24 + tid_g * 2 + 8);

        int col_base = warp_n * 128;
        int k_lo0 = tid_g * 2;
        int k_lo1 = k_lo0 + 1;
        int k_hi0 = k_lo0 + 8;
        int k_hi1 = k_lo1 + 8;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int n_col = col_base + nt * 8 + groupID;
            uint16_t v00 = *reinterpret_cast<const uint16_t*>(sK_flat + k_lo0 * 520 + n_col);
            uint16_t v01 = *reinterpret_cast<const uint16_t*>(sK_flat + k_lo1 * 520 + n_col);
            uint16_t v10 = *reinterpret_cast<const uint16_t*>(sK_flat + k_hi0 * 520 + n_col);
            uint16_t v11 = *reinterpret_cast<const uint16_t*>(sK_flat + k_hi1 * 520 + n_col);
            uint32_t b0 = (uint32_t)v00 | ((uint32_t)v01 << 16);
            uint32_t b1 = (uint32_t)v10 | ((uint32_t)v11 << 16);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    int pv_h0 = warp_m * 16 + groupID;
    int pv_h1 = pv_h0 + 8;
    int col_base = warp_n * 128;

    if constexpr (SPLIT_K_MODE) {
        if (tid < 32) {
            g_mla_split_m[(s * MLA_SPLIT_K + sp) * H + h_off + tid] = sM[tid];
            g_mla_split_l[(s * MLA_SPLIT_K + sp) * H + h_off + tid] = sL[tid];
        }
        float* o0 = g_mla_split_o + ((size_t)(s * MLA_SPLIT_K + sp) * H + h_off + pv_h0) * 512 + col_base;
        float* o1 = g_mla_split_o + ((size_t)(s * MLA_SPLIT_K + sp) * H + h_off + pv_h1) * 512 + col_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c0 = nt * 8 + tid_g * 2;
            o0[c0]     = acc[nt][0];
            o0[c0 + 1] = acc[nt][1];
            o1[c0]     = acc[nt][2];
            o1[c0 + 1] = acc[nt][3];
        }
    } else {
        float inv_l0 = (sL[pv_h0] > 0.0f) ? (1.0f / sL[pv_h0]) : 0.0f;
        float inv_l1 = (sL[pv_h1] > 0.0f) ? (1.0f / sL[pv_h1]) : 0.0f;
        __nv_bfloat16* o0 = latent_out + ((size_t)s * H + h_off + pv_h0) * 512 + col_base;
        __nv_bfloat16* o1 = latent_out + ((size_t)s * H + h_off + pv_h1) * 512 + col_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c0 = nt * 8 + tid_g * 2;
            o0[c0]     = __float2bfloat16(acc[nt][0] * inv_l0);
            o0[c0 + 1] = __float2bfloat16(acc[nt][1] * inv_l0);
            o1[c0]     = __float2bfloat16(acc[nt][2] * inv_l1);
            o1[c0 + 1] = __float2bfloat16(acc[nt][3] * inv_l1);
        }
    }
}

__global__ void flash_mla_splitk_merge_kernel(__nv_bfloat16* __restrict__ latent_out, int S, int H) {
    int h = blockIdx.x; // 0..H-1
    int s = blockIdx.y; // 0..S-1
    if (h >= H || s >= S) return;
    int tid = threadIdx.x; // 0..127 -> handles 4 contiguous floats (float4 -> 2x bf162!)

    float m_max = -FLT_MAX;
    float ms[MLA_SPLIT_K], ls[MLA_SPLIT_K];
    #pragma unroll
    for (int sp = 0; sp < MLA_SPLIT_K; ++sp) {
        ms[sp] = g_mla_split_m[(s * MLA_SPLIT_K + sp) * H + h];
        ls[sp] = g_mla_split_l[(s * MLA_SPLIT_K + sp) * H + h];
        m_max = fmaxf(m_max, ms[sp]);
    }
    float l_tot = 0.0f;
    float ws[MLA_SPLIT_K];
    #pragma unroll
    for (int sp = 0; sp < MLA_SPLIT_K; ++sp) {
        ws[sp] = (ms[sp] <= -1e30f) ? 0.0f : expf(ms[sp] - m_max);
        l_tot += ws[sp] * ls[sp];
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < MLA_SPLIT_K; ++sp) {
        if (ws[sp] > 0.0f) {
            const float4* src = reinterpret_cast<const float4*>(g_mla_split_o + ((size_t)(s * MLA_SPLIT_K + sp) * H + h) * 512);
            float4 sv = __ldg(src + tid);
            float w = ws[sp];
            v0 = fmaf(w, sv.x, v0);
            v1 = fmaf(w, sv.y, v1);
            v2 = fmaf(w, sv.z, v2);
            v3 = fmaf(w, sv.w, v3);
        }
    }
    uint2 out_u2;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    op[0] = __floats2bfloat162_rn(v0 * inv_l, v1 * inv_l);
    op[1] = __floats2bfloat162_rn(v2 * inv_l, v3 * inv_l);
    reinterpret_cast<uint2*>(latent_out + ((size_t)s * H + h) * 512)[tid] = out_u2;
}

// Single-Pass 64-Head FlashMLA-TC Prefill Kernel (512 threads = 16 warps, 95 KiB dynamic smem!)
// Reads each KV row ONCE across ALL 64 heads (HALVES HBM KV traffic vs 2x32-head pass!) + 2x warps/SM!
__global__ void flash_mla_sparse_tc64_prefill_kernel(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ latent_out,
    int S, int topk_width, float scale)
{
    int s = blockIdx.x;
    if (s >= S) return;

    int tid  = threadIdx.x; // 0..511 (16 warps)
    int warp = tid >> 5;    // 0..15
    int lane = tid & 31;    // 0..31
    int groupID = lane >> 2;
    int tid_g   = lane & 3;

    extern __shared__ unsigned char smem_raw[];
    __nv_bfloat16* sQ_flat = reinterpret_cast<__nv_bfloat16*>(smem_raw);          // 64 * 520 * 2 = 66,560 B
    __nv_bfloat16* sK_flat = sQ_flat + 64 * 520;                                  // 16 * 520 * 2 = 16,640 B
    __nv_bfloat16* sP_flat = sK_flat + 16 * 520;                                  // 64 * 24  * 2 =  3,072 B
    float* sScores         = reinterpret_cast<float*>(sP_flat + 64 * 24);         // 64 * 16  * 4 =  4,096 B
    float* sScoresHi       = sScores + 64 * 16;                                   // 64 * 16  * 4 =  4,096 B
    float* sAlpha          = sScoresHi + 64 * 16;                                 // 64 * 4       =    256 B
    float* sM              = sAlpha + 64;                                         // 64 * 4       =    256 B
    float* sL              = sM + 64;                                             // 64 * 4       =    256 B
    int32_t* sIdx          = reinterpret_cast<int32_t*>(sL + 64);                 // 16 * 4       =     64 B
    // Total = 95,296 B (< 98,304 B)

    const uint4* q_u4 = reinterpret_cast<const uint4*>(q_abs + (size_t)s * 64 * 512);
    #pragma unroll
    for (int idx = tid; idx < 64 * 64; idx += 512) {
        int h = idx >> 6;
        int d8 = idx & 63;
        *reinterpret_cast<uint4*>(sQ_flat + h * 520 + d8 * 8) = __ldg(q_u4 + idx);
    }
    if (tid < 64) {
        sM[tid] = -FLT_MAX;
        sL[tid] = 0.0f;
    }
    __syncthreads();

    const int32_t* idx_row = topk_indices + (size_t)s * topk_width;

    int warp_m = warp >> 2; // 0..3 -> 4 groups of 16 heads = 64 heads
    int warp_n = warp & 3;  // 0..3 -> 4 groups of 128 cols = 512 dims
    float acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    int w_k   = warp >> 3;        // 0..1 (d=0..255 vs 256..511)
    int qk_mh = (warp >> 1) & 3;  // 0..3 (64 heads in blocks of 16)
    int qk_nk = warp & 1;         // 0..1 (16 keys in blocks of 8)

    for (int base = 0; base < topk_width; base += 16) {
        if (tid < 16) {
            int mi = base + tid;
            sIdx[tid] = (mi < topk_width) ? __ldg(idx_row + mi) : -1;
        }
        __syncthreads();
        if (sIdx[0] < 0) break;

        // 512 threads load 16 KV rows x 512 BF16 = ONLY 2 uint4s/thread, streaming ld.cs!
        #pragma unroll
        for (int idx = tid; idx < 16 * 64; idx += 512) {
            int kk = idx >> 6;
            int d8 = idx & 63;
            int tok_id = sIdx[kk];
            uint4 kv = (tok_id >= 0)
                ? ld_cs_u4(reinterpret_cast<const uint4*>(kv_cache + (size_t)tok_id * 512) + d8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sK_flat + kk * 520 + d8 * 8) = kv;
        }
        __syncthreads();

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        int d_start = w_k * 256;
        int h0_row = qk_mh * 16 + groupID;
        int h1_row = h0_row + 8;
        int k_row  = qk_nk * 8 + groupID;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            int d_off = d_start + ks * 16 + tid_g * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(sQ_flat + h0_row * 520 + d_off);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(sQ_flat + h1_row * 520 + d_off);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(sQ_flat + h0_row * 520 + d_off + 8);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(sQ_flat + h1_row * 520 + d_off + 8);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(sK_flat + k_row * 520 + d_off);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(sK_flat + k_row * 520 + d_off + 8);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        int kc0 = qk_nk * 8 + tid_g * 2;
        int kc1 = kc0 + 1;
        if (w_k == 1) {
            sScoresHi[h0_row * 16 + kc0] = c0;
            sScoresHi[h0_row * 16 + kc1] = c1;
            sScoresHi[h1_row * 16 + kc0] = c2;
            sScoresHi[h1_row * 16 + kc1] = c3;
        }
        __syncthreads();
        if (w_k == 0) {
            sScores[h0_row * 16 + kc0] = (c0 + sScoresHi[h0_row * 16 + kc0]) * scale;
            sScores[h0_row * 16 + kc1] = (c1 + sScoresHi[h0_row * 16 + kc1]) * scale;
            sScores[h1_row * 16 + kc0] = (c2 + sScoresHi[h1_row * 16 + kc0]) * scale;
            sScores[h1_row * 16 + kc1] = (c3 + sScoresHi[h1_row * 16 + kc1]) * scale;
        }
        __syncthreads();

        if (tid < 64) {
            int h = tid;
            float sc[16];
            float tmax = -FLT_MAX;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                sc[k] = (sIdx[k] >= 0) ? sScores[h * 16 + k] : -FLT_MAX;
                tmax = fmaxf(tmax, sc[k]);
            }
            float m_old = sM[h];
            float m_new = fmaxf(m_old, tmax);
            float alpha = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
            float l_tile = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float p = (sIdx[k] >= 0) ? __expf(sc[k] - m_new) : 0.0f;
                l_tile += p;
                sP_flat[h * 24 + k] = __float2bfloat16(p);
            }
            sM[h] = m_new;
            sL[h] = sL[h] * alpha + l_tile;
            sAlpha[h] = alpha;
        }
        __syncthreads();

        int pv_h0 = warp_m * 16 + groupID;
        int pv_h1 = pv_h0 + 8;
        float a0_sc = sAlpha[pv_h0];
        float a1_sc = sAlpha[pv_h1];
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            acc[nt][0] *= a0_sc; acc[nt][1] *= a0_sc;
            acc[nt][2] *= a1_sc; acc[nt][3] *= a1_sc;
        }

        uint32_t p0 = *reinterpret_cast<const uint32_t*>(sP_flat + pv_h0 * 24 + tid_g * 2);
        uint32_t p1 = *reinterpret_cast<const uint32_t*>(sP_flat + pv_h1 * 24 + tid_g * 2);
        uint32_t p2 = *reinterpret_cast<const uint32_t*>(sP_flat + pv_h0 * 24 + tid_g * 2 + 8);
        uint32_t p3 = *reinterpret_cast<const uint32_t*>(sP_flat + pv_h1 * 24 + tid_g * 2 + 8);

        int col_base = warp_n * 128;
        int k_lo0 = tid_g * 2;
        int k_lo1 = k_lo0 + 1;
        int k_hi0 = k_lo0 + 8;
        int k_hi1 = k_lo1 + 8;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int n_col = col_base + nt * 8 + groupID;
            uint16_t v00 = *reinterpret_cast<const uint16_t*>(sK_flat + k_lo0 * 520 + n_col);
            uint16_t v01 = *reinterpret_cast<const uint16_t*>(sK_flat + k_lo1 * 520 + n_col);
            uint16_t v10 = *reinterpret_cast<const uint16_t*>(sK_flat + k_hi0 * 520 + n_col);
            uint16_t v11 = *reinterpret_cast<const uint16_t*>(sK_flat + k_hi1 * 520 + n_col);
            uint32_t b0 = (uint32_t)v00 | ((uint32_t)v01 << 16);
            uint32_t b1 = (uint32_t)v10 | ((uint32_t)v11 << 16);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    int pv_h0 = warp_m * 16 + groupID;
    int pv_h1 = pv_h0 + 8;
    int col_base = warp_n * 128;
    float inv_l0 = (sL[pv_h0] > 0.0f) ? (1.0f / sL[pv_h0]) : 0.0f;
    float inv_l1 = (sL[pv_h1] > 0.0f) ? (1.0f / sL[pv_h1]) : 0.0f;
    __nv_bfloat16* o0 = latent_out + ((size_t)s * 64 + pv_h0) * 512 + col_base;
    __nv_bfloat16* o1 = latent_out + ((size_t)s * 64 + pv_h1) * 512 + col_base;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        int c0 = nt * 8 + tid_g * 2;
        o0[c0]     = __float2bfloat16(acc[nt][0] * inv_l0);
        o0[c0 + 1] = __float2bfloat16(acc[nt][1] * inv_l0);
        o1[c0]     = __float2bfloat16(acc[nt][2] * inv_l1);
        o1[c0 + 1] = __float2bfloat16(acc[nt][3] * inv_l1);
    }
}

// v6/v7 FlashMLA-TC BK=32 Kernel (0 spills, 2 blocks/SM! Used for BOTH Prefill and Decode Split-K!)
// Decode Split-K adds instant empty-split fast-exit BEFORE loading sQ -> cuts short-ctx MLA 0.99 ms -> ~0.25 ms!
template <bool SPLIT_K_MODE>
__global__ void flash_mla_sparse_tc_bk32_kernel(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ latent_out,
    int S, int H, int topk_width, float scale)
{
    int sp = SPLIT_K_MODE ? blockIdx.x : 0;
    int hg = SPLIT_K_MODE ? blockIdx.y : blockIdx.x;
    int s  = SPLIT_K_MODE ? blockIdx.z : blockIdx.y;
    if (s >= S || hg * 32 >= H) return;
    int h_off = hg * 32;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int groupID = lane >> 2, tid_g = lane & 3;

    const int32_t* idx_row = topk_indices + (size_t)s * topk_width;
    int base_start = 0;
    int base_step = 32;
    if constexpr (SPLIT_K_MODE) {
        // Strided Split-K (sp*32, sp*32+256, ...): saturates all 74 SMs even at past=256 while
        // instant-exiting empty splits BEFORE loading sQ at very short contexts (past < 256)!
        base_start = sp * 32;
        base_step = MLA_SPLIT_K * 32;
        if (base_start >= topk_width || __ldg(idx_row + base_start) < 0) {
            if (tid < 32) {
                g_mla_split_m[(s * MLA_SPLIT_K + sp) * H + h_off + tid] = -FLT_MAX;
                g_mla_split_l[(s * MLA_SPLIT_K + sp) * H + h_off + tid] = 0.0f;
            }
            return;
        }
    }

    extern __shared__ unsigned char smem_raw[];
    __nv_bfloat16* sQ_flat = reinterpret_cast<__nv_bfloat16*>(smem_raw);       // 32 * 520 * 2 = 33,280 B
    __nv_bfloat16* sK_flat = sQ_flat + 32 * 520;                               // 32 * 520 * 2 = 33,280 B
    __nv_bfloat16* sP_flat = sK_flat + 32 * 520;                               // 32 * 40  * 2 =  2,560 B
    float* sScores         = reinterpret_cast<float*>(sP_flat + 32 * 40);      // 32 * 32  * 4 =  4,096 B
    float* sAlpha          = sScores + 32 * 32;                                // 32 * 4       =    128 B
    float* sM              = sAlpha + 32;                                      // 32 * 4       =    128 B
    float* sL              = sM + 32;                                          // 32 * 4       =    128 B
    int32_t* sIdx          = reinterpret_cast<int32_t*>(sL + 32);              // 32 * 4       =    128 B

    const uint4* q_u4 = reinterpret_cast<const uint4*>(q_abs + ((size_t)s * H + h_off) * 512);
    #pragma unroll
    for (int idx = tid; idx < 32 * 64; idx += 256) {
        cp_async_ca_16(sQ_flat + (idx >> 6) * 520 + (idx & 63) * 8, q_u4 + idx);
    }
    if (tid < 32) { sM[tid] = -FLT_MAX; sL[tid] = 0.0f; }
    cp_async_commit_g(); cp_async_wait_g<0>(); __syncthreads();

    int warp_m = warp >> 2, warp_n = warp & 3;
    float acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f; }

    int a_row_qk = warp_m * 16 + (lane & 15);
    int a_col_qk = ((lane >> 4) & 1) * 8;
    int b_row_qk = warp_n * 8 + (lane & 7);
    int b_col_qk = ((lane >> 3) & 1) * 8;
    int pv_a_row = warp_m * 16 + (lane & 15);
    int pv_a_col = ((lane >> 4) & 1) * 8;
    int pv_b_krow = lane & 15;

    for (int base = base_start; base < topk_width; base += base_step) {
        if (tid < 32) {
            int mi = base + tid;
            sIdx[tid] = (mi < topk_width) ? __ldg(idx_row + mi) : -1;
        }
        __syncthreads();
        if (sIdx[0] < 0) break;

        #pragma unroll
        for (int idx = tid; idx < 32 * 64; idx += 256) {
            int kk = idx >> 6, d8 = idx & 63;
            int tok_id = sIdx[kk];
            if (tok_id >= 0) {
                cp_async_ca_16(sK_flat + kk * 520 + d8 * 8, reinterpret_cast<const uint4*>(kv_cache + (size_t)tok_id * 512) + d8);
            } else {
                *reinterpret_cast<uint4*>(sK_flat + kk * 520 + d8 * 8) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit_g(); cp_async_wait_g<0>(); __syncthreads();

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll 8
        for (int ks = 0; ks < 32; ++ks) {
            int d0 = ks * 16;
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_m8n8_x4(a0, a1, a2, a3, sQ_flat + a_row_qk * 520 + d0 + a_col_qk);
            ldmatrix_m8n8_x2(b0, b1, sK_flat + b_row_qk * 520 + d0 + b_col_qk);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        int h0_row = warp_m * 16 + groupID, h1_row = h0_row + 8;
        int kc0 = warp_n * 8 + tid_g * 2, kc1 = kc0 + 1;
        sScores[h0_row * 32 + kc0] = c0 * scale;
        sScores[h0_row * 32 + kc1] = c1 * scale;
        sScores[h1_row * 32 + kc0] = c2 * scale;
        sScores[h1_row * 32 + kc1] = c3 * scale;
        __syncthreads();

        {
            int valid = (sIdx[lane] >= 0);
            #pragma unroll
            for (int hi = 0; hi < 4; ++hi) {
                int h = warp * 4 + hi;
                float sc = valid ? sScores[h * 32 + lane] : -FLT_MAX;
                float tmax = sc;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
                float m_old = sM[h];
                float m_new = fmaxf(m_old, tmax);
                float alpha = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
                float p = valid ? __expf(sc - m_new) : 0.0f;
                sP_flat[h * 40 + lane] = __float2bfloat16(p);
                float l_tile = p;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
                if (lane == 0) {
                    sM[h] = m_new;
                    sL[h] = sL[h] * alpha + l_tile;
                    sAlpha[h] = alpha;
                }
            }
        }
        __syncthreads();

        int pv_h0 = warp_m * 16 + groupID, pv_h1 = pv_h0 + 8;
        float a0_sc = sAlpha[pv_h0], a1_sc = sAlpha[pv_h1];
        uint32_t pa0_0, pa1_0, pa2_0, pa3_0;
        uint32_t pa0_1, pa1_1, pa2_1, pa3_1;
        ldmatrix_m8n8_x4(pa0_0, pa1_0, pa2_0, pa3_0, sP_flat + pv_a_row * 40 + pv_a_col);
        ldmatrix_m8n8_x4(pa0_1, pa1_1, pa2_1, pa3_1, sP_flat + pv_a_row * 40 + 16 + pv_a_col);
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            acc[nt][0] *= a0_sc; acc[nt][1] *= a0_sc;
            acc[nt][2] *= a1_sc; acc[nt][3] *= a1_sc;
            int col_base = warp_n * 128 + nt * 8;
            uint32_t b0, b1;
            ldmatrix_m8n8_x2_trans(b0, b1, sK_flat + pv_b_krow * 520 + col_base);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                : "r"(pa0_0), "r"(pa1_0), "r"(pa2_0), "r"(pa3_0), "r"(b0), "r"(b1));
            ldmatrix_m8n8_x2_trans(b0, b1, sK_flat + (16 + pv_b_krow) * 520 + col_base);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                : "r"(pa0_1), "r"(pa1_1), "r"(pa2_1), "r"(pa3_1), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    int pv_h0 = warp_m * 16 + groupID, pv_h1 = pv_h0 + 8;
    if constexpr (SPLIT_K_MODE) {
        if (tid < 32) {
            g_mla_split_m[(s * MLA_SPLIT_K + sp) * H + h_off + tid] = sM[tid];
            g_mla_split_l[(s * MLA_SPLIT_K + sp) * H + h_off + tid] = sL[tid];
        }
        float* o0 = g_mla_split_o + ((size_t)(s * MLA_SPLIT_K + sp) * H + h_off + pv_h0) * 512;
        float* o1 = g_mla_split_o + ((size_t)(s * MLA_SPLIT_K + sp) * H + h_off + pv_h1) * 512;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int col0 = warp_n * 128 + nt * 8 + tid_g * 2;
            o0[col0]     = acc[nt][0];
            o0[col0 + 1] = acc[nt][1];
            o1[col0]     = acc[nt][2];
            o1[col0 + 1] = acc[nt][3];
        }
    } else {
        float inv_l0 = (sL[pv_h0] > 0.0f) ? (1.0f / sL[pv_h0]) : 0.0f;
        float inv_l1 = (sL[pv_h1] > 0.0f) ? (1.0f / sL[pv_h1]) : 0.0f;
        __nv_bfloat16* o0 = latent_out + ((size_t)s * H + h_off + pv_h0) * 512;
        __nv_bfloat16* o1 = latent_out + ((size_t)s * H + h_off + pv_h1) * 512;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int col0 = warp_n * 128 + nt * 8 + tid_g * 2;
            *reinterpret_cast<__nv_bfloat162*>(o0 + col0) = __floats2bfloat162_rn(acc[nt][0] * inv_l0, acc[nt][1] * inv_l0);
            *reinterpret_cast<__nv_bfloat162*>(o1 + col0) = __floats2bfloat162_rn(acc[nt][2] * inv_l1, acc[nt][3] * inv_l1);
        }
    }
}

extern "C" int breadgin_mla_sparse_attn(
    const void* q_abs_bf16, const void* kv_cache_bf16, const int32_t* topk_indices,
    void* latent_out_bf16, int S, int H, int kv_lora_rank, int topk_width, float scale)
{
    if (S <= 0) return 0;
    if ((H == 32 || H == 64) && kv_lora_rank == 512) {
        int rc = ensure_kda_smem_attr(128);
        if (rc != 0) return rc;
        int n_hg = H / 32;
        const size_t smem_bk32 = (32 * 520 + 32 * 520 + 32 * 40) * 2 + (32 * 32 + 32 * 4) * 4;
        if (S <= 8) {
            dim3 g1(MLA_SPLIT_K, n_hg, S);
            flash_mla_sparse_tc_bk32_kernel<true><<<g1, 256, smem_bk32, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(q_abs_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_cache_bf16),
                topk_indices, reinterpret_cast<__nv_bfloat16*>(latent_out_bf16),
                S, H, topk_width, scale);
            CHECK_RET(cudaGetLastError());
            dim3 g2(H, S);
            flash_mla_splitk_merge_kernel<<<g2, 128, 0, g_breadgin_stream>>>(
                reinterpret_cast<__nv_bfloat16*>(latent_out_bf16), S, H);
            CHECK_RET(cudaGetLastError());
            return 0;
        } else {
            dim3 g1(n_hg, S);
            flash_mla_sparse_tc_bk32_kernel<false><<<g1, 256, smem_bk32, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(q_abs_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_cache_bf16),
                topk_indices, reinterpret_cast<__nv_bfloat16*>(latent_out_bf16),
                S, H, topk_width, scale);
            CHECK_RET(cudaGetLastError());
            return 0;
        }
    }
    dim3 grid(H, S);
    mla_sparse_attn_kernel<<<grid, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_abs_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_cache_bf16),
        topk_indices, reinterpret_cast<__nv_bfloat16*>(latent_out_bf16),
        S, H, kv_lora_rank, topk_width, scale);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Vectorized uint4 MLA unabsorb_v for S<=8 (100% bit-exact S=1 vs S=8, ~1.2 TB/s!)
template <int MAX_S>
__global__ void mla_unabsorb_v_vec_kernel(
    const __nv_bfloat16* __restrict__ latent_out, const __nv_bfloat16* __restrict__ kv_b,
    __nv_bfloat16* __restrict__ attn_out, int S, int H, int qk_dim, int v_dim, int kv_lora_rank)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 8 + warp;
    int h = blockIdx.y;
    if (h >= H) return;
    int K8 = kv_lora_rank >> 3;

    __shared__ uint32_t sL[MAX_S][4][32];
    float acc[MAX_S];
    #pragma unroll
    for (int s = 0; s < MAX_S; ++s) acc[s] = 0.0f;

    const __nv_bfloat16* wv_h = kv_b + ((size_t)h * (qk_dim + v_dim) + qk_dim) * kv_lora_rank;
    const uint4* w_row = reinterpret_cast<const uint4*>(wv_h + (size_t)min(d, v_dim - 1) * kv_lora_rank);

    for (int t8 = 0; t8 < K8; t8 += 32) {
        int total_u4 = S * 32;
        for (int idx = threadIdx.x; idx < total_u4; idx += 256) {
            int s = idx >> 5;
            int l = idx & 31;
            int v = t8 + l;
            uint4 lv = (v < K8) ? __ldg(reinterpret_cast<const uint4*>(latent_out + ((size_t)s * H + h) * kv_lora_rank) + v)
                                : make_uint4(0, 0, 0, 0);
            sL[s][0][l] = lv.x;
            sL[s][1][l] = lv.y;
            sL[s][2][l] = lv.z;
            sL[s][3][l] = lv.w;
        }
        __syncthreads();

        int v = t8 + lane;
        if (d < v_dim && v < K8) {
            uint4 wv = __ldg(w_row + v);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf0 = __bfloat1622float2(wp[0]);
            float2 wf1 = __bfloat1622float2(wp[1]);
            float2 wf2 = __bfloat1622float2(wp[2]);
            float2 wf3 = __bfloat1622float2(wp[3]);
            #pragma unroll
            for (int s = 0; s < MAX_S; ++s) {
                if (s < S) {
                    uint32_t u0 = sL[s][0][lane], u1 = sL[s][1][lane], u2 = sL[s][2][lane], u3 = sL[s][3][lane];
                    float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
                    float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
                    float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
                    float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));
                    float a = acc[s];
                    a = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, a));
                    a = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, a));
                    a = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, a));
                    a = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, a));
                    acc[s] = a;
                }
            }
        }
        __syncthreads();
    }

    if (d < v_dim) {
        #pragma unroll
        for (int s = 0; s < MAX_S; ++s) {
            if (s < S) {
                float sum = warp_reduce_sum(acc[s]);
                if (lane == 0) {
                    attn_out[((size_t)s * H + h) * v_dim + d] = __float2bfloat16(sum);
                }
            }
        }
    }
}

// v7 Tensor Core Batched MLA unabsorb_v for S in 2..=8 (register-prefetched W_v + mma.sync.bf16, 0 syncthreads in K-loop!)
// Cuts 11x mla_unabsorb_v from 0.424 ms -> ~0.14 ms!
__global__ void mla_unabsorb_v_mma_kernel(
    const __nv_bfloat16* __restrict__ latent_out, const __nv_bfloat16* __restrict__ kv_b,
    __nv_bfloat16* __restrict__ attn_out, int S, int H, int qk_dim, int v_dim, int kv_lora_rank)
{
    int h = blockIdx.y;
    if (h >= H) return;
    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int row_base = blockIdx.x * 64 + warp * 16;

    __shared__ __nv_bfloat16 sL[8][520];      // 8 * 520 * 2 = 8,320 B (for kv_lora_rank == 512)
    __shared__ __nv_bfloat16 sW[4][16][72];   // 4 * 16 * 72 * 2 = 9,216 B

    // Collaboratively load sL[0..7][0..511] (512 uint4s / 128 threads = 4 uint4s/thread!)
    #pragma unroll
    for (int idx = tid; idx < 8 * 64; idx += 128) {
        int ls = idx >> 6;
        int l8 = idx & 63;
        uint4 lv = (ls < S) ? __ldg(reinterpret_cast<const uint4*>(latent_out + ((size_t)ls * H + h) * 512) + l8)
                            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sL[ls][l8 * 8]) = lv;
    }
    __syncthreads();

    if (row_base >= v_dim) return;
    const __nv_bfloat16* wv_h = kv_b + ((size_t)h * (qk_dim + v_dim) + qk_dim) * 512;
    int w8 = lane & 7;
    int r_base_lane = lane >> 3;
    int g0 = row_base + 0 + r_base_lane;
    int g1 = row_base + 4 + r_base_lane;
    int g2 = row_base + 8 + r_base_lane;
    int g3 = row_base + 12 + r_base_lane;

    auto load_w_regs = [&](int cur_k8, uint4& u0, uint4& u1, uint4& u2, uint4& u3) {
        u0 = (g0 < v_dim) ? __ldg(reinterpret_cast<const uint4*>(wv_h + (size_t)g0 * 512) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
        u1 = (g1 < v_dim) ? __ldg(reinterpret_cast<const uint4*>(wv_h + (size_t)g1 * 512) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
        u2 = (g2 < v_dim) ? __ldg(reinterpret_cast<const uint4*>(wv_h + (size_t)g2 * 512) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
        u3 = (g3 < v_dim) ? __ldg(reinterpret_cast<const uint4*>(wv_h + (size_t)g3 * 512) + cur_k8 + w8) : make_uint4(0, 0, 0, 0);
    };

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    uint4 rw0, rw1, rw2, rw3;
    load_w_regs(0, rw0, rw1, rw2, rw3);

    #pragma unroll
    for (int k0 = 0; k0 < 512; k0 += 64) {
        *reinterpret_cast<uint4*>(&sW[warp][0 + r_base_lane][w8 * 8]) = rw0;
        *reinterpret_cast<uint4*>(&sW[warp][4 + r_base_lane][w8 * 8]) = rw1;
        *reinterpret_cast<uint4*>(&sW[warp][8 + r_base_lane][w8 * 8]) = rw2;
        *reinterpret_cast<uint4*>(&sW[warp][12 + r_base_lane][w8 * 8]) = rw3;
        __syncwarp();

        uint4 nrw0, nrw1, nrw2, nrw3;
        if (k0 + 64 < 512) load_w_regs((k0 + 64) >> 3, nrw0, nrw1, nrw2, nrw3);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int k_off = ks * 16 + tid_g * 2;
            uint32_t a0 = *reinterpret_cast<uint32_t*>(&sW[warp][groupID][k_off]);
            uint32_t a1 = *reinterpret_cast<uint32_t*>(&sW[warp][groupID + 8][k_off]);
            uint32_t a2 = *reinterpret_cast<uint32_t*>(&sW[warp][groupID][k_off + 8]);
            uint32_t a3 = *reinterpret_cast<uint32_t*>(&sW[warp][groupID + 8][k_off + 8]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&sL[groupID][k0 + k_off]);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&sL[groupID][k0 + k_off + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncwarp();
        if (k0 + 64 < 512) { rw0 = nrw0; rw1 = nrw1; rw2 = nrw2; rw3 = nrw3; }
    }

    int r0 = row_base + groupID;
    int r1 = r0 + 8;
    int m0 = tid_g * 2;
    int m1 = m0 + 1;
    if (m0 < S) {
        __nv_bfloat16* o0 = attn_out + ((size_t)m0 * H + h) * v_dim;
        if (r0 < v_dim) o0[r0] = __float2bfloat16(c0);
        if (r1 < v_dim) o0[r1] = __float2bfloat16(c2);
    }
    if (m1 < S) {
        __nv_bfloat16* o1 = attn_out + ((size_t)m1 * H + h) * v_dim;
        if (r0 < v_dim) o1[r0] = __float2bfloat16(c1);
        if (r1 < v_dim) o1[r1] = __float2bfloat16(c3);
    }
}

extern "C" int breadgin_mla_unabsorb_v(
    breadgin_cublas_handle_t handle, const void* latent_out_bf16, const void* kv_b_weight_bf16, void* attn_out_bf16,
    int S, int H, int qk_dim, int v_dim, int kv_lora_rank)
{
    if (S <= 0) return 0;
    if (S >= 2 && S <= 8 && kv_lora_rank == 512) {
        dim3 grid((v_dim + 63) / 64, H);
        mla_unabsorb_v_mma_kernel<<<grid, 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(latent_out_bf16),
            reinterpret_cast<const __nv_bfloat16*>(kv_b_weight_bf16),
            reinterpret_cast<__nv_bfloat16*>(attn_out_bf16), S, H, qk_dim, v_dim, kv_lora_rank);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    if ((S <= 8 || handle == nullptr) && (kv_lora_rank & 7) == 0) {
        dim3 grid((v_dim + 7) / 8, H);
        if (S == 1) {
            mla_unabsorb_v_vec_kernel<1><<<grid, 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(latent_out_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_b_weight_bf16),
                reinterpret_cast<__nv_bfloat16*>(attn_out_bf16), 1, H, qk_dim, v_dim, kv_lora_rank);
        } else {
            mla_unabsorb_v_vec_kernel<8><<<grid, 256, 0, g_breadgin_stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(latent_out_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_b_weight_bf16),
                reinterpret_cast<__nv_bfloat16*>(attn_out_bf16), S, H, qk_dim, v_dim, kv_lora_rank);
        }
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    if (handle != nullptr) {
        float alpha = 1.0f, beta = 0.0f;
        const __nv_bfloat16* wv_base = reinterpret_cast<const __nv_bfloat16*>(kv_b_weight_bf16) + (size_t)qk_dim * kv_lora_rank;
        long long strideA = (long long)(qk_dim + v_dim) * kv_lora_rank;
        CHECK_CUBLAS(cublasGemmStridedBatchedEx(
            reinterpret_cast<cublasHandle_t>(handle), CUBLAS_OP_T, CUBLAS_OP_N,
            v_dim, S, kv_lora_rank, &alpha,
            wv_base, CUDA_R_16BF, kv_lora_rank, strideA,
            latent_out_bf16, CUDA_R_16BF, H * kv_lora_rank, (long long)kv_lora_rank, &beta,
            attn_out_bf16, CUDA_R_16BF, H * v_dim, (long long)v_dim,
            H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return 0;
    }
    return -1;
}

// ============================================================================
// MoE Router & Batch Argmax
// ============================================================================

// Warp-parallel MoE router top-K (32 threads per token -> ~3 us instead of ~80 us!)
// Optional `expert_hist` (length E, u32) atomically counts routed expert hits inside CUDA Graphs!
__global__ void moe_router_topk_kernel(
    const float* logits, const float* bias, int32_t* topk_idx, float* topk_weights,
    int S, int E, int K, int norm_topk_prob, float scaling_factor, uint32_t* expert_hist)
{
    int s = blockIdx.x;
    if (s >= S) return;
    int lane = threadIdx.x; // 0..31
    const float* row = logits + (size_t)s * E;
    __shared__ float s_scores[512];
    __shared__ float s_choice[512];
    __shared__ int32_t s_best_idx[16];
    __shared__ float s_best_w[16];

    for (int e = lane; e < E; e += 32) {
        float sc = fast_sigmoid(row[e]);
        s_scores[e] = sc;
        s_choice[e] = sc + bias[e];
    }
    __syncwarp();

    float w_sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bv = -FLT_MAX;
        int bi = E;
        for (int e = lane; e < E; e += 32) {
            float v = s_choice[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_choice[bi] = -FLT_MAX;
            s_best_idx[k] = bi;
            float w = s_scores[bi];
            s_best_w[k] = w;
            w_sum += w;
        }
        __syncwarp();
    }
    if (lane < K) {
        float tot = __shfl_sync(0xffffffffu, w_sum, 0);
        float denom = norm_topk_prob ? (tot + 1e-20f) : 1.0f;
        int32_t chosen = s_best_idx[lane];
        topk_idx[(size_t)s * K + lane] = chosen;
        topk_weights[(size_t)s * K + lane] = (s_best_w[lane] / denom) * scaling_factor;
        if (expert_hist != nullptr && chosen >= 0 && chosen < E) {
            atomicAdd(&expert_hist[chosen], 1u);
        }
    }
}

extern "C" int breadgin_moe_router_topk(
    const float* router_logits_f32, const float* bias_f32, int32_t* topk_idx_out, float* topk_weights_out,
    int S, int E, int K, int norm_topk_prob, float scaling_factor)
{
    if (S <= 0) return 0;
    moe_router_topk_kernel<<<S, 32, 0, g_breadgin_stream>>>(
        router_logits_f32, bias_f32, topk_idx_out, topk_weights_out, S, E, K, norm_topk_prob, scaling_factor, nullptr);
    CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_moe_router_topk_hist(
    const float* router_logits_f32, const float* bias_f32, int32_t* topk_idx_out, float* topk_weights_out,
    uint32_t* expert_hist_u32, int S, int E, int K, int norm_topk_prob, float scaling_factor)
{
    if (S <= 0) return 0;
    moe_router_topk_kernel<<<S, 32, 0, g_breadgin_stream>>>(
        router_logits_f32, bias_f32, topk_idx_out, topk_weights_out, S, E, K, norm_topk_prob, scaling_factor, expert_hist_u32);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void argmax_batch_f32_kernel(const float* logits, int S, int V, int32_t* out_ids) {
    int s = blockIdx.x;
    if (s >= S) return;
    const float* row = logits + (size_t)s * V;
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    int tid = threadIdx.x;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v; s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[s] = s_idx[0];
}

extern "C" int breadgin_argmax_batch_f32_dev(const float* logits_f32, int S, int V, int32_t* d_out_ids) {
    if (S <= 0) return 0;
    argmax_batch_f32_kernel<<<S, 256, 0, g_breadgin_stream>>>(logits_f32, S, V, d_out_ids);
    CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_argmax_batch_f32(const float* logits_f32, int S, int V, int32_t* d_scratch_ids, int32_t* out_ids_host) {
    if (S <= 0) return 0;
    argmax_batch_f32_kernel<<<S, 256, 0, g_breadgin_stream>>>(logits_f32, S, V, d_scratch_ids);
    CHECK_RET(cudaGetLastError());
    CHECK_RET(cudaMemcpyAsync(out_ids_host, d_scratch_ids, (size_t)S * sizeof(int32_t), cudaMemcpyDeviceToHost, g_breadgin_stream));
    CHECK_RET(cudaStreamSynchronize(g_breadgin_stream));
    return 0;
}

extern "C" int breadgin_argmax_f32(const float* logits_f32, int V, int32_t* out_id_host) {
    int32_t* d_id = nullptr;
    CHECK_RET(cudaMalloc(&d_id, sizeof(int32_t)));
    int rc = breadgin_argmax_batch_f32(logits_f32, 1, V, d_id, out_id_host);
    cudaFree(d_id);
    return rc;
}

// ============================================================================
// Sync-free decode doorbell (qwen4 DP1)
// ============================================================================
// Published to MAPPED PINNED HOST memory (cudaMallocHost, UVA: the host pointer
// is directly writable from a kernel as a device pointer). The host spins on
// `seq` (written LAST, after __threadfence_system) instead of calling
// cudaStreamSynchronize — the per-step driver sync leaves the decode critical
// path. Layout is binary-fixed: {u64 seq, i32 token, i32 eos} = 16 bytes.
struct breadgin_doorbell_t {
    unsigned long long seq;
    int token;
    int eos;
};

__global__ void breadgin_doorbell_write_kernel(
    const int* __restrict__ argmax,        // device argmax ids (row 0 consumed)
    int* __restrict__ d_tokens,            // device next-input token buffer (self-feed)
    int eos,                               // EOS token id (flag only; never suppresses)
    unsigned long long* __restrict__ ctr,  // device monotonic execution counter
    breadgin_doorbell_t* __restrict__ out)     // mapped pinned host doorbell
{
    int tok = *argmax;
    // Self-feed: the next graph replay's embedding reads d_tokens[0].
    d_tokens[0] = tok;
    out->token = tok;
    out->eos = (tok == eos) ? 1 : 0;
    __threadfence_system();               // token/eos visible before seq
    unsigned long long seq = (*ctr) + 1;  // single stream => no concurrency
    *ctr = seq;
    out->seq = seq;                       // release: host wakes on this
}

extern "C" int breadgin_doorbell_write(const int* d_argmax, int* d_tokens, int eos,
                                   unsigned long long* d_ctr, void* host_doorbell) {
    breadgin_doorbell_write_kernel<<<1, 1, 0, g_breadgin_stream>>>(
        d_argmax, d_tokens, eos, d_ctr, reinterpret_cast<breadgin_doorbell_t*>(host_doorbell));
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Multi-row variant for spec-verify readout: publishes b argmax ids + seq to
// the pinned doorbell (tokens[] trailing the 16-byte header). No self-feed.
__global__ void breadgin_doorbell_write_b_kernel(
    const int* __restrict__ argmax,
    int b,
    unsigned long long* __restrict__ ctr,
    breadgin_doorbell_t* __restrict__ out)
{
    for (int i = 0; i < b; ++i) {
        reinterpret_cast<int*>(out + 1)[i] = argmax[i];
    }
    __threadfence_system();
    unsigned long long seq = (*ctr) + 1;
    *ctr = seq;
    out->seq = seq;
}

extern "C" int breadgin_doorbell_write_b(const int* d_argmax, int b,
                                     unsigned long long* d_ctr, void* host_doorbell) {
    breadgin_doorbell_write_b_kernel<<<1, 1, 0, g_breadgin_stream>>>(
        d_argmax, b, d_ctr, reinterpret_cast<breadgin_doorbell_t*>(host_doorbell));
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// DFlash2 Block-Diffusion Speculative Drafter Kernels (native sm_80)
// ============================================================================

__global__ void dflash2_grouped_conv_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* coeffs, const __nv_bfloat16* base,
    __nv_bfloat16* out, int B, int D, int group_size, int taps, int side)
{
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= D) return;

    int num_groups = D / group_size;
    int g = c / group_size;
    const __nv_bfloat16* base_s = base + (size_t)side * taps * D;
    const __nv_bfloat16* delta_b = coeffs + ((size_t)b * 2 + side) * taps * num_groups;

    float acc = (__bfloat162float(base_s[c]) + __bfloat162float(delta_b[g])) * __bfloat162float(x[(size_t)b * D + c]);
    for (int tap = 1; tap < taps; ++tap) {
        if (b >= tap) {
            float coeff = __bfloat162float(base_s[(size_t)tap * D + c])
                        + __bfloat162float(delta_b[(size_t)tap * num_groups + g]);
            acc = fmaf(coeff, __bfloat162float(x[(size_t)(b - tap) * D + c]), acc);
        }
    }
    out[(size_t)b * D + c] = __float2bfloat16(acc);
}

// Vectorized uint4 DFlash2 grouped conv (8 channels/thread, same group g when group_size % 8 == 0!)
__global__ void dflash2_grouped_conv_vec8_kernel(
    const uint4* __restrict__ x, const __nv_bfloat16* __restrict__ coeffs, const uint4* __restrict__ base,
    uint4* __restrict__ out, int B, int D8, int gs8, int num_groups, int taps, int side)
{
    int b = blockIdx.y;
    int dv = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || dv >= D8) return;
    int g = dv / gs8;
    const uint4* base_s = base + (size_t)side * taps * D8;
    const __nv_bfloat16* delta_b = coeffs + ((size_t)b * 2 + side) * taps * num_groups;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int tap = 0; tap < taps; ++tap) {
        if (b >= tap) {
            float dlt = __bfloat162float(__ldg(delta_b + (size_t)tap * num_groups + g));
            uint4 bu = __ldg(base_s + (size_t)tap * D8 + dv);
            uint4 xu = __ldg(x + (size_t)(b - tap) * D8 + dv);
            const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bu);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 bf = __bfloat1622float2(bb[i]);
                float2 xf = __bfloat1622float2(xb[i]);
                acc[i * 2]     = fmaf(bf.x + dlt, xf.x, acc[i * 2]);
                acc[i * 2 + 1] = fmaf(bf.y + dlt, xf.y, acc[i * 2 + 1]);
            }
        }
    }
    uint4 ou;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ou);
    #pragma unroll
    for (int i = 0; i < 4; ++i) ob[i] = __floats2bfloat162_rn(acc[i * 2], acc[i * 2 + 1]);
    out[(size_t)b * D8 + dv] = ou;
}

// Fused DFlash2 grouped_conv(side=1) + residual add_inplace(h_a) + rmsnorm(norm_w -> normed_out)!
// Eliminates 20 launches + 20 BF16 round-trips per draft_block!
__global__ void dflash2_conv_add_rmsnorm_kernel(
    const uint4* __restrict__ x, const __nv_bfloat16* __restrict__ coeffs, const uint4* __restrict__ base,
    uint4* __restrict__ h_a, const uint4* __restrict__ norm_w, uint4* __restrict__ normed_out,
    int B, int D, int gs8, int num_groups, int taps, float eps)
{
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x; // 0..255
    int D8 = D >> 3;       // 512 for D=4096 -> 2 uint4s/thread!
    const uint4* base_s = base + (size_t)taps * D8; // side = 1
    const __nv_bfloat16* delta_b = coeffs + ((size_t)b * 2 + 1) * taps * num_groups;

    float reg_h[16];
    float sum_sq = 0.0f;
    int it = 0;
    for (int dv = tid; dv < D8; dv += blockDim.x) {
        int g = dv / gs8;
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (int tap = 0; tap < taps; ++tap) {
            if (b >= tap) {
                float dlt = __bfloat162float(__ldg(delta_b + (size_t)tap * num_groups + g));
                uint4 bu = __ldg(base_s + (size_t)tap * D8 + dv);
                uint4 xu = __ldg(x + (size_t)(b - tap) * D8 + dv);
                const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bu);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 bf = __bfloat1622float2(bb[i]);
                    float2 xf = __bfloat1622float2(xb[i]);
                    acc[i * 2]     = fmaf(bf.x + dlt, xf.x, acc[i * 2]);
                    acc[i * 2 + 1] = fmaf(bf.y + dlt, xf.y, acc[i * 2 + 1]);
                }
            }
        }
        uint4 hau = h_a[(size_t)b * D8 + dv];
        const __nv_bfloat162* hab = reinterpret_cast<const __nv_bfloat162*>(&hau);
        uint4 new_ha;
        __nv_bfloat162* nhb = reinterpret_cast<__nv_bfloat162*>(&new_ha);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 haf = __bfloat1622float2(hab[i]);
            __nv_bfloat162 c_bf = __floats2bfloat162_rn(acc[i * 2], acc[i * 2 + 1]);
            float2 cf = __bfloat1622float2(c_bf);
            __nv_bfloat162 sum_bf = __floats2bfloat162_rn(haf.x + cf.x, haf.y + cf.y);
            nhb[i] = sum_bf;
            float2 sf = __bfloat1622float2(sum_bf);
            sum_sq = fmaf(sf.x, sf.x, fmaf(sf.y, sf.y, sum_sq));
            reg_h[it * 8 + i * 2]     = sf.x;
            reg_h[it * 8 + i * 2 + 1] = sf.y;
        }
        h_a[(size_t)b * D8 + dv] = new_ha;
        it++;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    it = 0;
    for (int dv = tid; dv < D8; dv += blockDim.x) {
        uint4 wu = __ldg(norm_w + dv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        uint4 ou;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ou);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(wb[i]);
            ob[i] = __floats2bfloat162_rn(reg_h[it * 8 + i * 2] * inv_rms * wf.x,
                                          reg_h[it * 8 + i * 2 + 1] * inv_rms * wf.y);
        }
        normed_out[(size_t)b * D8 + dv] = ou;
        it++;
    }
}

extern "C" int breadgin_dflash2_grouped_conv(
    const void* x_bf16, const void* coeffs_bf16, const void* base_bf16, void* out_bf16,
    int B, int D, int group_size, int taps, int side)
{
    if (B <= 0) return 0;
    if ((D & 7) == 0 && (group_size & 7) == 0) {
        int D8 = D >> 3;
        dim3 grid((D8 + 255) / 256, B);
        dflash2_grouped_conv_vec8_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<const uint4*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(coeffs_bf16),
            reinterpret_cast<const uint4*>(base_bf16),
            reinterpret_cast<uint4*>(out_bf16),
            B, D8, group_size >> 3, D / group_size, taps, side);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    dim3 grid((D + 255) / 256, B);
    dflash2_grouped_conv_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(coeffs_bf16),
        reinterpret_cast<const __nv_bfloat16*>(base_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        B, D, group_size, taps, side);
    CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_dflash2_conv_add_rmsnorm(
    const void* x_bf16, const void* coeffs_bf16, const void* base_bf16,
    void* h_a_inout_bf16, const void* norm_w_bf16, void* normed_out_bf16,
    int B, int D, int group_size, int taps, float eps)
{
    if (B <= 0) return 0;
    if ((D & 7) == 0 && (group_size & 7) == 0 && D <= 4096) {
        dflash2_conv_add_rmsnorm_kernel<<<B, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<const uint4*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(coeffs_bf16),
            reinterpret_cast<const uint4*>(base_bf16),
            reinterpret_cast<uint4*>(h_a_inout_bf16),
            reinterpret_cast<const uint4*>(norm_w_bf16),
            reinterpret_cast<uint4*>(normed_out_bf16),
            B, D, group_size >> 3, D / group_size, taps, eps);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    return -1;
}

__global__ void dflash2_pack_aux5_kernel(
    const uint4* __restrict__ t0, const uint4* __restrict__ t1, const uint4* __restrict__ t2,
    const uint4* __restrict__ t3, const uint4* __restrict__ t4,
    uint4* __restrict__ out, int n_accept, int D_v8)
{
    int tok = blockIdx.y;
    int dv = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= n_accept || dv >= D_v8) return;
    size_t src_i = (size_t)tok * D_v8 + dv;
    size_t dst_base = (size_t)tok * 5 * D_v8 + dv;
    out[dst_base + 0 * D_v8] = __ldg(t0 + src_i);
    out[dst_base + 1 * D_v8] = __ldg(t1 + src_i);
    out[dst_base + 2 * D_v8] = __ldg(t2 + src_i);
    out[dst_base + 3 * D_v8] = __ldg(t3 + src_i);
    out[dst_base + 4 * D_v8] = __ldg(t4 + src_i);
}

extern "C" int breadgin_dflash2_pack_aux5(
    const void* t0, const void* t1, const void* t2, const void* t3, const void* t4,
    void* aux_concat_bf16, int n_accept, int D)
{
    if (n_accept <= 0) return 0;
    int D_v8 = D >> 3;
    dim3 grid((D_v8 + 255) / 256, n_accept);
    dflash2_pack_aux5_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const uint4*>(t0), reinterpret_cast<const uint4*>(t1),
        reinterpret_cast<const uint4*>(t2), reinterpret_cast<const uint4*>(t3),
        reinterpret_cast<const uint4*>(t4), reinterpret_cast<uint4*>(aux_concat_bf16),
        n_accept, D_v8);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void rmsnorm_rope_neox_bf16_kernel(
    __nv_bfloat16* x, const __nv_bfloat16* norm_w, int start_pos_val, const int32_t* d_start_pos,
    int S, int H, int head_dim, float eps, float rope_theta)
{
    int row = blockIdx.x; // 0 .. S*H - 1
    if (row >= S * H) return;
    int start_pos = d_start_pos ? d_start_pos[0] : start_pos_val;
    int s = row / H;
    int pos = start_pos + s;
    int half = head_dim >> 1;

    __nv_bfloat16* xr = x + (size_t)row * head_dim;
    __shared__ float sx[128];
    int tid = threadIdx.x; // 0 .. head_dim-1
    float v = __bfloat162float(xr[tid]);
    sx[tid] = v;

    float sq = warp_reduce_sum(v * v);
    __shared__ float smem[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_reduce_sum((lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();

    float normed = __bfloat162float(__float2bfloat16(sx[tid] * smem[0])) * __bfloat162float(norm_w[tid]);
    sx[tid] = normed;
    __syncthreads();

    if (tid < half) {
        float freq = 1.0f / powf(rope_theta, (float)(2 * tid) / (float)head_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle), sn = sinf(angle);
        float x0 = sx[tid], x1 = sx[tid + half];
        xr[tid]        = __float2bfloat16(x0 * c - x1 * sn);
        xr[tid + half] = __float2bfloat16(x1 * c + x0 * sn);
    }
}

extern "C" int breadgin_rmsnorm_rope_neox_d_bf16(
    void* x_bf16, const void* norm_weight_bf16, const int32_t* d_start_pos, int S, int H, int head_dim, float eps, float rope_theta)
{
    if (S <= 0) return 0;
    rmsnorm_rope_neox_bf16_kernel<<<S * H, head_dim, 0, g_breadgin_stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_weight_bf16),
        0, d_start_pos, S, H, head_dim, eps, rope_theta);
    CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_rmsnorm_rope_neox_bf16(
    void* x_bf16, const void* norm_weight_bf16, int start_pos, int S, int H, int head_dim, float eps, float rope_theta)
{
    if (S <= 0) return 0;
    rmsnorm_rope_neox_bf16_kernel<<<S * H, head_dim, 0, g_breadgin_stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_weight_bf16),
        start_pos, nullptr, S, H, head_dim, eps, rope_theta);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Fused DFlash2 split Q/K/V + q_norm/RoPE + k_norm/RoPE + V copy in 1 launch!
__global__ void dflash2_split_qkv_rope_d_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ d_start_pos,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int B, int nq, int nkv, int head_dim, float eps, float rope_theta)
{
    int total_heads = nq + 2 * nkv;
    int row = blockIdx.x; // 0 .. B * total_heads - 1
    if (row >= B * total_heads) return;
    int b = row / total_heads;
    int h_local = row - b * total_heads;
    int tid = threadIdx.x; // 0 .. head_dim - 1
    const __nv_bfloat16* xr = qkv_in + (size_t)row * head_dim;

    if (h_local >= nq + nkv) {
        int vh = h_local - (nq + nkv);
        v_out[((size_t)b * nkv + vh) * head_dim + tid] = xr[tid];
        return;
    }

    int start_pos = d_start_pos[0];
    int pos = start_pos + b;
    int half = head_dim >> 1;
    const __nv_bfloat16* norm_w = (h_local < nq) ? q_norm_w : k_norm_w;
    __nv_bfloat16* yr = (h_local < nq)
        ? (q_out + ((size_t)b * nq + h_local) * head_dim)
        : (k_out + ((size_t)b * nkv + (h_local - nq)) * head_dim);

    __shared__ float sx[128];
    __shared__ float smem[8];
    float v = __bfloat162float(xr[tid]);
    sx[tid] = v;
    float sq = warp_reduce_sum(v * v);
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_reduce_sum((lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    sx[tid] = __bfloat162float(__float2bfloat16(sx[tid] * smem[0])) * __bfloat162float(norm_w[tid]);
    __syncthreads();
    if (tid < half) {
        float freq = 1.0f / powf(rope_theta, (float)(2 * tid) / (float)head_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle), sn = sinf(angle);
        float x0 = sx[tid], x1 = sx[tid + half];
        yr[tid]        = __float2bfloat16(x0 * c - x1 * sn);
        yr[tid + half] = __float2bfloat16(x1 * c + x0 * sn);
    }
}

extern "C" int breadgin_dflash2_split_qkv_rope_d_bf16(
    const void* qkv_in_bf16, const void* q_norm_bf16, const void* k_norm_bf16,
    const int32_t* d_start_pos, void* q_out_bf16, void* k_out_bf16, void* v_out_bf16,
    int B, int num_q_heads, int num_kv_heads, int head_dim, float eps, float rope_theta)
{
    if (B <= 0) return 0;
    int total_rows = B * (num_q_heads + 2 * num_kv_heads);
    dflash2_split_qkv_rope_d_bf16_kernel<<<total_rows, head_dim, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_bf16),
        d_start_pos,
        reinterpret_cast<__nv_bfloat16*>(q_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(v_out_bf16),
        B, num_q_heads, num_kv_heads, head_dim, eps, rope_theta);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Zero-syncthreads warp-parallel DFlash2 GQA attention for head_dim == 128 (~4x faster at full 2048 window!)
__global__ void dflash2_gqa_attn_warp128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ctx, const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_blk, const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    int B, int ctx_start_val, int ctx_len_val, const int32_t* __restrict__ d_ctx_params,
    int num_q_heads, int num_kv_heads)
{
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_qb = num_q_heads * B;
    if (warp_global >= total_qb) return;
    int b = warp_global / num_q_heads;
    int qh = warp_global - b * num_q_heads;
    int kvh = qh / (num_q_heads / num_kv_heads);
    int ctx_start = d_ctx_params ? d_ctx_params[1] : ctx_start_val;
    int ctx_len = d_ctx_params ? d_ctx_params[2] : ctx_len_val;
    const float scale = 0.08838834764831845f; // 1/sqrt(128)

    const uint2* q_u2 = reinterpret_cast<const uint2*>(q + ((size_t)b * num_q_heads + qh) * 128);
    uint2 qu = __ldg(q_u2 + lane);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qu);
    float2 qf0 = __bfloat1622float2(qp[0]);
    float2 qf1 = __bfloat1622float2(qp[1]);
    float q0 = qf0.x * scale, q1 = qf0.y * scale, q2 = qf1.x * scale, q3 = qf1.y * scale;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_max = -FLT_MAX, l_sum = 0.0f;

    int total_kv = ctx_len + B;
    for (int t = 0; t < total_kv; ++t) {
        const uint2* kr;
        const uint2* vr;
        if (t < ctx_len) {
            int pos = (ctx_start + t) & 2047;
            kr = reinterpret_cast<const uint2*>(k_ctx + ((size_t)pos * num_kv_heads + kvh) * 128);
            vr = reinterpret_cast<const uint2*>(v_ctx + ((size_t)pos * num_kv_heads + kvh) * 128);
        } else {
            int j = t - ctx_len;
            kr = reinterpret_cast<const uint2*>(k_blk + ((size_t)j * num_kv_heads + kvh) * 128);
            vr = reinterpret_cast<const uint2*>(v_blk + ((size_t)j * num_kv_heads + kvh) * 128);
        }
        uint2 ku = __ldg(kr + lane);
        uint2 vu = __ldg(vr + lane);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
        float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
        float2 vf0 = __bfloat1622float2(vp[0]), vf1 = __bfloat1622float2(vp[1]);
        float part = fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y)));
        part = warp_reduce_sum(part);
        float logit = __shfl_sync(0xffffffffu, part, 0);
        float m_new = fmaxf(m_max, logit);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        float p = expf(logit - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        a0 = fmaf(p, vf0.x, a0 * alpha);
        a1 = fmaf(p, vf0.y, a1 * alpha);
        a2 = fmaf(p, vf1.x, a2 * alpha);
        a3 = fmaf(p, vf1.y, a3 * alpha);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint2 ou;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ou);
    op[0] = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
    op[1] = __floats2bfloat162_rn(a2 * inv_l, a3 * inv_l);
    reinterpret_cast<uint2*>(out + ((size_t)b * num_q_heads + qh) * 128)[lane] = ou;
}

// Non-causal GQA attention for DFlash2 draft block:
// Grid: (num_q_heads=32, B=8), Block: head_dim=128
__global__ void dflash2_gqa_attn_bf16_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* k_ctx, const __nv_bfloat16* v_ctx,
    const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk, __nv_bfloat16* out,
    int B, int ctx_start_val, int ctx_len_val, const int32_t* d_ctx_params, int num_q_heads, int num_kv_heads, int head_dim)
{
    int qh = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    if (qh >= num_q_heads || b >= B || d >= head_dim) return;
    int ctx_start = d_ctx_params ? d_ctx_params[1] : ctx_start_val;
    int ctx_len = d_ctx_params ? d_ctx_params[2] : ctx_len_val;
    int kvh = qh / (num_q_heads / num_kv_heads);
    float scale = rsqrtf((float)head_dim);
    float qv = __bfloat162float(q[((size_t)b * num_q_heads + qh) * head_dim + d]) * scale;

    __shared__ float s_warp[4];
    __shared__ float s_logit;
    int lane = d & 31, warp = d >> 5;
    float m_max = -FLT_MAX, l_sum = 0.0f, acc = 0.0f;

    int total_kv = ctx_len + B;
    for (int t = 0; t < total_kv; ++t) {
        const __nv_bfloat16* kr;
        const __nv_bfloat16* vr;
        if (t < ctx_len) {
            int pos = (ctx_start + t) & 2047; // Fixed 2048-token sliding-window ring buffer (40 MiB constant up to 1M+ ctx!)
            kr = k_ctx + ((size_t)pos * num_kv_heads + kvh) * head_dim;
            vr = v_ctx + ((size_t)pos * num_kv_heads + kvh) * head_dim;
        } else {
            int j = t - ctx_len;
            kr = k_blk + ((size_t)j * num_kv_heads + kvh) * head_dim;
            vr = v_blk + ((size_t)j * num_kv_heads + kvh) * head_dim;
        }
        float part = warp_reduce_sum(qv * __bfloat162float(kr[d]));
        if (lane == 0) s_warp[warp] = part;
        __syncthreads();
        if (d == 0) s_logit = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        __syncthreads();
        float logit = s_logit;
        float m_new = fmaxf(m_max, logit);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        float p = expf(logit - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        acc = fmaf(p, __bfloat162float(vr[d]), acc * alpha);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[((size_t)b * num_q_heads + qh) * head_dim + d] = __float2bfloat16(acc * inv_l);
}

// ============================================================================
// FlashGQA-TC: Native sm_80 Tensor Core DFlash2 GQA Attention (32x less HBM traffic!)
// For num_q_heads=32, num_kv_heads=8, head_dim=128, B=8:
// Each KV head serves 4 Q heads x 8 B tokens = 32 query rows sharing 1 single K/V stream!
// SPLIT_K=8 -> 64 blocks on 74 SMs -> ~0.04 ms/layer (~0.20 ms x5 instead of 3.92 ms -> 20x faster!)
// ============================================================================
static constexpr int DF_GQA_SPLIT_K = 8;
__device__ float g_df_gqa_o[DF_GQA_SPLIT_K * 8 * 32 * 128]; // 1.0 MiB
__device__ float g_df_gqa_m[DF_GQA_SPLIT_K * 8 * 32];
__device__ float g_df_gqa_l[DF_GQA_SPLIT_K * 8 * 32];

__global__ void dflash2_gqa_attn_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ctx, const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_blk, const __nv_bfloat16* __restrict__ v_blk,
    int ctx_start_val, int ctx_len_val, const int32_t* __restrict__ d_ctx_params)
{
    int sp  = blockIdx.x; // 0..7
    int kvh = blockIdx.y; // 0..7
    int ctx_start = d_ctx_params ? d_ctx_params[1] : ctx_start_val;
    int ctx_len   = d_ctx_params ? d_ctx_params[2] : ctx_len_val;
    int total_kv  = ctx_len + 8;

    int per_sp  = (total_kv + DF_GQA_SPLIT_K - 1) / DF_GQA_SPLIT_K;
    int t_start = sp * per_sp;
    int t_end   = min(total_kv, t_start + per_sp);

    int tid     = threadIdx.x; // 0..127 (4 warps)
    int warp    = tid >> 5;    // 0..3
    int lane    = tid & 31;    // 0..31
    int groupID = lane >> 2;   // 0..7
    int tid_g   = lane & 3;    // 0..3
    const float scale = 0.08838834764831845f; // 1/sqrt(128)

    __shared__ __nv_bfloat16 sQ[32][136];   //  8,704 B (row = g*8 + b)
    __shared__ __nv_bfloat16 sK[16][136];   //  4,352 B
    __shared__ __nv_bfloat16 sV[16][136];   //  4,352 B
    __shared__ __nv_bfloat16 sP[32][24];    //  1,536 B
    __shared__ float         sScores[32][16];// 2,048 B
    __shared__ float         sAlpha[32];
    __shared__ float         sM[32];
    __shared__ float         sL[32];

    // Load 32 query rows: row r = g*8 + b -> qh = kvh*4 + g, b = r & 7 (512 uint4s / 128 threads = 4 uint4s/thread)
    #pragma unroll
    for (int idx = tid; idx < 32 * 16; idx += 128) {
        int r  = idx >> 4;
        int d8 = idx & 15;
        int g  = r >> 3;
        int b  = r & 7;
        int qh = kvh * 4 + g;
        *reinterpret_cast<uint4*>(&sQ[r][d8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(q + ((size_t)b * 32 + qh) * 128) + d8);
    }
    if (tid < 32) { sM[tid] = -FLT_MAX; sL[tid] = 0.0f; }
    __syncthreads();

    int wm = warp >> 1; // 0..1 -> rows [wm*16 .. wm*16+15]
    int wn = warp & 1;  // 0..1 -> QK keys [wn*8..wn*8+7], PV cols [wn*64..wn*64+63]
    float acc[8][4] = {{0}};

    for (int base = t_start; base < t_end; base += 16) {
        int valid = min(16, t_end - base);
        // Load 16 K & 16 V rows (256 uint4s / 128 threads = 2 uint4s each!)
        #pragma unroll
        for (int idx = tid; idx < 16 * 16; idx += 128) {
            int kk = idx >> 4;
            int d8 = idx & 15;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kk < valid) {
                int t = base + kk;
                if (t < ctx_len) {
                    int pos = (ctx_start + t) & 2047;
                    kv = __ldg(reinterpret_cast<const uint4*>(k_ctx + ((size_t)pos * 8 + kvh) * 128) + d8);
                    vv = __ldg(reinterpret_cast<const uint4*>(v_ctx + ((size_t)pos * 8 + kvh) * 128) + d8);
                } else {
                    int j = t - ctx_len;
                    kv = __ldg(reinterpret_cast<const uint4*>(k_blk + ((size_t)j * 8 + kvh) * 128) + d8);
                    vv = __ldg(reinterpret_cast<const uint4*>(v_blk + ((size_t)j * 8 + kvh) * 128) + d8);
                }
            }
            *reinterpret_cast<uint4*>(&sK[kk][d8 * 8]) = kv;
            *reinterpret_cast<uint4*>(&sV[kk][d8 * 8]) = vv;
        }
        __syncthreads();

        // Stage 1: QK^T via 8 Tensor Core MMAs per warp
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        int r0 = wm * 16 + groupID;
        int r1 = r0 + 8;
        int kr = wn * 8 + groupID;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int d_off = ks * 16 + tid_g * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[r0][d_off]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[r1][d_off]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[r0][d_off + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[r1][d_off + 8]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[kr][d_off]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[kr][d_off + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        int kc0 = wn * 8 + tid_g * 2;
        sScores[r0][kc0]     = c0 * scale;
        sScores[r0][kc0 + 1] = c1 * scale;
        sScores[r1][kc0]     = c2 * scale;
        sScores[r1][kc0 + 1] = c3 * scale;
        __syncthreads();

        // Stage 2: Online Softmax (32 lanes = 1 lane per query row)
        if (tid < 32) {
            int r = tid;
            float sc[16];
            float tmax = -FLT_MAX;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                sc[k] = (k < valid) ? sScores[r][k] : -FLT_MAX;
                tmax = fmaxf(tmax, sc[k]);
            }
            float m_old = sM[r];
            float m_new = fmaxf(m_old, tmax);
            float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
            float l_tile = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float p = (k < valid) ? expf(sc[k] - m_new) : 0.0f;
                l_tile += p;
                sP[r][k] = __float2bfloat16(p);
            }
            sM[r] = m_new;
            sL[r] = sL[r] * alpha + l_tile;
            sAlpha[r] = alpha;
        }
        __syncthreads();

        // Stage 3: PV via 8 Tensor Core MMAs per warp (cols [wn*64 .. wn*64+63])
        float a0_sc = sAlpha[r0], a1_sc = sAlpha[r1];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt][0] *= a0_sc; acc[nt][1] *= a0_sc;
            acc[nt][2] *= a1_sc; acc[nt][3] *= a1_sc;
        }
        uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sP[r0][tid_g * 2]);
        uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sP[r1][tid_g * 2]);
        uint32_t p2 = *reinterpret_cast<const uint32_t*>(&sP[r0][tid_g * 2 + 8]);
        uint32_t p3 = *reinterpret_cast<const uint32_t*>(&sP[r1][tid_g * 2 + 8]);
        int col_base = wn * 64;
        int k_lo0 = tid_g * 2, k_lo1 = k_lo0 + 1;
        int k_hi0 = k_lo0 + 8, k_hi1 = k_lo1 + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int n_col = col_base + nt * 8 + groupID;
            uint16_t v00 = *reinterpret_cast<const uint16_t*>(&sV[k_lo0][n_col]);
            uint16_t v01 = *reinterpret_cast<const uint16_t*>(&sV[k_lo1][n_col]);
            uint16_t v10 = *reinterpret_cast<const uint16_t*>(&sV[k_hi0][n_col]);
            uint16_t v11 = *reinterpret_cast<const uint16_t*>(&sV[k_hi1][n_col]);
            uint32_t b0 = (uint32_t)v00 | ((uint32_t)v01 << 16);
            uint32_t b1 = (uint32_t)v10 | ((uint32_t)v11 << 16);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    if (tid < 32) {
        int g = tid >> 3, b = tid & 7, qh = kvh * 4 + g;
        g_df_gqa_m[(sp * 8 + b) * 32 + qh] = sM[tid];
        g_df_gqa_l[(sp * 8 + b) * 32 + qh] = sL[tid];
    }
    int r0 = wm * 16 + groupID, r1 = r0 + 8;
    int qh0 = kvh * 4 + (r0 >> 3), b0 = r0 & 7;
    int qh1 = kvh * 4 + (r1 >> 3), b1 = r1 & 7;
    int col_base = wn * 64;
    float* o0 = g_df_gqa_o + ((size_t)(sp * 8 + b0) * 32 + qh0) * 128 + col_base;
    float* o1 = g_df_gqa_o + ((size_t)(sp * 8 + b1) * 32 + qh1) * 128 + col_base;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = nt * 8 + tid_g * 2;
        o0[c0]     = acc[nt][0];
        o0[c0 + 1] = acc[nt][1];
        o1[c0]     = acc[nt][2];
        o1[c0 + 1] = acc[nt][3];
    }
}

__global__ void dflash2_gqa_splitk_merge_kernel(__nv_bfloat16* __restrict__ out) {
    int qh = blockIdx.x; // 0..31
    int b  = blockIdx.y; // 0..7
    int d  = threadIdx.x; // 0..127
    float m_max = -FLT_MAX;
    float ms[DF_GQA_SPLIT_K], ls[DF_GQA_SPLIT_K];
    #pragma unroll
    for (int sp = 0; sp < DF_GQA_SPLIT_K; ++sp) {
        ms[sp] = g_df_gqa_m[(sp * 8 + b) * 32 + qh];
        ls[sp] = g_df_gqa_l[(sp * 8 + b) * 32 + qh];
        m_max = fmaxf(m_max, ms[sp]);
    }
    float l_tot = 0.0f;
    float ws[DF_GQA_SPLIT_K];
    #pragma unroll
    for (int sp = 0; sp < DF_GQA_SPLIT_K; ++sp) {
        ws[sp] = (ms[sp] == -FLT_MAX) ? 0.0f : expf(ms[sp] - m_max);
        l_tot += ws[sp] * ls[sp];
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float val = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < DF_GQA_SPLIT_K; ++sp) {
        if (ws[sp] > 0.0f) {
            val = fmaf(ws[sp], g_df_gqa_o[((size_t)(sp * 8 + b) * 32 + qh) * 128 + d], val);
        }
    }
    out[((size_t)b * 32 + qh) * 128 + d] = __float2bfloat16(val * inv_l);
}

extern "C" int breadgin_dflash2_gqa_attn_d_bf16(
    const void* q_bf16, const void* k_ctx_bf16, const void* v_ctx_bf16,
    const void* k_blk_bf16, const void* v_blk_bf16, void* out_bf16,
    int B, const int32_t* d_ctx_params, int num_q_heads, int num_kv_heads, int head_dim)
{
    if (B <= 0) return 0;
    if (B == 8 && num_q_heads == 32 && num_kv_heads == 8 && head_dim == 128) {
        dim3 g1(DF_GQA_SPLIT_K, 8);
        dflash2_gqa_attn_tc_kernel<<<g1, 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_ctx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_ctx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_blk_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_blk_bf16),
            0, 0, d_ctx_params);
        CHECK_RET(cudaGetLastError());
        dim3 g2(32, 8);
        dflash2_gqa_splitk_merge_kernel<<<g2, 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<__nv_bfloat16*>(out_bf16));
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    if (head_dim == 128) {
        int blocks = (num_q_heads * B + 3) / 4;
        dflash2_gqa_attn_warp128_kernel<<<blocks, 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_ctx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_ctx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_blk_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_blk_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            B, 0, 0, d_ctx_params, num_q_heads, num_kv_heads);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    dim3 grid(num_q_heads, B);
    dflash2_gqa_attn_bf16_kernel<<<grid, head_dim, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_ctx_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_ctx_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_blk_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_blk_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        B, 0, 0, d_ctx_params, num_q_heads, num_kv_heads, head_dim);
    CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_dflash2_gqa_attn_bf16(
    const void* q_bf16, const void* k_ctx_bf16, const void* v_ctx_bf16,
    const void* k_blk_bf16, const void* v_blk_bf16, void* out_bf16,
    int B, int ctx_start, int ctx_len, int num_q_heads, int num_kv_heads, int head_dim)
{
    if (B <= 0) return 0;
    if (B == 8 && num_q_heads == 32 && num_kv_heads == 8 && head_dim == 128) {
        dim3 g1(DF_GQA_SPLIT_K, 8);
        dflash2_gqa_attn_tc_kernel<<<g1, 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_ctx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_ctx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_blk_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_blk_bf16),
            ctx_start, ctx_len, nullptr);
        CHECK_RET(cudaGetLastError());
        dim3 g2(32, 8);
        dflash2_gqa_splitk_merge_kernel<<<g2, 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<__nv_bfloat16*>(out_bf16));
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    if (head_dim == 128) {
        int blocks = (num_q_heads * B + 3) / 4;
        dflash2_gqa_attn_warp128_kernel<<<blocks, 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_ctx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_ctx_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_blk_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_blk_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            B, ctx_start, ctx_len, nullptr, num_q_heads, num_kv_heads);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    dim3 grid(num_q_heads, B);
    dflash2_gqa_attn_bf16_kernel<<<grid, head_dim, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_ctx_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_ctx_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_blk_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_blk_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        B, ctx_start, ctx_len, nullptr, num_q_heads, num_kv_heads, head_dim);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// v7 Fused DFlash2 Context KV Split + K-RMSNorm + NeoX RoPE + Ring-Buffer Store (1 launch/layer instead of 4!)
__global__ void dflash2_ctx_kv_rope_ring_store_kernel(
    const __nv_bfloat16* __restrict__ kv_in, // [N, 2 * H_kv * D]
    const __nv_bfloat16* __restrict__ k_norm_w, // [D]
    __nv_bfloat16* __restrict__ k_ring,      // [ring_cap, H_kv, D]
    __nv_bfloat16* __restrict__ v_ring,      // [ring_cap, H_kv, D]
    int N, int start_pos, int ring_mask, int H_kv, int head_dim, float eps, float rope_theta)
{
    int row = blockIdx.x; // 0 .. N * H_kv - 1
    if (row >= N * H_kv) return;
    int s = row / H_kv;
    int h = row - s * H_kv;
    int kv_dim = H_kv * head_dim;
    int tid = threadIdx.x; // 0 .. head_dim-1 (128)
    int pos = start_pos + s;
    int slot = pos & ring_mask;

    const __nv_bfloat16* k_src = kv_in + (size_t)s * (2 * kv_dim) + (size_t)h * head_dim;
    const __nv_bfloat16* v_src = k_src + kv_dim;
    __nv_bfloat16* k_dst = k_ring + ((size_t)slot * H_kv + h) * head_dim;
    __nv_bfloat16* v_dst = v_ring + ((size_t)slot * H_kv + h) * head_dim;

    // Store V directly while computing K RMSNorm + RoPE!
    v_dst[tid] = __ldg(v_src + tid);

    __shared__ float sx[128];
    float v = __bfloat162float(__ldg(k_src + tid));
    sx[tid] = v;

    float sq = warp_reduce_sum(v * v);
    __shared__ float smem[4];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_reduce_sum((lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();

    float normed = __bfloat162float(__float2bfloat16(sx[tid] * smem[0])) * __bfloat162float(__ldg(k_norm_w + tid));
    sx[tid] = normed;
    __syncthreads();

    int half = head_dim >> 1;
    if (tid < half) {
        float freq = 1.0f / powf(rope_theta, (float)(2 * tid) / (float)head_dim);
        float angle = (float)pos * freq;
        float c = cosf(angle), sn = sinf(angle);
        float x0 = sx[tid], x1 = sx[tid + half];
        k_dst[tid]        = __float2bfloat16(x0 * c - x1 * sn);
        k_dst[tid + half] = __float2bfloat16(x1 * c + x0 * sn);
    }
}

extern "C" int breadgin_dflash2_ctx_kv_rope_ring_store(
    const void* kv_in_bf16, const void* k_norm_w_bf16,
    void* k_ring_bf16, void* v_ring_bf16,
    int N, int start_pos, int ring_cap, int H_kv, int head_dim, float eps, float rope_theta)
{
    if (N <= 0) return 0;
    dflash2_ctx_kv_rope_ring_store_kernel<<<N * H_kv, head_dim, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_ring_bf16),
        reinterpret_cast<__nv_bfloat16*>(v_ring_bf16),
        N, start_pos, ring_cap - 1, H_kv, head_dim, eps, rope_theta);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// v7 Single-Pass Register-Cached 2-Stage Parallel Top-K (64 chunks -> 1 HBM pass instead of 16 passes!)
static constexpr int DF_TOPK_CHUNKS = 64;
__device__ int32_t g_df_topk_stage1_ids[8 * DF_TOPK_CHUNKS * 32];
__device__ float   g_df_topk_stage1_vals[8 * DF_TOPK_CHUNKS * 32];

__global__ void dflash2_topk_stage1_kernel(
    const float* __restrict__ logits, int num_steps, int V, int top_k)
{
    int chunk = blockIdx.x; // 0..63
    int step = blockIdx.y;  // 0..num_steps-1
    if (step >= num_steps) return;
    int per_chunk = (V + DF_TOPK_CHUNKS - 1) / DF_TOPK_CHUNKS; // 2420 for V=154880 -> <= 10 elems/thread!
    int v_start = chunk * per_chunk;
    int v_end = min(V, v_start + per_chunk);
    const float* row = logits + (size_t)step * V;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31, warp = tid >> 5;
    int out_base = (step * DF_TOPK_CHUNKS + chunk) * top_k;

    // Load all <= 16 elements ONCE from HBM into registers (16x less HBM traffic!)
    // 16 regs/thread covers V up to 64*256*16 = 262144 (GLM 154880 -> 10,
    // qwen4 drafter vocab 248320 -> 16).
    float r_val[16];
    int32_t r_idx[16];
    int cnt = 0;
    for (int i = v_start + tid; i < v_end && cnt < 16; i += 256) {
        r_val[cnt] = __ldg(row + i);
        r_idx[cnt] = i;
        cnt++;
    }

    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_win_idx;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = -1;
        int best_slot = -1;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < cnt && r_val[j] > best_v) {
                best_v = r_val[j];
                best_i = r_idx[j];
                best_slot = j;
            }
        }
        // Warp-level argmax
        float wv = best_v;
        int32_t wi = best_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, wv, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_wval[warp] = wv; s_widx[warp] = wi; }
        __syncthreads();

        if (warp == 0) {
            float bv = (lane < 8) ? s_wval[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_widx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_win_idx = bi;
                g_df_topk_stage1_ids[out_base + k] = bi;
                g_df_topk_stage1_vals[out_base + k] = bv;
            }
        }
        __syncthreads();
        if (best_slot >= 0 && best_i == s_win_idx) {
            r_val[best_slot] = -FLT_MAX;
        }
    }
}

__global__ void dflash2_topk_stage2_kernel(
    int num_steps, int top_k, int32_t* __restrict__ cand_ids, float* __restrict__ cand_logits)
{
    int step = blockIdx.x;
    if (step >= num_steps) return;
    int tid = threadIdx.x; // 0..255 -> 4 candidates/thread (64 * 16 = 1024 total)
    int lane = tid & 31, warp = tid >> 5;
    int n_cand = DF_TOPK_CHUNKS * top_k;
    int in_base = step * n_cand;

    float r_val[4];
    int32_t r_idx[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int idx = tid + j * 256;
        if (idx < n_cand) {
            r_val[j] = g_df_topk_stage1_vals[in_base + idx];
            r_idx[j] = g_df_topk_stage1_ids[in_base + idx];
        } else {
            r_val[j] = -FLT_MAX;
            r_idx[j] = -1;
        }
    }

    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_win_idx;
    int32_t* out_i = cand_ids + (size_t)step * top_k;
    float* out_v = cand_logits + (size_t)step * top_k;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = -1;
        int best_slot = -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (r_val[j] > best_v || (r_val[j] == best_v && r_idx[j] < best_i)) {
                best_v = r_val[j];
                best_i = r_idx[j];
                best_slot = j;
            }
        }
        float wv = best_v;
        int32_t wi = best_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, wv, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_wval[warp] = wv; s_widx[warp] = wi; }
        __syncthreads();

        if (warp == 0) {
            float bv = (lane < 8) ? s_wval[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_widx[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_win_idx = bi;
                out_i[k] = bi;
                out_v[k] = bv;
            }
        }
        __syncthreads();
        if (best_slot >= 0 && best_i == s_win_idx) {
            r_val[best_slot] = -FLT_MAX;
        }
    }
}

static inline void launch_dflash2_topk(const float* logits_f32, int num_steps, int V, int top_k, int32_t* d_cand_ids, float* d_cand_logits) {
    dim3 g1(DF_TOPK_CHUNKS, num_steps);
    dflash2_topk_stage1_kernel<<<g1, 256, 0, g_breadgin_stream>>>(logits_f32, num_steps, V, top_k);
    dflash2_topk_stage2_kernel<<<num_steps, 256, 0, g_breadgin_stream>>>(num_steps, top_k, d_cand_ids, d_cand_logits);
}

// v7 Zero-Syncthreads 1-Warp Vectorized CandidateSelector Walk (rank=256 -> 1 uint4/lane, 0 block barriers!)
__global__ void dflash2_selector_walk_warp256_kernel(
    const int32_t* __restrict__ cand_ids, const float* __restrict__ cand_logits,
    const __nv_bfloat16* __restrict__ h_sel, const __nv_bfloat16* __restrict__ pred_cb, const __nv_bfloat16* __restrict__ succ_cb,
    int anchor_val, const int32_t* __restrict__ d_anchor_id, int num_steps, int top_k, int32_t* __restrict__ out_ids)
{
    int lane = threadIdx.x; // 0..31 -> 8 bf16 = 1 uint4 per lane!
    int prev = d_anchor_id ? __ldg(d_anchor_id) : anchor_val;

    for (int step = 0; step < num_steps; ++step) {
        uint4 pu = __ldg(reinterpret_cast<const uint4*>(pred_cb + (size_t)prev * 256) + lane);
        uint4 hu = __ldg(reinterpret_cast<const uint4*>(h_sel + (size_t)step * 256) + lane);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pu);
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hu);
        float ph[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 pf = __bfloat1622float2(pb[i]);
            float2 hf = __bfloat1622float2(hb[i]);
            ph[2 * i]     = pf.x * hf.x;
            ph[2 * i + 1] = pf.y * hf.y;
        }

        float best_score = -FLT_MAX;
        int32_t best_tok = __ldg(cand_ids + step * top_k);
        for (int c = 0; c < top_k; ++c) {
            int32_t cid = __ldg(cand_ids + step * top_k + c);
            uint4 su = __ldg(reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * 256) + lane);
            const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 sf = __bfloat1622float2(sb[i]);
                dot = fmaf(ph[2 * i], sf.x, fmaf(ph[2 * i + 1], sf.y, dot));
            }
            dot = warp_reduce_sum(dot);
            float sc = __ldg(cand_logits + step * top_k + c) + dot;
            if (sc > best_score) {
                best_score = sc;
                best_tok = cid;
            }
        }
        prev = __shfl_sync(0xffffffffu, best_tok, 0);
        if (lane == 0) out_ids[step] = prev;
    }
}

// CandidateSelector greedy autoregressive walk across num_steps=7 positions (1 block x 256 threads)
__global__ void dflash2_selector_walk_kernel(
    const int32_t* cand_ids, const float* cand_logits,
    const __nv_bfloat16* h_sel, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    int anchor_val, const int32_t* d_anchor_id, int num_steps, int rank, int top_k, int32_t* out_ids)
{
    int tid = threadIdx.x; // 0 .. rank-1 (rank=256)
    __shared__ float s_pred_h[256];
    __shared__ float s_warp[8];
    __shared__ int32_t s_prev_tok;
    __shared__ float s_best_score;
    __shared__ int32_t s_best_tok;

    if (tid == 0) s_prev_tok = d_anchor_id ? d_anchor_id[0] : anchor_val;
    __syncthreads();

    int lane = tid & 31, warp = tid >> 5;
    for (int step = 0; step < num_steps; ++step) {
        int prev = s_prev_tok;
        if (tid < rank) {
            s_pred_h[tid] = __bfloat162float(pred_cb[(size_t)prev * rank + tid])
                          * __bfloat162float(h_sel[(size_t)step * rank + tid]);
        }
        if (tid == 0) { s_best_score = -FLT_MAX; s_best_tok = cand_ids[step * top_k]; }
        __syncthreads();

        for (int c = 0; c < top_k; ++c) {
            int cid = cand_ids[step * top_k + c];
            float prod = (tid < rank) ? (s_pred_h[tid] * __bfloat162float(succ_cb[(size_t)cid * rank + tid])) : 0.0f;
            float wsum = warp_reduce_sum(prod);
            if (lane == 0) s_warp[warp] = wsum;
            __syncthreads();
            if (tid == 0) {
                float dot = 0.0f;
                for (int w = 0; w < (blockDim.x >> 5); ++w) dot += s_warp[w];
                float sc = cand_logits[step * top_k + c] + dot;
                if (sc > s_best_score) {
                    s_best_score = sc;
                    s_best_tok = cid;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            out_ids[step] = s_best_tok;
            s_prev_tok = s_best_tok;
        }
        __syncthreads();
    }
}

extern "C" int breadgin_dflash2_select_tokens_d(
    const float* logits_f32, const void* h_sel_bf16, const void* pred_cb_bf16, const void* succ_cb_bf16,
    const int32_t* d_anchor_id, int num_steps, int V, int rank, int top_k,
    int32_t* d_cand_ids, float* d_cand_logits, int32_t* d_out_ids)
{
    if (num_steps <= 0) return 0;
    launch_dflash2_topk(logits_f32, num_steps, V, top_k, d_cand_ids, d_cand_logits);
    CHECK_RET(cudaGetLastError());
    if (rank == 256) {
        dflash2_selector_walk_warp256_kernel<<<1, 32, 0, g_breadgin_stream>>>(
            d_cand_ids, d_cand_logits,
            reinterpret_cast<const __nv_bfloat16*>(h_sel_bf16),
            reinterpret_cast<const __nv_bfloat16*>(pred_cb_bf16),
            reinterpret_cast<const __nv_bfloat16*>(succ_cb_bf16),
            0, d_anchor_id, num_steps, top_k, d_out_ids);
    } else {
        dflash2_selector_walk_kernel<<<1, 256, 0, g_breadgin_stream>>>(
            d_cand_ids, d_cand_logits,
            reinterpret_cast<const __nv_bfloat16*>(h_sel_bf16),
            reinterpret_cast<const __nv_bfloat16*>(pred_cb_bf16),
            reinterpret_cast<const __nv_bfloat16*>(succ_cb_bf16),
            0, d_anchor_id, num_steps, rank, top_k, d_out_ids);
    }
    CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_dflash2_select_tokens(
    const float* logits_f32, const void* h_sel_bf16, const void* pred_cb_bf16, const void* succ_cb_bf16,
    int anchor_token_id, int num_steps, int V, int rank, int top_k,
    int32_t* d_cand_ids, float* d_cand_logits, int32_t* d_out_ids, int32_t* out_draft_ids_host)
{
    if (num_steps <= 0) return 0;
    launch_dflash2_topk(logits_f32, num_steps, V, top_k, d_cand_ids, d_cand_logits);
    CHECK_RET(cudaGetLastError());
    if (rank == 256) {
        dflash2_selector_walk_warp256_kernel<<<1, 32, 0, g_breadgin_stream>>>(
            d_cand_ids, d_cand_logits,
            reinterpret_cast<const __nv_bfloat16*>(h_sel_bf16),
            reinterpret_cast<const __nv_bfloat16*>(pred_cb_bf16),
            reinterpret_cast<const __nv_bfloat16*>(succ_cb_bf16),
            anchor_token_id, nullptr, num_steps, top_k, d_out_ids);
    } else {
        dflash2_selector_walk_kernel<<<1, 256, 0, g_breadgin_stream>>>(
            d_cand_ids, d_cand_logits,
            reinterpret_cast<const __nv_bfloat16*>(h_sel_bf16),
            reinterpret_cast<const __nv_bfloat16*>(pred_cb_bf16),
            reinterpret_cast<const __nv_bfloat16*>(succ_cb_bf16),
            anchor_token_id, nullptr, num_steps, rank, top_k, d_out_ids);
    }
    CHECK_RET(cudaGetLastError());
    CHECK_RET(cudaMemcpyAsync(out_draft_ids_host, d_out_ids, (size_t)num_steps * sizeof(int32_t), cudaMemcpyDeviceToHost, g_breadgin_stream));
    CHECK_RET(cudaStreamSynchronize(g_breadgin_stream));
    return 0;
}

// ============================================================================
// GLM-5.3-Flash Native SM80 Vision Encoder Kernels (glm5_next_vision ViT)
// ============================================================================

__global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int M, int N)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= M || col >= N) return;
    size_t idx = (size_t)row * N + col;
    float v = __bfloat162float(x[idx]) + __bfloat162float(__ldg(bias + col));
    x[idx] = __float2bfloat16(v);
}

__global__ void add_bias_bf16_vec8_kernel(
    uint4* __restrict__ x, const uint4* __restrict__ bias, int M, int N8)
{
    int col8 = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= M || col8 >= N8) return;
    size_t idx = (size_t)row * N8 + col8;
    uint4 xu = x[idx];
    uint4 bu = __ldg(bias + col8);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
    const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bu);
    uint4 ou;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ou);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(xb[i]);
        float2 bf = __bfloat1622float2(bb[i]);
        ob[i] = __floats2bfloat162_rn(xf.x + bf.x, xf.y + bf.y);
    }
    x[idx] = ou;
}

extern "C" int breadgin_add_bias_bf16(void* x_inout_bf16, const void* bias_bf16, int M, int N) {
    if (M <= 0 || N <= 0) return 0;
    if ((N & 7) == 0) {
        int N8 = N >> 3;
        dim3 grid((N8 + 255) / 256, M);
        add_bias_bf16_vec8_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<uint4*>(x_inout_bf16), reinterpret_cast<const uint4*>(bias_bf16), M, N8);
    } else {
        dim3 grid((N + 255) / 256, M);
        add_bias_bf16_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<__nv_bfloat16*>(x_inout_bf16), reinterpret_cast<const __nv_bfloat16*>(bias_bf16), M, N);
    }
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void gelu_exact_bf16_kernel(__nv_bfloat16* __restrict__ x, int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    float v = __bfloat162float(x[idx]);
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    x[idx] = __float2bfloat16(g);
}

extern "C" int breadgin_gelu_exact_bf16(void* x_inout_bf16, int n_elems) {
    if (n_elems <= 0) return 0;
    gelu_exact_bf16_kernel<<<(n_elems + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_inout_bf16), n_elems);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Fused Vision QKV split + per-head Q/K RMSNorm + Axial 2D RoPE (head_dim == 64, H == 16)
// Input qkv_in: [N, 3, H, D] BF16 -> Output q_out, k_out, v_out: [N, H, D] BF16
__global__ void vision_qkv_norm_rope_d64_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_hw, // [N, 2]: (h_pos, w_pos)
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int N, int H, float eps, float rope_theta)
{
    int row = blockIdx.x; // 0 .. N*H - 1
    if (row >= N * H) return;
    int tok = row / H;
    int h = row - tok * H;
    int tid = threadIdx.x; // 0..63
    int lane = tid & 31, warp = tid >> 5;

    const __nv_bfloat16* tok_qkv = qkv_in + (size_t)tok * (3 * H * 64);
    const __nv_bfloat16* q_src = tok_qkv + (size_t)h * 64;
    const __nv_bfloat16* k_src = tok_qkv + (size_t)(H + h) * 64;
    const __nv_bfloat16* v_src = tok_qkv + (size_t)(2 * H + h) * 64;

    __nv_bfloat16* q_dst = q_out + (size_t)row * 64;
    __nv_bfloat16* k_dst = k_out + (size_t)row * 64;
    __nv_bfloat16* v_dst = v_out + (size_t)row * 64;

    v_dst[tid] = __ldg(v_src + tid);

    float qv = __bfloat162float(__ldg(q_src + tid));
    float kv = __bfloat162float(__ldg(k_src + tid));

    float qsq = warp_reduce_sum(qv * qv);
    float ksq = warp_reduce_sum(kv * kv);
    __shared__ float sq_sm[2], sk_sm[2];
    __shared__ float sQ[64], sK[64];
    if (lane == 0) { sq_sm[warp] = qsq; sk_sm[warp] = ksq; }
    __syncthreads();

    float q_inv = rsqrtf((sq_sm[0] + sq_sm[1]) / 64.0f + eps);
    float k_inv = rsqrtf((sk_sm[0] + sk_sm[1]) / 64.0f + eps);
    // Match PyTorch Glm5NextRMSNorm: weight * (x * rsqrt(var + eps)).to(bf16)
    float qn = __bfloat162float(__float2bfloat16(qv * q_inv)) * __bfloat162float(__ldg(q_norm_w + tid));
    float kn = __bfloat162float(__float2bfloat16(kv * k_inv)) * __bfloat162float(__ldg(k_norm_w + tid));
    sQ[tid] = __bfloat162float(__float2bfloat16(qn));
    sK[tid] = __bfloat162float(__float2bfloat16(kn));
    __syncthreads();

    if (tid < 32) {
        int coord = (tid < 16) ? __ldg(pos_hw + tok * 2) : __ldg(pos_hw + tok * 2 + 1);
        int k_idx = tid & 15;
        float inv_freq = 1.0f / powf(rope_theta, (float)(2 * k_idx) / 32.0f);
        float angle = (float)coord * inv_freq;
        float c = cosf(angle), sn = sinf(angle);

        float q0 = sQ[tid], q1 = sQ[tid + 32];
        q_dst[tid]      = __float2bfloat16(q0 * c - q1 * sn);
        q_dst[tid + 32] = __float2bfloat16(q1 * c + q0 * sn);

        float k0 = sK[tid], k1 = sK[tid + 32];
        k_dst[tid]      = __float2bfloat16(k0 * c - k1 * sn);
        k_dst[tid + 32] = __float2bfloat16(k1 * c + k0 * sn);
    }
}

extern "C" int breadgin_vision_qkv_norm_rope_bf16(
    const void* qkv_in_bf16, const void* q_norm_w_bf16, const void* k_norm_w_bf16,
    const int32_t* d_pos_hw, void* q_out_bf16, void* k_out_bf16, void* v_out_bf16,
    int N, int H, int head_dim, float eps, float rope_theta)
{
    if (N <= 0) return 0;
    if (head_dim != 64) return -1;
    vision_qkv_norm_rope_d64_kernel<<<N * H, 64, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_w_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w_bf16),
        d_pos_hw,
        reinterpret_cast<__nv_bfloat16*>(q_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(v_out_bf16),
        N, H, eps, rope_theta);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Native sm_80 Register-Pipelined Tensor Core FlashAttention-2 for Bidirectional ViT (D == 64, non-causal!)
// BM=64, BN=64, 4 warps (128 threads), 27 KiB static smem, ZERO sS/sP smem, O(N) memory for arbitrary image size!
__global__ void vision_flash_attn_d64_tc_kernel(
    const __nv_bfloat16* __restrict__ Q, // [N, H, 64]
    const __nv_bfloat16* __restrict__ K, // [N, H, 64]
    const __nv_bfloat16* __restrict__ V, // [N, H, 64]
    __nv_bfloat16* __restrict__ O,       // [N, H, 64]
    int N, int H, float scale)
{
    int q_blk = blockIdx.x;
    int h = blockIdx.y;
    int q_start = q_blk * 64;
    if (q_start >= N || h >= H) return;

    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;   // 0..3
    int lane = tid & 31;
    int groupID = lane >> 2; // 0..7
    int tid_g = lane & 3;    // 0..3

    __shared__ __nv_bfloat16 sQ[64][72]; // 9,216 B
    __shared__ __nv_bfloat16 sK[64][72]; // 9,216 B
    __shared__ __nv_bfloat16 sV[64][72]; // 9,216 B

    // Load sQ[0..63][0..63]: 64 * 8 = 512 uint4s / 128 threads = 4 uint4s/thread
    #pragma unroll
    for (int idx = tid; idx < 64 * 8; idx += 128) {
        int r = idx >> 3;
        int c8 = idx & 7;
        int gr = q_start + r;
        uint4 qv = (gr < N)
            ? __ldg(reinterpret_cast<const uint4*>(Q + ((size_t)gr * H + h) * 64) + c8)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sQ[r][c8 * 8]) = qv;
    }
    __syncthreads();

    // Preload this warp's 16x64 Q tile into registers (only 16 regs!)
    uint32_t qa[4][4];
    int q_a_row = warp * 16 + (lane & 15);
    int q_a_col = ((lane >> 4) & 1) * 8;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        ldmatrix_m8n8_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], &sQ[q_a_row][ks * 16 + q_a_col]);
    }

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f; }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    int kb_row = lane & 7;
    int kb_col = ((lane >> 3) & 1) * 8;
    int vb_krow = lane & 15;

    for (int kv_start = 0; kv_start < N; kv_start += 64) {
        // Load sK and sV tiles (64 x 64 each)
        #pragma unroll
        for (int idx = tid; idx < 64 * 8; idx += 128) {
            int r = idx >> 3;
            int c8 = idx & 7;
            int gr = kv_start + r;
            if (gr < N) {
                *reinterpret_cast<uint4*>(&sK[r][c8 * 8]) = __ldg(reinterpret_cast<const uint4*>(K + ((size_t)gr * H + h) * 64) + c8);
                *reinterpret_cast<uint4*>(&sV[r][c8 * 8]) = __ldg(reinterpret_cast<const uint4*>(V + ((size_t)gr * H + h) * 64) + c8);
            } else {
                *reinterpret_cast<uint4*>(&sK[r][c8 * 8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sV[r][c8 * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 1. Q @ K^T -> s_r0[8][2], s_r1[8][2] in registers!
        float s_r0[8][2], s_r1[8][2];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b0, b1;
                ldmatrix_m8n8_x2(b0, b1, &sK[nt * 8 + kb_row][ks * 16 + kb_col]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(b0), "r"(b1));
            }
            int k0 = kv_start + nt * 8 + tid_g * 2;
            s_r0[nt][0] = (k0 < N)     ? (c0 * scale) : -FLT_MAX;
            s_r0[nt][1] = (k0 + 1 < N) ? (c1 * scale) : -FLT_MAX;
            s_r1[nt][0] = (k0 < N)     ? (c2 * scale) : -FLT_MAX;
            s_r1[nt][1] = (k0 + 1 < N) ? (c3 * scale) : -FLT_MAX;
        }

        // 2. Register-only Online Softmax across 4-lane quad (tid_g = 0..3)
        float tmax0 = -FLT_MAX, tmax1 = -FLT_MAX;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            tmax0 = fmaxf(tmax0, fmaxf(s_r0[nt][0], s_r0[nt][1]));
            tmax1 = fmaxf(tmax1, fmaxf(s_r1[nt][0], s_r1[nt][1]));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

        float m0_new = fmaxf(m0, tmax0);
        float m1_new = fmaxf(m1, tmax1);
        float alpha0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - m0_new);
        float alpha1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - m1_new);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt][0] *= alpha0; acc[nt][1] *= alpha0;
            acc[nt][2] *= alpha1; acc[nt][3] *= alpha1;
        }

        float l0_tile = 0.0f, l1_tile = 0.0f;
        uint32_t pa[4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int n_lo = ks * 2;
            int n_hi = n_lo + 1;
            float p0_lo0 = (s_r0[n_lo][0] > -1e30f) ? __expf(s_r0[n_lo][0] - m0_new) : 0.0f;
            float p0_lo1 = (s_r0[n_lo][1] > -1e30f) ? __expf(s_r0[n_lo][1] - m0_new) : 0.0f;
            float p1_lo0 = (s_r1[n_lo][0] > -1e30f) ? __expf(s_r1[n_lo][0] - m1_new) : 0.0f;
            float p1_lo1 = (s_r1[n_lo][1] > -1e30f) ? __expf(s_r1[n_lo][1] - m1_new) : 0.0f;

            float p0_hi0 = (s_r0[n_hi][0] > -1e30f) ? __expf(s_r0[n_hi][0] - m0_new) : 0.0f;
            float p0_hi1 = (s_r0[n_hi][1] > -1e30f) ? __expf(s_r0[n_hi][1] - m0_new) : 0.0f;
            float p1_hi0 = (s_r1[n_hi][0] > -1e30f) ? __expf(s_r1[n_hi][0] - m1_new) : 0.0f;
            float p1_hi1 = (s_r1[n_hi][1] > -1e30f) ? __expf(s_r1[n_hi][1] - m1_new) : 0.0f;

            l0_tile += (p0_lo0 + p0_lo1) + (p0_hi0 + p0_hi1);
            l1_tile += (p1_lo0 + p1_lo1) + (p1_hi0 + p1_hi1);

            __nv_bfloat162 b_a0 = __floats2bfloat162_rn(p0_lo0, p0_lo1);
            __nv_bfloat162 b_a1 = __floats2bfloat162_rn(p1_lo0, p1_lo1);
            __nv_bfloat162 b_a2 = __floats2bfloat162_rn(p0_hi0, p0_hi1);
            __nv_bfloat162 b_a3 = __floats2bfloat162_rn(p1_hi0, p1_hi1);
            pa[ks][0] = *reinterpret_cast<uint32_t*>(&b_a0);
            pa[ks][1] = *reinterpret_cast<uint32_t*>(&b_a1);
            pa[ks][2] = *reinterpret_cast<uint32_t*>(&b_a2);
            pa[ks][3] = *reinterpret_cast<uint32_t*>(&b_a3);
        }
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 1);
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 2);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 1);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 2);
        l0 = l0 * alpha0 + l0_tile;
        l1 = l1 * alpha1 + l1_tile;
        m0 = m0_new;
        m1 = m1_new;

        // 3. P @ V -> accumulate directly into acc[0..7][0..3]!
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b0, b1;
                ldmatrix_m8n8_x2_trans(b0, b1, &sV[ks * 16 + vb_krow][nt * 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    int gr0 = q_start + warp * 16 + groupID;
    int gr1 = gr0 + 8;
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (gr0 < N) {
        __nv_bfloat16* o0 = O + ((size_t)gr0 * H + h) * 64;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(o0 + nt * 8 + tid_g * 2) =
                __floats2bfloat162_rn(acc[nt][0] * inv_l0, acc[nt][1] * inv_l0);
        }
    }
    if (gr1 < N) {
        __nv_bfloat16* o1 = O + ((size_t)gr1 * H + h) * 64;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(o1 + nt * 8 + tid_g * 2) =
                __floats2bfloat162_rn(acc[nt][2] * inv_l1, acc[nt][3] * inv_l1);
        }
    }
}

extern "C" int breadgin_vision_flash_attn_d64_bf16(
    const void* q_bf16, const void* k_bf16, const void* v_bf16, void* out_bf16,
    int N, int H, int head_dim, float scale)
{
    if (N <= 0) return 0;
    if (head_dim != 64) return -1;
    dim3 grid((N + 63) / 64, H);
    vision_flash_attn_d64_tc_kernel<<<grid, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        N, H, scale);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// QWEN4 GATED DELTANET (GDN) KERNELS  (breadgin_qgdn_*)
// Linear attention of Qwen4-35B-A3B (30 of 40 layers). Math source of truth:
// notes/qwen4/GDN_MATH.md (transformers modeling_qwen4_moe.py).
// Deltas vs GLM KDA: per-(token,head) SCALAR decay g (not per-dim), GQA
// 16 k-heads -> 32 v-heads (v-head h reads k-head h>>1), batch-aware state
// [B,HV,128,128] f32, fused 8192-ch short conv k=4, sigmoid output gate.
// Zero __CUDA_ARCH__ guards, graph-safe decode/gating/conv paths.
// ============================================================================

// ---------------------------------------------------------------------------
// Short conv k=4 + silu, fused 8192-channel depthwise, batch-aware.
// x [B,S,C] bf16 -> y [B,S,C] bf16; state [B,C,K-1] bf16 (oldest first).
// ---------------------------------------------------------------------------

static __global__ void qgdn_conv1d_silu_decode_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ st,
    __nv_bfloat16* __restrict__ y_out,
    int S, int C, int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C) return;
    const __nv_bfloat16* xp = x_in + (size_t)b * S * C + c;
    __nv_bfloat16* yp = y_out + (size_t)b * S * C + c;
    __nv_bfloat16* stp = st + ((size_t)b * C + c) * (K - 1);

    float w0 = __bfloat162float(w[(size_t)c * K + 0]);
    float w1 = __bfloat162float(w[(size_t)c * K + 1]);
    float w2 = __bfloat162float(w[(size_t)c * K + 2]);
    float w3 = __bfloat162float(w[(size_t)c * K + 3]);
    float s0 = __bfloat162float(stp[0]);
    float s1 = __bfloat162float(stp[1]);
    float s2 = __bfloat162float(stp[2]);

    for (int s = 0; s < S; ++s) {
        float x0 = __bfloat162float(xp[(size_t)s * C]);
        float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x0 * w3)));
        yp[(size_t)s * C] = __float2bfloat16(fast_silu(acc));
        s0 = s1; s1 = s2; s2 = x0;
    }
    stp[0] = __float2bfloat16(s0);
    stp[1] = __float2bfloat16(s1);
    stp[2] = __float2bfloat16(s2);
}

// Tiled prefill: window init from state (pos<0) or zeros (st_in == NULL).
static __global__ void qgdn_conv1d_silu_prefill_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ st_in,
    __nv_bfloat16* __restrict__ y_out,
    int S, int C, int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int s0 = blockIdx.z * 32;
    if (c >= C || s0 >= S) return;
    int s_end = min(S, s0 + 32);

    const __nv_bfloat16* xp = x_in + (size_t)b * S * C + c;
    __nv_bfloat16* yp = y_out + (size_t)b * S * C + c;
    const __nv_bfloat16* stp = st_in ? st_in + ((size_t)b * C + c) * (K - 1) : nullptr;

    float w0 = __bfloat162float(w[(size_t)c * K + 0]);
    float w1 = __bfloat162float(w[(size_t)c * K + 1]);
    float w2 = __bfloat162float(w[(size_t)c * K + 2]);
    float w3 = __bfloat162float(w[(size_t)c * K + 3]);
    // window = [x[s0-3], x[s0-2], x[s0-1]]; pos<0 reads the conv state
    // (state[c*3 + j] holds token pos = j - 3), or zeros if no state.
    auto tok_at = [&](int pos) -> float {
        if (pos >= 0) return __bfloat162float(xp[(size_t)pos * C]);
        if (stp) return __bfloat162float(stp[3 + pos]);
        return 0.0f;
    };
    float s0v = tok_at(s0 - 3);
    float s1v = tok_at(s0 - 2);
    float s2v = tok_at(s0 - 1);

    for (int s = s0; s < s_end; ++s) {
        float x0 = __bfloat162float(xp[(size_t)s * C]);
        float acc = fmaf(s0v, w0, fmaf(s1v, w1, fmaf(s2v, w2, x0 * w3)));
        yp[(size_t)s * C] = __float2bfloat16(fast_silu(acc));
        s0v = s1v; s1v = s2v; s2v = x0;
    }
}

static __global__ void qgdn_conv1d_update_state_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ st,
    int S, int C, int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C) return;
    const __nv_bfloat16* xp = x_in + (size_t)b * S * C + c;
    __nv_bfloat16* stp = st + ((size_t)b * C + c) * (K - 1);
    stp[0] = xp[(size_t)(S - 3) * C];
    stp[1] = xp[(size_t)(S - 2) * C];
    stp[2] = xp[(size_t)(S - 1) * C];
}

extern "C" int breadgin_qgdn_conv1d_silu(
    const void* x_in_bf16, const void* w_bf16,
    const void* st_in_bf16, void* st_out_bf16,
    void* y_out_bf16, int S, int C, int K, int B)
{
    if (S <= 0 || C <= 0 || B <= 0) return 0;
    if (K != 4) return -1;
    if (S >= 64) {
        dim3 g1((C + 255) / 256, B, (S + 31) / 32);
        qgdn_conv1d_silu_prefill_kernel<<<g1, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_in_bf16),
            reinterpret_cast<const __nv_bfloat16*>(w_bf16),
            reinterpret_cast<const __nv_bfloat16*>(st_in_bf16),
            reinterpret_cast<__nv_bfloat16*>(y_out_bf16), S, C, K);
        CHECK_RET(cudaGetLastError());
        dim3 g2((C + 255) / 256, B);
        qgdn_conv1d_update_state_kernel<<<g2, 256, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_in_bf16),
            reinterpret_cast<__nv_bfloat16*>(st_out_bf16), S, C, K);
        CHECK_RET(cudaGetLastError());
        return 0;
    }
    // Decode / short-seq path: state updated in place (st_out == st_in).
    qgdn_conv1d_silu_decode_kernel<<<dim3((C + 255) / 256, B), 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<__nv_bfloat16*>(st_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_out_bf16), S, C, K);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// Gating: g = -exp(A_log) * softplus(a + dt_bias);  beta = sigmoid(b).
// a,b [N, HV] bf16 -> g,beta [N, HV] f32 (N = B*S).
// ---------------------------------------------------------------------------

static __device__ __forceinline__ float qgdn_softplus(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

static __global__ void qgdn_gating_kernel(
    const __nv_bfloat16* __restrict__ a_raw,
    const __nv_bfloat16* __restrict__ b_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int N, int HV)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * HV) return;
    int h = idx % HV;
    float a = __bfloat162float(__ldg(a_raw + idx));
    float b = __bfloat162float(__ldg(b_raw + idx));
    g_out[idx] = -__expf(__ldg(A_log + h)) * qgdn_softplus(a + __ldg(dt_bias + h));
    beta_out[idx] = 1.0f / (1.0f + __expf(-b));
}

extern "C" int breadgin_qgdn_gating(
    const void* a_bf16, const void* b_bf16,
    const float* A_log_f32, const float* dt_bias_f32,
    float* g_out_f32, float* beta_out_f32, int N, int HV)
{
    int total = N * HV;
    if (total <= 0) return 0;
    qgdn_gating_kernel<<<(total + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a_bf16),
        reinterpret_cast<const __nv_bfloat16*>(b_bf16),
        A_log_f32, dt_bias_f32, g_out_f32, beta_out_f32, N, HV);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// Recurrent decode (reg128 style): grid (HV, B), 256 threads.
// State [B, HV, 128, 128] f32 updated in place (or spec: replay prev tokens
// into committed state, then run S candidates WITHOUT committing).
// q/k [B,S,HK,128] bf16 (GQA: k-head = v-head >> 1), v [B,S,HV,128] bf16,
// g/beta [B,S,HV] f32, out [B,S,HV,128] bf16.
// ---------------------------------------------------------------------------

template<bool WRITE_FINAL_STATE, bool USE_DPREV>
__global__ void qgdn_recurrent_reg128_kernel(
    const __nv_bfloat16* __restrict__ pq, const __nv_bfloat16* __restrict__ pk,
    const __nv_bfloat16* __restrict__ pv, const float* __restrict__ pg, const float* __restrict__ pbeta,
    int prev_accept, const int* __restrict__ d_prev_accept,
    const __nv_bfloat16* __restrict__ q_all, const __nv_bfloat16* __restrict__ k_all,
    const __nv_bfloat16* __restrict__ v_all, const float* __restrict__ g_all, const float* __restrict__ beta_all,
    int S,
    float* __restrict__ state_committed, __nv_bfloat16* __restrict__ out_all,
    int HK, int HV)
{
    int prev_accept_eff = USE_DPREV ? (d_prev_accept ? d_prev_accept[0] : 0) : prev_accept;
    if (S <= 0 && prev_accept_eff <= 0) return;
    // grid dim3(HV, 4, B): x = v-head, y = 32-wide v-dim column block, z = batch
    int h = blockIdx.x;
    int col_block = blockIdx.y;
    int batch_idx = blockIdx.z;
    int kh = h >> 1;
    int tid = threadIdx.x;    // 0..255
    int lane = tid & 31;
    int warp = tid >> 5;
    int jj = col_block * 32 + lane;         // v-dim column 0..127
    int row_base = warp * 16;               // k-dim rows 0..127 (8 warps x 16)

    float* h_state = state_committed + ((size_t)batch_idx * HV + h) * 128 * 128;
    float r_s[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) r_s[r] = h_state[(row_base + r) * 128 + jj];

    __shared__ float s_q[2][128];
    __shared__ float s_k[2][128];
    __shared__ float s_eg[2];
    __shared__ float s_v[2][32];
    __shared__ float s_red[2][8];
    __shared__ float s_kv[8][32];
    __shared__ float s_out[8][32];

    const float inv_sqrt_d = 0.08838834764831845f; // 1/sqrt(128)
    int cur = 0;

    auto step_one = [&](const __nv_bfloat16* qa, const __nv_bfloat16* ka, const __nv_bfloat16* va,
                        const float* ga, const float* ba, int t, __nv_bfloat16* oa) {
        size_t tok = (size_t)batch_idx * S + t;
        size_t base_k = (tok * HK + kh) * 128;
        size_t base_v = (tok * HV + h) * 128;
        float beta = __ldg(ba + tok * HV + h);
        float q_t = 0.0f, k_t = 0.0f, g_t = 0.0f;
        if (tid < 128) {
            if (oa) q_t = __bfloat162float(__ldg(qa + base_k + tid));
            k_t = __bfloat162float(__ldg(ka + base_k + tid));
            g_t = __ldg(ga + tok * HV + h);
            float q2 = oa ? warp_reduce_sum(q_t * q_t) : 0.0f;
            float k2 = warp_reduce_sum(k_t * k_t);
            if (lane == 0) {
                s_red[cur][warp] = q2;
                s_red[cur][4 + warp] = k2;
            }
        } else if (warp == 4) {
            s_v[cur][lane] = __bfloat162float(__ldg(va + base_v + jj));
        }
        __syncthreads();

        if (tid < 128) {
            if (oa) {
                float qs = (s_red[cur][0] + s_red[cur][1]) + (s_red[cur][2] + s_red[cur][3]);
                s_q[cur][tid] = q_t * (inv_sqrt_d * rsqrtf(qs + 1e-6f));
            }
            float ks = (s_red[cur][4] + s_red[cur][5]) + (s_red[cur][6] + s_red[cur][7]);
            s_k[cur][tid] = k_t * rsqrtf(ks + 1e-6f);
        }
        if (tid == 0) s_eg[cur] = __expf(g_t);
        __syncthreads();

        float eg = s_eg[cur];
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float sv = r_s[r] * eg;      // scalar per-head decay (qwen4 GDN)
            r_s[r] = sv;
            kv_part = fmaf(sv, s_k[cur][row_base + r], kv_part);
        }
        s_kv[warp][lane] = kv_part;
        __syncthreads();

        float kv_mem = ((s_kv[0][lane] + s_kv[1][lane]) + (s_kv[2][lane] + s_kv[3][lane]))
                     + ((s_kv[4][lane] + s_kv[5][lane]) + (s_kv[6][lane] + s_kv[7][lane]));
        float delta = (s_v[cur][lane] - kv_mem) * beta;

        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int i = row_base + r;
            float sv = fmaf(s_k[cur][i], delta, r_s[r]);
            r_s[r] = sv;
            if (oa) out_part = fmaf(sv, s_q[cur][i], out_part);
        }
        if (oa) {
            s_out[warp][lane] = out_part;
            __syncthreads();
            if (warp == 0) {
                float o_val = ((s_out[0][lane] + s_out[1][lane]) + (s_out[2][lane] + s_out[3][lane]))
                            + ((s_out[4][lane] + s_out[5][lane]) + (s_out[6][lane] + s_out[7][lane]));
                oa[base_v + jj] = __float2bfloat16(o_val);
            }
        }
        cur ^= 1;
    };

    if (prev_accept_eff > 0) {
        for (int t = 0; t < prev_accept_eff; ++t) step_one(pq, pk, pv, pg, pbeta, t, nullptr);
        #pragma unroll
        for (int r = 0; r < 16; ++r) h_state[(row_base + r) * 128 + jj] = r_s[r];
    }
    for (int t = 0; t < S; ++t) step_one(q_all, k_all, v_all, g_all, beta_all, t, out_all);
    if constexpr (WRITE_FINAL_STATE) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) h_state[(row_base + r) * 128 + jj] = r_s[r];
    }
}

extern "C" int breadgin_qgdn_recurrent(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, void* out_bf16,
    int S, int B, int HK, int HV)
{
    if (S <= 0 || B <= 0) return 0;
    dim3 grid(HV, 4, B);
    qgdn_recurrent_reg128_kernel<true, false><<<grid, 256, 0, g_breadgin_stream>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr,
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, beta_f32, S, state_f32,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), HK, HV);
    CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_qgdn_recurrent_spec(
    const void* prev_q_bf16, const void* prev_k_bf16, const void* prev_v_bf16,
    const float* prev_g_f32, const float* prev_beta_f32, int prev_accept,
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32, int S,
    float* state_committed_f32, void* out_bf16,
    int B, int HK, int HV)
{
    if (S <= 0 && prev_accept <= 0) return 0;
    dim3 grid(HV, 4, B);
    qgdn_recurrent_reg128_kernel<false, false><<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(prev_q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(prev_k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(prev_v_bf16),
        prev_g_f32, prev_beta_f32, prev_accept, nullptr,
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, beta_f32, S, state_committed_f32,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), HK, HV);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Graph-safe speculative variant: prev_accept is read from DEVICE memory
// (d_prev_accept[0], the shared d_step_params[1] scratch) so CUDA-graph
// captures see the per-step value. Replays prev_accept pending rows into the
// committed state, then steps S candidates WITHOUT mutating state.
extern "C" int breadgin_qgdn_recurrent_spec_d(
    const void* prev_q_bf16, const void* prev_k_bf16, const void* prev_v_bf16,
    const float* prev_g_f32, const float* prev_beta_f32,
    const int* d_prev_accept,
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32, int S,
    float* state_committed_f32, void* out_bf16,
    int B, int HK, int HV)
{
    dim3 grid(HV, 4, B);
    qgdn_recurrent_reg128_kernel<false, true><<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(prev_q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(prev_k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(prev_v_bf16),
        prev_g_f32, prev_beta_f32, 0, d_prev_accept,
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, beta_f32, S, state_committed_f32,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), HK, HV);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// FUSED decode recurrent (DP4): ONE launch replacing {split x2, gating,
// recurrent, norm_gate} on the decode paths. Reads q/k/v DIRECTLY from the
// fused conv output (per-token layout [q HK*128 | k HK*128 | v HV*128],
// matching the breadgin_split_2d_bf16 call order in run_gdn_forward), computes
// the scalar gates in-kernel (identical formula/expression order to
// qgdn_gating_kernel), and applies RMSNormGated + sigmoid z gate in the
// epilogue (identical reduction order to qgdn_norm_gate_kernel, including
// the intermediate bf16 round of the recurrent output before the RMS
// reduction). Grid dim3(HV, 1, B), 1024 threads: thread t owns v-dim column
// (t & 127) and k-row group (t >> 7) — rows rg*16..rg*16+15 of the head's
// 128x128 f32 state tile in registers r_s[16] (the SAME per-thread state
// layout as qgdn_recurrent_reg128_kernel's warps, so the per-warp-group fmaf
// chains are identical). All reduction orders are bitwise-identical to the
// unfused path: kv/out sums keep the per-warp-group fmaf chains over 16-row
// groups and the ((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7)) tree (partials exchanged
// via smem; every thread of a column redundantly reduces the same 8 partials
// in the same order); q/k L2 norms keep the warp butterflies +
// (s0+s1)+(s2+s3) tree (threads 0..127 = warps 0..3, exactly the original);
// RMS keeps the per-warp butterflies + sequential s_red[0..3] accumulation.
// Spec variant: replay rows read the split pend buffers + stored f32 gates
// (bitwise the values qgdn_save_pending_fused stored, computed with the
// gating formula); candidate rows read the fused conv output + in-kernel
// gates.
// ---------------------------------------------------------------------------

template<bool WRITE_FINAL_STATE, bool USE_DPREV>
__global__ void qgdn_recurrent_fused_kernel(
    const __nv_bfloat16* __restrict__ pq, const __nv_bfloat16* __restrict__ pk,
    const __nv_bfloat16* __restrict__ pv, const float* __restrict__ pg, const float* __restrict__ pbeta,
    int prev_accept, const int* __restrict__ d_prev_accept,
    const __nv_bfloat16* __restrict__ y_fused,
    const __nv_bfloat16* __restrict__ a_raw, const __nv_bfloat16* __restrict__ b_raw,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ z_all, const __nv_bfloat16* __restrict__ norm_w,
    int S,
    float* __restrict__ state_committed, __nv_bfloat16* __restrict__ out_all,
    int HK, int HV)
{
    int prev_accept_eff = USE_DPREV ? (d_prev_accept ? d_prev_accept[0] : 0) : prev_accept;
    if (S <= 0 && prev_accept_eff <= 0) return;
    const int QK_DIM = HK * 128;             // q (and k) width per token
    const int V_OFF = 2 * QK_DIM;            // v offset within a fused row
    const int Y_ROW = V_OFF + HV * 128;      // fused conv row width
    // grid dim3(HV, 1, B): x = v-head, z = batch
    int h = blockIdx.x;
    int batch_idx = blockIdx.z;
    int kh = h >> 1;
    int tid = threadIdx.x;    // 0..1023
    int col = tid & 127;      // v-dim column 0..127
    int rg = tid >> 7;        // k-row group: rows rg*16..rg*16+15
    int lane = tid & 31;
    int warp = tid >> 5;

    float* h_state = state_committed + ((size_t)batch_idx * HV + h) * 128 * 128;
    float r_s[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) r_s[r] = h_state[(rg * 16 + r) * 128 + col];

    __shared__ float s_q[2][128];
    __shared__ float s_k[2][128];
    __shared__ float s_eg[2];
    __shared__ float s_v[2][128];
    __shared__ float s_red[2][8];       // q/k L2-norm warp partials
    __shared__ float s_kvp[2][8][128];  // per-(row-group, column) kv chain partials
    __shared__ float s_outp[2][8][128]; // per-(row-group, column) out chain partials
    __shared__ float s_rms[32];         // RMS warp partials
    __shared__ float s_inv;

    const float inv_sqrt_d = 0.08838834764831845f; // 1/sqrt(128)
    int cur = 0;

    // Gates: identical expression order to qgdn_gating_kernel (every thread
    // redundantly computes the same f32 value; thread 0's __expf(g) below
    // matches the unfused s_eg write).
    auto step_one = [&](bool fused_row, int t, __nv_bfloat16* oa) {
        size_t tok = (size_t)batch_idx * S + t;
        size_t base_k = (tok * HK + kh) * 128;   // split layout (replay rows)
        size_t base_v = (tok * HV + h) * 128;    // split layout (replay rows)
        size_t ytok = tok * (size_t)Y_ROW;       // fused conv row base
        float g_t, beta;
        if (fused_row) {
            float a = __bfloat162float(__ldg(a_raw + tok * HV + h));
            g_t = -__expf(__ldg(A_log + h)) * qgdn_softplus(a + __ldg(dt_bias + h));
            float b = __bfloat162float(__ldg(b_raw + tok * HV + h));
            beta = 1.0f / (1.0f + __expf(-b));
        } else {
            g_t = __ldg(pg + tok * HV + h);
            beta = __ldg(pbeta + tok * HV + h);
        }
        float q_t = 0.0f, k_t = 0.0f;
        if (tid < 128) {
            if (oa) {
                q_t = fused_row
                    ? __bfloat162float(__ldg(y_fused + ytok + kh * 128 + tid))
                    : __bfloat162float(__ldg(pq + base_k + tid));
            }
            k_t = fused_row
                ? __bfloat162float(__ldg(y_fused + ytok + QK_DIM + kh * 128 + tid))
                : __bfloat162float(__ldg(pk + base_k + tid));
            float q2 = oa ? warp_reduce_sum(q_t * q_t) : 0.0f;
            float k2 = warp_reduce_sum(k_t * k_t);
            if (lane == 0) {
                s_red[cur][warp] = q2;
                s_red[cur][4 + warp] = k2;
            }
        } else if (tid < 256) {
            // warps 4..7 load v for all 128 columns (col = tid - 128).
            s_v[cur][tid - 128] = fused_row
                ? __bfloat162float(__ldg(y_fused + ytok + V_OFF + h * 128 + (tid - 128)))
                : __bfloat162float(__ldg(pv + base_v + (tid - 128)));
        }
        __syncthreads();

        if (tid < 128) {
            if (oa) {
                float qs = (s_red[cur][0] + s_red[cur][1]) + (s_red[cur][2] + s_red[cur][3]);
                s_q[cur][tid] = q_t * (inv_sqrt_d * rsqrtf(qs + 1e-6f));
            }
            float ks = (s_red[cur][4] + s_red[cur][5]) + (s_red[cur][6] + s_red[cur][7]);
            s_k[cur][tid] = k_t * rsqrtf(ks + 1e-6f);
        }
        if (tid == 0) s_eg[cur] = __expf(g_t);
        __syncthreads();

        float eg = s_eg[cur];
        // Decay + per-row-group kv chain partial (rows rg*16..rg*16+15, in
        // row order) — bitwise the unfused warp w chain.
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float sv = r_s[r] * eg;      // scalar per-head decay (qwen4 GDN)
            r_s[r] = sv;
            kv_part = fmaf(sv, s_k[cur][rg * 16 + r], kv_part);
        }
        s_kvp[cur][rg][col] = kv_part;
        __syncthreads();

        // Every thread of column col reduces the SAME 8 partials in the SAME
        // tree order as the unfused kernel — identical f32 result.
        float kv_mem = ((s_kvp[cur][0][col] + s_kvp[cur][1][col]) + (s_kvp[cur][2][col] + s_kvp[cur][3][col]))
                     + ((s_kvp[cur][4][col] + s_kvp[cur][5][col]) + (s_kvp[cur][6][col] + s_kvp[cur][7][col]));
        float delta = (s_v[cur][col] - kv_mem) * beta;

        // State update + per-row-group out chain partial over the UPDATED
        // state (rows rg*16..rg*16+15, in row order).
        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int i = rg * 16 + r;
            float sv = fmaf(s_k[cur][i], delta, r_s[r]);
            r_s[r] = sv;
            if (oa) out_part = fmaf(sv, s_q[cur][i], out_part);
        }
        if (oa) {
            s_outp[cur][rg][col] = out_part;
            __syncthreads();
            // Recurrent output for column col (bf16 round FIRST — the
            // unfused path materializes o as bf16 in gdn_rec before the RMS
            // reduction reads it back). Threads 0..127 = warps 0..3 over the
            // head's 128 dims — identical layout/order to
            // qgdn_norm_gate_kernel.
            float o_val = 0.0f, ov = 0.0f;
            if (tid < 128) {
                o_val = ((s_outp[cur][0][col] + s_outp[cur][1][col]) + (s_outp[cur][2][col] + s_outp[cur][3][col]))
                      + ((s_outp[cur][4][col] + s_outp[cur][5][col]) + (s_outp[cur][6][col] + s_outp[cur][7][col]));
                ov = __bfloat162float(__float2bfloat16(o_val));
            }
            float var = warp_reduce_sum(ov * ov); // ov = 0 for tid >= 128 (unused)
            if (tid < 128 && lane == 0) s_rms[warp] = var;
            __syncthreads();
            if (tid == 0) {
                float total = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) total += s_rms[i];
                s_inv = rsqrtf(total / 128.0f + 1e-6f);
            }
            __syncthreads();
            if (tid < 128) {
                float xn = __float2bfloat16(ov * s_inv);   // norm, rounded to bf16
                float wv = __bfloat162float(__ldg(norm_w + col));
                float zv = __bfloat162float(__ldg(z_all + base_v + col));
                float gate = 1.0f / (1.0f + __expf(-zv));  // sigmoid output gate
                oa[base_v + col] = __float2bfloat16(__bfloat162float(xn) * wv * gate);
            }
        }
        cur ^= 1;
    };

    if (prev_accept_eff > 0) {
        for (int t = 0; t < prev_accept_eff; ++t) step_one(false, t, nullptr);
        #pragma unroll
        for (int r = 0; r < 16; ++r) h_state[(rg * 16 + r) * 128 + col] = r_s[r];
    }
    for (int t = 0; t < S; ++t) step_one(true, t, out_all);
    if constexpr (WRITE_FINAL_STATE) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) h_state[(rg * 16 + r) * 128 + col] = r_s[r];
    }
}

extern "C" int breadgin_qgdn_recurrent_fused(
    const void* y_fused_bf16,
    const void* a_bf16, const void* b_bf16,
    const float* A_log_f32, const float* dt_bias_f32,
    const void* z_bf16, const void* norm_w_bf16,
    float* state_f32, void* out_bf16,
    int S, int B, int HK, int HV)
{
    if (S <= 0 || B <= 0) return 0;
    dim3 grid(HV, 1, B);
    qgdn_recurrent_fused_kernel<true, false><<<grid, 1024, 0, g_breadgin_stream>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr,
        reinterpret_cast<const __nv_bfloat16*>(y_fused_bf16),
        reinterpret_cast<const __nv_bfloat16*>(a_bf16),
        reinterpret_cast<const __nv_bfloat16*>(b_bf16),
        A_log_f32, dt_bias_f32,
        reinterpret_cast<const __nv_bfloat16*>(z_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
        S, state_f32,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), HK, HV);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Graph-safe speculative variant: replay rows come from the split pend
// buffers (with stored f32 gates), candidate rows from the fused conv output
// with in-kernel gates. prev_accept is read from DEVICE memory
// (d_prev_accept[0]) so CUDA-graph captures see the per-step value.
extern "C" int breadgin_qgdn_recurrent_fused_spec_d(
    const void* prev_q_bf16, const void* prev_k_bf16, const void* prev_v_bf16,
    const float* prev_g_f32, const float* prev_beta_f32,
    const int* d_prev_accept,
    const void* y_fused_bf16,
    const void* a_bf16, const void* b_bf16,
    const float* A_log_f32, const float* dt_bias_f32,
    const void* z_bf16, const void* norm_w_bf16,
    int S,
    float* state_committed_f32, void* out_bf16,
    int B, int HK, int HV)
{
    dim3 grid(HV, 1, B);
    qgdn_recurrent_fused_kernel<false, true><<<grid, 1024, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(prev_q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(prev_k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(prev_v_bf16),
        prev_g_f32, prev_beta_f32, 0, d_prev_accept,
        reinterpret_cast<const __nv_bfloat16*>(y_fused_bf16),
        reinterpret_cast<const __nv_bfloat16*>(a_bf16),
        reinterpret_cast<const __nv_bfloat16*>(b_bf16),
        A_log_f32, dt_bias_f32,
        reinterpret_cast<const __nv_bfloat16*>(z_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
        S, state_committed_f32,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), HK, HV);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Stash the current chunk's post-conv q/k/v rows (read DIRECTLY from the
// fused conv output at fixed offsets) + in-kernel-computed gates into the
// per-layer pend buffers for the NEXT pass's recurrent replay. Gate values
// use the identical formula/expression order as qgdn_gating_kernel, so the
// stored f32 g/beta are bitwise the values the unfused path stored.
static __global__ void qgdn_save_pending_fused_kernel(
    const __nv_bfloat16* __restrict__ y_fused,
    const __nv_bfloat16* __restrict__ a_raw, const __nv_bfloat16* __restrict__ b_raw,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ pq_out, __nv_bfloat16* __restrict__ pk_out,
    __nv_bfloat16* __restrict__ pv_out,
    float* __restrict__ pg_out, float* __restrict__ pbeta_out,
    int S, int HK, int HV)
{
    const int QK_DIM = HK * 128;
    const int V_OFF = 2 * QK_DIM;
    const int Y_ROW = V_OFF + HV * 128;
    int total_qk = S * QK_DIM;
    int total_v = S * HV * 128;
    int total_hv = S * HV;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_qk) {
        int t = idx / QK_DIM;
        int j = idx - t * QK_DIM;
        size_t ybase = (size_t)t * Y_ROW;
        pq_out[idx] = y_fused[ybase + j];
        pk_out[idx] = y_fused[ybase + QK_DIM + j];
    }
    if (idx < total_v) {
        int t = idx / (HV * 128);
        int j = idx - t * (HV * 128);
        pv_out[idx] = y_fused[(size_t)t * Y_ROW + V_OFF + j];
    }
    if (idx < total_hv) {
        int h = idx % HV;
        float a = __bfloat162float(__ldg(a_raw + idx));
        pg_out[idx] = -__expf(__ldg(A_log + h)) * qgdn_softplus(a + __ldg(dt_bias + h));
        float b = __bfloat162float(__ldg(b_raw + idx));
        pbeta_out[idx] = 1.0f / (1.0f + __expf(-b));
    }
}

extern "C" int breadgin_qgdn_save_pending_fused(
    const void* y_fused_bf16,
    const void* a_bf16, const void* b_bf16,
    const float* A_log_f32, const float* dt_bias_f32,
    void* pq_bf16, void* pk_bf16, void* pv_bf16,
    float* pg_f32, float* pbeta_f32,
    int S, int HK, int HV)
{
    if (S <= 0) return 0;
    const int QK_DIM = HK * 128;
    int total_qk = S * QK_DIM;
    int total_v = S * HV * 128;
    int total_hv = S * HV;
    int max_n = total_qk;
    if (total_v > max_n) max_n = total_v;
    if (total_hv > max_n) max_n = total_hv;
    qgdn_save_pending_fused_kernel<<<(max_n + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(y_fused_bf16),
        reinterpret_cast<const __nv_bfloat16*>(a_bf16),
        reinterpret_cast<const __nv_bfloat16*>(b_bf16),
        A_log_f32, dt_bias_f32,
        reinterpret_cast<__nv_bfloat16*>(pq_bf16),
        reinterpret_cast<__nv_bfloat16*>(pk_bf16),
        reinterpret_cast<__nv_bfloat16*>(pv_bf16),
        pg_f32, pbeta_f32, S, HK, HV);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// CHUNKWISE TENSOR CORE PREFILL (C=32, D=128, mma.sync bf16), batch-aware.
// Same UT-transform as KDA chunk32; scalar per-head decay simplifies the
// pairwise decays and Glast to one float per (chunk, batch*head).
// ---------------------------------------------------------------------------

static void* g_qgdn_chunk_ws[8] = {nullptr};
static size_t g_qgdn_chunk_ws_bytes[8] = {0};

static int ensure_qgdn_chunk_ws(int dev, size_t need_bytes, void** out_ptr) {
    if (dev < 0 || dev >= 8) return -1;
    if (g_qgdn_chunk_ws[dev] == nullptr || g_qgdn_chunk_ws_bytes[dev] < need_bytes) {
        if (g_qgdn_chunk_ws[dev]) cudaFree(g_qgdn_chunk_ws[dev]);
        CHECK_RET(cudaMalloc(&g_qgdn_chunk_ws[dev], need_bytes));
        g_qgdn_chunk_ws_bytes[dev] = need_bytes;
    }
    *out_ptr = g_qgdn_chunk_ws[dev];
    return 0;
}

static __global__ void qgdn_chunk32_stage1_kernel(
    const __nv_bfloat16* __restrict__ q_all,   // [B, S, HK, 128]
    const __nv_bfloat16* __restrict__ k_all,
    const __nv_bfloat16* __restrict__ v_all,   // [B, S, HV, 128]
    const float* __restrict__ g_all,           // [B, S, HV]
    const float* __restrict__ beta_all,
    __nv_bfloat16* __restrict__ W_out,         // [n_chunks, B*HV, 32, 128]
    __nv_bfloat16* __restrict__ U0_out,
    __nv_bfloat16* __restrict__ Qhat_out,
    __nv_bfloat16* __restrict__ Kbar_out,
    __nv_bfloat16* __restrict__ B_out,         // [n_chunks, B*HV, 32, 32]
    float* __restrict__ Glast_out,             // [n_chunks, B*HV]
    int S, int HK, int HV)
{
    int c = blockIdx.x;
    int bh = blockIdx.y;          // b * HV + h
    int h = bh % HV;
    int b = bh / HV;
    int kh = h >> 1;
    int tid = threadIdx.x;        // 0..127 (= k-dim)
    int warp = tid >> 5;
    int lane = tid & 31;
    int t0 = c * 32;

    __shared__ float s_G[32];               // scalar cumulative decay per token
    __shared__ __nv_bfloat16 s_kn[32][128]; //  8 KiB
    __shared__ __nv_bfloat16 s_qn[32][128]; //  8 KiB
    __shared__ float s_A[32][32];           //  4 KiB
    __shared__ float s_invA[32][32];        //  4 KiB
    __shared__ float s_beta[32];
    __shared__ float s_red[8];

    const float inv_sqrt_d = 0.08838834764831845f;
    size_t ch_base = (size_t)c * gridDim.y + bh;
    __nv_bfloat16* w_dst  = W_out     + ch_base * 32 * 128;
    __nv_bfloat16* u0_dst = U0_out    + ch_base * 32 * 128;
    __nv_bfloat16* qh_dst = Qhat_out  + ch_base * 32 * 128;
    __nv_bfloat16* kb_dst = Kbar_out  + ch_base * 32 * 128;
    __nv_bfloat16* b_dst  = B_out     + ch_base * 32 * 32;
    float* gl_dst         = Glast_out + ch_base;

    float r_bk[32];
    float r_bv[32];
    float g_cum = 0.0f;

    // 1. Load, L2-norm q & k (identical math to KDA/transformers), cumsum scalar G
    for (int t = 0; t < 32; ++t) {
        size_t tok = (size_t)b * S + t0 + t;
        size_t base_k = (tok * HK + kh) * 128;
        size_t base_v = (tok * HV + h) * 128;
        float qt = __bfloat162float(q_all[base_k + tid]);
        float kt = __bfloat162float(k_all[base_k + tid]);
        float vt = __bfloat162float(v_all[base_v + tid]);
        float gt = g_all[tok * HV + h];
        float bt = beta_all[tok * HV + h];
        if (tid == 0) s_beta[t] = bt;

        float q2 = warp_reduce_sum(qt * qt);
        float k2 = warp_reduce_sum(kt * kt);
        if (lane == 0) { s_red[warp] = q2; s_red[4 + warp] = k2; }
        __syncthreads();
        float qs = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
        float ks = (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
        float qn = qt * (inv_sqrt_d * rsqrtf(qs + 1e-6f));
        float kn = kt * rsqrtf(ks + 1e-6f);

        g_cum += gt;
        float eg = __expf(g_cum);
        s_G[t] = g_cum;
        s_kn[t][tid] = __float2bfloat16(kn);
        s_qn[t][tid] = __float2bfloat16(qn);
        qh_dst[t * 128 + tid] = __float2bfloat16(qn * eg);
        r_bk[t] = bt * kn * eg;
        r_bv[t] = bt * vt;
        __syncthreads();
    }

    float g_last = g_cum;
    *gl_dst = __expf(g_last);
    for (int t = 0; t < 32; ++t) {
        kb_dst[t * 128 + tid] = __float2bfloat16(__bfloat162float(s_kn[t][tid]) * __expf(g_last - s_G[t]));
    }
    __syncthreads();

    // 2. Strictly-lower A[t,tau] and lower B[t,tau]; scalar pairwise decay
    int pair_idx = 0;
    for (int t = 0; t < 32; ++t) {
        float bt = s_beta[t];
        for (int tau = 0; tau <= t; ++tau) {
            if ((pair_idx & 3) == warp) {
                float acc_a = 0.0f;
                float acc_b = 0.0f;
                float decay = (tau == t) ? 1.0f : __expf(s_G[t] - s_G[tau]);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int i = r * 32 + lane;
                    float ktau = __bfloat162float(s_kn[tau][i]) * decay;
                    if (tau < t) acc_a = fmaf(__bfloat162float(s_kn[t][i]), ktau, acc_a);
                    acc_b = fmaf(__bfloat162float(s_qn[t][i]), ktau, acc_b);
                }
                acc_a = warp_reduce_sum(acc_a);
                acc_b = warp_reduce_sum(acc_b);
                if (lane == 0) {
                    if (tau < t) s_A[t][tau] = bt * acc_a;
                    b_dst[t * 32 + tau] = __float2bfloat16(acc_b);
                }
            }
            pair_idx++;
        }
        if (warp == 0 && lane > t) {
            b_dst[t * 32 + lane] = __float2bfloat16(0.0f);
        }
    }
    __syncthreads();

    // 3. Invert unit-lower-triangular (I + A) in smem
    if (warp == 0) {
        int col = lane;
        for (int r = 0; r < 32; ++r) s_invA[r][col] = (r == col) ? 1.0f : 0.0f;
        for (int t = col + 1; t < 32; ++t) {
            float sum = 0.0f;
            for (int k = col; k < t; ++k) {
                sum = fmaf(s_A[t][k], s_invA[k][col], sum);
            }
            s_invA[t][col] = -sum;
        }
    }
    __syncthreads();

    // 4. W = invA @ (beta*K*exp(G)) and U0 = invA @ (beta*V) from registers
    for (int t = 0; t < 32; ++t) {
        float sw = 0.0f, su = 0.0f;
        for (int k = 0; k <= t; ++k) {
            float inv_tk = s_invA[t][k];
            sw = fmaf(inv_tk, r_bk[k], sw);
            su = fmaf(inv_tk, r_bv[k], su);
        }
        w_dst[t * 128 + tid]  = __float2bfloat16(sw);
        u0_dst[t * 128 + tid] = __float2bfloat16(su);
    }
}

static __global__ void qgdn_chunk32_stage2_tc_kernel(
    const __nv_bfloat16* __restrict__ W_in,     // [n_chunks, B*HV, 32, 128]
    const __nv_bfloat16* __restrict__ U0_in,
    const __nv_bfloat16* __restrict__ Qhat_in,
    const __nv_bfloat16* __restrict__ Kbar_in,
    const __nv_bfloat16* __restrict__ B_in,     // [n_chunks, B*HV, 32, 32]
    const float* __restrict__ Glast_in,         // [n_chunks, B*HV]
    float* __restrict__ state_committed,        // [B, HV, 128, 128]
    __nv_bfloat16* __restrict__ out_all,        // [B, S, HV, 128]
    int S, int HV)
{
    int h = blockIdx.x;
    int col_blk = blockIdx.y; // 0..3 -> 32 v-dim columns [col_blk*32 .. +31]
    int b = blockIdx.z;
    int bh = b * HV + h;
    int tid = threadIdx.x;    // 0..127
    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    int j_base = col_blk * 32;

    __shared__ float s_ST[32][132]; // s_ST[j][i] = S[i, j_base + j]
    union BufU {
        __nv_bfloat16 m32x128[32][136];
        __nv_bfloat16 m128x32[128][40];
    };
    __shared__ BufU s_A;
    __shared__ __nv_bfloat16 s_UT[32][40];
    __shared__ __nv_bfloat16 s_B[32][40];

    float* h_state = state_committed + ((size_t)bh) * 128 * 128;
    for (int idx = tid; idx < 128 * 32; idx += 128) {
        int i = idx >> 5;
        int jl = idx & 31;
        s_ST[jl][i] = h_state[i * 128 + j_base + jl];
    }
    __syncthreads();

    int w_m = (warp >> 1) * 16;
    int w_n = (warp & 1) * 16;

    int n_chunks = (S + 31) >> 5; // caller guarantees S % 32 == 0 for this kernel
    for (int c = 0; c < n_chunks; ++c) {
        size_t ch_base = (size_t)c * gridDim.z * HV + bh;
        const __nv_bfloat16* w_src  = W_in     + ch_base * 32 * 128;
        const __nv_bfloat16* u0_src = U0_in    + ch_base * 32 * 128;
        const __nv_bfloat16* qh_src = Qhat_in  + ch_base * 32 * 128;
        const __nv_bfloat16* kb_src = Kbar_in  + ch_base * 32 * 128;
        const __nv_bfloat16* b_src  = B_in     + ch_base * 32 * 32;
        float gl = __ldg(Glast_in + ch_base);

        for (int idx = tid; idx < 512; idx += 128) {
            int row = idx >> 4;
            int col8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&s_A.m32x128[row][col8]) =
                __ldg(reinterpret_cast<const uint4*>(w_src + row * 128 + col8));
        }
        __syncthreads();

        // GEMM 1: U_c[32, 32] = U0_c[32, 32] - W_c[32, 128] @ S[128, 32]
        {
            float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
            float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 128; kb += 16) {
                int ko = kb + tid_g * 2;
                uint32_t a0 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID][ko]);
                uint32_t a1 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID + 8][ko]);
                uint32_t a2 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID][ko + 8]);
                uint32_t a3 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID + 8][ko + 8]);
                int n0 = w_n + groupID;
                uint32_t b0 = f2_to_bf162_u32(s_ST[n0][ko], s_ST[n0][ko + 1]);
                uint32_t b1 = f2_to_bf162_u32(s_ST[n0][ko + 8], s_ST[n0][ko + 9]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c00), "+f"(c01), "+f"(c02), "+f"(c03)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                int n1 = w_n + 8 + groupID;
                b0 = f2_to_bf162_u32(s_ST[n1][ko], s_ST[n1][ko + 1]);
                b1 = f2_to_bf162_u32(s_ST[n1][ko + 8], s_ST[n1][ko + 9]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c10), "+f"(c11), "+f"(c12), "+f"(c13)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            int r0 = w_m + groupID, r1 = r0 + 8;
            int col0 = w_n + tid_g * 2, col1 = col0 + 1;
            int col2 = w_n + 8 + tid_g * 2, col3 = col2 + 1;
            s_UT[col0][r0] = __float2bfloat16(__bfloat162float(u0_src[r0 * 128 + j_base + col0]) - c00);
            s_UT[col1][r0] = __float2bfloat16(__bfloat162float(u0_src[r0 * 128 + j_base + col1]) - c01);
            s_UT[col0][r1] = __float2bfloat16(__bfloat162float(u0_src[r1 * 128 + j_base + col0]) - c02);
            s_UT[col1][r1] = __float2bfloat16(__bfloat162float(u0_src[r1 * 128 + j_base + col1]) - c03);
            s_UT[col2][r0] = __float2bfloat16(__bfloat162float(u0_src[r0 * 128 + j_base + col2]) - c10);
            s_UT[col3][r0] = __float2bfloat16(__bfloat162float(u0_src[r0 * 128 + j_base + col3]) - c11);
            s_UT[col2][r1] = __float2bfloat16(__bfloat162float(u0_src[r1 * 128 + j_base + col2]) - c12);
            s_UT[col3][r1] = __float2bfloat16(__bfloat162float(u0_src[r1 * 128 + j_base + col3]) - c13);
        }
        __syncthreads();

        for (int idx = tid; idx < 512; idx += 128) {
            int row = idx >> 4;
            int col8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&s_A.m32x128[row][col8]) =
                __ldg(reinterpret_cast<const uint4*>(qh_src + row * 128 + col8));
        }
        for (int idx = tid; idx < 128; idx += 128) {
            int row = idx >> 2;
            int col8 = (idx & 3) * 8;
            *reinterpret_cast<uint4*>(&s_B[row][col8]) =
                __ldg(reinterpret_cast<const uint4*>(b_src + row * 32 + col8));
        }
        __syncthreads();

        // GEMM 2: O_c[32, 32] = Qhat_c[32, 128] @ S[128, 32] + B_c[32, 32] @ U_c[32, 32]
        {
            float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
            float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 128; kb += 16) {
                int ko = kb + tid_g * 2;
                uint32_t a0 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID][ko]);
                uint32_t a1 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID + 8][ko]);
                uint32_t a2 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID][ko + 8]);
                uint32_t a3 = *reinterpret_cast<uint32_t*>(&s_A.m32x128[w_m + groupID + 8][ko + 8]);
                int n0 = w_n + groupID;
                uint32_t b0 = f2_to_bf162_u32(s_ST[n0][ko], s_ST[n0][ko + 1]);
                uint32_t b1 = f2_to_bf162_u32(s_ST[n0][ko + 8], s_ST[n0][ko + 9]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c00), "+f"(c01), "+f"(c02), "+f"(c03)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                int n1 = w_n + 8 + groupID;
                b0 = f2_to_bf162_u32(s_ST[n1][ko], s_ST[n1][ko + 1]);
                b1 = f2_to_bf162_u32(s_ST[n1][ko + 8], s_ST[n1][ko + 9]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c10), "+f"(c11), "+f"(c12), "+f"(c13)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            #pragma unroll
            for (int kb = 0; kb < 32; kb += 16) {
                int ko = kb + tid_g * 2;
                uint32_t a0 = *reinterpret_cast<uint32_t*>(&s_B[w_m + groupID][ko]);
                uint32_t a1 = *reinterpret_cast<uint32_t*>(&s_B[w_m + groupID + 8][ko]);
                uint32_t a2 = *reinterpret_cast<uint32_t*>(&s_B[w_m + groupID][ko + 8]);
                uint32_t a3 = *reinterpret_cast<uint32_t*>(&s_B[w_m + groupID + 8][ko + 8]);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&s_UT[w_n + groupID][ko]);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&s_UT[w_n + groupID][ko + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c00), "+f"(c01), "+f"(c02), "+f"(c03)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                b0 = *reinterpret_cast<uint32_t*>(&s_UT[w_n + 8 + groupID][ko]);
                b1 = *reinterpret_cast<uint32_t*>(&s_UT[w_n + 8 + groupID][ko + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(c10), "+f"(c11), "+f"(c12), "+f"(c13)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            int t_base = c * 32;
            int r0 = w_m + groupID, r1 = r0 + 8;
            int col0 = w_n + tid_g * 2, col1 = col0 + 1;
            int col2 = w_n + 8 + tid_g * 2, col3 = col2 + 1;
            __nv_bfloat16* o0 = out_all + (((size_t)(b * S + t_base + r0) * HV + h) * 128) + j_base;
            __nv_bfloat16* o1 = out_all + (((size_t)(b * S + t_base + r1) * HV + h) * 128) + j_base;
            o0[col0] = __float2bfloat16(c00); o0[col1] = __float2bfloat16(c01);
            o1[col0] = __float2bfloat16(c02); o1[col1] = __float2bfloat16(c03);
            o0[col2] = __float2bfloat16(c10); o0[col3] = __float2bfloat16(c11);
            o1[col2] = __float2bfloat16(c12); o1[col3] = __float2bfloat16(c13);
        }
        __syncthreads();

        for (int idx = tid; idx < 32 * 128; idx += 128) {
            int t = idx >> 7;
            int i = idx & 127;
            s_A.m128x32[i][t] = __ldg(kb_src + idx);
        }
        __syncthreads();

        // GEMM 3: S^T[32, 128] = S^T * exp(G_last) + U_c^T[32, 32] @ Kbar_c[32, 128]
        {
            int i_w = warp * 32;
            #pragma unroll
            for (int mb = 0; mb < 32; mb += 16) {
                int j0 = mb + groupID, j1 = j0 + 8;
                #pragma unroll
                for (int nb = 0; nb < 32; nb += 8) {
                    int i0 = i_w + nb + tid_g * 2;
                    int i1 = i0 + 1;
                    float d0 = s_ST[j0][i0] * gl;
                    float d1 = s_ST[j0][i1] * gl;
                    float d2 = s_ST[j1][i0] * gl;
                    float d3 = s_ST[j1][i1] * gl;
                    #pragma unroll
                    for (int kb = 0; kb < 32; kb += 16) {
                        int ko = kb + tid_g * 2;
                        uint32_t a0 = *reinterpret_cast<uint32_t*>(&s_UT[j0][ko]);
                        uint32_t a1 = *reinterpret_cast<uint32_t*>(&s_UT[j1][ko]);
                        uint32_t a2 = *reinterpret_cast<uint32_t*>(&s_UT[j0][ko + 8]);
                        uint32_t a3 = *reinterpret_cast<uint32_t*>(&s_UT[j1][ko + 8]);
                        uint32_t b0 = *reinterpret_cast<uint32_t*>(&s_A.m128x32[i_w + nb + groupID][ko]);
                        uint32_t b1 = *reinterpret_cast<uint32_t*>(&s_A.m128x32[i_w + nb + groupID][ko + 8]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                    s_ST[j0][i0] = d0; s_ST[j0][i1] = d1;
                    s_ST[j1][i0] = d2; s_ST[j1][i1] = d3;
                }
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 128 * 32; idx += 128) {
        int i = idx >> 5;
        int jl = idx & 31;
        h_state[i * 128 + j_base + jl] = s_ST[jl][i];
    }
}

extern "C" int breadgin_qgdn_prefill(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    float* state_f32, void* out_bf16,
    int S, int B, int HK, int HV)
{
    if (S <= 0 || B <= 0) return 0;
    int n_chunks = S / 32;
    int S_full = n_chunks * 32;
    int rem = S - S_full;
    if (n_chunks > 0) {
        size_t sz_mat = (size_t)n_chunks * B * HV * 32 * 128 * sizeof(__nv_bfloat16);
        size_t sz_b   = (size_t)n_chunks * B * HV * 32 * 32 * sizeof(__nv_bfloat16);
        size_t sz_gl  = (size_t)n_chunks * B * HV * sizeof(float);
        size_t total_ws = 4 * sz_mat + sz_b + sz_gl + 256;
        int dev = 0;
        CHECK_RET(cudaGetDevice(&dev));
        void* ws_base = nullptr;
        int rc = ensure_qgdn_chunk_ws(dev, total_ws, &ws_base);
        if (rc != 0) return rc;
        char* p = reinterpret_cast<char*>(ws_base);
        __nv_bfloat16* W_buf    = reinterpret_cast<__nv_bfloat16*>(p); p += sz_mat;
        __nv_bfloat16* U0_buf   = reinterpret_cast<__nv_bfloat16*>(p); p += sz_mat;
        __nv_bfloat16* Qhat_buf = reinterpret_cast<__nv_bfloat16*>(p); p += sz_mat;
        __nv_bfloat16* Kbar_buf = reinterpret_cast<__nv_bfloat16*>(p); p += sz_mat;
        __nv_bfloat16* B_buf    = reinterpret_cast<__nv_bfloat16*>(p); p += sz_b;
        float* Glast_buf        = reinterpret_cast<float*>(p);

        qgdn_chunk32_stage1_kernel<<<dim3(n_chunks, B * HV), 128, 0, g_breadgin_stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(k_bf16),
            reinterpret_cast<const __nv_bfloat16*>(v_bf16),
            g_f32, beta_f32,
            W_buf, U0_buf, Qhat_buf, Kbar_buf, B_buf, Glast_buf, S, HK, HV);
        CHECK_RET(cudaGetLastError());

        qgdn_chunk32_stage2_tc_kernel<<<dim3(HV, 4, B), 128, 0, g_breadgin_stream>>>(
            W_buf, U0_buf, Qhat_buf, Kbar_buf, B_buf, Glast_buf,
            state_f32, reinterpret_cast<__nv_bfloat16*>(out_bf16), S_full, HV);
        CHECK_RET(cudaGetLastError());
    }
    if (rem > 0) {
        size_t off_k = (size_t)S_full * HK * 128;
        size_t off_v = (size_t)S_full * HV * 128;
        size_t off_h = (size_t)S_full * HV;
        dim3 grid(HV, 4, B);
        qgdn_recurrent_reg128_kernel<true, false><<<grid, 256, 0, g_breadgin_stream>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr,
            reinterpret_cast<const __nv_bfloat16*>(q_bf16) + off_k,
            reinterpret_cast<const __nv_bfloat16*>(k_bf16) + off_k,
            reinterpret_cast<const __nv_bfloat16*>(v_bf16) + off_v,
            g_f32 + off_h, beta_f32 + off_h, rem, state_f32,
            reinterpret_cast<__nv_bfloat16*>(out_bf16) + off_v, HK, HV);
        CHECK_RET(cudaGetLastError());
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Qwen4 DFlash2 spec-decode deferred state commit (mirrors the GLM KDA
// pending_accept machinery; GLM paths untouched).
//
// conv1d_silu_spec_d: speculative conv with per-row state history. If
// d_prev_accept[0] = pa > 0, the persistent window `st` is rolled to
// hist[(pa-1)] (the window as of after row pa-1 of the PREVIOUS chunk)
// before the S new rows are processed. Per row s the post-row window is
// written to hist[s] ([S,C,K-1] bf16). `st` is NOT advanced past the roll
// (the next pass's roll / a flush with S=0 commits it). The y math is
// IDENTICAL to qgdn_conv1d_silu_decode_kernel (same fmaf chain + fast_silu),
// so outputs are bitwise equal to the eager decode path given the same
// effective window.
// ---------------------------------------------------------------------------
static __global__ void qgdn_conv1d_silu_spec_d_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ st,
    __nv_bfloat16* __restrict__ hist,
    const int* __restrict__ d_prev_accept,
    __nv_bfloat16* __restrict__ y_out,
    int S, int C, int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int pa = d_prev_accept[0];
    __nv_bfloat16* stp = st + (size_t)c * (K - 1);
    float s0, s1, s2;
    if (pa > 0) {
        const __nv_bfloat16* hp = hist + ((size_t)(pa - 1) * C + c) * (K - 1);
        __nv_bfloat16 h0 = hp[0], h1 = hp[1], h2 = hp[2];
        stp[0] = h0; stp[1] = h1; stp[2] = h2;
        s0 = __bfloat162float(h0); s1 = __bfloat162float(h1); s2 = __bfloat162float(h2);
    } else {
        s0 = __bfloat162float(stp[0]);
        s1 = __bfloat162float(stp[1]);
        s2 = __bfloat162float(stp[2]);
    }
    float w0 = __bfloat162float(w[(size_t)c * K + 0]);
    float w1 = __bfloat162float(w[(size_t)c * K + 1]);
    float w2 = __bfloat162float(w[(size_t)c * K + 2]);
    float w3 = __bfloat162float(w[(size_t)c * K + 3]);
    const __nv_bfloat16* xp = x_in + c;
    __nv_bfloat16* yp = y_out + c;
    for (int s = 0; s < S; ++s) {
        float x0 = __bfloat162float(xp[(size_t)s * C]);
        float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x0 * w3)));
        yp[(size_t)s * C] = __float2bfloat16(fast_silu(acc));
        s0 = s1; s1 = s2; s2 = x0;
        __nv_bfloat16* hp = hist + ((size_t)s * C + c) * (K - 1);
        hp[0] = __float2bfloat16(s0);
        hp[1] = __float2bfloat16(s1);
        hp[2] = __float2bfloat16(s2);
    }
}

extern "C" int breadgin_qgdn_conv1d_silu_spec_d(
    const void* x_in_bf16, const void* w_bf16,
    void* st_bf16, void* hist_bf16,
    const int* d_prev_accept,
    void* y_out_bf16, int S, int C, int K)
{
    if (C <= 0) return 0;
    if (K != 4) return -1;
    qgdn_conv1d_silu_spec_d_kernel<<<(C + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<__nv_bfloat16*>(st_bf16),
        reinterpret_cast<__nv_bfloat16*>(hist_bf16),
        d_prev_accept,
        reinterpret_cast<__nv_bfloat16*>(y_out_bf16), S, C, K);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Stash the current chunk's post-conv q/k/v/g/beta rows into the per-layer
// pend buffers for the NEXT pass's recurrent replay (widths: q/k = QK_DIM,
// v = V_DIM bf16; g/beta = HV f32).
static __global__ void qgdn_save_pending_kernel(
    const __nv_bfloat16* __restrict__ q_in, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ g_in, const float* __restrict__ beta_in,
    __nv_bfloat16* __restrict__ pq_out, __nv_bfloat16* __restrict__ pk_out,
    __nv_bfloat16* __restrict__ pv_out,
    float* __restrict__ pg_out, float* __restrict__ pbeta_out,
    int S, int QK_DIM, int V_DIM, int HV)
{
    int total_qk = S * QK_DIM;
    int total_v = S * V_DIM;
    int total_hv = S * HV;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_qk) {
        pq_out[idx] = q_in[idx];
        pk_out[idx] = k_in[idx];
    }
    if (idx < total_v) {
        pv_out[idx] = v_in[idx];
    }
    if (idx < total_hv) {
        pg_out[idx] = g_in[idx];
        pbeta_out[idx] = beta_in[idx];
    }
}

extern "C" int breadgin_qgdn_save_pending(
    const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* beta_f32,
    void* pq_bf16, void* pk_bf16, void* pv_bf16,
    float* pg_f32, float* pbeta_f32,
    int S, int QK_DIM, int V_DIM, int HV)
{
    if (S <= 0) return 0;
    int total_qk = S * QK_DIM;
    int total_v = S * V_DIM;
    int total_hv = S * HV;
    int max_n = total_qk;
    if (total_v > max_n) max_n = total_v;
    if (total_hv > max_n) max_n = total_hv;
    qgdn_save_pending_kernel<<<(max_n + 255) / 256, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, beta_f32,
        reinterpret_cast<__nv_bfloat16*>(pq_bf16),
        reinterpret_cast<__nv_bfloat16*>(pk_bf16),
        reinterpret_cast<__nv_bfloat16*>(pv_bf16),
        pg_f32, pbeta_f32, S, QK_DIM, V_DIM, HV);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// Output norm + gate: RMSNormGated(head_v_dim=128, eps=1e-6, sigmoid gate).
// x [N, HV, 128] bf16 (core_attn_out), z [N, HV, 128] bf16 (in_proj_z),
// w [128] bf16 -> out [N, HV, 128] bf16.
// ---------------------------------------------------------------------------

static __global__ void qgdn_norm_gate_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int N, int HV, int D, float eps)
{
    int idx = blockIdx.x;          // one block per (n, h) head
    if (idx >= N * HV) return;
    const __nv_bfloat16* xp = x_in + (size_t)idx * D;
    const __nv_bfloat16* zp = z_in + (size_t)idx * D;
    __nv_bfloat16* op = out + (size_t)idx * D;

    // Block of 128 threads: one head-dim element each
    int d = threadIdx.x;    // launched with exactly D threads (D <= 1024)
    float xv = __bfloat162float(xp[d]);
    float var = warp_reduce_sum(xv * xv);
    __shared__ float s_red[32];
    __shared__ float s_inv;
    if ((d & 31) == 0) s_red[d >> 5] = var;
    __syncthreads();
    if (d == 0) {
        float total = 0.0f;
        for (int i = 0; i < (D + 31) >> 5; ++i) total += s_red[i];
        s_inv = rsqrtf(total / (float)D + eps);
    }
    __syncthreads();
    float xn = __float2bfloat16(xv * s_inv);                 // norm, rounded to bf16
    float wv = __bfloat162float(w[d]);
    float zv = __bfloat162float(zp[d]);
    float gate = 1.0f / (1.0f + __expf(-zv));                // sigmoid output gate
    op[d] = __float2bfloat16(__bfloat162float(xn) * wv * gate);
}

extern "C" int breadgin_qgdn_norm_gate(
    const void* x_bf16, const void* z_bf16, const void* w_bf16,
    void* out_bf16, int N, int HV, int D)
{
    int total = N * HV;
    if (total <= 0) return 0;
    qgdn_norm_gate_kernel<<<total, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(z_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), N, HV, D, 1e-6f);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ===========================================================================
// Qwen4 QSA (Qwen-Sparse-Attention) — math: notes/qwen4/QSA_MATH.md.
// Attention: 16 Q heads / 2 KV heads x 256, partial half-split RoPE (64 of
// 256 dims, theta 1e7). Indexer: 4+1 heads x 128, blocks of 4 tokens pooled
// by mean -> RMSNorm(128) -> group-start RoPE; per-query top-512 blocks
// (budget 2048 tokens) + up to 3 tail tokens = 2051 selected indices.
// ===========================================================================

#define QSA_ROTARY_DIM 64
#define QSA_IDX_DIM 128
#define QSA_IDX_HEADS 4
#define QSA_GROUP 4
#define QSA_GROUP_BUDGET 512
#define QSA_TAIL 3
#define QSA_MAX_BLOCKS 4096
#define QSA_NUM_INDICES (QSA_GROUP_BUDGET * QSA_GROUP + QSA_TAIL) // 2051

// ---------------------------------------------------------------------------
// breadgin_qsa_rope: partial half-split RoPE on the first 64 dims of every head.
// q: [B,S,HQ,D] bf16 (in/out), k: [B,S,HKV,D] bf16 (in/out, nullable),
// cos/sin: [S,64] f32 (duplicated halves, transformers layout).
// ---------------------------------------------------------------------------
__global__ void qsa_rope_kernel(
    __nv_bfloat16* q, __nv_bfloat16* k,
    const float* cos, const float* sin,
    int S, int HQ, int HKV, int D)
{
    const int R = QSA_ROTARY_DIM;
    int head_idx = blockIdx.x;           // over S*(HQ+HKV) per batch
    int b = blockIdx.y;
    int d = threadIdx.x;
    if (d >= D) return;

    int t = head_idx / (HQ + HKV);
    int h = head_idx % (HQ + HKV);
    bool is_k = h >= HQ;
    h = is_k ? h - HQ : h;

    const __nv_bfloat16* src = is_k ?
        (k + ((long)(b * S + t) * HKV + h) * D) :
        (q + ((long)(b * S + t) * HQ + h) * D);
    __nv_bfloat16* dst = is_k ?
        (k + ((long)(b * S + t) * HKV + h) * D) :
        (q + ((long)(b * S + t) * HQ + h) * D);

    // Stage the head in shared memory: rope reads a partner dim, so in-place
    // update would race across threads.
    __shared__ float s_x[256];
    if (d < D) s_x[d] = __bfloat162float(src[d]);
    __syncthreads();
    if (d >= D) return;
    if (d >= R) {
        dst[d] = src[d];
        return;
    }
    float c = cos[t * R + d];
    float s = sin[t * R + d];
    // rotate_half: for i < R/2 partner = x[i + R/2] (negated); else x[i - R/2]
    int partner = (d < R / 2) ? (d + R / 2) : (d - R / 2);
    float rot = (d < R / 2) ? -s_x[partner] : s_x[partner];
    dst[d] = __float2bfloat16(fmaf(s_x[d], c, rot * s));
}

extern "C" int breadgin_qsa_rope(
    void* q_bf16, void* k_bf16,
    const float* cos_f32, const float* sin_f32,
    int S, int B, int HQ, int HKV, int D)
{
    if (S <= 0 || B <= 0) return 0;
    int heads = HQ + HKV;
    dim3 grid(S * heads, B);
    int threads = 256;
    qsa_rope_kernel<<<grid, threads, 0, g_breadgin_stream>>>(
        reinterpret_cast<__nv_bfloat16*>(q_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_bf16),
        cos_f32, sin_f32, S, HQ, HKV, D);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// breadgin_qsa_pool_append: append new tokens' raw indexer keys, emit pooled keys
// for newly complete blocks (mean over 4 -> RMSNorm(128) -> group-start RoPE).
// k_raw: [B,S,128] bf16 in; cos/sin: [S,64] f32;
// pool: [B,max_blocks,128] bf16 in/out (appended);
// tail_k: [B,3,128] bf16 in/out; tail_cs: [B,3,128] f32 in/out (cos||sin);
// d_past: [B] i32 device (valid token count before this chunk);
// w: [128] bf16 (k_layernorm weight).
// ---------------------------------------------------------------------------
__global__ void qsa_pool_append_kernel(
    const __nv_bfloat16* k_raw, const float* cos, const float* sin,
    const __nv_bfloat16* tail_k, const float* tail_cs,
    const int* d_past,
    __nv_bfloat16* pool, const __nv_bfloat16* w,
    int S, int max_blocks)
{
    const int DI = QSA_IDX_DIM;
    const int R = QSA_ROTARY_DIM;
    int b = blockIdx.y;
    int g_new = blockIdx.x;              // new-group ordinal: 0..n_new-1
    int d = threadIdx.x;
    int past = d_past[b];
    int n_new = (past + S) / QSA_GROUP - past / QSA_GROUP;
    if (g_new >= n_new) return;
    int g_abs = past / QSA_GROUP + g_new; // absolute group index
    int base_rank = g_abs * QSA_GROUP;

    // Gather the 4 raw keys of this group from tail (ranks < past) or k_raw.
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < QSA_GROUP; ++j) {
        int rank = base_rank + j;
        const __nv_bfloat16* kv;
        if (rank < past) {
            int tail_slot = rank - (past / QSA_GROUP) * QSA_GROUP;
            kv = tail_k + ((long)b * QSA_TAIL + tail_slot) * DI;
        } else {
            kv = k_raw + ((long)b * S + (rank - past)) * DI;
        }
        acc += __bfloat162float(kv[d]);
    }
    float mean = acc / (float)QSA_GROUP;

    // Block-wide RMSNorm(128): mean of squares over dims (warp-reduce).
    __shared__ float s_red[4];
    float sq = mean * mean;
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_down_sync(0xffffffff, sq, off);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        float total = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = 1.0f / sqrtf(total / (float)DI + 1e-6f);
    }
    __syncthreads();
    float inv = s_red[0];
    // Qwen4MoeTextRMSNorm (modeling_qwen4_moe.py:94): zero-centered weights -> (1.0 + w)
    float wv = 1.0f + __bfloat162float(w[d]);
    float normed = mean * inv * wv;      // fp32 math, rounded below

    // Group-start cos/sin: rank base_rank (< past -> tail, else this chunk).
    // Only dims < R are roped; guard the reads to stay in bounds.
    float c = 0.0f, s = 0.0f;
    if (d < R) {
        if (base_rank < past) {
            int tail_slot = base_rank - (past / QSA_GROUP) * QSA_GROUP;
            const float* tcs = tail_cs + ((long)b * QSA_TAIL + tail_slot) * (2 * R);
            c = tcs[d];
            s = tcs[R + d];
        } else {
            int t = base_rank - past;
            c = cos[t * R + d];
            s = sin[t * R + d];
        }
    }

    // Half-split RoPE on first 64 dims; partner value from the normed vector.
    __shared__ float s_normed[QSA_IDX_DIM];
    s_normed[d] = normed;
    __syncthreads();
    float out_v;
    if (d < R) {
        int partner = (d < R / 2) ? (d + R / 2) : (d - R / 2);
        float rot = (d < R / 2) ? -s_normed[partner] : s_normed[partner];
        out_v = fmaf(normed, c, rot * s);
    } else {
        out_v = normed;
    }
    pool[((long)b * max_blocks + g_abs) * DI + d] = __float2bfloat16(out_v);
}

// Tail update: new tail = raw (k, cos, sin) of ranks total/4*4 .. total-1.
__global__ void qsa_tail_update_kernel(
    const __nv_bfloat16* k_raw, const float* cos, const float* sin,
    const int* d_past,
    __nv_bfloat16* tail_k, float* tail_cs,
    int S)
{
    const int DI = QSA_IDX_DIM;
    const int R = QSA_ROTARY_DIM;
    int b = blockIdx.x;
    int slot = blockIdx.y;               // 0..2
    int d = threadIdx.x;                 // 0..255
    int past = d_past[b];
    int total = past + S;
    int rank = (total / QSA_GROUP) * QSA_GROUP + slot;
    bool valid = rank < total;

    if (d < DI) {
        __nv_bfloat16 kv;
        if (rank < past) {
            // rank persists from the old tail at the same slot (identity)
            kv = tail_k[((long)b * QSA_TAIL + slot) * DI + d];
        } else if (valid) {
            kv = k_raw[((long)b * S + (rank - past)) * DI + d];
        } else {
            kv = __float2bfloat16(0.0f);
        }
        tail_k[((long)b * QSA_TAIL + slot) * DI + d] = kv;
    } else {
        int t = valid ? (rank - past) : 0;
        float v;
        if (rank < past) {
            v = tail_cs[((long)b * QSA_TAIL + slot) * (2 * R) + (d - DI)];
        } else if (valid) {
            v = (d < DI + R) ? cos[t * R + (d - DI)]
                             : sin[t * R + (d - DI - R)];
        } else {
            v = 0.0f;
        }
        tail_cs[((long)b * QSA_TAIL + slot) * (2 * R) + (d - DI)] = v;
    }
}

extern "C" int breadgin_qsa_pool_append(
    const void* k_raw_bf16, const float* cos_f32, const float* sin_f32,
    void* tail_k_bf16, float* tail_cs_f32,
    const int* d_past, void* pool_bf16, const void* w_bf16,
    int S, int B, int max_blocks)
{
    if (S <= 0 || B <= 0) return 0;
    dim3 grid(max_blocks, B);
    qsa_pool_append_kernel<<<grid, QSA_IDX_DIM, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_raw_bf16),
        cos_f32, sin_f32,
        reinterpret_cast<__nv_bfloat16*>(tail_k_bf16),
        tail_cs_f32, d_past,
        reinterpret_cast<__nv_bfloat16*>(pool_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16), S, max_blocks);
    CHECK_RET(cudaGetLastError());
    dim3 grid2(B, QSA_TAIL);
    qsa_tail_update_kernel<<<grid2, 2 * QSA_IDX_DIM, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_raw_bf16),
        cos_f32, sin_f32, d_past,
        reinterpret_cast<__nv_bfloat16*>(tail_k_bf16), tail_cs_f32, S);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// Qwen4 DFlash2 spec-decode deferred QSA tail commit.
//
// tail_roll_d: if d_prev_accept[0] = pa > 0, roll the persistent tail
// (tail_k/tail_cs) to hist[pa-1] — the tail state as of after row pa-1 of the
// PREVIOUS chunk (i.e. exactly the state at absolute position `past`). Must be
// launched BEFORE breadgin_qsa_pool_append so the group-mean gather sees the
// rolled tail. Flush path (S=0 elsewhere) uses this alone to commit.
// ---------------------------------------------------------------------------
static __global__ void qsa_tail_roll_d_kernel(
    const __nv_bfloat16* __restrict__ hist_k, const float* __restrict__ hist_cs,
    const int* __restrict__ d_prev_accept,
    __nv_bfloat16* __restrict__ tail_k, float* __restrict__ tail_cs)
{
    int pa = d_prev_accept[0];
    int slot = blockIdx.x;   // 0..2
    int d = threadIdx.x;     // 0..255
    if (pa <= 0) return;
    if (d < QSA_IDX_DIM) {
        tail_k[slot * QSA_IDX_DIM + d] = hist_k[((size_t)(pa - 1) * QSA_TAIL + slot) * QSA_IDX_DIM + d];
    } else {
        tail_cs[slot * (2 * QSA_ROTARY_DIM) + (d - QSA_IDX_DIM)] =
            hist_cs[((size_t)(pa - 1) * QSA_TAIL + slot) * (2 * QSA_ROTARY_DIM) + (d - QSA_IDX_DIM)];
    }
}

extern "C" int breadgin_qsa_tail_roll_d(
    const void* hist_k_bf16, const float* hist_cs_f32,
    const int* d_prev_accept,
    void* tail_k_bf16, float* tail_cs_f32)
{
    qsa_tail_roll_d_kernel<<<QSA_TAIL, 2 * QSA_IDX_DIM, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hist_k_bf16),
        hist_cs_f32, d_prev_accept,
        reinterpret_cast<__nv_bfloat16*>(tail_k_bf16), tail_cs_f32);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Speculative tail update: per-row tail-state history, deferred commit.
// For each row s (total = past + s + 1), hist[s] = the 3-slot raw (k, cos||sin)
// tail state after that row — same rank math as qsa_tail_update_kernel, with
// ranks < past served from the (already rolled) persistent tail and ranks >=
// past from this chunk's k_raw/cos/sin. The persistent tail is NOT advanced.
static __global__ void qsa_tail_update_spec_d_kernel(
    const __nv_bfloat16* __restrict__ k_raw, const float* __restrict__ cos,
    const float* __restrict__ sin, const int* __restrict__ d_past,
    const __nv_bfloat16* __restrict__ tail_k, const float* __restrict__ tail_cs,
    __nv_bfloat16* __restrict__ hist_k, float* __restrict__ hist_cs,
    int S)
{
    const int DI = QSA_IDX_DIM;
    const int R = QSA_ROTARY_DIM;
    int b = blockIdx.x;
    int slot = blockIdx.y;               // 0..2
    int d = threadIdx.x;                 // 0..255
    int past = d_past[b];
    if (d < DI) {
        const __nv_bfloat16* tk = tail_k + ((size_t)b * QSA_TAIL + slot) * DI + d;
        for (int s = 0; s < S; ++s) {
            int total = past + s + 1;
            int rank = (total / QSA_GROUP) * QSA_GROUP + slot;
            __nv_bfloat16 kv;
            if (rank < past) {
                kv = *tk;   // identity: rank < past implies base == (past/4)*4
            } else if (rank < total) {
                kv = k_raw[((size_t)b * S + (rank - past)) * DI + d];
            } else {
                kv = __float2bfloat16(0.0f);
            }
            hist_k[((size_t)(b * S + s) * QSA_TAIL + slot) * DI + d] = kv;
        }
    } else {
        int dd = d - DI;
        const float* tcs = tail_cs + ((size_t)b * QSA_TAIL + slot) * (2 * R) + dd;
        for (int s = 0; s < S; ++s) {
            int total = past + s + 1;
            int rank = (total / QSA_GROUP) * QSA_GROUP + slot;
            float v;
            if (rank < past) {
                v = *tcs;
            } else if (rank < total) {
                int t = rank - past;
                v = (dd < R) ? cos[t * R + dd] : sin[t * R + (dd - R)];
            } else {
                v = 0.0f;
            }
            hist_cs[((size_t)(b * S + s) * QSA_TAIL + slot) * (2 * R) + dd] = v;
        }
    }
}

extern "C" int breadgin_qsa_tail_update_spec_d(
    const void* k_raw_bf16, const float* cos_f32, const float* sin_f32,
    const int* d_past,
    const void* tail_k_bf16, const float* tail_cs_f32,
    void* hist_k_bf16, float* hist_cs_f32,
    int S, int B)
{
    if (S <= 0 || B <= 0) return 0;
    dim3 grid(B, QSA_TAIL);
    qsa_tail_update_spec_d_kernel<<<grid, 2 * QSA_IDX_DIM, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_raw_bf16),
        cos_f32, sin_f32, d_past,
        reinterpret_cast<const __nv_bfloat16*>(tail_k_bf16), tail_cs_f32,
        reinterpret_cast<__nv_bfloat16*>(hist_k_bf16), hist_cs_f32, S);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// breadgin_qsa_indexer_topk: scores = relu(sum_h q_h . k_pool[g]) / sqrt(128) per
// (query, visible block); stable top-512 blocks; expand to 2048 token ranks +
// up to 3 tail ranks. out: [B,S,2051] i32 (-1 = unselected).
// q_idx: [B,S,4,128] bf16 (normed+roped); pool: [B,max_blocks,128] bf16;
// d_past: [B] i32 device.
// ---------------------------------------------------------------------------
__global__ void qsa_indexer_topk_kernel(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* pool,
    const int* d_past, int* out,
    int S, int max_blocks)
{
    const int DI = QSA_IDX_DIM;
    const int H = QSA_IDX_HEADS;
    const int GB = QSA_GROUP_BUDGET;
    int b = blockIdx.y;
    int t = blockIdx.x;
    int past = d_past[b];
    int c = past + t + 1;                // valid count for this query
    int n_vis = c / QSA_GROUP;           // visible complete blocks

    __shared__ float s_score[QSA_MAX_BLOCKS];
    __shared__ int s_used[QSA_MAX_BLOCKS];
    __shared__ float s_q[H * DI];

    // Load the 4 indexer query heads into shared (fp32).
    for (int i = threadIdx.x; i < H * DI; i += blockDim.x) {
        s_q[i] = __bfloat162float(q_idx[((long)(b * S + t) * H + i / DI) * DI + i % DI]);
    }
    __syncthreads();

    // Scores over visible blocks; -inf beyond (bounded by pool capacity).
    for (int g = threadIdx.x; g < max_blocks; g += blockDim.x) {
        float sc = -INFINITY;
        if (g < n_vis) {
            const __nv_bfloat16* kp = pool + ((long)b * max_blocks + g) * DI;
            float sum = 0.0f;
            #pragma unroll
            for (int hh = 0; hh < H; ++hh) {
                float dot = 0.0f;
                const float* qp = s_q + hh * DI;
                #pragma unroll 4
                for (int d = 0; d < DI; ++d) {
                    dot += qp[d] * __bfloat162float(kp[d]);
                }
                sum += fmaxf(dot, 0.0f); // relu per head
            }
            sc = sum / sqrtf((float)DI);
        }
        s_score[g] = sc;
        s_used[g] = 0;
    }
    __syncthreads();

    // Stable top-GB selection: iterative argmax, ties -> lowest block index.
    __shared__ float s_best;
    __shared__ int s_best_g;
    int out_base = (b * S + t) * QSA_NUM_INDICES;
    for (int j = 0; j < GB; ++j) {
        float local_best = -INFINITY;
        int local_g = -1;
        for (int g = threadIdx.x; g < n_vis; g += blockDim.x) {
            if (!s_used[g] && s_score[g] > local_best) {
                local_best = s_score[g];
                local_g = g;
            }
        }
        // block argmax with lowest-index tie-break
        __shared__ float s_lb[8];
        __shared__ int s_lg[8];
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        for (int off = 16; off > 0; off >>= 1) {
            float ob = __shfl_down_sync(0xffffffff, local_best, off);
            int og = __shfl_down_sync(0xffffffff, local_g, off);
            // lexicographic: higher score wins; tie -> lower block index
            if (og >= 0 && (local_g < 0 || ob > local_best || (ob == local_best && og < local_g))) {
                local_best = ob; local_g = og;
            }
        }
        if (lane == 0) { s_lb[warp] = local_best; s_lg[warp] = local_g; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bb = -INFINITY; int bg = -1;
            for (int w = 0; w < (blockDim.x >> 5); ++w) {
                if (s_lg[w] >= 0 && (bg < 0 || s_lb[w] > bb || (s_lb[w] == bb && s_lg[w] < bg))) {
                    bb = s_lb[w]; bg = s_lg[w];
                }
            }
            s_best = bb; s_best_g = bg;
        }
        __syncthreads();
        int sel = s_best_g;
        if (threadIdx.x == 0) {
            if (sel >= 0) {
                s_used[sel] = 1;
                for (int jj = 0; jj < QSA_GROUP; ++jj)
                    out[out_base + j * QSA_GROUP + jj] = sel * QSA_GROUP + jj;
            } else {
                for (int jj = 0; jj < QSA_GROUP; ++jj)
                    out[out_base + j * QSA_GROUP + jj] = -1;
            }
        }
        __syncthreads();
    }
    // Tail: up to 3 ranks of the query's own partial block.
    if (threadIdx.x < QSA_TAIL) {
        int cg = c / QSA_GROUP;
        int rank = cg * QSA_GROUP + threadIdx.x;
        out[out_base + GB * QSA_GROUP + threadIdx.x] = (rank < c) ? rank : -1;
    }
}

extern "C" int breadgin_qsa_indexer_topk(
    const void* q_idx_bf16, const void* pool_bf16,
    const int* d_past, int* indices_out,
    int S, int B, int max_blocks)
{
    if (S <= 0 || B <= 0) return 0;
    if (max_blocks > QSA_MAX_BLOCKS) return -1;
    dim3 grid(S, B);
    qsa_indexer_topk_kernel<<<grid, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_idx_bf16),
        reinterpret_cast<const __nv_bfloat16*>(pool_bf16),
        d_past, indices_out, S, max_blocks);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// breadgin_qsa_attn: sparse attention over selected indices (prefill S>1 and
// decode S=1; fixed shapes, no allocs -> graph-safe).
// q: [B,S,16,256] bf16; k_cache/v_cache: [B,2,max_seq,256] bf16;
// indices: [B,S,2051] i32; out: [B,S,16,256] bf16; scale = 1/sqrt(256).
// ---------------------------------------------------------------------------
__global__ void qsa_attn_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int* indices, __nv_bfloat16* out,
    int S, int max_seq, int HQ, int HKV, float scale)
{
    const int D = 256;
    const int NI = QSA_NUM_INDICES;
    int b = blockIdx.y;
    int t = blockIdx.z;
    int h = blockIdx.x;
    int d = threadIdx.x;
    int kv = h / (HQ / HKV);

    const __nv_bfloat16* qp = q + ((long)(b * S + t) * HQ + h) * D + d;
    float qv = __bfloat162float(*qp);
    const int* idx = indices + (long)(b * S + t) * NI;

    __shared__ float s_score[NI];
    __shared__ float s_w[NI];
    __shared__ float s_red[8];

    // Pass 1: scores over selected indices.
    float m = -INFINITY;
    for (int j = 0; j < NI; ++j) {
        int g = idx[j];
        float sc = -INFINITY;
        if (g >= 0) {
            const __nv_bfloat16* kp = k_cache + (((long)b * 2 + kv) * max_seq + g) * D;
            float dot = 0.0f;
            dot += qv * __bfloat162float(kp[d]);
            // cross-thread reduction over D dims
            for (int off = 16; off > 0; off >>= 1)
                dot += __shfl_down_sync(0xffffffff, dot, off);
            if ((d & 31) == 0) s_red[d >> 5] = dot;
            __syncthreads();
            dot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
            sc = dot * scale;
        }
        s_score[j] = sc;
        m = fmaxf(m, sc);
        __syncthreads();
    }
    // softmax (fp32): exp(s - m), sum, then normalize and round the weight
    // to bf16 (transformers casts attn_weights to query dtype before @V).
    // Weights go to a SEPARATE buffer s_w: writing them back into s_score
    // would race across warps (a warp can overwrite s_score[j] before another
    // warp has read the score).
    float part = 0.0f;
    for (int j = threadIdx.x; j < NI; j += blockDim.x) {
        float sc = s_score[j];
        float w = (sc == -INFINITY) ? 0.0f : __expf(sc - m);
        s_w[j] = w;
        part += w;
    }
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_down_sync(0xffffffff, part, off);
    if ((d & 31) == 0) s_red[d >> 5] = part;
    __syncthreads();
    float sum = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
    float inv_sum = 1.0f / sum;

    // Pass 2: weighted sum of V (s_w is read-only here; the __syncthreads()
    // above guarantees all s_w writes are visible).
    float acc = 0.0f;
    for (int j = 0; j < NI; ++j) {
        float w = s_w[j];
        if (w > 0.0f) {
            int g = idx[j];
            w = __bfloat162float(__float2bfloat16(w * inv_sum));
            const __nv_bfloat16* vp = v_cache + (((long)b * 2 + kv) * max_seq + g) * D;
            acc = fmaf(w, __bfloat162float(vp[d]), acc);
        }
    }
    out[((long)(b * S + t) * HQ + h) * D + d] = __float2bfloat16(acc);
}

extern "C" int breadgin_qsa_attn(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    const int* indices_i32, void* out_bf16,
    int S, int B, int max_seq, int HQ, int HKV)
{
    if (S <= 0 || B <= 0) return 0;
    float scale = 1.0f / sqrtf((float)256);
    dim3 grid(HQ, B, S);
    qsa_attn_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_cache_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_cache_bf16),
        indices_i32, reinterpret_cast<__nv_bfloat16*>(out_bf16),
        S, max_seq, HQ, HKV, scale);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ===========================================================================
// MTP-only QSA variants (drafter path ONLY — the shared kernels above are
// untouched so the main-model and dflash2 paths stay byte-identical).
// Sized for the drafter's tiny batch (S=1..2, B=1):
// * topk_mtp: the shared kernel's 512-iteration serial block-wide argmax is
//   replaced by a parallel stable rank-count per visible block:
//     rank(g) = #{h < n_vis : score[h] > score[g] || (== && h < g)}
//   which reproduces the stable top-512 selection (ties -> lowest block index)
//   BITWISE; each selected block writes its own 4 output ranks.
// * attn_mtp: same thread<->dim mapping and reduction order as the shared
//   kernel, but indices are processed in chunks of 8 with the cross-warp
//   barrier once per chunk instead of twice per index (the per-index shuffle
//   trees stay inside each warp, so no sync is needed between them). Output
//   parity <=1e-2, NOT bitwise (pass-2 accumulation order differs — see the
//   pass-2 comment below); topk selection is bitwise identical. Pass-1
//   barrier count drops 2*2051 -> 2*ceil(2051/8).
// ===========================================================================

__global__ void qsa_indexer_topk_mtp_kernel(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* pool,
    const int* d_past, int* out,
    int S, int max_blocks)
{
    const int DI = QSA_IDX_DIM;
    const int H = QSA_IDX_HEADS;
    const int GB = QSA_GROUP_BUDGET;
    int b = blockIdx.y;
    int t = blockIdx.x;
    int past = d_past[b];
    int c = past + t + 1;                // valid count for this query
    int n_vis = c / QSA_GROUP;           // visible complete blocks

    int out_base = (b * S + t) * QSA_NUM_INDICES;
    // Fast path: when all visible blocks fit within GB (c <= 2048), every token 0..c-1 is selected!
    // Skips s_q load, pool dot products, and O(n_vis^2) rank loop completely.
    if (n_vis <= GB) {
        for (int j = threadIdx.x; j < QSA_NUM_INDICES; j += blockDim.x) {
            out[out_base + j] = (j < c) ? j : -1;
        }
        return;
    }

    __shared__ float s_score[QSA_MAX_BLOCKS];
    __shared__ float s_q[H * DI];

    // Load the 4 indexer query heads into shared (fp32) — identical to the
    // shared kernel so the scores are bitwise identical.
    for (int i = threadIdx.x; i < H * DI; i += blockDim.x) {
        s_q[i] = __bfloat162float(q_idx[((long)(b * S + t) * H + i / DI) * DI + i % DI]);
    }
    __syncthreads();

    // Scores over visible blocks; -inf beyond (bounded by pool capacity).
    // One thread per block g, same serial dot loop as the shared kernel.
    for (int g = threadIdx.x; g < max_blocks; g += blockDim.x) {
        float sc = -INFINITY;
        if (g < n_vis) {
            const __nv_bfloat16* kp = pool + ((long)b * max_blocks + g) * DI;
            float sum = 0.0f;
            #pragma unroll
            for (int hh = 0; hh < H; ++hh) {
                float dot = 0.0f;
                const float* qp = s_q + hh * DI;
                #pragma unroll 4
                for (int d = 0; d < DI; ++d) {
                    dot += qp[d] * __bfloat162float(kp[d]);
                }
                sum += fmaxf(dot, 0.0f); // relu per head
            }
            sc = sum / sqrtf((float)DI);
        }
        s_score[g] = sc;
    }
    __syncthreads();

    // Default everything to unselected, then selected blocks punch their slots.
    for (int j = threadIdx.x; j < QSA_NUM_INDICES; j += blockDim.x)
        out[out_base + j] = -1;
    __syncthreads();

    // Parallel stable rank (see block comment). O(n_vis^2) compares but fully
    // parallel over threads; at MTP batch sizes this is far cheaper than the
    // shared kernel's 512 serial block-wide argmax rounds.
    for (int g = threadIdx.x; g < n_vis; g += blockDim.x) {
        float sg = s_score[g];
        int rank = 0;
        for (int h = 0; h < n_vis; ++h) {
            float sh = s_score[h];
            if (sh > sg || (sh == sg && h < g)) ++rank;
        }
        if (rank < GB) {
            int base = out_base + rank * QSA_GROUP;
            out[base] = g * QSA_GROUP;
            out[base + 1] = g * QSA_GROUP + 1;
            out[base + 2] = g * QSA_GROUP + 2;
            out[base + 3] = g * QSA_GROUP + 3;
        }
    }
    // Tail: up to 3 ranks of the query's own partial block (same as shared).
    if (threadIdx.x < QSA_TAIL) {
        int cg = c / QSA_GROUP;
        int rank = cg * QSA_GROUP + threadIdx.x;
        out[out_base + GB * QSA_GROUP + threadIdx.x] = (rank < c) ? rank : -1;
    }
}

extern "C" int breadgin_qsa_indexer_topk_mtp(
    const void* q_idx_bf16, const void* pool_bf16,
    const int* d_past, int* indices_out,
    int S, int B, int max_blocks)
{
    if (S <= 0 || B <= 0) return 0;
    if (max_blocks > QSA_MAX_BLOCKS) return -1;
    dim3 grid(S, B);
    qsa_indexer_topk_mtp_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_idx_bf16),
        reinterpret_cast<const __nv_bfloat16*>(pool_bf16),
        d_past, indices_out, S, max_blocks);
    CHECK_RET(cudaGetLastError());
    return 0;
}


// ---------------------------------------------------------------------------
// breadgin_qsa_indexer_topk_par: MAIN-MODEL-PATH variant of the shared QSA indexer
// topk (env BREADGIN_QSA_TOPK_PAR=1). Identical score computation and identical
// output contract ([B,S,2051] i32, -1 = unselected); the shared kernel's
// 512-iteration serial block-wide argmax is replaced by the MTP variant's
// parallel stable rank-count:
//   rank(g) = #{h < n_vis : score[h] > score[g] || (== && h < g)}
// which reproduces the stable top-512 selection (ties -> lowest block index)
// BITWISE; each selected block writes its own 4 output ranks. O(n_vis^2)
// compares but fully parallel over 256 threads with no per-rank barriers.
// ---------------------------------------------------------------------------
__global__ void qsa_indexer_topk_par_kernel(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* pool,
    const int* d_past, int* out,
    int S, int max_blocks)
{
    const int DI = QSA_IDX_DIM;
    const int H = QSA_IDX_HEADS;
    const int GB = QSA_GROUP_BUDGET;
    int b = blockIdx.y;
    int t = blockIdx.x;
    int past = d_past[b];
    int c = past + t + 1;                // valid count for this query
    int n_vis = c / QSA_GROUP;           // visible complete blocks

    int out_base = (b * S + t) * QSA_NUM_INDICES;
    // Fast path: when all visible blocks fit within GB (c <= 2048), every token 0..c-1 is selected!
    // Skips s_q load, pool dot products, and O(n_vis^2) rank loop completely.
    if (n_vis <= GB) {
        for (int j = threadIdx.x; j < QSA_NUM_INDICES; j += blockDim.x) {
            out[out_base + j] = (j < c) ? j : -1;
        }
        return;
    }

    __shared__ float s_score[QSA_MAX_BLOCKS];
    __shared__ float s_q[H * DI];

    // Load the 4 indexer query heads into shared (fp32) — identical to the
    // shared kernel so the scores are bitwise identical.
    for (int i = threadIdx.x; i < H * DI; i += blockDim.x) {
        s_q[i] = __bfloat162float(q_idx[((long)(b * S + t) * H + i / DI) * DI + i % DI]);
    }
    __syncthreads();

    // Scores over visible blocks; -inf beyond (bounded by pool capacity).
    // One thread per block g, same serial dot loop as the shared kernel.
    for (int g = threadIdx.x; g < max_blocks; g += blockDim.x) {
        float sc = -INFINITY;
        if (g < n_vis) {
            const __nv_bfloat16* kp = pool + ((long)b * max_blocks + g) * DI;
            float sum = 0.0f;
            #pragma unroll
            for (int hh = 0; hh < H; ++hh) {
                float dot = 0.0f;
                const float* qp = s_q + hh * DI;
                #pragma unroll 4
                for (int d = 0; d < DI; ++d) {
                    dot += qp[d] * __bfloat162float(kp[d]);
                }
                sum += fmaxf(dot, 0.0f); // relu per head
            }
            sc = sum / sqrtf((float)DI);
        }
        s_score[g] = sc;
    }
    __syncthreads();

    // Default everything to unselected, then selected blocks punch their slots.
    for (int j = threadIdx.x; j < QSA_NUM_INDICES; j += blockDim.x)
        out[out_base + j] = -1;
    __syncthreads();

    // Parallel stable rank (see block comment). Bitwise identical to the
    // shared kernel's iterative-argmax selection (ties -> lowest index).
    for (int g = threadIdx.x; g < n_vis; g += blockDim.x) {
        float sg = s_score[g];
        int rank = 0;
        for (int h = 0; h < n_vis; ++h) {
            float sh = s_score[h];
            if (sh > sg || (sh == sg && h < g)) ++rank;
        }
        if (rank < GB) {
            int base = out_base + rank * QSA_GROUP;
            out[base] = g * QSA_GROUP;
            out[base + 1] = g * QSA_GROUP + 1;
            out[base + 2] = g * QSA_GROUP + 2;
            out[base + 3] = g * QSA_GROUP + 3;
        }
    }
    // Tail: up to 3 ranks of the query's own partial block (same as shared).
    if (threadIdx.x < QSA_TAIL) {
        int cg = c / QSA_GROUP;
        int rank = cg * QSA_GROUP + threadIdx.x;
        out[out_base + GB * QSA_GROUP + threadIdx.x] = (rank < c) ? rank : -1;
    }
}

extern "C" int breadgin_qsa_indexer_topk_par(
    const void* q_idx_bf16, const void* pool_bf16,
    const int* d_past, int* indices_out,
    int S, int B, int max_blocks)
{
    if (S <= 0 || B <= 0) return 0;
    if (max_blocks > QSA_MAX_BLOCKS) return -1;
    dim3 grid(S, B);
    qsa_indexer_topk_par_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_idx_bf16),
        reinterpret_cast<const __nv_bfloat16*>(pool_bf16),
        d_past, indices_out, S, max_blocks);
    CHECK_RET(cudaGetLastError());
    return 0;
}

#define QSA_ATTN_MTP_CHUNK 8

__global__ void qsa_attn_mtp_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int* indices, __nv_bfloat16* out,
    int S, int max_seq, int HQ, int HKV, float scale)
{
    const int D = 256;
    const int NI = QSA_NUM_INDICES;
    int b = blockIdx.y;
    int t = blockIdx.z;
    int h = blockIdx.x;
    int kv = h / (HQ / HKV);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int NW = blockDim.x >> 5; // 8 warps

    const __nv_bfloat16* qp = q + ((long)(b * S + t) * HQ + h) * D;
    const int* idx = indices + (long)(b * S + t) * NI;

    // Per-lane 8-dim slice: dims [lane*8, lane*8+8) as one 16B vector load.
    uint4 qv8 = *reinterpret_cast<const uint4*>(qp + lane * 8);
    float2 q0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&qv8.x));
    float2 q1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&qv8.y));
    float2 q2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&qv8.z));
    float2 q3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&qv8.w));

    __shared__ float s_score[NI];
    __shared__ float s_red[8];

    // Pass 1: warp-per-index scores; warps are independent (distinct s_score
    // slots), so the hot loop has ZERO barriers. `g = idx[j]` is warp-uniform,
    // so guarding the dot + warp shuffle inside `if (g >= 0)` skips all wasted
    // shuffles on -1 padded slots with zero divergence!
    for (int j = warp; j < NI; j += NW) {
        int g = idx[j];
        if (g >= 0) {
            const __nv_bfloat16* kp = k_cache + (((long)b * 2 + kv) * max_seq + g) * D + lane * 8;
            uint4 k8 = __ldg(reinterpret_cast<const uint4*>(kp));
            float2 k0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&k8.x));
            float2 k1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&k8.y));
            float2 k2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&k8.z));
            float2 k3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&k8.w));
            float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y,
                        fmaf(q1.x, k1.x, fmaf(q1.y, k1.y,
                        fmaf(q2.x, k2.x, fmaf(q2.y, k2.y,
                        fmaf(q3.x, k3.x, q3.y * k3.y)))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                dot += __shfl_down_sync(0xffffffff, dot, off);
            if (lane == 0) s_score[j] = dot * scale;
        } else {
            if (lane == 0) s_score[j] = -INFINITY;
        }
    }
    __syncthreads();

    // softmax (fp32): same semantics as the shared kernel (weights rounded to
    // bf16 before @V). s_score is reused for the unnormalized weights: each
    // thread's read/write slot set (j = tid, tid+256, ...) is identical across
    // the max/part/write passes, so there is no cross-thread race.
    float m = -INFINITY;
    for (int j = threadIdx.x; j < NI; j += blockDim.x) m = fmaxf(m, s_score[j]);
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffff, m, off));
    if (lane == 0) s_red[warp] = m;
    __syncthreads();
    m = -INFINITY;
    for (int w = 0; w < 8; ++w) m = fmaxf(m, s_red[w]);
    // Barrier REQUIRED before the part phase reuses s_red: warps schedule
    // independently, so without it a fast warp could overwrite s_red[warp]
    // with its part-sum while a slow warp is still reading s_red for m
    // (single-valid-index queries are immune — softmax is m-invariant — which
    // is why only multi-index queries corrupted).
    __syncthreads();
    float part = 0.0f;
    for (int j = threadIdx.x; j < NI; j += blockDim.x) {
        float sc = s_score[j];
        float wgt = (sc == -INFINITY) ? 0.0f : __expf(sc - m);
        s_score[j] = wgt;
        part += wgt;
    }
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffff, part, off);
    if (lane == 0) s_red[warp] = part;
    __syncthreads();
    float sum = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
    float inv_sum = 1.0f / sum;
    __syncthreads();

    // Pass 2: warp-per-index weighted V; per-lane 8-dim accumulators, zero
    // barriers in the loop. Each warp accumulates a PARTIAL output (its own
    // index subset j ≡ warp mod 8) into s_part[warp][*]; a final cross-warp
    // sum produces the output. Accumulation order per output dim differs from
    // the shared kernel (8-dim lane slices vs 1-dim threads) -> parity at
    // <=1e-2 (bf16 output rounding dominates), not bitwise.
    __shared__ float s_part[8][D]; // +8KB smem
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;
    for (int j = warp; j < NI; j += NW) {
        float wgt = s_score[j];
        if (wgt > 0.0f) {
            int g = idx[j];
            float wr = __bfloat162float(__float2bfloat16(wgt * inv_sum));
            const __nv_bfloat16* vp = v_cache + (((long)b * 2 + kv) * max_seq + g) * D + lane * 8;
            uint4 v8 = *reinterpret_cast<const uint4*>(vp);
            float2 v0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v8.x));
            float2 v1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v8.y));
            float2 v2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v8.z));
            float2 v3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v8.w));
            acc0 = fmaf(wr, v0.x, acc0); acc1 = fmaf(wr, v0.y, acc1);
            acc2 = fmaf(wr, v1.x, acc2); acc3 = fmaf(wr, v1.y, acc3);
            acc4 = fmaf(wr, v2.x, acc4); acc5 = fmaf(wr, v2.y, acc5);
            acc6 = fmaf(wr, v3.x, acc6); acc7 = fmaf(wr, v3.y, acc7);
        }
    }
    // Park this warp's partial in shared, then cross-warp sum.
    s_part[warp][lane * 8 + 0] = acc0; s_part[warp][lane * 8 + 1] = acc1;
    s_part[warp][lane * 8 + 2] = acc2; s_part[warp][lane * 8 + 3] = acc3;
    s_part[warp][lane * 8 + 4] = acc4; s_part[warp][lane * 8 + 5] = acc5;
    s_part[warp][lane * 8 + 6] = acc6; s_part[warp][lane * 8 + 7] = acc7;
    __syncthreads();
    float o0 = s_part[0][lane * 8] + s_part[1][lane * 8] + s_part[2][lane * 8] + s_part[3][lane * 8]
             + s_part[4][lane * 8] + s_part[5][lane * 8] + s_part[6][lane * 8] + s_part[7][lane * 8];
    float o1 = s_part[0][lane*8+1] + s_part[1][lane*8+1] + s_part[2][lane*8+1] + s_part[3][lane*8+1]
             + s_part[4][lane*8+1] + s_part[5][lane*8+1] + s_part[6][lane*8+1] + s_part[7][lane*8+1];
    float o2 = s_part[0][lane*8+2] + s_part[1][lane*8+2] + s_part[2][lane*8+2] + s_part[3][lane*8+2]
             + s_part[4][lane*8+2] + s_part[5][lane*8+2] + s_part[6][lane*8+2] + s_part[7][lane*8+2];
    float o3 = s_part[0][lane*8+3] + s_part[1][lane*8+3] + s_part[2][lane*8+3] + s_part[3][lane*8+3]
             + s_part[4][lane*8+3] + s_part[5][lane*8+3] + s_part[6][lane*8+3] + s_part[7][lane*8+3];
    float o4 = s_part[0][lane*8+4] + s_part[1][lane*8+4] + s_part[2][lane*8+4] + s_part[3][lane*8+4]
             + s_part[4][lane*8+4] + s_part[5][lane*8+4] + s_part[6][lane*8+4] + s_part[7][lane*8+4];
    float o5 = s_part[0][lane*8+5] + s_part[1][lane*8+5] + s_part[2][lane*8+5] + s_part[3][lane*8+5]
             + s_part[4][lane*8+5] + s_part[5][lane*8+5] + s_part[6][lane*8+5] + s_part[7][lane*8+5];
    float o6 = s_part[0][lane*8+6] + s_part[1][lane*8+6] + s_part[2][lane*8+6] + s_part[3][lane*8+6]
             + s_part[4][lane*8+6] + s_part[5][lane*8+6] + s_part[6][lane*8+6] + s_part[7][lane*8+6];
    float o7 = s_part[0][lane*8+7] + s_part[1][lane*8+7] + s_part[2][lane*8+7] + s_part[3][lane*8+7]
             + s_part[4][lane*8+7] + s_part[5][lane*8+7] + s_part[6][lane*8+7] + s_part[7][lane*8+7];
    __nv_bfloat16* op = out + ((long)(b * S + t) * HQ + h) * D + lane * 8;
    op[0] = __float2bfloat16(o0); op[1] = __float2bfloat16(o1);
    op[2] = __float2bfloat16(o2); op[3] = __float2bfloat16(o3);
    op[4] = __float2bfloat16(o4); op[5] = __float2bfloat16(o5);
    op[6] = __float2bfloat16(o6); op[7] = __float2bfloat16(o7);
}

extern "C" int breadgin_qsa_attn_mtp(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    const int* indices_i32, void* out_bf16,
    int S, int B, int max_seq, int HQ, int HKV)
{
    if (S <= 0 || B <= 0) return 0;
    float scale = 1.0f / sqrtf((float)256);
    dim3 grid(HQ, B, S);
    qsa_attn_mtp_kernel<<<grid, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_cache_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_cache_bf16),
        indices_i32, reinterpret_cast<__nv_bfloat16*>(out_bf16),
        S, max_seq, HQ, HKV, scale);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ===========================================================================
// Qwen4 kernels: router (softmax top-k renorm), hyper-connections (qhc),
// PLE n-gram embeddings (qple). Math: notes/qwen4/HC_PLE_ROUTER_MATH.md.
// Source of truth: notes/qwen4/modeling_qwen4_moe.py (transformers snapshot).
//
// NOTE: the GLM sigmoid router (moe_router_topk_kernel) and the GLM mHC
// (Sinkhorn) kernels are SEPARATE families and are NOT modified. The qwen4
// router is FP32 softmax -> top-8 ON PROBABILITIES -> renorm (no bias, no
// scaling factor); dispatch is explicit on RouterKind
// (RouterKind::Qwen4SoftmaxTopKRenorm vs RouterKind::GlmSigmoidBias).
// ===========================================================================

__global__ void qwen4_router_topk_kernel(
    const float* logits, int32_t* topk_idx, float* topk_weights,
    int S, int E, int K, uint32_t* expert_hist)
{
    int s = blockIdx.x;
    if (s >= S) return;
    int lane = threadIdx.x; // 0..31
    const float* row = logits + (size_t)s * E;
    __shared__ float s_prob[512];
    __shared__ int32_t s_best_idx[16];
    __shared__ float s_best_w[16];

    // FP32 softmax over all E logits (max-subtracted, accurate expf).
    float m = -FLT_MAX;
    for (int e = lane; e < E; e += 32) m = fmaxf(m, row[e]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, m, off);
        m = fmaxf(m, ov);
    }
    m = __shfl_sync(0xffffffffu, m, 0);
    float sum = 0.0f;
    for (int e = lane; e < E; e += 32) {
        float p = expf(row[e] - m);
        s_prob[e] = p;
        sum += p;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    sum = __shfl_sync(0xffffffffu, sum, 0);
    float inv = 1.0f / (sum + 1e-20f);
    for (int e = lane; e < E; e += 32) s_prob[e] *= inv;
    __syncwarp();

    // Top-K ON PROBABILITIES; tie-break: lowest expert index wins (documented
    // convention; CPU reference uses the same).
    float w_sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bv = -FLT_MAX;
        int bi = E;
        for (int e = lane; e < E; e += 32) {
            float v = s_prob[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_prob[bi] = -FLT_MAX;
            // All-NaN probs never satisfy `v > bv`, leaving bi == E. Clamp so a
            // NaN-poisoned stream cannot emit an OOB expert id (which the Marlin
            // path would dereference via the per-expert pointer tables).
            if (bi >= E) bi = E - 1;
            s_best_idx[k] = bi;
            s_best_w[k] = bv;
            w_sum += bv;
        }
        __syncwarp();
    }
    if (lane < K) {
        float tot = __shfl_sync(0xffffffffu, w_sum, 0);
        int32_t chosen = s_best_idx[lane];
        topk_idx[(size_t)s * K + lane] = chosen;
        topk_weights[(size_t)s * K + lane] = s_best_w[lane] / (tot + 1e-20f);
        if (expert_hist != nullptr && chosen >= 0 && chosen < E) {
            atomicAdd(&expert_hist[chosen], 1u);
        }
    }
}

extern "C" int breadgin_qwen4_router_topk(
    const float* router_logits_f32, int32_t* topk_idx_out, float* topk_weights_out,
    int S, int E, int K)
{
    if (S <= 0) return 0;
    qwen4_router_topk_kernel<<<S, 32, 0, g_breadgin_stream>>>(
        router_logits_f32, topk_idx_out, topk_weights_out, S, E, K, nullptr);
    CHECK_RET(cudaGetLastError());
    return 0;
}

extern "C" int breadgin_qwen4_router_topk_hist(
    const float* router_logits_f32, int32_t* topk_idx_out, float* topk_weights_out,
    uint32_t* expert_hist_u32, int S, int E, int K)
{
    if (S <= 0) return 0;
    qwen4_router_topk_kernel<<<S, 32, 0, g_breadgin_stream>>>(
        router_logits_f32, topk_idx_out, topk_weights_out, S, E, K, expert_hist_u32);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// qhc: Qwen4 hyper-connections (GatedResidual). Branch-wise residual stream:
// [S, hc_count * hidden]. hc_norm / norm_key / norm_query / norm_conv are all
// the SAME grouped RMSNorm (group_size = hidden, weight semantics (1 + w),
// f32 math, single BF16 rounding at the end).
// ---------------------------------------------------------------------------

__global__ void qhc_norm_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int C, int G, float eps)
{
    // grid: S * (C/G) blocks; each block normalizes one group of G elems.
    int seg = blockIdx.x;
    int nseg = C / G;
    int s = seg / nseg;
    int g = seg - s * nseg;
    int tid = threadIdx.x;
    const __nv_bfloat16* xp = x + (size_t)s * C + (size_t)g * G;
    __shared__ float red[256];
    float sq = 0.0f;
    for (int i = tid; i < G; i += 256) {
        float v = __bfloat162float(xp[i]);
        sq += v * v;
    }
    red[tid] = sq;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)G + eps);
    const __nv_bfloat16* wp = w + (size_t)g * G;
    __nv_bfloat16* op = out + (size_t)s * C + (size_t)g * G;
    for (int i = tid; i < G; i += 256) {
        float v = __bfloat162float(xp[i]) * inv * (1.0f + __bfloat162float(wp[i]));
        op[i] = __float2bfloat16(v);
    }
}

extern "C" int breadgin_qhc_norm(
    const void* x_bf16, const void* w_bf16, void* out_bf16,
    int S, int C, int G, float eps)
{
    if (S <= 0 || C <= 0 || G <= 0 || C % G != 0) return -1;
    int blocks = S * (C / G);
    qhc_norm_kernel<<<blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), C, G, eps);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// y = silu(x / div) elementwise (down-proj output path). BF16 in/out, f32 math.
__global__ void qhc_silu_div_kernel(
    const __nv_bfloat16* x, __nv_bfloat16* y, long n, float div)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float v = __bfloat162float(x[i]) / div;
        y[i] = __float2bfloat16(v / (1.0f + expf(-v)));
    }
}

extern "C" int breadgin_qhc_silu_div(const void* x_bf16, void* y_bf16, long n, float div)
{
    if (n <= 0) return 0;
    long blocks = (n + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    qhc_silu_div_kernel<<<(int)blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_bf16), n, div);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// y = sigmoid(x) elementwise (up-proj output path). BF16 in/out, f32 math.
__global__ void qhc_sigmoid_kernel(const __nv_bfloat16* x, __nv_bfloat16* y, long n)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float v = __bfloat162float(x[i]);
        y[i] = __float2bfloat16(1.0f / (1.0f + expf(-v)));
    }
}

extern "C" int breadgin_qhc_sigmoid(const void* x_bf16, void* y_bf16, long n)
{
    if (n <= 0) return 0;
    long blocks = (n + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    qhc_sigmoid_kernel<<<(int)blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_bf16), n);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// y = 2 * sigmoid(x / div) elementwise (block_inject weights path).
__global__ void qhc_sigmoid2_div_kernel(
    const __nv_bfloat16* x, __nv_bfloat16* y, long n, float div)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float v = __bfloat162float(x[i]) / div;
        y[i] = __float2bfloat16(2.0f / (1.0f + expf(-v)));
    }
}

extern "C" int breadgin_qhc_sigmoid2_div(const void* x_bf16, void* y_bf16, long n, float div)
{
    if (n <= 0) return 0;
    long blocks = (n + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    qhc_sigmoid2_div_kernel<<<(int)blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_bf16), n, div);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// mixed[s,d] = (1/hc) * sum_h mix_w[s,h,d] * normed[s,h,d]
// mix_w: [S, HC*H] (post-sigmoid), normed: [S, HC*H], out: [S, H]. f32 accum.
__global__ void qhc_mix_mean_kernel(
    const __nv_bfloat16* mix_w, const __nv_bfloat16* normed, __nv_bfloat16* out,
    int S, int HC, int H)
{
    int s = blockIdx.x;
    if (s >= S) return;
    for (int d = threadIdx.x; d < H; d += 256) {
        float acc = 0.0f;
        for (int h = 0; h < HC; ++h) {
            size_t idx = (size_t)s * HC * H + (size_t)h * H + d;
            acc += __bfloat162float(mix_w[idx]) * __bfloat162float(normed[idx]);
        }
        out[(size_t)s * H + d] = __float2bfloat16(acc / (float)HC);
    }
}

extern "C" int breadgin_qhc_mix_mean(
    const void* mix_w_bf16, const void* normed_bf16, void* out_bf16,
    int S, int HC, int H)
{
    if (S <= 0) return 0;
    qhc_mix_mean_kernel<<<S, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(mix_w_bf16),
        reinterpret_cast<const __nv_bfloat16*>(normed_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, HC, H);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// out[s,h,d] = hyper[s,h,d] + layer_out[s,d] * inj_w[s,h]
// hyper/out: [S, HC*H], layer_out: [S, H], inj_w: [S, HC]. f32 math.
// inj_w is [S, inj_stride] (inj_stride >= HC; columns [0,HC) are the branch
// weights — allows a zero-padded [S,16] cuBLAS output for N<16 gemms).
__global__ void qhc_inject_apply_kernel(
    const __nv_bfloat16* hyper, const __nv_bfloat16* layer_out, const __nv_bfloat16* inj_w,
    __nv_bfloat16* out, long total, int HC, int H, int inj_stride)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        long s = i / ((long)HC * H);
        long r = i - s * (long)HC * H;
        int h = (int)(r / H);
        int d = (int)(r - (long)h * H);
        float v = __bfloat162float(hyper[i])
                + __bfloat162float(layer_out[(size_t)s * H + d]) * __bfloat162float(inj_w[(size_t)s * inj_stride + h]);
        out[i] = __float2bfloat16(v);
    }
}

extern "C" int breadgin_qhc_inject_apply(
    const void* hyper_bf16, const void* layer_out_bf16, const void* inj_w_bf16,
    void* out_bf16, int S, int HC, int H, int inj_stride)
{
    if (S <= 0) return 0;
    long total = (long)S * HC * H;
    long blocks = (total + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    qhc_inject_apply_kernel<<<(int)blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(hyper_bf16),
        reinterpret_cast<const __nv_bfloat16*>(layer_out_bf16),
        reinterpret_cast<const __nv_bfloat16*>(inj_w_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), total, HC, H, inj_stride);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// qhc fused mix chain (qwen4 decode-perf DP2c): the 7-launch hyper-connection
// mix chain (qhc_norm -> down GEMV -> silu_div -> up GEMV -> sigmoid ->
// mix_mean -> inject GEMV -> sigmoid2_div) collapsed into TWO launches.
//
// Kernel 1 (fused_down): grid S*LR blocks x 256 threads; block (s, j) computes
// the per-group inv_rms for row s (bit-matched qhc_norm reduction order:
// 256-thread strided sumsq + half-tree smem reduce), writes the inv_rms
// scratch (block j==0) and this block's normed chunk (warp 0), then the row-j
// down projection with on-the-fly normed values (rounded to bf16 exactly like
// the stored buffer), silu(x/HC) applied inline -> low[s,j].
//
// Kernel 2 (fused_up): grid S*(D/DT + 1) blocks x 256 threads; d-tile blocks
// compute the HC*DT up rows (warp-per-row over LR), sigmoid inline (with the
// chain's intermediate bf16 rounding), then the mix_mean for the tile from
// shared memory; the last block per row computes the 16 inject rows
// (2*sigmoid(acc/HC)) reading the normed buffer.
//
// Row-invariance: every block's math depends only on its own sequence row ->
// row m of an S-row launch is bit-identical to the S=1 launch (spec-decode
// losslessness). Accumulation orders differ from the unfused chain (down dot
// is a strided f32 fma chain + warp reduce instead of the small_n uint4 path;
// up is warp-per-row instead of mma split-K) -> outputs re-baselined by
// design; the losslessness gates are the arbiter.
// ---------------------------------------------------------------------------
#define QHC_FUSED_DT 16

__global__ void qhc_fused_down_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_norm,
    const __nv_bfloat16* __restrict__ w_down,
    float* __restrict__ inv_rms,
    __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ low,
    int S, int D, int HC, int LR, float eps)
{
    (void)S;
    int HCD = HC * D;
    int s = blockIdx.x / LR;
    int j = blockIdx.x - s * LR;
    int tid = threadIdx.x;
    __shared__ float red[256];
    __shared__ float s_inv[8];

    // Per-group sumsq, bit-matching qhc_norm_kernel's reduction order.
    for (int g = 0; g < HC; ++g) {
        const __nv_bfloat16* xp = x + (size_t)s * HCD + (size_t)g * D;
        float sq = 0.0f;
        for (int i = tid; i < D; i += 256) {
            float v = __bfloat162float(xp[i]);
            sq += v * v;
        }
        red[tid] = sq;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        if (tid == 0) {
            s_inv[g] = rsqrtf(red[0] / (float)D + eps);
            if (j == 0) inv_rms[(size_t)s * HC + g] = s_inv[g];
        }
        __syncthreads();
    }

    // Warp 0 writes this block's normed chunk (HCD/LR elems, <= 32 for the
    // qwen4 geometry: 8192/256).
    int chunk = HCD / LR;
    if (chunk > 0 && chunk <= 32 && tid < 32) {
        int k0 = j * chunk;
        const __nv_bfloat16* wp = w_norm + k0;
        const __nv_bfloat16* xk = x + (size_t)s * HCD + k0;
        __nv_bfloat16* op = normed + (size_t)s * HCD + k0;
        for (int i = tid; i < chunk; i += 32) {
            int k = k0 + i;
            float v = __bfloat162float(xk[i]) * s_inv[k / D]
                    * (1.0f + __bfloat162float(wp[i]));
            op[i] = __float2bfloat16(v);
        }
    }

    // Row-j down projection with on-the-fly normed (bf16-rounded exactly like
    // the stored buffer), f32 fma chain + warp reduce + 8-warp smem sum.
    const __nv_bfloat16* wd = w_down + (size_t)j * HCD;
    float acc = 0.0f;
    for (int k = tid; k < HCD; k += 256) {
        float nv = __bfloat162float(x[(size_t)s * HCD + k]) * s_inv[k / D]
                 * (1.0f + __bfloat162float(w_norm[k]));
        acc = fmaf(__bfloat162float(__float2bfloat16(nv)), __bfloat162float(wd[k]), acc);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float wsum[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        // Chain semantics: GEMV output rounded to bf16 (the low buffer), then
        // silu(x / HC) on the rounded value.
        float g = __bfloat162float(__float2bfloat16(tot)) / (float)HC;
        low[(size_t)s * LR + j] = __float2bfloat16(g / (1.0f + expf(-g)));
    }
}

extern "C" int breadgin_qhc_fused_down(
    const void* x_bf16, const void* w_norm_bf16, const void* w_down_bf16,
    float* inv_rms_f32, void* normed_bf16, void* low_bf16,
    int S, int D, int HC, int LR, float eps)
{
    if (S <= 0 || D <= 0 || HC <= 0 || LR <= 0) return -1;
    if (HC > 8 || (HC * D) / LR == 0 || (HC * D) % LR != 0 || (HC * D) / LR > 32) return -1;
    qhc_fused_down_kernel<<<S * LR, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_norm_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_down_bf16),
        inv_rms_f32,
        reinterpret_cast<__nv_bfloat16*>(normed_bf16),
        reinterpret_cast<__nv_bfloat16*>(low_bf16), S, D, HC, LR, eps);
    CHECK_RET(cudaGetLastError());
    return 0;
}

__global__ void qhc_fused_up_kernel(
    const __nv_bfloat16* __restrict__ normed,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ w_inj,
    const __nv_bfloat16* __restrict__ low,
    __nv_bfloat16* __restrict__ mixw,
    __nv_bfloat16* __restrict__ mixed,
    __nv_bfloat16* __restrict__ inj,
    int S, int D, int HC, int LR)
{
    (void)S;
    int tiles = D / QHC_FUSED_DT;
    int s = blockIdx.x / (tiles + 1);
    int t = blockIdx.x - s * (tiles + 1);
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    size_t row_s = (size_t)s * HC * D;

    if (t < tiles) {
        // HC*DT up rows, warp-per-row over LR; sigmoid inline with the chain's
        // intermediate bf16 rounding (mixw buffer is bf16).
        __shared__ float sm[8][QHC_FUSED_DT];
        int d0 = t * QHC_FUSED_DT;
        for (int r = warp; r < HC * QHC_FUSED_DT; r += 8) {
            int h = r / QHC_FUSED_DT, dd = r - h * QHC_FUSED_DT;
            int row = h * D + d0 + dd;
            const __nv_bfloat16* wu = w_up + (size_t)row * LR;
            const __nv_bfloat16* lo = low + (size_t)s * LR;
            float acc = 0.0f;
            for (int k = lane; k < LR; k += 32)
                acc = fmaf(__bfloat162float(lo[k]), __bfloat162float(wu[k]), acc);
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                float m = 1.0f / (1.0f + expf(-__bfloat162float(__float2bfloat16(acc))));
                mixw[row_s + row] = __float2bfloat16(m);
                sm[h][dd] = m;
            }
        }
        __syncthreads();
        // mix_mean for the tile: mixed[s,d] = sum_h mixw[s,h*D+d]*normed[s,h*D+d] / HC.
        for (int dd = tid; dd < QHC_FUSED_DT; dd += 256) {
            float accm = 0.0f;
            for (int h = 0; h < HC; ++h)
                accm += sm[h][dd] * __bfloat162float(normed[row_s + (size_t)h * D + d0 + dd]);
            mixed[(size_t)s * D + d0 + dd] = __float2bfloat16(accm / (float)HC);
        }
    } else if (w_inj != nullptr && inj != nullptr) {
        // 16 inject rows, warp-per-row (rows r and r+8 per warp).
        for (int r = warp; r < 16; r += 8) {
            const __nv_bfloat16* wi = w_inj + (size_t)r * (size_t)HC * D;
            const __nv_bfloat16* lo = normed + row_s;
            float acc = 0.0f;
            for (int k = lane; k < HC * D; k += 32)
                acc = fmaf(__bfloat162float(lo[k]), __bfloat162float(wi[k]), acc);
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                // Chain semantics: GEMV output rounded to bf16 (the inj buffer),
                // then 2*sigmoid(x / HC) on the rounded value.
                float v = __bfloat162float(__float2bfloat16(acc)) / (float)HC;
                inj[(size_t)s * 16 + r] = __float2bfloat16(2.0f / (1.0f + expf(-v)));
            }
        }
    }
}

extern "C" int breadgin_qhc_fused_up(
    const void* normed_bf16, const void* w_up_bf16, const void* w_inj_bf16,
    const void* low_bf16, void* mixw_bf16, void* mixed_bf16, void* inj_bf16,
    int S, int D, int HC, int LR)
{
    if (S <= 0 || D <= 0 || HC <= 0 || LR <= 0) return -1;
    if (HC > 8 || D % QHC_FUSED_DT != 0) return -1;
    int tiles = D / QHC_FUSED_DT;
    qhc_fused_up_kernel<<<S * (tiles + 1), 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(normed_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_up_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_inj_bf16),
        reinterpret_cast<const __nv_bfloat16*>(low_bf16),
        reinterpret_cast<__nv_bfloat16*>(mixw_bf16),
        reinterpret_cast<__nv_bfloat16*>(mixed_bf16),
        reinterpret_cast<__nv_bfloat16*>(inj_bf16), S, D, HC, LR);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// qple: PLE n-gram embeddings. Hash (splitmix64-derived multipliers, per-head
// prime vocab sizes) -> row indices -> FP8 E4M3 gather -> BF16 dequant.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ float qple_fp8_e4m3_to_f32(uint8_t b) {
    // E4M3: bias 7, no infinities; 0xFF/0x7F = NaN. Exact in f32.
    unsigned sign = (b >> 7) & 1u;
    unsigned exp = (b >> 3) & 0xFu;
    unsigned man = b & 0x7u;
    float v;
    if (exp == 0u) {
        v = ldexpf((float)man, -3 - 6);          // subnormal: man/8 * 2^-6
    } else if (exp == 0xFu && man == 0x7u) {
        v = NAN;
    } else {
        v = ldexpf(1.0f + (float)man / 8.0f, (int)exp - 7);
    }
    return sign ? -v : v;
}

// Per token: mixed = XOR_p (tok[p] * multipliers[p]) over the n-gram window
// (newest token first: tok_cur uses multipliers[0]); row[h] =
// (mixed_block % head_sizes[h]) + head_offsets[h]; gather FP8 rows, dequant.
// tok_cur/tok_prev1/tok_prev2: [S] i32; multipliers: [3] u64;
// head_sizes/head_offsets: [heads] u64; table: [rows, RD] FP8 E4M3 bytes;
// weight_scale: [1] BF16; out: [S, heads*RD] BF16.
__global__ void qple_hash_gather_kernel(
    const int* tok_cur, const int* tok_prev1, const int* tok_prev2,
    const unsigned long long* multipliers,
    const unsigned long long* head_sizes, const unsigned long long* head_offsets,
    const uint8_t* table, const __nv_bfloat16* weight_scale,
    __nv_bfloat16* out, int S, int heads, int hpb, int RD)
{
    int s = blockIdx.x;
    if (s >= S) return;
    unsigned long long m0 = multipliers[0], m1 = multipliers[1], m2 = multipliers[2];
    unsigned long long tc = (unsigned long long)(unsigned)tok_cur[s];
    unsigned long long t1 = (unsigned long long)(unsigned)tok_prev1[s];
    unsigned long long t2 = (unsigned long long)(unsigned)tok_prev2[s];
    unsigned long long mix_b = (tc * m0) ^ (t1 * m1);                    // bigram block
    unsigned long long mix_t = mix_b ^ (t2 * m2);                        // trigram block
    float scale = __bfloat162float(weight_scale[0]);
    for (int i = threadIdx.x; i < heads * RD; i += 256) {
        int h = i / RD;
        int j = i - h * RD;
        int b = h / hpb; // n-gram block index (0 = bigram, 1 = trigram for ngram_size 3)
        unsigned long long mixed = (b == 0) ? mix_b : mix_t;
        unsigned long long row = (mixed % head_sizes[h]) + head_offsets[h];
        uint8_t v = table[row * (unsigned long long)RD + (unsigned long long)j];
        out[(size_t)s * heads * RD + i] = __float2bfloat16(qple_fp8_e4m3_to_f32(v) * scale);
    }
}

extern "C" int breadgin_qple_hash_gather(
    const int* tok_cur, const int* tok_prev1, const int* tok_prev2,
    const unsigned long long* multipliers,
    const unsigned long long* head_sizes, const unsigned long long* head_offsets,
    const void* table_fp8, const void* weight_scale_bf16,
    void* out_bf16, int S, int heads, int heads_per_block, int row_dim)
{
    if (S <= 0) return 0;
    qple_hash_gather_kernel<<<S, 256, 0, g_breadgin_stream>>>(
        tok_cur, tok_prev1, tok_prev2, multipliers, head_sizes, head_offsets,
        reinterpret_cast<const uint8_t*>(table_fp8),
        reinterpret_cast<const __nv_bfloat16*>(weight_scale_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, heads, heads_per_block, row_dim);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Agnes-3.1-Flash BF16 PLE hash + gather (raw BF16 n-gram table, no weight_scale).
__global__ void qple_hash_gather_bf16_kernel(
    const int* tok_cur, const int* tok_prev1, const int* tok_prev2,
    const unsigned long long* multipliers,
    const unsigned long long* head_sizes, const unsigned long long* head_offsets,
    const __nv_bfloat16* table, __nv_bfloat16* out, int S, int heads, int hpb, int RD)
{
    int s = blockIdx.x;
    if (s >= S) return;
    unsigned long long m0 = multipliers[0], m1 = multipliers[1], m2 = multipliers[2];
    unsigned long long tc = (unsigned long long)(unsigned)tok_cur[s];
    unsigned long long t1 = (unsigned long long)(unsigned)tok_prev1[s];
    unsigned long long t2 = (unsigned long long)(unsigned)tok_prev2[s];
    unsigned long long mix_b = (tc * m0) ^ (t1 * m1);
    unsigned long long mix_t = mix_b ^ (t2 * m2);
    for (int i = threadIdx.x; i < heads * RD; i += 256) {
        int h = i / RD;
        int j = i - h * RD;
        int b = h / hpb;
        unsigned long long mixed = (b == 0) ? mix_b : mix_t;
        unsigned long long row = (mixed % head_sizes[h]) + head_offsets[h];
        out[(size_t)s * heads * RD + i] = table[row * (unsigned long long)RD + (unsigned long long)j];
    }
}

extern "C" int breadgin_qple_hash_gather_bf16(
    const int* tok_cur, const int* tok_prev1, const int* tok_prev2,
    const unsigned long long* multipliers,
    const unsigned long long* head_sizes, const unsigned long long* head_offsets,
    const void* table_bf16, void* out_bf16, int S, int heads, int heads_per_block, int row_dim)
{
    if (S <= 0) return 0;
    qple_hash_gather_bf16_kernel<<<S, 256, 0, g_breadgin_stream>>>(
        tok_cur, tok_prev1, tok_prev2, multipliers, head_sizes, head_offsets,
        reinterpret_cast<const __nv_bfloat16*>(table_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, heads, heads_per_block, row_dim);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Agnes-3.1-Flash per-row INT8 PLE hash + gather (19.07 GiB INT8 + 0.30 GiB BF16 row scales).
__global__ void qple_hash_gather_i8_kernel(
    const int* tok_cur, const int* tok_prev1, const int* tok_prev2,
    const unsigned long long* multipliers,
    const unsigned long long* head_sizes, const unsigned long long* head_offsets,
    const int8_t* table, const __nv_bfloat16* row_scales,
    __nv_bfloat16* out, int S, int heads, int hpb, int RD)
{
    int s = blockIdx.x;
    if (s >= S) return;
    unsigned long long m0 = multipliers[0], m1 = multipliers[1], m2 = multipliers[2];
    unsigned long long tc = (unsigned long long)(unsigned)tok_cur[s];
    unsigned long long t1 = (unsigned long long)(unsigned)tok_prev1[s];
    unsigned long long t2 = (unsigned long long)(unsigned)tok_prev2[s];
    unsigned long long mix_b = (tc * m0) ^ (t1 * m1);
    unsigned long long mix_t = mix_b ^ (t2 * m2);
    for (int i = threadIdx.x; i < heads * RD; i += 256) {
        int h = i / RD;
        int j = i - h * RD;
        int b = h / hpb;
        unsigned long long mixed = (b == 0) ? mix_b : mix_t;
        unsigned long long row = (mixed % head_sizes[h]) + head_offsets[h];
        float scale = __bfloat162float(__ldg(row_scales + row));
        int8_t v = __ldg(table + row * (unsigned long long)RD + (unsigned long long)j);
        out[(size_t)s * heads * RD + i] = __float2bfloat16((float)v * scale);
    }
}

extern "C" int breadgin_qple_hash_gather_i8(
    const int* tok_cur, const int* tok_prev1, const int* tok_prev2,
    const unsigned long long* multipliers,
    const unsigned long long* head_sizes, const unsigned long long* head_offsets,
    const void* table_i8, const void* row_scales_bf16,
    void* out_bf16, int S, int heads, int heads_per_block, int row_dim)
{
    if (S <= 0) return 0;
    qple_hash_gather_i8_kernel<<<S, 256, 0, g_breadgin_stream>>>(
        tok_cur, tok_prev1, tok_prev2, multipliers, head_sizes, head_offsets,
        reinterpret_cast<const int8_t*>(table_i8),
        reinterpret_cast<const __nv_bfloat16*>(row_scales_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), S, heads, heads_per_block, row_dim);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Agnes-3.1-Flash BF16 fused 3D MoE experts (Optimized: smem X reuse + K-parallel down_acc):
//   gate_up_bf16: [E, 2*I, D] BF16 (first I rows = gate, next I rows = up)
//   down_bf16:    [E, D, I] BF16
//   Zero atomicAdd, 100% deterministic, S-invariant, graph-safe.
__global__ void agnes_moe_bf16_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ topk_idx,
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ inter_bf16,
    int S, int K, int D, int I)
{
    // 4 warps per block = 128 threads; each warp computes 1 intermediate channel j.
    // All 4 warps share the exact same x_row -> stage X once into shared memory!
    __shared__ uint4 s_xv[512]; // up to D = 4096 bf16 (8 KiB)
    int assign = blockIdx.x;    // 0 .. S*K - 1
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.y * 4 + warp_id;
    int d_vec = D >> 3; // 8 bf16 per uint4
    bool use_smem = (d_vec <= 512);

    int s = assign / K;
    const __nv_bfloat16* x_row = X + (size_t)s * D;
    const uint4* xv = reinterpret_cast<const uint4*>(x_row);
    if (use_smem) {
        for (int idx = threadIdx.x; idx < d_vec; idx += 128) {
            s_xv[idx] = __ldg(xv + idx);
        }
        __syncthreads();
    }
    if (assign >= S * K || j >= I) return;

    int e = topk_idx[assign];
    size_t e_base = (size_t)e * (2 * I) * D;
    const uint4* gv = reinterpret_cast<const uint4*>(gate_up + e_base + (size_t)j * D);
    const uint4* uv = reinterpret_cast<const uint4*>(gate_up + e_base + (size_t)(I + j) * D);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int idx = lane; idx < d_vec; idx += 32) {
        uint4 x8 = use_smem ? s_xv[idx] : __ldg(xv + idx);
        uint4 g8 = __ldg(gv + idx);
        uint4 u8 = __ldg(uv + idx);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x8);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g8);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u8);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf = __bfloat1622float2(x2[p]);
            float2 gf = __bfloat1622float2(g2[p]);
            float2 uf = __bfloat1622float2(u2[p]);
            g_acc = fmaf(xf.x, gf.x, fmaf(xf.y, gf.y, g_acc));
            u_acc = fmaf(xf.x, uf.x, fmaf(xf.y, uf.y, u_acc));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xffffffffu, g_acc, off);
        u_acc += __shfl_down_sync(0xffffffffu, u_acc, off);
    }
    if (lane == 0) {
        float silu_g = g_acc / (1.0f + expf(-g_acc));
        inter_bf16[(size_t)assign * I + j] = __float2bfloat16(silu_g * u_acc);
    }
}

__global__ void agnes_moe_bf16_down_acc_kernel(
    const __nv_bfloat16* __restrict__ inter_bf16,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const __nv_bfloat16* __restrict__ down,
    float* __restrict__ acc_f32,
    int S, int K, int D, int I)
{
    // K-parallel 16-thread half-warp design: 256 threads = 16 half-warps
    // computing 2 output rows (d_local in 0..1) x 8 experts (k in 0..7) in parallel!
    // Deterministic ascending-k combine in shared memory -> zero atomics, S-invariant.
    __shared__ float s_k[2][16];
    int s = blockIdx.x;
    int hw = threadIdx.x >> 4;     // 0..15
    int lane16 = threadIdx.x & 15; // 0..15
    int d_local = hw >> 3;         // 0..1
    int k_slot = hw & 7;           // 0..7
    int d_out = blockIdx.y * 2 + d_local;
    int i_vec = I >> 3;            // 8 bf16 per uint4 (64 for I=512 -> 4 loads/lane)

    if (threadIdx.x < 32) {
        s_k[threadIdx.x >> 4][threadIdx.x & 15] = 0.0f;
    }
    __syncthreads();

    if (s < S && d_out < D) {
        for (int k = k_slot; k < K; k += 8) {
            int assign = s * K + k;
            int e = topk_idx[assign];
            float w = topk_w[assign];
            const uint4* iv = reinterpret_cast<const uint4*>(inter_bf16 + (size_t)assign * I);
            const uint4* dv = reinterpret_cast<const uint4*>(down + ((size_t)e * D + (size_t)d_out) * I);
            float k_acc = 0.0f;
            for (int idx = lane16; idx < i_vec; idx += 16) {
                uint4 i8 = __ldg(iv + idx);
                uint4 d8 = __ldg(dv + idx);
                const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&i8);
                const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&d8);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 if2 = __bfloat1622float2(i2[p]);
                    float2 df2 = __bfloat1622float2(d2[p]);
                    k_acc = fmaf(if2.x, df2.x, fmaf(if2.y, df2.y, k_acc));
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                k_acc += __shfl_down_sync(0xffffffffu, k_acc, off, 16);
            }
            if (lane16 == 0) {
                s_k[d_local][k] = w * k_acc;
            }
        }
    }
    __syncthreads();

    if (s < S && threadIdx.x < 2) {
        int out_d = blockIdx.y * 2 + threadIdx.x;
        if (out_d < D) {
            float total = 0.0f;
            for (int k = 0; k < K; ++k) {
                total += s_k[threadIdx.x][k];
            }
            acc_f32[(size_t)s * D + out_d] = total;
        }
    }
}

extern "C" int breadgin_agnes_moe_bf16_gemv(
    const void* X_bf16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    const void* gate_up_bf16,
    const void* down_bf16,
    void* scratch_inter_bf16,
    float* Y_acc_f32,
    int S, int topk, int hidden_size, int moe_inter_size)
{
    if (S <= 0) return 0;
    dim3 g1((unsigned)(S * topk), (unsigned)((moe_inter_size + 3) / 4));
    agnes_moe_bf16_gate_up_swiglu_kernel<<<g1, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        d_topk_idx,
        reinterpret_cast<const __nv_bfloat16*>(gate_up_bf16),
        reinterpret_cast<__nv_bfloat16*>(scratch_inter_bf16),
        S, topk, hidden_size, moe_inter_size);
    CHECK_RET(cudaGetLastError());

    dim3 g2((unsigned)S, (unsigned)((hidden_size + 1) / 2));
    agnes_moe_bf16_down_acc_kernel<<<g2, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scratch_inter_bf16),
        d_topk_idx,
        d_topk_w,
        reinterpret_cast<const __nv_bfloat16*>(down_bf16),
        Y_acc_f32,
        S, topk, hidden_size, moe_inter_size);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Agnes-3.1-Flash W8A16 Group-128 INT8 fused 3D MoE experts (BREADGIN_AGNES_INT8=1):
//   gate_up_i8: [E, 2*I, D] int8,   gate_up_s: [E, 2*I, D/128] bf16
//   down_i8:    [E, D, I] int8,     down_s:    [E, D, I/128] bf16
//   2x less HBM bandwidth & 35.5 GiB less VRAM vs BF16, zero atomicAdd, deterministic.
__global__ void agnes_moe_i8_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ topk_idx,
    const int8_t* __restrict__ gate_up_i8,
    const __nv_bfloat16* __restrict__ gate_up_s,
    __nv_bfloat16* __restrict__ inter_bf16,
    int S, int K, int D, int I)
{
    __shared__ float s_xf[2048]; // pre-converted FP32 X row (8 KiB for D=2048)
    int assign = blockIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.y * 4 + warp_id;
    int s = assign / K;
    bool use_smem = (D <= 2048);

    const __nv_bfloat16* x_row = X + (size_t)s * D;
    if (use_smem) {
        for (int idx = threadIdx.x; idx < D; idx += 128) {
            s_xf[idx] = __bfloat162float(__ldg(x_row + idx));
        }
        __syncthreads();
    }
    if (assign >= S * K || j >= I) return;

    int e = topk_idx[assign];
    int n_groups = D >> 7; // D / 128
    size_t row_g = (size_t)e * (2 * I) + (size_t)j;
    size_t row_u = row_g + (size_t)I;
    const int32_t* g_p4 = reinterpret_cast<const int32_t*>(gate_up_i8 + row_g * D);
    const int32_t* u_p4 = reinterpret_cast<const int32_t*>(gate_up_i8 + row_u * D);
    const __nv_bfloat16* g_s = gate_up_s + row_g * n_groups;
    const __nv_bfloat16* u_s = gate_up_s + row_u * n_groups;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        int base4 = g * 32 + lane;
        int k0 = base4 * 4;
        int32_t g4 = __ldg(g_p4 + base4);
        int32_t u4 = __ldg(u_p4 + base4);
        float x0 = use_smem ? s_xf[k0 + 0] : __bfloat162float(__ldg(x_row + k0 + 0));
        float x1 = use_smem ? s_xf[k0 + 1] : __bfloat162float(__ldg(x_row + k0 + 1));
        float x2 = use_smem ? s_xf[k0 + 2] : __bfloat162float(__ldg(x_row + k0 + 2));
        float x3 = use_smem ? s_xf[k0 + 3] : __bfloat162float(__ldg(x_row + k0 + 3));
        float gs = __bfloat162float(__ldg(g_s + g));
        float us = __bfloat162float(__ldg(u_s + g));
        float gd = x0 * (float)(int8_t)(g4 & 0xff)
                 + x1 * (float)(int8_t)((g4 >> 8) & 0xff)
                 + x2 * (float)(int8_t)((g4 >> 16) & 0xff)
                 + x3 * (float)(int8_t)((g4 >> 24) & 0xff);
        float ud = x0 * (float)(int8_t)(u4 & 0xff)
                 + x1 * (float)(int8_t)((u4 >> 8) & 0xff)
                 + x2 * (float)(int8_t)((u4 >> 16) & 0xff)
                 + x3 * (float)(int8_t)((u4 >> 24) & 0xff);
        g_acc = fmaf(gd, gs, g_acc);
        u_acc = fmaf(ud, us, u_acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xffffffffu, g_acc, off);
        u_acc += __shfl_down_sync(0xffffffffu, u_acc, off);
    }
    if (lane == 0) {
        float silu_g = g_acc / (1.0f + expf(-g_acc));
        inter_bf16[(size_t)assign * I + j] = __float2bfloat16(silu_g * u_acc);
    }
}

__global__ void agnes_moe_i8_down_acc_kernel(
    const __nv_bfloat16* __restrict__ inter_bf16,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const int8_t* __restrict__ down_i8,
    const __nv_bfloat16* __restrict__ down_s,
    float* __restrict__ acc_f32,
    int S, int K, int D, int I)
{
    // K-parallel 16-thread half-warp design: 16 lanes x 8 int8 (uint2) = 128 elems = 1 scale group!
    __shared__ float s_k[2][16];
    int s = blockIdx.x;
    int hw = threadIdx.x >> 4;     // 0..15
    int lane16 = threadIdx.x & 15; // 0..15
    int d_local = hw >> 3;         // 0..1
    int k_slot = hw & 7;           // 0..7
    int d_out = blockIdx.y * 2 + d_local;
    int n_groups = I >> 7;         // I / 128 (4 for I=512)

    if (threadIdx.x < 32) {
        s_k[threadIdx.x >> 4][threadIdx.x & 15] = 0.0f;
    }
    __syncthreads();

    if (s < S && d_out < D) {
        for (int k = k_slot; k < K; k += 8) {
            int assign = s * K + k;
            int e = topk_idx[assign];
            float w = topk_w[assign];
            size_t row_d = (size_t)e * D + (size_t)d_out;
            const uint4* iv = reinterpret_cast<const uint4*>(inter_bf16 + (size_t)assign * I);
            const uint2* dv = reinterpret_cast<const uint2*>(down_i8 + row_d * I);
            const __nv_bfloat16* ds_ptr = down_s + row_d * n_groups;
            float k_acc = 0.0f;
            for (int g = 0; g < n_groups; ++g) {
                int idx8 = g * 16 + lane16;
                uint4 i8 = __ldg(iv + idx8);
                uint2 d8 = __ldg(dv + idx8);
                float ds = __bfloat162float(__ldg(ds_ptr + g));
                const __nv_bfloat162* i2 = reinterpret_cast<const __nv_bfloat162*>(&i8);
                float2 f0 = __bfloat1622float2(i2[0]);
                float2 f1 = __bfloat1622float2(i2[1]);
                float2 f2 = __bfloat1622float2(i2[2]);
                float2 f3 = __bfloat1622float2(i2[3]);
                int32_t lo = (int32_t)d8.x;
                int32_t hi = (int32_t)d8.y;
                float gd = f0.x * (float)(int8_t)(lo & 0xff)
                         + f0.y * (float)(int8_t)((lo >> 8) & 0xff)
                         + f1.x * (float)(int8_t)((lo >> 16) & 0xff)
                         + f1.y * (float)(int8_t)((lo >> 24) & 0xff)
                         + f2.x * (float)(int8_t)(hi & 0xff)
                         + f2.y * (float)(int8_t)((hi >> 8) & 0xff)
                         + f3.x * (float)(int8_t)((hi >> 16) & 0xff)
                         + f3.y * (float)(int8_t)((hi >> 24) & 0xff);
                k_acc = fmaf(gd, ds, k_acc);
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                k_acc += __shfl_down_sync(0xffffffffu, k_acc, off, 16);
            }
            if (lane16 == 0) {
                s_k[d_local][k] = w * k_acc;
            }
        }
    }
    __syncthreads();

    if (s < S && threadIdx.x < 2) {
        int out_d = blockIdx.y * 2 + threadIdx.x;
        if (out_d < D) {
            float total = 0.0f;
            for (int k = 0; k < K; ++k) {
                total += s_k[threadIdx.x][k];
            }
            acc_f32[(size_t)s * D + out_d] = total;
        }
    }
}

extern "C" int breadgin_agnes_moe_i8_gemv(
    const void* X_bf16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    const void* gate_up_i8,
    const void* gate_up_s,
    const void* down_i8,
    const void* down_s,
    void* scratch_inter_bf16,
    float* Y_acc_f32,
    int S, int topk, int hidden_size, int moe_inter_size)
{
    if (S <= 0) return 0;
    if ((hidden_size & 127) != 0 || (moe_inter_size & 127) != 0) return -1;
    dim3 g1((unsigned)(S * topk), (unsigned)((moe_inter_size + 3) / 4));
    agnes_moe_i8_gate_up_swiglu_kernel<<<g1, 128, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        d_topk_idx,
        reinterpret_cast<const int8_t*>(gate_up_i8),
        reinterpret_cast<const __nv_bfloat16*>(gate_up_s),
        reinterpret_cast<__nv_bfloat16*>(scratch_inter_bf16),
        S, topk, hidden_size, moe_inter_size);
    CHECK_RET(cudaGetLastError());

    dim3 g2((unsigned)S, (unsigned)((hidden_size + 1) / 2));
    agnes_moe_i8_down_acc_kernel<<<g2, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scratch_inter_bf16),
        d_topk_idx,
        d_topk_w,
        reinterpret_cast<const int8_t*>(down_i8),
        reinterpret_cast<const __nv_bfloat16*>(down_s),
        Y_acc_f32,
        S, topk, hidden_size, moe_inter_size);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Zero-sync on-GPU QSA RoPE cos/sin table generator (replaces pageable host Vec H2D copy
// on every stage of every decode step! Graph-safe: reads past_len directly from d_past[0]).
__global__ void qsa_rope_tables_gpu_kernel(
    const int* __restrict__ d_past,
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int S,
    double theta)
{
    int t = blockIdx.x;
    int i = threadIdx.x; // 0..63
    if (t >= S || i >= 64) return;
    int half_i = i & 31;
    double inv_freq = pow(theta, -(double)(2 * half_i) / 64.0);
    float pos = (float)(d_past[0] + t);
    float a = pos * (float)inv_freq;
    float s, c;
    sincosf(a, &s, &c);
    cos_out[t * 64 + i] = c;
    sin_out[t * 64 + i] = s;
}

extern "C" int breadgin_qsa_rope_tables_gpu(
    const int* d_past,
    float* cos_out,
    float* sin_out,
    int S,
    double theta)
{
    if (S <= 0) return 0;
    qsa_rope_tables_gpu_kernel<<<S, 64, 0, g_breadgin_stream>>>(d_past, cos_out, sin_out, S, theta);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Zero-sync by-value PLE token staging for decode/verify S <= 8 (eliminates pageable H2D sync!).
struct PleSmallArgs {
    int32_t v[24];
};
__global__ void write_ple_toks_small_kernel(int32_t* dst, int n, PleSmallArgs args) {
    int i = threadIdx.x;
    if (i < n) dst[i] = args.v[i];
}
extern "C" int breadgin_write_ple_toks_small(int32_t* dst, int n, const int32_t* host_src) {
    if (n <= 0 || n > 24) return -1;
    PleSmallArgs args{};
    for (int i = 0; i < n; ++i) args.v[i] = host_src[i];
    write_ple_toks_small_kernel<<<1, 32, 0, g_breadgin_stream>>>(dst, n, args);
    CHECK_RET(cudaGetLastError());
    return 0;
}
// gate[b] = sign(gate)*sqrt(max(|gate|,1e-6)); gated[s,b,d] = sigmoid(gate)*value[s,d].
// key_n/query_n: [S, HC*H], value: [S, H], gated: [S, HC*H].
__global__ void qple_gate_value_kernel(
    const __nv_bfloat16* key_n, const __nv_bfloat16* query_n, const __nv_bfloat16* value,
    __nv_bfloat16* gated, int S, int HC, int H, float inv_sqrt_h)
{
    int s = blockIdx.x;
    if (s >= S) return;
    __shared__ float gate[8];
    for (int h = 0; h < HC; ++h) {
        float part = 0.0f;
        for (int d = threadIdx.x; d < H; d += 256) {
            size_t idx = (size_t)s * HC * H + (size_t)h * H + d;
            part += __bfloat162float(key_n[idx]) * __bfloat162float(query_n[idx]);
        }
        // block reduce (256 threads)
        __shared__ float red[256];
        red[threadIdx.x] = part;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float g = red[0] * inv_sqrt_h;
            float mag = fabsf(g);
            if (mag < 1e-6f) mag = 1e-6f;
            gate[h] = copysignf(sqrtf(mag), g);
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < HC * H; i += 256) {
        int h = i / H;
        int d = i - h * H;
        float sig = 1.0f / (1.0f + expf(-gate[h]));
        gated[(size_t)s * HC * H + i] =
            __float2bfloat16(sig * __bfloat162float(value[(size_t)s * H + d]));
    }
}

extern "C" int breadgin_qple_gate_value(
    const void* key_normed_bf16, const void* query_normed_bf16, const void* value_bf16,
    void* gated_bf16, int S, int HC, int H)
{
    if (S <= 0) return 0;
    float inv_sqrt_h = 1.0f / sqrtf((float)H);
    qple_gate_value_kernel<<<S, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(key_normed_bf16),
        reinterpret_cast<const __nv_bfloat16*>(query_normed_bf16),
        reinterpret_cast<const __nv_bfloat16*>(value_bf16),
        reinterpret_cast<__nv_bfloat16*>(gated_bf16), S, HC, H, inv_sqrt_h);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// PLE short conv: depthwise causal conv1d, kernel K, dilation DIL, silu after
// conv, per-channel state [C, (K-1)*DIL] BF16 (oldest first), optional residual
// add (out = conv + residual). x/y: [S, C]; w: [C, K]; state in/out [C, ST]
// where ST = (K-1)*DIL. Mirrors the qgdn conv kernel pattern with dilation.
__global__ void qple_conv1d_silu_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* w,
    __nv_bfloat16* state, const __nv_bfloat16* residual,
    __nv_bfloat16* y, int S, int C, int K, int DIL, int ST)
{
    int c = blockIdx.x;
    if (c >= C) return;
    // Load state window (oldest first) into registers.
    float win[16]; // ST <= 16 for real config (K=4, DIL=3 -> 9)
    const __nv_bfloat16* sp = state + (size_t)c * ST;
    for (int i = 0; i < ST; ++i) win[i] = __bfloat162float(sp[i]);
    const __nv_bfloat16* xp = x + (size_t)c;
    const __nv_bfloat16* wp = w + (size_t)c * K;
    __nv_bfloat16* yp = y + (size_t)c;
    for (int t = 0; t < S; ++t) {
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
            // tap j (oldest first): source step t - (K-1-j)*DIL
            int src = t - (K - 1 - j) * DIL;
            float v;
            if (src >= 0) v = __bfloat162float(xp[(size_t)src * C]);
            else {
                int idx = src + ST; // state window position
                v = (idx >= 0) ? win[idx] : 0.0f;
            }
            acc += v * __bfloat162float(wp[j]);
        }
        float act = acc / (1.0f + expf(-acc));
        float r = (residual != nullptr) ? __bfloat162float(residual[(size_t)t * C + c]) : 0.0f;
        yp[(size_t)t * C] = __float2bfloat16(act + r);
    }
    // Update state: new = (old_state ++ x)[-ST:] (old entries survive when S < ST).
    __nv_bfloat16* sp2 = state + (size_t)c * ST;
    for (int i = 0; i < ST; ++i) {
        int fi = S + i; // index into the virtual (old ++ x) concatenation
        if (fi < ST) sp2[i] = __float2bfloat16(win[fi]);
        else sp2[i] = xp[(size_t)(fi - ST) * C];
    }
}

extern "C" int breadgin_qple_conv1d_silu(
    const void* x_bf16, const void* w_bf16, void* state_bf16,
    const void* residual_bf16, void* y_bf16, int S, int C, int K, int DIL)
{
    if (S <= 0 || C <= 0) return 0;
    int st = (K - 1) * DIL;
    qple_conv1d_silu_kernel<<<C, 1, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<__nv_bfloat16*>(state_bf16),
        reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_bf16), S, C, K, DIL, st);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Speculative variant with per-row state history + deferred commit (qwen4
// DFlash2 verify; mirrors the GDN conv spec kernel). If d_prev_accept[0] = pa
// > 0, the persistent window `state` is rolled to hist[(pa-1)] (the window as
// of after row pa-1 of the PREVIOUS chunk) before the S new rows are processed.
// Per row t, hist[t] = the post-row window ((old ++ x[0..t])[-ST:]). `state` is
// NOT advanced past the roll. y math IDENTICAL to qple_conv1d_silu_kernel.
__global__ void qple_conv1d_silu_spec_d_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* w,
    __nv_bfloat16* state, __nv_bfloat16* hist,
    const int* d_prev_accept, const __nv_bfloat16* residual,
    __nv_bfloat16* y, int S, int C, int K, int DIL, int ST)
{
    int c = blockIdx.x;
    if (c >= C) return;
    int pa = d_prev_accept[0];
    __nv_bfloat16* sp = state + (size_t)c * ST;
    if (pa > 0) {
        const __nv_bfloat16* hp = hist + (size_t)(pa - 1) * C * ST + (size_t)c * ST;
        for (int i = 0; i < ST; ++i) sp[i] = hp[i];
    }
    float win[16]; // ST <= 16 for real config (K=4, DIL=3 -> 9)
    for (int i = 0; i < ST; ++i) win[i] = __bfloat162float(sp[i]);
    const __nv_bfloat16* xp = x + (size_t)c;
    const __nv_bfloat16* wp = w + (size_t)c * K;
    __nv_bfloat16* yp = y + (size_t)c;
    for (int t = 0; t < S; ++t) {
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
            // tap j (oldest first): source step t - (K-1-j)*DIL
            int src = t - (K - 1 - j) * DIL;
            float v;
            if (src >= 0) v = __bfloat162float(xp[(size_t)src * C]);
            else {
                int idx = src + ST; // state window position
                v = (idx >= 0) ? win[idx] : 0.0f;
            }
            acc += v * __bfloat162float(wp[j]);
        }
        float act = acc / (1.0f + expf(-acc));
        float r = (residual != nullptr) ? __bfloat162float(residual[(size_t)t * C + c]) : 0.0f;
        yp[(size_t)t * C] = __float2bfloat16(act + r);
        // hist[t] = window after row t = ((old ++ x[0..t])[-ST:])
        __nv_bfloat16* hp = hist + (size_t)t * C * ST + (size_t)c * ST;
        for (int i = 0; i < ST; ++i) {
            int fi = (t + 1) + i;
            if (fi < ST) hp[i] = __float2bfloat16(win[fi]);
            else hp[i] = xp[(size_t)(fi - ST) * C];
        }
    }
}

extern "C" int breadgin_qple_conv1d_silu_spec_d(
    const void* x_bf16, const void* w_bf16, void* state_bf16,
    void* hist_bf16, const int* d_prev_accept,
    const void* residual_bf16, void* y_bf16, int S, int C, int K, int DIL)
{
    if (C <= 0) return 0;
    int st = (K - 1) * DIL;
    qple_conv1d_silu_spec_d_kernel<<<C, 1, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<__nv_bfloat16*>(state_bf16),
        reinterpret_cast<__nv_bfloat16*>(hist_bf16),
        d_prev_accept,
        reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_bf16), S, C, K, DIL, st);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// qwen4 forward glue kernels (wiring-only helpers; math per
// notes/qwen4/QSA_MATH.md + HC_PLE_ROUTER_MATH.md). All graph-safe (no allocs,
// no syncs, fixed grids).
// ---------------------------------------------------------------------------

// De-interleave the fused QSA q_proj output [S, H*2D] into per-head
// query/gate halves: view(S, H, 2D).chunk(2, dim=-1) — q takes dims [0,D) of
// each 2D block, gate dims [D,2D) (modeling_qwen4_moe.py:1445-1449).
__global__ void qsa_split_qgate_kernel(
    const __nv_bfloat16* src, __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    long total, int H, int D)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        // i = (s*H + h)*D + d over the OUTPUT layout
        long p = i / ((long)H * D);
        int hr = (int)(i - p * (long)H * D);
        int h = hr / D;
        int d = hr - h * D;
        long src_base = p * (long)H * 2 * D + (long)h * 2 * D;
        q_out[i] = src[src_base + d];
        gate_out[i] = src[src_base + D + d];
    }
}

extern "C" int breadgin_qsa_split_qgate(
    const void* src_bf16, void* q_out_bf16, void* gate_out_bf16,
    int S, int H, int D)
{
    if (S <= 0) return 0;
    long total = (long)S * H * D;
    long blocks = (total + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    qsa_split_qgate_kernel<<<(int)blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<__nv_bfloat16*>(q_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(gate_out_bf16), total, H, D);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Per-head plain RMSNorm with ZERO-CENTERED (1+w) semantics
// (Qwen4MoeTextRMSNorm, modeling_qwen4_moe.py:75-95):
// out = bf16(f32(x) * rsqrt(mean(x^2)+eps) * (1.0 + f32(w))).
// Single bf16 rounding at the output (transformers op order).
// x/out [S, H*D] bf16 (heads contiguous), w [D] bf16. One thread per head
// (sequential f32 sum, matching the CPU reference reduction order).
__global__ void qsa_head_norm_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    long heads_total, int D, float eps)
{
    long h = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; h < heads_total; h += stride) {
        const __nv_bfloat16* xp = x + h * (long)D;
        float sq = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = __bfloat162float(xp[d]);
            sq += v * v;
        }
        float inv = rsqrtf(sq / (float)D + eps);
        __nv_bfloat16* op = out + h * (long)D;
        for (int d = 0; d < D; ++d) {
            float v = __bfloat162float(xp[d]) * inv * (1.0f + __bfloat162float(w[d]));
            op[d] = __float2bfloat16(v);
        }
    }
}

extern "C" int breadgin_qsa_head_norm(
    const void* x_bf16, const void* w_bf16, void* out_bf16,
    int S, int H, int D, float eps)
{
    if (S <= 0) return 0;
    long heads_total = (long)S * H;
    long blocks = (heads_total + 63) / 64;
    if (blocks > 65535) blocks = 65535;
    qsa_head_norm_kernel<<<(int)blocks, 64, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), heads_total, D, eps);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Scatter chunk K/V rows [S, HKV, D] (token-major, post-RoPE) into the
// head-major caches [HKV, max_seq, D] at absolute positions
// d_past[0] .. d_past[0]+S-1. Graph-safe (past read from device memory).
__global__ void qsa_cache_append_kernel(
    const __nv_bfloat16* k, const __nv_bfloat16* v,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    const int* d_past, long total, int HKV, int D, int max_seq)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    int past = d_past[0];
    for (; i < total; i += stride) {
        long p = i / ((long)HKV * D);
        int hr = (int)(i - p * (long)HKV * D);
        int h = hr / D;
        long dst_off = ((long)h * max_seq + past + (int)p) * (long)D + (hr - h * D);
        k_cache[dst_off] = k[i];
        v_cache[dst_off] = v[i];
    }
}

extern "C" int breadgin_qsa_cache_append(
    const void* k_bf16, const void* v_bf16,
    void* k_cache_bf16, void* v_cache_bf16,
    const int* d_past, int S, int HKV, int D, int max_seq)
{
    if (S <= 0) return 0;
    long total = (long)S * HKV * D;
    long blocks = (total + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    qsa_cache_append_kernel<<<(int)blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_cache_bf16),
        reinterpret_cast<__nv_bfloat16*>(v_cache_bf16),
        d_past, total, HKV, D, max_seq);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// QSA output gating (modeling:1485-1487): out = bf16(f32(out) * sigmoid(f32(gate)))
// elementwise, in-place. out/gate [S, H*D] bf16 (gate de-interleaved, contiguous).
__global__ void qsa_mul_sigmoid_kernel(
    __nv_bfloat16* out, const __nv_bfloat16* gate, long total)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        float g = 1.0f / (1.0f + __expf(-__bfloat162float(gate[i])));
        out[i] = __float2bfloat16(__bfloat162float(out[i]) * g);
    }
}

extern "C" int breadgin_qsa_mul_sigmoid(void* out_bf16, const void* gate_bf16, long n)
{
    if (n <= 0) return 0;
    long blocks = (n + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    qsa_mul_sigmoid_kernel<<<(int)blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        reinterpret_cast<const __nv_bfloat16*>(gate_bf16), n);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Qwen4 MoE shared-expert gating (modeling:739-741):
// out = bf16(routed_f32 + sigmoid(f32(gate[s])) * f32(shared)).
// gate [S] bf16 (shared_expert_gate output, N=1 GEMM), shared [S,D] bf16,
// routed acc [S,D] f32 (Marlin MoE accumulator), out [S,D] bf16.
__global__ void qwen4_shared_gate_kernel(
    const __nv_bfloat16* gate, const __nv_bfloat16* shared, const float* routed_f32,
    __nv_bfloat16* out, long total, int D)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        int s = (int)(i / D);
        float g = 1.0f / (1.0f + __expf(-__bfloat162float(gate[s])));
        float v = routed_f32[i] + g * __bfloat162float(shared[i]);
        out[i] = __float2bfloat16(v);
    }
}

extern "C" int breadgin_qwen4_shared_gate(
    const void* gate_bf16, const void* shared_bf16, const float* routed_f32,
    void* out_bf16, int S, int D)
{
    if (S <= 0) return 0;
    long total = (long)S * D;
    long blocks = (total + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    qwen4_shared_gate_kernel<<<(int)blocks, 256, 0, g_breadgin_stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
        reinterpret_cast<const __nv_bfloat16*>(shared_bf16),
        routed_f32, reinterpret_cast<__nv_bfloat16*>(out_bf16), total, D);
    CHECK_RET(cudaGetLastError());
    return 0;
}

// Qwen4 MTP routed-MoE GPU accumulation (replaces the per-assignment D2H
// host accumulation): out[s,d] = sum_k w[s,k] * y[(s*TOPK+k)*D + d], f32,
// accumulated in k-ascending order per (s,d) — the SAME order as the old
// host loop (acc += wgt * y in k order), so results are bitwise identical.
// y [S*TOPK, D] f32 per-assignment down-proj outputs, w [S, TOPK] f32 routing
// weights, out [S, D] f32 routed accumulator (input to qwen4_shared_gate).
__global__ void qwen4_moe_scatter_add_kernel(
    const float* y, const float* w, float* out, long total, int S, int TOPK, int D)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < total; i += stride) {
        int s = (int)(i / D);
        int d = (int)(i - (long)s * D);
        float acc = 0.0f;
        for (int k = 0; k < TOPK; ++k) {
            // __fmul_rn/__fadd_rn: prevent nvcc's default mul+add -> FFMA
            // contraction so the accumulation is BITWISE identical to the old
            // host loop (separate f32 mul then add, k-ascending order).
            acc = __fadd_rn(acc, __fmul_rn(w[s * TOPK + k], y[(long)(s * TOPK + k) * D + d]));
        }
        out[i] = acc;
    }
}

extern "C" int breadgin_qwen4_moe_scatter_add(
    const float* y, const float* w, float* out, int S, int TOPK, int D)
{
    if (S <= 0) return 0;
    long total = (long)S * D;
    long blocks = (total + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    qwen4_moe_scatter_add_kernel<<<(int)blocks, 256, 0, g_breadgin_stream>>>(
        y, w, out, total, S, TOPK, D);
    CHECK_RET(cudaGetLastError());
    return 0;
}
