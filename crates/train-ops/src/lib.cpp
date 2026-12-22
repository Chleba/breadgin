// pybind11 module `breadgin_train_ops` — NemoChonk Part 2A (plan
// docs/NEMOCHONK_ONLINE_JEPA_AND_TRAINING_PLAN.md §2.2):
// frozen-expert MXFP4 MoE backward dX = dY @ W_e (all 512 routed experts
// frozen -> no dW), bound to the SM80 BF16-WMMA kernel
// `nemochonk_mxfp4_grouped_gemm_dx_bf16` in cuda/nemochonk_kernels.cu
// (full contract: file-top comment block there).
//
// Build (needs torch + CUDA toolkit): see README.md.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

extern "C" int breadgin_set_stream(void* stream);
extern "C" int nemochonk_mxfp4_grouped_gemm_dx_bf16(
    const void* dY_sorted_bf16,
    const void* h_sorted_bf16,
    const uint8_t* w_packed,
    const uint8_t* w_scales,
    const int32_t* csr_offsets,
    void* dX_sorted_bf16,
    int M, int E, int K, int N, float clamp_scale);

namespace {

torch::Tensor mxfp4_grouped_gemm_dx(
    torch::Tensor dY,
    torch::Tensor W_packed,
    torch::Tensor scales,
    torch::Tensor csr_offsets,
    double clamp_scale,
    c10::optional<torch::Tensor> h)
{
    TORCH_CHECK(dY.is_cuda(), "dY must be a CUDA tensor");
    TORCH_CHECK(dY.scalar_type() == torch::kBFloat16, "dY must be bf16");
    TORCH_CHECK(dY.dim() == 2 && dY.is_contiguous(), "dY must be contiguous [M, K]");
    const auto dev = dY.device();
    TORCH_CHECK(W_packed.is_cuda() && W_packed.device() == dev &&
                    W_packed.scalar_type() == torch::kUInt8 && W_packed.is_contiguous(),
                "W_packed must be contiguous CUDA uint8 [E, K, N/2] on same device as dY");
    TORCH_CHECK(scales.is_cuda() && scales.device() == dev &&
                    scales.scalar_type() == torch::kUInt8 && scales.is_contiguous(),
                "scales must be contiguous CUDA uint8 [E, K, N/32] on same device as dY");
    TORCH_CHECK(csr_offsets.is_cuda() && csr_offsets.device() == dev &&
                    csr_offsets.scalar_type() == torch::kInt32 && csr_offsets.is_contiguous(),
                "csr_offsets must be contiguous CUDA int32 [E+1] on same device as dY");

    const int64_t M = dY.size(0);
    const int64_t K = dY.size(1);
    const int64_t E = W_packed.size(0);
    TORCH_CHECK(W_packed.dim() == 3 && W_packed.size(1) == K,
                "W_packed must be [E, K, N/2] with K == dY.size(1)");
    const int64_t N = W_packed.size(2) * 2;
    TORCH_CHECK(scales.dim() == 3 && scales.size(0) == E && scales.size(1) == K && scales.size(2) == N / 32,
                "scales must be [E, K, N/32]");
    TORCH_CHECK(csr_offsets.numel() == E + 1, "csr_offsets must have E+1 entries");
    TORCH_CHECK(K % 32 == 0 && N % 64 == 0, "require K % 32 == 0, N % 64 == 0");

    if (h.has_value()) {
        TORCH_CHECK(clamp_scale > 0.0, "require clamp_scale > 0 when h is provided");
        const torch::Tensor& ht = *h;
        TORCH_CHECK(ht.is_cuda() && ht.device() == dev &&
                        ht.scalar_type() == torch::kBFloat16 && ht.is_contiguous() &&
                        ht.size(0) == M && ht.size(1) == K,
                    "h must be contiguous CUDA bf16 [M, K] on same device as dY (or None)");
    }

    // Multi-GPU safety (2x PP2 DDP on GPUs [0,1] + [2,3]): activate tensor's
    // CUDA device and bind the thread-local breadgin stream to PyTorch's
    // current CUDA stream so there are zero stream races or manual syncs!
    c10::cuda::CUDAGuard device_guard(dev);
    auto cur_stream = c10::cuda::getCurrentCUDAStream(dev.index());
    breadgin_set_stream(reinterpret_cast<void*>(cur_stream.stream()));

    torch::Tensor dX = torch::empty({M, N}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));

    // Optional debug CSR host-sync validation (disabled by default on hot path
    // to avoid per-layer GPU-CPU stalls; the CUDA kernel clamps [m_start, m_end]
    // into [0, M] for memory safety).
    if (const char* dbg = std::getenv("BREADGIN_TRAIN_OPS_DEBUG"); dbg && dbg[0] == '1') {
        auto csr_h = csr_offsets.to(torch::kCPU);
        const int32_t* p = csr_h.data_ptr<int32_t>();
        TORCH_CHECK(p[0] == 0 && p[E] == (int32_t)M, "csr_offsets must start at 0 and end at M");
        for (int64_t i = 1; i <= E; ++i) {
            TORCH_CHECK(p[i] >= p[i - 1] && p[i] <= (int32_t)M, "csr_offsets must be monotone in [0, M]");
        }
    }

    const int rc = nemochonk_mxfp4_grouped_gemm_dx_bf16(
        dY.data_ptr(),
        h.has_value() ? h->data_ptr() : nullptr,
        W_packed.data_ptr<uint8_t>(),
        scales.data_ptr<uint8_t>(),
        csr_offsets.data_ptr<int32_t>(),
        dX.data_ptr(),
        (int)M, (int)E, (int)K, (int)N, (float)clamp_scale);
    TORCH_CHECK(rc == 0, "nemochonk_mxfp4_grouped_gemm_dx_bf16 failed with code ", rc);
    return dX;
}

} // namespace

PYBIND11_MODULE(breadgin_train_ops, m) {
    m.doc() = "NemoChonk Part 2A training ops (frozen-expert MXFP4 backward dX)";
    m.def("mxfp4_grouped_gemm_dx", &mxfp4_grouped_gemm_dx,
          "Frozen-expert MXFP4 MoE backward dX = dY @ W_e (CSR-sorted rows; no dW).\n"
          "dY: bf16 [M, K] CUDA; W_packed: u8 [E, K, N/2]; scales: u8 [E, K, N/32] UE8M0;\n"
          "csr_offsets: i32 [E+1]; clamp_scale: float. h (optional): bf16 [M, K] saved\n"
          "forward pre-activation — when given, the clamped-ReLU^2 local derivative\n"
          "2*c*(1-(c/clamp)^2) is fused into dY; when None, pure dX = dY @ W.\n"
          "Executes directly on PyTorch's current CUDA stream on dY.device().",
          py::arg("dY"), py::arg("W_packed"), py::arg("scales"),
          py::arg("csr_offsets"), py::arg("clamp_scale"), py::arg("h") = py::none());
}