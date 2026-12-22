// pybind11 module `breadgin_train_ops` — NemoChonk Part 2A:
// Fused frozen-expert MXFP4 MoE forward (Y = X @ W_e^T + optional clamped-ReLU^2)
// and backward (dX = dY @ W_e + optional fused clamped-ReLU^2 derivative; all 512
// routed experts frozen -> zero dW), bound to SM80 WMMA kernels in
// `cuda/nemochonk_kernels.cu`.
//
// Syncs PyTorch's active CUDA device & stream via `c10::cuda::CUDAGuard` and
// `breadgin_set_stream(...)` on every call — safe across multi-GPU PP4 / 2xPP2
// with zero host stalls!
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <cstdint>

extern "C" int breadgin_set_stream(void* stream);

extern "C" int nemochonk_mxfp4_grouped_gemm_fwd_bf16(
    const void* X_sorted_bf16,
    const uint8_t* w_packed,
    const uint8_t* w_scales,
    const int32_t* csr_offsets,
    void* Y_sorted_bf16,
    void* H_pre_sorted_bf16,
    int M, int E, int K, int N, float clamp_scale);

extern "C" int nemochonk_mxfp4_grouped_gemm_dx_bf16(
    const void* dY_sorted_bf16,
    const void* h_sorted_bf16,
    const uint8_t* w_packed,
    const uint8_t* w_scales,
    const int32_t* csr_offsets,
    void* dX_sorted_bf16,
    int M, int E, int K, int N, float clamp_scale);

namespace {

void check_csr_host(const torch::Tensor& csr_offsets, int64_t E, int64_t M) {
    auto csr_h = csr_offsets.to(torch::kCPU);
    const int32_t* p = csr_h.data_ptr<int32_t>();
    TORCH_CHECK(p[0] == 0 && p[E] == (int32_t)M, "csr_offsets must start at 0 and end at M");
    for (int64_t i = 1; i <= E; ++i) {
        TORCH_CHECK(p[i] >= p[i - 1] && p[i] <= (int32_t)M, "csr_offsets must be monotone in [0, M]");
    }
}

py::object mxfp4_grouped_gemm_fwd(
    torch::Tensor X,
    torch::Tensor W_packed,
    torch::Tensor scales,
    torch::Tensor csr_offsets,
    double clamp_scale,
    bool return_pre_act,
    bool validate_csr)
{
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == torch::kBFloat16 && X.dim() == 2 && X.is_contiguous(),
                "X must be contiguous CUDA bf16 [M, K]");
    TORCH_CHECK(W_packed.is_cuda() && W_packed.scalar_type() == torch::kUInt8 && W_packed.is_contiguous(),
                "W_packed must be contiguous CUDA uint8 [E, N, K/2]");
    TORCH_CHECK(scales.is_cuda() && scales.scalar_type() == torch::kUInt8 && scales.is_contiguous(),
                "scales must be contiguous CUDA uint8 [E, N, K/32]");
    TORCH_CHECK(csr_offsets.is_cuda() && csr_offsets.scalar_type() == torch::kInt32 && csr_offsets.is_contiguous(),
                "csr_offsets must be contiguous CUDA int32 [E+1]");

    const int64_t M = X.size(0);
    const int64_t K = X.size(1);
    const int64_t E = W_packed.size(0);
    const int64_t N = W_packed.size(1);
    TORCH_CHECK(W_packed.dim() == 3 && W_packed.size(2) * 2 == K,
                "W_packed must be [E, N, K/2] with K == X.size(1)");
    TORCH_CHECK(scales.size(0) == E && scales.size(1) == N && scales.size(2) == K / 32,
                "scales must be [E, N, K/32]");
    TORCH_CHECK(csr_offsets.numel() == E + 1, "csr_offsets must have E+1 entries");
    TORCH_CHECK(K % 32 == 0 && N % 64 == 0, "require K % 32 == 0, N % 64 == 0");

    if (validate_csr) {
        check_csr_host(csr_offsets, E, M);
    }

    c10::cuda::CUDAGuard device_guard(X.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(X.get_device()).stream();
    breadgin_set_stream(reinterpret_cast<void*>(stream));

    auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(X.device());
    torch::Tensor Y = torch::empty({M, N}, opts);
    torch::Tensor H_pre;
    void* h_pre_ptr = nullptr;
    if (return_pre_act && clamp_scale > 0.0) {
        H_pre = torch::empty({M, N}, opts);
        h_pre_ptr = H_pre.data_ptr();
    }

    const int rc = nemochonk_mxfp4_grouped_gemm_fwd_bf16(
        X.data_ptr(),
        W_packed.data_ptr<uint8_t>(),
        scales.data_ptr<uint8_t>(),
        csr_offsets.data_ptr<int32_t>(),
        Y.data_ptr(),
        h_pre_ptr,
        (int)M, (int)E, (int)K, (int)N, (float)clamp_scale);
    TORCH_CHECK(rc == 0, "nemochonk_mxfp4_grouped_gemm_fwd_bf16 failed with code ", rc);

    if (return_pre_act && clamp_scale > 0.0) {
        return py::make_tuple(Y, H_pre);
    }
    return py::cast(Y);
}

torch::Tensor mxfp4_grouped_gemm_dx(
    torch::Tensor dY,
    torch::Tensor W_packed,
    torch::Tensor scales,
    torch::Tensor csr_offsets,
    double clamp_scale,
    c10::optional<torch::Tensor> h,
    bool validate_csr)
{
    TORCH_CHECK(dY.is_cuda() && dY.scalar_type() == torch::kBFloat16 && dY.dim() == 2 && dY.is_contiguous(),
                "dY must be contiguous CUDA bf16 [M, K]");
    TORCH_CHECK(W_packed.is_cuda() && W_packed.scalar_type() == torch::kUInt8 && W_packed.is_contiguous(),
                "W_packed must be contiguous CUDA uint8 [E, K, N/2]");
    TORCH_CHECK(scales.is_cuda() && scales.scalar_type() == torch::kUInt8 && scales.is_contiguous(),
                "scales must be contiguous CUDA uint8 [E, K, N/32]");
    TORCH_CHECK(csr_offsets.is_cuda() && csr_offsets.scalar_type() == torch::kInt32 && csr_offsets.is_contiguous(),
                "csr_offsets must be contiguous CUDA int32 [E+1]");

    const int64_t M = dY.size(0);
    const int64_t K = dY.size(1);
    const int64_t E = W_packed.size(0);
    TORCH_CHECK(W_packed.dim() == 3 && W_packed.size(1) == K,
                "W_packed must be [E, K, N/2] with K == dY.size(1)");
    const int64_t N = W_packed.size(2) * 2;
    TORCH_CHECK(scales.size(0) == E && scales.size(1) == K && scales.size(2) == N / 32,
                "scales must be [E, K, N/32]");
    TORCH_CHECK(csr_offsets.numel() == E + 1, "csr_offsets must have E+1 entries");
    TORCH_CHECK(K % 32 == 0 && N % 64 == 0 && clamp_scale > 0.0,
                "require K % 32 == 0, N % 64 == 0, clamp_scale > 0");

    if (h.has_value()) {
        const torch::Tensor& ht = *h;
        TORCH_CHECK(ht.is_cuda() && ht.scalar_type() == torch::kBFloat16 && ht.is_contiguous() &&
                        ht.size(0) == M && ht.size(1) == K,
                    "h must be contiguous CUDA bf16 [M, K] (or None)");
    }

    if (validate_csr) {
        check_csr_host(csr_offsets, E, M);
    }

    c10::cuda::CUDAGuard device_guard(dY.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dY.get_device()).stream();
    breadgin_set_stream(reinterpret_cast<void*>(stream));

    torch::Tensor dX = torch::empty({M, N}, torch::TensorOptions().dtype(torch::kBFloat16).device(dY.device()));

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
    m.doc() = "NemoChonk Part 2A training ops (frozen-expert MXFP4 forward + backward dX on PyTorch stream)";
    m.def("mxfp4_grouped_gemm_fwd", &mxfp4_grouped_gemm_fwd,
          "Frozen-expert MXFP4 MoE forward Y = X @ W_e^T (+ optional fused clamped-ReLU^2).\n"
          "X: bf16 [M, K]; W_packed: u8 [E, N, K/2]; scales: u8 [E, N, K/32]; csr_offsets: i32 [E+1].\n"
          "If clamp_scale > 0 and return_pre_act=True, returns (Y_act, H_pre) in one launch.",
          py::arg("X"), py::arg("W_packed"), py::arg("scales"),
          py::arg("csr_offsets"), py::arg("clamp_scale") = 0.0,
          py::arg("return_pre_act") = false, py::arg("validate_csr") = false);
    m.def("mxfp4_grouped_gemm_dx", &mxfp4_grouped_gemm_dx,
          "Frozen-expert MXFP4 MoE backward dX = dY @ W_e (CSR-sorted rows; no dW).\n"
          "dY: bf16 [M, K] CUDA; W_packed: u8 [E, K, N/2]; scales: u8 [E, K, N/32] UE8M0;\n"
          "csr_offsets: i32 [E+1]; clamp_scale: float. h (optional): bf16 [M, K] saved\n"
          "forward pre-activation for fused clamped-ReLU^2 local derivative.",
          py::arg("dY"), py::arg("W_packed"), py::arg("scales"),
          py::arg("csr_offsets"), py::arg("clamp_scale"), py::arg("h") = py::none(),
          py::arg("validate_csr") = false);
}
