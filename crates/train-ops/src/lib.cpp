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

extern "C" void breadgin_gdp_wy_scratch_sizes(
    int H, int S_pad, int d_k, int d_v, int num_hh,
    size_t* out_wy_bytes, size_t* out_du_bytes, size_t* out_partials_bytes, int* out_chunk_toks);

extern "C" int breadgin_gdp_wy_fwd_bf16(
    const void* q, const void* k, const void* v, const float* g, const float* beta,
    void* wy_scratch, void* s_ckpt, void* out,
    int S_pad, int H, int d_k, int d_v, int num_hh);

extern "C" int breadgin_gdp_wy_bwd_bf16(
    const void* q, const void* k, const void* v, const float* g, const float* beta,
    const void* s_ckpt, const void* dO,
    void* wy_scratch, void* dU_rhs_buf, void* partials_buf,
    void* dQ, void* dK, void* dV, float* dG, float* dBeta,
    int S_pad, int H, int d_k, int d_v, int num_hh);

extern "C" int breadgin_rmsnorm_bwd_bf16(const void*, const void*, const void*, void*, int, int, float, int);
extern "C" int breadgin_gated_rmsnorm_bwd_bf16(const void*, const void*, const void*, const void*, void*, void*, int, int, int, float);
extern "C" int breadgin_causal_conv1d_silu_k4_bwd_bf16(const void*, const void*, const void*, void*, int, int);
extern "C" int breadgin_causal_gqa_attn_fwd_bf16(const void*, const void*, const void*, void*, float*, int, int, int, float);
extern "C" int breadgin_causal_gqa_attn_bwd_bf16(const void*, const void*, const void*, const void*, const void*, const float*, float*, void*, void*, void*, int, int, int, float);
extern "C" int breadgin_ce_loss_bwd_logits_bf16(void*, const int32_t*, const float*, float*, int, int);
extern "C" int breadgin_lora_merge_bf16(const void*, const float*, const float*, void*, int, int, int, float);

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

torch::Tensor pad_seq_dim1(const torch::Tensor& x, int64_t S_pad) {
    if (x.size(1) == S_pad) {
        return x.contiguous();
    }
    auto sizes = x.sizes().vec();
    sizes[1] = S_pad;
    torch::Tensor out = torch::zeros(sizes, x.options());
    out.narrow(1, 0, x.size(1)).copy_(x);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> gdp_wy_fwd(
    torch::Tensor q,     // [B, S, H, 128] bf16
    torch::Tensor k,     // [B, S, H, U, 128] bf16
    torch::Tensor v,     // [B, S, H, U, DV] bf16
    torch::Tensor g,     // [B, S, H] f32
    torch::Tensor beta)  // [B, S, H, U] f32
{
    TORCH_CHECK(q.is_cuda() && q.dim() == 4 && q.scalar_type() == torch::kBFloat16, "q must be CUDA bf16 [B,S,H,128]");
    TORCH_CHECK(k.is_cuda() && k.dim() == 5 && k.scalar_type() == torch::kBFloat16, "k must be CUDA bf16 [B,S,H,U,128]");
    TORCH_CHECK(v.is_cuda() && v.dim() == 5 && v.scalar_type() == torch::kBFloat16, "v must be CUDA bf16 [B,S,H,U,DV]");
    TORCH_CHECK(g.is_cuda() && g.dim() == 3 && g.scalar_type() == torch::kFloat32, "g must be CUDA f32 [B,S,H]");
    TORCH_CHECK(beta.is_cuda() && beta.dim() == 4 && beta.scalar_type() == torch::kFloat32, "beta must be CUDA f32 [B,S,H,U]");

    const int64_t B = q.size(0);
    const int64_t S = q.size(1);
    const int64_t H = q.size(2);
    const int64_t dk = q.size(3);
    const int64_t U = k.size(3);
    const int64_t dv = v.size(4);
    TORCH_CHECK(dk == 64 || dk == 128, "gdp_wy_fwd requires d_k in {64, 128}");
    TORCH_CHECK(k.size(0) == B && k.size(1) == S && k.size(2) == H && k.size(4) == dk, "k shape mismatch");
    TORCH_CHECK(v.size(0) == B && v.size(1) == S && v.size(2) == H && v.size(3) == U, "v shape mismatch");
    TORCH_CHECK(g.size(0) == B && g.size(1) == S && g.size(2) == H, "g shape mismatch");
    TORCH_CHECK(beta.size(0) == B && beta.size(1) == S && beta.size(2) == H && beta.size(3) == U, "beta shape mismatch");

    size_t wy_bytes = 0, du_bytes = 0, part_bytes = 0;
    int chunk_toks = 0;
    breadgin_gdp_wy_scratch_sizes((int)H, (int)S, (int)dk, (int)dv, (int)U, &wy_bytes, &du_bytes, &part_bytes, &chunk_toks);
    TORCH_CHECK(chunk_toks > 0 && wy_bytes > 0, "Unsupported GDP config: U=", U, " dk=", dk, " dv=", dv);

    const int64_t S_pad = ((S + chunk_toks - 1) / chunk_toks) * chunk_toks;
    const int64_t n_chunks = S_pad / chunk_toks;
    breadgin_gdp_wy_scratch_sizes((int)H, (int)S_pad, (int)dk, (int)dv, (int)U, &wy_bytes, &du_bytes, &part_bytes, &chunk_toks);

    c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
    breadgin_set_stream(reinterpret_cast<void*>(stream));

    torch::Tensor qp = pad_seq_dim1(q, S_pad);
    torch::Tensor kp = pad_seq_dim1(k, S_pad);
    torch::Tensor vp = pad_seq_dim1(v, S_pad);
    torch::Tensor gp = pad_seq_dim1(g, S_pad);
    torch::Tensor bp = pad_seq_dim1(beta, S_pad);

    auto bf_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(q.device());
    auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(q.device());
    torch::Tensor out_pad = torch::empty({B, S_pad, H, dv}, bf_opts);
    torch::Tensor s_ckpt = torch::empty({B, n_chunks, H, dv, dk}, bf_opts);
    torch::Tensor wy_scratch = torch::empty({(int64_t)wy_bytes}, u8_opts);

    for (int64_t b = 0; b < B; ++b) {
        const int rc = breadgin_gdp_wy_fwd_bf16(
            qp[b].data_ptr(),
            kp[b].data_ptr(),
            vp[b].data_ptr(),
            gp[b].data_ptr<float>(),
            bp[b].data_ptr<float>(),
            wy_scratch.data_ptr(),
            s_ckpt[b].data_ptr(),
            out_pad[b].data_ptr(),
            (int)S_pad, (int)H, (int)dk, (int)dv, (int)U);
        TORCH_CHECK(rc == 0, "breadgin_gdp_wy_fwd_bf16 failed with code ", rc);
    }

    torch::Tensor out = (S_pad == S) ? out_pad : out_pad.narrow(1, 0, S).contiguous();
    return std::make_tuple(out, s_ckpt);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> gdp_wy_bwd(
    torch::Tensor q,       // [B, S, H, 128] bf16
    torch::Tensor k,       // [B, S, H, U, 128] bf16
    torch::Tensor v,       // [B, S, H, U, DV] bf16
    torch::Tensor g,       // [B, S, H] f32
    torch::Tensor beta,    // [B, S, H, U] f32
    torch::Tensor s_ckpt,  // [B, n_chunks, H, DV, 128] bf16
    torch::Tensor dO)      // [B, S, H, DV] bf16
{
    TORCH_CHECK(q.is_cuda() && q.dim() == 4 && q.scalar_type() == torch::kBFloat16, "q must be CUDA bf16 [B,S,H,128]");
    TORCH_CHECK(dO.is_cuda() && dO.dim() == 4 && dO.scalar_type() == torch::kBFloat16, "dO must be CUDA bf16 [B,S,H,DV]");
    TORCH_CHECK(s_ckpt.is_cuda() && s_ckpt.dim() == 5 && s_ckpt.scalar_type() == torch::kBFloat16, "s_ckpt must be CUDA bf16");

    const int64_t B = q.size(0);
    const int64_t S = q.size(1);
    const int64_t H = q.size(2);
    const int64_t dk = q.size(3);
    const int64_t U = k.size(3);
    const int64_t dv = v.size(4);

    size_t wy_bytes = 0, du_bytes = 0, part_bytes = 0;
    int chunk_toks = 0;
    breadgin_gdp_wy_scratch_sizes((int)H, (int)S, (int)dk, (int)dv, (int)U, &wy_bytes, &du_bytes, &part_bytes, &chunk_toks);
    TORCH_CHECK(chunk_toks > 0 && wy_bytes > 0, "Unsupported GDP config: U=", U, " dk=", dk, " dv=", dv);

    const int64_t S_pad = ((S + chunk_toks - 1) / chunk_toks) * chunk_toks;
    breadgin_gdp_wy_scratch_sizes((int)H, (int)S_pad, (int)dk, (int)dv, (int)U, &wy_bytes, &du_bytes, &part_bytes, &chunk_toks);

    c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
    breadgin_set_stream(reinterpret_cast<void*>(stream));

    torch::Tensor qp = pad_seq_dim1(q, S_pad);
    torch::Tensor kp = pad_seq_dim1(k, S_pad);
    torch::Tensor vp = pad_seq_dim1(v, S_pad);
    torch::Tensor gp = pad_seq_dim1(g, S_pad);
    torch::Tensor bp = pad_seq_dim1(beta, S_pad);
    torch::Tensor dop = pad_seq_dim1(dO, S_pad);
    torch::Tensor sc = s_ckpt.contiguous();

    auto bf_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(q.device());
    auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
    auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(q.device());

    torch::Tensor dQ_pad = torch::empty({B, S_pad, H, dk}, bf_opts);
    torch::Tensor dK_pad = torch::empty({B, S_pad, H, U, dk}, bf_opts);
    torch::Tensor dV_pad = torch::empty({B, S_pad, H, U, dv}, bf_opts);
    torch::Tensor dG_pad = torch::empty({B, S_pad, H}, f32_opts);
    torch::Tensor dB_pad = torch::empty({B, S_pad, H, U}, f32_opts);

    torch::Tensor wy_scratch = torch::empty({(int64_t)wy_bytes}, u8_opts);
    torch::Tensor du_scratch = torch::empty({(int64_t)du_bytes}, u8_opts);
    torch::Tensor part_scratch = torch::empty({(int64_t)part_bytes}, u8_opts);

    for (int64_t b = 0; b < B; ++b) {
        const int rc = breadgin_gdp_wy_bwd_bf16(
            qp[b].data_ptr(),
            kp[b].data_ptr(),
            vp[b].data_ptr(),
            gp[b].data_ptr<float>(),
            bp[b].data_ptr<float>(),
            sc[b].data_ptr(),
            dop[b].data_ptr(),
            wy_scratch.data_ptr(),
            du_scratch.data_ptr(),
            part_scratch.data_ptr(),
            dQ_pad[b].data_ptr(),
            dK_pad[b].data_ptr(),
            dV_pad[b].data_ptr(),
            dG_pad[b].data_ptr<float>(),
            dB_pad[b].data_ptr<float>(),
            (int)S_pad, (int)H, (int)dk, (int)dv, (int)U);
        TORCH_CHECK(rc == 0, "breadgin_gdp_wy_bwd_bf16 failed with code ", rc);
    }

    if (S_pad == S) {
        return std::make_tuple(dQ_pad, dK_pad, dV_pad, dG_pad, dB_pad);
    }
    return std::make_tuple(
        dQ_pad.narrow(1, 0, S).contiguous(),
        dK_pad.narrow(1, 0, S).contiguous(),
        dV_pad.narrow(1, 0, S).contiguous(),
        dG_pad.narrow(1, 0, S).contiguous(),
        dB_pad.narrow(1, 0, S).contiguous());
}

// Stage 2B backward primitive bindings (for T2-BWD gradcheck & PyTorch reuse!)
static void sync_stream(const torch::Tensor& t) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(t.get_device()).stream();
    breadgin_set_stream(reinterpret_cast<void*>(stream));
}

torch::Tensor rmsnorm_bwd(torch::Tensor dY, torch::Tensor X, torch::Tensor W, double eps) {
    c10::cuda::CUDAGuard g(X.device()); sync_stream(X);
    auto dX = torch::empty_like(X);
    int rc = breadgin_rmsnorm_bwd_bf16(dY.contiguous().data_ptr(), X.contiguous().data_ptr(), W.contiguous().data_ptr(), dX.data_ptr(), (int)X.size(0), (int)X.size(1), (float)eps, 0);
    TORCH_CHECK(rc == 0, "rmsnorm_bwd failed");
    return dX;
}

std::tuple<torch::Tensor, torch::Tensor> gated_rmsnorm_bwd(torch::Tensor dY, torch::Tensor O, torch::Tensor Z, torch::Tensor W, int n_groups, double eps) {
    c10::cuda::CUDAGuard g(O.device()); sync_stream(O);
    auto dO = torch::empty_like(O), dZ = torch::empty_like(Z);
    int rc = breadgin_gated_rmsnorm_bwd_bf16(dY.contiguous().data_ptr(), O.contiguous().data_ptr(), Z.contiguous().data_ptr(), W.contiguous().data_ptr(), dO.data_ptr(), dZ.data_ptr(), (int)O.size(0), n_groups, (int)(O.size(1) / n_groups), (float)eps);
    TORCH_CHECK(rc == 0, "gated_rmsnorm_bwd failed");
    return std::make_tuple(dO, dZ);
}

torch::Tensor causal_conv1d_silu_k4_bwd(torch::Tensor dY, torch::Tensor X, torch::Tensor W) {
    c10::cuda::CUDAGuard g(X.device()); sync_stream(X);
    auto dX = torch::empty_like(X);
    int rc = breadgin_causal_conv1d_silu_k4_bwd_bf16(dY.contiguous().data_ptr(), X.contiguous().data_ptr(), W.contiguous().data_ptr(), dX.data_ptr(), (int)X.size(0), (int)X.size(1));
    TORCH_CHECK(rc == 0, "causal_conv1d_silu_k4_bwd failed");
    return dX;
}

std::tuple<torch::Tensor, torch::Tensor> causal_gqa_attn_fwd(torch::Tensor Q, torch::Tensor K, torch::Tensor V, double scale) {
    c10::cuda::CUDAGuard g(Q.device()); sync_stream(Q);
    int S = (int)Q.size(0), Hq = (int)Q.size(1), Hkv = (int)K.size(1);
    auto O = torch::empty_like(Q);
    auto LSE = torch::empty({Hq, S}, torch::TensorOptions().dtype(torch::kFloat32).device(Q.device()));
    int rc = breadgin_causal_gqa_attn_fwd_bf16(Q.contiguous().data_ptr(), K.contiguous().data_ptr(), V.contiguous().data_ptr(), O.data_ptr(), LSE.data_ptr<float>(), S, Hq, Hkv, (float)scale);
    TORCH_CHECK(rc == 0, "causal_gqa_attn_fwd failed");
    return std::make_tuple(O, LSE);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> causal_gqa_attn_bwd(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor O, torch::Tensor dO, torch::Tensor LSE, double scale) {
    c10::cuda::CUDAGuard g(Q.device()); sync_stream(Q);
    int S = (int)Q.size(0), Hq = (int)Q.size(1), Hkv = (int)K.size(1);
    auto dQ = torch::empty_like(Q), dK = torch::empty_like(K), dV = torch::empty_like(V);
    auto D_sc = torch::empty({Hq, S}, torch::TensorOptions().dtype(torch::kFloat32).device(Q.device()));
    int rc = breadgin_causal_gqa_attn_bwd_bf16(Q.contiguous().data_ptr(), K.contiguous().data_ptr(), V.contiguous().data_ptr(), O.contiguous().data_ptr(), dO.contiguous().data_ptr(), LSE.contiguous().data_ptr<float>(), D_sc.data_ptr<float>(), dQ.data_ptr(), dK.data_ptr(), dV.data_ptr(), S, Hq, Hkv, (float)scale);
    TORCH_CHECK(rc == 0, "causal_gqa_attn_bwd failed");
    return std::make_tuple(dQ, dK, dV);
}

std::tuple<torch::Tensor, torch::Tensor> ce_loss_bwd_logits(torch::Tensor logits, torch::Tensor labels, torch::Tensor weights) {
    c10::cuda::CUDAGuard g(logits.device()); sync_stream(logits);
    auto dLogits = logits.contiguous().clone();
    auto nll = torch::empty({logits.size(0)}, torch::TensorOptions().dtype(torch::kFloat32).device(logits.device()));
    int rc = breadgin_ce_loss_bwd_logits_bf16(dLogits.data_ptr(), labels.contiguous().data_ptr<int32_t>(), weights.contiguous().data_ptr<float>(), nll.data_ptr<float>(), (int)logits.size(0), (int)logits.size(1));
    TORCH_CHECK(rc == 0, "ce_loss_bwd_logits failed");
    return std::make_tuple(dLogits, nll);
}

torch::Tensor lora_merge_bf16(torch::Tensor W_base, torch::Tensor A, torch::Tensor B, double scale) {
    c10::cuda::CUDAGuard g(W_base.device()); sync_stream(W_base);
    auto W_live = torch::empty_like(W_base);
    int rc = breadgin_lora_merge_bf16(W_base.contiguous().data_ptr(), A.contiguous().data_ptr<float>(), B.contiguous().data_ptr<float>(), W_live.data_ptr(), (int)W_base.size(0), (int)W_base.size(1), (int)A.size(0), (float)scale);
    TORCH_CHECK(rc == 0, "lora_merge_bf16 failed");
    return W_live;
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
    m.def("gdp_wy_fwd", &gdp_wy_fwd,
          "Fused SM80/SM120 Tensor-Core Chunked-WY Gated DeltaProduct forward.\n"
          "Supports (HH=3, DV=32 Dory2), (HH=3, DV=64 NemoChonk), (HH=1, DV=128 Qwen4), (HH=2, DV=32/64).\n"
          "Returns (O [B,S,H,DV] bf16, S_ckpt [B,n_chunks,H,DV,128] bf16).",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("g"), py::arg("beta"));
    m.def("gdp_wy_bwd", &gdp_wy_bwd,
          "Fused SM80/SM120 Tensor-Core Chunked-WY Gated DeltaProduct exact backward.\n"
          "Returns (dQ, dK, dV, dG, dBeta) — 100% deterministic (zero atomics).",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("g"), py::arg("beta"),
          py::arg("s_ckpt"), py::arg("dO"));
    m.def("rmsnorm_bwd", &rmsnorm_bwd);
    m.def("gated_rmsnorm_bwd", &gated_rmsnorm_bwd);
    m.def("causal_conv1d_silu_k4_bwd", &causal_conv1d_silu_k4_bwd);
    m.def("causal_gqa_attn_fwd", &causal_gqa_attn_fwd);
    m.def("causal_gqa_attn_bwd", &causal_gqa_attn_bwd);
    m.def("ce_loss_bwd_logits", &ce_loss_bwd_logits);
    m.def("lora_merge_bf16", &lora_merge_bf16);
}
