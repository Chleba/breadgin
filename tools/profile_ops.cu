#include "../cuda/breadgin_kernels.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

static float time_ms(int iters, auto fn) {
    fn();
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / iters;
}

int main() {
    breadgin_set_device(0);
    breadgin_cublas_handle_t cb = nullptr;
    breadgin_cublas_create(&cb);

    void *x, *w8k, *w4k, *y8k, *y4k, *st_kda, *conv_w, *conv_st, *g_f32, *b_f32, *o_norm, *mhc_fn, *mhc_flat, *mhc_mix, *mhc_base, *mhc_scale, *mhc_post, *mhc_comb, *streams_a, *streams_b;
    breadgin_malloc(&x, 8 * 8192 * 2);
    breadgin_malloc(&w8k, (size_t)8192 * 4096 * 2);
    breadgin_malloc(&w4k, (size_t)4096 * 8192 * 2);
    breadgin_malloc(&y8k, 8 * 8192 * 2);
    breadgin_malloc(&y4k, 8 * 4096 * 2);
    breadgin_malloc(&st_kda, (size_t)64 * 128 * 128 * 4);
    breadgin_malloc(&conv_w, 8192 * 4 * 2);
    breadgin_malloc(&conv_st, 8192 * 4 * 2);
    breadgin_malloc(&g_f32, 8 * 8192 * 4);
    breadgin_malloc(&b_f32, 8 * 64 * 4);
    breadgin_malloc(&o_norm, 128 * 2);
    breadgin_malloc(&mhc_fn, (size_t)24 * 16384 * 2);
    breadgin_malloc(&mhc_flat, 8 * 16384 * 4);
    breadgin_malloc(&mhc_mix, 8 * 24 * 4);
    breadgin_malloc(&mhc_base, 24 * 4);
    breadgin_malloc(&mhc_scale, 3 * 4);
    breadgin_malloc(&mhc_post, 8 * 4 * 4);
    breadgin_malloc(&mhc_comb, 8 * 16 * 4);
    breadgin_malloc(&streams_a, 8 * 4 * 4096 * 2);
    breadgin_malloc(&streams_b, 8 * 4 * 4096 * 2);

    // W4A16 8 distinct experts
    void *gp[8], *gs[8], *up[8], *us[8], *dp[8], *ds[8];
    std::vector<const void*> h_gp(288), h_gs(288), h_up(288), h_us(288), h_dp(288), h_ds(288);
    for (int i = 0; i < 8; ++i) {
        breadgin_malloc(&gp[i], (size_t)2048 * 512 * 4);
        breadgin_malloc(&gs[i], (size_t)2048 * 32 * 2);
        breadgin_malloc(&up[i], (size_t)2048 * 512 * 4);
        breadgin_malloc(&us[i], (size_t)2048 * 32 * 2);
        breadgin_malloc(&dp[i], (size_t)4096 * 256 * 4);
        breadgin_malloc(&ds[i], (size_t)4096 * 16 * 2);
    }
    for (int e = 0; e < 288; ++e) {
        h_gp[e] = gp[e % 8]; h_gs[e] = gs[e % 8];
        h_up[e] = up[e % 8]; h_us[e] = us[e % 8];
        h_dp[e] = dp[e % 8]; h_ds[e] = ds[e % 8];
    }
    void *d_gp, *d_gs, *d_up, *d_us, *d_dp, *d_ds, *d_idx, *d_w, *d_inter, *d_y32;
    breadgin_malloc(&d_gp, 288 * 8); breadgin_memcpy_h2d(d_gp, h_gp.data(), 288 * 8);
    breadgin_malloc(&d_gs, 288 * 8); breadgin_memcpy_h2d(d_gs, h_gs.data(), 288 * 8);
    breadgin_malloc(&d_up, 288 * 8); breadgin_memcpy_h2d(d_up, h_up.data(), 288 * 8);
    breadgin_malloc(&d_us, 288 * 8); breadgin_memcpy_h2d(d_us, h_us.data(), 288 * 8);
    breadgin_malloc(&d_dp, 288 * 8); breadgin_memcpy_h2d(d_dp, h_dp.data(), 288 * 8);
    breadgin_malloc(&d_ds, 288 * 8); breadgin_memcpy_h2d(d_ds, h_ds.data(), 288 * 8);
    int32_t h_idx[64]; float h_wt[64];
    for (int i = 0; i < 64; ++i) { h_idx[i] = i % 8; h_wt[i] = 0.125f; }
    breadgin_malloc(&d_idx, 64 * 4); breadgin_memcpy_h2d(d_idx, h_idx, 64 * 4);
    breadgin_malloc(&d_w, 64 * 4); breadgin_memcpy_h2d(d_w, h_wt, 64 * 4);
    breadgin_malloc(&d_inter, 8 * 8 * 2048 * 2);
    breadgin_malloc(&d_y32, 8 * 4096 * 4);

    // DSA & lm_head
    void *kv_b, *q_b, *q_abs, *kv_cache, *topk_dsa, *lm_head, *d_logits, *d_arg;
    breadgin_malloc(&kv_b, (size_t)32768 * 512 * 2);
    breadgin_malloc(&q_b, 8 * 16384 * 2);
    breadgin_malloc(&q_abs, 8 * 32768 * 2);
    breadgin_malloc(&kv_cache, 256 * 512 * 2);
    breadgin_malloc(&topk_dsa, 8 * 2051 * 4);
    std::vector<int32_t> h_dsa(8 * 2051, -1);
    for (int s = 0; s < 8; ++s) for (int i = 0; i < 64 + s; ++i) h_dsa[s * 2051 + i] = i;
    breadgin_memcpy_h2d(topk_dsa, h_dsa.data(), 8 * 2051 * 4);
    breadgin_malloc(&lm_head, (size_t)154880 * 4096 * 2);
    breadgin_malloc(&d_logits, 8 * 154880 * 4);
    breadgin_malloc(&d_arg, 8 * 4);

    for (int S : {1, 8}) {
        printf("\n=== S = %d ===\n", S);
        float t_lin = time_ms(30, [&]{ breadgin_linear_bf16(cb, x, w8k, y8k, S, 8192, 4096); });
        float t_mhc = time_ms(30, [&]{
            breadgin_mhc_pre(streams_a, mhc_fn, (float*)mhc_base, (float*)mhc_scale, (float*)mhc_flat, (float*)mhc_mix, (float*)mhc_post, (float*)mhc_comb, y4k, S, 4, 4096, 1e-5f, 1e-6f, 20);
            breadgin_mhc_combine(streams_a, y4k, (float*)mhc_post, (float*)mhc_comb, streams_b, S, 4, 4096);
        });
        float t_conv = time_ms(30, [&]{ breadgin_causal_conv1d_silu_bf16(y8k, conv_w, conv_st, y8k, S, 8192, 4); });
        float t_kda = time_ms(30, [&]{
            if (S == 1) breadgin_kda_recurrent(y8k, y8k, y8k, (float*)g_f32, (float*)b_f32, (float*)st_kda, y8k, S, 64, 128);
            else breadgin_kda_recurrent_spec(y8k, y8k, y8k, (float*)g_f32, (float*)b_f32, 3, y8k, y8k, y8k, (float*)g_f32, (float*)b_f32, S, (float*)st_kda, y8k, 64, 128);
        });
        float t_moe = time_ms(30, [&]{
            breadgin_moe_w4a16_gpu_all(x, (int32_t*)d_idx, (float*)d_w, (const void* const*)d_gp, (const void* const*)d_gs, (const void* const*)d_up, (const void* const*)d_us, (const void* const*)d_dp, (const void* const*)d_ds, d_inter, (float*)d_y32, S, 8, 4096, 2048, 10.0f);
        });
        float t_mla = time_ms(30, [&]{
            breadgin_mla_absorb_q(cb, q_b, kv_b, q_abs, S, 64, 256, 256, 512);
            breadgin_mla_sparse_attn(q_abs, kv_cache, (int32_t*)topk_dsa, q_abs, S, 64, 512, 2051, 1.0f/16.0f);
            breadgin_mla_unabsorb_v(cb, q_abs, kv_b, q_b, S, 64, 256, 256, 512);
        });
        float t_lm = time_ms(20, [&]{
            breadgin_linear_bf16_to_f32(cb, x, lm_head, (float*)d_logits, S, 154880, 4096);
        });
        printf("  linear_bf16 (8192x4096):  %.4f ms  (x136 = %.2f ms)\n", t_lin, t_lin * 136);
        printf("  mhc (pre+combine):        %.4f ms  (x90  = %.2f ms)\n", t_mhc, t_mhc * 90);
        printf("  conv1d (8192):            %.4f ms  (x102 = %.2f ms)\n", t_conv, t_conv * 102);
        printf("  kda_recurrent:            %.4f ms  (x34  = %.2f ms)\n", t_kda, t_kda * 34);
        printf("  moe_w4a16_gpu_all (8exp): %.4f ms  (x42  = %.2f ms)\n", t_moe, t_moe * 42);
        printf("  mla (abs+attn64+unabs):   %.4f ms  (x11  = %.2f ms)\n", t_mla, t_mla * 11);
        printf("  lm_head (154880x4096):    %.4f ms\n", t_lm);
        float est = t_lin * 136 + t_mhc * 90 + t_conv * 102 + t_kda * 34 + t_moe * 42 + t_mla * 11 + t_lm;
        printf("  ESTIMATED 45-LAYER SUM:   %.2f ms (%.1f steps/s)\n", est, 1000.0f / est);
    }
    return 0;
}
