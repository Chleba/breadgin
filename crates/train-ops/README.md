# breadgin-train-ops (NemoChonk Part 2A scaffold)

pybind11 extension `breadgin_train_ops` exposing the frozen-expert MXFP4 MoE
backward op bound to the SM80 kernel `nemochonk_mxfp4_grouped_gemm_dx_bf16`
(`cuda/nemochonk_kernels.cu`, contract in its file-top comment block; plan
`docs/NEMOCHONK_ONLINE_JEPA_AND_TRAINING_PLAN.md` §2.2).

**Standalone crate:** the empty `[workspace]` table in `Cargo.toml` keeps this
package OUT of the root breadgin workspace — root `cargo check` is unaffected.
The Rust `src/lib.rs` is a stub; the real module is `src/lib.cpp` (C++/pybind11).

## Build (torch extensions)

Prereqs: PyTorch with CUDA, CUDA toolkit, and the arch-tagged kernel archive
(`CUDA_HOME=... make -C cuda all` at repo root, producing
`cuda/libbreadgin_sm80.a` / `cuda/libbreadgin_sm120.a`).

```bash
# from crates/train-ops/ — sm_80 (4x CMP 170HX rig):
CUDA_HOME=/home/chleba/cuda-toolchain/opt/cuda python setup.py build_ext --inplace

# sm_120 (RTX 5090 host):
CUDA_HOME=/home/chleba/cuda-toolchain/opt/cuda BREADGIN_CUDA_ARCH=sm_120 \
  python setup.py build_ext --inplace
```

Links `cuda/libbreadgin_<arch>.a` + `-lcudart -lcublas` (same link set as
`crates/kernels/build.rs`). Remember the stale-binary checkout trap: after any
`git checkout`, re-run `make -C cuda all` (touch `cuda/breadgin_kernels.cu
crates/kernels/src/lib.rs`) BEFORE rebuilding the extension.

## API

```python
import breadgin_train_ops
dX = breadgin_train_ops.mxfp4_grouped_gemm_dx(
    dY,            # bf16 [M, K] CUDA — grad wrt each CSR row's expert output
    W_packed,      # u8 [E, K, N/2] — MXFP4 E2M1, expert-major contiguous
    scales,        # u8 [E, K, N/32] — UE8M0 block scales
    csr_offsets,   # i32 [E+1] — CSR group boundaries (group g = expert g)
    clamp_scale,   # float — forward activation clamp (16.0 for NemoChonk)
    h=None,        # optional bf16 [M, K] saved forward pre-activation
)
```

- `h` given → the kernel fuses the clamped-ReLU² local derivative
  `2*c*(1-(c/clamp)²)` (c = clamp·tanh(h/clamp), c > 0) into dY, then
  dX = dY_eff @ W_e. `h=None` → pure transposed GEMM (derivative pre-applied).
- No dW: all 512 routed MXFP4 experts are frozen during RFT.
- The extension activates `c10::cuda::CUDAGuard(dY.device())` and binds the
  thread-local breadgin stream to PyTorch's current CUDA stream on that device
  (safe for `2x PP2` multi-GPU DDP; zero manual `torch.cuda.synchronize()`
  needed between PyTorch ops). Set `BREADGIN_TRAIN_OPS_DEBUG=1` to enable
  host-side CSR validation (disabled by default to avoid per-layer GPU stalls).

## T1 dry test (gradcheck)

`tools/train_ops_gradcheck.py` — random [T, 768] BF16 batches + random top-10
routing tables; reference `_MXFP4FrozenLinearFn`-style PyTorch autograd vs
`breadgin_train_ops` on BOTH paths; asserts `max_abs_diff < 1e-2` and
`cosine > 0.9999`. Skips cleanly (exit 0 + message) when torch /
breadgin_train_ops / CUDA are absent:

```bash
python3 tools/train_ops_gradcheck.py
```