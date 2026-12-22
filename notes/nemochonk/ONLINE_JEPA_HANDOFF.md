# NemoChonk Online JEPA + Training Acceleration — Rig Handoff

Prep-host checkout (this repo) → rig host (4× CMP 170HX sm_80 / RTX 5090 sm_120,
with the NemoChonk-Nano-95B model + JEPA data). Master plan:
`docs/NEMOCHONK_ONLINE_JEPA_AND_TRAINING_PLAN.md` (Part 1 §1.1–1.6, Part 2 §2.1–2.3).

## (a) What was implemented on the prep host

### Part 1 — Progressive Online JEPA (engine + server + dashboard)
- `crates/engine/src/nemochonk/jepa_replay.rs` — privacy-preserving latent ring
  buffer (`JepaReplayRecord`, 1500-record cap ~54 MB, background writer thread,
  zero decode-path blocking, zero raw prompt/completion text).
- `crates/engine/src/nemochonk/jepa_online.rs` — safe shadow-mode micro-trainer
  + hard Val-AUROC rollback gate (anchor + live splits; masked loss for
  `y == -1`; promotes only on non-degradation; versioned
  `jepa_head.prev.safetensors` backup + atomic hot-swap).
- `crates/engine/src/nemochonk/mod.rs`, `pipeline.rs`, `jepa.rs`, `pool.rs` —
  wiring: two-tier labeling rules (§1.3), anchor-pack loading, replay hooks.
- `crates/server/src/nemochonk_server.rs` — `POST /v1/jepa/feedback`,
  `GET /v1/jepa/replay/stats`, `POST /v1/jepa/update_now`.
- `crates/server/src/dashboard.rs` — Online Replay Buffer card (N/1,500 fill,
  labeled counts, `PROMOTED`/`REJECTED` gate decision, ON/OFF toggle) — all
  inside the single `DASHBOARD_HTML` string constant.
- `crates/server/src/main.rs` — serve wiring (`--jepa-replay-path`,
  `--jepa-online-log`).

### Part 2A — frozen-expert MXFP4 backward + pybind scaffold
- `cuda/nemochonk_kernels.cu` — NEW `nemochonk_mxfp4_grouped_gemm_dx_bf16`
  (contract in the file-top comment block): transposed bit-exact dequant-in-register
  native SM80 BF16-WMMA `dX = dY @ W_e` over CSR groups with the clamped-ReLU²
  derivative fused in-register; NO dW (all 512 routed MXFP4 experts frozen).
- `crates/kernels/src/lib.rs` — extern "C" declaration + safe wrapper
  `nemochonk_mxfp4_grouped_gemm_dx` (in the existing nemochonk_* block).
- `crates/train-ops/` — standalone pybind11 scaffold (NOT in the cargo
  workspace; empty `[workspace]` table keeps root `cargo check` unaffected):
  `src/lib.cpp` (module `breadgin_train_ops`,
  `mxfp4_grouped_gemm_dx(dY, W_packed, scales, csr_offsets, clamp_scale, h=None)`),
  `setup.py`, `README.md`, `tools/train_ops_gradcheck.py` (T1 dry test).

## (b) Verification checklist (run in order)

```bash
# 0. ALWAYS after a git checkout (stale-binary trap, see (e)):
touch cuda/breadgin_kernels.cu crates/kernels/src/lib.rs

# 1. workspace gate (67 tests incl. per-kernel-family CPU-reference parity)
CUDA_HOME=/home/chleba/cuda-toolchain/opt/cuda cargo test --release -p breadgin-engine -p breadgin-kernels

# 2. native SASS build + ELF verification (real sm_80 cubin, no PTX-only)
CUDA_HOME=/home/chleba/cuda-toolchain/opt/cuda make -C cuda all
CUDA_HOME=/home/chleba/cuda-toolchain/opt/cuda make -C cuda verify_elf

# 3. Dry tests J1 (ring-buffer round-trip + privacy audit) / J2 (poison
#    resistance: gate REJECTS 200 mislabeled records, incumbent untouched)
CUDA_HOME=/home/chleba/cuda-toolchain/opt/cuda cargo test --release -p breadgin-engine jepa

# 4. T1 gradcheck (needs torch + built extension; skips cleanly otherwise)
cd crates/train-ops
CUDA_HOME=/home/chleba/cuda-toolchain/opt/cuda python setup.py build_ext --inplace
python3 tools/train_ops_gradcheck.py   # expect PASS: max_abs_diff < 1e-2, cosine > 0.9999
```

## (c) Anchor pack conversion (one-time, rig host)

Convert `data/v3_0_jepa_latents.pt` (3,114 Matilda-grade multi-domain prefixes)
→ `jepa_anchor.safetensors`. **The engine trainer REJECTS promotion without the
anchor pack** — convert before the first shadow update.

Spec (one-time script, e.g. `tools/convert_jepa_anchor.py`) — key names and
shapes cross-checked 2026-12-22 against `load_anchor_pack` in
`crates/engine/src/nemochonk/jepa_online.rs` (the loader is the source of
truth; it reads EVERY tensor as f32 via `read_f32_safetensors`):
- latent tensors `z_prompt_mid`, `z_prompt_fin`, `z_think_mid`, `z_think_fin`,
  `z_win_mid`, `z_win_fin` → **f32** `[3114, 3072]` (upcast from FP16 in the .pt);
- `y_spiral`, `y_success` → **f32** `[3114]` (`-1` = masked/unknown, 0/1 = label)
  — NOT i8; the loader rejects non-f32 tensors;
- `think_tokens`, `max_new` → **f32** `[3114]` (recorded budget/length per record;
  REQUIRED — loader errors `anchor pack missing tensor` without them);
- `split` → **f32** `[3114]` (0 = train, 1 = held-out Val; the 33 anchor Val
  tasks of plan §1.5 must be marked 1);
- optional header metadata: `{"latent_dim": 3072, "n_records": 3114,
  "source": "v3_0_jepa_latents.pt"}`.
- Sanity: `n_records == 3114`; every tensor length matches `N` (z: `N*D`).

## (d) Rig-only steps

1. **Live shadow-update cycle test:**
   - serve with `--jepa-online-log`; drive ≥100 requests (mix of clean
     `[/THINK]` closures + tool-verified outcomes);
   - `GET /v1/jepa/replay/stats` → `total_records >= 100`;
   - `POST /v1/jepa/update_now` → confirm `PROMOTED` on clean live records
     (`jepa_head.prev.safetensors` written, hot-swap ~26 ms, zero KV
     invalidation) and `REJECTED` when 200 mislabeled records are injected
     (J2-style; incumbent untouched, `updates_rejected += 1`).
2. **Part 2A RFT benchmark:** target `55s/step → ~4–6s/step` (60-step RFT
   ~5 min) vs the PyTorch PP4 baseline (plan §2.1). Baseline tooling:
   `tools/bench_nemochonk_perf.py`. Requires the `breadgin_train_ops`
   extension built for the rig arch (sm_80).
3. **Part 2B scope reminder:** native `POST /v1/train/rft_step` inside
   `breadgin` (zero-restart train+serve) is a 1.5–2 week capstone — do NOT
   start before Part 2A proves repeatable multi-generation gains.

## (e) Known gotchas (from AGENTS.md)

- **Stale-binary checkout trap:** after ANY `git checkout`, force-rebuild:
  `touch cuda/breadgin_kernels.cu crates/kernels/src/lib.rs` (build.rs
  `rerun-if-changed` keys on the archive file a checkout may not change).
- **Arch tagging:** `CUDA_ARCH=sm_80` (CMP rig, default) vs `sm_120
  CUDA_HOME=/opt/cuda` (RTX 5090) → `libbreadgin_sm80.a` / `libbreadgin_sm120.a`;
  `verify_elf` enforces real SASS. `breadgin_train_ops` links the arch-tagged
  archive (`BREADGIN_CUDA_ARCH` in setup.py).
- **qwen4 VRAM mutex:** the two `qwen4_layer_trace` full-checkpoint tests are
  serialized behind a static `VRAM_MUTEX` — never run them concurrently with
  qwen4 work on a 32 GiB card (nemochonk tests are unaffected).
- **breadgin_train_ops stream & multi-GPU:** `lib.cpp` activates
  `CUDAGuard(dY.device())` and binds the thread-local breadgin stream to
  PyTorch's current CUDA stream on that device (safe for `2x PP2` DDP; no
  manual `torch.cuda.synchronize()` required). Set `BREADGIN_TRAIN_OPS_DEBUG=1`
  to enable host-side CSR validation during debugging.
- **crates/train-ops is standalone:** never add it to the root workspace
  members; root `cargo check` must stay green without torch.
- Dashboard UI edits go in the `DASHBOARD_HTML` string constant
  (`crates/server/src/dashboard.rs`) — there are no separate web assets.