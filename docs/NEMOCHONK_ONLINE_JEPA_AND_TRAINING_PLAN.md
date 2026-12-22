# NemoChonk-Nano-95B — Progressive Online JEPA & Native Training Acceleration Plan

**Branch:** `feat/nemochonk-jepa` (builds directly on commits `135340f` native JEPA runtime & `8c14ae8` 3D Atlas JEPA dashboard).
**Baseline verified on `Matilda-590` (`temp=1.0`, `n=590`, zero weight edits):** `+4.16%` Macro-5 (`63.02% → 67.18%`, `95% CI [+0.82, +7.47]`), LiveCodeBench `61.2% → 82.5%` (`+21.2%`), cap hits `107 → 0` (`-100%`), `~1.7×` fewer tokens, from an `8.35 MB` `jepa_head.safetensors` (`0.8961` Val Success / `0.9302` @ `513..1024` tok / `0.8877` Tangent AUROC).

---

## Part 1 — Progressive Online JEPA Adaptation (`~0.5–1 day`, Zero Regression Guarantee)

### 1.1 Goal & Honest Scope
Continuously adapt `jepa_head.safetensors` (`2.08M` FP32 params, `8.35 MB`, trains in `14s`) to a user's live workload (e.g., Rust+CUDA, Three.js shaders, Czech systems engineering, custom tool workflows) **without ever storing raw prompt text, without guessing noisy labels on unrated free-form chat, and with a strict Val-AUROC rollback gate**.

- **What Online JEPA improves automatically:**
  1. Domain-specific `[THINK]` spiral detection (`p_spiral`) — catches loops earlier with even fewer false breaks on the user's actual prompt styles.
  2. Verifiable outcome ranking (`p_success`) on coding / tool-execution turns — sharpens `Guarded-Bo2` replica selection on the user's real codebase.
  3. Self-supervised latent geometry (`z_mid → z_fin` bilinear tangent fiber alignment) — adapts representation space to the user's distribution with zero labels required.
- **What Online JEPA does NOT do alone:** It steers and prunes what the 95B model already knows; teaching brand-new domain skills to the 95B weights uses **Part 2** (fast 5-minute LoRA RFT).

### 1.2 Privacy-Preserving Latent Experience Ring Buffer (`crates/engine/src/nemochonk/jepa_replay.rs`)
Add a new lightweight module `jepa_replay.rs` wired into `JepaRuntime` & `NemoChonkPipeline`:

```rust
/// Fixed-size anonymous latent record (zero raw prompt/completion text!).
/// Size: 6 * 3072 * 2 bytes (FP16) + 32 bytes header = 36,896 bytes (~36 KB).
/// A 1,500-record ring buffer uses only ~54 MB on disk and ~0 MB VRAM.
#[repr(C)]
pub struct JepaReplayRecord {
    pub magic: u32,               // 0x4A455041 ("JEPA")
    pub version: u16,             // 1
    pub label_flags: u16,         // bit 0: has_spiral, bit 1: has_success, bit 2: is_self_sup_only
    pub req_hash_u64: u64,        // salted hash of request_id (links optional feedback without storing text)
    pub timestamp_s: u64,
    pub think_tokens: u32,
    pub max_new: u32,
    pub y_spiral: i8,             // -1 = unknown, 0 = clean, 1 = spiral
    pub y_success: i8,            // -1 = unknown, 0 = fail,  1 = pass
    pub domain_tag: u16,          // 0=general, 1=code/verify, 2=tools, 3=vision
    // Mean-pooled FP16 latent snapshots (IEEE f16 bits)
    pub z_prompt_mid: [u16; 3072],
    pub z_prompt_fin: [u16; 3072],
    pub z_think_mid:  [u16; 3072],
    pub z_think_fin:  [u16; 3072],
    pub z_win_mid:    [u16; 3072],
    pub z_win_fin:    [u16; 3072],
}
```

- **Storage:** Append-only circular file (`--jepa-replay-path`, default `<jepa_dir>/jepa_replay_ring.bin`, capped at `max_records = 1500` → `~54 MB`). Disabled unless `--jepa-online-log` is passed or toggled on.
- **Zero decode-path blocking:** Completed `JepaDecodeTracker` snapshots are pushed into a bounded `mpsc::SyncSender` (`cap=64`) drained by a background writer thread (drops silently if full; `0 µs` on decode hot path).

### 1.3 Strict Two-Tier Labeling Rules (Zero Label Poisoning!)

| Signal Source | `y_spiral` | `y_success` | Notes |
|---|---|---|---|
| Hit `max_tokens` inside `[THINK]` (`!closed_think`) | `1` | `0` | 100% objective budget-death |
| Triggered `BreakByReserve` | `1` | `-1` (masked) | Objective overthinking near cap |
| Client cancelled / Stop button after `think_tokens >= 2048` while `in_think` | `1` | `-1` (masked) | Explicit user abort of runaway thinking |
| Clean `[/THINK]` closure with `finish_reason == "stop"` and `< 0.65 * max_new` | `0` | `-1` (masked) | Objective non-spiral; **never** guesses `y_success`! |
| Sandbox / tool execution (`/v1/code/verify` or tool return `exit_code == 0` vs error) | auto | `1` / `0` | Ground-truth verifiable outcome |
| Explicit user feedback (`POST /v1/jepa/feedback`) | unchanged | `1` / `0` | Thumbs-up / thumbs-down / Regenerate linked by `req_id` |

- **Masked loss rule:** Records with `y_success == -1` contribute **only** to `L_spiral` + `L_vicreg` + self-supervised `z_mid → z_fin` cosine alignment, **never** to `L_bce_success`!

### 1.4 HTTP & Dashboard Extensions (`crates/server/src/nemochonk_server.rs`, `dashboard.rs`)
1. **New endpoints:**
   - `POST /v1/jepa/feedback` — `{"request_id": "chatcmpl-nc-...", "outcome": "pass" | "fail" | "regenerate"}` updates `y_success` on the matching ring-buffer entry (matched by `req_hash_u64`).
   - `GET /v1/jepa/replay/stats` — returns `{ total_records, labeled_spiral, labeled_success, last_update_ts, updates_promoted, updates_rejected }`.
   - `POST /v1/jepa/update_now` — manually triggers an idle shadow-mode retrain & gate check (returns full before/after Val AUROC report).
2. **Dashboard card & 3D Atlas updates (`dashboard.rs`):**
   - Show **Online Replay Buffer fill** (`N / 1,500`), labeled spiral/success counts, last shadow-gate decision (`PROMOTED` / `REJECTED`), and an `Online Learning: ON/OFF` toggle.
   - Pulse the 3D Atlas JEPA prism emerald when a shadow update promotes cleanly.

### 1.5 Safe Shadow-Mode Idle Retrainer (`tools/jepa_online_updater.py` or pure-Rust micro-trainer)
Triggered automatically when `active_requests == 0` and `new_records >= 100` (or nightly):
1. **50/50 Anchored Replay Mix:** Loads the permanent verified offline anchor pack (`data/v3_0_jepa_latents.pt`, `3,114` Matilda-grade multi-domain prefixes) + live ring-buffer records (`jepa_replay_ring.bin`).
2. **Warm-Start Micro-Update (`14s` on CPU or spare GPU):** Fine-tunes from current `jepa_head.safetensors` with low LR (`1e-4`), Dropout `0.35`, weight decay `0.08`, and masked loss (`y == -1` ignored cleanly).
3. **Mandatory Hard Rollback Gate (NEVER degrades baseline!):**
   - Evaluates candidate vs. incumbent head on BOTH:
     - **Anchor Val Split** (33 held-out unseen tasks from `v3_0_jepa_latents.pt`)
     - **Recent Live Val Split** (latest 15% of ring-buffer tasks)
   - **Promote ONLY IF:**
     - `cand_anchor_suc_auroc >= incumbent_anchor_suc_auroc - 0.005`
     - `cand_anchor_spi_auroc >= incumbent_anchor_spi_auroc - 0.005`
     - `cand_live_spi_auroc >= incumbent_live_spi_auroc`
     - Recalibrated `spiral_thresh` achieves `Pass FPR <= 3.0%` on Anchor Val!
   - On PASS: writes versioned backup `jepa_head.prev.safetensors` and hot-swaps atomically via `POST /v1/jepa/load` (`26 ms`, zero KV invalidation!).
   - On FAIL: discards candidate and logs exact metric diff.

### 1.6 Dry Tests for Part 1 (Mandatory Before Turning On!)
- **Dry Test J1 (Ring-Buffer Round-Trip & Privacy Audit):** Rust unit test asserting wrap-around overwrites oldest records cleanly, `JepaReplayRecord` contains zero string/token fields, and `feedback` updates `y_success` by `req_hash_u64` in O(1).
- **Dry Test J2 (Poison-Resistance Test):** Inject 200 deliberately mislabeled/random records into a test ring buffer and assert the Shadow Gate **rejects** the corrupted candidate (`updates_rejected += 1`, incumbent untouched!).

---

## Part 2 — Native `breadgin` Training Acceleration (`10×–25×` Speedup)

### 2.1 Bottleneck Breakdown (Measured on 4× CMP 170HX during `v3.0` RFT)
- Current PyTorch PP4 `dsa_shared` RFT (`88` Shard-1 BF16 targets, `grad_accum=4`): **`55s / step`** (`~13.8s / trace`).
  - **~70% (`~9.5s/trace`):** Python loop over active MXFP4 experts in `PackedMXFP4Experts.forward` (~5,000 Python Triton launches/pass).
  - **~25% (`~3.5s/trace`):** Sequential 1-GPU-at-a-time PP4 pipeline bubble.
  - **~5%:** One-time reference-logprob caching (`~19 min` when not persisted to disk).

### 2.2 Stage 2A — Hybrid `breadgin` SM80 CUDA Op + `2× PP2` DDP (**~1–2 days → `~10×` Faster = 5-Min RFT!**)
Eliminates 95% of the bottleneck with minimal surface area and 100% PyTorch autograd safety:

1. **New crate/extension `crates/train-ops/` (C++/CUDA + `pybind11`):**
   - **Forward:** Calls `breadgin_kernels`'s existing 1-launch SM80 grouped-MXFP4 MoE GEMM (`nemochonk_mxfp4_grouped_gemm_bf16`) directly on CSR-sorted `[T*10, 768]` inputs.
   - **Backward (`dX = dY @ W` ONLY!):** Because all 512 routed MXFP4 experts are **100% frozen**, backward never computes `dW`! We add a single SM80 CUDA kernel `nemochonk_mxfp4_grouped_gemm_dx_bf16` (transposed dequant-in-register WMMA `dX = dY @ W_e` + clamped-ReLU² derivative `(2 * relu(h) * (h < clamp))`).
   - **Dry Test T1 (`gradcheck`):** Assert `max_abs_diff < 1e-2` (BF16) and cosine similarity `> 0.9999` between `breadgin_train_ops` and reference PyTorch `_MXFP4FrozenLinearFn` across random `[T, 768]` batches & top-10 routing tables!
2. **`2× PP2` Data-Parallel Loader (`[0,1]` + `[2,3]`):**
   - Each 2-GPU replica holds the full 95B model (`53.98 GiB / 128 GiB` = `42%` VRAM!), running 2 traces in parallel and all-reducing only `9.1M` LoRA gradients (`18 MB`).
3. **Persistent Reference-Logprob Cache (`data/<run>_ref_logprobs.pt`):**
   - Saved once on disk (or even computed via `breadgin`'s `5,640 tok/s` prefill engine!) → cuts the 19-min warmup to `~20 seconds`!

- **Result:** `55s/step → ~4–6s/step` (**`~10×` speedup** — full 60-step RFT completes in **`~5 minutes`**!).

### 2.3 Stage 2B — Full Native Rust+CUDA LoRA Trainer inside `breadgin` (`POST /v1/train/step`, **~1.5–2 weeks → `15×–25×` + Zero Restarts**)
Long-term capstone once Stage 2A proves repeatable multi-generation gains:
- Reuse the exact 95B weights already resident in `breadgin`'s `2× PP2` VRAM (`0` model reload time!).
- Add SM80 backward kernels inside `crates/kernels/src/nemochonk_bwd.cu`:
  1. Frozen MXFP4 MoE `dX` (reused directly from Stage 2A),
  2. BF16 Linear `dX`, RMSNorm / Wide-Residual backward,
  3. Chunked GDP-3HH WY recurrence backward & DSA top-K sparse attention backward,
  4. Fused LoRA `dA, dB` + FP32 AdamW state directly inside `NemoChonkStage`.
- Expose `POST /v1/train/rft_step` (drains inference slots cleanly, runs `N` gradient steps across both `2× PP2` replicas, re-merges BF16 delta into live weights, updates CUDA Graphs, and resumes serving with zero process restart!).
- **Dry Test T2:** Assert Step-0 `eval()` KL `== 0.000000` and `< 1e-3` gradient cosine agreement against PyTorch on a 2-layer synthetic NemoChonk fixture before enabling on 95B.

---

## Implementation Order & Milestones

| Priority | Milestone | Effort | Expected Impact |
|---|---|---|---|
| **1** | **Part 1: Progressive Online JEPA** (`jepa_replay.rs`, `/v1/jepa/feedback`, Shadow-Mode 14s updater + Val-AUROC gate, Dashboard panel) | `0.5–1 day` | Continuous zero-regression JEPA calibration to the user's daily coding/3D/tool workflow |
| **2** | **Part 2A: `breadgin_train_ops` Fused MXFP4 Backward + `2× PP2` DDP** | `1–2 days` | **`~10×` faster 95B LoRA training** (`55 min → ~5 min` per 60-step RFT!) |
| **3** | **Part 2B: Native `POST /v1/train/rft_step` inside `breadgin`** | `1.5–2 weeks` | **`15×–25×` faster + zero-restart live serving & training** in one binary |
