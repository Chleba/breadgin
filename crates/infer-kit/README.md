# `infer-kit` — Reusable Test-Time Compute, Hardened Sandbox & Live Orchestration Kit

`infer-kit` is a **100% model-agnostic, hardware-agnostic, zero-CUDA** Rust library crate extracted from `breadgin` so any future custom inference engine (NVIDIA SM80/SM89/SM90/SM100, AMD ROCm, Apple Metal, CPU, or hybrid clusters; any model family) can drop in test-time scaling, hardened code verification, and real-time orchestration telemetry in minutes.

## Modules

| Module | Purpose |
|---|---|
| `infer_kit::backend` | Minimal `InferenceBackend` trait + model-agnostic message/sampling/slot abstractions |
| `infer_kit::budget` | `IntelligenceMode` router (`standard` / `-think` / `-pro` / `-verify`) & Adaptive Thinking-Budget Controller |
| `infer_kit::consensus` | Smart Consensus Fast-Path (exact tool calls, normalized `\boxed{...}` math answers, normalized fenced code blocks, exact text) + agent anti-loop scoring |
| `infer_kit::deep_think` | Generic `run_self_verify` (`-think`) and `run_parallel_synthesis` (`-pro`) over any `InferenceBackend` |
| `infer_kit::sandbox` | Kernel-enforced unprivileged Linux sandbox: **Landlock LSM (ABI v1–v4)** filesystem & TCP allowlist + **Seccomp-BPF** syscall deny-list (blocks all networking, `ptrace`, `mount`, `unshare`, `bpf`, `io_uring`, etc.) + `setrlimit` (`AS`, `CPU`, `FSIZE`, `NOFILE`, `CORE=0`) + `PR_SET_NO_NEW_PRIVS` + `setsid`/`killpg` + bounded stdout/stderr readers + `--sandbox auto\|strict\|off` |
| `infer_kit::verifier` | Generic `run_execution_verify` (`-verify`): 2-path parallel codegen → parallel hardened Python/Rust sandbox verification → Live-KV prefix-cached self-debug repair rounds |
| `infer_kit::orchestrator` | Zero-hot-path real-time `OrchestrationTracker` (lock-free `AtomicUsize` per-path live token counters, bounded ring buffers, RAII `RunGuard`, JSON snapshot for live dashboards) |

## Plugging in a New Engine / Model / Hardware

1. Add `infer-kit = { path = "../infer-kit" }` to your server crate's `Cargo.toml`.
2. Implement `infer_kit::backend::InferenceBackend` for your engine + tokenizer adapter (~100–150 lines — see `crates/server/src/backend_adapter.rs` for the `breadgin` reference).
3. If your backend does not yet support GPU KV cloning, simply return `Err("clone unsupported".into())` from `clone_slot_prefix` (or `None` from `try_acquire_extra_slot`) — `infer-kit` degrades gracefully to single-path execution while keeping `-think`, `-verify`, consensus, and live telemetry working out of the box!
4. Expose `OrchestrationTracker::snapshot(now_ms)` and `detect_sandbox_status(mode)` on your telemetry endpoint for real-time observability.
