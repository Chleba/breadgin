# qwen4 server K-sweep: MTP vs DFlash2 vs plain (2026-12-13)

Setup: 1× GPU, qwen4-35b-a3b W4A16, `--no-vision`, port 8932, temp 0,
non-streaming `/v1/completions`, max_tokens 700 (all runs hit the 700 cap,
finish_reason=length), 3 completions per server start (r1 = warmup; table
reports r3, r2 agreed within ~0.3%). `GLM5_SPEC_PROFILE=1` for per-step stats.
Harness: `tools/k_sweep.sh`. Raw responses: `resp_<mode>_r{1,2,3}.json`,
wall times: `wall_<mode>_r{1,2,3}.txt` (serve logs with raw `[specprof]`
lines are gitignored — stats below are aggregated from them).

## Throughput (700-token completions)

| mode          | tok/s  | vs plain | mean tok/step | mean step ms | mean verify ms |
|---------------|--------|----------|---------------|--------------|----------------|
| plain         |  67.7  | 1.00x    | 1.000         | 14.76 (fwd)  | —              |
| dflash2 K=3   | 110.9  | 1.64x    | 1.891         | 16.99         | 16.99          |
| mtp K=1       |  99.1  | 1.46x    | 1.684         | 16.85         | 16.85          |
| mtp K=2       | 105.2  | 1.55x    | 2.032         | 19.15         | 19.14          |
| mtp K=3       | 101.7  | 1.50x    | 2.186         | 21.39         | 21.39          |

## Acceptance per position (fraction of steps with acc >= j)

| mode        | P(acc>=1) | P(acc>=2) | P(acc>=3) | mean acc |
|-------------|-----------|-----------|-----------|----------|
| dflash2 K=3 | 0.533     | 0.245     | 0.114     | 0.891    |
| mtp K=1     | 0.684     | —         | —         | 0.684    |
| mtp K=2     | 0.691     | 0.341     | —         | 1.032    |
| mtp K=3     | 0.682     | 0.349     | 0.154     | 1.186     |

## Verdict

- DFlash2 K=3 remains the fastest mode (1.64x) and stays the default drafter.
- Best MTP setting is K=2 (1.55x): position-1 acceptance is high (0.69) but
  each extra verify position costs ~1.4 ms/step (16.9 → 19.1 → 21.4 ms), so
  K=3's extra acceptance (P>=3 = 0.154) does not pay for itself.
- MTP K=2 needs no separate drafter checkpoint (loads the MTP layer from the
  main checkpoint), so it is the recommended fallback when the DFlash2 drafter
  dir is unavailable.

## Losslessness (same run, same prompt, temp 0)

`choices[0].text` byte-identical across plain / dfk3 / mtp1 / mtp2 / mtp3
(3411 chars each; full JSON differs only in id/created/timing fields).
CLI losslessness: `evidence/mtp/cli_base.txt` md5-identical to
`cli_mtp_k{1,2,3}.txt` (512-token RoPE-prompt generations); re-verified
K=2 post-sweep — byte-identical, 115.8 tok/s vs 70.0 plain (1.65x CLI).
