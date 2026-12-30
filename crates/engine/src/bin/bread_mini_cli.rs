//! Gate L-5 Parity Verifier & Native Rust Inference CLI for `bread-mini` (`mHC` + `MoJEPA`).
//!
//! Usage:
//!   cargo run --release --bin bread_mini_cli -- --model-dir /path/to/bread_mini_v02_export --verify-parity
//!   cargo run --release --bin bread_mini_cli -- --model-dir /path/to/bread_mini_v02_export --prompt "Hello" --loops 4

use breadgin_engine::bread_mini::{
    cosine_similarity, select_best_loop_with_rewind, softmax_inplace, BreadMiniEngine,
    BreadMiniState, MoJepaExecutive,
};
use rand::Rng;
use serde::Deserialize;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Deserialize)]
struct GoldenMoJepa {
    p_succ: Vec<f32>,
    p_stall: Vec<f32>,
    p_oscillate: Vec<f32>,
    p_premature: Vec<f32>,
    utility: Vec<f32>,
}

#[derive(Deserialize)]
struct GoldenParity {
    tokens: Vec<usize>,
    num_loops: usize,
    last_coda_hidden: Vec<f32>,
    top1_token: usize,
    top1_logit: f32,
    logits_head64: Vec<f32>,
    z_fin_last_loop_head64: Vec<f32>,
    mojepa: Option<GoldenMoJepa>,
}

fn sample_token(logits: &[f32], temp: f32, top_p: f32, rng: &mut impl Rng) -> usize {
    if temp <= 1e-4 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(k, _)| k)
            .unwrap_or(0);
    }
    let mut probs: Vec<f32> = logits.iter().map(|&x| x / temp).collect();
    softmax_inplace(&mut probs);
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
    let mut cdf = 0.0f32;
    let mut keep = 0usize;
    for &i in &idx {
        cdf += probs[i];
        keep += 1;
        if cdf >= top_p {
            break;
        }
    }
    let r: f32 = rng.gen::<f32>() * cdf;
    let mut acc = 0.0f32;
    for &i in &idx[..keep] {
        acc += probs[i];
        if acc >= r {
            return i;
        }
    }
    idx[0]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = PathBuf::new();
    let mut verify_parity = false;
    let mut mojepa_auto = false;
    let mut repl = false;
    let mut prompt: Option<String> = None;
    let mut loops: usize = 4;
    let mut r_max: usize = 8;
    let mut max_tokens: usize = 96;
    let mut temp: f32 = 0.0;
    let mut top_p: f32 = 0.9;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(&args[i]);
            }
            "--verify-parity" => verify_parity = true,
            "--mojepa-auto" => mojepa_auto = true,
            "--repl" => repl = true,
            "--prompt" => {
                i += 1;
                prompt = Some(args[i].clone());
            }
            "--loops" => {
                i += 1;
                loops = args[i].parse().expect("invalid --loops");
            }
            "--r-max" => {
                i += 1;
                r_max = args[i].parse().expect("invalid --r-max");
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args[i].parse().expect("invalid --max-tokens");
            }
            "--temp" => {
                i += 1;
                temp = args[i].parse().expect("invalid --temp");
            }
            "--top-p" => {
                i += 1;
                top_p = args[i].parse().expect("invalid --top-p");
            }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    if model_dir.as_os_str().is_empty() {
        eprintln!("Usage: bread_mini_cli --model-dir <dir> [--verify-parity | --prompt <text> | --repl] [--mojepa-auto] [--loops N] [--temp T]");
        std::process::exit(1);
    }

    let t0 = Instant::now();
    let engine = BreadMiniEngine::load(&model_dir).expect("load BreadMiniEngine");
    let mojepa = if model_dir.join("mojepa.safetensors").exists() {
        Some(MoJepaExecutive::load(&model_dir).expect("load MoJepaExecutive"))
    } else {
        None
    };
    println!(
        "[breadgin/bread-mini] Loaded {} (d_model={}, core={}L, vocab={}) in {:.2}s | MoJEPA={}",
        engine.cfg.arm_name,
        engine.cfg.d_model,
        engine.cfg.n_core_layers,
        engine.cfg.vocab_size,
        t0.elapsed().as_secs_f32(),
        if mojepa.is_some() { "ON" } else { "OFF" }
    );

    if verify_parity {
        let g_raw = std::fs::read_to_string(model_dir.join("parity_golden.json"))
            .expect("read parity_golden.json");
        let golden: GoldenParity = serde_json::from_str(&g_raw).expect("parse parity_golden.json");

        let mut st = BreadMiniState::new(&engine.cfg, golden.num_loops.max(8), 2048);
        let mem_before = st.allocated_bytes();
        let t_run = Instant::now();
        let mut last_traces = (Vec::new(), Vec::new());
        for (idx, &tid) in golden.tokens.iter().enumerate() {
            let is_last = idx + 1 == golden.tokens.len();
            last_traces = engine.forward_token(tid, golden.num_loops, &mut st, is_last);
        }
        let elapsed_ms = t_run.elapsed().as_secs_f64() * 1000.0;
        let mem_after = st.allocated_bytes();

        let coda_cos = cosine_similarity(&st.h_out, &golden.last_coda_hidden);
        let logits_cos = cosine_similarity(&st.logits[..64], &golden.logits_head64);
        let zfin_cos = cosine_similarity(&last_traces.1.last().unwrap()[..64], &golden.z_fin_last_loop_head64);

        let (top1_tok, top1_val) = st
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(k, &v)| (k, v))
            .unwrap();

        println!(
            "[Gate L-5 Parity] coda_cos={:.7} | logits64_cos={:.7} | z_fin_cos={:.7} | top1={} (golden {}) | logit={:.4} (golden {:.4}) | {:.1}ms for {} tok | mem_growth={} B",
            coda_cos,
            logits_cos,
            zfin_cos,
            top1_tok,
            golden.top1_token,
            top1_val,
            golden.top1_logit,
            elapsed_ms,
            golden.tokens.len(),
            mem_after.saturating_sub(mem_before)
        );
        assert!(coda_cos > 0.9999, "coda_cos failed Gate L-5: {}", coda_cos);
        assert!(logits_cos > 0.9999, "logits_cos failed Gate L-5: {}", logits_cos);
        assert_eq!(top1_tok, golden.top1_token, "top1 token mismatch!");
        assert_eq!(mem_before, mem_after, "memory grew during forward!");

        if let (Some(m), Some(gm)) = (&mojepa, &golden.mojepa) {
            let t_m = Instant::now();
            let mout = m.forward(&last_traces.0, &last_traces.1);
            let m_us = t_m.elapsed().as_secs_f64() * 1e6;
            let max_err = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
            };
            let max_u_err = max_err(&mout.utility, &gm.utility);
            let max_ps_err = max_err(&mout.p_succ, &gm.p_succ);
            let max_st_err = max_err(&mout.p_stall, &gm.p_stall);
            let max_os_err = max_err(&mout.p_oscillate, &gm.p_oscillate);
            let max_pr_err = max_err(&mout.p_premature, &gm.p_premature);
            let (l_run, k_star) = select_best_loop_with_rewind(&mout, 0.55, 0.20, 0.65, 2);
            println!(
                "[Gate L-5 MoJEPA] max_err: util={:.2e} succ={:.2e} stall={:.2e} osc={:.2e} prem={:.2e} | latency={:.1} us ({:.3} ms) | halt=(run={}, k*={})",
                max_u_err, max_ps_err, max_st_err, max_os_err, max_pr_err,
                m_us, m_us / 1000.0, l_run, k_star
            );
            assert!(max_u_err < 5e-3 && max_ps_err < 5e-3 && max_st_err < 5e-3 && max_os_err < 5e-3 && max_pr_err < 5e-3);
        }
        println!("=== GATE L-5 NATIVE RUST PARITY PASSED ===");
        return;
    }

    let run_reply = |p_txt: &str, use_auto: bool, fixed_loops: usize| {
        let tok_path = model_dir.join("tokenizer.json");
        let tok = tokenizers::Tokenizer::from_file(&tok_path).expect("load tokenizer.json");
        let formatted = format!("<|user|>\n{}\n<|assistant|>\n", p_txt);
        let enc = tok.encode(formatted, false).expect("encode prompt");
        let mut st = BreadMiniState::new(&engine.cfg, fixed_loops.max(r_max).max(8), 2048);
        let mut rng = rand::thread_rng();

        let t_prefill = Instant::now();
        for &tid in enc.get_ids() {
            engine.forward_token(tid as usize, fixed_loops, &mut st, false);
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let eot_id = tok.token_to_id("<|endoftext|>").unwrap_or(0) as usize;
        let user_id = tok.token_to_id("<|user|>").unwrap_or(2) as usize;
        let mut gen_ids: Vec<u32> = Vec::new();
        let mut total_loops = 0usize;
        let mut rewinds = 0usize;
        let t_gen = Instant::now();
        for _ in 0..max_tokens {
            let nxt = sample_token(&st.logits, temp, top_p, &mut rng);
            if nxt == eot_id || nxt == user_id {
                break;
            }
            gen_ids.push(nxt as u32);
            if use_auto {
                if let Some(ref m) = mojepa {
                    let (lr, ks) = engine.forward_token_adaptive(nxt, r_max, &mut st, m, 0.55, 0.20, 0.65, 2);
                    total_loops += lr;
                    if ks < lr {
                        rewinds += 1;
                    }
                } else {
                    engine.forward_token(nxt, fixed_loops, &mut st, false);
                    total_loops += fixed_loops;
                }
            } else {
                engine.forward_token(nxt, fixed_loops, &mut st, false);
                total_loops += fixed_loops;
            }
        }
        let gen_s = t_gen.elapsed().as_secs_f64().max(1e-6);
        let reply = tok.decode(&gen_ids, false).unwrap_or_default();
        println!("{}", reply);
        let avg_l = total_loops as f64 / gen_ids.len().max(1) as f64;
        eprintln!(
            "[breadgin native CPU: prefill={} tok ({:.1}ms) | decode={} tok ({:.1} tok/s) | avg_loops={:.2} | rewinds={}]",
            enc.len(),
            prefill_ms,
            gen_ids.len(),
            gen_ids.len() as f64 / gen_s,
            avg_l,
            rewinds
        );
    };

    if let Some(ref p_txt) = prompt {
        run_reply(p_txt, mojepa_auto, loops);
    } else if repl {
        println!("Native Rust bread-mini REPL (type /quit to exit):");
        let stdin = io::stdin();
        loop {
            print!("\nYou> ");
            let _ = io::stdout().flush();
            let mut line = String::new();
            if stdin.read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed == "/quit" || trimmed == "/exit" {
                break;
            }
            run_reply(trimmed, mojepa_auto, loops);
        }
    }
}
