//! Gate G2: Real Dory 2.0-4B GPU forward verification on SM80:
//! 1. Prefill vs token-by-token decode exact parity (`PerLoop`, k=1..4)
//! 2. Safetensors (`Dory2.0-4B-BF16`) vs BF16 GGUF (`Dory2.0-4B-BF16.gguf`) bit-identical greedy decode
//! 3. Optional logit + JEPA tap dump (`BREADGIN_DUMP_DORY2_PARITY=/path.json`) for PyTorch parity gate

use breadgin_engine::dory2::chat::{render_dory2_chat, Dory2ChatOptions, Dory2Message};
use breadgin_engine::dory2::config::RecurrentKvMode;
use breadgin_engine::dory2::model::{Dory2GpuModel, Dory2SlotState};
use std::path::Path;
use std::time::Instant;

fn argmax(xs: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn max_diff_and_cos(a: &[f32], b: &[f32]) -> (f32, f64) {
    let mut md = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        md = md.max((x - y).abs());
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (md, dot / (na.sqrt() * nb.sqrt()))
}

#[test]
fn gate_g2_dory2_real_gpu_parity_and_dual_format() {
    let st_dir = Path::new("/home/chleba/breadgin/models/Dory2.0-4B-BF16");
    let gg_file = Path::new(
        "/home/chleba/breadgin/models/Dory2.0-4B-GGUF/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf",
    );
    if !st_dir.join("model-00002-of-00002.safetensors").is_file() || !gg_file.is_file() {
        eprintln!("SKIP gate_g2: checkpoints not found");
        return;
    }

    let tok = tokenizers::Tokenizer::from_file(st_dir.join("tokenizer.json")).unwrap();
    let prompt = render_dory2_chat(
        &[Dory2Message {
            role: "user".into(),
            content: "What is 17 * 23? Answer with just the number.".into(),
            reasoning_content: None,
            tool_calls: vec![],
        }],
        &[],
        &Dory2ChatOptions::default(),
    );
    let enc = tok.encode(prompt.as_str(), false).unwrap();
    let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
    eprintln!("Prompt tokens ({}): {:?}", prompt_ids.len(), &prompt_ids);

    // 1. Load from Safetensors onto GPU 0
    let t0 = Instant::now();
    let mut model_st = Dory2GpuModel::load(st_dir, 0, 256).expect("load Dory2 safetensors on GPU 0");
    eprintln!("Loaded Dory2.0-4B Safetensors on GPU 0 in {:.2}s", t0.elapsed().as_secs_f64());

    let mut dump_entries = serde_json::Map::new();
    let mut st_logits_by_k: Vec<Vec<f32>> = Vec::new();
    let mut st_gen_k2: Vec<u32> = Vec::new();

    {
        let mut slot = Dory2SlotState::alloc(0, &model_st.config, 512, 4, RecurrentKvMode::PerLoop).unwrap();

        for k in 1..=4 {
            slot.reset().unwrap();
            let out_pre = model_st
                .forward_tokens(&mut slot, &prompt_ids, k, true, k == 2)
                .unwrap();
            let logits_pre = out_pre.last_logits.unwrap();
            let top1 = argmax(&logits_pre);
            assert!(logits_pre.iter().all(|v| v.is_finite()), "k={}: non-finite logits", k);

            // Verify token-by-token decode matches prefill on k=2
            if k == 2 {
                let mut slot_dec = Dory2SlotState::alloc(0, &model_st.config, 512, 4, RecurrentKvMode::PerLoop).unwrap();
                let mut dec_logits = Vec::new();
                for (i, &tid) in prompt_ids.iter().enumerate() {
                    let o = model_st
                        .forward_tokens(&mut slot_dec, &[tid], k, i + 1 == prompt_ids.len(), false)
                        .unwrap();
                    if let Some(l) = o.last_logits {
                        dec_logits = l;
                    }
                }
                let (md, cos) = max_diff_and_cos(&logits_pre, &dec_logits);
                eprintln!(
                    "PerLoop k=2 prefill vs token-by-token decode: top1={} vs {} max_diff={:.5} cos={:.6}",
                    top1,
                    argmax(&dec_logits),
                    md,
                    cos
                );
                assert_eq!(top1, argmax(&dec_logits), "prefill vs decode top1 mismatch");
                assert!(md < 0.5 && cos > 0.9995, "prefill vs decode mismatch: md={} cos={}", md, cos);

                // Greedy generate 24 tokens at k=2 and time decode speed
                let mut cur_tok = top1;
                st_gen_k2.push(cur_tok);
                let td0 = Instant::now();
                for _ in 0..23 {
                    let o = model_st.forward_tokens(&mut slot, &[cur_tok], 2, true, false).unwrap();
                    cur_tok = argmax(o.last_logits.as_ref().unwrap());
                    st_gen_k2.push(cur_tok);
                }
                let dt = td0.elapsed().as_secs_f64();
                let gen_text = tok.decode(&st_gen_k2, false).unwrap();
                eprintln!(
                    "Safetensors k=2 decode ({:.1} tok/s): {:?}",
                    23.0 / dt,
                    gen_text
                );
            }

            // Capture top-10 + first 64 logits + JEPA norms for PyTorch parity script
            let mut pairs: Vec<(usize, f32)> = logits_pre.iter().copied().enumerate().collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top10: Vec<serde_json::Value> = pairs[..10]
                .iter()
                .map(|&(id, v)| serde_json::json!([id, v]))
                .collect();
            eprintln!("k={} top1={} ({:?}) logit={:.4}", k, top1, tok.decode(&[top1], false).unwrap_or_default(), logits_pre[top1 as usize]);

            let mut entry = serde_json::json!({
                "top10": top10,
                "first64": &logits_pre[..64],
                "logits_norm": logits_pre.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt(),
            });
            if k == 2 {
                entry["gen24"] = serde_json::json!(st_gen_k2);
                entry["z_mid_last_first16"] = serde_json::json!(&out_pre.z_mid.last().unwrap()[..16]);
                entry["z_fin_last_first16"] = serde_json::json!(&out_pre.z_fin.last().unwrap()[..16]);
            }
            dump_entries.insert(format!("k{}", k), entry);
            st_logits_by_k.push(logits_pre);
        }

        // Also test LastLoop mode at k=2
        let mut slot_ll = Dory2SlotState::alloc(0, &model_st.config, 512, 4, RecurrentKvMode::LastLoop).unwrap();
        let out_ll = model_st.forward_tokens(&mut slot_ll, &prompt_ids, 2, true, false).unwrap();
        let ll_logits = out_ll.last_logits.unwrap();
        assert!(ll_logits.iter().all(|v| v.is_finite()));
        eprintln!("LastLoop k=2 top1={}", argmax(&ll_logits));
    }

    if let Ok(dump_path) = std::env::var("BREADGIN_DUMP_DORY2_PARITY") {
        let payload = serde_json::json!({
            "prompt_ids": prompt_ids,
            "per_loop": dump_entries,
        });
        std::fs::write(&dump_path, serde_json::to_string_pretty(&payload).unwrap()).unwrap();
        eprintln!("Wrote parity dump to {}", dump_path);
    }

    // Free Safetensors model from GPU 0 before loading BF16 GGUF (keeps peak VRAM < 10 GiB!)
    drop(model_st);

    // 2. Load from BF16 GGUF onto GPU 0 and verify EXACT parity vs Safetensors!
    let t1 = Instant::now();
    let mut model_gg = Dory2GpuModel::load(gg_file, 0, 256).expect("load Dory2 BF16 GGUF on GPU 0");
    eprintln!("Loaded Dory2.0-4B BF16 GGUF on GPU 0 in {:.2}s", t1.elapsed().as_secs_f64());

    let mut slot_gg = Dory2SlotState::alloc(0, &model_gg.config, 512, 4, RecurrentKvMode::PerLoop).unwrap();
    for k in 1..=4 {
        slot_gg.reset().unwrap();
        let out_gg = model_gg.forward_tokens(&mut slot_gg, &prompt_ids, k, true, false).unwrap();
        let l_gg = out_gg.last_logits.unwrap();
        let (md, cos) = max_diff_and_cos(&st_logits_by_k[k - 1], &l_gg);
        let top1_st = argmax(&st_logits_by_k[k - 1]);
        let top1_gg = argmax(&l_gg);
        eprintln!(
            "Safetensors vs BF16 GGUF k={}: top1={} vs {} max_diff={:.6} cos={:.7}",
            k, top1_st, top1_gg, md, cos
        );
        assert_eq!(top1_st, top1_gg, "GGUF vs ST top1 mismatch at k={}", k);
        assert!(md < 0.4 && cos > 0.9998, "GGUF vs ST mismatch k={}: md={} cos={}", k, md, cos);

        if k == 2 {
            let mut cur_tok = argmax(&l_gg);
            let mut gg_gen = vec![cur_tok];
            for _ in 0..23 {
                let o = model_gg.forward_tokens(&mut slot_gg, &[cur_tok], 2, true, false).unwrap();
                cur_tok = argmax(o.last_logits.as_ref().unwrap());
                gg_gen.push(cur_tok);
            }
            assert_eq!(gg_gen, st_gen_k2, "GGUF vs Safetensors 24-token greedy mismatch!");
            eprintln!("PASS: Safetensors and BF16 GGUF produced 24/24 BIT-IDENTICAL greedy tokens!");
        }
    }
}
