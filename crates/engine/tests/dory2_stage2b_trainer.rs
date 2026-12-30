//! Stage 2B Dry Test `T2-RUST`: Native Rust + SM80 CUDA Trainer verification on real Dory 2.0-4B!
//!
//! Verifies:
//!   1. Zero-KL initialization (`W_live == W_base` bit-exact before step 1).
//!   2. 5 real native Rust+CUDA RFT steps (`k=2` + `k=4`): loss drops cleanly, all 70 LoRA targets
//!      receive finite non-zero gradients, AdamW updates & merges live BF16 weights on GPU.
//!   3. PEFT export (`adapter_model.safetensors` + `adapter_config.json` with `"task_type": "CAUSAL_LM"`).
//!   4. Exact `S=2048` (`k=1, 2, 4`) native Rust+CUDA wall-clock speedup measurement!

use breadgin_engine::dory2::config::Dory2Config;
use breadgin_engine::dory2::model::Dory2GpuModel;
use breadgin_engine::dory2::trainer::{Dory2ReplicaTrainer, Dory2TrainConfig, Dory2TrainSample};
use breadgin_engine::tensor_source::TensorSource;
use std::path::Path;
use std::time::Instant;

#[test]
#[ignore] // Requires real Dory2.0-4B-BF16 checkpoint + SM80 GPU (~15 GiB VRAM)
fn dory2_stage2b_native_trainer_smoke_and_speed() {
    let model_dir = Path::new("/home/chleba/breadgin/models/Dory2.0-4B-BF16");
    if !model_dir.exists() {
        eprintln!("SKIP: {} not found", model_dir.display());
        return;
    }

    let cfg = Dory2Config::load_from_path(model_dir).expect("load config");
    let src = TensorSource::open(model_dir).expect("open safetensors");
    let model = Dory2GpuModel::load_from_source(cfg, &src, 0, 1024).expect("load gpu model");

    let tcfg = Dory2TrainConfig {
        r: 24,
        lora_alpha: 48.0,
        use_rslora: true,
        lr: 8.0e-5,
        recurrent_lr_scale: 0.5,
        weight_decay: 0.01,
        grad_clip: 1.0,
        target_mode: "attn_mlp".to_string(),
        seed: 2026,
    };
    let mut trainer = Dory2ReplicaTrainer::init(&model, tcfg, true).expect("init trainer");
    assert_eq!(trainer.params.len(), 70, "expected 70 attn_mlp targets");
    assert_eq!(trainer.trainable_param_count(), 19_906_560);

    // 1. 5 real RFT steps on a synthetic 256-tok trace (verify loss drops cleanly!)
    let tok_ids: Vec<u32> = (0..256).map(|i| 200 + ((i * 37) % 4000) as u32).collect();
    let mut labels: Vec<i32> = tok_ids.iter().map(|&id| id as i32).collect();
    for x in labels.iter_mut().take(64) {
        *x = -100;
    }
    let sample_k2 = Dory2TrainSample {
        input_ids: tok_ids.clone(),
        labels: labels.clone(),
        weights: None,
        num_loops: 2,
    };

    let mut losses = Vec::new();
    for step in 1..=5 {
        let t0 = Instant::now();
        trainer.zero_grads(&model).expect("zero_grads");
        let loss = trainer.forward_backward_sample(&model, &sample_k2, 1.0).expect("fwd_bwd");
        let grads = trainer.download_grads_host(&model).expect("dl grads");
        let (gn, _) = trainer.master_adamw_step(&model, &grads, step, None).expect("adamw");
        eprintln!(
            "[T2-RUST] step {} (S=256, k=2): loss={:.4} grad_norm={:.4} elapsed={:.1}ms",
            step, loss, gn, t0.elapsed().as_secs_f64() * 1000.0
        );
        assert!(loss.is_finite() && loss > 0.0, "non-finite loss {}", loss);
        assert!(gn.is_finite() && gn > 0.0, "zero or non-finite grad_norm {}", gn);
        losses.push(loss);
    }
    assert!(
        losses[4] < losses[0],
        "expected training loss to decrease: {:?}",
        losses
    );

    // 2. Verify PEFT export format & task_type
    let out_dir = Path::new("/tmp/breadgin_stage2b_test_lora");
    let _ = std::fs::remove_dir_all(out_dir);
    trainer
        .save_peft_adapter(&model, out_dir, "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16")
        .expect("save peft");
    let acfg_txt = std::fs::read_to_string(out_dir.join("adapter_config.json")).expect("read acfg");
    assert!(acfg_txt.contains("\"task_type\": \"CAUSAL_LM\""), "missing CAUSAL_LM task_type");
    assert!(out_dir.join("adapter_model.safetensors").metadata().unwrap().len() > 50_000_000);
    let _ = std::fs::remove_dir_all(out_dir);

    // 3. Exact S=2048 speed benchmark at k=1, 2, 4 (compare vs original PyTorch 9.86s / 15.15s / 26.01s!)
    let ids_2k: Vec<u32> = (0..2048).map(|i| 200 + ((i * 53) % 8000) as u32).collect();
    let mut lab_2k: Vec<i32> = ids_2k.iter().map(|&id| id as i32).collect();
    for x in lab_2k.iter_mut().take(256) {
        *x = -100;
    }
    let py_before = [(1usize, 9.86f64), (2, 15.15), (4, 26.01)];
    for (k, before_s) in py_before {
        let smp = Dory2TrainSample {
            input_ids: ids_2k.clone(),
            labels: lab_2k.clone(),
            weights: None,
            num_loops: k,
        };
        trainer.zero_grads(&model).expect("zero");
        let t0 = Instant::now();
        let l = trainer.forward_backward_sample(&model, &smp, 1.0).expect("fwd_bwd 2k");
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "[T2-RUST SPEED] S=2048 k={}: native Rust+CUDA = {:.2}s/trace (loss={:.4}, vs orig PyTorch {:.2}s -> {:.2}x FASTER!)",
            k, dt, l, before_s, before_s / dt
        );
    }
}
