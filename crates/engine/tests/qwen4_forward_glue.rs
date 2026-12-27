//! Parity tests for the qwen4 FORWARD GLUE kernels (wiring helpers added for
//! the end-to-end forward pass; math per notes/qwen4/QSA_MATH.md and
//! HC_PLE_ROUTER_MATH.md). These are minimal composition kernels — each has a
//! direct CPU reference implementing the transformers op exactly.

use breadgin_engine::safetensors::{bf16_bytes_to_f32_vec, f32_slice_to_bf16_bytes, round_bf16};
use breadgin_kernels::{device_count, set_device, sync_device, DeviceBuf};

fn setup() -> Result<i32, String> {
    let n = device_count()?;
    if n < 1 {
        eprintln!("skipping: no CUDA device");
        std::process::exit(0);
    }
    set_device(0)?;
    Ok(0)
}

struct Rng {
    state: u64,
}
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.state >> 33) as f32) / (u32::MAX as f32 / 2.0) * 2.0 - 1.0
    }
    fn bf16_vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| round_bf16(self.next_f32() * scale)).collect()
    }
    fn state() -> Self {
        Rng { state: 0x9E3779B97F4A7C15 }
    }
}

fn upload_bf16(dev: i32, v: &[f32]) -> Result<DeviceBuf, String> {
    DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(v))
}

fn upload_f32(dev: i32, v: &[f32]) -> Result<DeviceBuf, String> {
    let b: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
    DeviceBuf::from_bytes(dev, &b)
}

fn download_bf16(buf: &DeviceBuf, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw)?;
    Ok(bf16_bytes_to_f32_vec(&raw))
}

fn download_f32(buf: &DeviceBuf, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| ((*x as f64) - (*y as f64)).abs())
        .fold(0.0f64, f64::max)
}

fn assert_close(name: &str, a: &[f32], b: &[f32], tol: f64) {
    let e = max_abs_err(a, b);
    assert!(e <= tol, "{name}: max abs err {e:.6} > tol {tol}");
}

fn check_rc(rc: i32) {
    assert_eq!(rc, 0, "kernel returned error {rc}");
}

/// CPU de-interleave: src [S, H*2D] -> q [S,H,D] (dims [0,D) of each 2D block),
/// gate [S,H,D] (dims [D,2D)). modeling_qwen4_moe.py:1445-1449.
fn cpu_split_qgate(src: &[f32], s: usize, h: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
    let mut q = vec![0.0f32; s * h * d];
    let mut g = vec![0.0f32; s * h * d];
    for t in 0..s {
        for hh in 0..h {
            for dd in 0..d {
                let base = t * h * 2 * d + hh * 2 * d;
                q[(t * h + hh) * d + dd] = src[base + dd];
                g[(t * h + hh) * d + dd] = src[base + d + dd];
            }
        }
    }
    (q, g)
}

#[test]
fn qsa_split_qgate_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let (s, h, d) = (7usize, 16usize, 256usize);
    let src = rng.bf16_vec(s * h * 2 * d, 0.5);
    let (q_ref, g_ref) = cpu_split_qgate(&src, s, h, d);
    let d_src = upload_bf16(dev, &src).unwrap();
    let d_q = DeviceBuf::alloc(dev, s * h * d * 2).unwrap();
    let d_g = DeviceBuf::alloc(dev, s * h * d * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qsa_split_qgate(
            d_src.as_ptr(), d_q.as_mut_ptr(), d_g.as_mut_ptr(),
            s as i32, h as i32, d as i32,
        )
    });
    sync_device().unwrap();
    assert_close("split_qgate q", &download_bf16(&d_q, s * h * d).unwrap(), &q_ref, 1e-6);
    assert_close("split_qgate gate", &download_bf16(&d_g, s * h * d).unwrap(), &g_ref, 1e-6);
}

/// CPU per-head RMSNorm, WEIGHT-multiply semantics, single bf16 rounding
/// (Qwen4MoeTextRMSNorm, modeling:75-101).
fn cpu_head_norm(x: &[f32], w: &[f32], s: usize, h: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; s * h * d];
    for t in 0..s {
        for hh in 0..h {
            let base = (t * h + hh) * d;
            let sq: f32 = x[base..base + d].iter().map(|v| v * v).sum();
            let inv = 1.0 / (sq / d as f32 + eps).sqrt();
            for dd in 0..d {
                out[base + dd] = round_bf16(x[base + dd] * inv * (1.0 + w[dd]));
            }
        }
    }
    out
}

#[test]
fn qsa_head_norm_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    for (s, h, d) in [(1usize, 16usize, 256usize), (5, 2, 256), (64, 4, 128)] {
        let x = rng.bf16_vec(s * h * d, 1.0);
        let w = rng.bf16_vec(d, 0.1);
        let r#ref = cpu_head_norm(&x, &w, s, h, d, 1e-6);
        let d_x = upload_bf16(dev, &x).unwrap();
        let d_w = upload_bf16(dev, &w).unwrap();
        let d_o = DeviceBuf::alloc(dev, s * h * d * 2).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_head_norm(
                d_x.as_ptr(), d_w.as_ptr(), d_o.as_mut_ptr(),
                s as i32, h as i32, d as i32, 1e-6,
            )
        });
        sync_device().unwrap();
        assert_close(&format!("head_norm s={s} h={h} d={d}"), &download_bf16(&d_o, s * h * d).unwrap(), &r#ref, 1e-6);
    }
}

/// CPU scatter: k/v [S, HKV, D] token-major -> head-major [HKV, max_seq, D]
/// at absolute positions past..past+S.
fn cpu_cache_append(
    k: &[f32], v: &[f32], kc: &mut [f32], vc: &mut [f32],
    past: usize, s: usize, hkv: usize, d: usize, max_seq: usize,
) {
    for t in 0..s {
        for h in 0..hkv {
            let dst = (h * max_seq + past + t) * d;
            let src = (t * hkv + h) * d;
            kc[dst..dst + d].copy_from_slice(&k[src..src + d]);
            vc[dst..dst + d].copy_from_slice(&v[src..src + d]);
        }
    }
}

#[test]
fn qsa_cache_append_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let (hkv, d, max_seq) = (2usize, 256usize, 512usize);
    for (s, past) in [(1usize, 0usize), (1, 511), (7, 100), (130, 382)] {
        let k = rng.bf16_vec(s * hkv * d, 0.5);
        let v = rng.bf16_vec(s * hkv * d, 0.5);
        let mut kc = vec![0.0f32; hkv * max_seq * d];
        let mut vc = vec![0.0f32; hkv * max_seq * d];
        // Pre-populate the cache so overwrite correctness is exercised.
        for e in kc.iter_mut() {
            *e = round_bf16(rng.next_f32() * 0.25);
        }
        vc.copy_from_slice(&kc);
        let kc_ref = kc.clone();
        let vc_ref = vc.clone();
        cpu_cache_append(&k, &v, &mut kc, &mut vc, past, s, hkv, d, max_seq);

        let d_k = upload_bf16(dev, &k).unwrap();
        let d_v = upload_bf16(dev, &v).unwrap();
        let d_kc = upload_bf16(dev, &kc_ref).unwrap();
        let d_vc = upload_bf16(dev, &vc_ref).unwrap();
        let d_past = upload_f32(dev, &[past as f32]).unwrap(); // i32 bit pattern via f32 bits? no — use i32 bytes
        drop(d_past);
        let past_bytes: Vec<u8> = (past as i32).to_le_bytes().to_vec();
        let d_past = DeviceBuf::from_bytes(dev, &past_bytes).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qsa_cache_append(
                d_k.as_ptr(), d_v.as_ptr(), d_kc.as_mut_ptr(), d_vc.as_mut_ptr(),
                d_past.as_ptr() as *const i32,
                s as i32, hkv as i32, d as i32, max_seq as i32,
            )
        });
        sync_device().unwrap();
        assert_close(&format!("cache_append k s={s} past={past}"), &download_bf16(&d_kc, hkv * max_seq * d).unwrap(), &kc, 1e-6);
        assert_close(&format!("cache_append v s={s} past={past}"), &download_bf16(&d_vc, hkv * max_seq * d).unwrap(), &vc, 1e-6);
    }
}

#[test]
fn qsa_mul_sigmoid_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let n = 4096usize;
    let out = rng.bf16_vec(n, 1.0);
    let gate = rng.bf16_vec(n, 2.0);
    let r#ref: Vec<f32> = out
        .iter()
        .zip(gate.iter())
        .map(|(&o, &g)| round_bf16(o * (1.0 / (1.0 + (-g).exp()))))
        .collect();
    let d_o = upload_bf16(dev, &out).unwrap();
    let d_g = upload_bf16(dev, &gate).unwrap();
    check_rc(unsafe { breadgin_kernels::breadgin_qsa_mul_sigmoid(d_o.as_mut_ptr(), d_g.as_ptr(), n as i64) });
    sync_device().unwrap();
    // __expf vs exact exp can flip the last bf16 ulp at rounding boundaries —
    // BF16-scale tolerance (same convention as the qhc kernel tests).
    assert_close("mul_sigmoid", &download_bf16(&d_o, n).unwrap(), &r#ref, 2e-2);
}

/// CPU shared-expert gating (modeling:739-741):
/// out = bf16(routed_f32 + sigmoid(gate[s]) * shared).
fn cpu_shared_gate(gate: &[f32], shared: &[f32], routed: &[f32], s: usize, d: usize) -> Vec<f32> {
    (0..s * d)
        .map(|i| {
            let g = 1.0 / (1.0 + (-gate[i / d]).exp());
            round_bf16(routed[i] + g * shared[i])
        })
        .collect()
}

#[test]
fn qwen4_shared_gate_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    for (s, d) in [(1usize, 2048usize), (7, 2048), (64, 2048)] {
        let gate = rng.bf16_vec(s, 1.0);
        let shared = rng.bf16_vec(s * d, 0.5);
        let routed: Vec<f32> = (0..s * d).map(|_| rng.next_f32() * 0.5).collect();
        let r#ref = cpu_shared_gate(&gate, &shared, &routed, s, d);
        let d_gate = upload_bf16(dev, &gate).unwrap();
        let d_shared = upload_bf16(dev, &shared).unwrap();
        let d_routed = upload_f32(dev, &routed).unwrap();
        let d_o = DeviceBuf::alloc(dev, s * d * 2).unwrap();
        check_rc(unsafe {
            breadgin_kernels::breadgin_qwen4_shared_gate(
                d_gate.as_ptr(), d_shared.as_ptr(), d_routed.as_f32_ptr(), d_o.as_mut_ptr(),
                s as i32, d as i32,
            )
        });
        sync_device().unwrap();
        // __expf vs exact exp: BF16-scale tolerance (see mul_sigmoid note).
        assert_close(&format!("shared_gate s={s}"), &download_bf16(&d_o, s * d).unwrap(), &r#ref, 2e-2);
    }
}
