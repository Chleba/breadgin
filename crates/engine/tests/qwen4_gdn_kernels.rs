//! Qwen4 Gated DeltaNet (GDN) kernel parity gates + microbench.
//!
//! CPU reference implements the transformers math EXACTLY as documented in
//! notes/qwen4/GDN_MATH.md (sequential gated delta rule, torch_recurrent_
//! gated_delta_rule style) in plain f32. The GPU chunkwise prefill (UT
//! transform, C=32, mma.sync) must match it within BF16 tolerance; the
//! recurrent decode must match closely (f32 state math).
//!
//! Layouts (see GDN_MATH.md §9): q/k [B,S,HK,128] bf16, v/out [B,S,HV,128]
//! bf16, g/beta [B,S,HV] f32, state [B,HV,128,128] f32, conv x/y [B,S,C]
//! bf16, conv state [B,C,3] bf16.

use breadgin_engine::safetensors::{bf16_bytes_to_f32_vec, f32_slice_to_bf16_bytes, round_bf16};
use breadgin_kernels::{device_count, set_device, sync_device, DeviceBuf};

const HK: usize = 16; // q/k heads
const HV: usize = 32; // v heads (GQA: v-head h reads k-head h>>1)
const D: usize = 128; // head dim (k and v)
const CONV_C: usize = HK * D * 2 + HV * D; // 8192
const CONV_K: usize = 4;

// ---------------------------------------------------------------------------
// Deterministic random helpers (fixed seed, same LCG family as gates.rs)
// ---------------------------------------------------------------------------

struct Rng {
    state: u64,
}
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.state >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0
    }
    fn bf16_vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| round_bf16(self.next_f32() * scale)).collect()
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.next_f32() * 0.5 + 0.5) * (hi - lo)
    }
    fn state() -> Self {
        Rng { state: 0x9E3779B97F4A7C15 }
    }
}

// ---------------------------------------------------------------------------
// CPU reference (transformers math, f32)
// ---------------------------------------------------------------------------

fn l2norm(v: &mut [f32]) {
    let s: f32 = v.iter().map(|x| x * x).sum();
    let inv = 1.0 / (s + 1e-6).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// One recurrent GDN step for all v-heads of one token (GDN_MATH.md §5).
/// state: [HV][D][D] f32 (rows = k-dim, cols = v-dim), mutated in place.
/// Returns out[j] for this token: [HV][D].
fn cpu_gdn_step(
    state: &mut [[[f32; D]; D]; HV],
    q_t: &[[f32; D]],
    k_t: &[[f32; D]],
    v_t: &[[f32; D]],
    g_t: &[f32; HV],
    beta_t: &[f32; HV],
) -> Vec<Vec<f32>> {
    let inv_sqrt_d = 1.0 / (D as f32).sqrt();
    let mut out = vec![vec![0.0f32; D]; HV];
    for h in 0..HV {
        let kh = h >> 1;
        let mut qn = q_t[kh];
        let mut kn = k_t[kh];
        l2norm(&mut qn);
        l2norm(&mut kn);
        for d in qn.iter_mut() {
            *d *= inv_sqrt_d;
        }
        let eg = g_t[h].exp();
        let beta = beta_t[h];
        // decay (scalar per head)
        for i in 0..D {
            for j in 0..D {
                state[h][i][j] *= eg;
            }
        }
        // kv_mem[j] = sum_i S[i,j] * kn[i]
        let mut kv_mem = [0.0f32; D];
        for i in 0..D {
            for j in 0..D {
                kv_mem[j] += state[h][i][j] * kn[i];
            }
        }
        // delta = (v - kv_mem) * beta;  S += kn (outer) delta
        for j in 0..D {
            let delta = (v_t[h][j] - kv_mem[j]) * beta;
            for i in 0..D {
                state[h][i][j] += kn[i] * delta;
            }
        }
        // out[j] = sum_i S[i,j] * qn[i]  (post-update state)
        for i in 0..D {
            for j in 0..D {
                out[h][j] += state[h][i][j] * qn[i];
            }
        }
    }
    out
}

fn cpu_gdn_recurrent(
    q: &[f32], k: &[f32], v: &[f32], g: &[f32], beta: &[f32],
    state: &mut [[[f32; D]; D]; HV], s: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; s * HV * D];
    for t in 0..s {
        let qt: Vec<[f32; D]> = (0..HK)
            .map(|h| {
                let mut a = [0.0f32; D];
                a.copy_from_slice(&q[(t * HK + h) * D..(t * HK + h + 1) * D]);
                a
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or_else(|_| panic!("hk"));
        let kt: Vec<[f32; D]> = (0..HK)
            .map(|h| {
                let mut a = [0.0f32; D];
                a.copy_from_slice(&k[(t * HK + h) * D..(t * HK + h + 1) * D]);
                a
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or_else(|_| panic!("hk"));
        let vt: Vec<[f32; D]> = (0..HV)
            .map(|h| {
                let mut a = [0.0f32; D];
                a.copy_from_slice(&v[(t * HV + h) * D..(t * HV + h + 1) * D]);
                a
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or_else(|_| panic!("hv"));
        let gt: [f32; HV] = g[t * HV..(t + 1) * HV].try_into().unwrap();
        let bt: [f32; HV] = beta[t * HV..(t + 1) * HV].try_into().unwrap();
        let o = cpu_gdn_step(state, &qt, &kt, &vt, &gt, &bt);
        for h in 0..HV {
            out[(t * HV + h) * D..(t * HV + h + 1) * D].copy_from_slice(&o[h]);
        }
    }
    out
}

/// CPU short conv k=4 + silu (GDN_MATH.md §3). state_in: [C][3] (oldest
/// first) or None for zeros. Returns (y [S*C], new_state [C][3]).
fn cpu_conv1d_silu(
    x: &[f32], w: &[f32], state_in: Option<&[[f32; 3]]>, s: usize, c: usize,
) -> (Vec<f32>, Vec<[f32; 3]>) {
    let mut y = vec![0.0f32; s * c];
    let mut new_state = vec![[0.0f32; 3]; c];
    for ci in 0..c {
        let mut win = [0.0f32; 3];
        if let Some(st) = state_in {
            win = st[ci];
        }
        for t in 0..s {
            let x0 = x[t * c + ci];
            let acc = win[0] * w[ci * CONV_K] + win[1] * w[ci * CONV_K + 1] + win[2] * w[ci * CONV_K + 2]
                + x0 * w[ci * CONV_K + 3];
            y[t * c + ci] = silu(acc);
            win[0] = win[1];
            win[1] = win[2];
            win[2] = x0;
        }
        new_state[ci] = win;
    }
    (y, new_state)
}

/// CPU gating (GDN_MATH.md §4).
fn cpu_gating(a: &[f32], b: &[f32], a_log: &[f32], dt_bias: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut g = vec![0.0f32; n * HV];
    let mut beta = vec![0.0f32; n * HV];
    for i in 0..n {
        for h in 0..HV {
            let x = a[i * HV + h] + dt_bias[h];
            let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            g[i * HV + h] = -a_log[h].exp() * sp;
            beta[i * HV + h] = 1.0 / (1.0 + (-b[i * HV + h]).exp());
        }
    }
    (g, beta)
}

/// CPU RMSNormGated(sigmoid) (GDN_MATH.md §7): bf16-round the normalized
/// value, then a single bf16 rounding of (xn * w * sigmoid(z)).
fn cpu_norm_gate(x: &[f32], z: &[f32], w: &[f32], n_heads: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_heads * D];
    for hi in 0..n_heads {
        let base = hi * D;
        let var: f32 = x[base..base + D].iter().map(|v| v * v).sum::<f32>() / D as f32;
        let inv = 1.0 / (var + 1e-6).sqrt();
        for d in 0..D {
            let xn = round_bf16(x[base + d] * inv);
            let gate = 1.0 / (1.0 + (-z[base + d]).exp());
            out[base + d] = round_bf16(f32::from(xn) * w[d] * gate);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// GPU helpers
// ---------------------------------------------------------------------------

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn upload_bf16(dev: i32, v: &[f32]) -> Result<DeviceBuf, String> {
    DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(v))
}

fn upload_f32(dev: i32, v: &[f32]) -> Result<DeviceBuf, String> {
    DeviceBuf::from_bytes(dev, &f32_bytes(v))
}

fn download_bf16(buf: &DeviceBuf, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw)?;
    Ok(bf16_bytes_to_f32_vec(&raw))
}

fn download_f32(buf: &DeviceBuf, n: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; n * 4];
    buf.copy_to_host(&mut raw)?;
    Ok(bytes_to_f32(&raw))
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| ((*x as f64) - (*y as f64)).abs())
        .fold(0.0f64, f64::max)
}

fn assert_close(name: &str, a: &[f32], b: &[f32], tol: f64) {
    let e = max_abs_err(a, b);
    assert!(
        e <= tol,
        "{name}: max abs err {e:.6} > tol {tol} (len {})",
        a.len()
    );
}

// ---------------------------------------------------------------------------
// Random GDN fixture
// ---------------------------------------------------------------------------

struct Fixture {
    q: Vec<f32>,   // [S, HK, D] bf16-valued f32
    k: Vec<f32>,
    v: Vec<f32>,   // [S, HV, D]
    g: Vec<f32>,   // [S, HV] f32 in [-0.5, 0]
    beta: Vec<f32>, // [S, HV] f32 in [0.1, 1]
}

fn make_fixture(rng: &mut Rng, s: usize) -> Fixture {
    let q = rng.bf16_vec(s * HK * D, 0.5);
    let k = rng.bf16_vec(s * HK * D, 0.5);
    let v = rng.bf16_vec(s * HV * D, 0.5);
    let g = (0..s * HV).map(|_| rng.uniform(-0.5, 0.0)).collect();
    let beta = (0..s * HV).map(|_| rng.uniform(0.1, 1.0)).collect();
    Fixture { q, k, v, g, beta }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn setup() -> Result<i32, String> {
    let n = device_count()?;
    if n < 1 {
        eprintln!("skipping: no CUDA device");
        std::process::exit(0);
    }
    let dev = 0;
    set_device(dev)?;
    Ok(dev)
}

#[test]
fn qgdn_conv1d_silu_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let w = rng.bf16_vec(CONV_C * CONV_K, 0.5);
    let d_w = upload_bf16(dev, &w).unwrap();

    for (s, with_state) in [(1usize, true), (7, true), (64, true), (130, true), (512, false), (64, false)] {
        let x = rng.bf16_vec(s * CONV_C, 0.5);
        let st_cpu: Vec<[f32; 3]> = if with_state {
            (0..CONV_C).map(|_| [rng.next_f32() * 0.5, rng.next_f32() * 0.5, rng.next_f32() * 0.5]).collect()
        } else {
            vec![[0.0; 3]; CONV_C]
        };
        let (y_ref, st_ref) = cpu_conv1d_silu(&x, &w, if with_state { Some(&st_cpu) } else { None }, s, CONV_C);

        let d_x = upload_bf16(dev, &x).unwrap();
        let d_y = DeviceBuf::alloc(dev, s * CONV_C * 2).unwrap();
        let flat_st: Vec<f32> = st_cpu.iter().flat_map(|r| r.iter().copied()).collect();
        let d_st = if with_state {
            upload_bf16(dev, &flat_st).unwrap()
        } else {
            DeviceBuf::alloc_zeroed(dev, CONV_C * 3 * 2).unwrap()
        };
        check_rc(unsafe {
            breadgin_kernels::breadgin_qgdn_conv1d_silu(
                d_x.as_ptr(), d_w.as_ptr(),
                if with_state { d_st.as_ptr() } else { std::ptr::null() },
                d_st.as_mut_ptr(), d_y.as_mut_ptr(),
                s as i32, CONV_C as i32, CONV_K as i32, 1,
            )
        });
        sync_device().unwrap();

        let y_gpu = download_bf16(&d_y, s * CONV_C).unwrap();
        assert_close(&format!("conv y S={s} state={with_state}"), &y_gpu, &y_ref, 2e-2);
        let st_gpu = download_bf16(&d_st, CONV_C * 3).unwrap();
        let st_ref_flat: Vec<f32> = st_ref.iter().flat_map(|r| r.iter().copied()).collect();
        assert_close(&format!("conv state S={s} state={with_state}"), &st_gpu, &st_ref_flat, 2e-2);
    }
}

fn check_rc(rc: i32) {
    assert_eq!(rc, 0, "kernel returned error {rc}");
}

/// CPU state arrays are ~2 MiB each; libtest threads default to 2 MiB stacks.
/// Run state-heavy test bodies on a big-stack thread.
fn run_big_stack<F: FnOnce() + Send + 'static>(f: F) {
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn qgdn_gating_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let n = 128usize;
    let a = rng.bf16_vec(n * HV, 1.0);
    let b = rng.bf16_vec(n * HV, 1.0);
    let a_log: Vec<f32> = (0..HV).map(|_| rng.uniform(-4.6, 2.77)).collect();
    let dt_bias: Vec<f32> = (0..HV).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let (g_ref, beta_ref) = cpu_gating(&a, &b, &a_log, &dt_bias, n);

    let d_a = upload_bf16(dev, &a).unwrap();
    let d_b = upload_bf16(dev, &b).unwrap();
    let d_alog = upload_f32(dev, &a_log).unwrap();
    let d_dtb = upload_f32(dev, &dt_bias).unwrap();
    let d_g = DeviceBuf::alloc(dev, n * HV * 4).unwrap();
    let d_beta = DeviceBuf::alloc(dev, n * HV * 4).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_gating(
            d_a.as_ptr(), d_b.as_ptr(), d_alog.as_f32_ptr(), d_dtb.as_f32_ptr(),
            d_g.as_f32_mut_ptr(), d_beta.as_f32_mut_ptr(), n as i32, HV as i32,
        )
    });
    sync_device().unwrap();
    let g_gpu = download_f32(&d_g, n * HV).unwrap();
    let beta_gpu = download_f32(&d_beta, n * HV).unwrap();
    assert_close("gating g", &g_gpu, &g_ref, 1e-3);
    assert_close("gating beta", &beta_gpu, &beta_ref, 1e-4);
}

#[test]
fn qgdn_prefill_parity_s512() {
    run_big_stack(|| {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let s = 512usize;
    let fx = make_fixture(&mut rng, s);
    let mut state_cpu = [[[0.0f32; D]; D]; HV];
    let out_ref = cpu_gdn_recurrent(&fx.q, &fx.k, &fx.v, &fx.g, &fx.beta, &mut state_cpu, s);

    let d_q = upload_bf16(dev, &fx.q).unwrap();
    let d_k = upload_bf16(dev, &fx.k).unwrap();
    let d_v = upload_bf16(dev, &fx.v).unwrap();
    let d_g = upload_f32(dev, &fx.g).unwrap();
    let d_beta = upload_f32(dev, &fx.beta).unwrap();
    let d_state = DeviceBuf::alloc_zeroed(dev, HV * D * D * 4).unwrap();
    let d_out = DeviceBuf::alloc(dev, s * HV * D * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_prefill(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_f32_ptr(), d_beta.as_f32_ptr(),
            d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), s as i32, 1, HK as i32, HV as i32,
        )
    });
    sync_device().unwrap();

    let out_gpu = download_bf16(&d_out, s * HV * D).unwrap();
    let err_out = max_abs_err(&out_gpu, &out_ref);
    assert!(err_out <= 2e-2, "prefill out: max abs err {err_out:.6} > 2e-2");
    let state_gpu = download_f32(&d_state, HV * D * D).unwrap();
    let state_ref: Vec<f32> = state_cpu.iter().flat_map(|h| h.iter().flat_map(|r| r.iter().copied())).collect();
    let err_state = max_abs_err(&state_gpu, &state_ref);
    assert!(err_state <= 5e-3, "prefill state: max abs err {err_state:.6} > 5e-3");
    println!("qgdn_prefill S=512: out max abs err {err_out:.6}, state max abs err {err_state:.6}");
    });
}

#[test]
fn qgdn_prefill_parity_batch4() {
    run_big_stack(|| {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let s = 96usize;
    let b = 4usize;
    let mut refs = Vec::new();
    let mut fixtures = Vec::new();
    for _ in 0..b {
        let fx = make_fixture(&mut rng, s);
        let mut st = [[[0.0f32; D]; D]; HV];
        refs.push(cpu_gdn_recurrent(&fx.q, &fx.k, &fx.v, &fx.g, &fx.beta, &mut st, s));
        fixtures.push(fx);
    }
    // Concatenate along batch: [B, S, ...]
    let cat = |per_b: &Vec<Vec<f32>>| per_b.iter().flat_map(|v| v.iter().copied()).collect::<Vec<f32>>();
    let q: Vec<f32> = cat(&fixtures.iter().map(|f| f.q.clone()).collect());
    let k: Vec<f32> = cat(&fixtures.iter().map(|f| f.k.clone()).collect());
    let v: Vec<f32> = cat(&fixtures.iter().map(|f| f.v.clone()).collect());
    let g: Vec<f32> = cat(&fixtures.iter().map(|f| f.g.clone()).collect());
    let beta: Vec<f32> = cat(&fixtures.iter().map(|f| f.beta.clone()).collect());
    let out_ref: Vec<f32> = cat(&refs);

    let d_q = upload_bf16(dev, &q).unwrap();
    let d_k = upload_bf16(dev, &k).unwrap();
    let d_v = upload_bf16(dev, &v).unwrap();
    let d_g = upload_f32(dev, &g).unwrap();
    let d_beta = upload_f32(dev, &beta).unwrap();
    let d_state = DeviceBuf::alloc_zeroed(dev, b * HV * D * D * 4).unwrap();
    let d_out = DeviceBuf::alloc(dev, b * s * HV * D * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_prefill(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_f32_ptr(), d_beta.as_f32_ptr(),
            d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), s as i32, b as i32, HK as i32, HV as i32,
        )
    });
    sync_device().unwrap();
    let out_gpu = download_bf16(&d_out, b * s * HV * D).unwrap();
    let err = max_abs_err(&out_gpu, &out_ref);
    assert!(err <= 2e-2, "prefill B=4 out: max abs err {err:.6} > 2e-2");
    let state_gpu = download_f32(&d_state, b * HV * D * D).unwrap();
    for bi in 0..b {
        let mut st = [[[0.0f32; D]; D]; HV];
        cpu_gdn_recurrent(&fixtures[bi].q, &fixtures[bi].k, &fixtures[bi].v, &fixtures[bi].g, &fixtures[bi].beta, &mut st, s);
        let flat: Vec<f32> = st.iter().flat_map(|h| h.iter().flat_map(|r| r.iter().copied())).collect();
        let off = bi * HV * D * D;
        let e = max_abs_err(&state_gpu[off..off + HV * D * D], &flat);
        assert!(e <= 5e-3, "prefill B=4 state[{bi}]: max abs err {e:.6} > 5e-3");
    }
    });
}

#[test]
fn qgdn_decode_only_parity() {
    run_big_stack(|| {
    let dev = setup().unwrap();
    for b in [1usize, 4usize] {
        let mut rng = Rng::state();
        let steps = 8usize;
        let mut fixtures = Vec::new();
        let mut states = Vec::new();
        let mut outs = Vec::new();
        for _ in 0..b {
            let fx = make_fixture(&mut rng, steps);
            let mut st = [[[0.0f32; D]; D]; HV];
            outs.push(cpu_gdn_recurrent(&fx.q, &fx.k, &fx.v, &fx.g, &fx.beta, &mut st, steps));
            states.push(st);
            fixtures.push(fx);
        }
        let cat = |per_b: &Vec<Vec<f32>>| per_b.iter().flat_map(|v| v.iter().copied()).collect::<Vec<f32>>();
        let q: Vec<f32> = cat(&fixtures.iter().map(|f| f.q.clone()).collect());
        let k: Vec<f32> = cat(&fixtures.iter().map(|f| f.k.clone()).collect());
        let v: Vec<f32> = cat(&fixtures.iter().map(|f| f.v.clone()).collect());
        let g: Vec<f32> = cat(&fixtures.iter().map(|f| f.g.clone()).collect());
        let beta: Vec<f32> = cat(&fixtures.iter().map(|f| f.beta.clone()).collect());

        let d_q = upload_bf16(dev, &q).unwrap();
        let d_k = upload_bf16(dev, &k).unwrap();
        let d_v = upload_bf16(dev, &v).unwrap();
        let d_g = upload_f32(dev, &g).unwrap();
        let d_beta = upload_f32(dev, &beta).unwrap();
        let d_state = DeviceBuf::alloc_zeroed(dev, b * HV * D * D * 4).unwrap();
        let d_out = DeviceBuf::alloc(dev, b * HV * D * 2).unwrap();

        // Step-by-step: one token per launch (decode pattern); per-batch
        // token slices are concatenated [B, per_tok].
        for t in 0..steps {
            let q_t = concat_batch_token(&q, b, t, HK * D);
            let k_t = concat_batch_token(&k, b, t, HK * D);
            let v_t = concat_batch_token(&v, b, t, HV * D);
            let g_t = concat_batch_token(&g, b, t, HV);
            let beta_t = concat_batch_token(&beta, b, t, HV);
            let dq_t = upload_bf16(dev, &q_t).unwrap();
            let dk_t = upload_bf16(dev, &k_t).unwrap();
            let dv_t = upload_bf16(dev, &v_t).unwrap();
            let dg_t = upload_f32(dev, &g_t).unwrap();
            let dbeta_t = upload_f32(dev, &beta_t).unwrap();
            check_rc(unsafe {
                breadgin_kernels::breadgin_qgdn_recurrent(
                    dq_t.as_ptr(), dk_t.as_ptr(), dv_t.as_ptr(),
                    dg_t.as_f32_ptr(), dbeta_t.as_f32_ptr(),
                    d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), 1, b as i32, HK as i32, HV as i32,
                )
            });
        }
        sync_device().unwrap();
        let out_gpu = download_bf16(&d_out, b * HV * D).unwrap();
        let out_ref_last: Vec<f32> = outs.iter().flat_map(|o| o[steps * HV * D - HV * D..].to_vec()).collect();
        let err = max_abs_err(&out_gpu, &out_ref_last);
        assert!(err <= 2e-2, "decode B={b} out: max abs err {err:.6} > 2e-2");
        let state_gpu = download_f32(&d_state, b * HV * D * D).unwrap();
        for bi in 0..b {
            let flat: Vec<f32> = states[bi].iter().flat_map(|h| h.iter().flat_map(|r| r.iter().copied())).collect();
            let off = bi * HV * D * D;
            let e = max_abs_err(&state_gpu[off..off + HV * D * D], &flat);
            assert!(e <= 5e-3, "decode B={b} state[{bi}]: max abs err {e:.6} > 5e-3");
        }
    }
    });
}

fn concat_batch_token(all: &[f32], b: usize, t: usize, per_tok: usize) -> Vec<f32> {
    let s_len = all.len() / (b * per_tok);
    let mut out = Vec::with_capacity(b * per_tok);
    for bi in 0..b {
        let base = bi * s_len * per_tok + t * per_tok;
        out.extend_from_slice(&all[base..base + per_tok]);
    }
    out
}

#[test]
fn qgdn_prefill_decode_continuity() {
    run_big_stack(|| {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let s_pre = 100usize; // not a multiple of 32 -> exercises the tail path
    let s_dec = 5usize;
    let fx_pre = make_fixture(&mut rng, s_pre);
    let fx_dec = make_fixture(&mut rng, s_dec);

    // CPU: sequential over prefill+decode
    let mut state_cpu = [[[0.0f32; D]; D]; HV];
    let _out_pre = cpu_gdn_recurrent(&fx_pre.q, &fx_pre.k, &fx_pre.v, &fx_pre.g, &fx_pre.beta, &mut state_cpu, s_pre);
    let out_dec_ref = cpu_gdn_recurrent(&fx_dec.q, &fx_dec.k, &fx_dec.v, &fx_dec.g, &fx_dec.beta, &mut state_cpu, s_dec);

    // GPU: chunkwise prefill then per-token decode
    let d_q = upload_bf16(dev, &fx_pre.q).unwrap();
    let d_k = upload_bf16(dev, &fx_pre.k).unwrap();
    let d_v = upload_bf16(dev, &fx_pre.v).unwrap();
    let d_g = upload_f32(dev, &fx_pre.g).unwrap();
    let d_beta = upload_f32(dev, &fx_pre.beta).unwrap();
    let d_state = DeviceBuf::alloc_zeroed(dev, HV * D * D * 4).unwrap();
    let d_out = DeviceBuf::alloc(dev, s_pre * HV * D * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_prefill(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_f32_ptr(), d_beta.as_f32_ptr(),
            d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), s_pre as i32, 1, HK as i32, HV as i32,
        )
    });
    let dq = upload_bf16(dev, &fx_dec.q).unwrap();
    let dk = upload_bf16(dev, &fx_dec.k).unwrap();
    let dv = upload_bf16(dev, &fx_dec.v).unwrap();
    let dg = upload_f32(dev, &fx_dec.g).unwrap();
    let dbeta = upload_f32(dev, &fx_dec.beta).unwrap();
    let d_out_dec = DeviceBuf::alloc(dev, s_dec * HV * D * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_recurrent(
            dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_f32_ptr(), dbeta.as_f32_ptr(),
            d_state.as_f32_mut_ptr(), d_out_dec.as_mut_ptr(), s_dec as i32, 1, HK as i32, HV as i32,
        )
    });
    sync_device().unwrap();

    let out_gpu = download_bf16(&d_out_dec, s_dec * HV * D).unwrap();
    let err = max_abs_err(&out_gpu, &out_dec_ref);
    assert!(err <= 2e-2, "continuity out: max abs err {err:.6} > 2e-2");
    let state_gpu = download_f32(&d_state, HV * D * D).unwrap();
    let state_ref: Vec<f32> = state_cpu.iter().flat_map(|h| h.iter().flat_map(|r| r.iter().copied())).collect();
    let err_s = max_abs_err(&state_gpu, &state_ref);
    assert!(err_s <= 5e-3, "continuity state: max abs err {err_s:.6} > 5e-3");
    println!("qgdn continuity prefill {s_pre} + decode {s_dec}: out err {err:.6}, state err {err_s:.6}");
    });
}

#[test]
fn qgdn_state_rollback() {
    run_big_stack(|| {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let s_a = 6usize;
    let s_b = 5usize;
    let fx_a = make_fixture(&mut rng, s_a);
    let fx_b = make_fixture(&mut rng, s_b);

    // CPU reference: run A, snapshot, run B; and separately A then B' from snapshot
    let mut state_cpu = [[[0.0f32; D]; D]; HV];
    let _ = cpu_gdn_recurrent(&fx_a.q, &fx_a.k, &fx_a.v, &fx_a.g, &fx_a.beta, &mut state_cpu, s_a);
    let snapshot: Vec<f32> = state_cpu.iter().flat_map(|h| h.iter().flat_map(|r| r.iter().copied())).collect();
    let out_b1 = cpu_gdn_recurrent(&fx_b.q, &fx_b.k, &fx_b.v, &fx_b.g, &fx_b.beta, &mut state_cpu, s_b);
    // rollback: restore snapshot, run different tokens
    let mut state_cpu2 = [[[0.0f32; D]; D]; HV];
    for (h, hs) in state_cpu2.iter_mut().enumerate() {
        for (i, row) in hs.iter_mut().enumerate() {
            row.copy_from_slice(&snapshot[(h * D + i) * D..(h * D + i + 1) * D]);
        }
    }
    let fx_c = make_fixture(&mut rng, s_b);
    let out_b2 = cpu_gdn_recurrent(&fx_c.q, &fx_c.k, &fx_c.v, &fx_c.g, &fx_c.beta, &mut state_cpu2, s_b);
    assert!(max_abs_err(&out_b1, &out_b2) > 0.0); // different inputs -> different outputs

    // GPU: run A, snapshot (d2d), run B, restore, run C
    let d_qa = upload_bf16(dev, &fx_a.q).unwrap();
    let d_ka = upload_bf16(dev, &fx_a.k).unwrap();
    let d_va = upload_bf16(dev, &fx_a.v).unwrap();
    let d_ga = upload_f32(dev, &fx_a.g).unwrap();
    let d_betaa = upload_f32(dev, &fx_a.beta).unwrap();
    let d_state = DeviceBuf::alloc_zeroed(dev, HV * D * D * 4).unwrap();
    let d_out = DeviceBuf::alloc(dev, std::cmp::max(s_a, s_b) * HV * D * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_recurrent(
            d_qa.as_ptr(), d_ka.as_ptr(), d_va.as_ptr(), d_ga.as_f32_ptr(), d_betaa.as_f32_ptr(),
            d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), s_a as i32, 1, HK as i32, HV as i32,
        )
    });
    let snapshot_gpu = DeviceBuf::alloc(dev, HV * D * D * 4).unwrap();
    breadgin_kernels::copy_between_devices(&snapshot_gpu, &d_state, HV * D * D * 4).unwrap();

    let d_qb = upload_bf16(dev, &fx_b.q).unwrap();
    let d_kb = upload_bf16(dev, &fx_b.k).unwrap();
    let d_vb = upload_bf16(dev, &fx_b.v).unwrap();
    let d_gb = upload_f32(dev, &fx_b.g).unwrap();
    let d_betab = upload_f32(dev, &fx_b.beta).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_recurrent(
            d_qb.as_ptr(), d_kb.as_ptr(), d_vb.as_ptr(), d_gb.as_f32_ptr(), d_betab.as_f32_ptr(),
            d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), s_b as i32, 1, HK as i32, HV as i32,
        )
    });
    // rollback
    breadgin_kernels::copy_between_devices(&d_state, &snapshot_gpu, HV * D * D * 4).unwrap();
    let d_qc = upload_bf16(dev, &fx_c.q).unwrap();
    let d_kc = upload_bf16(dev, &fx_c.k).unwrap();
    let d_vc = upload_bf16(dev, &fx_c.v).unwrap();
    let d_gc = upload_f32(dev, &fx_c.g).unwrap();
    let d_betac = upload_f32(dev, &fx_c.beta).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_recurrent(
            d_qc.as_ptr(), d_kc.as_ptr(), d_vc.as_ptr(), d_gc.as_f32_ptr(), d_betac.as_f32_ptr(),
            d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), s_b as i32, 1, HK as i32, HV as i32,
        )
    });
    sync_device().unwrap();
    let out_gpu = download_bf16(&d_out, s_b * HV * D).unwrap();
    let err = max_abs_err(&out_gpu, &out_b2);
    assert!(err <= 2e-2, "rollback out: max abs err {err:.6} > 2e-2");
    let state_gpu = download_f32(&d_state, HV * D * D).unwrap();
    let state_ref: Vec<f32> = state_cpu2.iter().flat_map(|h| h.iter().flat_map(|r| r.iter().copied())).collect();
    let err_s = max_abs_err(&state_gpu, &state_ref);
    assert!(err_s <= 5e-3, "rollback state: max abs err {err_s:.6} > 5e-3");
    });
}

#[test]
fn qgdn_spec_kernel_rollback() {
    run_big_stack(|| {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let s_prev = 3usize;
    let s_cand = 4usize;
    let fx_prev = make_fixture(&mut rng, s_prev);
    let fx_cand = make_fixture(&mut rng, s_cand);

    // CPU: state after prev tokens
    let mut state_cpu = [[[0.0f32; D]; D]; HV];
    let _ = cpu_gdn_recurrent(&fx_prev.q, &fx_prev.k, &fx_prev.v, &fx_prev.g, &fx_prev.beta, &mut state_cpu, s_prev);
    let state_after_prev: Vec<f32> = state_cpu.iter().flat_map(|h| h.iter().flat_map(|r| r.iter().copied())).collect();
    // candidate outputs from that state
    let cand_out_ref = cpu_gdn_recurrent(&fx_cand.q, &fx_cand.k, &fx_cand.v, &fx_cand.g, &fx_cand.beta, &mut state_cpu, s_cand);

    // GPU spec: replay prev (commits), run candidates (does NOT commit)
    let d_pq = upload_bf16(dev, &fx_prev.q).unwrap();
    let d_pk = upload_bf16(dev, &fx_prev.k).unwrap();
    let d_pv = upload_bf16(dev, &fx_prev.v).unwrap();
    let d_pg = upload_f32(dev, &fx_prev.g).unwrap();
    let d_pbeta = upload_f32(dev, &fx_prev.beta).unwrap();
    let d_q = upload_bf16(dev, &fx_cand.q).unwrap();
    let d_k = upload_bf16(dev, &fx_cand.k).unwrap();
    let d_v = upload_bf16(dev, &fx_cand.v).unwrap();
    let d_g = upload_f32(dev, &fx_cand.g).unwrap();
    let d_beta = upload_f32(dev, &fx_cand.beta).unwrap();
    let d_state = DeviceBuf::alloc_zeroed(dev, HV * D * D * 4).unwrap();
    let d_out = DeviceBuf::alloc(dev, s_cand * HV * D * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_recurrent_spec(
            d_pq.as_ptr(), d_pk.as_ptr(), d_pv.as_ptr(), d_pg.as_f32_ptr(), d_pbeta.as_f32_ptr(), s_prev as i32,
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_f32_ptr(), d_beta.as_f32_ptr(), s_cand as i32,
            d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), 1, HK as i32, HV as i32,
        )
    });
    sync_device().unwrap();

    // 1. state == state after prev tokens (candidates NOT committed)
    let state_gpu = download_f32(&d_state, HV * D * D).unwrap();
    let err_s = max_abs_err(&state_gpu, &state_after_prev);
    assert!(err_s <= 5e-3, "spec state-after-prev: max abs err {err_s:.6} > 5e-3");
    // 2. candidate outputs match CPU
    let out_gpu = download_bf16(&d_out, s_cand * HV * D).unwrap();
    let err_o = max_abs_err(&out_gpu, &cand_out_ref);
    assert!(err_o <= 2e-2, "spec candidate out: max abs err {err_o:.6} > 2e-2");
    // 3. committing the candidates afterwards reaches the full sequential state
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_recurrent(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_f32_ptr(), d_beta.as_f32_ptr(),
            d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), s_cand as i32, 1, HK as i32, HV as i32,
        )
    });
    sync_device().unwrap();
    let state_gpu2 = download_f32(&d_state, HV * D * D).unwrap();
    let err_f = max_abs_err(&state_gpu2, &state_cpu.iter().flat_map(|h| h.iter().flat_map(|r| r.iter().copied())).collect::<Vec<f32>>());
    assert!(err_f <= 5e-3, "spec commit-then-step state: max abs err {err_f:.6} > 5e-3");
    });
}

#[test]
fn qgdn_norm_gate_parity() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let n = 64usize; // tokens
    let heads = n * HV;
    let x = rng.bf16_vec(heads * D, 1.0);
    let z = rng.bf16_vec(heads * D, 1.0);
    let w = (0..D).map(|_| round_bf16(1.0 + rng.next_f32() * 0.1)).collect::<Vec<f32>>();
    let out_ref = cpu_norm_gate(&x, &z, &w, heads);

    let d_x = upload_bf16(dev, &x).unwrap();
    let d_z = upload_bf16(dev, &z).unwrap();
    let d_w = upload_bf16(dev, &w).unwrap();
    let d_out = DeviceBuf::alloc(dev, heads * D * 2).unwrap();
    check_rc(unsafe {
        breadgin_kernels::breadgin_qgdn_norm_gate(
            d_x.as_ptr(), d_z.as_ptr(), d_w.as_ptr(), d_out.as_mut_ptr(),
            n as i32, HV as i32, D as i32,
        )
    });
    sync_device().unwrap();
    let out_gpu = download_bf16(&d_out, heads * D).unwrap();
    let err = max_abs_err(&out_gpu, &out_ref);
    assert!(err <= 2e-2, "norm_gate: max abs err {err:.6} > 2e-2");
}

#[test]
fn qgdn_microbench() {
    let dev = setup().unwrap();
    let mut rng = Rng::state();
    let fx = make_fixture(&mut rng, 1);
    let d_q = upload_bf16(dev, &fx.q).unwrap();
    let d_k = upload_bf16(dev, &fx.k).unwrap();
    let d_v = upload_bf16(dev, &fx.v).unwrap();
    let d_g = upload_f32(dev, &fx.g).unwrap();
    let d_beta = upload_f32(dev, &fx.beta).unwrap();

    for b in [1usize, 4usize] {
        let d_state = DeviceBuf::alloc_zeroed(dev, b * HV * D * D * 4).unwrap();
        let d_out = DeviceBuf::alloc(dev, b * HV * D * 2).unwrap();
        // warmup
        for _ in 0..10 {
            check_rc(unsafe {
                breadgin_kernels::breadgin_qgdn_recurrent(
                    d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_f32_ptr(), d_beta.as_f32_ptr(),
                    d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), 1, b as i32, HK as i32, HV as i32,
                )
            });
        }
        sync_device().unwrap();
        let iters = 500usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            check_rc(unsafe {
                breadgin_kernels::breadgin_qgdn_recurrent(
                    d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_f32_ptr(), d_beta.as_f32_ptr(),
                    d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), 1, b as i32, HK as i32, HV as i32,
                )
            });
        }
        sync_device().unwrap();
        let dt = t0.elapsed().as_secs_f64();
        println!("qgdn decode B={b}: {:.1} tok/s ({:.3} ms/step)", (iters * b) as f64 / dt, dt * 1000.0 / iters as f64);
    }

    // Prefill 512 tokens
    let s = 512usize;
    let fx = make_fixture(&mut rng, s);
    let d_q = upload_bf16(dev, &fx.q).unwrap();
    let d_k = upload_bf16(dev, &fx.k).unwrap();
    let d_v = upload_bf16(dev, &fx.v).unwrap();
    let d_g = upload_f32(dev, &fx.g).unwrap();
    let d_beta = upload_f32(dev, &fx.beta).unwrap();
    let d_state = DeviceBuf::alloc_zeroed(dev, HV * D * D * 4).unwrap();
    let d_out = DeviceBuf::alloc(dev, s * HV * D * 2).unwrap();
    for _ in 0..5 {
        check_rc(unsafe {
            breadgin_kernels::breadgin_qgdn_prefill(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_f32_ptr(), d_beta.as_f32_ptr(),
                d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), s as i32, 1, HK as i32, HV as i32,
            )
        });
    }
    sync_device().unwrap();
    let iters = 50usize;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        check_rc(unsafe {
            breadgin_kernels::breadgin_qgdn_prefill(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_f32_ptr(), d_beta.as_f32_ptr(),
                d_state.as_f32_mut_ptr(), d_out.as_mut_ptr(), s as i32, 1, HK as i32, HV as i32,
            )
        });
    }
    sync_device().unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!("qgdn prefill S={s}: {:.1} tok/s ({:.3} ms/chunk)", (iters * s) as f64 / dt, dt * 1000.0 / iters as f64);
}
