use breadgin_engine::safetensors::{f32_slice_to_bf16_bytes, bf16_bytes_to_f32_vec, round_bf16};
use breadgin_kernels::{device_count, set_device, sync_device, CublasHandle, DeviceBuf};

const HC: usize = 4; const H: usize = 2048; const HCD: usize = HC * H; const LOW: usize = 256;

struct Rng { state: u64 }
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.state >> 33) as f32) / (u32::MAX as f32 / 2.0) * 2.0 - 1.0
    }
    fn bf16_vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| round_bf16(self.next_f32() * scale)).collect()
    }
}
fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }
fn cpu_linear(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    for i in 0..m { for j in 0..n {
        let mut acc = 0.0f32;
        for d in 0..k { acc += x[i * k + d] * w[j * k + d]; }
        y[i * n + j] = round_bf16(acc);
    }}
    y
}

fn cmp(name: &str, gpu: &[f32], r#ref: &[f32]) {
    let err = gpu.iter().zip(r#ref).map(|(a, b)| (*a - *b).abs() as f64).fold(0.0f64, f64::max);
    println!("{name}: maxerr={err:.6} gpu[0..3]={:?} ref[0..3]={:?}", &gpu[..3], &r#ref[..3]);
}

fn main() {
    let n = device_count().unwrap();
    if n < 1 { return; }
    let dev = 0; set_device(dev).unwrap();
    let cb = CublasHandle::new(dev).unwrap();
    let mut rng = Rng { state: 0x9E3779B97F4A7C15 };
    let s: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(64);
    let hyper = rng.bf16_vec(s * HCD, 0.5);
    let w_norm = rng.bf16_vec(HCD, 0.05);
    let w_down = rng.bf16_vec(LOW * HCD, 0.02);
    let w_up = rng.bf16_vec(HCD * LOW, 0.05);
    let d_hyper = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&hyper)).unwrap();
    let d_wn = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&w_norm)).unwrap();
    let d_wd = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&w_down)).unwrap();
    let d_wu = DeviceBuf::from_bytes(dev, &f32_slice_to_bf16_bytes(&w_up)).unwrap();
    let d_normed = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
    check(unsafe { breadgin_kernels::breadgin_qhc_norm(d_hyper.as_ptr(), d_wn.as_ptr(), d_normed.as_mut_ptr(), s as i32, HCD as i32, H as i32, 1e-6) });
    let d_dlin = DeviceBuf::alloc(dev, s * LOW * 2).unwrap();
    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cb.raw, d_normed.as_ptr(), d_wd.as_ptr(), d_dlin.as_mut_ptr(), s as i32, LOW as i32, HCD as i32) });
    let d_dact = DeviceBuf::alloc(dev, s * LOW * 2).unwrap();
    check(unsafe { breadgin_kernels::breadgin_qhc_silu_div(d_dlin.as_ptr(), d_dact.as_mut_ptr(), (s * LOW) as i64, HC as f32) });
    let d_up = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
    check(unsafe { breadgin_kernels::breadgin_linear_bf16(cb.raw, d_dact.as_ptr(), d_wu.as_ptr(), d_up.as_mut_ptr(), s as i32, HCD as i32, LOW as i32) });
    let d_mixw = DeviceBuf::alloc(dev, s * HCD * 2).unwrap();
    check(unsafe { breadgin_kernels::breadgin_qhc_sigmoid(d_up.as_ptr(), d_mixw.as_mut_ptr(), (s * HCD) as i64) });
    let d_mixed = DeviceBuf::alloc(dev, s * H * 2).unwrap();
    check(unsafe { breadgin_kernels::breadgin_qhc_mix_mean(d_mixw.as_ptr(), d_normed.as_ptr(), d_mixed.as_mut_ptr(), s as i32, HC as i32, H as i32) });
    sync_device().unwrap();
    let dl = |b: &DeviceBuf, n: usize| bf16_bytes_to_f32_vec(&{ let mut r = vec![0u8; n*2]; b.copy_to_host(&mut r).unwrap(); r });
    let normed = dl(&d_normed, s * HCD);
    let dlin = dl(&d_dlin, s * LOW);
    let dact = dl(&d_dact, s * LOW);
    let mixw = dl(&d_mixw, s * HCD);
    let mixed = dl(&d_mixed, s * H);
    // CPU
    let mut normed_ref = vec![0.0f32; s * HCD];
    for seg in 0..s { for g in 0..(HCD / H) {
        let base = seg * HCD + g * H;
        let sq: f32 = hyper[base..base + H].iter().map(|v| v * v).sum();
        let inv = 1.0 / (sq / H as f32 + 1e-6).sqrt();
        for i in 0..H { normed_ref[base + i] = round_bf16(hyper[base + i] * inv * (1.0 + w_norm[g * H + i])); }
    }}
    let dlin_ref = cpu_linear(&normed_ref, &w_down, s, LOW, HCD);
    let dact_ref: Vec<f32> = dlin_ref.iter().map(|v| round_bf16(silu(v / HC as f32))).collect();
    let up_ref = cpu_linear(&dact_ref, &w_up, s, HCD, LOW);
    let mixw_ref: Vec<f32> = up_ref.iter().map(|v| round_bf16(1.0 / (1.0 + (-v).exp()))).collect();
    let mut mixed_ref = vec![0.0f32; s * H];
    for t in 0..s { for d in 0..H {
        let mut acc = 0.0f32;
        for b in 0..HC { let idx = (t * HC + b) * H + d; acc += mixw_ref[idx] * normed_ref[idx]; }
        mixed_ref[t * H + d] = round_bf16(acc / HC as f32);
    }}
    cmp("normed", &normed, &normed_ref);
    cmp("dlin", &dlin, &dlin_ref);
    cmp("dact", &dact, &dact_ref);
    cmp("mixw", &mixw, &mixw_ref);
    cmp("mixed", &mixed, &mixed_ref);
}
fn check(rc: i32) { assert_eq!(rc, 0); }
