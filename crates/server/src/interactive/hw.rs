//! Hardware probe and model-to-hardware compatibility assessment for the
//! interactive BreadGin CLI launcher.

use infer_kit::sandbox::{detect_sandbox_status, SandboxMode};
use std::fs;
use std::process::Command;

/// Supported BreadGin model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelFamilyKind {
    Glm5,
    Qwen4,
    NemoChonk,
}

impl ModelFamilyKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Glm5 => "GLM-5.3-Flash",
            Self::Qwen4 => "Qwen4-35B-A3B",
            Self::NemoChonk => "NemoChonk-Nano-95B",
        }
    }

    pub fn short_tag(self) -> &'static str {
        match self {
            Self::Glm5 => "GLM-5.3",
            Self::Qwen4 => "Qwen4",
            Self::NemoChonk => "NemoChonk",
        }
    }

    pub fn default_served_name(self) -> &'static str {
        match self {
            Self::Glm5 => "glm-5.3-flash",
            Self::Qwen4 => "qwen4-35b-a3b",
            Self::NemoChonk => "nemochonk-nano-95b",
        }
    }
}

/// Information about a single detected NVIDIA GPU.
#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub name: String,
    pub vram_total_mib: u64,
    pub vram_free_mib: u64,
    pub compute_cap: String,
}

impl GpuInfo {
    pub fn total_gib(&self) -> f64 {
        self.vram_total_mib as f64 / 1024.0
    }

    pub fn free_gib(&self) -> f64 {
        self.vram_free_mib as f64 / 1024.0
    }

    /// Convert compute capability string like `"8.0"` or `"12.0"` into `"sm_80"` / `"sm_120"`.
    pub fn sm_arch(&self) -> Option<String> {
        let trimmed = self.compute_cap.trim();
        let (maj, min) = trimmed.split_once('.')?;
        let maj_n: u32 = maj.trim().parse().ok()?;
        let min_n: u32 = min.trim().parse().ok()?;
        Some(format!("sm_{}{}", maj_n, min_n))
    }
}

/// Result of comparing the binary's compiled native SASS architecture against
/// the detected GPU compute capability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchMatch {
    Matched(String),
    Mismatch { binary: String, gpu: String },
    Unknown,
}

/// Snapshot of local GPU, host memory, CPU, CUDA build arch, and sandbox state.
#[derive(Debug, Clone)]
pub struct HardwareReport {
    pub gpus: Vec<GpuInfo>,
    pub driver_version: Option<String>,
    pub compiled_cuda_arch: String,
    pub ram_total_gib: f64,
    pub ram_avail_gib: f64,
    pub cpu_threads: usize,
    pub sandbox_label: String,
}

impl HardwareReport {
    /// Probe the local machine (fast, read-only, <50 ms).
    pub fn probe() -> Self {
        let (gpus, driver_version) = probe_gpus();
        let (ram_total_gib, ram_avail_gib) = probe_host_ram_gib();
        let cpu_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let sb = detect_sandbox_status(SandboxMode::Auto);
        Self {
            gpus,
            driver_version,
            compiled_cuda_arch: breadgin_kernels::COMPILED_CUDA_ARCH.to_string(),
            ram_total_gib,
            ram_avail_gib,
            cpu_threads,
            sandbox_label: sb.label,
        }
    }

    pub fn gpu_count(&self) -> usize {
        self.gpus.len()
    }

    pub fn total_vram_gib(&self) -> f64 {
        self.gpus.iter().map(|g| g.total_gib()).sum()
    }

    pub fn free_vram_gib(&self) -> f64 {
        self.gpus.iter().map(|g| g.free_gib()).sum()
    }

    pub fn min_gpu_vram_gib(&self) -> f64 {
        self.gpus
            .iter()
            .map(|g| g.total_gib())
            .fold(f64::INFINITY, f64::min)
    }

    pub fn gpu_topology_label(&self) -> String {
        if self.gpus.is_empty() {
            return "No CUDA GPUs detected".to_string();
        }
        let first = &self.gpus[0].name;
        if self.gpus.iter().all(|g| &g.name == first) {
            format!("{}x {}", self.gpus.len(), first)
        } else {
            format!("{}x Mixed NVIDIA GPUs ({}, ...)", self.gpus.len(), first)
        }
    }

    pub fn arch_match(&self) -> ArchMatch {
        let Some(first_sm) = self.gpus.first().and_then(|g| g.sm_arch()) else {
            return ArchMatch::Unknown;
        };
        if first_sm.eq_ignore_ascii_case(&self.compiled_cuda_arch) {
            ArchMatch::Matched(first_sm)
        } else {
            ArchMatch::Mismatch {
                binary: self.compiled_cuda_arch.clone(),
                gpu: first_sm,
            }
        }
    }
}

fn probe_gpus() -> (Vec<GpuInfo>, Option<String>) {
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.free,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let mut gpus = Vec::new();
            let mut driver = None;
            for line in stdout.lines() {
                let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 5 {
                    let name = parts[1].to_string();
                    let vram_total_mib = parts[2].parse::<f64>().unwrap_or(0.0).round() as u64;
                    let vram_free_mib = parts[3].parse::<f64>().unwrap_or(0.0).round() as u64;
                    let compute_cap = parts[4].to_string();
                    if driver.is_none() && parts.len() >= 6 && !parts[5].is_empty() {
                        driver = Some(parts[5].to_string());
                    }
                    gpus.push(GpuInfo {
                        name,
                        vram_total_mib,
                        vram_free_mib,
                        compute_cap,
                    });
                }
            }
            if !gpus.is_empty() {
                return (gpus, driver);
            }
        }
    }

    // Fallback to CUDA runtime FFI when nvidia-smi is unavailable.
    let mut gpus = Vec::new();
    if let Ok(n) = breadgin_kernels::device_count() {
        for d in 0..n {
            let (free, total) = breadgin_kernels::mem_get_info(d).unwrap_or((0, 0));
            gpus.push(GpuInfo {
                name: format!("CUDA Device {}", d),
                vram_total_mib: (total / (1024 * 1024)) as u64,
                vram_free_mib: (free / (1024 * 1024)) as u64,
                compute_cap: String::new(),
            });
        }
    }
    (gpus, None)
}

fn probe_host_ram_gib() -> (f64, f64) {
    let Ok(txt) = fs::read_to_string("/proc/meminfo") else {
        return (0.0, 0.0);
    };
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        }
    }
    (
        total_kb as f64 / (1024.0 * 1024.0),
        avail_kb as f64 / (1024.0 * 1024.0),
    )
}

/// Hardware compatibility tier for a discovered model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CompatLevel {
    Optimal = 0,
    Compatible = 1,
    Warning = 2,
    Incompatible = 3,
}

impl CompatLevel {
    pub fn icon(self) -> &'static str {
        match self {
            Self::Optimal => "✓",
            Self::Compatible => "✓",
            Self::Warning => "!",
            Self::Incompatible => "✗",
        }
    }
}

/// Detailed hardware fit assessment for a single model.
#[derive(Debug, Clone)]
pub struct CompatAssessment {
    pub level: CompatLevel,
    pub headline: String,
    pub details: Vec<String>,
    pub recommended_parallel: Option<String>,
}

/// Evaluate how well a given model fits on the detected hardware.
pub fn assess_model_compat(
    hw: &HardwareReport,
    family: ModelFamilyKind,
    disk_gib: f64,
) -> CompatAssessment {
    let mut details = Vec::new();
    let n_gpu = hw.gpu_count();

    if n_gpu == 0 {
        return CompatAssessment {
            level: CompatLevel::Incompatible,
            headline: "No CUDA GPUs detected".to_string(),
            details: vec!["BreadGin requires at least 1 NVIDIA CUDA GPU.".to_string()],
            recommended_parallel: None,
        };
    }

    let mut arch_mismatch_msg: Option<String> = None;
    if let ArchMatch::Mismatch { binary, gpu } = hw.arch_match() {
        let msg = format!(
            "Binary compiled for {} native SASS, but GPU is {} (rebuild with CUDA_ARCH={})",
            binary, gpu, gpu
        );
        details.push(msg.clone());
        arch_mismatch_msg = Some(format!("SASS mismatch ({} vs {})", binary, gpu));
    }

    let tot_vram = hw.total_vram_gib();
    let min_vram = hw.min_gpu_vram_gib();

    let (mut level, mut headline, recommended_parallel) = match family {
        ModelFamilyKind::Glm5 => {
            let need_gib = disk_gib.clamp(170.0, 195.0);
            if n_gpu != 1 && n_gpu != 4 {
                details.push(format!(
                    "GLM-5.3-Flash engine supports 1-GPU or 4-GPU pipeline topologies (detected {}).",
                    n_gpu
                ));
                (
                    CompatLevel::Incompatible,
                    format!("Needs 4 GPUs (have {})", n_gpu),
                    None,
                )
            } else if tot_vram < need_gib {
                details.push(format!(
                    "Weights require ~{:.0} GiB VRAM; system has {:.1} GiB total.",
                    need_gib, tot_vram
                ));
                (
                    CompatLevel::Incompatible,
                    format!("Needs ~{:.0} GiB VRAM (have {:.0} GiB)", need_gib, tot_vram),
                    None,
                )
            } else if n_gpu == 4 && tot_vram >= 220.0 {
                let kv_headroom = (tot_vram - need_gib).max(0.0);
                details.push(format!(
                    "4-GPU pipeline ready (~{:.0} GiB VRAM headroom for KV cache + DFlash2 + ViT).",
                    kv_headroom
                ));
                (
                    CompatLevel::Optimal,
                    format!("Optimal · 4-GPU pipeline (~{:.0} GiB KV headroom)", kv_headroom),
                    None,
                )
            } else {
                let kv_headroom = (tot_vram - need_gib).max(0.0);
                details.push(format!(
                    "Fits on {} GPU(s) with ~{:.0} GiB VRAM left for KV cache.",
                    n_gpu, kv_headroom
                ));
                (
                    CompatLevel::Compatible,
                    format!("Fits · {}-GPU (~{:.0} GiB headroom)", n_gpu, kv_headroom),
                    None,
                )
            }
        }
        ModelFamilyKind::Qwen4 => {
            // Qwen4-35B-A3B loads ~22.1 GiB VRAM + 19.07 GiB pinned host RAM (PLE n-gram table).
            let need_vram = 22.5;
            if hw.ram_avail_gib > 0.0 && hw.ram_avail_gib < 21.0 {
                details.push(format!(
                    "PLE n-gram table needs ~19.1 GiB pinned host RAM (currently {:.1} GiB available).",
                    hw.ram_avail_gib
                ));
            }
            if n_gpu != 1 && n_gpu != 4 {
                details.push(format!(
                    "Qwen4 engine supports 1-GPU or 4-GPU topologies (detected {}).",
                    n_gpu
                ));
                (
                    CompatLevel::Incompatible,
                    format!("Needs 1 or 4 GPUs (have {})", n_gpu),
                    None,
                )
            } else if tot_vram < need_vram {
                details.push(format!(
                    "Requires ~{:.1} GiB VRAM for weights + KV (have {:.1} GiB).",
                    need_vram, tot_vram
                ));
                (
                    CompatLevel::Incompatible,
                    format!("Needs ~24 GiB VRAM (have {:.0} GiB)", tot_vram),
                    None,
                )
            } else if n_gpu == 1 && tot_vram >= 28.0 {
                let lvl = if hw.ram_avail_gib > 0.0 && hw.ram_avail_gib < 21.0 {
                    CompatLevel::Warning
                } else {
                    CompatLevel::Optimal
                };
                details.push("Single-GPU fast path (MTP K=2 recommended, max_seq cap 16384).".to_string());
                (
                    lvl,
                    format!("Optimal · 1-GPU (~{:.0} GiB KV headroom)", (tot_vram - 22.1).max(0.0)),
                    None,
                )
            } else {
                let lvl = if hw.ram_avail_gib > 0.0 && hw.ram_avail_gib < 21.0 {
                    CompatLevel::Warning
                } else {
                    CompatLevel::Compatible
                };
                (
                    lvl,
                    format!("Fits · {}-GPU (max 16k ctx)", n_gpu),
                    None,
                )
            }
        }
        ModelFamilyKind::NemoChonk => {
            // NemoChonk-Nano-95B MXFP4 weights ~59 GiB per replica.
            let per_replica_gib = disk_gib.clamp(55.0, 68.0);
            if n_gpu >= 4 && min_vram >= 58.0 {
                details.push(
                    "4x >=58 GiB GPUs detected: 2x PP2 runs 2 independent replicas (2x throughput + Guarded Bo2 JEPA)."
                        .to_string(),
                );
                (
                    CompatLevel::Optimal,
                    "Optimal · 2x PP2 (2 replicas)".to_string(),
                    Some("dp2-pp2".to_string()),
                )
            } else if n_gpu >= 4 && tot_vram >= per_replica_gib + 6.0 {
                details.push("4-GPU PP4 pipeline splits ~59 GiB weights across 4 GPUs.".to_string());
                (
                    CompatLevel::Compatible,
                    "Fits · PP4 pipeline".to_string(),
                    Some("pp4".to_string()),
                )
            } else if n_gpu >= 2 && min_vram * 2.0 >= per_replica_gib + 4.0 {
                details.push("2-GPU PP2 pipeline splits weights across GPUs 0-1.".to_string());
                (
                    CompatLevel::Compatible,
                    "Fits · PP2 pipeline".to_string(),
                    Some("auto".to_string()),
                )
            } else if n_gpu == 1 && tot_vram >= per_replica_gib + 4.0 {
                details.push("Single-GPU full replica (zero PCIe hops).".to_string());
                (
                    CompatLevel::Optimal,
                    "Optimal · 1-GPU (zero PCIe hops)".to_string(),
                    Some("auto".to_string()),
                )
            } else {
                details.push(format!(
                    "NemoChonk-Nano-95B requires ~{:.0} GiB VRAM across 1, 2, or 4 GPUs (have {:.1} GiB).",
                    per_replica_gib, tot_vram
                ));
                (
                    CompatLevel::Incompatible,
                    format!("Needs ~{:.0} GiB VRAM (have {:.0} GiB)", per_replica_gib, tot_vram),
                    Some("auto".to_string()),
                )
            }
        }
    };

    if let Some(mismatch) = arch_mismatch_msg {
        if level < CompatLevel::Incompatible {
            level = CompatLevel::Incompatible;
            headline = mismatch;
        }
    }

    CompatAssessment {
        level,
        headline,
        details,
        recommended_parallel,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_hw(n_gpu: usize, vram_mib: u64, cap: &str, compiled: &str, ram_avail: f64) -> HardwareReport {
        let gpus = (0..n_gpu)
            .map(|_| GpuInfo {
                name: format!("MockGPU {}", cap),
                vram_total_mib: vram_mib,
                vram_free_mib: vram_mib,
                compute_cap: cap.to_string(),
            })
            .collect();
        HardwareReport {
            gpus,
            driver_version: Some("570.00".to_string()),
            compiled_cuda_arch: compiled.to_string(),
            ram_total_gib: ram_avail.max(64.0),
            ram_avail_gib: ram_avail,
            cpu_threads: 16,
            sandbox_label: "Landlock+Seccomp".to_string(),
        }
    }

    #[test]
    fn glm5_optimal_on_4x64g_sm80() {
        let hw = mock_hw(4, 65536, "8.0", "sm_80", 128.0);
        let a = assess_model_compat(&hw, ModelFamilyKind::Glm5, 177.7);
        assert_eq!(a.level, CompatLevel::Optimal);
    }

    #[test]
    fn qwen4_optimal_on_1x32g_sm120() {
        let hw = mock_hw(1, 32768, "12.0", "sm_120", 64.0);
        let a = assess_model_compat(&hw, ModelFamilyKind::Qwen4, 43.0);
        assert_eq!(a.level, CompatLevel::Optimal);
    }

    #[test]
    fn qwen4_warns_on_low_host_ram() {
        let hw = mock_hw(1, 32768, "12.0", "sm_120", 16.0);
        let a = assess_model_compat(&hw, ModelFamilyKind::Qwen4, 43.0);
        assert_eq!(a.level, CompatLevel::Warning);
    }

    #[test]
    fn nemochonk_recommends_dp2_pp2_on_4x64g() {
        let hw = mock_hw(4, 65536, "8.0", "sm_80", 128.0);
        let a = assess_model_compat(&hw, ModelFamilyKind::NemoChonk, 59.0);
        assert_eq!(a.level, CompatLevel::Optimal);
        assert_eq!(a.recommended_parallel.as_deref(), Some("dp2-pp2"));
    }

    #[test]
    fn sass_mismatch_flags_incompatible() {
        let hw = mock_hw(1, 32768, "12.0", "sm_80", 64.0);
        let a = assess_model_compat(&hw, ModelFamilyKind::Qwen4, 43.0);
        assert_eq!(a.level, CompatLevel::Incompatible);
        assert!(a.headline.contains("SASS mismatch"));
    }
}
