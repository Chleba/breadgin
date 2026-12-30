//! Interactive BreadGin CLI launcher:
//! 1. Probes local NVIDIA GPU hardware, VRAM, host RAM, native SASS arch & sandbox
//! 2. Scans disk for compatible models (GLM-5.3-Flash, Qwen4-35B-A3B, NemoChonk-Nano-95B)
//!    plus companion add-ons (DFlash2 drafters, PEFT LoRA adapters, Latent JEPA heads)
//! 3. Guides the user through Model -> Mode -> Interactive Options -> Launch (or Print Command).

pub mod hw;
pub mod scanner;
pub mod tui;

use crate::Cmd;
use hw::{ArchMatch, CompatLevel, HardwareReport, ModelFamilyKind};
use scanner::{
    inspect_model_dir, scan_disk, shorten_path, DiscoveredJepa, DiscoveredLora, DiscoveredModel,
    ScanResult,
};
use std::path::PathBuf;
use tui::{draw_frame, prompt_inline_text, read_key, terminal_size, truncate_chars, Key, Palette, TermGuard};

/// High-level action selected by the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    Serve,
    Generate,
    Bench,
    VerifyGates,
}

impl RunMode {
    pub fn available_for(family: ModelFamilyKind) -> &'static [RunMode] {
        match family {
            ModelFamilyKind::Glm5 => &[
                RunMode::Serve,
                RunMode::Generate,
                RunMode::Bench,
                RunMode::VerifyGates,
            ],
            ModelFamilyKind::Qwen4 => &[RunMode::Serve, RunMode::Generate, RunMode::Bench],
            ModelFamilyKind::NemoChonk => &[RunMode::Serve, RunMode::Generate],
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Serve => "Serve (OpenAI API + Dashboard)",
            Self::Generate => "Generate (Single CLI Prompt)",
            Self::Bench => "Bench (Matched Throughput & Parity)",
            Self::VerifyGates => "Verify Gates (CPU vs CUDA Kernels)",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Serve => "Start HTTP/SSE server (/v1/chat/completions) with live /dashboard telemetry",
            Self::Generate => "Run one-shot generation directly in the terminal",
            Self::Bench => "Benchmark spec-off vs drafter parity & tok/s (prose, code, JSON)",
            Self::VerifyGates => "Verify Stage 2 CPU reference vs Stage 3 native CUDA kernel gates",
        }
    }
}

/// Selected speculative decoding strategy in the interactive form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrafterChoice {
    None,
    Mtp { k: usize },
    Dflash2 { path: PathBuf, name: String },
    NemoMtpOn,
}

impl DrafterChoice {
    pub fn label(&self) -> String {
        match self {
            Self::None => "Disabled (none)".to_string(),
            Self::Mtp { k } => format!("Native MTP (K={})", k),
            Self::Dflash2 { name, .. } => format!("DFlash2 ({})", name),
            Self::NemoMtpOn => "Native MTP (enabled)".to_string(),
        }
    }
}

/// Full editable launch configuration produced by the wizard.
#[derive(Debug, Clone)]
pub struct LaunchConfig {
    pub model: DiscoveredModel,
    pub mode: RunMode,
    // Speculation & vision
    pub drafter_choices: Vec<DrafterChoice>,
    pub drafter_idx: usize,
    pub enable_vision: bool,
    // Serve options
    pub host: String,
    pub port: u16,
    pub served_model_name: String,
    pub max_seq_len: usize,
    pub gpu_memory_utilization: f64,
    pub max_num_seqs: usize,
    pub max_chunk_tokens: usize,
    pub profiler: String,
    pub sandbox: String,
    // NemoChonk-specific options
    pub parallel: String,
    pub lora_dir: Option<PathBuf>,
    pub jepa_dir: Option<PathBuf>,
    pub jepa_mode: String,
    pub jepa_online_log: bool,
    // Generate options
    pub prompt: String,
    pub chat: bool,
    pub thinking: bool,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub image_path: String,
    // Bench / VerifyGates options
    pub decode_tokens: usize,
    pub device: i32,
    pub report_out: String,
}

impl LaunchConfig {
    pub fn new(
        model: DiscoveredModel,
        mode: RunMode,
        hw: &HardwareReport,
        scan: &ScanResult,
    ) -> Self {
        let mut drafter_choices = Vec::new();
        match model.family {
            ModelFamilyKind::Glm5 => {
                for df in scan.dflash2_for(ModelFamilyKind::Glm5) {
                    drafter_choices.push(DrafterChoice::Dflash2 {
                        path: df.path.clone(),
                        name: df.name.clone(),
                    });
                }
                drafter_choices.push(DrafterChoice::None);
            }
            ModelFamilyKind::Qwen4 => {
                if model.has_native_mtp {
                    drafter_choices.push(DrafterChoice::Mtp { k: 2 });
                    drafter_choices.push(DrafterChoice::Mtp { k: 1 });
                    drafter_choices.push(DrafterChoice::Mtp { k: 3 });
                }
                for df in scan.dflash2_for(ModelFamilyKind::Qwen4) {
                    drafter_choices.push(DrafterChoice::Dflash2 {
                        path: df.path.clone(),
                        name: df.name.clone(),
                    });
                }
                drafter_choices.push(DrafterChoice::None);
            }
            ModelFamilyKind::NemoChonk => {
                if model.has_native_mtp {
                    drafter_choices.push(DrafterChoice::NemoMtpOn);
                }
                drafter_choices.push(DrafterChoice::None);
            }
        }

        let default_slots = match model.family {
            ModelFamilyKind::Qwen4 => 2,
            ModelFamilyKind::Glm5 => 4,
            ModelFamilyKind::NemoChonk => {
                if hw.gpu_count() >= 4 && hw.min_gpu_vram_gib() >= 58.0 {
                    4
                } else {
                    2
                }
            }
        };

        let parallel = model
            .compat
            .recommended_parallel
            .clone()
            .unwrap_or_else(|| "auto".to_string());

        let report_out = match mode {
            RunMode::VerifyGates => "./evidence/kernel-gates.json".to_string(),
            _ => "./evidence/bench-report.json".to_string(),
        };

        let default_max_seq = match mode {
            RunMode::Serve => 0, // auto-size KV cache to fill VRAM
            _ => 4096,
        };

        Self {
            enable_vision: model.has_vision,
            model,
            mode,
            drafter_choices,
            drafter_idx: 0,
            host: "0.0.0.0".to_string(),
            port: 8000,
            served_model_name: String::new(),
            max_seq_len: default_max_seq,
            gpu_memory_utilization: 0.90,
            max_num_seqs: default_slots,
            max_chunk_tokens: 2048,
            profiler: "off".to_string(),
            sandbox: "auto".to_string(),
            parallel,
            lora_dir: None,
            jepa_dir: None,
            jepa_mode: "auto".to_string(),
            jepa_online_log: false,
            prompt: "Explain how GPU tensor cores accelerate quantized MoE inference in 3 concise bullets.".to_string(),
            chat: true,
            thinking: false,
            max_tokens: 512,
            temperature: 0.0,
            top_p: 0.95,
            image_path: String::new(),
            decode_tokens: 128,
            device: 0,
            report_out,
        }
    }

    pub fn active_drafter(&self) -> &DrafterChoice {
        self.drafter_choices
            .get(self.drafter_idx)
            .unwrap_or(&DrafterChoice::None)
    }

    fn drafter_cli_parts(&self) -> (PathBuf, bool, String, usize) {
        match self.active_drafter() {
            DrafterChoice::None => (
                PathBuf::from("./models/GLM-5.3-Flash-DFlash2"),
                true,
                "none".to_string(),
                2,
            ),
            DrafterChoice::Mtp { k } => (
                PathBuf::from("./models/GLM-5.3-Flash-DFlash2"),
                true,
                "mtp".to_string(),
                *k,
            ),
            DrafterChoice::Dflash2 { path, .. } => (path.clone(), false, "dflash2".to_string(), 2),
            DrafterChoice::NemoMtpOn => (
                PathBuf::from("./models/GLM-5.3-Flash-DFlash2"),
                false,
                "dflash2".to_string(),
                2,
            ),
        }
    }

    /// Convert interactive choices directly into the typed `Cmd` executed by `run_cli`.
    pub fn to_cmd(&self) -> Cmd {
        let (dflash2_dir, no_dflash2, drafter, mtp_k) = self.drafter_cli_parts();
        let no_vision = !self.enable_vision;

        match self.mode {
            RunMode::Serve => Cmd::Serve {
                model_dir: self.model.path.clone(),
                lora_dir: self.lora_dir.clone(),
                dflash2_dir,
                no_dflash2,
                drafter,
                mtp_k,
                no_vision,
                host: self.host.clone(),
                port: self.port,
                served_model_name: self.served_model_name.clone(),
                max_seq_len: self.max_seq_len,
                gpu_memory_utilization: self.gpu_memory_utilization,
                max_num_seqs: self.max_num_seqs,
                max_chunk_tokens: self.max_chunk_tokens,
                profiler: self.profiler.clone(),
                sandbox: self.sandbox.clone(),
                parallel: self.parallel.clone(),
                ple_placement: "auto".to_string(),
                jepa_dir: self.jepa_dir.clone(),
                jepa_mode: self.jepa_mode.clone(),
                jepa_replay_path: None,
                jepa_online_log: self.jepa_online_log,
                jepa_anchor: None,
                dory2_loops: 2,
                dory2_kv_mode: "per_loop".to_string(),
            },
            RunMode::Generate => {
                let images = if self.image_path.trim().is_empty() {
                    Vec::new()
                } else {
                    vec![self.image_path.trim().to_string()]
                };
                Cmd::Generate {
                    model_dir: self.model.path.clone(),
                    lora_dir: self.lora_dir.clone(),
                    dflash2_dir,
                    no_dflash2,
                    drafter,
                    mtp_k,
                    no_vision,
                    images,
                    prompt: self.prompt.clone(),
                    chat: self.chat,
                    thinking: self.thinking,
                    max_tokens: self.max_tokens,
                    temperature: self.temperature,
                    top_p: self.top_p,
                    max_seq_len: self.max_seq_len.max(512),
                    dory2_loops: 2,
                    dory2_kv_mode: "per_loop".to_string(),
                    profiler: self.profiler.clone(),
                    report_html: None,
                    report_jsonl: None,
                }
            }
            RunMode::Bench => Cmd::Bench {
                model_dir: self.model.path.clone(),
                dflash2_dir,
                no_dflash2,
                decode_tokens: self.decode_tokens,
                max_seq_len: self.max_seq_len.max(512),
                dory2_loops: 2,
                dory2_kv_mode: "per_loop".to_string(),
                out: PathBuf::from(&self.report_out),
                html_out: PathBuf::from("./evidence/profiler-dashboard.html"),
                jsonl_out: PathBuf::from("./evidence/profiler-trace.jsonl"),
            },
            RunMode::VerifyGates => Cmd::VerifyGates {
                model_dir: self.model.path.clone(),
                device: self.device,
                out: PathBuf::from(&self.report_out),
            },
        }
    }

    /// Format the equivalent non-interactive `breadgin ...` shell command.
    pub fn to_cli_command(&self) -> String {
        let mut parts: Vec<String> = vec!["breadgin".to_string()];
        let q = shell_quote;
        let model_str = self.model.path.display().to_string();

        match self.mode {
            RunMode::Serve => {
                parts.push("serve".to_string());
                parts.push(format!("--model-dir {}", q(&model_str)));
                match self.active_drafter() {
                    DrafterChoice::None => {
                        parts.push("--drafter none --no-dflash2".to_string());
                    }
                    DrafterChoice::Mtp { k } => {
                        parts.push(format!("--drafter mtp --mtp-k {}", k));
                    }
                    DrafterChoice::Dflash2 { path, .. } => {
                        parts.push(format!("--drafter dflash2 --dflash2-dir {}", q(&path.display().to_string())));
                    }
                    DrafterChoice::NemoMtpOn => {}
                }
                if !self.enable_vision {
                    parts.push("--no-vision".to_string());
                }
                if self.host != "0.0.0.0" {
                    parts.push(format!("--host {}", q(&self.host)));
                }
                if self.port != 8000 {
                    parts.push(format!("--port {}", self.port));
                }
                if !self.served_model_name.is_empty() {
                    parts.push(format!("--served-model-name {}", q(&self.served_model_name)));
                }
                if self.max_seq_len > 0 {
                    parts.push(format!("--max-seq-len {}", self.max_seq_len));
                }
                if (self.gpu_memory_utilization - 0.90).abs() > 1e-3 {
                    parts.push(format!("--gpu-memory-utilization {:.2}", self.gpu_memory_utilization));
                }
                if self.max_num_seqs != 4 {
                    parts.push(format!("--max-num-seqs {}", self.max_num_seqs));
                }
                if self.model.family != ModelFamilyKind::NemoChonk && self.profiler != "off" {
                    parts.push(format!("--profiler {}", self.profiler));
                }
                if self.sandbox != "auto" {
                    parts.push(format!("--sandbox {}", self.sandbox));
                }
                if self.model.family == ModelFamilyKind::NemoChonk {
                    if self.parallel != "auto" {
                        parts.push(format!("--parallel {}", self.parallel));
                    }
                    if let Some(ref lora) = self.lora_dir {
                        parts.push(format!("--lora-dir {}", q(&lora.display().to_string())));
                    }
                    if let Some(ref jepa) = self.jepa_dir {
                        parts.push(format!("--jepa-dir {}", q(&jepa.display().to_string())));
                        if self.jepa_mode != "auto" {
                            parts.push(format!("--jepa-mode {}", self.jepa_mode));
                        }
                        if self.jepa_online_log {
                            parts.push("--jepa-online-log".to_string());
                        }
                    }
                }
            }
            RunMode::Generate => {
                parts.push("generate".to_string());
                parts.push(format!("--model-dir {}", q(&model_str)));
                match self.active_drafter() {
                    DrafterChoice::None => parts.push("--drafter none --no-dflash2".to_string()),
                    DrafterChoice::Mtp { k } => parts.push(format!("--drafter mtp --mtp-k {}", k)),
                    DrafterChoice::Dflash2 { path, .. } => {
                        parts.push(format!("--drafter dflash2 --dflash2-dir {}", q(&path.display().to_string())));
                    }
                    DrafterChoice::NemoMtpOn => {}
                }
                if !self.enable_vision {
                    parts.push("--no-vision".to_string());
                }
                if self.chat {
                    parts.push("--chat".to_string());
                }
                if self.thinking {
                    parts.push("--thinking".to_string());
                }
                parts.push(format!("--max-tokens {}", self.max_tokens));
                if self.temperature > 0.0 {
                    parts.push(format!("--temperature {:.2}", self.temperature));
                }
                if self.max_seq_len != 4096 {
                    parts.push(format!("--max-seq-len {}", self.max_seq_len));
                }
                if !self.image_path.trim().is_empty() {
                    parts.push(format!("--image {}", q(self.image_path.trim())));
                }
                if let Some(ref lora) = self.lora_dir {
                    parts.push(format!("--lora-dir {}", q(&lora.display().to_string())));
                }
                parts.push(format!("--prompt {}", q(&self.prompt)));
            }
            RunMode::Bench => {
                parts.push("bench".to_string());
                parts.push(format!("--model-dir {}", q(&model_str)));
                match self.active_drafter() {
                    DrafterChoice::Dflash2 { path, .. } => {
                        parts.push(format!("--dflash2-dir {}", q(&path.display().to_string())));
                    }
                    _ => parts.push("--no-dflash2".to_string()),
                }
                parts.push(format!("--decode-tokens {}", self.decode_tokens));
                parts.push(format!("--max-seq-len {}", self.max_seq_len));
                parts.push(format!("--out {}", q(&self.report_out)));
            }
            RunMode::VerifyGates => {
                parts.push("verify-gates".to_string());
                parts.push(format!("--model-dir {}", q(&model_str)));
                parts.push(format!("--device {}", self.device));
                parts.push(format!("--out {}", q(&self.report_out)));
            }
        }
        parts.join(" ")
    }
}

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"/._-:=@~+".contains(&b))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

/// Outcome of running the interactive wizard.
pub enum WizardOutcome {
    /// Run the selected command immediately.
    Launch { cmd: Cmd, cli_preview: String },
    /// Print the generated command and exit cleanly without starting the engine.
    PrintOnly { cli_preview: String },
    /// User cancelled / quit.
    Cancelled,
}

/// Print a concise non-interactive hardware & disk model scan report to stdout.
pub fn print_scan_summary(extra_search_dirs: &[PathBuf]) {
    let pal = Palette::detect();
    let hw = HardwareReport::probe();
    let scan = scan_disk(extra_search_dirs, &hw);

    println!(
        "{} v{} — Hardware & Model Scan",
        pal.accent("BreadGin"),
        env!("CARGO_PKG_VERSION")
    );
    let drv = hw
        .driver_version
        .as_deref()
        .map(|d| format!(" | Driver {}", d))
        .unwrap_or_default();
    println!(
        "Hardware: {} | {:.1}/{:.1} GiB VRAM free | {:.0}/{:.0} GiB RAM | CUDA build: {}{} | Sandbox: {}",
        hw.gpu_topology_label(),
        hw.free_vram_gib(),
        hw.total_vram_gib(),
        hw.ram_avail_gib,
        hw.ram_total_gib,
        match hw.arch_match() {
            ArchMatch::Matched(sm) => pal.green(&format!("✓ {}", sm)),
            ArchMatch::Mismatch { binary, gpu } => pal.red(&format!("✗ {} vs {}", binary, gpu)),
            ArchMatch::Unknown => hw.compiled_cuda_arch.clone(),
        },
        drv,
        hw.sandbox_label
    );
    println!(
        "Scanned {} directories in {} ms — found {} model(s), {} DFlash2, {} LoRA, {} JEPA",
        scan.dirs_visited,
        scan.elapsed_ms,
        scan.models.len(),
        scan.dflash2_drafters.len(),
        scan.loras.len(),
        scan.jepa_heads.len()
    );
    for (i, m) in scan.models.iter().enumerate() {
        println!(
            "  {}. [{}] {} ({:.1} GiB, {}) — {} | {}",
            i + 1,
            m.family.short_tag(),
            m.name,
            m.disk_gib(),
            m.quant_label,
            render_compat_badge(&pal, m.compat.level, &m.compat.headline),
            shorten_path(&m.path)
        );
    }
    for df in &scan.dflash2_drafters {
        println!(
            "  + [DFlash2] {} ({:.2} GiB, block_size={}) | {}",
            df.name,
            df.disk_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            df.block_size,
            shorten_path(&df.path)
        );
    }
    for l in &scan.loras {
        println!(
            "  + [LoRA] {} (r={}, alpha={:.1}) | {}",
            l.name,
            l.rank,
            l.alpha,
            shorten_path(&l.path)
        );
    }
    for j in &scan.jepa_heads {
        println!("  + [JEPA] {} | {}", j.name, shorten_path(&j.path));
    }
}

/// Main entrypoint for the interactive BreadGin CLI launcher.
pub fn run_interactive_wizard(extra_search_dirs: Vec<PathBuf>) -> Result<WizardOutcome, String> {
    let pal = Palette::detect();
    let hw = HardwareReport::probe();
    let mut search_dirs = extra_search_dirs;
    let mut scan = scan_disk(&search_dirs, &hw);

    let term = TermGuard::enter()?;

    let mut selected_model_idx: usize = 0;
    let mut manual_models: Vec<DiscoveredModel> = Vec::new();

    enum Step {
        SelectModel,
        SelectMode {
            model: DiscoveredModel,
            mode_idx: usize,
        },
        Configure {
            cfg: LaunchConfig,
            row_idx: usize,
            status_note: Option<String>,
        },
    }

    let mut step = Step::SelectModel;

    loop {
        let (cols, rows) = terminal_size();
        let w = cols.clamp(60, 108);

        match step {
            Step::SelectModel => {
                let all_models: Vec<DiscoveredModel> = scan
                    .models
                    .iter()
                    .chain(manual_models.iter())
                    .cloned()
                    .collect();
                let n_models = all_models.len();
                let total_items = n_models + 2; // + "Scan another folder..." + "Enter model path manually..."
                if selected_model_idx >= total_items {
                    selected_model_idx = total_items.saturating_sub(1);
                }

                let header = render_header(&pal, &hw, 0, w);
                let mut frame = header.clone();
                frame.push_str("\r\n");

                let addon_note = format_addon_counts(&scan);
                frame.push_str(&format!(
                    "  {}  {}\r\n",
                    pal.bold_white("Select a model"),
                    pal.dim(&format!(
                        "({} found in {} ms{})",
                        n_models,
                        scan.elapsed_ms,
                        if addon_note.is_empty() {
                            String::new()
                        } else {
                            format!(" · {}", addon_note)
                        }
                    ))
                ));
                frame.push_str("\r\n");

                if all_models.is_empty() {
                    frame.push_str(&format!(
                        "  {}\r\n",
                        pal.yellow("No compatible models found in default directories.")
                    ));
                    frame.push_str(&format!(
                        "  {}\r\n\r\n",
                        pal.dim("Tip: choose 'Scan another directory' or 'Enter model path manually' below.")
                    ));
                }

                // Viewport scrolling if many models are found.
                let max_visible = rows.saturating_sub(15).max(6) / 2;
                let scroll = if selected_model_idx >= max_visible && n_models > max_visible {
                    (selected_model_idx + 1).saturating_sub(max_visible)
                } else {
                    0
                };

                for (i, m) in all_models.iter().enumerate().skip(scroll).take(max_visible) {
                    let active = i == selected_model_idx;
                    let prefix = if active { pal.accent("▸") } else { " ".to_string() };
                    let num = pal.dim(&format!("{}.", i + 1));
                    let tag = pal.cyan(&format!("[{}]", m.family.short_tag()));
                    let title = if active {
                        pal.bold_white(&truncate_chars(&m.name, w.saturating_sub(42)))
                    } else {
                        truncate_chars(&m.name, w.saturating_sub(42))
                    };
                    let size = pal.dim(&format!(
                        "{:.1} GiB · {}L · {}E",
                        m.disk_gib(),
                        m.num_layers,
                        m.num_experts
                    ));
                    let badge = render_compat_badge(&pal, m.compat.level, &m.compat.headline);

                    frame.push_str(&format!("  {} {} {} {}  {}\r\n", prefix, num, tag, title, size));

                    let mut meta_bits = Vec::new();
                    if m.has_vision {
                        meta_bits.push("Vision".to_string());
                    }
                    if m.has_native_mtp {
                        meta_bits.push("MTP".to_string());
                    }
                    let df_count = scan.dflash2_for(m.family).len();
                    if df_count > 0 {
                        meta_bits.push(format!("{} DFlash2", df_count));
                    }
                    let badge_chars = m.compat.headline.chars().count() + 2;
                    let flags_str = if meta_bits.is_empty() {
                        String::new()
                    } else {
                        format!(" · {}", meta_bits.join(" · "))
                    };
                    let path_budget = w
                        .saturating_sub(14 + badge_chars + flags_str.chars().count())
                        .max(18);
                    let short_p = truncate_chars(&shorten_path(&m.path), path_budget);
                    let sub_line = format!("{}  ·  {}", badge, pal.dim(&format!("{}{}", short_p, flags_str)));
                    frame.push_str(&format!("       {}\r\n", sub_line));
                }

                frame.push_str("\r\n");
                let scan_idx = n_models;
                let manual_idx = n_models + 1;
                for (idx, icon, label, hint) in [
                    (
                        scan_idx,
                        "+",
                        "Scan another directory...",
                        "add a custom folder to search",
                    ),
                    (
                        manual_idx,
                        "✎",
                        "Enter model path manually...",
                        "point directly at a checkpoint directory",
                    ),
                ] {
                    let active = idx == selected_model_idx;
                    let prefix = if active { pal.accent("▸") } else { " ".to_string() };
                    let text = if active {
                        pal.bold_cyan(&format!("{} {}", icon, label))
                    } else {
                        pal.cyan(&format!("{} {}", icon, label))
                    };
                    frame.push_str(&format!("  {}   {}  {}\r\n", prefix, text, pal.dim(hint)));
                }

                // Show extra hardware diagnostic details for the highlighted model.
                if let Some(m) = all_models.get(selected_model_idx) {
                    if !m.compat.details.is_empty() {
                        frame.push_str("\r\n");
                        for d in &m.compat.details {
                            let colored = match m.compat.level {
                                CompatLevel::Incompatible => pal.red(&format!("  • {}", d)),
                                CompatLevel::Warning => pal.yellow(&format!("  • {}", d)),
                                _ => pal.dim(&format!("  • {}", d)),
                            };
                            frame.push_str(&format!("{}\r\n", colored));
                        }
                    }
                }

                frame.push_str(&format!(
                    "\r\n  {}\r\n",
                    pal.dim("↑/↓ move · 1-9 quick pick · Enter select · s scan folder · m manual path · r rescan · q quit")
                ));
                draw_frame(&frame);

                match read_key().map_err(|e| e.to_string())? {
                    Key::Up | Key::Char('k') => {
                        selected_model_idx = if selected_model_idx == 0 {
                            total_items.saturating_sub(1)
                        } else {
                            selected_model_idx - 1
                        };
                    }
                    Key::Down | Key::Char('j') => {
                        selected_model_idx = (selected_model_idx + 1) % total_items;
                    }
                    Key::Char('r') => {
                        scan = scan_disk(&search_dirs, &hw);
                    }
                    Key::Char('s') => {
                        if let Some(p) = prompt_add_search_dir(&term, &pal, &header)? {
                            search_dirs.push(p);
                            scan = scan_disk(&search_dirs, &hw);
                            selected_model_idx = 0;
                        }
                    }
                    Key::Char('m') => {
                        if let Some(m) = prompt_manual_model(&term, &pal, &header, &hw)? {
                            step = Step::SelectMode {
                                model: m,
                                mode_idx: 0,
                            };
                        }
                    }
                    Key::Char(c) if c.is_ascii_digit() && c != '0' => {
                        let pick = (c as usize) - ('1' as usize);
                        if let Some(m) = all_models.get(pick) {
                            step = Step::SelectMode {
                                model: m.clone(),
                                mode_idx: 0,
                            };
                        }
                    }
                    Key::Enter => {
                        if selected_model_idx < n_models {
                            step = Step::SelectMode {
                                model: all_models[selected_model_idx].clone(),
                                mode_idx: 0,
                            };
                        } else if selected_model_idx == scan_idx {
                            if let Some(p) = prompt_add_search_dir(&term, &pal, &header)? {
                                search_dirs.push(p);
                                scan = scan_disk(&search_dirs, &hw);
                                selected_model_idx = 0;
                            }
                        } else if let Some(m) = prompt_manual_model(&term, &pal, &header, &hw)? {
                            manual_models.push(m.clone());
                            step = Step::SelectMode {
                                model: m,
                                mode_idx: 0,
                            };
                        }
                    }
                    Key::Esc | Key::CtrlC | Key::Char('q') => {
                        return Ok(WizardOutcome::Cancelled);
                    }
                    _ => {}
                }
            }

            Step::SelectMode { model, mut mode_idx } => {
                let modes = RunMode::available_for(model.family);
                if mode_idx >= modes.len() {
                    mode_idx = 0;
                }
                let header = render_header(&pal, &hw, 1, w);
                let mut frame = header;
                frame.push_str("\r\n");
                frame.push_str(&format!(
                    "  {}  {} {}\r\n",
                    pal.dim("Model:"),
                    pal.cyan(&format!("[{}]", model.family.label())),
                    pal.bold_white(&model.name)
                ));
                frame.push_str(&format!(
                    "  {}  {}\r\n\r\n",
                    pal.dim("Fit:  "),
                    render_compat_badge(&pal, model.compat.level, &model.compat.headline)
                ));
                frame.push_str(&format!("  {}\r\n\r\n", pal.bold_white("Choose run mode")));

                for (i, mode) in modes.iter().enumerate() {
                    let active = i == mode_idx;
                    let prefix = if active { pal.accent("▸") } else { " ".to_string() };
                    let num = pal.dim(&format!("{}.", i + 1));
                    let title = if active {
                        pal.bold_white(mode.title())
                    } else {
                        mode.title().to_string()
                    };
                    frame.push_str(&format!("  {} {} {}\r\n", prefix, num, title));
                    frame.push_str(&format!(
                        "       {}\r\n",
                        pal.dim(&truncate_chars(mode.description(), w.saturating_sub(10)))
                    ));
                }

                frame.push_str(&format!(
                    "\r\n  {}\r\n",
                    pal.dim("↑/↓ move · 1-4 quick pick · Enter continue · Esc back · q quit")
                ));
                draw_frame(&frame);

                match read_key().map_err(|e| e.to_string())? {
                    Key::Up | Key::Char('k') => {
                        mode_idx = if mode_idx == 0 {
                            modes.len() - 1
                        } else {
                            mode_idx - 1
                        };
                        step = Step::SelectMode { model, mode_idx };
                    }
                    Key::Down | Key::Char('j') => {
                        mode_idx = (mode_idx + 1) % modes.len();
                        step = Step::SelectMode { model, mode_idx };
                    }
                    Key::Char(c) if c.is_ascii_digit() && c != '0' => {
                        let pick = (c as usize) - ('1' as usize);
                        if let Some(&mode) = modes.get(pick) {
                            let cfg = LaunchConfig::new(model, mode, &hw, &scan);
                            step = Step::Configure {
                                cfg,
                                row_idx: 0,
                                status_note: None,
                            };
                        } else {
                            step = Step::SelectMode { model, mode_idx };
                        }
                    }
                    Key::Enter => {
                        let mode = modes[mode_idx];
                        let cfg = LaunchConfig::new(model, mode, &hw, &scan);
                        step = Step::Configure {
                            cfg,
                            row_idx: 0,
                            status_note: None,
                        };
                    }
                    Key::Esc => {
                        step = Step::SelectModel;
                    }
                    Key::CtrlC | Key::Char('q') => {
                        return Ok(WizardOutcome::Cancelled);
                    }
                    _ => {
                        step = Step::SelectMode { model, mode_idx };
                    }
                }
            }

            Step::Configure {
                mut cfg,
                mut row_idx,
                mut status_note,
            } => {
                let fields = build_form_fields(&cfg, &scan);
                let launch_row = 0usize; // Top action: quick Enter to launch with smart defaults!
                let total_rows = 1 + fields.len() + 1; // Launch + fields + Print-command
                let print_row = total_rows - 1;
                if row_idx >= total_rows {
                    row_idx = total_rows - 1;
                }

                let header = render_header(&pal, &hw, 2, w);
                let mut frame = header.clone();
                frame.push_str("\r\n");
                frame.push_str(&format!(
                    "  {} {}  {}  {}\r\n",
                    pal.cyan(&format!("[{}]", cfg.model.family.short_tag())),
                    pal.bold_white(&truncate_chars(&cfg.model.name, w.saturating_sub(36))),
                    pal.dim("·"),
                    pal.accent(cfg.mode.title())
                ));
                if cfg.model.compat.level >= CompatLevel::Warning {
                    frame.push_str(&format!(
                        "  {}\r\n",
                        render_compat_badge(&pal, cfg.model.compat.level, &cfg.model.compat.headline)
                    ));
                }
                frame.push_str("\r\n");

                // Row 0: Primary Launch action
                {
                    let active = row_idx == launch_row;
                    let prefix = if active { pal.accent("▸") } else { " ".to_string() };
                    let btn = if active {
                        pal.bold_green("▶  Launch BreadGin now")
                    } else {
                        pal.green("▶  Launch BreadGin now")
                    };
                    frame.push_str(&format!(
                        "  {} {}  {}\r\n\r\n",
                        prefix,
                        btn,
                        pal.dim("(press Enter to start, or ↓ to customize options)")
                    ));
                }

                // Editable option rows
                let label_w = 24usize;
                for (i, f) in fields.iter().enumerate() {
                    let r = i + 1;
                    let active = row_idx == r;
                    let prefix = if active { pal.accent("▸") } else { " ".to_string() };
                    let label_padded = format!("{:<width$}", f.label, width = label_w);
                    let label_s = if active {
                        pal.bold_white(&label_padded)
                    } else {
                        pal.dim(&label_padded)
                    };
                    let val_trunc = truncate_chars(&f.value, w.saturating_sub(label_w + 14));
                    let val_s = match f.kind {
                        FieldKind::Cycle => {
                            if active {
                                pal.bold_cyan(&format!("◂ {} ▸", val_trunc))
                            } else {
                                val_trunc
                            }
                        }
                        FieldKind::Toggle => {
                            if active {
                                pal.bold_cyan(&format!("[{}]", val_trunc))
                            } else {
                                val_trunc
                            }
                        }
                        FieldKind::Edit => {
                            if active {
                                pal.bold_cyan(&format!("{} ✎", val_trunc))
                            } else {
                                val_trunc
                            }
                        }
                    };
                    frame.push_str(&format!("  {} {}  {}\r\n", prefix, label_s, val_s));
                }

                // Last row: Print command & exit
                frame.push_str("\r\n");
                {
                    let active = row_idx == print_row;
                    let prefix = if active { pal.accent("▸") } else { " ".to_string() };
                    let label = if active {
                        pal.bold_cyan("Print CLI command & exit (without launching)")
                    } else {
                        pal.dim("Print CLI command & exit (without launching)")
                    };
                    frame.push_str(&format!("  {} {}\r\n", prefix, label));
                }

                if let Some(ref note) = status_note {
                    frame.push_str(&format!("\r\n  {}\r\n", pal.yellow(note)));
                }

                // Live CLI command preview
                let cli_cmd = cfg.to_cli_command();
                frame.push_str("\r\n");
                frame.push_str(&format!("  {}\r\n", pal.dim("Command preview:")));
                for line in wrap_text(&cli_cmd, w.saturating_sub(6)).into_iter().take(3) {
                    frame.push_str(&format!("    {}\r\n", pal.dim(&line)));
                }

                frame.push_str(&format!(
                    "\r\n  {}\r\n",
                    pal.dim("↑/↓ navigate · ←/→/Space change · Enter edit/launch · r run · p print cmd · Esc back · q quit")
                ));
                draw_frame(&frame);

                let key = read_key().map_err(|e| e.to_string())?;
                status_note = None;

                match key {
                    Key::Up | Key::Char('k') => {
                        row_idx = if row_idx == 0 {
                            total_rows - 1
                        } else {
                            row_idx - 1
                        };
                        step = Step::Configure { cfg, row_idx, status_note };
                    }
                    Key::Down | Key::Char('j') | Key::Tab => {
                        row_idx = (row_idx + 1) % total_rows;
                        step = Step::Configure { cfg, row_idx, status_note };
                    }
                    Key::Left | Key::Char('h') => {
                        if row_idx >= 1 && row_idx <= fields.len() {
                            adjust_field(&mut cfg, fields[row_idx - 1].id, -1, &scan);
                        }
                        step = Step::Configure { cfg, row_idx, status_note };
                    }
                    Key::Right | Key::Char('l') | Key::Char(' ') => {
                        if row_idx >= 1 && row_idx <= fields.len() {
                            let f = &fields[row_idx - 1];
                            if f.kind == FieldKind::Edit && key == Key::Char(' ') {
                                if let Some(msg) = edit_field_inline(&term, &pal, &header, &mut cfg, f.id)? {
                                    status_note = Some(msg);
                                }
                            } else {
                                adjust_field(&mut cfg, f.id, 1, &scan);
                            }
                        }
                        step = Step::Configure { cfg, row_idx, status_note };
                    }
                    Key::Char('r') => {
                        let cli_preview = cfg.to_cli_command();
                        let cmd = cfg.to_cmd();
                        return Ok(WizardOutcome::Launch { cmd, cli_preview });
                    }
                    Key::Char('p') => {
                        let cli_preview = cfg.to_cli_command();
                        return Ok(WizardOutcome::PrintOnly { cli_preview });
                    }
                    Key::Enter => {
                        if row_idx == launch_row {
                            let cli_preview = cfg.to_cli_command();
                            let cmd = cfg.to_cmd();
                            return Ok(WizardOutcome::Launch { cmd, cli_preview });
                        } else if row_idx == print_row {
                            let cli_preview = cfg.to_cli_command();
                            return Ok(WizardOutcome::PrintOnly { cli_preview });
                        } else {
                            let f = &fields[row_idx - 1];
                            match f.kind {
                                FieldKind::Edit => {
                                    if let Some(msg) = edit_field_inline(&term, &pal, &header, &mut cfg, f.id)? {
                                        status_note = Some(msg);
                                    }
                                }
                                FieldKind::Cycle | FieldKind::Toggle => {
                                    adjust_field(&mut cfg, f.id, 1, &scan);
                                }
                            }
                            step = Step::Configure { cfg, row_idx, status_note };
                        }
                    }
                    Key::Esc => {
                        let model = cfg.model;
                        let mode_idx = RunMode::available_for(model.family)
                            .iter()
                            .position(|&m| m == cfg.mode)
                            .unwrap_or(0);
                        step = Step::SelectMode { model, mode_idx };
                    }
                    Key::CtrlC | Key::Char('q') => {
                        return Ok(WizardOutcome::Cancelled);
                    }
                    _ => {
                        step = Step::Configure { cfg, row_idx, status_note };
                    }
                }
            }
        }
    }
}

fn render_header(pal: &Palette, hw: &HardwareReport, active_step: usize, width: usize) -> String {
    let mut s = String::new();
    let rule = "─".repeat(width.saturating_sub(4));
    s.push_str("\r\n");
    s.push_str(&format!(
        "  {}  {}\r\n",
        pal.accent("BreadGin"),
        pal.dim(&format!("v{} · Interactive Launcher", env!("CARGO_PKG_VERSION")))
    ));
    s.push_str(&format!("  {}\r\n", pal.dim(&rule)));

    // Hardware summary bar
    let gpu_line = if hw.gpu_count() > 0 {
        format!(
            "{} · {:.0}/{:.0} GiB VRAM free",
            hw.gpu_topology_label(),
            hw.free_vram_gib(),
            hw.total_vram_gib()
        )
    } else {
        "No CUDA GPUs detected".to_string()
    };
    let arch_badge = match hw.arch_match() {
        ArchMatch::Matched(sm) => pal.green(&format!("✓ {}", sm)),
        ArchMatch::Mismatch { binary, gpu } => {
            pal.red(&format!("✗ bin={} vs gpu={}", binary, gpu))
        }
        ArchMatch::Unknown => pal.dim(&format!("bin={}", hw.compiled_cuda_arch)),
    };
    let ram_str = if hw.ram_total_gib > 0.0 {
        format!("{:.0}/{:.0} GiB RAM", hw.ram_avail_gib, hw.ram_total_gib)
    } else {
        format!("{} CPU threads", hw.cpu_threads)
    };
    s.push_str(&format!(
        "  {}  {}  {}  {}  {}  {}\r\n",
        pal.dim("HW:"),
        pal.bold_white(&truncate_chars(&gpu_line, width.saturating_sub(44))),
        pal.dim("·"),
        arch_badge,
        pal.dim("·"),
        pal.dim(&ram_str)
    ));

    // Step breadcrumb
    let steps = ["1 Model", "2 Mode", "3 Options & Launch"];
    let mut crumbs = Vec::new();
    for (idx, name) in steps.iter().enumerate() {
        if idx == active_step {
            crumbs.push(pal.accent(name));
        } else if idx < active_step {
            crumbs.push(pal.green(name));
        } else {
            crumbs.push(pal.dim(name));
        }
    }
    s.push_str(&format!("  {}\r\n", crumbs.join(&pal.dim("  ›  "))));
    s.push_str(&format!("  {}\r\n", pal.dim(&rule)));
    s
}

fn render_compat_badge(pal: &Palette, level: CompatLevel, headline: &str) -> String {
    let text = format!("{} {}", level.icon(), headline);
    match level {
        CompatLevel::Optimal => pal.bold_green(&text),
        CompatLevel::Compatible => pal.green(&text),
        CompatLevel::Warning => pal.yellow(&text),
        CompatLevel::Incompatible => pal.red(&text),
    }
}

fn format_addon_counts(scan: &ScanResult) -> String {
    let mut bits = Vec::new();
    if !scan.dflash2_drafters.is_empty() {
        bits.push(format!("{} DFlash2", scan.dflash2_drafters.len()));
    }
    if !scan.loras.is_empty() {
        bits.push(format!("{} LoRA", scan.loras.len()));
    }
    if !scan.jepa_heads.is_empty() {
        bits.push(format!("{} JEPA", scan.jepa_heads.len()));
    }
    bits.join(", ")
}

fn expand_tilde(input: &str) -> PathBuf {
    let trimmed = input.trim();
    if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    } else if trimmed == "~" {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home);
        }
    }
    PathBuf::from(trimmed)
}

fn prompt_add_search_dir(
    term: &TermGuard,
    pal: &Palette,
    header: &str,
) -> Result<Option<PathBuf>, String> {
    let mut err: Option<String> = None;
    let mut current = String::new();
    loop {
        let Some(input) = prompt_inline_text(
            term,
            pal,
            header,
            "Scan additional directory",
            "Enter a folder containing models, DFlash2 drafters, LoRAs, or JEPA heads (supports ~):",
            &current,
            err.as_deref(),
        )
        .map_err(|e| e.to_string())?
        else {
            return Ok(None);
        };
        current = input.clone();
        let p = expand_tilde(&input);
        if p.is_dir() {
            return Ok(Some(p));
        }
        err = Some(format!("Directory does not exist: {}", p.display()));
    }
}

fn prompt_manual_model(
    term: &TermGuard,
    pal: &Palette,
    header: &str,
    hw: &HardwareReport,
) -> Result<Option<DiscoveredModel>, String> {
    let mut err: Option<String> = None;
    let mut current = String::new();
    loop {
        let Some(input) = prompt_inline_text(
            term,
            pal,
            header,
            "Enter model directory path",
            "Path to a GLM-5.3-Flash, Qwen4-35B-A3B, or NemoChonk-Nano-95B checkpoint directory:",
            &current,
            err.as_deref(),
        )
        .map_err(|e| e.to_string())?
        else {
            return Ok(None);
        };
        current = input.clone();
        let p = expand_tilde(&input);
        if !p.is_dir() {
            err = Some(format!("Not a directory: {}", p.display()));
            continue;
        }
        match inspect_model_dir(&p, hw) {
            Some(m) => return Ok(Some(m)),
            None => {
                err = Some(
                    "Unrecognized or incomplete checkpoint (needs valid config.json/params.json + *.safetensors)."
                        .to_string(),
                );
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldKind {
    Cycle,
    Toggle,
    Edit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldId {
    Drafter,
    Vision,
    Parallel,
    Lora,
    JepaDir,
    JepaMode,
    JepaOnlineLog,
    Host,
    Port,
    MaxNumSeqs,
    MaxSeqLen,
    GpuMemUtil,
    Profiler,
    Sandbox,
    ServedModelName,
    Prompt,
    Chat,
    Thinking,
    MaxTokens,
    Temperature,
    ImagePath,
    DecodeTokens,
    Device,
    ReportOut,
}

struct FormField {
    id: FieldId,
    label: &'static str,
    value: String,
    kind: FieldKind,
}

fn build_form_fields(cfg: &LaunchConfig, scan: &ScanResult) -> Vec<FormField> {
    let mut out = Vec::new();
    let is_nemo = cfg.model.family == ModelFamilyKind::NemoChonk;

    match cfg.mode {
        RunMode::Serve => {
            if cfg.drafter_choices.len() > 1 {
                out.push(FormField {
                    id: FieldId::Drafter,
                    label: "Speculative Drafter",
                    value: cfg.active_drafter().label(),
                    kind: FieldKind::Cycle,
                });
            }
            if is_nemo {
                out.push(FormField {
                    id: FieldId::Parallel,
                    label: "Parallel Topology",
                    value: cfg.parallel.clone(),
                    kind: FieldKind::Cycle,
                });
            }
            if cfg.model.has_vision {
                out.push(FormField {
                    id: FieldId::Vision,
                    label: "Vision Encoder",
                    value: if cfg.enable_vision { "Enabled" } else { "Disabled" }.to_string(),
                    kind: FieldKind::Toggle,
                });
            }
            if is_nemo {
                out.push(FormField {
                    id: FieldId::Lora,
                    label: "LoRA Adapter",
                    value: format_opt_path(&cfg.lora_dir, &scan.loras),
                    kind: if scan.loras.is_empty() { FieldKind::Edit } else { FieldKind::Cycle },
                });
                out.push(FormField {
                    id: FieldId::JepaDir,
                    label: "Latent JEPA Head",
                    value: format_opt_jepa(&cfg.jepa_dir, &scan.jepa_heads),
                    kind: if scan.jepa_heads.is_empty() { FieldKind::Edit } else { FieldKind::Cycle },
                });
                if cfg.jepa_dir.is_some() {
                    out.push(FormField {
                        id: FieldId::JepaMode,
                        label: "JEPA Mode",
                        value: cfg.jepa_mode.clone(),
                        kind: FieldKind::Cycle,
                    });
                    out.push(FormField {
                        id: FieldId::JepaOnlineLog,
                        label: "Online JEPA Log",
                        value: if cfg.jepa_online_log {
                            "Enabled (ring buffer)"
                        } else {
                            "Off (default)"
                        }
                        .to_string(),
                        kind: FieldKind::Toggle,
                    });
                }
            }
            out.push(FormField {
                id: FieldId::Host,
                label: "Bind Host",
                value: cfg.host.clone(),
                kind: FieldKind::Edit,
            });
            out.push(FormField {
                id: FieldId::Port,
                label: "Listen Port",
                value: cfg.port.to_string(),
                kind: FieldKind::Edit,
            });
            out.push(FormField {
                id: FieldId::MaxNumSeqs,
                label: "Concurrent Slots",
                value: cfg.max_num_seqs.to_string(),
                kind: FieldKind::Cycle,
            });
            out.push(FormField {
                id: FieldId::MaxSeqLen,
                label: "Max Context Length",
                value: if cfg.max_seq_len == 0 {
                    if cfg.model.family == ModelFamilyKind::Qwen4 {
                        "Auto (up to 16384)".to_string()
                    } else {
                        "Auto (fill VRAM)".to_string()
                    }
                } else {
                    format!("{} tokens", cfg.max_seq_len)
                },
                kind: FieldKind::Cycle,
            });
            out.push(FormField {
                id: FieldId::GpuMemUtil,
                label: "GPU Memory Util",
                value: format!("{:.0}% ({:.2})", cfg.gpu_memory_utilization * 100.0, cfg.gpu_memory_utilization),
                kind: FieldKind::Cycle,
            });
            if !is_nemo {
                out.push(FormField {
                    id: FieldId::Profiler,
                    label: "Op Profiler",
                    value: cfg.profiler.clone(),
                    kind: FieldKind::Cycle,
                });
            }
            out.push(FormField {
                id: FieldId::Sandbox,
                label: "Code Verify Sandbox",
                value: cfg.sandbox.clone(),
                kind: FieldKind::Cycle,
            });
            out.push(FormField {
                id: FieldId::ServedModelName,
                label: "Served Model ID",
                value: if cfg.served_model_name.is_empty() {
                    format!("auto ({})", default_auto_served_name(cfg))
                } else {
                    cfg.served_model_name.clone()
                },
                kind: FieldKind::Edit,
            });
        }
        RunMode::Generate => {
            out.push(FormField {
                id: FieldId::Prompt,
                label: "Prompt",
                value: cfg.prompt.clone(),
                kind: FieldKind::Edit,
            });
            out.push(FormField {
                id: FieldId::Chat,
                label: "Chat Template",
                value: if cfg.chat { "On (--chat)" } else { "Off (raw)" }.to_string(),
                kind: FieldKind::Toggle,
            });
            out.push(FormField {
                id: FieldId::Thinking,
                label: "Reasoning / Thinking",
                value: if cfg.thinking { "Enabled" } else { "Disabled" }.to_string(),
                kind: FieldKind::Toggle,
            });
            out.push(FormField {
                id: FieldId::MaxTokens,
                label: "Max Output Tokens",
                value: cfg.max_tokens.to_string(),
                kind: FieldKind::Cycle,
            });
            out.push(FormField {
                id: FieldId::Temperature,
                label: "Temperature",
                value: if cfg.temperature <= 0.0 {
                    "0.0 (greedy / spec)".to_string()
                } else {
                    format!("{:.2}", cfg.temperature)
                },
                kind: FieldKind::Cycle,
            });
            if cfg.drafter_choices.len() > 1 {
                out.push(FormField {
                    id: FieldId::Drafter,
                    label: "Speculative Drafter",
                    value: cfg.active_drafter().label(),
                    kind: FieldKind::Cycle,
                });
            }
            if cfg.model.has_vision {
                out.push(FormField {
                    id: FieldId::ImagePath,
                    label: "Image Path / URI",
                    value: if cfg.image_path.is_empty() {
                        "(none)".to_string()
                    } else {
                        cfg.image_path.clone()
                    },
                    kind: FieldKind::Edit,
                });
            }
            if is_nemo {
                out.push(FormField {
                    id: FieldId::Lora,
                    label: "LoRA Adapter",
                    value: format_opt_path(&cfg.lora_dir, &scan.loras),
                    kind: if scan.loras.is_empty() { FieldKind::Edit } else { FieldKind::Cycle },
                });
            }
            out.push(FormField {
                id: FieldId::MaxSeqLen,
                label: "Max Context Length",
                value: format!("{} tokens", cfg.max_seq_len),
                kind: FieldKind::Cycle,
            });
        }
        RunMode::Bench => {
            if cfg.drafter_choices.len() > 1 {
                out.push(FormField {
                    id: FieldId::Drafter,
                    label: "DFlash2 Drafter",
                    value: cfg.active_drafter().label(),
                    kind: FieldKind::Cycle,
                });
            }
            out.push(FormField {
                id: FieldId::DecodeTokens,
                label: "Decode Tokens",
                value: cfg.decode_tokens.to_string(),
                kind: FieldKind::Cycle,
            });
            out.push(FormField {
                id: FieldId::MaxSeqLen,
                label: "Max Context Length",
                value: format!("{} tokens", cfg.max_seq_len),
                kind: FieldKind::Cycle,
            });
            out.push(FormField {
                id: FieldId::ReportOut,
                label: "JSON Report Output",
                value: cfg.report_out.clone(),
                kind: FieldKind::Edit,
            });
        }
        RunMode::VerifyGates => {
            out.push(FormField {
                id: FieldId::Device,
                label: "CUDA Device Index",
                value: format!("GPU {}", cfg.device),
                kind: FieldKind::Cycle,
            });
            out.push(FormField {
                id: FieldId::ReportOut,
                label: "JSON Report Output",
                value: cfg.report_out.clone(),
                kind: FieldKind::Edit,
            });
        }
    }
    out
}

fn default_auto_served_name(cfg: &LaunchConfig) -> &'static str {
    if cfg.model.family == ModelFamilyKind::NemoChonk {
        let is_breadchonk = cfg.model.name.to_ascii_lowercase().contains("breadchonk")
            || cfg
                .lora_dir
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .map(|n| n.to_ascii_lowercase().contains("breadchonk"))
                .unwrap_or(false);
        if is_breadchonk {
            return "breadchonk-nano-95b";
        }
    }
    cfg.model.family.default_served_name()
}

fn format_opt_path(p: &Option<PathBuf>, loras: &[DiscoveredLora]) -> String {
    match p {
        None => "None".to_string(),
        Some(path) => {
            if let Some(l) = loras.iter().find(|l| &l.path == path) {
                format!("{} (r={})", l.name, l.rank)
            } else {
                shorten_path(path)
            }
        }
    }
}

fn format_opt_jepa(p: &Option<PathBuf>, heads: &[DiscoveredJepa]) -> String {
    match p {
        None => "None".to_string(),
        Some(path) => {
            if let Some(j) = heads.iter().find(|j| &j.path == path) {
                j.name.clone()
            } else {
                shorten_path(path)
            }
        }
    }
}

fn cycle_index(cur: usize, len: usize, delta: isize) -> usize {
    if len == 0 {
        return 0;
    }
    ((cur as isize + delta).rem_euclid(len as isize)) as usize
}

fn adjust_field(cfg: &mut LaunchConfig, id: FieldId, delta: isize, scan: &ScanResult) {
    match id {
        FieldId::Drafter => {
            cfg.drafter_idx = cycle_index(cfg.drafter_idx, cfg.drafter_choices.len(), delta);
        }
        FieldId::Vision => cfg.enable_vision = !cfg.enable_vision,
        FieldId::Chat => cfg.chat = !cfg.chat,
        FieldId::Thinking => cfg.thinking = !cfg.thinking,
        FieldId::JepaOnlineLog => cfg.jepa_online_log = !cfg.jepa_online_log,
        FieldId::Parallel => {
            let opts = ["auto", "dp2-pp2", "pp4", "dp4"];
            let cur = opts.iter().position(|&o| o == cfg.parallel).unwrap_or(0);
            cfg.parallel = opts[cycle_index(cur, opts.len(), delta)].to_string();
        }
        FieldId::Lora => {
            if !scan.loras.is_empty() {
                let mut opts: Vec<Option<PathBuf>> = vec![None];
                opts.extend(scan.loras.iter().map(|l| Some(l.path.clone())));
                let cur = opts.iter().position(|o| o == &cfg.lora_dir).unwrap_or(0);
                cfg.lora_dir = opts[cycle_index(cur, opts.len(), delta)].clone();
            }
        }
        FieldId::JepaDir => {
            if !scan.jepa_heads.is_empty() {
                let mut opts: Vec<Option<PathBuf>> = vec![None];
                opts.extend(scan.jepa_heads.iter().map(|j| Some(j.path.clone())));
                let cur = opts.iter().position(|o| o == &cfg.jepa_dir).unwrap_or(0);
                cfg.jepa_dir = opts[cycle_index(cur, opts.len(), delta)].clone();
            }
        }
        FieldId::JepaMode => {
            let opts = ["auto", "spiral_breaker", "latent_rewind", "guarded_bo2", "monitor", "off"];
            let cur = opts.iter().position(|&o| o == cfg.jepa_mode).unwrap_or(0);
            cfg.jepa_mode = opts[cycle_index(cur, opts.len(), delta)].to_string();
        }
        FieldId::MaxNumSeqs => {
            let opts = [1usize, 2, 4, 8, 16];
            let cur = opts.iter().position(|&o| o == cfg.max_num_seqs).unwrap_or(2);
            cfg.max_num_seqs = opts[cycle_index(cur, opts.len(), delta)];
        }
        FieldId::MaxSeqLen => {
            let opts: &[usize] = match (cfg.mode, cfg.model.family) {
                (RunMode::Serve, ModelFamilyKind::Qwen4) => &[0, 4096, 8192, 16384],
                (RunMode::Serve, _) => &[0, 4096, 8192, 16384, 32768, 65536, 131072],
                (_, ModelFamilyKind::Qwen4) => &[2048, 4096, 8192, 16384],
                _ => &[2048, 4096, 8192, 16384, 32768],
            };
            let cur = opts.iter().position(|&o| o == cfg.max_seq_len).unwrap_or(0);
            cfg.max_seq_len = opts[cycle_index(cur, opts.len(), delta)];
        }
        FieldId::GpuMemUtil => {
            let opts = [0.80, 0.85, 0.90, 0.95];
            let cur = opts
                .iter()
                .position(|&o| (o - cfg.gpu_memory_utilization).abs() < 1e-3)
                .unwrap_or(2);
            cfg.gpu_memory_utilization = opts[cycle_index(cur, opts.len(), delta)];
        }
        FieldId::Profiler => {
            let opts = ["off", "counters", "sampled", "trace"];
            let cur = opts.iter().position(|&o| o == cfg.profiler).unwrap_or(0);
            cfg.profiler = opts[cycle_index(cur, opts.len(), delta)].to_string();
        }
        FieldId::Sandbox => {
            let opts = ["auto", "strict", "off"];
            let cur = opts.iter().position(|&o| o == cfg.sandbox).unwrap_or(0);
            cfg.sandbox = opts[cycle_index(cur, opts.len(), delta)].to_string();
        }
        FieldId::MaxTokens => {
            let opts = [128usize, 256, 512, 1024, 2048, 4096];
            let cur = opts.iter().position(|&o| o == cfg.max_tokens).unwrap_or(2);
            cfg.max_tokens = opts[cycle_index(cur, opts.len(), delta)];
        }
        FieldId::Temperature => {
            let opts = [0.0f32, 0.2, 0.5, 0.7, 1.0];
            let cur = opts
                .iter()
                .position(|&o| (o - cfg.temperature).abs() < 1e-3)
                .unwrap_or(0);
            cfg.temperature = opts[cycle_index(cur, opts.len(), delta)];
        }
        FieldId::DecodeTokens => {
            let opts = [64usize, 128, 256, 512];
            let cur = opts.iter().position(|&o| o == cfg.decode_tokens).unwrap_or(1);
            cfg.decode_tokens = opts[cycle_index(cur, opts.len(), delta)];
        }
        FieldId::Device => {
            let opts = [0i32, 1, 2, 3];
            let cur = opts.iter().position(|&o| o == cfg.device).unwrap_or(0);
            cfg.device = opts[cycle_index(cur, opts.len(), delta)];
        }
        _ => {}
    }
}

fn edit_field_inline(
    term: &TermGuard,
    pal: &Palette,
    header: &str,
    cfg: &mut LaunchConfig,
    id: FieldId,
) -> Result<Option<String>, String> {
    match id {
        FieldId::Host => {
            if let Some(v) = prompt_inline_text(
                term,
                pal,
                header,
                "Bind Host",
                "IP address to listen on (e.g. 0.0.0.0 for all interfaces, or 127.0.0.1 for local only):",
                &cfg.host,
                None,
            )
            .map_err(|e| e.to_string())?
            {
                let t = v.trim();
                if !t.is_empty() {
                    cfg.host = t.to_string();
                }
            }
        }
        FieldId::Port => {
            if let Some(v) = prompt_inline_text(
                term,
                pal,
                header,
                "Listen Port",
                "TCP port for OpenAI API and /dashboard (1..65535):",
                &cfg.port.to_string(),
                None,
            )
            .map_err(|e| e.to_string())?
            {
                match v.trim().parse::<u16>() {
                    Ok(p) if p > 0 => cfg.port = p,
                    _ => return Ok(Some(format!("Invalid port '{}', keeping {}", v.trim(), cfg.port))),
                }
            }
        }
        FieldId::ServedModelName => {
            if let Some(v) = prompt_inline_text(
                term,
                pal,
                header,
                "Served Model ID",
                "Advertised model name in /v1/models (leave empty for family default):",
                &cfg.served_model_name,
                None,
            )
            .map_err(|e| e.to_string())?
            {
                cfg.served_model_name = v.trim().to_string();
            }
        }
        FieldId::Prompt => {
            if let Some(v) = prompt_inline_text(
                term,
                pal,
                header,
                "Generation Prompt",
                "Prompt text to send to the model:",
                &cfg.prompt,
                None,
            )
            .map_err(|e| e.to_string())?
            {
                if !v.trim().is_empty() {
                    cfg.prompt = v;
                }
            }
        }
        FieldId::ImagePath => {
            if let Some(v) = prompt_inline_text(
                term,
                pal,
                header,
                "Image Path or Data URI",
                "Optional local image file path or data: URI (leave empty for text-only):",
                &cfg.image_path,
                None,
            )
            .map_err(|e| e.to_string())?
            {
                cfg.image_path = v.trim().to_string();
            }
        }
        FieldId::Lora => {
            let init = cfg
                .lora_dir
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            if let Some(v) = prompt_inline_text(
                term,
                pal,
                header,
                "PEFT LoRA Adapter Directory",
                "Path to adapter directory (leave empty for none):",
                &init,
                None,
            )
            .map_err(|e| e.to_string())?
            {
                if v.trim().is_empty() {
                    cfg.lora_dir = None;
                } else {
                    let p = expand_tilde(&v);
                    if p.is_dir() {
                        cfg.lora_dir = Some(p);
                    } else {
                        return Ok(Some(format!("LoRA dir not found: {}", p.display())));
                    }
                }
            }
        }
        FieldId::JepaDir => {
            let init = cfg
                .jepa_dir
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            if let Some(v) = prompt_inline_text(
                term,
                pal,
                header,
                "Latent JEPA Head Directory",
                "Directory containing jepa_head.safetensors + jepa_config.json (leave empty for none):",
                &init,
                None,
            )
            .map_err(|e| e.to_string())?
            {
                if v.trim().is_empty() {
                    cfg.jepa_dir = None;
                } else {
                    let p = expand_tilde(&v);
                    if p.is_dir() {
                        cfg.jepa_dir = Some(p);
                    } else {
                        return Ok(Some(format!("JEPA dir not found: {}", p.display())));
                    }
                }
            }
        }
        FieldId::ReportOut => {
            if let Some(v) = prompt_inline_text(
                term,
                pal,
                header,
                "JSON Report Output Path",
                "Where to save the JSON report:",
                &cfg.report_out,
                None,
            )
            .map_err(|e| e.to_string())?
            {
                if !v.trim().is_empty() {
                    cfg.report_out = v.trim().to_string();
                }
            }
        }
        _ => {}
    }
    Ok(None)
}

fn wrap_text(s: &str, max_w: usize) -> Vec<String> {
    if max_w < 12 {
        return vec![s.to_string()];
    }
    let mut lines = Vec::new();
    let mut cur = String::new();
    for word in s.split_whitespace() {
        if cur.is_empty() {
            cur.push_str(word);
        } else if cur.chars().count() + 1 + word.chars().count() <= max_w {
            cur.push(' ');
            cur.push_str(word);
        } else {
            lines.push(cur);
            cur = word.to_string();
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use hw::{assess_model_compat, GpuInfo};
    use scanner::DiscoveredDFlash2;

    fn sample_hw_sm80() -> HardwareReport {
        HardwareReport {
            gpus: (0..4)
                .map(|_| GpuInfo {
                    name: "NVIDIA CMP 170HX".to_string(),
                    vram_total_mib: 65536,
                    vram_free_mib: 65000,
                    compute_cap: "8.0".to_string(),
                })
                .collect(),
            driver_version: Some("570.00".to_string()),
            compiled_cuda_arch: "sm_80".to_string(),
            ram_total_gib: 256.0,
            ram_avail_gib: 200.0,
            cpu_threads: 32,
            sandbox_label: "Landlock+Seccomp".to_string(),
        }
    }

    #[test]
    fn glm5_launch_config_selects_dflash2_and_builds_serve_cmd() {
        let hw = sample_hw_sm80();
        let model = DiscoveredModel {
            path: PathBuf::from("/models/GLM-5.3-Flash-W4A16-MTP"),
            name: "GLM-5.3-Flash-W4A16-MTP".to_string(),
            family: ModelFamilyKind::Glm5,
            disk_size_bytes: 190_000_000_000,
            has_vision: true,
            has_native_mtp: false,
            quant_label: "W4A16".to_string(),
            num_layers: 45,
            num_experts: 288,
            compat: assess_model_compat(&hw, ModelFamilyKind::Glm5, 177.7),
        };
        let scan = ScanResult {
            models: vec![model.clone()],
            dflash2_drafters: vec![DiscoveredDFlash2 {
                path: PathBuf::from("/models/GLM-5.3-Flash-DFlash2"),
                name: "GLM-5.3-Flash-DFlash2".to_string(),
                target_family: Some(ModelFamilyKind::Glm5),
                block_size: 8,
                disk_size_bytes: 2_340_000_000,
            }],
            loras: vec![],
            jepa_heads: vec![],
            dirs_visited: 1,
            elapsed_ms: 5,
        };
        let cfg = LaunchConfig::new(model, RunMode::Serve, &hw, &scan);
        assert!(matches!(cfg.active_drafter(), DrafterChoice::Dflash2 { .. }));
        let cli = cfg.to_cli_command();
        assert!(cli.contains("breadgin serve"));
        assert!(cli.contains("--model-dir /models/GLM-5.3-Flash-W4A16-MTP"));
        assert!(cli.contains("--dflash2-dir /models/GLM-5.3-Flash-DFlash2"));
        assert!(matches!(cfg.to_cmd(), Cmd::Serve { no_dflash2: false, .. }));
    }

    #[test]
    fn qwen4_launch_config_defaults_to_mtp_k2_and_no_vision() {
        let hw = sample_hw_sm80();
        let model = DiscoveredModel {
            path: PathBuf::from("/models/Qwen4-35B-A3B-GPTQ-Int4"),
            name: "Qwen4-35B-A3B-GPTQ-Int4".to_string(),
            family: ModelFamilyKind::Qwen4,
            disk_size_bytes: 46_000_000_000,
            has_vision: false,
            has_native_mtp: true,
            quant_label: "W4A16".to_string(),
            num_layers: 40,
            num_experts: 256,
            compat: assess_model_compat(&hw, ModelFamilyKind::Qwen4, 43.0),
        };
        let scan = ScanResult {
            models: vec![model.clone()],
            dflash2_drafters: vec![],
            loras: vec![],
            jepa_heads: vec![],
            dirs_visited: 1,
            elapsed_ms: 2,
        };
        let cfg = LaunchConfig::new(model, RunMode::Serve, &hw, &scan);
        assert_eq!(cfg.active_drafter(), &DrafterChoice::Mtp { k: 2 });
        assert!(!cfg.enable_vision);
        let cli = cfg.to_cli_command();
        assert!(cli.contains("--drafter mtp --mtp-k 2"));
        assert!(cli.contains("--no-vision"));
    }
}
