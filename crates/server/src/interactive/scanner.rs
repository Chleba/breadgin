//! Fast disk scanner for BreadGin-compatible models (GLM-5.3-Flash,
//! Qwen4-35B-A3B, NemoChonk-Nano-95B) and companion add-ons (DFlash2 drafters,
//! PEFT LoRA adapters, Latent JEPA heads).

use crate::interactive::hw::{assess_model_compat, CompatAssessment, HardwareReport, ModelFamilyKind};
use breadgin_engine::dflash2::DFlash2Config;
use breadgin_engine::models::probe_model_dir;
use breadgin_engine::nemochonk::lora::PeftAdapterConfig;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub path: PathBuf,
    pub name: String,
    pub family: ModelFamilyKind,
    pub disk_size_bytes: u64,
    pub has_vision: bool,
    pub has_native_mtp: bool,
    pub quant_label: String,
    pub num_layers: usize,
    pub num_experts: usize,
    pub compat: CompatAssessment,
}

impl DiscoveredModel {
    pub fn disk_gib(&self) -> f64 {
        self.disk_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }
}

#[derive(Debug, Clone)]
pub struct DiscoveredDFlash2 {
    pub path: PathBuf,
    pub name: String,
    pub target_family: Option<ModelFamilyKind>,
    pub block_size: usize,
    pub disk_size_bytes: u64,
}

impl DiscoveredDFlash2 {
    pub fn matches_family(&self, family: ModelFamilyKind) -> bool {
        self.target_family.map(|f| f == family).unwrap_or(true)
    }
}

#[derive(Debug, Clone)]
pub struct DiscoveredLora {
    pub path: PathBuf,
    pub name: String,
    pub rank: usize,
    pub alpha: f32,
}

#[derive(Debug, Clone)]
pub struct DiscoveredJepa {
    pub path: PathBuf,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct ScanResult {
    pub models: Vec<DiscoveredModel>,
    pub dflash2_drafters: Vec<DiscoveredDFlash2>,
    pub loras: Vec<DiscoveredLora>,
    pub jepa_heads: Vec<DiscoveredJepa>,
    pub dirs_visited: usize,
    pub elapsed_ms: u64,
}

impl ScanResult {
    pub fn dflash2_for(&self, family: ModelFamilyKind) -> Vec<&DiscoveredDFlash2> {
        self.dflash2_drafters
            .iter()
            .filter(|d| d.matches_family(family))
            .collect()
    }
}

/// Directories skipped during recursive traversal so scanning stays sub-second.
const SKIP_DIR_NAMES: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "target",
    "crates",
    "cuda",
    "docs",
    "notes",
    "evidence",
    "tools",
    "assets",
    ".playwright-cli",
    "site-packages",
    "dist-packages",
    "blobs",
    "refs",
    ".no_exist",
    "lost+found",
];

/// Build the default list of search roots (with max recursion depth per root).
pub fn default_search_roots(extra_dirs: &[PathBuf]) -> Vec<(PathBuf, usize)> {
    let mut roots: Vec<(PathBuf, usize)> = Vec::new();

    // 1. User-supplied --search-dir paths get generous depth.
    for d in extra_dirs {
        roots.push((d.clone(), 5));
    }

    // 2. Environment variables pointing directly at model or cache locations.
    for var in [
        "BREADGIN_MODEL_DIR",
        "BREADGIN_MODELS_DIR",
        "BREADGIN_DFLASH2_DIR",
        "NEMOCHONK_LORA_DIR",
        "NEMOCHONK_JEPA_DIR",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
    ] {
        if let Ok(val) = std::env::var(var) {
            if !val.trim().is_empty() {
                roots.push((PathBuf::from(val.trim()), 5));
            }
        }
    }

    // 3. Relative to current working directory.
    if let Ok(cwd) = std::env::current_dir() {
        roots.push((cwd.join("models"), 4));
        if let Some(parent) = cwd.parent() {
            roots.push((parent.join("models"), 4));
        }
    }

    // 4. Home directory common model folders + HuggingFace hub cache +
    //    well-known artifact subfolders inside top-level project dirs (e.g. ~/proj/models, ~/proj/checkpoints, ~/proj/hf).
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(home);
        let artifact_subs = ["models", "Models", "weights", "llm", "checkpoints", "loras", "jepa", "hf"];
        for sub in artifact_subs {
            roots.push((h.join(sub), 4));
        }
        roots.push((h.join(".cache/huggingface/hub"), 4));
        if let Ok(rd) = fs::read_dir(&h) {
            for entry in rd.flatten() {
                let p = entry.path();
                if !p.is_dir() {
                    continue;
                }
                let Some(name) = entry.file_name().to_str().map(|s| s.to_string()) else {
                    continue;
                };
                if name.starts_with('.') || SKIP_DIR_NAMES.contains(&name.as_str()) {
                    continue;
                }
                for sub in artifact_subs {
                    let cand = p.join(sub);
                    if cand.is_dir() {
                        roots.push((cand, 4));
                    }
                }
            }
        }
        // Shallow check directly under $HOME for e.g. ~/GLM-5.3-Flash-...
        roots.push((h, 2));
    }

    // 5. Common Linux storage / mount locations.
    for sys in [
        "/models",
        "/data/models",
        "/data",
        "/mnt",
        "/srv/models",
        "/opt/models",
        "/workspace/models",
    ] {
        roots.push((PathBuf::from(sys), 4));
    }

    // Filter to existing directories and deduplicate by canonical path,
    // keeping the deepest requested depth for any duplicate root.
    let mut seen: Vec<(PathBuf, usize)> = Vec::new();
    for (p, depth) in roots {
        if !p.is_dir() {
            continue;
        }
        let canon = fs::canonicalize(&p).unwrap_or(p);
        if let Some(existing) = seen.iter_mut().find(|(ep, _)| ep == &canon) {
            existing.1 = existing.1.max(depth);
        } else {
            seen.push((canon, depth));
        }
    }
    seen
}

/// Scan default + extra directories for compatible BreadGin models and add-ons.
pub fn scan_disk(extra_dirs: &[PathBuf], hw: &HardwareReport) -> ScanResult {
    let t0 = Instant::now();
    let roots = default_search_roots(extra_dirs);

    let mut visited_canon: HashSet<PathBuf> = HashSet::new();
    let mut models: Vec<DiscoveredModel> = Vec::new();
    let mut dflash2_drafters: Vec<DiscoveredDFlash2> = Vec::new();
    let mut loras: Vec<DiscoveredLora> = Vec::new();
    let mut jepa_heads: Vec<DiscoveredJepa> = Vec::new();

    let mut seen_models: HashSet<PathBuf> = HashSet::new();
    let mut seen_df: HashSet<PathBuf> = HashSet::new();
    let mut seen_lora: HashSet<PathBuf> = HashSet::new();
    let mut seen_jepa: HashSet<PathBuf> = HashSet::new();

    let mut dirs_visited = 0usize;
    let deadline = Instant::now() + Duration::from_secs(4);
    let max_dirs = 6000usize;

    for (root, max_depth) in roots {
        let mut stack: Vec<(PathBuf, usize)> = vec![(root, 0)];
        while let Some((dir, depth)) = stack.pop() {
            if dirs_visited >= max_dirs || Instant::now() > deadline {
                break;
            }
            let canon = match fs::canonicalize(&dir) {
                Ok(c) => c,
                Err(_) => continue,
            };
            if !visited_canon.insert(canon.clone()) {
                continue;
            }
            dirs_visited += 1;

            let mut classified_as_artifact = false;

            if let Some(m) = inspect_model_dir(&canon, hw) {
                if seen_models.insert(canon.clone()) {
                    models.push(m);
                }
                classified_as_artifact = true;
            } else if let Some(df) = inspect_dflash2_dir(&canon) {
                if seen_df.insert(canon.clone()) {
                    dflash2_drafters.push(df);
                }
                classified_as_artifact = true;
            } else if let Some(l) = inspect_lora_dir(&canon) {
                if seen_lora.insert(canon.clone()) {
                    loras.push(l);
                }
                classified_as_artifact = true;
            } else if let Some(j) = inspect_jepa_dir(&canon) {
                if seen_jepa.insert(canon.clone()) {
                    jepa_heads.push(j);
                }
                classified_as_artifact = true;
            }

            if depth >= max_depth {
                continue;
            }

            let Ok(rd) = fs::read_dir(&canon) else {
                continue;
            };
            for entry in rd.flatten() {
                let Ok(ft) = entry.file_type() else {
                    continue;
                };
                // Follow symlinks too (common for HF snapshots / model links),
                // guarded by `visited_canon`.
                let p = entry.path();
                let is_dir = ft.is_dir() || (ft.is_symlink() && p.is_dir());
                if !is_dir {
                    continue;
                }
                let Some(name) = entry.file_name().to_str().map(|s| s.to_string()) else {
                    continue;
                };
                if should_skip_dir(&name, classified_as_artifact) {
                    continue;
                }
                stack.push((p, depth + 1));
            }
        }
    }

    // Sort models: best hardware compatibility first, then name.
    models.sort_by(|a, b| {
        a.compat
            .level
            .cmp(&b.compat.level)
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    dflash2_drafters.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    loras.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    jepa_heads.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));

    ScanResult {
        models,
        dflash2_drafters,
        loras,
        jepa_heads,
        dirs_visited,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    }
}

fn should_skip_dir(name: &str, inside_artifact: bool) -> bool {
    if name.starts_with('.') {
        // Allow descending into ~/.cache only if not already inside a model dir.
        return !(name == ".cache" && !inside_artifact);
    }
    if SKIP_DIR_NAMES.contains(&name) {
        return true;
    }
    if inside_artifact {
        // Inside an already-identified model dir, only peek into companion subdirs
        // (e.g. a LoRA or JEPA head nested alongside the base checkpoint).
        let lower = name.to_ascii_lowercase();
        let interesting = lower.contains("lora")
            || lower.contains("jepa")
            || lower.contains("adapter")
            || lower.contains("dflash");
        return !interesting;
    }
    false
}

/// Produce a clean display name for a model/add-on directory (handles HuggingFace
/// `models--org--name/snapshots/<hash>` and generic nested `.../final/lora` names cleanly).
pub fn friendly_dir_name(dir: &Path) -> String {
    if let Some(parent) = dir.parent() {
        if parent.file_name().and_then(|n| n.to_str()) == Some("snapshots") {
            if let Some(repo_dir) = parent.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()) {
                if let Some(stripped) = repo_dir.strip_prefix("models--") {
                    return stripped.replace("--", "/");
                }
            }
        }
    }
    let base = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if matches!(base, "lora" | "adapter" | "jepa" | "final") {
        // Include 1-2 meaningful parent folder names so e.g. `v3_1_jepa_soup/lora`
        // or `v3_1_jepa_distill/final/lora` are distinct in the UI.
        let mut parts: Vec<&str> = vec![base];
        let mut cur = dir.parent();
        while let Some(p) = cur {
            if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                parts.push(n);
                if !matches!(n, "final" | "lora" | "adapter") && !n.starts_with("step_") {
                    break;
                }
                if parts.len() >= 3 {
                    break;
                }
            }
            cur = p.parent();
        }
        parts.reverse();
        return parts.join("/");
    }
    if !base.is_empty() {
        base.to_string()
    } else {
        dir.display().to_string()
    }
}

/// Shorten a path by replacing `$HOME` with `~`.
pub fn shorten_path(p: &Path) -> String {
    if let Ok(home) = std::env::var("HOME") {
        let hp = PathBuf::from(&home);
        if let Ok(rel) = p.strip_prefix(&hp) {
            return format!("~/{}", rel.display());
        }
    }
    p.display().to_string()
}

/// Inspect a single directory to see if it is a valid, weight-bearing BreadGin
/// base model checkpoint. Used both by the disk scanner and manual path entry.
pub fn inspect_model_dir(dir: &Path, hw: &HardwareReport) -> Option<DiscoveredModel> {
    if !dir.is_dir() {
        return None;
    }
    let disk_size_bytes = sum_safetensors_bytes(dir);
    if disk_size_bytes == 0 {
        return None;
    }
    let probe = probe_model_dir(dir)?;
    let family = match probe.family_id {
        "glm5" => ModelFamilyKind::Glm5,
        "qwen4" => ModelFamilyKind::Qwen4,
        "nemochonk" => ModelFamilyKind::NemoChonk,
        _ => return None,
    };
    let disk_gib = disk_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let compat = assess_model_compat(hw, family, disk_gib);
    Some(DiscoveredModel {
        path: dir.to_path_buf(),
        name: friendly_dir_name(dir),
        family,
        disk_size_bytes,
        has_vision: probe.has_vision,
        has_native_mtp: probe.has_native_mtp,
        quant_label: probe.quant_label,
        num_layers: probe.num_layers,
        num_experts: probe.num_experts,
        compat,
    })
}

/// Inspect a directory to see if it is a DFlash2 speculative drafter.
pub fn inspect_dflash2_dir(dir: &Path) -> Option<DiscoveredDFlash2> {
    let cfg_path = dir.join("config.json");
    let wt_path = dir.join("model.safetensors");
    if !cfg_path.is_file() || !wt_path.is_file() {
        return None;
    }
    let txt = fs::read_to_string(&cfg_path).ok()?;
    let cfg: DFlash2Config = serde_json::from_str(&txt).ok()?;
    let target_family = if cfg.hidden_size == 4096 {
        Some(ModelFamilyKind::Glm5)
    } else if cfg.hidden_size == 2048 && cfg.vocab_size >= 200_000 {
        Some(ModelFamilyKind::Qwen4)
    } else {
        None
    };
    let disk_size_bytes = fs::metadata(&wt_path).map(|m| m.len()).unwrap_or(0);
    Some(DiscoveredDFlash2 {
        path: dir.to_path_buf(),
        name: friendly_dir_name(dir),
        target_family,
        block_size: cfg.dflash_config.block_size,
        disk_size_bytes,
    })
}

/// Inspect a directory to see if it is a HuggingFace PEFT LoRA adapter.
pub fn inspect_lora_dir(dir: &Path) -> Option<DiscoveredLora> {
    let cfg_path = dir.join("adapter_config.json");
    let st_path = dir.join("adapter_model.safetensors");
    if !cfg_path.is_file() || !st_path.is_file() {
        return None;
    }
    let txt = fs::read_to_string(&cfg_path).ok()?;
    let cfg: PeftAdapterConfig = serde_json::from_str(&txt).ok()?;
    if !cfg.peft_type.eq_ignore_ascii_case("LORA") {
        return None;
    }
    Some(DiscoveredLora {
        path: dir.to_path_buf(),
        name: friendly_dir_name(dir),
        rank: cfg.r,
        alpha: cfg.lora_alpha,
    })
}

/// Inspect a directory to see if it is a NemoChonk Latent JEPA head directory.
pub fn inspect_jepa_dir(dir: &Path) -> Option<DiscoveredJepa> {
    let wt_path = dir.join("jepa_head.safetensors");
    let cfg_path = dir.join("jepa_config.json");
    if !wt_path.is_file() || !cfg_path.is_file() {
        return None;
    }
    Some(DiscoveredJepa {
        path: dir.to_path_buf(),
        name: friendly_dir_name(dir),
    })
}

fn sum_safetensors_bytes(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            if let Ok(md) = fs::metadata(&p) {
                if md.is_file() {
                    total = total.saturating_add(md.len());
                }
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("breadgin_scan_test_{}_{}", tag, nanos));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn friendly_name_handles_hf_snapshot_layout() {
        let p = Path::new("/home/user/.cache/huggingface/hub/models--canada-quant--GLM-5.3-Flash-W4A16-MTP/snapshots/abc1234");
        assert_eq!(friendly_dir_name(p), "canada-quant/GLM-5.3-Flash-W4A16-MTP");
    }

    #[test]
    fn detects_dflash2_lora_and_jepa_addons() {
        let root = tmp_dir("addons");

        let df_dir = root.join("GLM-DFlash2");
        fs::create_dir_all(&df_dir).unwrap();
        fs::write(
            df_dir.join("config.json"),
            r#"{
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": 5,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "rms_norm_eps": 1e-5,
                "sliding_window": 4096,
                "vocab_size": 154880,
                "dflash_config": {
                    "block_size": 8,
                    "conv_group_size": 2,
                    "conv_kernel_size": 2,
                    "mask_token_id": 1,
                    "selector_rank": 256,
                    "selector_top_k": 32,
                    "target_layer_ids": [5, 14, 24, 33, 42]
                }
            }"#,
        )
        .unwrap();
        fs::write(df_dir.join("model.safetensors"), vec![0u8; 64]).unwrap();

        let lora_dir = root.join("my-lora");
        fs::create_dir_all(&lora_dir).unwrap();
        fs::write(
            lora_dir.join("adapter_config.json"),
            r#"{"peft_type": "LORA", "r": 16, "lora_alpha": 32.0}"#,
        )
        .unwrap();
        fs::write(lora_dir.join("adapter_model.safetensors"), vec![0u8; 32]).unwrap();

        let jepa_dir = root.join("my-jepa");
        fs::create_dir_all(&jepa_dir).unwrap();
        fs::write(jepa_dir.join("jepa_config.json"), r#"{"hidden_size": 3072}"#).unwrap();
        fs::write(jepa_dir.join("jepa_head.safetensors"), vec![0u8; 32]).unwrap();

        let df = inspect_dflash2_dir(&df_dir).expect("dflash2 detected");
        assert_eq!(df.target_family, Some(ModelFamilyKind::Glm5));
        assert_eq!(df.block_size, 8);

        let lora = inspect_lora_dir(&lora_dir).expect("lora detected");
        assert_eq!(lora.rank, 16);

        let jepa = inspect_jepa_dir(&jepa_dir).expect("jepa detected");
        assert_eq!(jepa.name, "my-jepa");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn skips_config_only_dirs_without_weights() {
        let root = tmp_dir("noweights");
        fs::write(root.join("config.json"), r#"{"architectures": ["Glm5"]}"#).unwrap();
        let hw = HardwareReport::probe();
        assert!(inspect_model_dir(&root, &hw).is_none());
        let _ = fs::remove_dir_all(&root);
    }
}
