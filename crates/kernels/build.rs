use std::path::{Path, PathBuf};
use std::process::Command;

fn detect_cuda_home() -> PathBuf {
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(val) = std::env::var(var) {
            let p = PathBuf::from(&val);
            if p.join("bin/nvcc").is_file() {
                return p;
            }
        }
    }
    if let Ok(out) = Command::new("which").arg("nvcc").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if let Ok(canon) = std::fs::canonicalize(&s) {
                if let Some(root) = canon.parent().and_then(|p| p.parent()) {
                    return root.to_path_buf();
                }
            }
        }
    }
    let default_link = PathBuf::from("/usr/local/cuda");
    if default_link.join("bin/nvcc").is_file() {
        return default_link;
    }
    if let Ok(entries) = std::fs::read_dir("/usr/local") {
        let mut candidates: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with("cuda-"))
                    .unwrap_or(false)
                    && p.join("bin/nvcc").is_file()
            })
            .collect();
        candidates.sort();
        if let Some(last) = candidates.pop() {
            return last;
        }
    }
    panic!(
        "CUDA toolkit (nvcc) not found. Install CUDA Toolkit 12.x/13.x or set CUDA_HOME=/usr/local/cuda."
    );
}

fn find_cuda_lib_dirs(cuda_home: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for rel in ["lib64", "targets/x86_64-linux/lib", "lib"] {
        let p = cuda_home.join(rel);
        if p.is_dir() {
            dirs.push(p);
        }
    }
    dirs
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let cuda_dir = manifest_dir.join("../../cuda").canonicalize().unwrap();
    let cuda_home = detect_cuda_home();
    let cuda_arch = std::env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_80".to_string());
    let lib_name = format!("breadgin_{}", cuda_arch.replace('_', ""));

    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rustc-env=BREADGIN_COMPILED_CUDA_ARCH={}", cuda_arch);
    // GOTCHA: rerun-if-changed keys on the static archive file. A `git
    // checkout` of an older/newer commit may not change the archive's mtime
    // (or may change source without touching it), leaving a STALE binary that
    // silently runs old kernels/code. After ANY git checkout in this repo,
    // force a rebuild: `touch cuda/breadgin_kernels.cu crates/kernels/src/lib.rs
    // crates/engine/src/lib.rs` (or `cargo clean -p breadgin-kernels -p breadgin-engine`).
    println!("cargo:rerun-if-changed={}", cuda_dir.join("breadgin_kernels.cu").display());
    println!("cargo:rerun-if-changed={}", cuda_dir.join("nemochonk_kernels.cu").display());
    println!("cargo:rerun-if-changed={}", cuda_dir.join("dory2_kernels.cu").display());
    println!("cargo:rerun-if-changed={}", cuda_dir.join("breadgin_kernels.h").display());
    println!("cargo:rerun-if-changed={}", cuda_dir.join("Makefile").display());
    println!("cargo:rerun-if-changed={}", cuda_dir.join(format!("lib{}.a", lib_name)).display());

    let status = Command::new("make")
        .arg("-C")
        .arg(&cuda_dir)
        .arg(format!("CUDA_HOME={}", cuda_home.display()))
        .arg(format!("CUDA_ARCH={}", cuda_arch))
        .arg("all")
        .status()
        .expect("failed to execute make for native CUDA kernels");
    if !status.success() {
        panic!(
            "make failed for native {} CUDA kernels (or cuobjdump ELF verification failed)",
            cuda_arch
        );
    }

    println!("cargo:rustc-link-search=native={}", cuda_dir.display());
    for lib_dir in find_cuda_lib_dirs(&cuda_home) {
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
    }
    println!("cargo:rustc-link-lib=static={}", lib_name);
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
