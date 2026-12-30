//! NVIDIA Nemotron-Labs Dory 2.0-4B (`dory2`) native inference engine modules.
//!
//! Pure dense BF16 looped hybrid architecture:
//! - 14 input layers + 24 shared recurrent layers (looped `k ∈ 1..=4` times) + 14 output layers
//! - 23 Gated DeltaProduct (GDP, 3-Householder) + 23 ReLU² MLP + 6 dense GQA NoPE attention layers
//! - Loads both HuggingFace Safetensors (`Dory2.0-4B-BF16`) and GGUF v3 (`Dory2.0-4B-BF16.gguf`)

pub mod chat;
pub mod config;
pub mod cpu_oracle;
pub mod lora;
pub mod model;
pub mod pool;
pub mod trainer;
pub mod weights;
