//! Transformer module: Llama-style model implementation for CPU inference.
//!
//! ## Components
//!
//! - `model` — `LlamaModel` loads GGUF weights and wires transformer layers
//! - `layer` — `TransformerLayer` with attention, FFN, RMSNorm
//! - `linear` — `Linear` layer for matrix multiplication
//! - `rms_norm` — RMS normalization
//! - `rope` — Rotary positional embeddings
//! - `sampling` — Token sampling (temperature, top-p, top-k)
//! - `tokenizer` — GGUF tokenizer integration with multi-backend support
//! - `kv_cache` — KV cache for autoregressive generation
//!
//! ## Inference Flow
//!
//! ```text
//! GGUF file → LlamaModel::load_gguf() → forward(token, pos) → logits → sample() → next_token
//! ```

pub mod gated_deltanet;
pub mod hybrid_block;
pub mod kv_cache;
pub mod layer;
pub mod linear;
pub mod model;
pub mod qwen35_attn;
pub mod qwen35_deltanet;
pub mod qwen35_gdn;
pub mod qwen35_native;
pub mod qwen4exp_attn;
pub mod qwen4exp_gdn;
pub mod qwen4exp_gguf;
pub mod qwen4exp_hc;
pub mod qwen4exp_model;
pub mod qwen4exp_moe;
pub mod qwen4exp_native;
pub mod qwen4exp_ple;
pub mod rms_norm;
pub mod rope;
pub mod sampling;
pub mod tokenizer;

pub use hybrid_block::{AttentionType, HybridBlock, HybridDeltaNetConfig, QwenHybridDeltaNetLayer};
pub use kv_cache::LayerKvCache;
pub use model::{LlamaConfig, LlamaModel, ModelArch};
pub use sampling::{SamplingConfig, argmax, sample};
pub use tokenizer::{
    GgufTokenizerConfig, PestiTokenizer, TokenizerBackend, load_tokenizer_from_gguf,
    load_tokenizer_from_hf_dir,
};
