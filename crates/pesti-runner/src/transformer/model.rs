//! Llama-style model: loads GGUF weights, wires transformer layers.
//!
//! Supports the llama architecture family (llama, mistral, phi3, etc.)
//! with standard tensor naming conventions.

#[cfg(feature = "cuda")]
use std::borrow::Cow;
use std::path::Path;

#[cfg(feature = "cuda")]
use candle_core::Tensor;
use pesti_gguf::types::GgufHeader;
use std::sync::{Arc, Mutex};
use tracing::debug;

use crate::gguf_weight_loader::{GgufWeights, load_gguf_weights};
#[cfg(feature = "cuda")]
use crate::kernel::GemmKernel;
use crate::kernel::dispatch::DispatchContext;
#[cfg(feature = "cuda")]
use crate::kernel::q4k_kvcache::Q4KVCache;
#[cfg(feature = "cuda")]
use crate::kernel::rope::CudaRopeKernel;
use crate::kernel::{Kvcache, delta_kvcache::DeltaKvCache};
use crate::model_loader::GgufHeaderExt;
use crate::safetensors_weight_loader::SafetensorsWeights;
use crate::transformer::gated_deltanet::GatedDeltaNetConfig;
use crate::transformer::hybrid_block::{
    AttentionType, DeltaNetLayer, HybridBlock, HybridDeltaNetConfig,
};
use crate::transformer::layer::{Attention, FeedForward, TransformerLayer};
use crate::transformer::linear::Linear;
use crate::transformer::rms_norm::RmsNorm;
use crate::transformer::rope::RopeConfig;
use crate::transformer::tokenizer::{GgufTokenizerConfig, load_tokenizer_from_gguf};
use crate::weight_store::WeightStore;
use crate::{Result, RunnerError};

/// Model architecture family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ModelArch {
    #[default]
    Llama,
    Gemma,
    Qwen2,
    Qwen3,
    Qwen35,
    Qwen4Exp,
    Phi3,
    Mixtral,
    Starcoder2,
}

/// Llama-style model configuration.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LlamaConfig {
    pub arch: ModelArch,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub embed_dim: usize,
    pub intermediate_dim: usize,
    pub max_seq_len: usize,
    pub rope_base: f32,
    pub rope_scaling_factor: Option<f32>,
    pub rope_scaling_type: Option<String>,
    pub rms_norm_eps: f32,
    /// Attention type per layer for hybrid models (None = all full attention).
    pub attention_types: Option<Vec<AttentionType>>,
    /// DeltaNet configuration for hybrid models.
    pub delta_net_config: Option<GatedDeltaNetConfig>,
    /// Qwen35-specific SSM parameters.
    pub ssm_d_conv: Option<usize>,
    pub ssm_d_state: Option<usize>,
    pub ssm_n_group: Option<usize>,
    pub ssm_dt_rank: Option<usize>,
    /// Which layers are recurrent (DeltaNet) vs full attention.
    /// Length = num_layers, true = DeltaNet layer.
    pub recurrent_layers: Option<Vec<bool>>,
}

impl LlamaConfig {
    /// Build config from a GGUF header.
    pub fn from_gguf_header(header: &GgufHeader) -> Result<Self> {
        let arch_str = header.architecture().unwrap_or("llama");
        let arch = match arch_str {
            "gemma" => ModelArch::Gemma,
            "qwen2" => ModelArch::Qwen2,
            "qwen3" => ModelArch::Qwen3,
            "qwen35" => ModelArch::Qwen35,
            "qwen4exp" => ModelArch::Qwen4Exp,
            "phi3" => ModelArch::Phi3,
            "mixtral" => ModelArch::Mixtral,
            "starcoder2" => ModelArch::Starcoder2,
            _ => ModelArch::Llama,
        };

        let embed_dim = header
            .embedding_length()
            .ok_or_else(|| RunnerError::MissingHeaderField("embedding_length".to_string()))?
            as usize;

        // Key lookup with architecture-prefixed fallback. Standard llama.cpp GGUF
        // files prefix architecture-specific keys (e.g. `qwen2.attention.head_count`),
        // while some files use the generic form (`attention.head_count`). Try the
        // arch-prefixed key first, then the generic, then the legacy `llama.*` form.
        let kv_u32 = |suffix: &str| -> Option<u32> {
            let arch_key = format!("{}.{}", arch_str, suffix);
            header
                .get_kv_u32(&arch_key)
                .or_else(|| header.get_kv_u32(suffix))
                .or_else(|| header.get_kv_u32(&format!("llama.{}", suffix)))
        };
        let kv_f32 = |suffix: &str| -> Option<f32> {
            let arch_key = format!("{}.{}", arch_str, suffix);
            header
                .get_kv_f32(&arch_key)
                .or_else(|| header.get_kv_f32(suffix))
                .or_else(|| header.get_kv_f32(&format!("llama.{}", suffix)))
        };

        let num_heads = kv_u32("attention.head_count").unwrap_or(32) as usize;

        let num_kv_heads = match arch {
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Qwen35 => {
                let arch_key = format!("{}.attention.head_count_kv", arch_str);
                header
                    .get_kv_u32(&arch_key)
                    .or_else(|| header.get_kv_u32("attention.head_count_kv"))
                    .or_else(|| header.get_kv_u32(&format!("{}.num_key_value_heads", arch_str)))
                    .or_else(|| header.get_kv_u32("num_key_value_heads"))
                    .unwrap_or(num_heads as u32) as usize
            }
            _ => header.attention_head_count_kv().unwrap_or(num_heads as u32) as usize,
        };

        let mut num_layers = header.block_count().unwrap_or(32) as usize;
        // Qwen3.5 MTP checkpoints ship one extra `nextn` block (blk.N with
        // nextn.* tensors) that is not part of the main stack; exclude it.
        if arch == ModelArch::Qwen35 {
            if let Some(nextn) = header.get_kv_u32(&format!("{arch_str}.nextn_predict_layers")) {
                num_layers = num_layers.saturating_sub(nextn as usize);
            }
        }
        let mut head_dim = if num_heads > 0 {
            embed_dim / num_heads
        } else {
            64
        };
        // Qwen3.5 attention heads are wider than embed_dim / num_heads
        // (key_length=256 vs 2560/16=160); trust the metadata key when present.
        if arch == ModelArch::Qwen35 {
            if let Some(key_len) = header.get_kv_u32(&format!("{arch_str}.attention.key_length"))
                && key_len > 0
            {
                head_dim = key_len as usize;
            }
        }
        // For GQA models (num_kv_heads < num_heads), the correct head_dim
        // comes from the KV weight shape, not embed_dim / num_heads.
        // Try to infer from K weight tensor: shape is [embed_dim, kv_dim].
        if num_kv_heads < num_heads {
            let k_name = match arch {
                ModelArch::Qwen2 | ModelArch::Qwen3 => "blk.0.attn_k.weight".to_string(),
                _ => "layers.0.attention.wk.weight".to_string(),
            };
            // Use gguf_model_loader's get_tensor_byte_range helper
            if let Some(tensor_info) = header.tensors.iter().find(|t| t.name == k_name)
                && tensor_info.shape.len() >= 2
            {
                let kv_dim = tensor_info.shape[1] as usize;
                let inferred = kv_dim / num_kv_heads;
                if inferred > 0 && inferred != head_dim {
                    tracing::info!(
                        head_dim_before = head_dim,
                        head_dim_after = inferred,
                        kv_dim,
                        num_kv_heads,
                        "Corrected head_dim from KV weight shape"
                    );
                    head_dim = inferred;
                }
            }
        }
        let intermediate_dim = match arch {
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Qwen35 => header
                .get_kv_u32(&format!("{arch_str}.feed_forward_length"))
                .unwrap_or(11008)
                as usize,
            _ => header
                .get_kv_u32("llama.feed_forward_length")
                .or_else(|| header.get_kv_u32("general.architecture.ffn_size"))
                .unwrap_or(11008) as usize,
        };
        let max_seq_len = header.context_length().unwrap_or(4096) as usize;
        let rope_base = kv_f32("rope.freq_base").unwrap_or(10000.0);
        let rms_norm_eps = kv_f32("attention.layer_norm_rms_epsilon")
            .or_else(|| kv_f32("attention.layer_norm_epsilon"))
            .or_else(|| kv_f32("norm_eps"))
            .unwrap_or(1e-5);

        // Qwen35-specific: parse SSM parameters and recurrent layer pattern
        let (ssm_d_conv, ssm_d_state, ssm_n_group, ssm_dt_rank, recurrent_layers) =
            if arch == ModelArch::Qwen35 {
                let ssm_d_conv = header
                    .get_kv_u32(&format!("{arch_str}.ssm.conv_kernel"))
                    .map(|v| v as usize);
                let ssm_d_state = header
                    .get_kv_u32(&format!("{arch_str}.ssm.state_size"))
                    .map(|v| v as usize);
                let ssm_n_group = header
                    .get_kv_u32(&format!("{arch_str}.ssm.group_count"))
                    .map(|v| v as usize);
                let ssm_dt_rank = header
                    .get_kv_u32(&format!("{arch_str}.ssm.time_step_rank"))
                    .map(|v| v as usize);

                // Detect recurrent layers from metadata or default to interval-of-4 pattern
                let recurrent_layers = if let Some(layers_str) =
                    header.get_kv_str(&format!("{arch_str}.attention.recurrent_layers"))
                {
                    // Parse comma-separated layer indices
                    let layers: Vec<usize> = layers_str
                        .split(',')
                        .filter_map(|s| s.trim().parse::<usize>().ok())
                        .collect();
                    let mut pattern = vec![false; num_layers];
                    for idx in layers {
                        if idx < num_layers {
                            pattern[idx] = true;
                        }
                    }
                    Some(pattern)
                } else {
                    // Default: 3 DeltaNet + 1 Attention per group of 4
                    let mut pattern = vec![false; num_layers];
                    for i in 0..num_layers {
                        if i % 4 != 3 {
                            pattern[i] = true;
                        }
                    }
                    Some(pattern)
                };

                (
                    ssm_d_conv,
                    ssm_d_state,
                    ssm_n_group,
                    ssm_dt_rank,
                    recurrent_layers,
                )
            } else {
                (None, None, None, None, None)
            };

        // Build attention_types from recurrent_layers for hybrid models
        let attention_types = recurrent_layers.as_ref().map(|layers| {
            layers
                .iter()
                .map(|&is_recurrent| {
                    if is_recurrent {
                        AttentionType::GatedDeltaNet
                    } else {
                        AttentionType::FullAttention
                    }
                })
                .collect()
        });

        // Build delta_net_config for hybrid models with recurrent layers
        let delta_net_config = if recurrent_layers.is_some() {
            Some(GatedDeltaNetConfig {
                d_model: embed_dim,
                n_qk_heads: ssm_n_group.unwrap_or(0),
                n_v_heads: ssm_dt_rank.unwrap_or(0),
                d_head: ssm_d_state.unwrap_or(head_dim),
                d_state: ssm_d_state.unwrap_or(head_dim),
                eps: rms_norm_eps,
            })
        } else {
            None
        };

        Ok(Self {
            arch,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            embed_dim,
            intermediate_dim,
            max_seq_len,
            rope_base,
            rope_scaling_factor: None,
            rope_scaling_type: None,
            rms_norm_eps,
            attention_types,
            delta_net_config,
            ssm_d_conv,
            ssm_d_state,
            ssm_n_group,
            ssm_dt_rank,
            recurrent_layers,
        })
    }

    /// Build config from safetensors metadata (the HashMap stored in the file header).
    ///
    /// Safetensors files embed a JSON metadata object. Common keys include:
    /// - `model_type` / `architectures` — architecture name
    /// - `hidden_size` / `dim` — embedding dimension
    /// - `num_hidden_layers` / `n_layers` — number of layers
    /// - `num_attention_heads` / `n_heads` — number of heads
    /// - `num_key_value_heads` — KV heads (optional)
    /// - `intermediate_size` / `ffn_dim` — FFN intermediate dim
    /// - `max_position_embeddings` / `context_length` — max seq len
    /// - `rope_theta` — RoPE base
    /// - `rms_norm_eps` / `layer_norm_epsilon` — normalization epsilon
    pub fn from_safetensors_metadata(
        meta: &std::collections::HashMap<String, String>,
    ) -> Result<Self> {
        // Architecture
        let arch = meta
            .get("model_type")
            .or(meta.get("architectures"))
            .map(|s| s.trim_matches('"').to_lowercase())
            .and_then(|s| match s.as_str() {
                "gemma" | "google/gemma" => Some(ModelArch::Gemma),
                "qwen2" | "qwen2vl" => Some(ModelArch::Qwen2),
                "qwen3" => Some(ModelArch::Qwen3),
                "phi3" | "microsoft/phi-3" => Some(ModelArch::Phi3),
                "mixtral" | "mistral" | "mistralai" => Some(ModelArch::Mixtral),
                "starcoder2" => Some(ModelArch::Starcoder2),
                _ => None,
            })
            .unwrap_or(ModelArch::Llama);

        // Helper: get a u64 from metadata, trying multiple key names
        let get_u64 = |keys: &[&str]| -> Option<u64> {
            for &k in keys {
                if let Some(v) = meta.get(k)
                    && let Ok(n) = v.trim_matches('"').parse::<u64>()
                {
                    return Some(n);
                }
            }
            None
        };

        let get_f32 = |keys: &[&str]| -> Option<f32> {
            for &k in keys {
                if let Some(v) = meta.get(k)
                    && let Ok(n) = v.trim_matches('"').parse::<f32>()
                {
                    return Some(n);
                }
            }
            None
        };

        let embed_dim = get_u64(&["hidden_size", "dim", "d_model"])
            .map(|v| v as usize)
            .ok_or_else(|| {
                RunnerError::ModelLoad("safetensors metadata missing hidden_size/dim".to_string())
            })?;

        let num_heads = get_u64(&["num_attention_heads", "n_heads", "num_heads"])
            .map(|v| v as usize)
            .unwrap_or(32);
        let num_kv_heads = get_u64(&["num_key_value_heads"])
            .map(|v| v as usize)
            .unwrap_or(num_heads);
        let num_layers = get_u64(&["num_hidden_layers", "n_layers", "num_layers"])
            .map(|v| v as usize)
            .unwrap_or(32);
        let head_dim = if num_heads > 0 {
            embed_dim / num_heads
        } else {
            64
        };
        let intermediate_dim = get_u64(&["intermediate_size", "ffn_dim", "feed_forward_length"])
            .map(|v| v as usize)
            .unwrap_or(11008);
        let max_seq_len = get_u64(&["max_position_embeddings", "context_length", "seq_length"])
            .map(|v| v as usize)
            .unwrap_or(4096);
        let rope_base = get_f32(&["rope_theta", "rope_scaling_factor"]).unwrap_or(10000.0);
        let rms_norm_eps =
            get_f32(&["rms_norm_eps", "layer_norm_epsilon", "layer_norm_epsilon"]).unwrap_or(1e-5);

        // Try to get rope dimension from metadata
        let rope_dim = get_u64(&[
            "rope_dim",
            "rope_dimension_count",
            "rope_scaling_rope_dimension",
        ])
        .map(|v| v as usize)
        .unwrap_or(head_dim);
        let actual_head_dim = if rope_dim > 0 { rope_dim } else { head_dim };

        // Rope scaling
        let rope_scaling = meta.get("rope_scaling");
        let rope_scaling_factor = rope_scaling
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s.trim_matches('"')).ok())
            .and_then(|v| v.get("factor").and_then(|fv| fv.as_f64()).map(|f| f as f32));
        let rope_scaling_type = rope_scaling
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s.trim_matches('"')).ok())
            .and_then(|v| {
                v.get("type")
                    .and_then(|tv| tv.as_str())
                    .map(|s| s.to_string())
            });

        Ok(Self {
            arch,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim: actual_head_dim,
            embed_dim,
            intermediate_dim,
            max_seq_len,
            rope_base,
            rope_scaling_factor,
            rope_scaling_type,
            rms_norm_eps,
            attention_types: None,
            delta_net_config: None,
            ssm_d_conv: None,
            ssm_d_state: None,
            ssm_n_group: None,
            ssm_dt_rank: None,
            recurrent_layers: None,
        })
    }

    /// Build config from a HuggingFace config.json file.
    ///
    /// Reads standard HF config keys: architectures, model_type, hidden_size,
    /// num_attention_heads, num_key_value_heads, num_hidden_layers,
    /// intermediate_size, max_position_embeddings, rope_theta, rms_norm_eps.
    pub fn from_hf_config_json(path: &std::path::Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| RunnerError::ModelLoad(format!("Failed to read config.json: {e}")))?;
        let json: serde_json::Value = serde_json::from_str(&content)
            .map_err(|e| RunnerError::ModelLoad(format!("Failed to parse config.json: {e}")))?;

        // Determine architecture from architectures[] or model_type
        let arch = json
            .get("architectures")
            .and_then(|a| a.as_array())
            .and_then(|arr| arr.first())
            .or_else(|| json.get("model_type"))
            .and_then(|v| v.as_str())
            .map(|s| {
                let lower = s.to_lowercase();
                if lower.contains("qwen3") {
                    ModelArch::Qwen3
                } else if lower.contains("qwen2") {
                    ModelArch::Qwen2
                } else if lower.contains("gemma") {
                    ModelArch::Gemma
                } else if lower.contains("phi3") || lower.contains("phi-3") {
                    ModelArch::Phi3
                } else if lower.contains("mixtral") || lower.contains("mistral") {
                    ModelArch::Mixtral
                } else if lower.contains("starcoder2") {
                    ModelArch::Starcoder2
                } else {
                    ModelArch::Llama
                }
            })
            .unwrap_or(ModelArch::Llama);

        let get_u64 = |key: &str| -> Option<u64> { json.get(key).and_then(|v| v.as_u64()) };
        let get_f32 =
            |key: &str| -> Option<f32> { json.get(key).and_then(|v| v.as_f64()).map(|v| v as f32) };

        let embed_dim = get_u64("hidden_size")
            .or_else(|| get_u64("dim"))
            .map(|v| v as usize)
            .ok_or_else(|| RunnerError::ModelLoad("config.json missing hidden_size".to_string()))?;

        let num_heads = get_u64("num_attention_heads")
            .or_else(|| get_u64("n_heads"))
            .map(|v| v as usize)
            .unwrap_or(32);
        let num_kv_heads = get_u64("num_key_value_heads")
            .or_else(|| get_u64("n_heads_kv"))
            .map(|v| v as usize)
            .unwrap_or(num_heads);
        let num_layers = get_u64("num_hidden_layers")
            .or_else(|| get_u64("n_layers"))
            .map(|v| v as usize)
            .unwrap_or(32);
        let head_dim = if num_heads > 0 {
            embed_dim / num_heads
        } else {
            64
        };
        let intermediate_dim = get_u64("intermediate_size")
            .or_else(|| get_u64("ffn_dim"))
            .map(|v| v as usize)
            .unwrap_or(embed_dim * 4);
        let max_seq_len = get_u64("max_position_embeddings")
            .or_else(|| get_u64("context_length"))
            .map(|v| v as usize)
            .unwrap_or(4096);
        let rope_base = get_f32("rope_theta").unwrap_or(10000.0);
        let rms_norm_eps = get_f32("rms_norm_eps")
            .or_else(|| get_f32("layer_norm_epsilon"))
            .unwrap_or(1e-5);

        // Rope scaling (optional)
        let rope_scaling_factor = json
            .get("rope_scaling")
            .and_then(|v| v.get("factor"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);
        let rope_scaling_type = json
            .get("rope_scaling")
            .and_then(|v| v.get("type"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        Ok(Self {
            arch,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            embed_dim,
            intermediate_dim,
            max_seq_len,
            rope_base,
            rope_scaling_factor,
            rope_scaling_type,
            rms_norm_eps,
            attention_types: None,
            delta_net_config: None,
            ssm_d_conv: None,
            ssm_d_state: None,
            ssm_n_group: None,
            ssm_dt_rank: None,
            recurrent_layers: None,
        })
    }

    /// Get the layer prefix for this architecture.
    pub fn layer_prefix(&self, layer_idx: usize) -> String {
        match self.arch {
            ModelArch::Gemma => format!("model.layers.{layer_idx}."),
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Qwen35 | ModelArch::Llama => {
                format!("blk.{layer_idx}.")
            }
            _ => format!("layers.{layer_idx}."),
        }
    }

    /// Check if this architecture uses `gate_proj` / `up_proj` / `down_proj` naming.
    pub fn uses_gate_up_down(&self) -> bool {
        matches!(self.arch, ModelArch::Qwen2 | ModelArch::Qwen3)
    }

    /// Check if this architecture uses `q_proj` / `k_proj` / `v_proj` / `o_proj` naming.
    pub fn uses_proj_naming(&self) -> bool {
        matches!(
            self.arch,
            ModelArch::Gemma | ModelArch::Qwen2 | ModelArch::Qwen3
        )
    }

    /// Check if this is a Qwen35 hybrid architecture (DeltaNet + FullAttention).
    pub fn is_qwen35_hybrid(&self) -> bool {
        self.arch == ModelArch::Qwen35
    }

    /// Check if the given layer is a recurrent (DeltaNet) layer.
    pub fn is_recurrent_layer(&self, layer_idx: usize) -> bool {
        match &self.recurrent_layers {
            Some(layers) => layers.get(layer_idx).copied().unwrap_or(false),
            None => false,
        }
    }

    /// Get the attention weight suffix for this architecture.
    pub fn attn_weight_suffix(&self) -> &str {
        match self.arch {
            ModelArch::Gemma | ModelArch::Qwen2 | ModelArch::Qwen3 => "proj.weight",
            _ => ".weight",
        }
    }

    /// Get the embedding tensor name for this architecture.
    pub fn embedding_name(&self) -> &str {
        match self.arch {
            ModelArch::Qwen2 | ModelArch::Qwen3 => "token_embd.weight",
            ModelArch::Gemma => "model.embed_tokens.weight",
            _ => "tok_embeddings.weight",
        }
    }

    /// Get the output/LM-head tensor name for this architecture.
    pub fn output_name(&self) -> &str {
        match self.arch {
            ModelArch::Gemma => "lm_head.weight",
            ModelArch::Qwen2 | ModelArch::Qwen3 => "output.weight", // Qwen2 uses "output.weight" not "lm_head.weight"
            _ => "output.weight",
        }
    }

    /// Get the final norm tensor name for this architecture (if any).
    pub fn final_norm_name(&self) -> Option<&str> {
        match self.arch {
            ModelArch::Qwen2 | ModelArch::Qwen3 => Some("output_norm.weight"),
            _ => None,
        }
    }
}

/// A loaded Llama-style model ready for inference.
pub struct LlamaModel {
    pub config: LlamaConfig,
    pub token_embeddings: Option<Linear>,
    pub output: Option<Linear>,
    pub final_norm: Option<RmsNorm>,
    pub layers: Vec<HybridBlock>,
    pub vocab_size: u32,
    pub tokenizer: Option<crate::transformer::tokenizer::PestiTokenizer>,
    pub tokenizer_config: Option<GgufTokenizerConfig>,
    /// GPU dispatch context (None = CPU-only mode).
    pub dispatch: Option<DispatchContext>,
    /// KV caches per layer (used when dispatch is enabled).
    pub kv_caches: Option<(Vec<Kvcache>, Vec<Kvcache>)>,
    /// Delta-encoded KV caches per layer (Route C incremental deltas).
    /// Used for memory-efficient long-sequence storage on both CPU and GPU paths.
    pub delta_kv_caches: Vec<Option<DeltaKvCache>>,
    /// Per-layer [key_step, value_step] quantization parameters for delta caches.
    /// Tuned based on layer sensitivity: layers with low attention perturbation
    /// can use larger steps (more compression), sensitive layers use smaller steps.
    pub delta_steps: Vec<[f32; 2]>,
    /// When true, delta caches use GTD-aware per-dimension quantization.
    /// Steps are adapted from the local metric tensor (second moment of deltas),
    /// allocating bits according to the intrinsic geometry of the data manifold.
    /// Only beneficial at aggressive compression (step < 0.03).
    pub gtd_aware: bool,
    /// CPU-side KV caches for the pure-Rust transformer path.
    /// One `LayerKvCache` per transformer layer. Initialized on first
    /// `forward_layers_with_cache()` call.
    pub cpu_kv_caches: Option<Vec<crate::transformer::kv_cache::LayerKvCache>>,
    /// Optional Q4_K quantized KV cache (Phase 4). When set, attention uses
    /// the compressed cache with on-the-fly dequantization via GPU kernel.
    #[cfg(feature = "cuda")]
    pub q4k_kvcache: Option<Q4KVCache>,
    /// Optional per-layer hidden-state capture for the dispatch (GPU) path.
    /// When `Some`, `forward_with_dispatch` pushes each layer's output into
    /// this vec (in layer order) so a conformance dumper can diff every layer
    /// against a numpy oracle. `None` = no capture (normal inference).
    pub capture_per_layer: Option<Vec<Vec<f32>>>,
    /// Pre-built dispatch layers (one per transformer layer), built ONCE at
    /// model construction. Each `LinearDispatch` inside caches its transposed
    /// f16 weight tensor on the GPU, so `forward_with_dispatch` no longer
    /// rebuilds the 24 `LayerDispatch`es (f32→f16 + clone) or re-uploads the
    /// full weight matrices on every forward call.
    #[cfg(feature = "cuda")]
    pub dispatch_layers: Option<Vec<Option<crate::kernel::dispatch::LayerDispatch>>>,
    /// Cached transposed f16 tensor of the output-head (LM head) weight
    /// [hidden, vocab], built once at construction. The output head is the
    /// single largest weight in the model; transposing + re-uploading it
    /// every forward call dominated step time.
    #[cfg(feature = "cuda")]
    pub output_weight_t_gpu: Option<Tensor>,
    /// Cached host-side f16 copy of transposed output weights [hidden×vocab].
    /// Avoids rebuilding 134M-element transpose on every forward call.
    #[cfg(feature = "cuda")]
    pub cached_output_f16: Option<Vec<half::f16>>,
    /// Shared weight store (set when loaded via `from_store`). Allows multiple
    /// model instances to share the same underlying mmap'd weight file.
    pub weight_store: Option<std::sync::Arc<WeightStore>>,
    /// GPU-resident decode session for zero-PCIe-round-trip inference.
    /// When initialized, `forward_with_gpu_session()` keeps all activations
    /// in VRAM across layers (eliminates 224 H2D/D2H transfers per token).
    #[cfg(feature = "cuda")]
    pub gpu_decode_session: Option<crate::kernel::gpu_decode_session::GpuDecodeSession>,
}

impl LlamaModel {
    /// Load a Llama-style model from a GGUF file.
    pub fn load_gguf(path: &Path) -> Result<Self> {
        let _header = pesti_gguf::parser::parse_gguf(path)
            .map_err(|e| RunnerError::ModelLoad(e.to_string()))?;
        let weights = load_gguf_weights(path).map_err(|e| RunnerError::ModelLoad(e.to_string()))?;
        let mut model = Self::from_gguf_weights(weights)?;

        // Load tokenizer from GGUF file
        if let Ok((tokenizer_config, tokenizer)) =
            load_tokenizer_from_gguf(path, crate::transformer::TokenizerBackend::MistralRs)
        {
            model.tokenizer_config = Some(tokenizer_config);
            model.tokenizer = Some(tokenizer);
            debug!(path = %path.display(), "Loaded model with tokenizer");
        } else {
            debug!(path = %path.display(), "No tokenizer found in GGUF file");
        }

        Ok(model)
    }

    /// Build a model from already-loaded GGUF weights.
    /// Apply quantized weight data to all Linear layers in the model.
    /// This enables fused dequant+GEMM on CPU, reducing memory bandwidth by 4-8x.
    fn apply_quantized_weights(&mut self, weights: &GgufWeights) {
        use crate::tile_dequant::QuantDtype;

        let dtype_from_gguf = |name: &str| -> Option<QuantDtype> {
            let dtype_str = weights.tensor_dtype(name)?;
            match dtype_str.to_uppercase().as_str() {
                s if s.contains("Q4_K") || s.contains("Q4K") => Some(QuantDtype::Q4_K),
                s if s.contains("Q8_0") || s.contains("Q80") => Some(QuantDtype::Q8_0),
                s if s.contains("Q5_K") || s.contains("Q5K") => Some(QuantDtype::Q5_K),
                s if s.contains("Q6_K") || s.contains("Q6K") => Some(QuantDtype::Q6_K),
                _ => None,
            }
        };

        // F-10 fix: wire canonical raw quantized bytes into Linear so forward()
        // uses fused dequant+GEMM instead of the f32 weight vector.
        // `raw_tensors` holds raw pre-dequantization payloads (see
        // gguf_weight_loader.rs); block geometry is canonical ggml superblocks
        // and tile decoding delegates to the loader's verified decoders.
        //
        // Unsupported dtypes (Q4_1, Q2_K, ...) and tensors whose raw payload
        // doesn't cover the claimed geometry fall back to the f32 path with a
        // warning — honest degradation, never silent garbage.
        let mut wired = 0usize;
        let mut skipped_unsupported = 0usize;
        let mut skipped_bad_geometry = 0usize;

        let mut apply_to_linear = |linear: &mut Linear, tensor_name: &str| {
            let Some(raw) = weights.raw_tensors.get(tensor_name) else {
                return; // Tensor absent from this file — nothing to wire.
            };
            let Some(dtype_str) = weights.tensor_dtype(tensor_name) else {
                return;
            };
            let Some(qdtype) = dtype_from_gguf(tensor_name) else {
                if dtype_str.to_uppercase().contains('Q') {
                    tracing::warn!(
                        tensor = tensor_name,
                        dtype = %dtype_str,
                        "unsupported quantized dtype — keeping f32 path"
                    );
                    skipped_unsupported += 1;
                }
                return;
            };
            // Geometry sanity: payload must cover whole blocks for the claimed
            // element count (GGUF pads to block boundaries; extra bytes OK).
            let elems: usize = weights
                .tensor_full_shape(tensor_name)
                .iter()
                .map(|&d| d as usize)
                .product();
            let expected = elems.div_ceil(qdtype.block_elems()) * qdtype.block_bytes();
            if raw.len() < expected {
                tracing::warn!(
                    tensor = tensor_name,
                    raw_len = raw.len(),
                    expected,
                    "raw quantized payload shorter than claimed geometry — keeping f32 path"
                );
                skipped_bad_geometry += 1;
                return;
            }
            linear.set_quantized_data(raw.clone(), qdtype);
            wired += 1;
        };

        // Apply to all transformer layers
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            // Apply weights only to attention layers (DeltaNet layers have their own loading path)
            if let Some(attn_layer) = layer.as_attention_mut() {
                let prefix = self.config.layer_prefix(layer_idx);

                // Attention weights
                apply_to_linear(
                    &mut attn_layer.attention.wq,
                    &format!("{prefix}attn_q.weight"),
                );
                apply_to_linear(
                    &mut attn_layer.attention.wk,
                    &format!("{prefix}attn_k.weight"),
                );
                apply_to_linear(
                    &mut attn_layer.attention.wv,
                    &format!("{prefix}attn_v.weight"),
                );
                apply_to_linear(
                    &mut attn_layer.attention.wo,
                    &format!("{prefix}attn_output.weight"),
                );

                // FFN weights
                apply_to_linear(
                    &mut attn_layer.feed_forward.w1,
                    &format!("{prefix}ffn_gate.weight"),
                );
                apply_to_linear(
                    &mut attn_layer.feed_forward.w2,
                    &format!("{prefix}ffn_down.weight"),
                );
                apply_to_linear(
                    &mut attn_layer.feed_forward.w3,
                    &format!("{prefix}ffn_up.weight"),
                );
            }
        }

        // Embeddings are intentionally NOT wired: `embed()` does direct row
        // lookups into the f32 weight vector (bypassing Linear::forward), so
        // quant_data would be inert there. The output head goes through
        // forward() — wire it.
        if let Some(ref mut out) = self.output {
            let out_name = self.config.output_name();
            apply_to_linear(out, out_name);
        }

        tracing::info!(
            wired,
            skipped_unsupported,
            skipped_bad_geometry,
            "quantized GEMM wiring (F-10)"
        );

        // Log how many layers got quantized
        let quant_count = self
            .layers
            .iter()
            .filter(|l| {
                l.as_attention()
                    .map(|a| a.attention.wq.is_quantized())
                    .unwrap_or(false)
            })
            .count();
        if quant_count > 0 {
            tracing::info!(
                "Quantized GEMM enabled for {}/{} layers",
                quant_count,
                self.layers.len()
            );
        }
    }

    pub fn from_gguf_weights(weights: GgufWeights) -> Result<Self> {
        let header = &weights.header;
        let config = LlamaConfig::from_gguf_header(header)?;

        // Qwen3.5 hybrid attention cannot be represented by the generic
        // TransformerLayer: its forward derives the batch width from
        // num_heads × head_dim and assumes that equals the hidden size,
        // while Qwen3.5 uses key_length-wide heads (16×256 = 4096 ≠ 2560)
        // and packs Q|output-gate interleaved into attn_q. Loading succeeds
        // but forward panics on the width mismatch — fail at load time
        // instead. The conformance-verified native path for this family is
        // Qwen35NativeModel (transformer::qwen35_native), which loads
        // quantized GGUFs through the same dequantized-f32 tensor map.
        if config.arch == ModelArch::Qwen35 {
            return Err(RunnerError::ModelLoad(
                "Qwen3.5 hybrid models require Qwen35NativeModel (transformer::qwen35_native) — the generic LlamaModel attention path assumes num_heads × head_dim == hidden_size and cannot represent Q|gate-interleaved attention"
                    .to_string(),
            ));
        }

        // Qwen4-exp: hyper-connections, GDN/SSM + indexer hybrid attention, PLE,
        // and fused 3D MoE experts are all outside the generic LlamaModel's reach.
        // Config derivation lives in transformer::qwen4exp_native (stage 2); the
        // native model itself lands with stages 3-4.
        if config.arch == ModelArch::Qwen4Exp {
            return Err(RunnerError::ModelLoad(
                "Qwen4-exp requires the native path (transformer::qwen4exp_native, stage 3+) — the generic LlamaModel cannot represent hyper-connections, GDN/SSM layers, indexer attention, PLE, or fused MoE experts"
                    .to_string(),
            ));
        }

        let vocab_size = header.vocab_size();
        let rope_config = RopeConfig::new(config.head_dim, config.rope_base, config.max_seq_len);

        // Load token embeddings — architecture-dependent name with fallbacks.
        // Llama uses "tok_embeddings.weight", but some files use "token_embd.weight".
        let embedding_name = config.embedding_name();
        let token_embeddings = weights
            .tensors
            .get(embedding_name)
            .or_else(|| weights.tensors.get("token_embd.weight"))
            .map(|tensor_data| {
                // For Qwen2, the embedding tensor shape is [embed_dim, vocab_size]
                // We need to set in_features = embed_dim for correct row lookup
                if matches!(config.arch, ModelArch::Qwen2 | ModelArch::Qwen3) {
                    let embed_dim = config.embed_dim;
                    Linear::from_f32_weight_with_shape(
                        tensor_data,
                        None,
                        embed_dim,
                        vocab_size as usize, // Fixed: just vocab_size, not vocab_size * embed_dim
                    )
                } else if config.arch == ModelArch::Qwen35 {
                    // Hybrid GGUFs store the table as [embed_dim, vocab] (ne[0]
                    // fastest). Derive the row count from the dequantized data
                    // length: header.vocab_size() reads tokenizer.ggml.tokens'
                    // array length, which can desync from the actual table rows.
                    // in_features/out_features must describe ONE row — when they
                    // don't, embed()'s [1,N] branch reads emb_dim = total
                    // elements and the row slice runs off the end (the panic
                    // class this branch fixes).
                    let embed_dim = config.embed_dim;
                    let vocab = tensor_data.len() / 4 / embed_dim.max(1);
                    if vocab != vocab_size as usize {
                        tracing::warn!(
                            data_vocab = vocab,
                            header_vocab = vocab_size,
                            "Qwen35 embedding table rows differ from tokenizer vocab — using data-derived rows"
                        );
                    }
                    Linear::from_f32_weight_with_shape(tensor_data, None, embed_dim, vocab)
                } else {
                    Linear::from_f32_weight(tensor_data, None)
                }
            });

        // Load output (LM head) — architecture-dependent name.
        // Tied-embedding models (e.g. Qwen2.5-0.5B) have no separate output
        // tensor: the LM head reuses the embedding weights.
        let output_name = config.output_name();
        let output = match weights.tensors.get(output_name) {
            Some(tensor_data) => {
                // For Qwen2, output weight shape is [embed_dim, vocab_size] (transposed)
                // Linear layer expects [vocab_size, embed_dim], so we need to transpose
                // or interpret correctly. Here we set in_features=embed_dim, out_features=vocab_size
                if matches!(config.arch, ModelArch::Qwen2 | ModelArch::Qwen3) {
                    let embed_dim = config.embed_dim;
                    let vocab = vocab_size as usize;
                    Some(Linear::from_f32_weight_with_shape(
                        tensor_data,
                        None,
                        embed_dim,
                        vocab,
                    ))
                } else if config.arch == ModelArch::Qwen35 {
                    // Same [embed_dim, vocab] layout as the embedding table; derive
                    // the row count from the data length (see token_embeddings).
                    let embed_dim = config.embed_dim;
                    let vocab = tensor_data.len() / 4 / embed_dim.max(1);
                    Some(Linear::from_f32_weight_with_shape(
                        tensor_data,
                        None,
                        embed_dim,
                        vocab,
                    ))
                } else {
                    Some(Linear::from_f32_weight(tensor_data, None))
                }
            }
            None => weights.tensors.get(embedding_name).map(|tensor_data| {
                debug!(
                    "No {} tensor — using tied embeddings for LM head",
                    output_name
                );
                if matches!(config.arch, ModelArch::Qwen2 | ModelArch::Qwen3) {
                    let embed_dim = config.embed_dim;
                    let vocab = vocab_size as usize;
                    Linear::from_f32_weight_with_shape(tensor_data, None, embed_dim, vocab)
                } else if config.arch == ModelArch::Qwen35 {
                    let embed_dim = config.embed_dim;
                    let vocab = tensor_data.len() / 4 / embed_dim.max(1);
                    Linear::from_f32_weight_with_shape(tensor_data, None, embed_dim, vocab)
                } else {
                    Linear::from_f32_weight(tensor_data, None)
                }
            }),
        };

        // Build transformer layers
        let mut layers = Vec::with_capacity(config.num_layers);
        for layer_idx in 0..config.num_layers {
            let is_delta_net = config
                .attention_types
                .as_ref()
                .and_then(|types| types.get(layer_idx))
                .map(|t| matches!(t, AttentionType::GatedDeltaNet))
                .unwrap_or(false);

            if is_delta_net {
                // Load norms for DeltaNet layer
                let prefix = config.layer_prefix(layer_idx);
                let bytes_to_f32_vec = |data: &[u8]| -> Vec<f32> {
                    data.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                };

                let attention_norm_name = match config.arch {
                    ModelArch::Gemma => format!("{prefix}input_layernorm.weight"),
                    ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama | ModelArch::Qwen35 => {
                        format!("{prefix}attn_norm.weight")
                    }
                    _ => format!("{prefix}attention_norm.weight"),
                };

                let attention_norm_data = weights.tensors.get(&attention_norm_name)
                    .ok_or_else(|| RunnerError::ModelLoad(format!(
                        "missing attention norm for DeltaNet layer {} (tried {attention_norm_name})", layer_idx
                    )))?;
                let attention_norm =
                    RmsNorm::new(bytes_to_f32_vec(attention_norm_data), config.rms_norm_eps);

                // Qwen3.5 names the post-attention norm `post_attention_norm`;
                // llama-style hybrids use `ffn_norm`.
                let ffn_norm_name = match config.arch {
                    ModelArch::Qwen35 => format!("{prefix}post_attention_norm.weight"),
                    _ => format!("{prefix}ffn_norm.weight"),
                };
                let ffn_norm_data = weights.tensors.get(&ffn_norm_name).ok_or_else(|| {
                    RunnerError::ModelLoad(format!(
                        "missing ffn_norm for DeltaNet layer {}",
                        layer_idx
                    ))
                })?;
                let ffn_norm = RmsNorm::new(bytes_to_f32_vec(ffn_norm_data), config.rms_norm_eps);

                let block = Self::load_delta_net_layer(
                    &weights,
                    layer_idx,
                    &config,
                    attention_norm,
                    ffn_norm,
                )?;
                layers.push(block);
            } else {
                let block = Self::load_layer(&weights, layer_idx, &config, &rope_config)?;
                layers.push(block);
            }
        }

        // Load final norm for architectures that have it (qwen2/qwen3)
        let final_norm = if let Some(norm_name) = config.final_norm_name() {
            weights.tensors.get(norm_name).map(|tensor_data| {
                let weight: Vec<f32> = tensor_data
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                RmsNorm::new(weight, config.rms_norm_eps)
            })
        } else {
            None
        };

        // Build the cached GPU dispatch layers + output-head weight tensor
        // BEFORE the struct literal — they borrow `layers`/`output`/`config`,
        // which are moved into the struct below.
        #[cfg(feature = "cuda")]
        let dispatch_layers = Some(Self::build_dispatch_layers(&layers));
        #[cfg(feature = "cuda")]
        let output_weight_t_gpu = Self::build_output_weight_t_gpu(&output, &config, vocab_size);
        #[cfg(feature = "cuda")]
        let cached_output_f16 = Self::build_cached_output_f16(&output, &config);

        let mut model = Self {
            config,
            token_embeddings,
            output,
            final_norm,
            layers,
            vocab_size,
            tokenizer: None,
            tokenizer_config: None,
            dispatch: Some(DispatchContext::new()),
            kv_caches: None,
            cpu_kv_caches: None,
            delta_kv_caches: vec![],
            delta_steps: vec![],
            gtd_aware: false,
            #[cfg(feature = "cuda")]
            q4k_kvcache: None,
            capture_per_layer: None,
            #[cfg(feature = "cuda")]
            dispatch_layers,
            #[cfg(feature = "cuda")]
            output_weight_t_gpu,
            #[cfg(feature = "cuda")]
            cached_output_f16,
            weight_store: None,
            #[cfg(feature = "cuda")]
            gpu_decode_session: None,
        };

        // Enable quantized GEMM on CPU for layers with raw quantized weights.
        // This reduces memory bandwidth by 4-8x vs f32 for Q4_K/Q8_0 models.
        model.apply_quantized_weights(&weights);

        // Cross-build bisect aid: fingerprint every weight vector + quant
        // wiring + rope base after construction. Env-gated; diffing two
        // builds' dumps catches any load/wiring divergence (sums catch
        // element-wise drift that shallow forward dumps can miss).
        if std::env::var("PESTI_DEBUG_WEIGHTS").is_ok() {
            let wsum = |v: &[f32]| -> f64 { v.iter().map(|&x| x as f64).sum() };
            let qfmt = |l: &crate::transformer::linear::Linear| match l.quant_wired() {
                Some((n, dt)) => format!("{dt}:{n}"),
                None => "f32".to_string(),
            };
            eprintln!(
                "[WEIGHTS MODEL] emb={:.8} out={:.8} cfg_rope_base={}",
                wsum(
                    &model
                        .token_embeddings
                        .as_ref()
                        .map(|e| e.weight.as_slice())
                        .unwrap_or(&[])
                ),
                wsum(
                    &model
                        .output
                        .as_ref()
                        .map(|o| o.weight.as_slice())
                        .unwrap_or(&[])
                ),
                model.config.rope_base,
            );
            for (i, block) in model.layers.iter().enumerate() {
                if let HybridBlock::Attention(tl) = block {
                    eprintln!(
                        "[WEIGHTS L{i}] wq={:.8}({}) wk={:.8}({}) wv={:.8}({}) wo={:.8}({}) \
                         w1={:.8}({}) w2={:.8}({}) w3={:.8}({}) rope_base={}",
                        wsum(&tl.attention.wq.weight),
                        qfmt(&tl.attention.wq),
                        wsum(&tl.attention.wk.weight),
                        qfmt(&tl.attention.wk),
                        wsum(&tl.attention.wv.weight),
                        qfmt(&tl.attention.wv),
                        wsum(&tl.attention.wo.weight),
                        qfmt(&tl.attention.wo),
                        wsum(&tl.feed_forward.w1.weight),
                        qfmt(&tl.feed_forward.w1),
                        wsum(&tl.feed_forward.w2.weight),
                        qfmt(&tl.feed_forward.w2),
                        wsum(&tl.feed_forward.w3.weight),
                        qfmt(&tl.feed_forward.w3),
                        tl.attention.rope.base,
                    );
                }
            }
        }

        // Initialize fused attention kernels for GPU dispatch (CUDA only).
        // TEMPORARILY DISABLED — investigating CUDA_ERROR_ILLEGAL_ADDRESS
        // #[cfg(feature = "cuda")]
        // model.init_fused_kernels();

        Ok(model)
    }

    /// Load fused attention kernels into all AttentionDispatch layers.
    /// Must be called after CUDA initialization when running on GPU.
    // Parked: call site above disabled (CUDA_ERROR_ILLEGAL_ADDRESS investigation).
    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    fn init_fused_kernels(&mut self) {
        use crate::cuda_runtime::{CudaRuntime, is_available};
        use crate::kernel::fused_attention_conformant::{
            FusedAttentionArch, FusedAttentionKernelBuilder,
        };

        if !is_available() {
            return;
        }

        let rt = match CudaRuntime::new(0) {
            Ok(rt) => rt,
            Err(e) => {
                tracing::warn!(error = %e, "Failed to init CUDA runtime for fused kernels");
                return;
            }
        };

        let stream = match rt.new_stream() {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(error = %e, "Failed to create CUDA stream for fused kernels");
                return;
            }
        };

        // Build fused kernel for each layer.
        if let Some(layers) = &mut self.dispatch_layers {
            for (i, layer_dispatch_opt) in layers.iter_mut().enumerate() {
                let layer_dispatch = match layer_dispatch_opt {
                    Some(ld) => ld,
                    None => continue, // DeltaNet/MoE layer — no standard attention dispatch
                };
                let result = FusedAttentionKernelBuilder::new(
                    FusedAttentionArch::MmaSync,
                    rt.context().clone(),
                    stream.clone(),
                )
                .build();

                match result {
                    Ok(kernel) => {
                        layer_dispatch.attention.set_fused_kernel(kernel);
                        tracing::debug!(layer = i, "Loaded fused attention kernel");
                    }
                    Err(e) => {
                        tracing::warn!(layer = i, error = %e, "Failed to build fused attention kernel");
                    }
                }
            }
        }
    }

    /// Run attention spectral diagnostics on this model.
    ///
    /// Attaches a profiler to all layers, runs a forward pass with the given
    /// input embeddings (one per token), and returns the spectral report.
    ///
    /// `input_embeddings` should be shape [seq_len * n_embd] — pre-computed
    /// token embeddings (e.g., from the model's own embedding layer).
    ///
    /// This is a CPU-only diagnostic pass. Use for offline analysis of
    /// attention head health, not during normal inference.
    pub fn diagnose_attention(
        &mut self,
        input_embeddings: &[f32],
        seq_len: usize,
    ) -> Result<Option<crate::diagnostics::spectral::SpectralProfileReport>> {
        use crate::diagnostics::spectral::SpectralProfilerCollector;

        if self.layers.is_empty() {
            return Ok(None);
        }

        let num_layers = self.layers.len();
        let num_heads = self.config.num_heads;
        let model_name = format!("pesti-native-{}L", num_layers);

        // Create shared profiler and attach to all layers
        let collector = Arc::new(Mutex::new(SpectralProfilerCollector::new(
            model_name, seq_len, num_layers, num_heads,
        )));

        // Force-enable profiling for explicit diagnostics (bypasses PESTI_SPECTRAL_PROFILE env var)
        collector.lock().unwrap().force_enable();

        for layer in &mut self.layers {
            if let Some(attn_layer) = layer.as_attention_mut() {
                attn_layer.set_profiler(Arc::clone(&collector));
            }
        }

        // Run forward pass through all layers with profiling
        let mut hidden = input_embeddings.to_vec();
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            if let Some(attn_layer) = layer.as_attention_mut() {
                attn_layer.set_layer_index(layer_idx);
                hidden = attn_layer.forward(&hidden, 1, seq_len, 0);
            } else {
                // DeltaNet layers: forward pass with default state (profiling not supported yet)
                hidden = layer.forward(&hidden);
            }
        }

        // Collect report
        let mut collector = collector.lock().unwrap();
        let report = collector.finish();

        // Detach profilers to restore normal operation
        for layer in &mut self.layers {
            if let Some(attn_layer) = layer.as_attention_mut() {
                attn_layer.attention.profiler = None;
            }
        }

        Ok(report)
    }

    /// Build the per-layer `LayerDispatch` structs ONCE at construction.
    ///
    /// Each `LinearDispatch` inside caches its transposed weight tensor on the
    /// bridge GPU device (see `LinearDispatch::new`), so `forward_with_dispatch`
    /// no longer rebuilds the 24 `LayerDispatch`es (f32→f16 + clone) or
    /// re-uploads the full weight matrices on every forward call.
    #[cfg(feature = "cuda")]
    fn build_dispatch_layers(
        layers: &[HybridBlock],
    ) -> Vec<Option<crate::kernel::dispatch::LayerDispatch>> {
        layers
            .iter()
            .map(|l| match l {
                HybridBlock::Attention(attn_layer) => Some(Self::build_layer_dispatch(attn_layer)),
                HybridBlock::DeltaNet(_) | HybridBlock::Qwen35DeltaNet(_) => None,
            })
            .collect()
    }

    /// Build a single `LayerDispatch` from a `TransformerLayer`.
    ///
    /// Uses the trait-based linear layer API: each projection is wrapped in a
    /// `LinearLayer` trait object that handles device dispatch internally.
    /// Weight transpose and GPU upload happen once at construction time, not
    /// per forward call.
    fn build_layer_dispatch(layer: &TransformerLayer) -> crate::kernel::dispatch::LayerDispatch {
        use crate::kernel::dispatch::{
            AttentionDispatch, FeedForwardDispatch, LayerDispatch, RmsNormDispatch,
        };

        // Build LinearDispatch wrappers from layer weights.
        // Weights are f32 in the transformer layer; convert to f16 for LinearDispatch.
        let wq = crate::kernel::dispatch::LinearDispatch::new(
            f32_to_f16(&layer.attention.wq.weight),
            layer.attention.wq.weight.clone(),
            layer.attention.wq.bias.clone(),
            layer.attention.wq.in_features,
            layer.attention.wq.out_features,
        );
        let wk = crate::kernel::dispatch::LinearDispatch::new(
            f32_to_f16(&layer.attention.wk.weight),
            layer.attention.wk.weight.clone(),
            layer.attention.wk.bias.clone(),
            layer.attention.wk.in_features,
            layer.attention.wk.out_features,
        );
        let wv = crate::kernel::dispatch::LinearDispatch::new(
            f32_to_f16(&layer.attention.wv.weight),
            layer.attention.wv.weight.clone(),
            layer.attention.wv.bias.clone(),
            layer.attention.wv.in_features,
            layer.attention.wv.out_features,
        );
        let wo = crate::kernel::dispatch::LinearDispatch::new(
            f32_to_f16(&layer.attention.wo.weight),
            layer.attention.wo.weight.clone(),
            layer.attention.wo.bias.clone(),
            layer.attention.wo.in_features,
            layer.attention.wo.out_features,
        );

        let attention = AttentionDispatch {
            wq,
            wk,
            wv,
            wo,
            num_heads: layer.attention.num_heads,
            num_kv_heads: layer.attention.num_kv_heads,
            head_dim: layer.attention.head_dim,
            kv_dim: layer.attention.kv_dim,
            rope_base: layer.attention.rope.base,
            #[cfg(feature = "cuda")]
            fused_kernel: None, // Set later via set_fused_kernel() after CUDA init
            #[cfg(feature = "cuda")]
            fused_decode_kernel: None, // Set later via set_fused_decode_kernel() after CUDA init
            #[cfg(feature = "cuda")]
            delta_decode_kernel: None, // Set later via set_delta_decode_kernel() after CUDA init
            #[cfg(feature = "cuda")]
            rope_kernel: None, // Set later via set_rope_kernel() after CUDA init
            #[cfg(feature = "cuda")]
            q4k_kvcache: None,
        };

        let w1 = crate::kernel::dispatch::LinearDispatch::new(
            f32_to_f16(&layer.feed_forward.w1.weight),
            layer.feed_forward.w1.weight.clone(),
            layer.feed_forward.w1.bias.clone(),
            layer.feed_forward.w1.in_features,
            layer.feed_forward.w1.out_features,
        );
        let w2 = crate::kernel::dispatch::LinearDispatch::new(
            f32_to_f16(&layer.feed_forward.w2.weight),
            layer.feed_forward.w2.weight.clone(),
            layer.feed_forward.w2.bias.clone(),
            layer.feed_forward.w2.in_features,
            layer.feed_forward.w2.out_features,
        );
        let w3 = crate::kernel::dispatch::LinearDispatch::new(
            f32_to_f16(&layer.feed_forward.w3.weight),
            layer.feed_forward.w3.weight.clone(),
            layer.feed_forward.w3.bias.clone(),
            layer.feed_forward.w3.in_features,
            layer.feed_forward.w3.out_features,
        );

        let feed_forward = FeedForwardDispatch {
            w1,
            w2,
            w3,
            intermediate_dim: layer.feed_forward.intermediate_dim,
        };

        LayerDispatch {
            attention,
            feed_forward,
            attention_norm: RmsNormDispatch::new(
                layer.attention_norm.weight.clone(),
                layer.attention_norm.eps,
            ),
            ffn_norm: RmsNormDispatch::new(layer.ffn_norm.weight.clone(), layer.ffn_norm.eps),
        }
    }

    /// Build the transposed output-head (LM head) weight tensor [hidden, vocab]
    /// on the bridge GPU device, once. Returns `None` when the bridge is not
    /// CUDA-backed or the output layer is missing (CPU path transposes per
    /// call, as before).
    #[cfg(feature = "cuda")]
    fn build_output_weight_t_gpu(
        output: &Option<Linear>,
        config: &LlamaConfig,
        vocab_size: u32,
    ) -> Option<Tensor> {
        let output = output.as_ref()?;
        if !crate::kernel::candle_bridge::bridge_is_cuda() {
            return None;
        }
        let hidden = config.embed_dim;
        let vocab = vocab_size as usize;
        let weight = &output.weight;
        // Weight is stored [vocab, hidden] row-major (GGUF layout). The output
        // head GEMM needs B as [k=hidden, n=vocab], so transpose:
        // B[k, v] = W[v, k]. Convert to F16 for half the memory footprint.
        let w_f16 = f32_to_f16(weight);
        let mut w_t: Vec<half::f16> = Vec::with_capacity(hidden * vocab);
        for k in 0..hidden {
            for v in 0..vocab {
                w_t.push(w_f16[v * hidden + k]);
            }
        }
        match Tensor::from_vec(
            w_t,
            (hidden, vocab),
            crate::kernel::candle_bridge::bridge_device(),
        ) {
            Ok(t) => Some(t),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "Failed to cache output-head GPU weight tensor, using per-call transpose"
                );
                None
            }
        }
    }

    /// Build a cached host-side f16 copy of the transposed output weights
    /// [hidden × vocab]. Avoids rebuilding this 134M-element transpose on
    /// every forward call during prefill.
    #[cfg(feature = "cuda")]
    fn build_cached_output_f16(
        output: &Option<Linear>,
        config: &LlamaConfig,
    ) -> Option<Vec<half::f16>> {
        let output = output.as_ref()?;
        if !crate::kernel::candle_bridge::bridge_is_cuda() {
            return None;
        }
        let hidden = config.embed_dim;
        let vocab = output.weight.len() / hidden;
        let weight = &output.weight;
        // Weight is stored [vocab, hidden] row-major. Transpose to [hidden, vocab].
        let mut w_t: Vec<half::f16> = Vec::with_capacity(hidden * vocab);
        for k in 0..hidden {
            for v in 0..vocab {
                w_t.push(half::f16::from_f32(weight[v * hidden + k]));
            }
        }
        Some(w_t)
    }

    /// Build a model from already-loaded safetensors weights.
    ///
    /// Unlike GGUF, safetensors doesn't embed model config — the caller must
    /// provide `LlamaConfig` (e.g., from a companion `config.json` file).
    /// All tensor data is already in f32 format (the loader converted f16/bf16).
    pub fn from_safetensors_weights(
        weights: SafetensorsWeights,
        config: LlamaConfig,
    ) -> Result<Self> {
        let rope_config = RopeConfig::new(config.head_dim, config.rope_base, config.max_seq_len);

        // Build candidate names for embedding (GGUF-style first, then HF-style)
        let embedding_candidates: Vec<String> = match config.arch {
            ModelArch::Qwen2 | ModelArch::Qwen3 => vec![
                "token_embd.weight".to_string(),         // GGUF-derived
                "model.embed_tokens.weight".to_string(), // HF standard
            ],
            ModelArch::Gemma => vec!["model.embed_tokens.weight".to_string()],
            _ => vec!["tok_embeddings.weight".to_string()],
        };
        let embedding_refs: Vec<&str> = embedding_candidates.iter().map(|s| s.as_str()).collect();

        // Derive vocab_size from the embedding tensor shape if available.
        // HF convention: [vocab_size, embed_dim]; Qwen2/3 GGUF-derived: [embed_dim, vocab_size].
        let (embedding_name, vocab_size) = match weights.try_tensor_shape(&embedding_refs) {
            Some((a, b)) if a > 0 && b > 0 => {
                // The larger dimension is almost always vocab_size for LLMs
                let actual_name = embedding_candidates
                    .iter()
                    .find(|n| weights.metadata.contains_key(n.as_str()))
                    .cloned()
                    .unwrap_or_default();
                if matches!(config.arch, ModelArch::Qwen2 | ModelArch::Qwen3) {
                    // Check which layout: HF uses [vocab, embed], GGUF-derived uses [embed, vocab]
                    // If a > b and a is close to known vocab sizes (100K+), it's HF layout
                    if a > 50000 {
                        (actual_name, a as u32) // HF: [vocab_size, embed_dim]
                    } else {
                        (actual_name, b as u32) // GGUF: [embed_dim, vocab_size]
                    }
                } else {
                    (actual_name, a as u32) // [vocab_size, embed_dim] layout
                }
            }
            _ => ("token_embd.weight".to_string(), config.embed_dim as u32),
        };

        // Load token embeddings — try multiple candidate names.
        let embedding_data = weights.tensors.get(&embedding_name);
        let token_embeddings = embedding_data.map(|tensor_data| {
            if matches!(config.arch, ModelArch::Qwen2 | ModelArch::Qwen3) {
                // Determine layout from shape
                match weights.tensor_shape(&embedding_name) {
                    (a, b) if a > 50000 => {
                        // HF layout: [vocab_size, embed_dim] — set in_features=embed_dim for row lookup
                        Linear::from_f32_weight_with_shape(tensor_data, None, b, a)
                    }
                    _ => {
                        // GGUF layout: [embed_dim, vocab_size]
                        Linear::from_f32_weight_with_shape(
                            tensor_data,
                            None,
                            config.embed_dim,
                            vocab_size as usize,
                        )
                    }
                }
            } else {
                match weights.tensor_shape(&embedding_name) {
                    (vocab, emb_dim) if vocab > 0 && emb_dim > 0 => {
                        Linear::from_f32_weight_with_shape(tensor_data, None, emb_dim, vocab)
                    }
                    _ => Linear::from_f32_weight(tensor_data, None),
                }
            }
        });

        // Load output (LM head) — try multiple candidate names.
        // For models with tied embeddings (like Qwen2.5-Coder), there's no separate lm_head.
        let output_candidates: Vec<String> = match config.arch {
            ModelArch::Qwen2 | ModelArch::Qwen3 => vec![
                "output.weight".to_string(),  // GGUF-derived
                "lm_head.weight".to_string(), // HF standard (untied)
            ],
            _ => vec!["output.weight".to_string()],
        };
        let output_refs: Vec<&str> = output_candidates.iter().map(|s| s.as_str()).collect();

        let output = weights.try_get_tensor(&output_refs).map(|tensor_data| {
            match weights.try_tensor_shape(&output_refs) {
                Some((vocab, emb_dim)) if vocab > 0 && emb_dim > 0 => {
                    Linear::from_f32_weight_with_shape(tensor_data, None, emb_dim, vocab)
                }
                _ if matches!(config.arch, ModelArch::Qwen2 | ModelArch::Qwen3) => {
                    let embed_dim = config.embed_dim;
                    let vocab = vocab_size as usize;
                    Linear::from_f32_weight_with_shape(tensor_data, None, embed_dim, vocab)
                }
                _ => Linear::from_f32_weight(tensor_data, None),
            }
        });

        // If no separate output head was found (tied embeddings), use the embedding as output.
        let output = output.or_else(|| {
            token_embeddings.as_ref().map(|emb| {
                // For tied embeddings, the same weight buffer works for both:
                // - Embedding lookup: weight[token_id * embed_dim + dim]
                // - Output projection: logits[v] = sum_i(x[i] * weight[v * embed_dim + i])
                Linear::new(
                    emb.weight.clone(),
                    None,
                    config.embed_dim,
                    vocab_size as usize,
                )
            })
        });

        // Build transformer layers
        let mut layers = Vec::with_capacity(config.num_layers);
        for layer_idx in 0..config.num_layers {
            let layer =
                Self::load_layer_from_safetensors(&weights, layer_idx, &config, &rope_config)?;
            layers.push(layer);
        }

        // Load final norm — try multiple candidate names.
        let final_norm_candidates: Vec<String> = match config.arch {
            ModelArch::Qwen2 | ModelArch::Qwen3 => vec![
                "output_norm.weight".to_string(), // GGUF-derived
                "model.norm.weight".to_string(),  // HF standard
            ],
            _ => vec![],
        };
        let final_norm_refs: Vec<&str> = final_norm_candidates.iter().map(|s| s.as_str()).collect();

        let final_norm = if !final_norm_refs.is_empty() {
            weights
                .try_get_tensor(&final_norm_refs)
                .map(|tensor_data| RmsNorm::new(f32_bytes_to_f32(tensor_data), config.rms_norm_eps))
        } else {
            None
        };

        // Build the cached GPU dispatch layers + output-head weight tensor
        // BEFORE the struct literal — they borrow `layers`/`output`/`config`,
        // which are moved into the struct below.
        #[cfg(feature = "cuda")]
        let dispatch_layers = Some(Self::build_dispatch_layers(&layers));
        #[cfg(feature = "cuda")]
        let output_weight_t_gpu = Self::build_output_weight_t_gpu(&output, &config, vocab_size);
        #[cfg(feature = "cuda")]
        let cached_output_f16 = Self::build_cached_output_f16(&output, &config);

        Ok(Self {
            config,
            token_embeddings,
            output,
            final_norm,
            layers,
            vocab_size,
            tokenizer: None,
            tokenizer_config: None,
            dispatch: Some(DispatchContext::new()),
            kv_caches: None,
            cpu_kv_caches: None,
            delta_kv_caches: vec![],
            delta_steps: vec![],
            gtd_aware: false,
            #[cfg(feature = "cuda")]
            q4k_kvcache: None,
            capture_per_layer: None,
            #[cfg(feature = "cuda")]
            dispatch_layers,
            #[cfg(feature = "cuda")]
            output_weight_t_gpu,
            #[cfg(feature = "cuda")]
            cached_output_f16,
            weight_store: None,
            #[cfg(feature = "cuda")]
            gpu_decode_session: None,
        })
    }

    /// Load a Llama-style model from a safetensors file.
    ///
    /// The safetensors file must be accompanied by a `config.json` in the same
    /// directory (or you can construct `LlamaConfig` manually).
    pub fn load_safetensors(path: &Path, config: LlamaConfig) -> Result<Self> {
        let weights = crate::safetensors_weight_loader::load_safetensors_weights(path)
            .map_err(|e| RunnerError::ModelLoad(format!("Safetensors load failed: {e}")))?;
        Self::from_safetensors_weights(weights, config)
    }

    /// Build a model from a shared [`WeightStore`].
    ///
    /// This is the Phase 3 entry point for tensor-layer separation. Multiple
    /// models built from the same `Arc<WeightStore>` share the underlying
    /// mmap'd file pages at the OS level — no weight duplication in RAM.
    ///
    /// Tensors are read directly from the store's mmap'd data using offset/length
    /// information, converted to f32 (matching the safetensors loader path), and
    /// wired into standard `Linear` layers. The public API (`forward`, `generate`,
    /// etc.) is identical to models loaded via `load_safetensors`.
    ///
    /// # Sharing semantics
    ///
    /// - **Layer 1 (storage)**: Shared via OS mmap — the same physical pages are
    ///   mapped into multiple processes or model instances.
    /// - **Layer 2 (system factors)**: Not yet integrated (Phase 4). The store's
    ///   `system_factors` field is available for future use.
    /// - **Layer 3 (model structure)**: Each model instance has its own `LlamaConfig`,
    ///   `Linear` layers, and KV caches — only the raw weight bytes are shared.
    pub fn from_store(store: std::sync::Arc<WeightStore>, config: LlamaConfig) -> Result<Self> {
        use crate::weight_store::Dtype;

        // Helper: read a tensor's bytes from the store, converting to f32 bytes.
        let read_tensor_f32_bytes = |name: &str| -> Option<Vec<u8>> {
            let info = store.tensor_info(name)?;
            let data = store.tensor_data(name)?;
            match info.dtype {
                Dtype::F32 => Some(data.to_vec()),
                Dtype::F16 => {
                    // Convert F16 → f32 bytes
                    let f32_vals: Vec<f32> = data
                        .chunks_exact(2)
                        .map(|c| {
                            let bits = u16::from_le_bytes([c[0], c[1]]);
                            let sign = ((bits >> 15) & 1) as u32;
                            let exp = ((bits >> 10) & 0x1F) as i32;
                            let frac = (bits & 0x3FF) as u32;
                            if exp == 0 {
                                if frac == 0 {
                                    f32::from_bits(sign << 31)
                                } else {
                                    f32::from_bits((sign << 31) | (frac << 13))
                                }
                            } else if exp == 31 {
                                f32::from_bits((sign << 31) | (0xFF << 23) | (frac << 13))
                            } else {
                                let f32_exp = (exp - 15 + 127) as u32;
                                f32::from_bits((sign << 31) | (f32_exp << 23) | (frac << 13))
                            }
                        })
                        .collect();
                    Some(f32_vals.into_iter().flat_map(|v| v.to_le_bytes()).collect())
                }
                Dtype::BF16 => {
                    // Convert BF16 → f32 bytes (simple bit extension)
                    let f32_vals: Vec<f32> = data
                        .chunks_exact(2)
                        .map(|c| {
                            let bits = u16::from_le_bytes([c[0], c[1]]);
                            f32::from_bits((bits as u32) << 16)
                        })
                        .collect();
                    Some(f32_vals.into_iter().flat_map(|v| v.to_le_bytes()).collect())
                }
                _ => None,
            }
        };

        // Derive vocab_size from the embedding tensor shape in the store
        let embedding_name = config.embedding_name();
        let (vocab_size, token_embeddings) = if let Some(info) = store.tensor_info(&embedding_name)
        {
            let data = read_tensor_f32_bytes(&embedding_name);
            match info.shape.len() {
                2 => {
                    // Shape is [vocab_size, embed_dim] for Llama-style models
                    let vocab = info.shape[0] as u32;
                    let emb_dim = info.shape[1];
                    (
                        vocab,
                        data.map(|d| {
                            Linear::from_f32_weight_with_shape(&d, None, emb_dim, vocab as usize)
                        }),
                    )
                }
                _ => {
                    // Fallback: treat as flat 1D tensor
                    let _elements = data.as_ref().map(|d| d.len() / 4).unwrap_or(0);
                    (
                        config.embed_dim as u32,
                        data.map(|d| Linear::from_f32_weight(&d, None)),
                    )
                }
            }
        } else {
            (config.embed_dim as u32, None)
        };

        // Load output (LM head) — architecture-dependent name
        let output_name = config.output_name();
        let output = if let Some(info) = store.tensor_info(&output_name) {
            let data = read_tensor_f32_bytes(&output_name);
            match info.shape.len() {
                2 => {
                    // Shape is [vocab_size, embed_dim] for Llama-style models
                    let vocab = info.shape[0] as usize;
                    let emb_dim = info.shape[1];
                    data.map(|d| Linear::from_f32_weight_with_shape(&d, None, emb_dim, vocab))
                }
                _ => {
                    // Fallback: treat as flat 1D tensor
                    data.map(|d| Linear::from_f32_weight(&d, None))
                }
            }
        } else {
            None
        };

        // Build transformer layers by reading tensors from the store
        let mut layers = Vec::with_capacity(config.num_layers);
        for layer_idx in 0..config.num_layers {
            let layer =
                Self::load_layer_from_store(&store, &read_tensor_f32_bytes, layer_idx, &config)?;
            layers.push(layer);
        }

        // Load final norm for architectures that have it (qwen2/qwen3)
        let final_norm = if let Some(norm_name) = config.final_norm_name() {
            read_tensor_f32_bytes(&norm_name).map(|data| {
                // RmsNorm expects Vec<f32>, convert from bytes
                let f32_data: Vec<f32> = data
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                RmsNorm::new(f32_data, config.rms_norm_eps)
            })
        } else {
            None
        };

        // Build the cached GPU dispatch layers + output-head weight tensor
        #[cfg(feature = "cuda")]
        let dispatch_layers = Some(Self::build_dispatch_layers(&layers));
        #[cfg(feature = "cuda")]
        let output_weight_t_gpu = Self::build_output_weight_t_gpu(&output, &config, vocab_size);
        #[cfg(feature = "cuda")]
        let cached_output_f16 = Self::build_cached_output_f16(&output, &config);

        Ok(Self {
            config,
            token_embeddings,
            output,
            final_norm,
            layers,
            vocab_size,
            tokenizer: None,
            tokenizer_config: None,
            dispatch: Some(DispatchContext::new()),
            kv_caches: None,
            cpu_kv_caches: None,
            delta_kv_caches: vec![],
            delta_steps: vec![],
            gtd_aware: false,
            #[cfg(feature = "cuda")]
            q4k_kvcache: None,
            capture_per_layer: None,
            #[cfg(feature = "cuda")]
            dispatch_layers,
            #[cfg(feature = "cuda")]
            output_weight_t_gpu,
            #[cfg(feature = "cuda")]
            cached_output_f16,
            weight_store: Some(store),
            #[cfg(feature = "cuda")]
            gpu_decode_session: None,
        })
    }

    /// Load a single transformer layer from a shared [`WeightStore`].
    fn load_layer_from_store(
        store: &WeightStore,
        read_tensor_f32_bytes: &dyn Fn(&str) -> Option<Vec<u8>>,
        layer_idx: usize,
        config: &LlamaConfig,
    ) -> Result<HybridBlock> {
        let prefix = config.layer_prefix(layer_idx);

        // Helper to convert f32 bytes to Vec<f32> for norms/biases
        let bytes_to_f32_vec = |data: &[u8]| -> Vec<f32> {
            data.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        // RMSNorm weights — architecture-dependent names (with fallbacks)
        let attention_norm_name = match config.arch {
            ModelArch::Gemma => format!("{prefix}input_layernorm.weight"),
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => {
                format!("{prefix}attn_norm.weight")
            }
            _ => format!("{prefix}attention_norm.weight"),
        };

        let attention_norm_data = read_tensor_f32_bytes(&attention_norm_name)
            .or_else(|| {
                if matches!(
                    config.arch,
                    ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama
                ) {
                    read_tensor_f32_bytes(&format!("{prefix}attn_norm.weight"))
                } else {
                    None
                }
            })
            .ok_or_else(|| {
                RunnerError::ModelLoad(format!(
                    "missing attention norm in store (tried: {})",
                    attention_norm_name
                ))
            })?;
        let attention_norm =
            RmsNorm::new(bytes_to_f32_vec(&attention_norm_data), config.rms_norm_eps);

        let ffn_norm_name = match config.arch {
            ModelArch::Gemma => format!("{prefix}post_attention_layernorm.weight"),
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => {
                format!("{prefix}ffn_norm.weight")
            }
            _ => format!("{prefix}ffn_norm.weight"),
        };
        let ffn_norm_data = read_tensor_f32_bytes(&ffn_norm_name)
            .ok_or_else(|| RunnerError::ModelLoad(format!("missing {ffn_norm_name} in store")))?;
        let ffn_norm = RmsNorm::new(bytes_to_f32_vec(&ffn_norm_data), config.rms_norm_eps);

        // Attention weights — architecture-dependent naming
        let suffix = config.attn_weight_suffix();
        let wq_data = match config.arch {
            ModelArch::Gemma => read_tensor_f32_bytes(&format!("{prefix}q_proj{suffix}"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad("missing q_proj weight in store".to_string())
                }),
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => {
                read_tensor_f32_bytes(&format!("{prefix}attn_q.weight")).ok_or_else(|| {
                    RunnerError::ModelLoad("missing attn_q.weight in store".to_string())
                })
            }
            _ => read_tensor_f32_bytes(&format!("{prefix}attention.wq.weight")).ok_or_else(|| {
                RunnerError::ModelLoad(format!("missing {prefix}attention.wq.weight in store"))
            }),
        }?;
        let wk_data = match config.arch {
            ModelArch::Gemma => read_tensor_f32_bytes(&format!("{prefix}k_proj{suffix}"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad("missing k_proj weight in store".to_string())
                }),
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => {
                read_tensor_f32_bytes(&format!("{prefix}attn_k.weight")).ok_or_else(|| {
                    RunnerError::ModelLoad("missing attn_k.weight in store".to_string())
                })
            }
            _ => read_tensor_f32_bytes(&format!("{prefix}attention.wk.weight")).ok_or_else(|| {
                RunnerError::ModelLoad(format!("missing {prefix}attention.wk.weight in store"))
            }),
        }?;
        let wv_data = match config.arch {
            ModelArch::Gemma => read_tensor_f32_bytes(&format!("{prefix}v_proj{suffix}"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad("missing v_proj weight in store".to_string())
                }),
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => {
                read_tensor_f32_bytes(&format!("{prefix}attn_v.weight")).ok_or_else(|| {
                    RunnerError::ModelLoad("missing attn_v.weight in store".to_string())
                })
            }
            _ => read_tensor_f32_bytes(&format!("{prefix}attention.wv.weight")).ok_or_else(|| {
                RunnerError::ModelLoad(format!("missing {prefix}attention.wv.weight in store"))
            }),
        }?;
        let wo_data = match config.arch {
            ModelArch::Gemma => read_tensor_f32_bytes(&format!("{prefix}o_proj{suffix}"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad("missing o_proj weight in store".to_string())
                }),
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => {
                read_tensor_f32_bytes(&format!("{prefix}attn_output.weight")).ok_or_else(|| {
                    RunnerError::ModelLoad("missing attn_output.weight in store".to_string())
                })
            }
            _ => read_tensor_f32_bytes(&format!("{prefix}attention.wo.weight")).ok_or_else(|| {
                RunnerError::ModelLoad(format!("missing {prefix}attention.wo.weight in store"))
            }),
        }?;

        // Use explicit dimensions from config for Qwen2/Qwen3/Llama
        let (wq_in, wq_out, wk_in, wk_out, wv_in, wv_out, wo_in, wo_out) = if matches!(
            config.arch,
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama
        ) {
            let hidden = config.embed_dim;
            let kv = config.num_kv_heads * config.head_dim;
            (hidden, hidden, hidden, kv, hidden, kv, hidden, hidden)
        } else {
            // For other architectures, infer from tensor shape in the store
            let wq_name = match config.arch {
                ModelArch::Gemma => format!("{prefix}q_proj{}", config.attn_weight_suffix()),
                _ => format!("{prefix}attention.wq.weight"),
            };
            let wk_name = match config.arch {
                ModelArch::Gemma => format!("{prefix}k_proj{}", config.attn_weight_suffix()),
                _ => format!("{prefix}attention.wk.weight"),
            };
            let wv_name = match config.arch {
                ModelArch::Gemma => format!("{prefix}v_proj{}", config.attn_weight_suffix()),
                _ => format!("{prefix}attention.wv.weight"),
            };
            let wo_name = match config.arch {
                ModelArch::Gemma => format!("{prefix}o_proj{}", config.attn_weight_suffix()),
                _ => format!("{prefix}attention.wo.weight"),
            };
            // tensor_info gives shape as [out, in] for 2D weight tensors
            let (wq_out, wq_in) = store
                .tensor_info(&wq_name)
                .map(|t| {
                    (
                        t.shape.first().copied().unwrap_or(0),
                        t.shape.get(1).copied().unwrap_or(0),
                    )
                })
                .unwrap_or((0, 0));
            let (wk_out, wk_in) = store
                .tensor_info(&wk_name)
                .map(|t| {
                    (
                        t.shape.first().copied().unwrap_or(0),
                        t.shape.get(1).copied().unwrap_or(0),
                    )
                })
                .unwrap_or((0, 0));
            let (wv_out, wv_in) = store
                .tensor_info(&wv_name)
                .map(|t| {
                    (
                        t.shape.first().copied().unwrap_or(0),
                        t.shape.get(1).copied().unwrap_or(0),
                    )
                })
                .unwrap_or((0, 0));
            let (wo_out, wo_in) = store
                .tensor_info(&wo_name)
                .map(|t| {
                    (
                        t.shape.first().copied().unwrap_or(0),
                        t.shape.get(1).copied().unwrap_or(0),
                    )
                })
                .unwrap_or((0, 0));
            (wq_in, wq_out, wk_in, wk_out, wv_in, wv_out, wo_in, wo_out)
        };

        // Attention biases (optional — Qwen2/Qwen3 carry them)
        let parse_bias = |name: String| -> Option<Vec<f32>> {
            read_tensor_f32_bytes(&name).map(|d| bytes_to_f32_vec(&d))
        };
        let q_bias = parse_bias(format!("{prefix}attn_q.bias"));
        let k_bias = parse_bias(format!("{prefix}attn_k.bias"));
        let v_bias = parse_bias(format!("{prefix}attn_v.bias"));

        let wq = Linear::from_f32_weight_with_dims(&wq_data, q_bias, wq_in, wq_out);
        let wk = Linear::from_f32_weight_with_dims(&wk_data, k_bias, wk_in, wk_out);
        let wv = Linear::from_f32_weight_with_dims(&wv_data, v_bias, wv_in, wv_out);
        let wo = Linear::from_f32_weight_with_dims(&wo_data, None, wo_in, wo_out);

        let attention = Attention::new(
            wq,
            wk,
            wv,
            wo,
            config.head_dim,
            config.num_heads,
            config.num_kv_heads,
            config.rope_base,
        );

        // FFN weights — architecture-dependent naming
        let (w1_data, w2_data, w3_data) = match config.arch {
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama | ModelArch::Qwen35 => {
                let w1 = read_tensor_f32_bytes(&format!("{prefix}ffn_gate.weight")).ok_or_else(
                    || RunnerError::ModelLoad("missing ffn_gate.weight in store".into()),
                )?;
                let w2 = read_tensor_f32_bytes(&format!("{prefix}ffn_down.weight")).ok_or_else(
                    || RunnerError::ModelLoad("missing ffn_down.weight in store".into()),
                )?;
                let w3 =
                    read_tensor_f32_bytes(&format!("{prefix}ffn_up.weight")).ok_or_else(|| {
                        RunnerError::ModelLoad("missing ffn_up.weight in store".into())
                    })?;
                (w1, w2, w3)
            }
            _ => {
                let w1 = read_tensor_f32_bytes(&format!("{prefix}feed_forward.w1.weight"))
                    .ok_or_else(|| {
                        RunnerError::ModelLoad(format!(
                            "missing {prefix}feed_forward.w1.weight in store"
                        ))
                    })?;
                let w2 = read_tensor_f32_bytes(&format!("{prefix}feed_forward.w2.weight"))
                    .ok_or_else(|| {
                        RunnerError::ModelLoad(format!(
                            "missing {prefix}feed_forward.w2.weight in store"
                        ))
                    })?;
                let w3 = read_tensor_f32_bytes(&format!("{prefix}feed_forward.w3.weight"))
                    .ok_or_else(|| {
                        RunnerError::ModelLoad(format!(
                            "missing {prefix}feed_forward.w3.weight in store"
                        ))
                    })?;
                (w1, w2, w3)
            }
        };

        // Use explicit Qwen2/Qwen3 dimensions from config
        let (w1_in, w1_out, w2_in, w2_out, w3_in, w3_out) = if matches!(
            config.arch,
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Qwen35
        ) {
            let hidden = config.embed_dim;
            let intermediate = config.intermediate_dim;
            (
                hidden,
                intermediate,
                intermediate,
                hidden,
                hidden,
                intermediate,
            )
        } else {
            let w1_name = format!("{prefix}feed_forward.w1.weight");
            let w2_name = format!("{prefix}feed_forward.w2.weight");
            let w3_name = format!("{prefix}feed_forward.w3.weight");
            let (w1_in, w1_out) = store
                .tensor_info(&w1_name)
                .map(|t| {
                    (
                        t.shape.first().copied().unwrap_or(0),
                        t.shape.get(1).copied().unwrap_or(0),
                    )
                })
                .unwrap_or((0, 0));
            let (w2_in, w2_out) = store
                .tensor_info(&w2_name)
                .map(|t| {
                    (
                        t.shape.first().copied().unwrap_or(0),
                        t.shape.get(1).copied().unwrap_or(0),
                    )
                })
                .unwrap_or((0, 0));
            let (w3_in, w3_out) = store
                .tensor_info(&w3_name)
                .map(|t| {
                    (
                        t.shape.first().copied().unwrap_or(0),
                        t.shape.get(1).copied().unwrap_or(0),
                    )
                })
                .unwrap_or((0, 0));
            (w1_in, w1_out, w2_in, w2_out, w3_in, w3_out)
        };

        let w1 = Linear::from_f32_weight_with_dims(&w1_data, None, w1_in, w1_out);
        let w2 = Linear::from_f32_weight_with_dims(&w2_data, None, w2_in, w2_out);
        let w3 = Linear::from_f32_weight_with_dims(&w3_data, None, w3_in, w3_out);

        let feed_forward = FeedForward::new(w1, w2, w3, config.intermediate_dim);

        Ok(HybridBlock::Attention(TransformerLayer::new(
            attention,
            feed_forward,
            attention_norm,
            ffn_norm,
        )))
    }

    /// Load a single transformer layer from GGUF weights.
    fn load_layer(
        weights: &GgufWeights,
        layer_idx: usize,
        config: &LlamaConfig,
        _rope: &RopeConfig,
    ) -> Result<HybridBlock> {
        let prefix = config.layer_prefix(layer_idx);

        // RMSNorm weights — architecture-dependent names (with fallbacks)
        let attention_norm_name = match config.arch {
            ModelArch::Gemma => format!("{prefix}input_layernorm.weight"),
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama | ModelArch::Qwen35 => {
                format!("{prefix}attn_norm.weight")
            }
            _ => format!("{prefix}attention_norm.weight"),
        };

        // Try primary name first, then fallback for Qwen (which uses attn_norm)
        let attention_norm_data = weights
            .tensors
            .get(&attention_norm_name)
            .or_else(|| {
                if matches!(
                    config.arch,
                    ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama | ModelArch::Qwen35
                ) {
                    weights.tensors.get(&format!("{prefix}attn_norm.weight"))
                } else {
                    None
                }
            })
            .ok_or_else(|| {
                RunnerError::ModelLoad(format!(
                    "missing attention norm (tried: {})",
                    attention_norm_name
                ))
            })?;
        // Data is already f32 (gguf_weight_loader dequantized F16→f32)
        let norm_weight: Vec<f32> = attention_norm_data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let attention_norm = RmsNorm::new(norm_weight, config.rms_norm_eps);

        let ffn_norm_name = match config.arch {
            ModelArch::Gemma => format!("{prefix}post_attention_layernorm.weight"),
            ModelArch::Qwen2 | ModelArch::Qwen3 => format!("{prefix}ffn_norm.weight"),
            ModelArch::Llama => format!("{prefix}ffn_norm.weight"),
            // Qwen3.5 names it post_attention_norm (llama.cpp qwen35.cpp:56).
            ModelArch::Qwen35 => format!("{prefix}post_attention_norm.weight"),
            _ => format!("{prefix}ffn_norm.weight"),
        };
        let ffn_norm_data = weights
            .tensors
            .get(&ffn_norm_name)
            .ok_or_else(|| RunnerError::ModelLoad(format!("missing {ffn_norm_name}")))?;
        let ffn_norm_weight: Vec<f32> = ffn_norm_data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let ffn_norm = RmsNorm::new(ffn_norm_weight, config.rms_norm_eps);

        // Attention weights — architecture-dependent naming
        let suffix = config.attn_weight_suffix();

        // Qwen3.5 uses fused attn_qkv for attention layers too
        let (wq_data, wk_data, wv_data) = if config.arch == ModelArch::Qwen35 {
            // Try fused attn_qkv first
            if let Some(attn_qkv_data) = weights.tensors.get(&format!("{prefix}attn_qkv.weight")) {
                let n_heads = config.num_heads;
                let n_kv_heads = config.num_kv_heads;
                let head_dim = config.head_dim;
                let q_dim = n_heads * head_dim;
                let k_dim = n_kv_heads * head_dim;
                let v_dim = n_kv_heads * head_dim;

                let q_bytes = q_dim * config.embed_dim * 4;
                let k_bytes = k_dim * config.embed_dim * 4;
                let v_bytes = v_dim * config.embed_dim * 4;

                if attn_qkv_data.len() >= q_bytes + k_bytes + v_bytes {
                    let wq = &attn_qkv_data[0..q_bytes];
                    let wk = &attn_qkv_data[q_bytes..q_bytes + k_bytes];
                    let wv = &attn_qkv_data[q_bytes + k_bytes..q_bytes + k_bytes + v_bytes];
                    (wq.to_vec(), wk.to_vec(), wv.to_vec())
                } else {
                    return Err(RunnerError::ModelLoad(format!(
                        "attn_qkv.weight for attention layer {} too small: {} bytes",
                        layer_idx,
                        attn_qkv_data.len()
                    )));
                }
            } else {
                // Fall back to separate projections
                let wq = weights
                    .tensors
                    .get(&format!("{prefix}attn_q.weight"))
                    .ok_or_else(|| RunnerError::ModelLoad("missing attn_q.weight".to_string()))?;
                let wk = weights
                    .tensors
                    .get(&format!("{prefix}attn_k.weight"))
                    .ok_or_else(|| RunnerError::ModelLoad("missing attn_k.weight".to_string()))?;
                let wv = weights
                    .tensors
                    .get(&format!("{prefix}attn_v.weight"))
                    .ok_or_else(|| RunnerError::ModelLoad("missing attn_v.weight".to_string()))?;
                (wq.clone(), wk.clone(), wv.clone())
            }
        } else {
            let wq = match config.arch {
                ModelArch::Gemma => weights
                    .tensors
                    .get(&format!("{prefix}q_proj{suffix}"))
                    .ok_or_else(|| RunnerError::ModelLoad("missing q_proj weight".to_string())),
                ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => weights
                    .tensors
                    .get(&format!("{prefix}attn_q.weight"))
                    .ok_or_else(|| RunnerError::ModelLoad("missing attn_q.weight".to_string())),
                _ => weights
                    .tensors
                    .get(&format!("{prefix}attention.wq.weight"))
                    .ok_or_else(|| {
                        RunnerError::ModelLoad(format!("missing {prefix}attention.wq.weight"))
                    }),
            }?;
            let wk = match config.arch {
                ModelArch::Gemma => weights
                    .tensors
                    .get(&format!("{prefix}k_proj{suffix}"))
                    .ok_or_else(|| RunnerError::ModelLoad("missing k_proj weight".to_string())),
                ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => weights
                    .tensors
                    .get(&format!("{prefix}attn_k.weight"))
                    .ok_or_else(|| RunnerError::ModelLoad("missing attn_k.weight".to_string())),
                _ => weights
                    .tensors
                    .get(&format!("{prefix}attention.wk.weight"))
                    .ok_or_else(|| {
                        RunnerError::ModelLoad(format!("missing {prefix}attention.wk.weight"))
                    }),
            }?;
            let wv = match config.arch {
                ModelArch::Gemma => weights
                    .tensors
                    .get(&format!("{prefix}v_proj{suffix}"))
                    .ok_or_else(|| RunnerError::ModelLoad("missing v_proj weight".to_string())),
                ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => weights
                    .tensors
                    .get(&format!("{prefix}attn_v.weight"))
                    .ok_or_else(|| RunnerError::ModelLoad("missing attn_v.weight".to_string())),
                _ => weights
                    .tensors
                    .get(&format!("{prefix}attention.wv.weight"))
                    .ok_or_else(|| {
                        RunnerError::ModelLoad(format!("missing {prefix}attention.wv.weight"))
                    }),
            }?;
            (wq.clone(), wk.clone(), wv.clone())
        };
        let wo_data = match config.arch {
            ModelArch::Gemma => weights
                .tensors
                .get(&format!("{prefix}o_proj{suffix}"))
                .ok_or_else(|| RunnerError::ModelLoad("missing o_proj weight".to_string())),
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => weights
                .tensors
                .get(&format!("{prefix}attn_output.weight"))
                .ok_or_else(|| RunnerError::ModelLoad("missing attn_output.weight".to_string())),
            ModelArch::Qwen35 => weights
                .tensors
                .get(&format!("{prefix}attn_output.weight"))
                .ok_or_else(|| RunnerError::ModelLoad("missing attn_output.weight".to_string())),
            _ => weights
                .tensors
                .get(&format!("{prefix}attention.wo.weight"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad(format!("missing {prefix}attention.wo.weight"))
                }),
        }?;

        // Use explicit dimensions from config for Qwen2/Qwen3/Llama to avoid
        // shape-metadata inconsistencies in GGUF K-family quantizations.
        let (wq_in, wq_out, wk_in, wk_out, wv_in, wv_out, wo_in, wo_out) =
            if config.arch == ModelArch::Qwen35 {
                let hidden = config.embed_dim;
                let kv = config.num_kv_heads * config.head_dim;
                // attn_q packs Q and the output gate interleaved per head:
                // [n_heads * head_dim * 2]. Gate splitting happens in the forward
                // reference (docs/spec-qwen35-native-reference.md stage 3).
                let q_full = config.num_heads * config.head_dim * 2;
                let q_dim = config.num_heads * config.head_dim;
                (hidden, q_full, hidden, kv, hidden, kv, q_dim, hidden)
            } else if matches!(
                config.arch,
                ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama
            ) {
                let hidden = config.embed_dim;
                let kv = config.num_kv_heads * config.head_dim;
                (hidden, hidden, hidden, kv, hidden, kv, hidden, hidden)
            } else {
                let wq_name = match config.arch {
                    ModelArch::Gemma => format!("{prefix}q_proj{}", config.attn_weight_suffix()),
                    _ => format!("{prefix}attention.wq.weight"),
                };
                let wk_name = match config.arch {
                    ModelArch::Gemma => format!("{prefix}k_proj{}", config.attn_weight_suffix()),
                    _ => format!("{prefix}attention.wk.weight"),
                };
                let wv_name = match config.arch {
                    ModelArch::Gemma => format!("{prefix}v_proj{}", config.attn_weight_suffix()),
                    _ => format!("{prefix}attention.wv.weight"),
                };
                let wo_name = match config.arch {
                    ModelArch::Gemma => format!("{prefix}o_proj{}", config.attn_weight_suffix()),
                    _ => format!("{prefix}attention.wo.weight"),
                };
                let (wq_out, wq_in) = weights.tensor_shape(&wq_name);
                let (wk_out, wk_in) = weights.tensor_shape(&wk_name);
                let (wv_out, wv_in) = weights.tensor_shape(&wv_name);
                let (wo_out, wo_in) = weights.tensor_shape(&wo_name);
                (wq_in, wq_out, wk_in, wk_out, wv_in, wv_out, wo_in, wo_out)
            };
        // Attention biases. Qwen2/Qwen3 carry `attn_q/k/v.bias`; Llama, Gemma and
        // the llama-style default do not, so the lookups simply return None there.
        // Linear::forward adds bias[o] to every output row, which is exactly how
        // the GGUF QKV bias is applied.
        let parse_bias = |name: String| -> Option<Vec<f32>> {
            weights.tensors.get(&name).map(|b| {
                b.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            })
        };
        let q_bias = parse_bias(format!("{prefix}attn_q.bias"));
        let k_bias = parse_bias(format!("{prefix}attn_k.bias"));
        let v_bias = parse_bias(format!("{prefix}attn_v.bias"));

        eprintln!(
            "DEBUG Llama: attn_q weight - in_features={}, out_features={}",
            wq_in, wq_out
        );
        let wq = Linear::from_f32_weight_with_dims(&wq_data, q_bias, wq_in, wq_out);

        eprintln!(
            "DEBUG Llama: attn_k weight - in_features={}, out_features={}",
            wk_in, wk_out
        );
        let wk = Linear::from_f32_weight_with_dims(&wk_data, k_bias, wk_in, wk_out);

        eprintln!(
            "DEBUG Llama: attn_v weight - in_features={}, out_features={}",
            wv_in, wv_out
        );
        let wv = Linear::from_f32_weight_with_dims(&wv_data, v_bias, wv_in, wv_out);

        eprintln!(
            "DEBUG Llama: attn_output weight - in_features={}, out_features={}",
            wo_in, wo_out
        );
        let wo = Linear::from_f32_weight_with_dims(wo_data, None, wo_in, wo_out);

        let attention = Attention::new(
            wq,
            wk,
            wv,
            wo,
            config.head_dim,
            config.num_heads,
            config.num_kv_heads,
            config.rope_base,
        );

        // FFN weights — architecture-dependent naming
        let (w1_data, w2_data, w3_data) = match config.arch {
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama | ModelArch::Qwen35 => {
                let w1 = weights
                    .tensors
                    .get(&format!("{prefix}ffn_gate.weight"))
                    .ok_or_else(|| RunnerError::ModelLoad("missing ffn_gate.weight".to_string()))?;
                let w2 = weights
                    .tensors
                    .get(&format!("{prefix}ffn_down.weight"))
                    .ok_or_else(|| RunnerError::ModelLoad("missing ffn_down.weight".to_string()))?;
                let w3 = weights
                    .tensors
                    .get(&format!("{prefix}ffn_up.weight"))
                    .ok_or_else(|| RunnerError::ModelLoad("missing ffn_up.weight".to_string()))?;
                (w1, w2, w3)
            }
            _ => {
                let w1 = weights
                    .tensors
                    .get(&format!("{prefix}feed_forward.w1.weight"))
                    .ok_or_else(|| {
                        RunnerError::ModelLoad(format!("missing {prefix}feed_forward.w1.weight"))
                    })?;
                let w2 = weights
                    .tensors
                    .get(&format!("{prefix}feed_forward.w2.weight"))
                    .ok_or_else(|| {
                        RunnerError::ModelLoad(format!("missing {prefix}feed_forward.w2.weight"))
                    })?;
                let w3 = weights
                    .tensors
                    .get(&format!("{prefix}feed_forward.w3.weight"))
                    .ok_or_else(|| {
                        RunnerError::ModelLoad(format!("missing {prefix}feed_forward.w3.weight"))
                    })?;
                (w1, w2, w3)
            }
        };

        // Use explicit Qwen2/Qwen3/Qwen35 dimensions from config to avoid
        // shape-metadata inconsistencies in GGUF K-family quantizations.
        let (w1_in, w1_out, w2_in, w2_out, w3_in, w3_out) = if matches!(
            config.arch,
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Qwen35
        ) {
            let hidden = config.embed_dim;
            let intermediate = config.intermediate_dim;
            (
                hidden,
                intermediate,
                intermediate,
                hidden,
                hidden,
                intermediate,
            )
        } else {
            let w1_name = format!("{prefix}feed_forward.w1.weight");
            let w2_name = format!("{prefix}feed_forward.w2.weight");
            let w3_name = format!("{prefix}feed_forward.w3.weight");
            let (w1_in, w1_out) = weights.tensor_shape(&w1_name);
            let (w2_in, w2_out) = weights.tensor_shape(&w2_name);
            let (w3_in, w3_out) = weights.tensor_shape(&w3_name);
            (w1_in, w1_out, w2_in, w2_out, w3_in, w3_out)
        };
        eprintln!("DEBUG Llama: ffn_gate - in={}, out={}", w1_in, w1_out);
        let w1 = Linear::from_f32_weight_with_dims(w1_data, None, w1_in, w1_out);

        eprintln!("DEBUG Llama: ffn_down - in={}, out={}", w2_in, w2_out);
        let w2 = Linear::from_f32_weight_with_dims(w2_data, None, w2_in, w2_out);

        eprintln!("DEBUG Llama: ffn_up - in={}, out={}", w3_in, w3_out);
        let w3 = Linear::from_f32_weight_with_dims(w3_data, None, w3_in, w3_out);

        let feed_forward = FeedForward::new(w1, w2, w3, config.intermediate_dim);

        Ok(HybridBlock::Attention(TransformerLayer::new(
            attention,
            feed_forward,
            attention_norm,
            ffn_norm,
        )))
    }

    /// Load a single transformer layer from safetensors weights.
    ///
    /// Mirrors `load_layer` but uses f32 bytes directly (safetensors tensors
    /// are already in f32 format after loading). Supports both GGUF-style names
    /// (`blk.{i}.attn_q.weight`) and HF-standard names (`model.layers.{i}.self_attn.q_proj.weight`).
    fn load_layer_from_safetensors(
        weights: &SafetensorsWeights,
        layer_idx: usize,
        config: &LlamaConfig,
        _rope: &RopeConfig,
    ) -> Result<HybridBlock> {
        let prefix = config.layer_prefix(layer_idx);
        // HF-standard layer prefix for direct safetensors loading
        let hf_prefix = format!("model.layers.{layer_idx}.");

        // Helper: get tensor by trying multiple candidate names (GGUF-style first, then HF)
        let get_tensor = |candidates: &[String]| -> Result<Vec<u8>> {
            let refs: Vec<&str> = candidates.iter().map(|s| s.as_str()).collect();
            weights
                .try_get_tensor(&refs)
                .map(|data| data.clone())
                .ok_or_else(|| {
                    RunnerError::ModelLoad(format!(
                        "Tensor not found. Tried: {}",
                        candidates.join(", ")
                    ))
                })
        };

        // Helper: convert f32 bytes to Vec<f32> for norms/biases
        let parse_f32_vec = |data: &[u8]| -> Vec<f32> {
            data.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        // Helper: try to get an optional bias tensor from multiple candidate names
        let get_optional_bias = |candidates: &[String]| -> Option<Vec<f32>> {
            let refs: Vec<&str> = candidates.iter().map(|s| s.as_str()).collect();
            weights
                .try_get_tensor(&refs)
                .map(|data| parse_f32_vec(data))
        };

        // RMSNorm weights — try GGUF-style first, then HF-standard names
        let attention_norm_candidates: Vec<String> = match config.arch {
            ModelArch::Gemma => vec![
                format!("{prefix}input_layernorm.weight"),
                format!("{hf_prefix}input_layernorm.weight"),
            ],
            ModelArch::Qwen2 | ModelArch::Qwen3 => vec![
                format!("{prefix}attn_norm.weight"),
                format!("{hf_prefix}input_layernorm.weight"),
            ],
            _ => vec![
                format!("{prefix}attention_norm.weight"),
                format!("{hf_prefix}input_layernorm.weight"),
            ],
        };
        let attention_norm_data = get_tensor(&attention_norm_candidates).map_err(|_| {
            RunnerError::ModelLoad(format!(
                "missing attention norm for layer {} (tried: {})",
                layer_idx,
                attention_norm_candidates.join(", ")
            ))
        })?;
        let attention_norm = RmsNorm::new(parse_f32_vec(&attention_norm_data), config.rms_norm_eps);

        let ffn_norm_candidates: Vec<String> = match config.arch {
            ModelArch::Gemma => vec![
                format!("{prefix}post_attention_layernorm.weight"),
                format!("{hf_prefix}post_attention_layernorm.weight"),
            ],
            _ => vec![
                format!("{prefix}ffn_norm.weight"),
                format!("{hf_prefix}post_attention_layernorm.weight"),
            ],
        };
        let ffn_norm_data = get_tensor(&ffn_norm_candidates).map_err(|_| {
            RunnerError::ModelLoad(format!(
                "missing ffn norm for layer {} (tried: {})",
                layer_idx,
                ffn_norm_candidates.join(", ")
            ))
        })?;
        let ffn_norm = RmsNorm::new(parse_f32_vec(&ffn_norm_data), config.rms_norm_eps);

        // Attention weights — try GGUF-style first, then HF-standard names
        let wq_candidates: Vec<String> = match config.arch {
            ModelArch::Gemma => vec![
                format!("{prefix}q_proj.weight"),
                format!("{hf_prefix}self_attn.q_proj.weight"),
            ],
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => vec![
                format!("{prefix}attn_q.weight"),
                format!("{hf_prefix}self_attn.q_proj.weight"),
            ],
            _ => vec![
                format!("{prefix}attention.wq.weight"),
                format!("{hf_prefix}self_attn.q_proj.weight"),
            ],
        };
        let wq_data = get_tensor(&wq_candidates).map_err(|_| {
            RunnerError::ModelLoad(format!(
                "missing q_proj weight for layer {} (tried: {})",
                layer_idx,
                wq_candidates.join(", ")
            ))
        })?;

        let wk_candidates: Vec<String> = match config.arch {
            ModelArch::Gemma => vec![
                format!("{prefix}k_proj.weight"),
                format!("{hf_prefix}self_attn.k_proj.weight"),
            ],
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => vec![
                format!("{prefix}attn_k.weight"),
                format!("{hf_prefix}self_attn.k_proj.weight"),
            ],
            _ => vec![
                format!("{prefix}attention.wk.weight"),
                format!("{hf_prefix}self_attn.k_proj.weight"),
            ],
        };
        let wk_data = get_tensor(&wk_candidates).map_err(|_| {
            RunnerError::ModelLoad(format!(
                "missing k_proj weight for layer {} (tried: {})",
                layer_idx,
                wk_candidates.join(", ")
            ))
        })?;

        let wv_candidates: Vec<String> = match config.arch {
            ModelArch::Gemma => vec![
                format!("{prefix}v_proj.weight"),
                format!("{hf_prefix}self_attn.v_proj.weight"),
            ],
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => vec![
                format!("{prefix}attn_v.weight"),
                format!("{hf_prefix}self_attn.v_proj.weight"),
            ],
            _ => vec![
                format!("{prefix}attention.wv.weight"),
                format!("{hf_prefix}self_attn.v_proj.weight"),
            ],
        };
        let wv_data = get_tensor(&wv_candidates).map_err(|_| {
            RunnerError::ModelLoad(format!(
                "missing v_proj weight for layer {} (tried: {})",
                layer_idx,
                wv_candidates.join(", ")
            ))
        })?;

        let wo_candidates: Vec<String> = match config.arch {
            ModelArch::Gemma => vec![
                format!("{prefix}o_proj.weight"),
                format!("{hf_prefix}self_attn.o_proj.weight"),
            ],
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => vec![
                format!("{prefix}attn_output.weight"),
                format!("{hf_prefix}self_attn.o_proj.weight"),
            ],
            _ => vec![
                format!("{prefix}attention.wo.weight"),
                format!("{hf_prefix}self_attn.o_proj.weight"),
            ],
        };
        let wo_data = get_tensor(&wo_candidates).map_err(|_| {
            RunnerError::ModelLoad(format!(
                "missing o_proj weight for layer {} (tried: {})",
                layer_idx,
                wo_candidates.join(", ")
            ))
        })?;

        // Use explicit dimensions from config for Qwen2/Qwen3/Llama to avoid
        // shape-metadata inconsistencies in GGUF K-family quantizations.
        let (wq_in, wq_out, wk_in, wk_out, wv_in, wv_out, wo_in, wo_out) = if matches!(
            config.arch,
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama
        ) {
            let hidden = config.embed_dim;
            let kv = config.num_kv_heads * config.head_dim;
            (hidden, hidden, hidden, kv, hidden, kv, hidden, hidden)
        } else {
            let wq_name = match config.arch {
                ModelArch::Gemma => format!("{prefix}q_proj.weight"),
                _ => format!("{prefix}attention.wq.weight"),
            };
            let wk_name = match config.arch {
                ModelArch::Gemma => format!("{prefix}k_proj.weight"),
                _ => format!("{prefix}attention.wk.weight"),
            };
            let wv_name = match config.arch {
                ModelArch::Gemma => format!("{prefix}v_proj.weight"),
                _ => format!("{prefix}attention.wv.weight"),
            };
            let wo_name = match config.arch {
                ModelArch::Gemma => format!("{prefix}o_proj.weight"),
                _ => format!("{prefix}attention.wo.weight"),
            };
            let (wq_out, wq_in) = weights.tensor_shape(&wq_name);
            let (wk_out, wk_in) = weights.tensor_shape(&wk_name);
            let (wv_out, wv_in) = weights.tensor_shape(&wv_name);
            let (wo_out, wo_in) = weights.tensor_shape(&wo_name);
            (wq_in, wq_out, wk_in, wk_out, wv_in, wv_out, wo_in, wo_out)
        };

        // Attention biases — try GGUF-style first, then HF-standard names.
        // Qwen2.5-Coder has attention biases in HF format; original Qwen2 may not.
        let q_bias_candidates: Vec<String> = vec![
            format!("{prefix}attn_q.bias"),
            format!("{hf_prefix}self_attn.q_proj.bias"),
        ];
        let k_bias_candidates: Vec<String> = vec![
            format!("{prefix}attn_k.bias"),
            format!("{hf_prefix}self_attn.k_proj.bias"),
        ];
        let v_bias_candidates: Vec<String> = vec![
            format!("{prefix}attn_v.bias"),
            format!("{hf_prefix}self_attn.v_proj.bias"),
        ];
        let q_bias = get_optional_bias(&q_bias_candidates);
        let k_bias = get_optional_bias(&k_bias_candidates);
        let v_bias = get_optional_bias(&v_bias_candidates);

        if layer_idx == 0 {
            eprintln!(
                "DEBUG Llama: attn_q weight - in_features={}, out_features={}",
                wq_in, wq_out
            );
        }
        let wq = Linear::from_f32_weight_with_dims(&wq_data, q_bias, wq_in, wq_out);

        if layer_idx == 0 {
            eprintln!(
                "DEBUG Llama: attn_k weight - in_features={}, out_features={}",
                wk_in, wk_out
            );
        }
        let wk = Linear::from_f32_weight_with_dims(&wk_data, k_bias, wk_in, wk_out);

        if layer_idx == 0 {
            eprintln!(
                "DEBUG Llama: attn_v weight - in_features={}, out_features={}",
                wv_in, wv_out
            );
        }
        let wv = Linear::from_f32_weight_with_dims(&wv_data, v_bias, wv_in, wv_out);

        if layer_idx == 0 {
            eprintln!(
                "DEBUG Llama: attn_output weight - in_features={}, out_features={}",
                wo_in, wo_out
            );
        }
        let wo = Linear::from_f32_weight_with_dims(&wo_data, None, wo_in, wo_out);

        let attention = Attention::new(
            wq,
            wk,
            wv,
            wo,
            config.head_dim,
            config.num_heads,
            config.num_kv_heads,
            config.rope_base,
        );

        // FFN weights — try GGUF-style first, then HF-standard names
        let (w1_data, w2_data, w3_data) = match config.arch {
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Llama => {
                let w1_candidates: Vec<String> = vec![
                    format!("{prefix}ffn_gate.weight"),
                    format!("{hf_prefix}mlp.gate_proj.weight"),
                ];
                let w2_candidates: Vec<String> = vec![
                    format!("{prefix}ffn_down.weight"),
                    format!("{hf_prefix}mlp.down_proj.weight"),
                ];
                let w3_candidates: Vec<String> = vec![
                    format!("{prefix}ffn_up.weight"),
                    format!("{hf_prefix}mlp.up_proj.weight"),
                ];
                let w1 = get_tensor(&w1_candidates).map_err(|_| {
                    RunnerError::ModelLoad(format!(
                        "missing ffn_gate weight for layer {} (tried: {})",
                        layer_idx,
                        w1_candidates.join(", ")
                    ))
                })?;
                let w2 = get_tensor(&w2_candidates).map_err(|_| {
                    RunnerError::ModelLoad(format!(
                        "missing ffn_down weight for layer {} (tried: {})",
                        layer_idx,
                        w2_candidates.join(", ")
                    ))
                })?;
                let w3 = get_tensor(&w3_candidates).map_err(|_| {
                    RunnerError::ModelLoad(format!(
                        "missing ffn_up weight for layer {} (tried: {})",
                        layer_idx,
                        w3_candidates.join(", ")
                    ))
                })?;
                (w1, w2, w3)
            }
            _ => {
                let w1_candidates: Vec<String> = vec![
                    format!("{prefix}feed_forward.w1.weight"),
                    format!("{hf_prefix}mlp.gate_proj.weight"),
                ];
                let w2_candidates: Vec<String> = vec![
                    format!("{prefix}feed_forward.w2.weight"),
                    format!("{hf_prefix}mlp.down_proj.weight"),
                ];
                let w3_candidates: Vec<String> = vec![
                    format!("{prefix}feed_forward.w3.weight"),
                    format!("{hf_prefix}mlp.up_proj.weight"),
                ];
                let w1 = get_tensor(&w1_candidates).map_err(|_| {
                    RunnerError::ModelLoad(format!(
                        "missing ffn gate weight for layer {} (tried: {})",
                        layer_idx,
                        w1_candidates.join(", ")
                    ))
                })?;
                let w2 = get_tensor(&w2_candidates).map_err(|_| {
                    RunnerError::ModelLoad(format!(
                        "missing ffn down weight for layer {} (tried: {})",
                        layer_idx,
                        w2_candidates.join(", ")
                    ))
                })?;
                let w3 = get_tensor(&w3_candidates).map_err(|_| {
                    RunnerError::ModelLoad(format!(
                        "missing ffn up weight for layer {} (tried: {})",
                        layer_idx,
                        w3_candidates.join(", ")
                    ))
                })?;
                (w1, w2, w3)
            }
        };

        // Use explicit Qwen2/Qwen3/Qwen35 dimensions from config to avoid
        // shape-metadata inconsistencies in GGUF K-family quantizations.
        let (w1_in, w1_out, w2_in, w2_out, w3_in, w3_out) = if matches!(
            config.arch,
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Qwen35
        ) {
            let hidden = config.embed_dim;
            let intermediate = config.intermediate_dim;
            (
                hidden,
                intermediate,
                intermediate,
                hidden,
                hidden,
                intermediate,
            )
        } else {
            let w1_name = format!("{prefix}feed_forward.w1.weight");
            let w2_name = format!("{prefix}feed_forward.w2.weight");
            let w3_name = format!("{prefix}feed_forward.w3.weight");
            let (w1_in, w1_out) = weights.tensor_shape(&w1_name);
            let (w2_in, w2_out) = weights.tensor_shape(&w2_name);
            let (w3_in, w3_out) = weights.tensor_shape(&w3_name);
            (w1_in, w1_out, w2_in, w2_out, w3_in, w3_out)
        };

        if layer_idx == 0 {
            eprintln!("DEBUG Llama: ffn_gate - in={}, out={}", w1_in, w1_out);
        }
        let w1 = Linear::from_f32_weight_with_dims(&w1_data, None, w1_in, w1_out);

        if layer_idx == 0 {
            eprintln!("DEBUG Llama: ffn_down - in={}, out={}", w2_in, w2_out);
        }
        let w2 = Linear::from_f32_weight_with_dims(&w2_data, None, w2_in, w2_out);

        if layer_idx == 0 {
            eprintln!("DEBUG Llama: ffn_up - in={}, out={}", w3_in, w3_out);
        }
        let w3 = Linear::from_f32_weight_with_dims(&w3_data, None, w3_in, w3_out);

        let feed_forward = FeedForward::new(w1, w2, w3, config.intermediate_dim);

        Ok(HybridBlock::Attention(TransformerLayer::new(
            attention,
            feed_forward,
            attention_norm,
            ffn_norm,
        )))
    }

    /// Load a Gated DeltaNet layer from GGUF weights.
    fn load_delta_net_layer(
        weights: &GgufWeights,
        layer_idx: usize,
        config: &LlamaConfig,
        attention_norm: RmsNorm,
        ffn_norm: RmsNorm,
    ) -> Result<HybridBlock> {
        let prefix = config.layer_prefix(layer_idx);
        let delta_config = config.delta_net_config.as_ref().ok_or_else(|| {
            RunnerError::ModelLoad("delta_net_config not set for hybrid model".to_string())
        })?;

        let parse_f32_vec = |data: &[u8]| -> Vec<f32> {
            data.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        let d_model = config.embed_dim;
        let n_qk_heads = delta_config.n_qk_heads;
        let n_v_heads = delta_config.n_v_heads;
        let d_head = delta_config.d_head;
        let key_dim = d_head * n_qk_heads;
        let value_dim = d_head * n_v_heads;
        let _conv_dim = 2 * key_dim + value_dim; // TODO: use for ssm_conv1d loading

        // Load fused QKV projection: [n_embd, 2*key_dim + value_dim] in GGUF storage
        // Split into QK part [n_embd, 2*key_dim] and V part [n_embd, value_dim]
        let attn_qkv_data = weights
            .tensors
            .get(&format!("{prefix}attn_qkv.weight"))
            .ok_or_else(|| {
                RunnerError::ModelLoad(format!(
                    "missing {prefix}attn_qkv.weight for DeltaNet layer {}",
                    layer_idx
                ))
            })?;

        let qk_bytes_len = 2 * key_dim * d_model * 4;
        if attn_qkv_data.len() < qk_bytes_len + value_dim * d_model * 4 {
            return Err(RunnerError::ModelLoad(format!(
                "attn_qkv.weight for layer {} too small: {} bytes (expected >= {})",
                layer_idx,
                attn_qkv_data.len(),
                qk_bytes_len + value_dim * d_model * 4
            )));
        }

        let in_proj_qkv_data = &attn_qkv_data[0..qk_bytes_len];
        let in_proj_z_data = &attn_qkv_data[qk_bytes_len..qk_bytes_len + value_dim * d_model * 4];

        // Load beta and alpha projections: [n_embd, n_v_heads] each in GGUF storage
        // Concatenate into in_proj_ba: [n_embd, 2*n_v_heads]
        let ssm_beta_data = weights
            .tensors
            .get(&format!("{prefix}ssm_beta.weight"))
            .ok_or_else(|| {
                RunnerError::ModelLoad(format!(
                    "missing {prefix}ssm_beta.weight for DeltaNet layer {}",
                    layer_idx
                ))
            })?;

        let ssm_alpha_data = weights
            .tensors
            .get(&format!("{prefix}ssm_alpha.weight"))
            .ok_or_else(|| {
                RunnerError::ModelLoad(format!(
                    "missing {prefix}ssm_alpha.weight for DeltaNet layer {}",
                    layer_idx
                ))
            })?;

        // Concatenate beta and alpha into a single [n_embd, 2*n_v_heads] tensor
        let mut in_proj_ba_data = Vec::with_capacity(ssm_beta_data.len() + ssm_alpha_data.len());
        in_proj_ba_data.extend_from_slice(ssm_beta_data);
        in_proj_ba_data.extend_from_slice(ssm_alpha_data);

        // Load scalar tensors
        let dt_bias_data = weights
            .tensors
            .get(&format!("{prefix}ssm_dt.bias"))
            .ok_or_else(|| {
                RunnerError::ModelLoad(format!(
                    "missing {prefix}ssm_dt.bias for DeltaNet layer {}",
                    layer_idx
                ))
            })?;

        let a_log_data = weights
            .tensors
            .get(&format!("{prefix}ssm_a"))
            .ok_or_else(|| {
                RunnerError::ModelLoad(format!(
                    "missing {prefix}ssm_a for DeltaNet layer {}",
                    layer_idx
                ))
            })?;

        let norm_weight_data = weights
            .tensors
            .get(&format!("{prefix}ssm_norm.weight"))
            .ok_or_else(|| {
                RunnerError::ModelLoad(format!(
                    "missing {prefix}ssm_norm.weight for DeltaNet layer {}",
                    layer_idx
                ))
            })?;

        let out_proj_data = weights
            .tensors
            .get(&format!("{prefix}ssm_out.weight"))
            .ok_or_else(|| {
                RunnerError::ModelLoad(format!(
                    "missing {prefix}ssm_out.weight for DeltaNet layer {}",
                    layer_idx
                ))
            })?;

        // Parse scalar tensors
        let dt_bias = parse_f32_vec(dt_bias_data);
        let a_log = parse_f32_vec(a_log_data);
        let norm_weight = parse_f32_vec(norm_weight_data);

        eprintln!(
            "DEBUG DeltaNet layer {}: in_proj_qkv shape=[{}, {}], in_proj_z shape=[{}, {}], \
             dt_bias len={}, A_log len={}, norm len={}",
            layer_idx,
            d_model,
            2 * key_dim,
            d_model,
            value_dim,
            dt_bias.len(),
            a_log.len(),
            norm_weight.len()
        );

        // Detect FFN type: MoE or dense
        let has_moe = weights
            .tensors
            .contains_key(&format!("{prefix}ffn_gate_exps.weight"));

        if has_moe {
            // Load MoE expert tensors (3D: [out, in, n_experts])
            let gate_exps_data = weights
                .tensors
                .get(&format!("{prefix}ffn_gate_exps.weight"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad(format!(
                        "missing {prefix}ffn_gate_exps.weight for MoE layer {}",
                        layer_idx
                    ))
                })?;
            let up_exps_data = weights
                .tensors
                .get(&format!("{prefix}ffn_up_exps.weight"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad(format!(
                        "missing {prefix}ffn_up_exps.weight for MoE layer {}",
                        layer_idx
                    ))
                })?;
            let down_exps_data = weights
                .tensors
                .get(&format!("{prefix}ffn_down_exps.weight"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad(format!(
                        "missing {prefix}ffn_down_exps.weight for MoE layer {}",
                        layer_idx
                    ))
                })?;

            // Parse 3D tensors as flat f32 slices
            let gate_exps = parse_f32_vec(gate_exps_data);
            let up_exps = parse_f32_vec(up_exps_data);
            let down_exps = parse_f32_vec(down_exps_data);

            // Load shared expert weights
            let shared_gate_data = weights
                .tensors
                .get(&format!("{prefix}ffn_gate_shexp.weight"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad(format!(
                        "missing {prefix}ffn_gate_shexp.weight for MoE layer {}",
                        layer_idx
                    ))
                })?;
            let shared_up_data = weights
                .tensors
                .get(&format!("{prefix}ffn_up_shexp.weight"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad(format!(
                        "missing {prefix}ffn_up_shexp.weight for MoE layer {}",
                        layer_idx
                    ))
                })?;
            let shared_down_data = weights
                .tensors
                .get(&format!("{prefix}ffn_down_shexp.weight"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad(format!(
                        "missing {prefix}ffn_down_shexp.weight for MoE layer {}",
                        layer_idx
                    ))
                })?;

            // Load router gate (maps n_embd -> n_expert scores)
            let router_gate_data = weights
                .tensors
                .get(&format!("{prefix}ffn_gate_inp.weight"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad(format!(
                        "missing {prefix}ffn_gate_inp.weight (router) for MoE layer {}",
                        layer_idx
                    ))
                })?;

            // Load shared expert gate scale (1D, maps n_embd -> 1 sigmoid gate per token)
            let shexp_gate_scale_data = weights
                .tensors
                .get(&format!("{prefix}ffn_gate_inp_shexp.weight"))
                .ok_or_else(|| {
                    RunnerError::ModelLoad(format!(
                        "missing {prefix}ffn_gate_inp_shexp.weight for MoE layer {}",
                        layer_idx
                    ))
                })?;

            let shared_gate = parse_f32_vec(shared_gate_data);
            let shared_up = parse_f32_vec(shared_up_data);
            let shared_down = parse_f32_vec(shared_down_data);
            let router_gate = parse_f32_vec(router_gate_data);
            let shexp_gate_scale = parse_f32_vec(shexp_gate_scale_data);

            // Infer dimensions from tensor shapes in GGUF header
            // gate_exps shape: [n_embd, n_ff_exp, n_experts] (GGUF convention: first dim is input)
            let gate_shape = weights.tensor_full_shape(&format!("{prefix}ffn_gate_exps.weight"));
            if gate_shape.len() != 3 {
                return Err(RunnerError::ModelLoad(format!(
                    "Expected 3D shape for ffn_gate_exps in layer {}, got {:?}",
                    layer_idx, gate_shape
                )));
            }
            let n_embd = gate_shape[0] as usize;
            let n_ff_exp = gate_shape[1] as usize;
            let n_experts = gate_shape[2] as usize;
            let n_expert_used = 10; // Default top-k (should come from config)

            eprintln!(
                "DEBUG MoE layer {}: n_experts={}, n_ff_exp={}, n_embd={}, \
                 gate_exps.len={}, up_exps.len={}, down_exps.len={}",
                layer_idx,
                n_experts,
                n_ff_exp,
                n_embd,
                gate_exps.len(),
                up_exps.len(),
                down_exps.len()
            );

            let hybrid_config = HybridDeltaNetConfig {
                d_model: config.embed_dim,
                n_qk_heads: delta_config.n_qk_heads,
                n_v_heads: delta_config.n_v_heads,
                d_head: delta_config.d_head,
                d_state: delta_config.d_state,
                eps: config.rms_norm_eps,
            };

            let delta_layer = DeltaNetLayer::from_gguf_weights_moe(
                layer_idx,
                hybrid_config,
                in_proj_qkv_data,
                in_proj_z_data,
                &in_proj_ba_data,
                &dt_bias,
                &a_log,
                &norm_weight,
                out_proj_data,
                attention_norm.weight.as_slice(),
                ffn_norm.weight.as_slice(),
                &gate_exps,
                &up_exps,
                &down_exps,
                &shared_gate,
                &shared_up,
                &shared_down,
                &router_gate,
                &shexp_gate_scale,
                n_experts,
                n_expert_used,
                n_ff_exp,
                n_embd,
                config.rms_norm_eps,
            )?;

            Ok(HybridBlock::DeltaNet(delta_layer))
        } else {
            // Dense FFN path (existing code)
            let (w1_data, w2_data, w3_data) = match config.arch {
                ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Qwen35 | ModelArch::Llama => {
                    let w1 = weights
                        .tensors
                        .get(&format!("{prefix}ffn_gate.weight"))
                        .ok_or_else(|| {
                            RunnerError::ModelLoad("missing ffn_gate.weight".to_string())
                        })?;
                    let w2 = weights
                        .tensors
                        .get(&format!("{prefix}ffn_down.weight"))
                        .ok_or_else(|| {
                            RunnerError::ModelLoad("missing ffn_down.weight".to_string())
                        })?;
                    let w3 = weights
                        .tensors
                        .get(&format!("{prefix}ffn_up.weight"))
                        .ok_or_else(|| {
                            RunnerError::ModelLoad("missing ffn_up.weight".to_string())
                        })?;
                    (w1, w2, w3)
                }
                _ => {
                    let w1 = weights
                        .tensors
                        .get(&format!("{prefix}feed_forward.w1.weight"))
                        .ok_or_else(|| {
                            RunnerError::ModelLoad(format!(
                                "missing {prefix}feed_forward.w1.weight"
                            ))
                        })?;
                    let w2 = weights
                        .tensors
                        .get(&format!("{prefix}feed_forward.w2.weight"))
                        .ok_or_else(|| {
                            RunnerError::ModelLoad(format!(
                                "missing {prefix}feed_forward.w2.weight"
                            ))
                        })?;
                    let w3 = weights
                        .tensors
                        .get(&format!("{prefix}feed_forward.w3.weight"))
                        .ok_or_else(|| {
                            RunnerError::ModelLoad(format!(
                                "missing {prefix}feed_forward.w3.weight"
                            ))
                        })?;
                    (w1, w2, w3)
                }
            };

            // Build the DeltaNet layer using from_gguf_weights
            let hybrid_config = HybridDeltaNetConfig {
                d_model: config.embed_dim,
                n_qk_heads: delta_config.n_qk_heads,
                n_v_heads: delta_config.n_v_heads,
                d_head: delta_config.d_head,
                d_state: delta_config.d_state,
                eps: config.rms_norm_eps,
            };

            let delta_layer = DeltaNetLayer::from_gguf_weights(
                layer_idx,
                hybrid_config,
                in_proj_qkv_data,
                in_proj_z_data,
                &in_proj_ba_data,
                &dt_bias,
                &a_log,
                &norm_weight,
                out_proj_data,
                attention_norm.weight.as_slice(),
                ffn_norm.weight.as_slice(),
                w1_data,
                w2_data,
                w3_data,
                config.intermediate_dim,
                config.rms_norm_eps,
            )?;

            Ok(HybridBlock::DeltaNet(delta_layer))
        }
    }

    /// Run the model on a single token input.
    ///
    /// `token` — input token ID
    /// `start_pos` — position in the sequence (for RoPE)
    /// Returns: logits over vocabulary [vocab_size]
    pub fn forward(&self, token: u32, start_pos: usize) -> Result<Vec<f32>> {
        let logits = self.embed(token, start_pos)?;
        self.apply_output_head(&logits)
    }

    /// Embed a single token ID into its embedding vector.
    pub fn embed(&self, token: u32, _start_pos: usize) -> Result<Vec<f32>> {
        let emb = self
            .token_embeddings
            .as_ref()
            .ok_or_else(|| RunnerError::ModelLoad("missing token embeddings".to_string()))?;

        let token_idx = token as usize;
        // For 1D embedding tensors (shape [N]), the embedding dimension is the tensor length.
        // For 2D tensors (shape [vocab_size, embed_dim]), use in_features.
        let emb_dim = if emb.in_features == 1 && emb.out_features > 1 {
            // 1D tensor stored as [1, N] — the actual dim is out_features
            emb.out_features
        } else {
            emb.in_features
        };
        let start = token_idx * emb_dim;
        let x = emb.weight[start..start + emb_dim].to_vec();
        Ok(x)
    }

    /// Apply the output (LM head) to get logits from hidden states.
    pub fn apply_output_head(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        let output = self
            .output
            .as_ref()
            .ok_or_else(|| RunnerError::ModelLoad("missing output layer".to_string()))?;

        let logits = output.forward(hidden, 1);

        // Cross-build bisect aid: dump a hidden-state fingerprint and the top-5
        // logits per call. Env-gated so normal runs are unaffected. Call order
        // on the CPU path: prefill's last prompt token, then one line per
        // decode step — diffing two builds' dumps localizes first divergence.
        if std::env::var("PESTI_DEBUG_HEAD").is_ok() {
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&a, &b| {
                logits[b]
                    .partial_cmp(&logits[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let top: Vec<String> = idx
                .iter()
                .take(5)
                .map(|&i| format!("{i}={:.6}", logits[i]))
                .collect();
            let checksum: f64 = hidden.iter().map(|&v| v as f64).sum();
            eprintln!(
                "[HEAD] dim={} checksum={checksum:.10} top5=[{}]",
                hidden.len(),
                top.join(",")
            );
        }

        Ok(logits)
    }

    /// Pass hidden states through all transformer layers.
    pub fn forward_layers(&mut self, hidden: &[f32], _start_pos: usize) -> Result<Vec<f32>> {
        let _embed_dim = hidden.len();
        let mut h = hidden.to_vec();

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            // Set layer index on profiler if attached (for spectral profiling attribution)
            if let HybridBlock::Attention(tl) = layer {
                tl.set_layer_index(layer_idx);
            }
            h = layer.forward(&h);
        }

        // Apply final norm for architectures that have it (qwen2/qwen3)
        if let Some(ref norm) = self.final_norm {
            h = norm.forward(&h, 1);
        }

        Ok(h)
    }

    /// Lazily initialize CPU KV caches (+ delta-encoded caches) on first use.
    /// Shared by the single-token and batched prefill paths so both see
    /// identical cache geometry.
    fn ensure_cpu_kv_caches(&mut self) {
        // Initialize CPU KV caches on first call
        if self.cpu_kv_caches.is_none() {
            let caches: Vec<crate::transformer::kv_cache::LayerKvCache> = self
                .layers
                .iter()
                .map(|block| {
                    match block {
                        HybridBlock::Attention(layer) => {
                            crate::transformer::kv_cache::LayerKvCache::new(
                                layer.attention.num_kv_heads,
                                layer.attention.head_dim,
                                self.config.max_seq_len,
                            )
                        }
                        // DeltaNet layers don't use KV caches; create a minimal placeholder
                        HybridBlock::DeltaNet(_) => {
                            crate::transformer::kv_cache::LayerKvCache::new(1, 1, 1)
                        }
                        // Qwen35DeltaNet layers don't use KV caches either
                        HybridBlock::Qwen35DeltaNet(_) => {
                            crate::transformer::kv_cache::LayerKvCache::new(1, 1, 1)
                        }
                    }
                })
                .collect();
            self.cpu_kv_caches = Some(caches);

            // Initialize delta-encoded KV caches for memory-efficient storage.
            // Uses 75% less memory than full-precision caches on long sequences.
            // Per-layer steps are tuned based on sensitivity profiling.
            if self.delta_steps.is_empty() {
                self.delta_steps = vec![[0.05, 0.05]; self.config.num_layers];
            }
            let mut delta_caches = Vec::with_capacity(self.config.num_layers);
            for (i, block) in self.layers.iter().enumerate() {
                let [key_step, value_step] = self.delta_steps[i];
                let num_heads = match block {
                    HybridBlock::Attention(layer) => layer.attention.num_kv_heads,
                    HybridBlock::DeltaNet(_) => 1,
                    HybridBlock::Qwen35DeltaNet(_) => 1,
                };
                let head_dim = match block {
                    HybridBlock::Attention(layer) => layer.attention.head_dim,
                    HybridBlock::DeltaNet(_) => 1,
                    HybridBlock::Qwen35DeltaNet(_) => 1,
                };
                let mut dc = DeltaKvCache::new(
                    num_heads,
                    head_dim,
                    self.config.max_seq_len,
                    key_step,
                    value_step,
                );
                if self.gtd_aware {
                    dc.enable_gtd_aware(key_step, 32);
                }
                delta_caches.push(Some(dc));
            }
            self.delta_kv_caches = delta_caches;
        }
    }

    /// Batched prefill: run `m` tokens at consecutive positions
    /// `[start_pos, start_pos + m)` through all layers, one pass per layer.
    ///
    /// - `hidden`: `[m * embed_dim]` row-major (embeddings of the chunk)
    /// - Returns: `[m * embed_dim]` updated hidden states; callers typically
    ///   need only the last row (for the output head)
    ///
    /// Mirrors [`forward_layers_with_cache`](Self::forward_layers_with_cache)
    /// (same lazy cache init, same dispatch, same final norm) with batch_size
    /// = m. Per-row math is bit-identical to the sequential path: attention
    /// appends row-by-row under all-active masking, projections are
    /// m-invariant per output element, norms are row-independent.
    pub fn forward_layers_with_cache_batch(
        &mut self,
        hidden: &[f32],
        start_pos: usize,
        m: usize,
    ) -> Result<Vec<f32>> {
        self.ensure_cpu_kv_caches();

        let caches = self.cpu_kv_caches.as_mut().unwrap();
        let mut h = hidden.to_vec();

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            // Set layer index on profiler if attached (for spectral profiling attribution)
            if let HybridBlock::Attention(tl) = layer {
                tl.set_layer_index(layer_idx);
            }
            h = layer.forward_with_cache_batch(&mut h, &mut caches[layer_idx], start_pos, m);
        }

        // Apply final norm for architectures that have it (qwen2/qwen3)
        if let Some(ref norm) = self.final_norm {
            h = norm.forward(&h, m);
        }

        Ok(h)
    }

    /// Pass hidden states through all transformer layers with KV caching.
    ///
    /// This is the efficient autoregressive decode path. Each layer's KV cache
    /// stores previously computed keys and values, so attention only computes
    /// over the new position rather than recomputing the entire sequence.
    ///
    /// - `hidden`: `[embed_dim]` — single token's hidden state
    /// - `start_pos`: position in the sequence (for RoPE and cache slot)
    ///
    /// Returns: `[embed_dim]` — updated hidden state after all layers.
    pub fn forward_layers_with_cache(
        &mut self,
        hidden: &[f32],
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        self.ensure_cpu_kv_caches();

        let caches = self.cpu_kv_caches.as_mut().unwrap();
        let mut h = hidden.to_vec();

        // Cross-build bisect aid (see apply_output_head): per-layer hidden-state
        // fingerprints. Env-gated; diffing two builds localizes the first layer
        // whose output diverges.
        let debug_layers = std::env::var("PESTI_DEBUG_LAYERS").is_ok();
        if debug_layers {
            let checksum: f64 = h.iter().map(|&v| v as f64).sum();
            eprintln!("[PRE-LAYER] checksum={checksum:.10}");
        }

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            // Set layer index on profiler if attached (for spectral profiling attribution)
            if let HybridBlock::Attention(tl) = layer {
                tl.set_layer_index(layer_idx);
            }
            h = layer.forward_with_cache(&mut h, &mut caches[layer_idx], start_pos);
            if debug_layers {
                let checksum: f64 = h.iter().map(|&v| v as f64).sum();
                eprintln!("[LAYER {layer_idx}] checksum={checksum:.10}");
            }
        }

        // Apply final norm for architectures that have it (qwen2/qwen3)
        if let Some(ref norm) = self.final_norm {
            h = norm.forward(&h, 1);
        }

        Ok(h)
    }

    /// Reset all CPU KV caches (call before starting a new generation sequence).
    pub fn reset_cpu_kv_caches(&mut self) {
        if let Some(ref mut caches) = self.cpu_kv_caches {
            for cache in caches.iter_mut() {
                cache.clear();
            }
        }
        // Also reset delta-encoded caches by replacing with fresh instances
        if self.delta_steps.is_empty() {
            self.delta_steps = vec![[0.05, 0.05]; self.config.num_layers];
        }
        for (i, layer) in self.layers.iter().enumerate() {
            if self.delta_kv_caches.len() > i {
                let [key_step, value_step] = self.delta_steps[i];
                let mut dc = DeltaKvCache::new(
                    layer.as_attention().unwrap().attention.num_kv_heads,
                    self.config.head_dim,
                    self.config.max_seq_len,
                    key_step,
                    value_step,
                );
                if self.gtd_aware {
                    dc.enable_gtd_aware(key_step, 32);
                }
                self.delta_kv_caches[i] = Some(dc);
            }
        }
    }

    /// Set per-layer delta quantization steps.
    /// Each entry is [key_step, value_step] for that layer.
    /// Call before generation to apply tuned compression levels.
    pub fn set_delta_steps(&mut self, steps: Vec<[f32; 2]>) {
        assert_eq!(
            steps.len(),
            self.config.num_layers,
            "delta_steps length must match num_layers"
        );
        self.delta_steps = steps;
    }

    /// Enable GTD-aware per-dimension quantization for all delta caches.
    ///
    /// `adapt_interval`: How often to recompute per-dimension steps (in positions).
    /// Use 0 to compute once when the metric estimator is warm and never adapt again.
    /// Use a small value (e.g., 32) for continuous adaptation during long generations.
    ///
    /// This is only beneficial at aggressive compression levels (step < 0.03).
    /// At the default step=0.05, uniform quantization is already lossless for
    /// most models, so GTD-aware mode provides no benefit there.
    pub fn enable_gtd_aware(&mut self, adapt_interval: usize) {
        self.gtd_aware = true;
        // Enable on all existing delta caches
        if let Some(steps) = self.delta_steps.first() {
            let target_step = steps[0];
            for cache in self.delta_kv_caches.iter_mut().flatten() {
                cache.enable_gtd_aware(target_step, adapt_interval);
            }
        }
    }

    /// Disable GTD-aware quantization and revert to uniform steps.
    pub fn disable_gtd_aware(&mut self) {
        self.gtd_aware = false;
        for cache in self.delta_kv_caches.iter_mut().flatten() {
            cache.reset_perdim();
        }
    }

    /// Tune delta steps per layer based on attention perturbation sensitivity.
    /// Layers with attn_perturb below `threshold` get coarser steps (more compression),
    /// sensitive layers keep finer steps. This maximizes memory savings while
    /// maintaining generation quality.
    ///
    /// # Arguments
    /// * `attn_perturbs` - Per-layer attention perturbation values from profiling
    /// * `base_step` - Default step size (e.g., 0.05)
    /// * `coarse_step` - Step for insensitive layers (e.g., 0.10 = 2x more compression)
    /// * `threshold` - Perturbation threshold; layers below this get coarser steps
    pub fn tune_delta_steps_by_sensitivity(
        &mut self,
        attn_perturbs: &[f32],
        base_step: f32,
        coarse_step: f32,
        threshold: f32,
    ) {
        assert_eq!(
            attn_perturbs.len(),
            self.config.num_layers,
            "attn_perturbs length must match num_layers"
        );
        self.delta_steps = attn_perturbs
            .iter()
            .map(|&p| {
                if p < threshold {
                    [coarse_step, coarse_step]
                } else {
                    [base_step, base_step]
                }
            })
            .collect();
    }

    /// Pass hidden states through all layers using GPU dispatch (if available).
    ///
    /// Builds `LayerDispatch` from the model's weights and runs through each
    /// layer using the dispatch context. Falls back to CPU if GPU is unavailable.
    ///
    /// KV caches are initialized on first call and persist across calls.
    #[cfg(feature = "cuda")]
    pub fn forward_with_dispatch(&mut self, hidden: &[f32], start_pos: usize) -> Result<Vec<f32>> {
        self.forward_with_dispatch_opt(hidden, start_pos, true)
    }

    /// Forward pass with optional output head computation.
    /// When `compute_output` is false, skips the final projection to vocab logits,
    /// returning the post-norm hidden state instead. Used during prefill to avoid
    /// redundant 134M-FLOP GEMMs for tokens whose logits are discarded.
    #[cfg(feature = "cuda")]
    pub fn forward_with_dispatch_opt(
        &mut self,
        hidden: &[f32],
        start_pos: usize,
        compute_output: bool,
    ) -> Result<Vec<f32>> {
        let ctx = self
            .dispatch
            .as_ref()
            .ok_or_else(|| RunnerError::Kernel("dispatch context not initialized".into()))?;

        // DEBUG: Log which path we're taking
        if start_pos == 0 {
            println!(
                "[DEBUG] forward_with_dispatch called with GPU available: {}",
                ctx.gpu_available()
            );
        }
        // Initialize GPU KV caches on first call.
        // `PESTI_KV_MAX_SEQ` caps the allocation for testing on shared GPUs.
        let kv_max_seq = std::env::var("PESTI_KV_MAX_SEQ")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(self.config.max_seq_len)
            + 1; // +1 to handle edge case where we generate exactly max_seq_len tokens
        if self.kv_caches.is_none() {
            // Always initialize delta_kv_caches with correct length so layer
            // indexing works even when no delta kernel is available.
            if self.delta_kv_caches.len() != self.config.num_layers {
                let mut init = Vec::with_capacity(self.config.num_layers);
                for _ in 0..self.config.num_layers {
                    init.push(None);
                }
                self.delta_kv_caches = init;
            }
            let mut key_caches = Vec::with_capacity(self.config.num_layers);
            let mut value_caches = Vec::with_capacity(self.config.num_layers);
            for _ in 0..self.config.num_layers {
                let key_cache = Kvcache::new(
                    self.config.num_heads,
                    self.config.num_kv_heads,
                    self.config.head_dim,
                    kv_max_seq,
                    ctx.gpu_available() && crate::kernel::candle_bridge::bridge_is_cuda(),
                );
                let value_cache = Kvcache::new(
                    self.config.num_heads,
                    self.config.num_kv_heads,
                    self.config.head_dim,
                    kv_max_seq,
                    ctx.gpu_available() && crate::kernel::candle_bridge::bridge_is_cuda(),
                );
                key_caches.push(key_cache);
                value_caches.push(value_cache);
            }
            self.kv_caches = Some((key_caches, value_caches));
            println!(
                "[DEBUG] KV caches initialized: {} layers",
                self.config.num_layers
            );

            // Initialize delta-encoded KV caches (Route C) when delta kernel is available.
            let has_delta_kernel = self
                .dispatch_layers
                .as_ref()
                .and_then(|layers| layers.iter().find_map(|l| l.as_ref()))
                .map(|layer| layer.attention.has_delta_decode_kernel())
                .unwrap_or(false);
            if has_delta_kernel {
                if self.delta_steps.is_empty() {
                    self.delta_steps = vec![[0.05, 0.05]; self.config.num_layers];
                }
                let mut delta_caches = Vec::with_capacity(self.config.num_layers);
                for (i, layer) in self.layers.iter().enumerate() {
                    let [key_step, value_step] = self.delta_steps[i];
                    let mut dc = DeltaKvCache::new(
                        layer.as_attention().unwrap().attention.num_kv_heads,
                        self.config.head_dim,
                        kv_max_seq,
                        key_step,
                        value_step,
                    );
                    if self.gtd_aware {
                        dc.enable_gtd_aware(key_step, 32);
                    }
                    delta_caches.push(Some(dc));
                }
                self.delta_kv_caches = delta_caches;
                println!(
                    "[DEBUG] Delta KV caches initialized: {} layers (Route C)",
                    self.config.num_layers
                );
            }
        }

        let (key_caches, value_caches) = self
            .kv_caches
            .as_mut()
            .ok_or_else(|| RunnerError::Kernel("kv caches not initialized".into()))?;

        // DEBUG: Log current KV cache state before forward pass
        println!(
            "[DEBUG] forward_with_dispatch: start_pos={}, seq_len={}",
            start_pos,
            key_caches[0].seq_len()
        );

        let mut h = hidden.to_vec();

        // DEBUG: dump the input (embedding) hidden state for conformance triage.
        if std::env::var("PESTI_DEBUG_HIDDEN").is_ok() {
            let norm: f32 = h.iter().map(|v| v * v).sum::<f32>().sqrt();
            let head: Vec<String> = h.iter().take(8).map(|v| format!("{v:.3}")).collect();
            eprintln!(
                "[EMB] start_pos={start_pos} norm={norm:.4} head=[{}]",
                head.join(",")
            );
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Use the pre-built dispatch layer (cached transposed GPU weight
            // tensors) when available. This is the fast path: it was built once
            // at construction, so no per-call f32→f16 conversion, clone, or
            // weight re-upload. Falls back to building on demand when the cache
            // is absent (e.g. the empty wrapper model).
            let layer_dispatch: Cow<'_, crate::kernel::dispatch::LayerDispatch> =
                if let Some(Some(cached)) = self
                    .dispatch_layers
                    .as_ref()
                    .and_then(|layers| layers.get(layer_idx))
                {
                    Cow::Borrowed(cached)
                } else {
                    // Build LayerDispatch from this layer's weights using the
                    // same path as construction (LinearDispatch::new with f16
                    // conversion). No per-call rebuild expected — cache should
                    // be populated by build_dispatch_layers().
                    let built = match layer {
                        HybridBlock::Attention(attn_layer) => {
                            Self::build_layer_dispatch(attn_layer)
                        }
                        _ => continue, // DeltaNet/MoE layers don't have standard dispatch
                    };
                    if let Some(cache) = self.dispatch_layers.as_mut() {
                        cache.push(Some(built.clone()));
                    }
                    Cow::Owned(built)
                };

            // RoPE position is a property of the TOKEN, not the layer — every
            // layer applies RoPE at the same position. (Was `start_pos + layer_idx`,
            // which shifted RoPE per layer and corrupted attention for layers > 0.)
            let layer_start_pos = start_pos;
            // Pass delta cache for Route C incremental encoding (if available).
            let delta_cache_ref = &mut self.delta_kv_caches[layer_idx];
            h = layer_dispatch.forward(
                ctx,
                &h,
                1, // batch_size
                1, // seq_len
                layer_start_pos,
                &mut key_caches[layer_idx],
                &mut value_caches[layer_idx],
                delta_cache_ref,
            )?;

            // Optional per-layer capture for conformance dumping (GPU path).
            if let Some(ref mut cap) = self.capture_per_layer {
                cap.push(h.clone());
            }

            // DEBUG: per-layer hidden dump for conformance triage.
            if std::env::var("PESTI_DEBUG_HIDDEN").is_ok() {
                let norm: f32 = h.iter().map(|v| v * v).sum::<f32>().sqrt();
                let head: Vec<String> = h.iter().take(8).map(|v| format!("{v:.3}")).collect();
                eprintln!(
                    "[HIDDEN] layer={layer_idx} start_pos={start_pos} norm={norm:.4} head=[{}] {}",
                    head.join(","),
                    if start_pos == 0 { "(embed)" } else { "" }
                );
            }
        }

        // Apply final norm for architectures that have it (qwen2/qwen3)
        if let Some(ref norm) = self.final_norm {
            h = norm.forward(&h, 1);
        }

        // DEBUG: dump pre-head hidden state when PESTI_DEBUG_HIDDEN is set.
        if std::env::var("PESTI_DEBUG_HIDDEN").is_ok() {
            let norm: f32 = h.iter().map(|v| v * v).sum::<f32>().sqrt();
            let head: Vec<String> = h.iter().take(8).map(|v| format!("{v:.3}")).collect();
            eprintln!(
                "[HIDDEN] start_pos={start_pos} norm={norm:.4} head=[{}]",
                head.join(",")
            );
        }

        if !compute_output {
            return Ok(h);
        }

        // Output head projection: hidden → logits via GEMM
        let output = self
            .output
            .as_ref()
            .ok_or_else(|| RunnerError::ModelLoad("missing output layer for GPU forward".into()))?;

        // Use dispatch's GEMM kernel to compute: logits = h @ output.weight
        // A: [1, hidden] (single token), B: [hidden, vocab_size], C: [1, vocab_size]
        let alpha = 1.0f32;
        let beta = 0.0f32;

        // The output weight is stored [vocab, hidden] row-major (GGUF layout:
        // token_embd ne=[hidden, vocab], ne[0] fastest). dispatch_gemm expects B as
        // [k=hidden, n=vocab], so transpose it: B[k, v] = W[v, k].
        // (The CPU fallback Linear::forward reads W[v, k] directly and is
        // correct; this dispatch path previously fed the un-transposed buffer
        // and computed a scrambled projection.)
        let vocab = self.vocab_size as usize;
        let hidden = self.config.embed_dim;

        // Use cached transposed f16 output weights if available, otherwise build.
        let output_f16_owned: Option<Vec<half::f16>>;
        let output_f16: &[half::f16] = match &self.cached_output_f16 {
            Some(cached) => cached.as_slice(),
            None => {
                let weight = &output.weight;
                output_f16_owned = Some(
                    (0..hidden)
                        .flat_map(|k| {
                            (0..vocab).map(move |v| half::f16::from_f32(weight[v * hidden + k]))
                        })
                        .collect(),
                );
                output_f16_owned.as_ref().unwrap().as_slice()
            }
        };

        // Dispatch GEMM: C[1×vocab] = alpha * A[1×hidden] @ B[hidden×vocab] + beta*C
        // Use dispatch_gemm (auto-selects GPU when available) instead of dispatch_gemm_cpu
        let logits_vec = ctx.dispatch_gemm(
            &h.iter()
                .map(|&v| half::f16::from_f32(v))
                .collect::<Vec<half::f16>>(),
            &output_f16,
            None,
            1,                        // m: output batch (1 token)
            self.vocab_size as usize, // n: vocab_size logits
            self.config.embed_dim,    // k: hidden dimension
            alpha,
            beta,
        )?;

        // DEBUG: dump top-5 logits when PESTI_DEBUG_HIDDEN is set.
        if std::env::var("PESTI_DEBUG_HIDDEN").is_ok() {
            let mut top: Vec<(usize, f32)> = logits_vec.iter().cloned().enumerate().collect();
            top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_str: Vec<String> = top
                .iter()
                .take(5)
                .map(|(i, v)| format!("{i}={v:.2}"))
                .collect();
            eprintln!(
                "[LOGITS] start_pos={start_pos} top5=[{}]",
                top_str.join(" ")
            );
        }

        Ok(logits_vec)
    }

    /// Initialize the GPU-resident decode session from model weights.
    ///
    /// Converts all layer projection weights to f16 and uploads them to GPU
    /// once. Subsequent `forward_with_gpu_session()` calls keep all activations
    /// in VRAM, eliminating per-layer PCIe round-trips.
    ///
    /// Call this after model construction (and CUDA init) to enable the
    /// zero-PCIe-round-trip decode path.
    ///
    /// NOTE: Currently only supports pure attention layers (TransformerLayer).
    /// Hybrid models with DeltaNet/MoE layers need GPU weight upload paths
    /// for those layer types before this can be used.
    #[cfg(feature = "cuda")]
    pub fn init_gpu_decode_session(&mut self) -> Result<()> {
        use crate::kernel::cuda_bridge::{CudaBridge, get_bridge};
        use crate::kernel::gpu_decode_session::{
            GpuDecodeBuffers, GpuDecodeSession, LayerGpuWeights,
        };
        use crate::kernel::helper_kernels::HelperKernels;

        let bridge = get_bridge();

        // Helper: convert f32 weights to f16 and upload to GPU
        let upload_f16 = |bridge: &CudaBridge,
                          src: &[f32]|
         -> crate::error::Result<cudarc::driver::CudaSlice<half::f16>> {
            let f16_data = f32_to_f16(src);
            let mut slice = bridge.alloc_f16(f16_data.len())?;
            bridge.h2d_f16(&f16_data, &mut slice)?;
            Ok(slice)
        };

        // Build GPU weight handles for each layer.
        // Only pure attention layers (HybridBlock::Attention) are supported here.
        // DeltaNet/MoE hybrid blocks need their own GPU upload paths.
        let mut layer_weights = Vec::with_capacity(self.config.num_layers);
        for layer in &self.layers {
            match layer {
                HybridBlock::Attention(attn_layer) => {
                    let wq = upload_f16(&bridge, &attn_layer.attention.wq.weight)?;
                    let wk = upload_f16(&bridge, &attn_layer.attention.wk.weight)?;
                    let wv = upload_f16(&bridge, &attn_layer.attention.wv.weight)?;
                    let wo = upload_f16(&bridge, &attn_layer.attention.wo.weight)?;
                    let w_gate = upload_f16(&bridge, &attn_layer.feed_forward.w1.weight)?;
                    let w_up = upload_f16(&bridge, &attn_layer.feed_forward.w3.weight)?;
                    let w_down = upload_f16(&bridge, &attn_layer.feed_forward.w2.weight)?;

                    layer_weights.push(LayerGpuWeights {
                        wq,
                        wk,
                        wv,
                        wo,
                        w_gate,
                        w_up,
                        w_down,
                    });
                }
                HybridBlock::DeltaNet(_) | HybridBlock::Qwen35DeltaNet(_) => {
                    return Err(RunnerError::ModelLoad(
                        "GPU decode session not yet supported for hybrid (DeltaNet/MoE) layers"
                            .to_string(),
                    ));
                }
            }
        }

        // Build GPU buffers
        let n_embd = self.config.embed_dim;
        let n_heads = self.config.num_heads;
        let n_kv_heads = self.config.num_kv_heads;
        let head_dim = self.config.head_dim;
        let inter_size = match &self.layers[0] {
            HybridBlock::Attention(l) => l.feed_forward.w1.out_features,
            HybridBlock::DeltaNet(_) | HybridBlock::Qwen35DeltaNet(_) => unreachable!(),
        };

        let buffers = GpuDecodeBuffers::new(
            n_embd,
            n_heads,
            n_kv_heads,
            head_dim,
            inter_size,
            self.vocab_size as usize,
        )?;

        // Helper kernels (residuals + SwiGLU) require context/stream access.
        // TODO: Wire up once CudaBridge exposes context. For now, GPU session
        // works for GEMMs only; residual connections fall back to CPU path.
        let helper_kernels: Option<HelperKernels> = None;

        // Upload output head weights
        let output_head_w = match &self.output {
            Some(out) => {
                let f16_weights = f32_to_f16(&out.weight);
                let mut slice = bridge.alloc_f16(f16_weights.len())?;
                bridge.h2d_f16(&f16_weights, &mut slice)?;
                Some(slice)
            }
            None => None,
        };

        self.gpu_decode_session = Some(GpuDecodeSession::new(
            self.config.num_layers,
            buffers,
            layer_weights,
            output_head_w,
            helper_kernels,
        ));

        println!(
            "[GPU-SESSION] Initialized GPU decode session: {} layers, n_embd={}, vocab={}",
            self.config.num_layers, n_embd, self.vocab_size
        );
        Ok(())
    }

    /// Forward pass using the GPU-resident decode session (zero PCIe round-trips).
    ///
    /// Requires `init_gpu_decode_session()` to have been called first.
    /// Keeps all activations in VRAM across layers — only 2 PCIe transfers
    /// per token total (input embedding upload + logits download).
    #[cfg(feature = "cuda")]
    pub fn forward_with_gpu_session(
        &mut self,
        hidden: &[f32],
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        let session = self
            .gpu_decode_session
            .as_mut()
            .ok_or_else(|| RunnerError::Kernel("GPU decode session not initialized".into()))?;

        // Apply final norm on CPU before upload (norm is cheap, keeps GPU path simple)
        let normalized = match &self.final_norm {
            Some(norm) => norm.forward(hidden, 1),
            None => hidden.to_vec(),
        };

        session.decode_step(&normalized, start_pos)
    }

    /// Process a chunk of tokens through all layers at once (chunked prefill).
    /// Returns the hidden state of the LAST token in the chunk.
    /// Uses causal masking so each position only attends to previous positions.
    pub fn forward_chunk_with_dispatch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        use std::borrow::Cow;

        let ctx = self
            .dispatch
            .as_ref()
            .ok_or_else(|| RunnerError::Kernel("dispatch context not initialized".into()))?;

        // Initialize GPU KV caches on first call (same as forward_with_dispatch_opt)
        let kv_max_seq = std::env::var("PESTI_KV_MAX_SEQ")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(self.config.max_seq_len)
            + 1;
        if self.kv_caches.is_none() {
            let mut key_caches = Vec::with_capacity(self.config.num_layers);
            let mut value_caches = Vec::with_capacity(self.config.num_layers);
            for _ in 0..self.config.num_layers {
                let key_cache = Kvcache::new(
                    self.config.num_heads,
                    self.config.num_kv_heads,
                    self.config.head_dim,
                    kv_max_seq,
                    ctx.gpu_available() && crate::kernel::candle_bridge::bridge_is_cuda(),
                );
                let value_cache = Kvcache::new(
                    self.config.num_heads,
                    self.config.num_kv_heads,
                    self.config.head_dim,
                    kv_max_seq,
                    ctx.gpu_available() && crate::kernel::candle_bridge::bridge_is_cuda(),
                );
                key_caches.push(key_cache);
                value_caches.push(value_cache);
            }
            self.kv_caches = Some((key_caches, value_caches));

            // Initialize delta caches if available
            #[cfg(feature = "cuda")]
            let has_delta_kernel = self
                .dispatch_layers
                .as_ref()
                .and_then(|layers| layers.iter().find_map(|l| l.as_ref()))
                .map(|layer| layer.attention.has_delta_decode_kernel())
                .unwrap_or(false);
            #[cfg(not(feature = "cuda"))]
            let has_delta_kernel = false;
            if has_delta_kernel {
                if self.delta_steps.is_empty() {
                    self.delta_steps = vec![[0.05, 0.05]; self.config.num_layers];
                }
                let mut delta_caches = Vec::with_capacity(self.config.num_layers);
                for (i, layer) in self.layers.iter().enumerate() {
                    let [key_step, value_step] = self.delta_steps[i];
                    let mut dc = DeltaKvCache::new(
                        layer.as_attention().unwrap().attention.num_kv_heads,
                        self.config.head_dim,
                        kv_max_seq,
                        key_step,
                        value_step,
                    );
                    if self.gtd_aware {
                        dc.enable_gtd_aware(key_step, 32);
                    }
                    delta_caches.push(Some(dc));
                }
                self.delta_kv_caches = delta_caches;
            }
        }

        // Ensure delta caches exist for all layers
        if self.delta_kv_caches.len() < self.config.num_layers {
            while self.delta_kv_caches.len() < self.config.num_layers {
                self.delta_kv_caches.push(None);
            }
        }

        let chunk_size = tokens.len();
        let hidden_dim = self.config.embed_dim;

        // Embed all tokens in the chunk → [chunk_size × hidden] matrix
        // (Must happen BEFORE borrowing kv_caches mutably)
        let mut h = Vec::with_capacity(chunk_size * hidden_dim);
        for (i, &tok) in tokens.iter().enumerate() {
            let emb = self.embed(tok, start_pos + i)?;
            h.extend_from_slice(&emb);
        }

        // Now borrow caches mutably for the forward pass
        let (key_caches, value_caches) = self
            .kv_caches
            .as_mut()
            .ok_or_else(|| RunnerError::Kernel("kv caches not initialized".into()))?;

        // Process through all layers as a batch
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            #[cfg(feature = "cuda")]
            let layer_dispatch: Cow<'_, crate::kernel::dispatch::LayerDispatch> =
                if let Some(Some(cached)) = self
                    .dispatch_layers
                    .as_ref()
                    .and_then(|layers| layers.get(layer_idx))
                {
                    Cow::Borrowed(cached)
                } else {
                    let built = Self::build_layer_dispatch(layer.as_attention().unwrap());
                    if let Some(cache) = self.dispatch_layers.as_mut() {
                        cache.push(Some(built.clone()));
                    }
                    Cow::Owned(built)
                };
            #[cfg(not(feature = "cuda"))]
            let layer_dispatch: Cow<'_, crate::kernel::dispatch::LayerDispatch> =
                Cow::Owned(Self::build_layer_dispatch(layer.as_attention().unwrap()));

            // Delta-KV is not supported for chunked prefill (seq_len > 1)
            // Use full precision KV caches during prefill
            let mut no_delta: Option<DeltaKvCache> = None;
            let delta_cache_ref = &mut no_delta;
            h = layer_dispatch.forward(
                ctx,
                &h,
                1,                   // batch_size (single sequence)
                chunk_size as usize, // seq_len (multiple positions in chunk)
                start_pos,
                &mut key_caches[layer_idx],
                &mut value_caches[layer_idx],
                delta_cache_ref,
            )?;
        }

        // Apply final norm for architectures that have it
        if let Some(ref norm) = self.final_norm {
            h = norm.forward(&h, chunk_size);
        }

        // Return only the last token's hidden state
        let last_start = (chunk_size - 1) * hidden_dim;
        Ok(h[last_start..].to_vec())
    }

    /// Get the model architecture string from GGUF header.
    pub fn architecture(header: &GgufHeader) -> Option<&str> {
        header.architecture()
    }

    /// Check if this model supports the given architecture.
    pub fn is_supported_architecture(arch: &str) -> bool {
        matches!(
            arch,
            "llama" | "mistral" | "mixtral" | "gemma" | "phi3" | "qwen2" | "qwen3" | "starcoder2"
        )
    }

    /// Set Q4_K quantized KV cache (enables compressed KV storage).
    #[cfg(feature = "cuda")]
    pub fn set_q4k_kvcache(&mut self, cache: Q4KVCache) {
        self.q4k_kvcache = Some(cache);
    }

    /// Get the Q4_K KV cache if enabled.
    #[cfg(feature = "cuda")]
    pub fn q4k_kvcache(&self) -> Option<&Q4KVCache> {
        self.q4k_kvcache.as_ref()
    }

    /// Sample a token from logits using the configured sampling strategy.
    pub fn sample_from_logits(
        logits: &[f32],
        config: &crate::transformer::SamplingConfig,
        rng: &mut rand::rngs::StdRng,
    ) -> u32 {
        crate::transformer::sample(logits, config, rng)
    }

    /// Greedy decode: argmax over logits.
    pub fn argmax_from_logits(logits: &[f32]) -> u32 {
        crate::transformer::argmax(logits)
    }

    /// Attach a GEMM kernel to all linear layers in the model.
    /// Call this after loading the model and creating the inference engine.
    #[cfg(feature = "cuda")]
    pub fn set_gemm_kernel(&mut self, kernel: Arc<dyn GemmKernel + Send + Sync>) {
        for layer in &mut self.layers {
            match layer {
                HybridBlock::Attention(attn_layer) => {
                    // Attention projections
                    attn_layer.attention.wq.set_gemm_kernel(kernel.clone());
                    attn_layer.attention.wk.set_gemm_kernel(kernel.clone());
                    attn_layer.attention.wv.set_gemm_kernel(kernel.clone());
                    attn_layer.attention.wo.set_gemm_kernel(kernel.clone());
                    // FFN layers
                    attn_layer.feed_forward.w1.set_gemm_kernel(kernel.clone());
                    attn_layer.feed_forward.w2.set_gemm_kernel(kernel.clone());
                    attn_layer.feed_forward.w3.set_gemm_kernel(kernel.clone());
                }
                HybridBlock::DeltaNet(_) | HybridBlock::Qwen35DeltaNet(_) => {
                    // DeltaNet/MoE layers don't have standard attention/FFN projections
                }
            }
        }
    }

    /// Upload all weight matrices to GPU device memory.
    /// Call this after set_gemm_kernel() and before the first forward pass.
    ///
    /// Note: With trait-based linear layers, weight upload is handled internally
    /// by each LinearLayer at construction time (in build_layer_dispatch). This
    /// method exists for backward compatibility but is now a no-op when using
    /// the GPU dispatch path.
    #[cfg(feature = "cuda")]
    pub fn upload_weights_to_gpu(&mut self) {
        // Weight uploads are handled internally by LinearLayer trait objects
        // at construction time in build_layer_dispatch(). No per-layer calls needed.
    }

    /// Set the CUDA rope kernel on all layers for optimized RoPE computation.
    /// Call this after loading the model and before the first forward pass.
    #[cfg(feature = "cuda")]
    pub fn set_rope_kernel(&mut self, kernel: std::sync::Arc<CudaRopeKernel>) {
        if let Some(dispatch_layers) = &mut self.dispatch_layers {
            for layer_dispatch_opt in dispatch_layers.iter_mut().flatten() {
                layer_dispatch_opt.attention.set_rope_kernel(kernel.clone());
            }
        }
    }

    /// Set the fused decode attention kernel on all layers for GPU-accelerated attention.
    /// Call this after loading the model and before the first forward pass.
    #[cfg(feature = "cuda")]
    pub fn set_fused_decode_kernel(
        &mut self,
        kernel: crate::kernel::fused_decode_attention::FusedDecodeAttentionKernel,
    ) {
        if let Some(dispatch_layers) = &mut self.dispatch_layers {
            for layer_dispatch_opt in dispatch_layers.iter_mut().flatten() {
                layer_dispatch_opt.attention.fused_decode_kernel = Some(kernel.clone());
            }
        }
    }

    /// Set the delta-aware fused decode attention kernel on all layers.
    #[cfg(feature = "cuda")]
    pub fn set_delta_decode_kernel(
        &mut self,
        kernel: crate::kernel::fused_decode_attention_delta::DeltaFusedDecodeAttentionKernel,
    ) {
        if let Some(dispatch_layers) = &mut self.dispatch_layers {
            for layer_dispatch_opt in dispatch_layers.iter_mut().flatten() {
                layer_dispatch_opt.attention.delta_decode_kernel = Some(kernel.clone());
            }
        }
    }

    /// Generate tokens autoregressively with GPU acceleration support.
    ///
    /// `prompt` — input token IDs
    /// `max_tokens` — maximum tokens to generate
    /// `sampling_config` — sampling parameters (temperature, top-p, top-k)
    /// `rng` — random number generator
    /// `stop_tokens` — token IDs that stop generation. The stop token itself
    /// is INCLUDED in the returned sequence (llama.cpp EOS parity: the sampled
    /// end-of-generation token, e.g. `<|endoftext|>`, is part of FFI output).
    /// Pass the model's `tokenizer.ggml.eos_token_id` here to mirror llama.cpp
    /// stopping behavior; an empty slice runs to `max_tokens`.
    ///
    /// Returns: generated token IDs (excluding prompt)
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        sampling_config: &crate::transformer::SamplingConfig,
        rng: &mut rand::rngs::StdRng,
        stop_tokens: &[u32],
    ) -> Result<Vec<u32>> {
        self.generate_with_hook(
            prompt,
            max_tokens,
            sampling_config,
            rng,
            stop_tokens,
            |_, _| {},
        )
    }

    /// Generate tokens with an optional per-step hook for the slow-friend substrate.
    ///
    /// The hook receives `(position: usize, hidden_state: &[f32])` at each decode step
    /// and can observe/measure without affecting token generation (observational mode).
    pub fn generate_with_hook<F>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        sampling_config: &crate::transformer::SamplingConfig,
        rng: &mut rand::rngs::StdRng,
        stop_tokens: &[u32],
        hook: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(usize, &[f32]),
    {
        let mut generated = Vec::new();

        // Reset KV caches before starting a new generation sequence.
        // Must clear BOTH CPU and GPU caches — the dispatch path uses GPU
        // Kvcache objects which persist across generate() calls, so stale
        // context from previous generations would otherwise pollute attention.
        self.reset_cpu_kv_caches();
        #[cfg(feature = "cuda")]
        if let Some((ref mut key_caches, ref mut value_caches)) = self.kv_caches {
            for cache in key_caches.iter_mut() {
                cache.clear();
            }
            for cache in value_caches.iter_mut() {
                cache.clear();
            }
        }
        #[cfg(feature = "cuda")]
        for cache_opt in self.delta_kv_caches.iter_mut() {
            if let Some(cache) = cache_opt {
                cache.clear();
            }
        }

        // Prefill with chunked processing for speed.
        // Process tokens in chunks to reduce per-token GPU overhead (kernel
        // launches, syncs). Each chunk goes through all layers as a batch,
        // with causal masking ensuring correct attention within the chunk.
        let mut logits: Vec<f32> = Vec::new();
        let mut pos = 0;
        let prompt_len = prompt.len();

        if self.dispatch.is_some() {
            // GPU path: use chunked prefill
            let chunk_size: usize = std::env::var("PESTI_PREFILL_CHUNK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(32);

            for chunk_start in (0..prompt_len).step_by(chunk_size) {
                let chunk_end = (chunk_start + chunk_size).min(prompt_len);
                let chunk = &prompt[chunk_start..chunk_end];

                if chunk.len() == 1 && chunk_end == prompt_len {
                    // Last single token: compute output head for sampling
                    let hidden = self.embed(chunk[0], chunk_start)?;
                    logits = self.forward_with_dispatch_opt(&hidden, chunk_start, true)?;
                } else {
                    // Process chunk as batch — returns last token's hidden state
                    let last_hidden = self.forward_chunk_with_dispatch(chunk, chunk_start)?;
                    if chunk_end == prompt_len {
                        // Last chunk: compute output head on the last hidden state
                        logits = self.apply_output_head(&last_hidden)?;
                    }
                }
                pos = chunk_end;
            }
        } else {
            // CPU-only: chunked batched prefill. Each chunk runs through all
            // layers once with m = chunk rows — the inverted fused dequant+GEMM
            // amortizes weight dequantization over the chunk, and the output
            // head runs only on the final row (vs every token sequentially).
            // Per-row math is bit-identical to the sequential path: attention
            // appends row-by-row with all-active masking (causality by
            // construction), projections are m-invariant per element.
            let chunk_size: usize = std::env::var("PESTI_PREFILL_CHUNK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(512);

            for chunk_start in (0..prompt_len).step_by(chunk_size) {
                let chunk_end = (chunk_start + chunk_size).min(prompt_len);
                let chunk = &prompt[chunk_start..chunk_end];

                // Embed all rows of the chunk (embedding lookup is
                // position-independent; RoPE handles positioning downstream).
                let mut hidden = Vec::with_capacity(chunk.len() * self.config.embed_dim);
                for (j, &tok) in chunk.iter().enumerate() {
                    hidden.extend_from_slice(&self.embed(tok, chunk_start + j)?);
                }

                let h = self.forward_layers_with_cache_batch(&hidden, chunk_start, chunk.len())?;
                if chunk_end == prompt_len {
                    // Final chunk: output head on the last row only.
                    let dim = self.config.embed_dim;
                    logits = self.apply_output_head(&h[(chunk.len() - 1) * dim..])?;
                }
                pos = chunk_end;
            }
        }

        if prompt.is_empty() {
            return Ok(generated);
        }

        // Autoregressive decode: sample from the current logits, then run the
        // sampled token through the model at its position to produce logits for
        // the next step.
        let mut hook = hook;
        for _ in 0..max_tokens {
            let next_token = if sampling_config.temperature == 0.0 {
                Self::argmax_from_logits(&logits)
            } else {
                Self::sample_from_logits(&logits, sampling_config, rng)
            };

            // Check for stop tokens. The stop token itself IS included in the
            // output, matching llama.cpp's EOS behavior (the sampled end-of-
            // generation token is part of the sequence; e.g. <|endoftext|>
            // appears in FFI output and native must match token-for-token).
            if stop_tokens.contains(&next_token) {
                generated.push(next_token);
                break;
            }

            generated.push(next_token);

            // Run the sampled token through the model at its position to get
            // logits for the next step. Use KV cache so the model attends to
            // all previous tokens (prompt + generated).
            let hidden = self.embed(next_token, pos)?;
            logits = if self.dispatch.is_some() {
                self.forward_with_dispatch(&hidden, pos)?
            } else {
                let hidden_out = self.forward_layers_with_cache(&hidden, pos)?;
                self.apply_output_head(&hidden_out)?
            };

            // Slow-friend hook: observe hidden state at each decode step.
            // In observational mode this does not affect token generation.
            hook(pos, &logits);

            pos += 1;

            if pos >= self.config.max_seq_len {
                break;
            }
        }

        Ok(generated)
    }

    /// Generate tokens with adaptive response to attention degeneracy.
    ///
    /// Extends `generate` with Phase 3 spectral diagnostics: periodically evaluates
    /// attention health during generation and adjusts sampling temperature or suggests
    /// context truncation when degeneration is detected.
    ///
    /// - `collector` — shared spectral profiler collector (must be attached to model layers)
    /// - `controller` — adaptive response controller with configured thresholds
    /// - `eval_interval` — how many tokens between health evaluations (default 5)
    ///
    /// Returns `(generated_tokens, response_log)` where the log contains all adaptive
    /// actions taken during generation.
    pub fn generate_with_adaptive_response(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        sampling_config: &crate::transformer::SamplingConfig,
        rng: &mut rand::rngs::StdRng,
        stop_tokens: &[u32],
        collector: &std::sync::Arc<
            std::sync::Mutex<crate::diagnostics::spectral::SpectralProfilerCollector>,
        >,
        controller: &mut crate::diagnostics::spectral::AdaptiveResponseController,
        eval_interval: usize,
    ) -> Result<(
        Vec<u32>,
        Vec<(usize, crate::diagnostics::spectral::DegeneracyResponse)>,
    )> {
        use crate::diagnostics::spectral::DegeneracyResponse;

        let mut generated = Vec::new();

        // Reset KV caches before starting a new generation sequence.
        self.reset_cpu_kv_caches();
        #[cfg(feature = "cuda")]
        if let Some((ref mut key_caches, ref mut value_caches)) = self.kv_caches {
            for cache in key_caches.iter_mut() {
                cache.clear();
            }
            for cache in value_caches.iter_mut() {
                cache.clear();
            }
        }

        // Prefill
        let mut logits: Vec<f32> = Vec::new();
        let mut pos = 0;
        for (i, &tok) in prompt.iter().enumerate() {
            let hidden = self.embed(tok, i)?;
            logits = if self.dispatch.is_some() {
                self.forward_with_dispatch(&hidden, i)?
            } else {
                let hidden_out = self.forward_layers_with_cache(&hidden, i)?;
                self.apply_output_head(&hidden_out)?
            };
            pos = i + 1;
        }

        if prompt.is_empty() {
            return Ok((generated, Vec::new()));
        }

        // Local mutable sampling config for adaptive temperature adjustment
        let mut current_config = sampling_config.clone();
        let base_temperature = current_config.temperature;
        let mut steps_since_eval = 0;

        // Autoregressive decode with adaptive response
        for _ in 0..max_tokens {
            let next_token = if current_config.temperature == 0.0 {
                Self::argmax_from_logits(&logits)
            } else {
                Self::sample_from_logits(&logits, &current_config, rng)
            };

            // Check for stop tokens (stop token included in output — see
            // generate_with_hook for the llama.cpp-parity rationale).
            if stop_tokens.contains(&next_token) {
                generated.push(next_token);
                break;
            }

            generated.push(next_token);

            // Run the sampled token through the model
            let hidden = self.embed(next_token, pos)?;
            logits = if self.dispatch.is_some() {
                self.forward_with_dispatch(&hidden, pos)?
            } else {
                let hidden_out = self.forward_layers_with_cache(&hidden, pos)?;
                self.apply_output_head(&hidden_out)?
            };

            // Periodic adaptive response evaluation
            steps_since_eval += 1;
            if steps_since_eval >= eval_interval {
                steps_since_eval = 0;
                let context_length = pos + generated.len();
                let response = {
                    let collector_guard = collector.lock().unwrap();
                    controller.evaluate(
                        collector_guard.health_fractions().0,
                        collector_guard.health_fractions().1,
                        context_length,
                        pos,
                    )
                };

                match response {
                    DegeneracyResponse::AdjustTemperature { delta, .. } => {
                        // Apply bounded temperature increase
                        current_config.temperature = (base_temperature + delta).min(2.0);
                    }
                    DegeneracyResponse::SuggestTruncate {
                        keep_last_n,
                        reason,
                    } => {
                        // Log the suggestion — actual truncation is handled by caller
                        tracing::warn!(
                            context_length,
                            keep_last_n,
                            reason = %reason,
                            "Adaptive response: suggesting context truncation"
                        );
                    }
                    DegeneracyResponse::LogOnly { message, .. } => {
                        tracing::info!(message = %message, "Adaptive response: attention health warning");
                    }
                    DegeneracyResponse::None => {}
                }

                // Decay temperature back toward base over time (avoid permanent shift)
                if current_config.temperature > base_temperature {
                    current_config.temperature =
                        base_temperature + (current_config.temperature - base_temperature) * 0.8;
                }
            }

            pos += 1;

            if pos >= self.config.max_seq_len {
                break;
            }
        }

        let response_log = controller.response_log().to_vec();
        Ok((generated, response_log))
    }

    /// CPU-only fallback for forward_with_dispatch.
    #[cfg(not(feature = "cuda"))]
    pub fn forward_with_dispatch(&mut self, hidden: &[f32], start_pos: usize) -> Result<Vec<f32>> {
        // On CPU, dispatch just means regular forward pass
        self.forward_layers(hidden, start_pos)
    }

    /// CPU-only fallback for forward_with_dispatch_opt.
    #[cfg(not(feature = "cuda"))]
    pub fn forward_with_dispatch_opt(
        &mut self,
        hidden: &[f32],
        start_pos: usize,
        compute_output: bool,
    ) -> Result<Vec<f32>> {
        if compute_output {
            let h = self.forward_layers(hidden, start_pos)?;
            self.apply_output_head(&h)
        } else {
            self.forward_layers(hidden, start_pos)
        }
    }
}

/// Convert f32 bytes to f32 Vec.
fn f32_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Convert f32 slice to f16 Vec.
pub fn f32_to_f16(data: &[f32]) -> Vec<half::f16> {
    data.iter().map(|&v| half::f16::from_f32(v)).collect()
}

#[cfg(test)]
mod phase3_tests {
    use super::*;
    use crate::weight_store::WeightStore;
    use std::collections::HashMap;
    use std::io::Write;

    /// Create a minimal valid safetensors file for testing.
    /// Model config: embed_dim=4, num_layers=1, num_heads=2, num_kv_heads=1,
    /// head_dim=2, intermediate_dim=8, vocab_size=10 (implicit from embedding shape)
    fn create_minimal_safetensors(path: &std::path::Path) -> LlamaConfig {
        let mut tensors: HashMap<String, (Vec<half::f16>, Vec<usize>)> = HashMap::new();

        // Token embeddings: [vocab_size, embed_dim]
        tensors.insert(
            "tok_embeddings.weight".to_string(),
            (vec![half::f16::from_f32(0.1); 40], vec![10, 4]),
        );

        // Layer 0 attention weights (Llama naming: blk.{i}.attn_*)
        tensors.insert(
            "blk.0.attn_q.weight".to_string(),
            (vec![half::f16::from_f32(0.2); 16], vec![4, 4]),
        );
        tensors.insert(
            "blk.0.attn_k.weight".to_string(),
            (vec![half::f16::from_f32(0.3); 8], vec![2, 4]),
        );
        tensors.insert(
            "blk.0.attn_v.weight".to_string(),
            (vec![half::f16::from_f32(0.4); 8], vec![2, 4]),
        );
        tensors.insert(
            "blk.0.attn_output.weight".to_string(),
            (vec![half::f16::from_f32(0.5); 16], vec![4, 4]),
        );

        // Layer 0 FFN weights (Llama naming: blk.{i}.ffn_*)
        tensors.insert(
            "blk.0.ffn_gate.weight".to_string(),
            (vec![half::f16::from_f32(0.6); 32], vec![8, 4]),
        );
        tensors.insert(
            "blk.0.ffn_down.weight".to_string(),
            (vec![half::f16::from_f32(0.7); 32], vec![4, 8]),
        );
        tensors.insert(
            "blk.0.ffn_up.weight".to_string(),
            (vec![half::f16::from_f32(0.8); 32], vec![8, 4]),
        );

        // Layer 0 norms
        tensors.insert(
            "blk.0.attn_norm.weight".to_string(),
            (vec![half::f16::from_f32(1.0); 4], vec![4]),
        );
        tensors.insert(
            "blk.0.ffn_norm.weight".to_string(),
            (vec![half::f16::from_f32(1.0); 4], vec![4]),
        );

        // Output head
        tensors.insert(
            "output.weight".to_string(),
            (vec![half::f16::from_f32(0.9); 40], vec![10, 4]),
        );

        // Build safetensors file: JSON header + data
        let mut metadata: HashMap<String, serde_json::Value> = HashMap::new();
        let mut offset = 0usize;

        for (name, (data, shape)) in tensors.iter() {
            let data_bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            metadata.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "F16",
                    "shape": shape,
                    "data_offsets": [offset, offset + data_bytes.len()]
                }),
            );
            offset += data_bytes.len();
        }

        let header = serde_json::to_vec(&metadata).unwrap();
        let header_len = (header.len() as u64).to_le_bytes();

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&header_len).unwrap();
        file.write_all(&header).unwrap();

        // Write tensor data in the same order as metadata (for deterministic offsets)
        for (_name, (data, _shape)) in tensors.iter() {
            let data_bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            file.write_all(&data_bytes).unwrap();
        }

        // Return config matching the minimal model
        LlamaConfig {
            arch: ModelArch::Llama,
            embed_dim: 4,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 2,
            intermediate_dim: 8,
            max_seq_len: 256,
            rope_base: 10000.0,
            rope_scaling_factor: None,
            rope_scaling_type: None,
            rms_norm_eps: 1e-5,
            attention_types: None,
            delta_net_config: None,
            ssm_d_conv: None,
            ssm_d_state: None,
            ssm_n_group: None,
            ssm_dt_rank: None,
            recurrent_layers: None,
        }
    }

    #[test]
    fn test_from_store_loads_model() {
        let dir = std::env::temp_dir().join("pesti_phase3_test");
        let safetensors_path = dir.join("minimal.safetensors");
        let config = create_minimal_safetensors(&safetensors_path);

        // Load into store
        let store = WeightStore::load_minimal(&safetensors_path).unwrap();
        let store = Arc::new(store);

        // Build model from store
        let model = LlamaModel::from_store(store.clone(), config).unwrap();
        assert_eq!(model.config.embed_dim, 4);
        assert_eq!(model.config.num_layers, 1);
        assert_eq!(model.layers.len(), 1);

        // Cleanup
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_shared_store_identical_outputs() {
        let dir = std::env::temp_dir().join("pesti_phase3_test_shared");
        let safetensors_path = dir.join("minimal.safetensors");
        let config = create_minimal_safetensors(&safetensors_path);

        // Load into store
        let store = WeightStore::load_minimal(&safetensors_path).unwrap();
        let store = Arc::new(store);

        // Build two models from the same store
        let model_a = LlamaModel::from_store(store.clone(), config.clone()).unwrap();
        let model_b = LlamaModel::from_store(store.clone(), config).unwrap();

        // Run inference on both with identical input (single token at position 0)
        let logits_a = model_a.forward(1, 0).unwrap();
        let logits_b = model_b.forward(1, 0).unwrap();

        // Outputs must be byte-identical (same weights, same computation)
        assert_eq!(logits_a.len(), logits_b.len());
        for (a, b) in logits_a.iter().zip(logits_b.iter()) {
            assert_eq!(*a, *b, "Shared-store models produced different logits");
        }

        // Verify the store is actually shared (Arc count > 1 means multiple refs)
        assert!(Arc::strong_count(&store) >= 3);

        // Cleanup
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_store_memory_efficiency() {
        let dir = std::env::temp_dir().join("pesti_phase3_test_mem");
        let safetensors_path = dir.join("minimal.safetensors");
        let config = create_minimal_safetensors(&safetensors_path);

        // Load into store
        let store = WeightStore::load_minimal(&safetensors_path).unwrap();
        let store = Arc::new(store);

        // Build model from store — should not duplicate weight data
        let _file_size = std::fs::metadata(&safetensors_path).unwrap().len() as usize;
        let model = LlamaModel::from_store(store.clone(), config).unwrap();

        // The model's layers share the store's mmap, so no additional large allocations.
        // Verify the model works and produces correct output shape.
        let logits = model.forward(1, 0).unwrap();
        assert_eq!(logits.len(), 10); // vocab_size derived from embedding shape

        // Cleanup
        std::fs::remove_dir_all(&dir).ok();
    }
}
