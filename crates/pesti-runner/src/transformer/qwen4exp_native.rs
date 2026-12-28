//! Qwen4-exp native config derivation (stage 2).
//!
//! Derives every hyperparameter the native Qwen4-exp path needs from GGUF
//! metadata alone (`&GgufHeader`) — no tensor materialization. This keeps the
//! config path compatible with the stage-0c lazy/streaming load design: a
//! `LazyGgufWeights` will expose the same header without the f32 map.
//!
//! Arch routing follows the qwen35 pattern: `general.architecture == "qwen4exp"`
//! is checked here (string-based), while the generic `LlamaModel` path rejects
//! `ModelArch::Qwen4Exp` with a pointer to this module (model.rs).
//!
//! Metadata facts verified against unsloth UD-Q2_K_XL (see spec §1/§5):
//! - `qwen4exp.*` key prefix on all arch-specific keys (70 KV pairs total)
//! - block_count=41 includes 1 nextn/MTP block (`nextn_predict_layers=1`);
//!   the main stack is 40 layers. blk.40 carries its own attention + routed
//!   MoE FFN (Q4_K) — stage 3 must cover it.
//! - Per-layer role lists (`attention.recurrent_layers`, `attention.compress_ratios`)
//!   have length block_count (41). Observed pattern: recurrent=1 / ratio=0 on
//!   GDN layers, recurrent=0 / ratio=4 on every 4th layer (full attention +
//!   indexer KV compression). Exact semantics are a stage-4 task (extract from
//!   master `qwen4exp.cpp`); this module stores the lists verbatim.
//! - PLE table geometry cross-check: Σ `ple.head_vocab_sizes` must not EXCEED
//!   the `per_layer_token_embd.weight` column count (160,003,584) when both are
//!   present (split-merged header). UD-Q2_K_XL sums to 160,003,086 — the table
//!   carries 498 reserved/padding rows beyond the head ranges (stage-4 question).

use pesti_gguf::types::{GgufHeader, GgufKvValue};

use crate::error::{Result, RunnerError};

/// All hyperparameters the native Qwen4-exp path needs.
#[derive(Debug, Clone)]
pub struct Qwen4ExpConfig {
    // --- core ---
    /// Main stack depth (block_count − nextn_predict_layers) = 40.
    pub n_layer: usize,
    /// MTP/nextn blocks appended after the main stack (blk.40); each carries
    /// its own attention + routed MoE FFN.
    pub nextn_predict_layers: usize,
    pub n_embd: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub eps: f32,

    // --- full attention (recurrent_layers[i] == 0 layers) ---
    pub n_head: usize,
    pub n_kv_head: usize,
    /// attention.key_length — head width is NOT embed_dim / n_head (256 ≠ 128).
    pub head_dim: usize,
    pub value_length: usize,
    /// rope.dimension_count (n_rot).
    pub rope_dim: usize,
    pub rope_base: f32,
    /// rope.dimension_sections ([11, 11, 10, 0] on UD-Q2_K_XL).
    pub rope_sections: Vec<u64>,
    pub full_attention_interval: usize,

    // --- per-layer role lists (len == block_count, incl. nextn) ---
    /// 1 = GDN/SSM recurrent layer, 0 = full-attention layer.
    pub recurrent_layers: Vec<u64>,
    /// KV-cache compression ratio for full-attention layers (0 = none).
    pub compress_ratios: Vec<u64>,

    // --- indexer (full-attention layers) ---
    pub indexer_n_head: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,

    // --- SSM / GDN (recurrent layers) ---
    pub ssm_conv_kernel: usize,
    pub ssm_group_count: usize,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_time_step_rank: usize,

    // --- hyper-connections ---
    pub hc_count: usize,
    pub hc_low_rank: usize,

    // --- MoE ---
    pub n_expert: usize,
    /// Router top-k (expert_used_count).
    pub n_expert_used: usize,
    /// Routed expert FFN width (expert_feed_forward_length).
    pub n_ff_exp: usize,
    /// Shared expert FFN width (expert_shared_feed_forward_length); shared
    /// experts are separate per-block 2D tensors, computed as a regular FFN.
    pub n_ff_shexp: usize,

    // --- PLE (per-layer embeddings) ---
    /// Which blocks use PLE (=[1] on UD-Q2_K_XL).
    pub ple_layers: Vec<u64>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    /// Per-head start offsets into the shared PLE table (16 heads).
    pub ple_head_offsets: Vec<u64>,
    /// Per-head vocabulary sizes; Σ must equal the PLE table column count.
    pub ple_head_vocab_sizes: Vec<u64>,
    /// Per-layer scaling multipliers (large u64 constants).
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: u32,

    /// PLE table row width (embedding_length_per_layer_input = 128).
    pub embed_dim_per_layer_input: usize,
}

/// Numeric KV lookup with arch-prefix fallback (`qwen4exp.*` → bare → `llama.*`),
/// mirroring `LlamaConfig::from_gguf_header`.
fn kv_u32(header: &GgufHeader, suffix: &str) -> Option<u32> {
    header
        .get_kv_u32(&format!("qwen4exp.{suffix}"))
        .or_else(|| header.get_kv_u32(suffix))
        .or_else(|| header.get_kv_u32(&format!("llama.{suffix}")))
}

fn kv_f32(header: &GgufHeader, suffix: &str) -> Option<f32> {
    let find = |key: String| {
        header
            .kv_pairs
            .iter()
            .find(|p| p.key == key)
            .and_then(|p| p.value.as_f32())
    };
    find(format!("qwen4exp.{suffix}"))
        .or_else(|| find(suffix.to_string()))
        .or_else(|| find(format!("llama.{suffix}")))
}

/// Integer-array KV lookup. GGUF arrays store typed elements; accept any
/// integer variant per element.
fn kv_array(header: &GgufHeader, key: &str) -> Option<Vec<u64>> {
    let pair = header.kv_pairs.iter().find(|p| p.key == key)?;
    let GgufKvValue::Array(items) = &pair.value else {
        return None;
    };
    items
        .iter()
        .map(|v| match v {
            // attention.recurrent_layers is stored as a BOOL array (GGUF type 7);
            // the parser yields GgufKvValue::Bool, which as_u64/as_u32 skip.
            GgufKvValue::Bool(b) => Some(*b as u64),
            other => other.as_u64().or_else(|| other.as_u32().map(u64::from)),
        })
        .collect()
}

fn require<T: std::fmt::Debug>(opt: Option<T>, what: &str) -> Result<T> {
    opt.ok_or_else(|| RunnerError::ModelLoad(format!("qwen4exp: missing {what}")))
}

/// Derive the full Qwen4-exp config from GGUF metadata. Header-only — safe to
/// call before (or instead of) tensor materialization.
pub fn derive_config(header: &GgufHeader) -> Result<Qwen4ExpConfig> {
    let arch = header.architecture().unwrap_or_default();
    if arch != "qwen4exp" {
        return Err(RunnerError::ModelLoad(format!(
            "qwen4exp_native::derive_config supports general.architecture='qwen4exp', got '{arch}'"
        )));
    }

    let block_count = require(kv_u32(header, "block_count"), "block_count")? as usize;
    let nextn_predict_layers = kv_u32(header, "nextn_predict_layers").unwrap_or(0) as usize;
    let n_layer = block_count
        .checked_sub(nextn_predict_layers)
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            RunnerError::ModelLoad("qwen4exp: nextn_predict_layers >= block_count".into())
        })?;

    let n_embd = require(header.embedding_length(), "embedding_length")? as usize;
    // Vocab from the embedding table's declared shape ([embed_dim, vocab]).
    let vocab_size = header
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .and_then(|t| t.shape.get(1).copied())
        .ok_or_else(|| RunnerError::ModelLoad("qwen4exp: missing token_embd.weight shape".into()))?
        as usize;

    let recurrent_layers = require(
        kv_array(header, "qwen4exp.attention.recurrent_layers"),
        "attention.recurrent_layers",
    )?;
    let compress_ratios = require(
        kv_array(header, "qwen4exp.attention.compress_ratios"),
        "attention.compress_ratios",
    )?;
    if recurrent_layers.len() != block_count || compress_ratios.len() != block_count {
        return Err(RunnerError::ModelLoad(format!(
            "qwen4exp: per-layer role lists must have length block_count={block_count} \
             (got recurrent={}, ratios={})",
            recurrent_layers.len(),
            compress_ratios.len()
        )));
    }

    let ple_head_offsets = require(
        kv_array(header, "qwen4exp.ple.head_offsets"),
        "ple.head_offsets",
    )?;
    let ple_head_vocab_sizes = require(
        kv_array(header, "qwen4exp.ple.head_vocab_sizes"),
        "ple.head_vocab_sizes",
    )?;
    if ple_head_offsets.len() != ple_head_vocab_sizes.len() {
        return Err(RunnerError::ModelLoad(
            "qwen4exp: ple.head_offsets / ple.head_vocab_sizes length mismatch".into(),
        ));
    }

    let config = Qwen4ExpConfig {
        n_layer,
        nextn_predict_layers,
        n_embd,
        vocab_size,
        context_length: kv_u32(header, "context_length").unwrap_or(0) as usize,
        eps: require(
            kv_f32(header, "attention.layer_norm_rms_epsilon"),
            "layer_norm_rms_epsilon",
        )?,

        n_head: require(
            kv_u32(header, "attention.head_count"),
            "attention.head_count",
        )? as usize,
        n_kv_head: require(
            kv_u32(header, "attention.head_count_kv"),
            "attention.head_count_kv",
        )? as usize,
        head_dim: require(
            kv_u32(header, "attention.key_length"),
            "attention.key_length",
        )? as usize,
        value_length: kv_u32(header, "attention.value_length").unwrap_or(0) as usize,
        rope_dim: require(
            kv_u32(header, "rope.dimension_count"),
            "rope.dimension_count",
        )? as usize,
        rope_base: require(kv_f32(header, "rope.freq_base"), "rope.freq_base")?,
        rope_sections: kv_array(header, "qwen4exp.rope.dimension_sections").unwrap_or_default(),
        full_attention_interval: kv_u32(header, "full_attention_interval").unwrap_or(4) as usize,

        recurrent_layers,
        compress_ratios,

        indexer_n_head: require(
            kv_u32(header, "attention.indexer.head_count"),
            "attention.indexer.head_count",
        )? as usize,
        indexer_key_length: require(
            kv_u32(header, "attention.indexer.key_length"),
            "attention.indexer.key_length",
        )? as usize,
        indexer_top_k: require(
            kv_u32(header, "attention.indexer.top_k"),
            "attention.indexer.top_k",
        )? as usize,

        ssm_conv_kernel: require(kv_u32(header, "ssm.conv_kernel"), "ssm.conv_kernel")? as usize,
        ssm_group_count: require(kv_u32(header, "ssm.group_count"), "ssm.group_count")? as usize,
        ssm_inner_size: require(kv_u32(header, "ssm.inner_size"), "ssm.inner_size")? as usize,
        ssm_state_size: require(kv_u32(header, "ssm.state_size"), "ssm.state_size")? as usize,
        ssm_time_step_rank: require(kv_u32(header, "ssm.time_step_rank"), "ssm.time_step_rank")?
            as usize,

        hc_count: require(
            kv_u32(header, "hyper_connection.count"),
            "hyper_connection.count",
        )? as usize,
        hc_low_rank: require(
            kv_u32(header, "hyper_connection.low_rank"),
            "hyper_connection.low_rank",
        )? as usize,

        n_expert: require(kv_u32(header, "expert_count"), "expert_count")? as usize,
        n_expert_used: require(kv_u32(header, "expert_used_count"), "expert_used_count")? as usize,
        n_ff_exp: require(
            kv_u32(header, "expert_feed_forward_length"),
            "expert_feed_forward_length",
        )? as usize,
        n_ff_shexp: kv_u32(header, "expert_shared_feed_forward_length").unwrap_or(0) as usize,

        ple_layers: kv_array(header, "qwen4exp.ple.layers").unwrap_or_default(),
        ple_ngram_size: require(kv_u32(header, "ple.ngram_size"), "ple.ngram_size")? as usize,
        ple_heads_per_ngram: require(kv_u32(header, "ple.heads_per_ngram"), "ple.heads_per_ngram")?
            as usize,
        ple_conv_kernel: require(kv_u32(header, "ple.conv_kernel"), "ple.conv_kernel")? as usize,
        ple_head_offsets,
        ple_head_vocab_sizes,
        ple_layer_multipliers: kv_array(header, "qwen4exp.ple.layer_multipliers")
            .unwrap_or_default(),
        ple_eos_token_id: kv_u32(header, "ple.eos_token_id").unwrap_or(0),
        ple_image_token_id: kv_u32(header, "ple.image_token_id").unwrap_or(0),

        embed_dim_per_layer_input: kv_u32(header, "embedding_length_per_layer_input").unwrap_or(0)
            as usize,
    };

    // Cross-check PLE geometry against the table's declared shape when present
    // (split-merged headers carry per_layer_token_embd.weight from part 2).
    // The head ranges must fit inside the table; the table may be LARGER —
    // UD-Q2_K_XL carries 498 reserved/padding rows beyond Σ head_vocab_sizes
    // (160,003,584 cols vs 160,003,086 summed). Exact reservation scheme is a
    // stage-4 question (PLE semantics from master); only overflow is corruption.
    if let Some(t) = header
        .tensors
        .iter()
        .find(|t| t.name == "per_layer_token_embd.weight")
    {
        let table_cols = t.shape.get(1).copied().unwrap_or(0);
        let vocab_sum: u64 = config.ple_head_vocab_sizes.iter().sum();
        if table_cols != 0 && vocab_sum > table_cols {
            return Err(RunnerError::ModelLoad(format!(
                "qwen4exp: Σ ple.head_vocab_sizes ({vocab_sum}) exceeds per_layer_token_embd columns ({table_cols})"
            )));
        }
    }

    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pesti_gguf::split::parse_gguf_split;
    use pesti_gguf::types::{GgufKvPair, GgufValueType};
    use std::path::Path;

    const REAL_FILE: &str =
        "/home/crombo/models/hf/hub/qwen4-35b-a3b-ud-q2-k-xl-00001-of-00002.gguf";

    #[test]
    fn rejects_wrong_arch() {
        let header = GgufHeader {
            version: 3,
            kv_pairs: vec![GgufKvPair {
                key: "general.architecture".into(),
                value_type: GgufValueType::String,
                value: GgufKvValue::String("llama".into()),
            }],
            tensors: vec![],
            data_alignment: None,
            data_section_start: 0,
        };
        let err = derive_config(&header).unwrap_err();
        assert!(format!("{err}").contains("qwen4exp"), "unexpected: {err}");
    }

    /// Real-file derivation: every value asserted against the KV dump taken
    /// during stage 0 characterization (2026-12-28). Header-only parse — no
    /// tensor data touched. Skips when the file is absent.
    #[test]
    fn derive_config_real_file() {
        let path = Path::new(REAL_FILE);
        if !path.exists() {
            eprintln!("skip: {REAL_FILE} absent");
            return;
        }
        let split = parse_gguf_split(path).expect("split parse");
        let c = derive_config(&split.header).expect("derive_config");

        // Core
        assert_eq!(c.n_layer, 40);
        assert_eq!(c.nextn_predict_layers, 1);
        assert_eq!(c.n_embd, 2048);
        assert_eq!(c.vocab_size, 248320);
        assert_eq!(c.context_length, 1048576);
        assert!((c.eps - 1e-6).abs() < 1e-9, "eps={}", c.eps);

        // Attention
        assert_eq!(c.n_head, 16);
        assert_eq!(c.n_kv_head, 2);
        assert_eq!(c.head_dim, 256);
        assert_eq!(c.value_length, 256);
        assert_eq!(c.rope_dim, 64);
        assert!((c.rope_base - 1e7).abs() < 1.0, "rope_base={}", c.rope_base);
        assert_eq!(c.rope_sections, vec![11, 11, 10, 0]);
        assert_eq!(c.full_attention_interval, 4);

        // Per-layer roles
        assert_eq!(c.recurrent_layers.len(), 41);
        assert_eq!(c.compress_ratios.len(), 41);
        // Main stack (0..40): full attention every 4th layer (index ≡ 3 mod 4).
        for i in 0..40 {
            let is_full = c.recurrent_layers[i] == 0;
            assert_eq!(
                is_full,
                i % 4 == 3,
                "layer {i}: recurrent={}",
                c.recurrent_layers[i]
            );
            if is_full {
                assert_eq!(c.compress_ratios[i], 4, "layer {i} ratio");
            } else {
                assert_eq!(c.compress_ratios[i], 0, "layer {i} ratio");
            }
        }
        // blk.40 (nextn/MTP): full attention with KV compression, like the
        // main stack's full-attn layers — observed 2026-12-29.
        assert_eq!(c.recurrent_layers[40], 0, "blk.40 recurrent");
        assert_eq!(c.compress_ratios[40], 4, "blk.40 ratio");
        // Invariant across all 41: full-attention ⟺ compress_ratio > 0.
        for i in 0..41 {
            assert_eq!(
                c.recurrent_layers[i] == 0,
                c.compress_ratios[i] > 0,
                "layer {i} role/ratio invariant"
            );
        }

        // Indexer / SSM / HC
        assert_eq!(
            (c.indexer_n_head, c.indexer_key_length, c.indexer_top_k),
            (4, 128, 2048)
        );
        assert_eq!(
            (c.ssm_conv_kernel, c.ssm_group_count, c.ssm_inner_size),
            (4, 16, 4096)
        );
        assert_eq!((c.ssm_state_size, c.ssm_time_step_rank), (128, 32));
        assert_eq!((c.hc_count, c.hc_low_rank), (4, 256));

        // MoE
        assert_eq!(
            (c.n_expert, c.n_expert_used, c.n_ff_exp, c.n_ff_shexp),
            (256, 8, 512, 512)
        );

        // PLE
        assert_eq!(c.ple_layers, vec![1]);
        assert_eq!(
            (c.ple_ngram_size, c.ple_heads_per_ngram, c.ple_conv_kernel),
            (3, 8, 4)
        );
        assert_eq!(c.ple_head_offsets.len(), 16);
        assert_eq!(c.ple_head_vocab_sizes.len(), 16);
        assert_eq!(c.ple_layer_multipliers.len(), 3);
        assert_eq!(c.ple_eos_token_id, 248044);
        assert_eq!(c.ple_image_token_id, 248056);
        assert_eq!(c.embed_dim_per_layer_input, 128);
        // Σ head_vocab_sizes (n-gram bucket space) vs PLE table columns: the
        // table carries 498 reserved rows beyond the summed head ranges.
        let sum: u64 = c.ple_head_vocab_sizes.iter().sum();
        assert_eq!(sum, 160_003_086, "PLE vocab sum");
        if let Some(t) = split
            .header
            .tensors
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
        {
            assert_eq!(
                t.shape.get(1).copied().unwrap_or(0),
                160_003_584,
                "PLE table cols"
            );
        }
    }
}
