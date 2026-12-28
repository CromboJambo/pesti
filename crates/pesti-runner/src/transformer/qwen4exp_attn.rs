//! QSA (Qwen Sparse Attention) for Qwen4-exp — stage 4c.
//!
//! Full-attention layers (`i % full_attention_interval == 3`, plus the MTP
//! block) use lightning-indexer selection over pooled KV cells instead of
//! dense attention. Everything below is extracted from llama.cpp master
//! (`src/models/qwen4exp.cpp` + `ggml/src/ggml-cpu/ops.cpp`) with line-level
//! citations at each step.
//!
//! # Per-token decode flow (QSA layer, compress_ratio = kpool = 4)
//!
//! 1. **Main projections** — `attn_q` produces the joint `[q | gate]` tensor
//!    (`split_qg`, interleaved per head), `attn_k`/`attn_v` produce the KV
//!    halves. Q and K get per-head RMSNorm; the gate does not
//!    (`build_layer_attn`, qwen4exp.cpp).
//! 2. **RoPE** — first `n_rot` dims of Q and K, text-only MRoPE reduction
//!    (all section positions equal → standard half-split rope; same argument
//!    as qwen35's `rope_per_head`). The indexer uses the *same* layer rope
//!    params (`build_rope`, not `build_rope_indexer` — qwen4exp.cpp:1099/1142/1165).
//! 3. **Indexer key** — `indexer.k_proj · x` → raw cell key `[idx_dim]`,
//!    stored un-normed and un-rotated ("pooling happens before norm and
//!    rotation", qwen4exp.cpp:1073 comment). When the token is the last
//!    member of its pool (`pos % kpool == kpool - 1`), the pool key is
//!    formed: **mean of member raw keys (sequential slice adds, then ×
//!    1/kpool) → RMSNorm(index_k_norm) → RoPE at the pool's last-member
//!    position** (build_qsa_sel).
//! 4. **Indexer query** — `indexer.q_proj · x` → `[n_idx_heads × idx_dim]`,
//!    per-head RMSNorm(index_q_norm), RoPE at the token position.
//! 5. **Lightning scores** — `score[p] = Σ_h relu(q_h · pooled_p) · w` with
//!    uniform `w = 1/√idx_dim`, accumulated per head in master's order
//!    (`score += MAX(qk, 0) * w[h]`, ggml-cpu/ops.cpp
//!    `ggml_compute_forward_lightning_indexer`). The f16 mask is *added* to
//!    the score; native marks incomplete pools by simply not scoring them.
//! 6. **Selection** — top `min(n_pools, indexer_top_k / kpool)` pools by
//!    score (stable descending sort; master uses `ggml_top_k` unordered —
//!    tie order at the boundary is the one approximation vs master, ties are
//!    measure-zero on real weights). Live selected pools contribute their
//!    `kpool` cells; the current incomplete block's cells ("tail") are always
//!    live (set_input_no_mem: members < kpool → tail_idxs). Mask semantics:
//!    0.0 for selected cells, -inf otherwise, added to attention scores.
//!    Master's dump-row remapping is a flash-attn/meta-backend compat detail
//!    — a native f32 cache with an additive mask is semantically identical.
//! 7. **Masked attention** — GQA decode over the KV cache with the selection
//!    mask added pre-softmax (`attention_decode_masked`). Causality is
//!    structural: selected cells are always ≤ pos (pools visible from their
//!    last member, tail ends at pos). `kq_scale = 1/√head_dim` (the
//!    `f_attention_scale` KV key is unset for qwen4exp).
//! 8. **Output gate + projection** — `attn_out ⊙ sigmoid(gate)` elementwise
//!    (`mul_act`, gate layout == q layout), then `attn_output` projection.
//!
//! Skipped vs master (documented deviations, both KV-quantization-only
//! optimizations with no semantic effect on an f32 cache): the Hadamard
//! rotation before quantized-KV storage and its undo on V.
//!
//! # Stateless math, stateful caches
//!
//! Like `qwen35_attn`, this module owns no IO: [`QsaLayerWeights`] are
//! dequantized f32 (tier-D seam via [`dequant_by_dtype`]), [`QsaState`] holds
//! the per-layer caches. Sequential decode only — prompt prefill through the
//! same path is a stage-4e assembly concern (master regroups pools across
//! ubatches in `set_input_kpool`; sequential single-token steps reproduce the
//! same state machine).

use std::cmp::Ordering;

use crate::error::{Result, RunnerError};
use crate::transformer::qwen4exp_moe::{dequant_by_dtype, gemv_colmajor};
use crate::transformer::qwen35_attn::{
    attention_decode_masked, rmsnorm_per_head, rope_per_head, split_qg,
};
use crate::transformer::qwen35_gdn::sigmoid;

// ---------------------------------------------------------------------------
// Dimensions
// ---------------------------------------------------------------------------

/// Geometry for one QSA attention layer. Production values (from the GGUF
/// header): n_heads=16, n_kv_heads=2, head_dim=256, n_rot=64, idx_dim=128,
/// n_idx_heads=4, indexer_top_k=2048, kpool=compress_ratios[i]=4.
#[derive(Debug, Clone)]
pub struct Qwen4ExpAttnDims {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// RoPE-rotated prefix width (rope.dimension_count).
    pub n_rot: usize,
    pub rope_base: f32,
    /// f_norm_rms_eps — shared by attention and indexer norms.
    pub eps: f32,
    /// Indexer key length (attention.indexer.key_length = 128).
    pub idx_dim: usize,
    /// Indexer head count (attention.indexer.head_count = 4).
    pub n_idx_heads: usize,
    /// attention.indexer.top_k = 2048 → selects top_k/kpool pools.
    pub indexer_top_k: usize,
    /// compress_ratio of this layer (= QSA pool block size, 4).
    pub kpool: usize,
}

impl Qwen4ExpAttnDims {
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
    pub fn qg_dim(&self) -> usize {
        self.n_heads * 2 * self.head_dim
    }
    pub fn idx_q_dim(&self) -> usize {
        self.n_idx_heads * self.idx_dim
    }
}

// ---------------------------------------------------------------------------
// Weights (tier-D: dequantized f32, ggml colmajor layout)
// ---------------------------------------------------------------------------

/// Raw tensor bundle for [`QsaLayerWeights::from_raw`]: `(data, dtype)` pairs
/// exactly as they appear in the GGUF file.
#[derive(Clone)]
pub struct QsaRawTensors<'a> {
    pub attn_q: (&'a [u8], u32),
    pub attn_k: (&'a [u8], u32),
    pub attn_v: (&'a [u8], u32),
    pub attn_output: (&'a [u8], u32),
    pub attn_q_norm: (&'a [u8], u32),
    pub attn_k_norm: (&'a [u8], u32),
    pub idx_q_proj: (&'a [u8], u32),
    pub idx_k_proj: (&'a [u8], u32),
    pub idx_q_norm: (&'a [u8], u32),
    pub idx_k_norm: (&'a [u8], u32),
}

/// Dequantized f32 weights for one QSA layer. Projections keep ggml's
/// colmajor layout (`w[o * in_dim + i]`), consumed by [`gemv_colmajor`].
#[derive(Debug, Clone)]
pub struct QsaLayerWeights {
    pub n_embd: usize,
    /// `[n_embd × n_heads·2·head_dim]` — joint Q+gate projection.
    pub q_w: Vec<f32>,
    /// `[n_embd × kv_dim]`.
    pub k_w: Vec<f32>,
    /// `[n_embd × kv_dim]`.
    pub v_w: Vec<f32>,
    /// `[n_heads·head_dim × n_embd]` — output projection.
    pub wo_w: Vec<f32>,
    /// `[head_dim]` per-head Q RMSNorm weight.
    pub q_norm_w: Vec<f32>,
    /// `[head_dim]` per-head K RMSNorm weight.
    pub k_norm_w: Vec<f32>,
    /// `[n_embd × n_idx_heads·idx_dim]` (BF16 in file).
    pub idx_q_w: Vec<f32>,
    /// `[n_embd × idx_dim]` (BF16 in file).
    pub idx_k_w: Vec<f32>,
    /// `[idx_dim]` indexer Q RMSNorm weight.
    pub idx_q_norm_w: Vec<f32>,
    /// `[idx_dim]` indexer pooled-key RMSNorm weight.
    pub idx_k_norm_w: Vec<f32>,
}

/// F32 tensors pass through; everything else goes through the shared
/// dtype-dequant seam (same table the MoE/GDN stages use).
fn dequant_tensor(raw: &[u8], dtype: u32, element_count: usize) -> Result<Vec<f32>> {
    if dtype == 0 {
        // GgufDtype::F32 (stable GGUF spec dtype number).
        let expected = element_count * 4;
        if raw.len() < expected {
            return Err(RunnerError::ModelLoad(format!(
                "qwen4exp_attn: F32 tensor too small: got {} bytes, need {}",
                raw.len(),
                expected
            )));
        }
        Ok((0..element_count)
            .map(|i| {
                f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]])
            })
            .collect())
    } else {
        dequant_by_dtype(dtype, raw, element_count)
    }
}

impl QsaLayerWeights {
    pub fn from_raw(n_embd: usize, dims: &Qwen4ExpAttnDims, t: &QsaRawTensors) -> Result<Self> {
        let kv_dim = dims.kv_dim();
        let qg_dim = dims.qg_dim();
        let idx_q_dim = dims.idx_q_dim();
        let wo_in = dims.n_heads * dims.head_dim;

        let deq = |what: &str, (raw, dtype): (&[u8], u32), n: usize| -> Result<Vec<f32>> {
            dequant_tensor(raw, dtype, n)
                .map_err(|e| RunnerError::ModelLoad(format!("qwen4exp_attn {what}: {e}")))
        };

        Ok(Self {
            n_embd,
            q_w: deq("attn_q", t.attn_q, n_embd * qg_dim)?,
            k_w: deq("attn_k", t.attn_k, n_embd * kv_dim)?,
            v_w: deq("attn_v", t.attn_v, n_embd * kv_dim)?,
            wo_w: deq("attn_output", t.attn_output, wo_in * n_embd)?,
            q_norm_w: deq("attn_q_norm", t.attn_q_norm, dims.head_dim)?,
            k_norm_w: deq("attn_k_norm", t.attn_k_norm, dims.head_dim)?,
            idx_q_w: deq("indexer.q_proj", t.idx_q_proj, n_embd * idx_q_dim)?,
            idx_k_w: deq("indexer.k_proj", t.idx_k_proj, n_embd * dims.idx_dim)?,
            idx_q_norm_w: deq("indexer.q_norm", t.idx_q_norm, dims.idx_dim)?,
            idx_k_norm_w: deq("indexer.k_norm", t.idx_k_norm, dims.idx_dim)?,
        })
    }
}

// ---------------------------------------------------------------------------
// State (per-layer caches)
// ---------------------------------------------------------------------------

/// Per-layer decode state: main KV cache (RoPE'd keys, raw values), indexer
/// raw-key cache per cell, and pooled keys per completed pool.
#[derive(Debug)]
pub struct QsaState {
    /// `[max_len × kv_dim]`, row-major by position.
    pub k_cache: Vec<f32>,
    /// `[max_len × kv_dim]`.
    pub v_cache: Vec<f32>,
    pub cache_len: usize,
    /// `[max_len × idx_dim]` — raw (un-normed, un-rotated) indexer keys.
    pub idx_raw: Vec<f32>,
    /// `[max_pools × idx_dim]` — norm+RoPE'd pooled keys; pool `p` covers
    /// cells `[p·kpool, (p+1)·kpool)` and is valid once `n_pools > p`.
    pub pooled: Vec<f32>,
    pub n_pools: usize,
}

impl QsaState {
    pub fn new(max_len: usize, dims: &Qwen4ExpAttnDims) -> Self {
        let kv_dim = dims.kv_dim();
        let max_pools = max_len.div_ceil(dims.kpool);
        Self {
            k_cache: vec![0.0; max_len * kv_dim],
            v_cache: vec![0.0; max_len * kv_dim],
            cache_len: 0,
            idx_raw: vec![0.0; max_len * dims.idx_dim],
            pooled: vec![0.0; max_pools * dims.idx_dim],
            n_pools: 0,
        }
    }

    pub fn max_len(&self, dims: &Qwen4ExpAttnDims) -> usize {
        self.k_cache.len() / dims.kv_dim()
    }

    /// Append one position's RoPE'd key and raw value.
    pub fn append_kv(&mut self, k: &[f32], v: &[f32], dims: &Qwen4ExpAttnDims) -> Result<()> {
        let kv_dim = dims.kv_dim();
        if k.len() != kv_dim || v.len() != kv_dim {
            return Err(RunnerError::ModelLoad(format!(
                "qsa: append_kv shape mismatch: k={} v={} expected {}",
                k.len(),
                v.len(),
                kv_dim
            )));
        }
        if self.cache_len >= self.max_len(dims) {
            return Err(RunnerError::ModelLoad(format!(
                "qsa: KV cache full at {} positions",
                self.cache_len
            )));
        }
        let off = self.cache_len * kv_dim;
        self.k_cache[off..off + kv_dim].copy_from_slice(k);
        self.v_cache[off..off + kv_dim].copy_from_slice(v);
        self.cache_len += 1;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Lightning indexer scoring
// ---------------------------------------------------------------------------

/// `score[p] = Σ_h relu(q_h · pooled_p) · w`, uniform `w = 1/√idx_dim`,
/// accumulated per head in master's order (`ops.cpp`:
/// `score += MAX(qk, 0.0f) * w_row[h]`). Only completed pools are scored;
/// master marks the rest -inf via the pool mask and adds it to the score —
/// identical live sets (see module doc §6).
pub fn lightning_scores(
    q_idx: &[f32],
    pooled: &[f32],
    n_pools: usize,
    dims: &Qwen4ExpAttnDims,
) -> Vec<f32> {
    let idx_dim = dims.idx_dim;
    let weight = 1.0 / (idx_dim as f32).sqrt();
    let mut scores = vec![0.0f32; n_pools];
    for p in 0..n_pools {
        let k_row = &pooled[p * idx_dim..(p + 1) * idx_dim];
        let mut score = 0.0f32;
        for h in 0..dims.n_idx_heads {
            let q_row = &q_idx[h * idx_dim..(h + 1) * idx_dim];
            let qk: f32 = q_row.iter().zip(k_row).map(|(a, b)| a * b).sum();
            score += qk.max(0.0) * weight;
        }
        scores[p] = score;
    }
    scores
}

// ---------------------------------------------------------------------------
// Selection mask
// ---------------------------------------------------------------------------

/// Build the additive attention mask for one token: `0.0` on selected cells,
/// `-inf` elsewhere.
///
/// - Top `min(scores.len(), indexer_top_k / kpool)` pools by score win
///   (stable descending sort — ties keep lower pool index first; master's
///   `ggml_top_k` is unordered, so boundary tie order is the one deliberate
///   approximation).
/// - The current incomplete block's cells (`pos / kpool * kpool ..= pos`,
///   when `pos % kpool != kpool - 1`) are the tail and always live.
///
/// `cache_len` must be the post-append length (the mask indexes cache rows).
pub fn qsa_select_mask(
    scores: &[f32],
    cache_len: usize,
    pos: usize,
    dims: &Qwen4ExpAttnDims,
) -> Vec<f32> {
    let mut mask = vec![f32::NEG_INFINITY; cache_len];

    let n_top = scores.len().min(dims.indexer_top_k / dims.kpool);
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(Ordering::Equal));
    for &p in order.iter().take(n_top) {
        // Defensive: native only scores completed pools (finite scores), but
        // mirror master's live clamp anyway.
        if !scores[p].is_finite() {
            continue;
        }
        let start = p * dims.kpool;
        for c in start..start + dims.kpool {
            if c < cache_len {
                mask[c] = 0.0;
            }
        }
    }

    // Tail: members of the current incomplete block are always live.
    if pos % dims.kpool != dims.kpool - 1 {
        let b = (pos / dims.kpool) * dims.kpool;
        for c in b..=pos {
            if c < cache_len {
                mask[c] = 0.0;
            }
        }
    }

    mask
}

// ---------------------------------------------------------------------------
// Full decode step
// ---------------------------------------------------------------------------

/// One QSA attention layer's decode step: projection → norms → RoPE →
/// indexer pooling/scoring/selection → masked attention → output gate → wo.
///
/// `x` is the hc-mixed residual `[n_embd]`; `pos` is the token position;
/// `state` is mutated (KV append + indexer caches). Returns the layer output
/// `[n_embd]`, ready for the hyper-connection combine (stage 4e).
pub fn qwen4exp_attn_decode_step(
    dims: &Qwen4ExpAttnDims,
    w: &QsaLayerWeights,
    state: &mut QsaState,
    x: &[f32],
    pos: usize,
) -> Result<Vec<f32>> {
    let n_embd = w.n_embd;
    if x.len() != n_embd {
        return Err(RunnerError::ModelLoad(format!(
            "qwen4exp_attn: input length {} != n_embd {}",
            x.len(),
            n_embd
        )));
    }
    if pos >= state.max_len(dims) {
        return Err(RunnerError::ModelLoad(format!(
            "qsa: position {pos} beyond cache max_len {}",
            state.max_len(dims)
        )));
    }

    let hd = dims.head_dim;
    let kv_dim = dims.kv_dim();
    let idx_dim = dims.idx_dim;

    // 1. Projections (ggml colmajor GEMV).
    let qg = gemv_colmajor(&w.q_w, x, n_embd, dims.qg_dim());
    let k = gemv_colmajor(&w.k_w, x, n_embd, kv_dim);
    let v = gemv_colmajor(&w.v_w, x, n_embd, kv_dim);

    // 2. Split [q | gate], RMSNorm Q and K (gate is not normed).
    let (mut q, gate) = split_qg(&qg, dims.n_heads, hd);
    rmsnorm_per_head(&mut q, &w.q_norm_w, hd, dims.eps);
    let mut k_normed = k.clone();
    rmsnorm_per_head(&mut k_normed, &w.k_norm_w, hd, dims.eps);

    // 3. RoPE on the first n_rot dims (text-only MRoPE reduction).
    rope_per_head(&mut q, dims.n_heads, hd, dims.n_rot, pos, dims.rope_base);
    rope_per_head(
        &mut k_normed,
        dims.n_kv_heads,
        hd,
        dims.n_rot,
        pos,
        dims.rope_base,
    );

    // 4. Indexer raw key for this cell; complete the pool if this token is
    //    its last member (mean → RMSNorm → RoPE at the last-member position).
    let k_raw = gemv_colmajor(&w.idx_k_w, x, n_embd, idx_dim);
    state.idx_raw[pos * idx_dim..(pos + 1) * idx_dim].copy_from_slice(&k_raw);
    if pos % dims.kpool == dims.kpool - 1 {
        let p = pos / dims.kpool;
        // Master: pooled_new = slice0, then sequential += per remaining
        // member, then × (1/kpool) — mirrored op-for-op.
        let base = p * dims.kpool * idx_dim;
        let mut pooled_key = state.idx_raw[base..base + idx_dim].to_vec();
        for i in 1..dims.kpool {
            let cell = &state.idx_raw[base + i * idx_dim..base + (i + 1) * idx_dim];
            for (dst, src) in pooled_key.iter_mut().zip(cell) {
                *dst += *src;
            }
        }
        let scale = 1.0 / dims.kpool as f32;
        for dst in pooled_key.iter_mut() {
            *dst *= scale;
        }
        rmsnorm_per_head(&mut pooled_key, &w.idx_k_norm_w, idx_dim, dims.eps);
        rope_per_head(&mut pooled_key, 1, idx_dim, dims.n_rot, pos, dims.rope_base);
        let poff = p * idx_dim;
        state.pooled[poff..poff + idx_dim].copy_from_slice(&pooled_key);
        state.n_pools = state.n_pools.max(p + 1);
    }

    // 5. Indexer query: projection → per-head RMSNorm(idx_dim) → RoPE@pos.
    let mut q_idx = gemv_colmajor(&w.idx_q_w, x, n_embd, dims.idx_q_dim());
    rmsnorm_per_head(&mut q_idx, &w.idx_q_norm_w, idx_dim, dims.eps);
    rope_per_head(
        &mut q_idx,
        dims.n_idx_heads,
        idx_dim,
        dims.n_rot,
        pos,
        dims.rope_base,
    );

    // 6. Scores over completed pools → selection mask.
    let scores = lightning_scores(&q_idx, &state.pooled, state.n_pools, dims);

    // 7. Append RoPE'd K + raw V, then masked attention over the cache.
    state.append_kv(&k_normed, &v, dims)?;
    let mask = qsa_select_mask(&scores, state.cache_len, pos, dims);
    let attn_out = attention_decode_masked(
        &q,
        &state.k_cache[..state.cache_len * kv_dim],
        &state.v_cache[..state.cache_len * kv_dim],
        state.cache_len,
        Some(&mask),
        dims.n_heads,
        dims.n_kv_heads,
        hd,
    );

    // 8. Output gate (gate layout == q layout) + wo projection.
    let gated: Vec<f32> = attn_out
        .iter()
        .zip(gate.iter())
        .map(|(a, g)| a * sigmoid(*g))
        .collect();
    Ok(gemv_colmajor(&w.wo_w, &gated, dims.n_heads * hd, n_embd))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Small synthetic dims: kpool=2 so a two-token test exercises both the
    /// tail-only path (pos 0) and pool completion + scoring (pos 1).
    fn synth_dims() -> Qwen4ExpAttnDims {
        Qwen4ExpAttnDims {
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            n_rot: 4,
            rope_base: 10000.0,
            eps: 1e-6,
            idx_dim: 4,
            n_idx_heads: 2,
            indexer_top_k: 4, // → n_top = min(n_pools, 2)
            kpool: 2,
        }
    }

    fn synth_weights(dims: &Qwen4ExpAttnDims, n_embd: usize) -> QsaLayerWeights {
        let mut seed = 0x1234_5678_u32;
        let mut rnd = move || {
            // LCG → small deterministic values.
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32) / 8388608.0 - 1.0 // [-1, 1)
        };
        let mut mk = |n: usize| -> Vec<f32> { (0..n).map(|_| rnd()).collect() };
        QsaLayerWeights {
            n_embd,
            q_w: mk(n_embd * dims.qg_dim()),
            k_w: mk(n_embd * dims.kv_dim()),
            v_w: mk(n_embd * dims.kv_dim()),
            wo_w: mk(dims.n_heads * dims.head_dim * n_embd),
            q_norm_w: mk(dims.head_dim),
            k_norm_w: mk(dims.head_dim),
            idx_q_w: mk(n_embd * dims.idx_q_dim()),
            idx_k_w: mk(n_embd * dims.idx_dim),
            idx_q_norm_w: mk(dims.idx_dim),
            idx_k_norm_w: mk(dims.idx_dim),
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    // -- lightning scoring anchor (hand-computed) ---------------------------

    #[test]
    fn lightning_scores_anchor() {
        let dims = Qwen4ExpAttnDims {
            idx_dim: 4,
            n_idx_heads: 2,
            ..synth_dims()
        };
        // weight = 1/sqrt(4) = 0.5
        let q_idx = [1.0f32, -1.0, 2.0, 0.0, -1.0, 0.0, 1.0, 1.0];
        // pool 0: h0 dot = 1-1+2+0 = 2 → relu 2; h1 dot = -1+0+1+1 = 1 → relu 1
        //         score = 2*0.5 + 1*0.5 = 1.5
        // pool 1: h0 dot = -1+1+0+0 = 0 → relu 0; h1 dot = 1+0+0+1 = 2 → relu 2
        //         score = 0*0.5 + 2*0.5 = 1.0
        let pooled = [1.0f32, 1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 1.0];
        let scores = lightning_scores(&q_idx, &pooled, 2, &dims);
        assert_eq!(scores[0].to_bits(), 1.5f32.to_bits());
        assert_eq!(scores[1].to_bits(), 1.0f32.to_bits());
    }

    // -- selection mask anchor ------------------------------------------------

    #[test]
    fn qsa_select_mask_anchor() {
        let dims = Qwen4ExpAttnDims {
            kpool: 4,
            indexer_top_k: 8, // → n_top = min(n_pools, 2)
            ..synth_dims()
        };
        // 3 completed pools; top-2 = p0 (5.0), p2 (3.0). pos=13 → r=1 ≠ 3,
        // tail = block cells {12, 13}.
        let scores = [5.0f32, 1.0, 3.0];
        let mask = qsa_select_mask(&scores, 16, 13, &dims);
        let expected_live = [0, 1, 2, 3, 8, 9, 10, 11, 12, 13];
        for c in 0..16 {
            if expected_live.contains(&c) {
                assert_eq!(mask[c], 0.0, "cell {c} should be live");
            } else {
                assert!(
                    mask[c].is_infinite() && mask[c] < 0.0,
                    "cell {c} should be -inf"
                );
            }
        }

        // No completed pools yet: tail-only mask.
        let mask = qsa_select_mask(&[], 1, 0, &dims);
        assert_eq!(mask.len(), 1);
        assert_eq!(mask[0], 0.0);

        // Pool just completed (pos % kpool == kpool - 1): no tail; the top
        // pool's cells are live even though they end at pos. Narrow top_k so
        // only p1 (7.0) is selected.
        let dims_narrow = Qwen4ExpAttnDims {
            kpool: 4,
            indexer_top_k: 4, // → n_top = min(2, 1) = 1
            ..synth_dims()
        };
        let mask = qsa_select_mask(&[2.0f32, 7.0], 8, 7, &dims_narrow);
        assert_eq!(mask[4], 0.0); // p1 wins (7.0 > 2.0)
        assert_eq!(mask[5], 0.0);
        assert_eq!(mask[6], 0.0);
        assert_eq!(mask[7], 0.0);
        assert!(mask[0] < 0.0 && mask[3] < 0.0);
    }

    // -- masked attention refactor guard --------------------------------------

    #[test]
    fn masked_attention_zero_mask_is_dense() {
        let (n_heads, n_kv_heads, head_dim, cache_len) = (4, 2, 8, 5);
        let mut seed = 42u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32) / 8388608.0 - 1.0
        };
        let q: Vec<f32> = (0..n_heads * head_dim).map(|_| rnd()).collect();
        let k_cache: Vec<f32> = (0..cache_len * n_kv_heads * head_dim)
            .map(|_| rnd())
            .collect();
        let v_cache: Vec<f32> = (0..cache_len * n_kv_heads * head_dim)
            .map(|_| rnd())
            .collect();

        let dense = attention_decode_masked(
            &q, &k_cache, &v_cache, cache_len, None, n_heads, n_kv_heads, head_dim,
        );
        let zeros = vec![0.0f32; cache_len];
        let masked = attention_decode_masked(
            &q,
            &k_cache,
            &v_cache,
            cache_len,
            Some(&zeros),
            n_heads,
            n_kv_heads,
            head_dim,
        );
        assert_eq!(bits(&dense), bits(&masked));

        // A -inf on one cell removes it exactly (weight → 0).
        let mut m2 = zeros.clone();
        m2[2] = f32::NEG_INFINITY;
        let masked2 = attention_decode_masked(
            &q,
            &k_cache,
            &v_cache,
            cache_len,
            Some(&m2),
            n_heads,
            n_kv_heads,
            head_dim,
        );
        assert!(masked2.iter().all(|v| v.is_finite()));
        assert_ne!(bits(&masked2), bits(&dense));
    }

    // -- full step, two tokens, bit-exact vs independent reference -----------

    /// Independent reference for the NEW math (pooling order, scoring,
    /// selection, masked attention, gating). Anchored primitives
    /// (gemv_colmajor, split_qg, rmsnorm_per_head, rope_per_head, sigmoid)
    /// are reused — they carry their own verified test suites.
    #[allow(clippy::too_many_arguments)]
    fn ref_step(
        dims: &Qwen4ExpAttnDims,
        w: &QsaLayerWeights,
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
        idx_raw: &mut Vec<f32>,
        pooled: &mut Vec<f32>,
        n_pools: &mut usize,
        x: &[f32],
        pos: usize,
    ) -> Vec<f32> {
        let n_embd = w.n_embd;
        let hd = dims.head_dim;
        let kv_dim = dims.kv_dim();
        let idx_dim = dims.idx_dim;

        let qg = gemv_colmajor(&w.q_w, x, n_embd, dims.qg_dim());
        let k = gemv_colmajor(&w.k_w, x, n_embd, kv_dim);
        let v = gemv_colmajor(&w.v_w, x, n_embd, kv_dim);
        let (mut q, gate) = split_qg(&qg, dims.n_heads, hd);
        rmsnorm_per_head(&mut q, &w.q_norm_w, hd, dims.eps);
        let mut k_n = k.clone();
        rmsnorm_per_head(&mut k_n, &w.k_norm_w, hd, dims.eps);
        rope_per_head(&mut q, dims.n_heads, hd, dims.n_rot, pos, dims.rope_base);
        rope_per_head(
            &mut k_n,
            dims.n_kv_heads,
            hd,
            dims.n_rot,
            pos,
            dims.rope_base,
        );

        // Indexer raw key + pool completion.
        let k_raw = gemv_colmajor(&w.idx_k_w, x, n_embd, idx_dim);
        idx_raw[pos * idx_dim..(pos + 1) * idx_dim].copy_from_slice(&k_raw);
        if pos % dims.kpool == dims.kpool - 1 {
            let p = pos / dims.kpool;
            // master order: copy first member, += rest, × (1/kpool).
            let base = p * dims.kpool * idx_dim;
            let mut pk = idx_raw[base..base + idx_dim].to_vec();
            for i in 1..dims.kpool {
                for (dst, src) in pk
                    .iter_mut()
                    .zip(&idx_raw[base + i * idx_dim..base + (i + 1) * idx_dim])
                {
                    *dst += *src;
                }
            }
            let inv = 1.0 / dims.kpool as f32;
            pk.iter_mut().for_each(|d| *d *= inv);
            rmsnorm_per_head(&mut pk, &w.idx_k_norm_w, idx_dim, dims.eps);
            rope_per_head(&mut pk, 1, idx_dim, dims.n_rot, pos, dims.rope_base);
            pooled[p * idx_dim..(p + 1) * idx_dim].copy_from_slice(&pk);
            *n_pools = (*n_pools).max(p + 1);
        }

        let mut q_idx = gemv_colmajor(&w.idx_q_w, x, n_embd, dims.idx_q_dim());
        rmsnorm_per_head(&mut q_idx, &w.idx_q_norm_w, idx_dim, dims.eps);
        rope_per_head(
            &mut q_idx,
            dims.n_idx_heads,
            idx_dim,
            dims.n_rot,
            pos,
            dims.rope_base,
        );

        // Scores: Σ_h relu(dot)·w accumulated per head.
        let weight = 1.0 / (idx_dim as f32).sqrt();
        let mut scores = vec![0.0f32; *n_pools];
        for p in 0..*n_pools {
            let mut s = 0.0f32;
            for h in 0..dims.n_idx_heads {
                let dot: f32 = q_idx[h * idx_dim..(h + 1) * idx_dim]
                    .iter()
                    .zip(&pooled[p * idx_dim..(p + 1) * idx_dim])
                    .map(|(a, b)| a * b)
                    .sum();
                s += dot.max(0.0) * weight;
            }
            scores[p] = s;
        }

        // Selection: top min(n_pools, top_k/kpool), stable desc; + tail.
        let cache_len = pos + 1;
        k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k_n);
        v_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);
        let mut mask = vec![f32::NEG_INFINITY; cache_len];
        let n_top = scores.len().min(dims.indexer_top_k / dims.kpool);
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(Ordering::Equal));
        for &p in order.iter().take(n_top) {
            for c in p * dims.kpool..(p + 1) * dims.kpool {
                mask[c] = 0.0;
            }
        }
        if pos % dims.kpool != dims.kpool - 1 {
            let b = (pos / dims.kpool) * dims.kpool;
            for c in b..=pos {
                mask[c] = 0.0;
            }
        }

        // Masked attention — mirrors qwen35_attn's exact op order
        // (t-outer/d-inner V accumulation, fold-max softmax).
        let scale = 1.0 / (hd as f32).sqrt();
        let hpg = dims.n_heads / dims.n_kv_heads;
        let mut out = vec![0.0f32; dims.n_heads * hd];
        for h in 0..dims.n_heads {
            let kv = h / hpg;
            let mut sc = vec![0.0f32; cache_len];
            for t in 0..cache_len {
                let dot: f32 = q[h * hd..(h + 1) * hd]
                    .iter()
                    .zip(&k_cache[t * kv_dim + kv * hd..t * kv_dim + (kv + 1) * hd])
                    .map(|(a, b)| a * b)
                    .sum();
                let mut s = dot * scale;
                s += mask[t];
                sc[t] = s;
            }
            let max_s = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = sc.iter().map(|s| (s - max_s).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            let wts: Vec<f32> = exps.iter().map(|e| e / sum_e).collect();
            for t in 0..cache_len {
                for d in 0..hd {
                    out[h * hd + d] += wts[t] * v_cache[t * kv_dim + kv * hd + d];
                }
            }
        }

        let gated: Vec<f32> = out
            .iter()
            .zip(gate.iter())
            .map(|(a, g)| a * sigmoid(*g))
            .collect();
        gemv_colmajor(&w.wo_w, &gated, dims.n_heads * hd, n_embd)
    }

    #[test]
    fn full_step_two_tokens_bit_exact() {
        let dims = synth_dims();
        let n_embd = 8;
        let w = synth_weights(&dims, n_embd);
        let mut state = QsaState::new(4, &dims);

        // Reference-side caches.
        let mut rk_cache = vec![0.0f32; 4 * dims.kv_dim()];
        let mut rv_cache = vec![0.0f32; 4 * dims.kv_dim()];
        let mut r_idx = vec![0.0f32; 4 * dims.idx_dim];
        let mut r_pooled = vec![0.0f32; 2 * dims.idx_dim];
        let mut r_n_pools = 0usize;

        let xs: Vec<Vec<f32>> = (0..2)
            .map(|t| {
                let mut seed = 7777 + t as u32;
                (0..n_embd)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((seed >> 8) as f32) / 8388608.0 - 1.0
                    })
                    .collect()
            })
            .collect();

        for (pos, x) in xs.iter().enumerate() {
            let got = qwen4exp_attn_decode_step(&dims, &w, &mut state, x, pos).unwrap();
            let want = ref_step(
                &dims,
                &w,
                &mut rk_cache,
                &mut rv_cache,
                &mut r_idx,
                &mut r_pooled,
                &mut r_n_pools,
                x,
                pos,
            );
            assert_eq!(
                bits(&got),
                bits(&want),
                "token {pos} diverged from reference"
            );
        }

        // State invariants after two tokens with kpool=2: pool 0 completed.
        assert_eq!(state.cache_len, 2);
        assert_eq!(state.n_pools, 1);
        assert_eq!(r_n_pools, 1);
        assert_eq!(bits(&state.pooled), bits(&r_pooled));
    }

    // -- from_raw geometry (Q8_0 / BF16 / F32) --------------------------------

    #[test]
    fn from_raw_geometry_and_errors() {
        let dims = synth_dims();
        let n_embd = 8;
        // Stable GGUF spec dtype numbers (verified against pesti-gguf types.rs).
        let q8 = 8u32; // Q8_0
        let bf16 = 30u32; // BF16
        let f32t = 0u32; // F32

        // Q8_0: 34-byte blocks (f16 scale + 32×i8); scale 1.0, q byte = e % 7.
        let mk_q8 = |n: usize| -> Vec<u8> {
            let mut v = Vec::with_capacity(n.div_ceil(32) * 34);
            for b in 0..n.div_ceil(32) {
                v.extend_from_slice(&[0x00, 0x3C]); // f16 1.0 (LE)
                for i in 0..32 {
                    let e = b * 32 + i;
                    v.push(if e < n { (e % 7) as u8 } else { 0 });
                }
            }
            v
        };
        // BF16 from exactly-representable f32 values.
        let mk_bf16 = |vals: &[f32]| -> Vec<u8> {
            let mut v = Vec::with_capacity(vals.len() * 2);
            for &x in vals {
                v.extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
            }
            v
        };
        let mk_f32 = |vals: &[f32]| -> Vec<u8> {
            let mut v = Vec::with_capacity(vals.len() * 4);
            for &x in vals {
                v.extend_from_slice(&x.to_le_bytes());
            }
            v
        };

        let q_w_raw = mk_q8(n_embd * dims.qg_dim()); // 128 elems
        let k_w_raw = mk_q8(n_embd * dims.kv_dim()); // 32
        let v_w_raw = mk_q8(n_embd * dims.kv_dim());
        let wo_raw = mk_q8(dims.n_heads * dims.head_dim * n_embd); // 64
        let bf16_vals: Vec<f32> = (0..n_embd * dims.idx_q_dim())
            .map(|i| [1.0f32, -2.5, 0.75, 2.0][i % 4])
            .collect();
        let idx_q_raw = mk_bf16(&bf16_vals);
        let idx_k_vals: Vec<f32> = (0..n_embd * dims.idx_dim)
            .map(|i| [0.5f32, -1.25][i % 2])
            .collect();
        let idx_k_raw = mk_bf16(&idx_k_vals);
        let q_norm_vals: Vec<f32> = (0..dims.head_dim).map(|i| 1.0 + i as f32 * 0.25).collect();
        let k_norm_vals: Vec<f32> = (0..dims.head_dim).map(|i| 2.0 - i as f32 * 0.5).collect();
        let iq_norm_vals: Vec<f32> = (0..dims.idx_dim).map(|i| 0.5 + i as f32).collect();
        let ik_norm_vals: Vec<f32> = (0..dims.idx_dim).map(|i| -0.25 * i as f32).collect();

        let t = QsaRawTensors {
            attn_q: (&q_w_raw, q8),
            attn_k: (&k_w_raw, q8),
            attn_v: (&v_w_raw, q8),
            attn_output: (&wo_raw, q8),
            attn_q_norm: (&mk_f32(&q_norm_vals), f32t),
            attn_k_norm: (&mk_f32(&k_norm_vals), f32t),
            idx_q_proj: (&idx_q_raw, bf16),
            idx_k_proj: (&idx_k_raw, bf16),
            idx_q_norm: (&mk_f32(&iq_norm_vals), f32t),
            idx_k_norm: (&mk_f32(&ik_norm_vals), f32t),
        };

        let w = QsaLayerWeights::from_raw(n_embd, &dims, &t).unwrap();
        assert_eq!(w.q_w.len(), n_embd * dims.qg_dim());
        assert_eq!(w.wo_w.len(), dims.n_heads * dims.head_dim * n_embd);
        // Q8_0 spot checks: value == (global element index) % 7.
        assert_eq!(w.q_w[5], 5.0);
        assert_eq!(w.q_w[7], 0.0);
        assert_eq!(w.k_w[31], (31 % 7) as f32);
        // BF16 round-trip is exact for the chosen values.
        assert_eq!(w.idx_q_w[0].to_bits(), 1.0f32.to_bits());
        assert_eq!(w.idx_q_w[1].to_bits(), (-2.5f32).to_bits());
        assert_eq!(w.idx_q_w[2].to_bits(), 0.75f32.to_bits());
        assert_eq!(w.idx_k_w[1].to_bits(), (-1.25f32).to_bits());
        // F32 passthrough.
        assert_eq!(w.q_norm_w, q_norm_vals);
        assert_eq!(w.idx_k_norm_w, ik_norm_vals);

        // Truncated raw → error, not panic.
        let bad = QsaRawTensors {
            attn_q: (&q_w_raw[..q_w_raw.len() - 1], q8),
            ..t.clone()
        };
        assert!(QsaLayerWeights::from_raw(n_embd, &dims, &bad).is_err());
    }

    // -- cache bounds ----------------------------------------------------------

    #[test]
    fn state_bounds_errors() {
        let dims = synth_dims();
        let mut state = QsaState::new(2, &dims);
        let k = vec![0.0f32; dims.kv_dim()];
        state.append_kv(&k, &k, &dims).unwrap();
        state.append_kv(&k, &k, &dims).unwrap();
        // Third append exceeds max_len=2.
        assert!(state.append_kv(&k, &k, &dims).is_err());
        // Wrong shape rejected.
        let mut s2 = QsaState::new(2, &dims);
        assert!(s2.append_kv(&[0.0; 3], &k, &dims).is_err());
    }
}
