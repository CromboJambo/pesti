//! Correct Qwen3.5 attention decode reference — Phase 3, stage 3.
//!
//! Numerical ground truth: llama.cpp `src/models/qwen35.cpp`
//! (`build_layer_attn`). Full gap analysis: `docs/spec-qwen35-native-reference.md`.
//!
//! This module is pure math over slices — no weights, no IO, no CUDA — so it
//! can be unit-tested against hand-computed vectors and later reused by both
//! the CPU reference path and the GPU dispatch path. It implements the
//! **decode step** (one token with KV cache); prefill/chunked processing is a
//! later stage.
//!
//! # Per-layer computation (mirrors llama.cpp exactly)
//!
//! 1. Joint QG projection: `qg = W_qg @ x` outputs `[n_head * 2 * head_dim]`
//!    where each head's block is `[Q(head_dim), gate(head_dim)]` interleaved.
//! 2. Split QG into Q `[n_head * head_dim]` and gate `[n_head * head_dim]`.
//! 3. Per-head RMSNorm on Q (shared weight `[head_dim]`, applied independently
//!    to each head's `head_dim` segment).
//! 4. K, V projections: `k = W_k @ x` `[n_kv_head * head_dim]`, same for V.
//! 5. Per-head RMSNorm on K (shared weight `[head_dim]`).
//! 6. RoPE on Q and K (first `n_rot` dims only; text-only MRoPE reduces to
//!    standard RoPE on the first 64 dims for Qwen3.5-4B).
//! 7. Scaled dot-product attention with causal mask: `softmax(Q @ K^T / sqrt(head_dim)) @ V`.
//! 8. Output gate: `sigmoid(gate)` multiplied element-wise into attention output.
//! 9. Output projection: `wo @ gated_output`.
//!
//! # Differences from pesti's current `Attention::forward`
//!
//! - **QG interleave**: current code treats `wq` output as flat `[n_head * head_dim]`;
//!   correct layout is `[n_head][2][head_dim]` with Q at offset 0 and gate at
//!   offset `head_dim` within each head's 2×block.
//! - **Q/K norm**: current code has no per-head normalization; llama.cpp applies
//!   RMSNorm to Q and K before RoPE (weight `[head_dim]`, shared across heads).
//! - **Output gate**: current code has no gate; llama.cpp multiplies `sigmoid(gate)`
//!   into the attention output before the `wo` projection.

use crate::transformer::qwen35_gdn::sigmoid;

/// Dimensions of a Qwen3.5 attention layer.
#[derive(Debug, Clone, Copy)]
pub struct Qwen35AttnDims {
    /// Number of query heads (`head_count`, 16 for Qwen3.5-4B).
    pub n_heads: usize,
    /// Number of key/value heads (`head_count_kv`, 4 for Qwen3.5-4B).
    pub n_kv_heads: usize,
    /// Head dimension (`key_length` = `value_length` = 256 for Qwen3.5-4B).
    pub head_dim: usize,
    /// Number of rotary dimensions (`rope.dimension_count`, 64 for Qwen3.5-4B).
    /// RoPE is applied to the first `n_rot` dims of each head's Q and K.
    pub n_rot: usize,
    /// RMSNorm eps (model's `f_norm_rms_eps`).
    pub eps: f32,
}

impl Qwen35AttnDims {
    /// Query dimension: `n_heads * head_dim`.
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Key/value dimension: `n_kv_heads * head_dim`.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Joint QG projection output width: `n_heads * 2 * head_dim` (8192 for Qwen3.5-4B).
    pub fn qg_dim(&self) -> usize {
        self.n_heads * 2 * self.head_dim
    }
}

/// Per-head RMSNorm with shared weight, applied in-place to each head's segment.
///
/// Mirrors llama.cpp `build_norm` with `LLM_NORM_RMS`: for each head `h`, normalize
/// the slice `x[h*head_dim..(h+1)*head_dim]` by its RMS, then multiply by the shared
/// weight `w[0..head_dim]`.
pub fn rmsnorm_per_head(x: &mut [f32], w: &[f32], head_dim: usize, eps: f32) {
    assert_eq!(x.len() % head_dim, 0, "x must be whole heads");
    assert_eq!(w.len(), head_dim);
    for h in 0..x.len() / head_dim {
        let seg = &mut x[h * head_dim..(h + 1) * head_dim];
        let mean_sq = seg.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
        let scale = 1.0 / (mean_sq + eps).sqrt();
        for (i, v) in seg.iter_mut().enumerate() {
            *v *= scale * w[i];
        }
    }
}

/// Split the joint QG projection into Q and gate.
///
/// Input layout: `[n_head][2][head_dim]` where each head's block is
/// `[Q(head_dim), gate(head_dim)]`. Returns `(q, gate)` both `[n_head * head_dim]`.
pub fn split_qg(qg: &[f32], n_heads: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(qg.len(), n_heads * 2 * head_dim);
    let mut q = vec![0.0f32; n_heads * head_dim];
    let mut gate = vec![0.0f32; n_heads * head_dim];
    for h in 0..n_heads {
        let block = &qg[h * 2 * head_dim..(h + 1) * 2 * head_dim];
        q[h * head_dim..(h + 1) * head_dim].copy_from_slice(&block[..head_dim]);
        gate[h * head_dim..(h + 1) * head_dim].copy_from_slice(&block[head_dim..]);
    }
    (q, gate)
}

/// Apply RoPE to the first `n_rot` dims of each head.
///
/// Text-only MRoPE (all section positions equal) reduces to standard RoPE over
/// the first `n_rot` dims with **half-split pairing** — pair `(i, i + n_rot/2)`
/// for `i in 0..n_rot/2`, matching ggml's `rotate_pairs(n_dims, n_dims/2)` for
/// `GGML_ROPE_TYPE_MROPE` and pesti's existing `RopeConfig::apply_single`.
/// Frequencies: `freq_i = pos * base^(-i / (n_rot/2))` (ggml
/// `theta_scale = powf(freq_base, -2/n_dims)`). The remaining
/// `head_dim - n_rot` dims pass through unchanged.
///
/// # Arguments
/// - `x`: `[n_heads * head_dim]`, modified in-place.
/// - `n_heads`: number of heads.
/// - `head_dim`: dimension per head.
/// - `n_rot`: number of rotary dims (must be ≤ `head_dim` and even).
/// - `pos`: current token position.
/// - `base`: RoPE frequency base (10000000.0 for Qwen3.5-4B).
pub fn rope_per_head(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    n_rot: usize,
    pos: usize,
    base: f32,
) {
    assert_eq!(x.len(), n_heads * head_dim);
    assert!(n_rot <= head_dim && n_rot % 2 == 0);
    let half = n_rot / 2;
    for h in 0..n_heads {
        let seg = &mut x[h * head_dim..h * head_dim + n_rot];
        for i in 0..half {
            let freq = 1.0 / base.powf(i as f32 / half as f32);
            let angle = pos as f32 * freq;
            let cos_a = angle.cos();
            let sin_a = angle.sin();
            let x0 = seg[i];
            let x1 = seg[i + half];
            seg[i] = x0 * cos_a - x1 * sin_a;
            seg[i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/// Scaled dot-product attention with causal mask for a single decode token.
///
/// # Arguments
/// - `q`: `[n_heads * head_dim]`, RoPE'd query for the current token.
/// - `k_cache`: `[cache_len * n_kv_heads * head_dim]`, cached keys (RoPE'd at append time).
/// - `v_cache`: `[cache_len * n_kv_heads * head_dim]`, cached values.
/// - `cache_len`: number of positions in the cache (including the current token if already appended).
///
/// # Returns
/// Attention output `[n_heads * head_dim]` (before gating and output projection).
pub fn attention_decode(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    cache_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    attention_decode_masked(
        q, k_cache, v_cache, cache_len, None, n_heads, n_kv_heads, head_dim,
    )
}

/// Same as [`attention_decode`] but adds `mask[t]` to each score before the
/// softmax (`Some`: 0.0 for selected cells, `-inf` otherwise — the QSA
/// selection mask; `None`: dense path, bit-exact with the original).
///
/// Scale stays `1/sqrt(head_dim)` internally: qwen4exp's `f_attention_scale`
/// is unset in the KV, so master's `kq_scale` equals this default.
pub fn attention_decode_masked(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    cache_len: usize,
    mask: Option<&[f32]>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    if let Some(m) = mask {
        assert_eq!(m.len(), cache_len);
    }
    assert_eq!(q.len(), n_heads * head_dim);
    assert_eq!(k_cache.len(), cache_len * n_kv_heads * head_dim);
    assert_eq!(v_cache.len(), cache_len * n_kv_heads * head_dim);

    let scale = 1.0 / (head_dim as f32).sqrt();
    let heads_per_group = n_heads / n_kv_heads;
    let mut output = vec![0.0f32; n_heads * head_dim];

    for h in 0..n_heads {
        let kv_group = h / heads_per_group;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];

        // Compute attention scores: q @ k^T for all cached positions.
        let mut scores = vec![0.0f32; cache_len];
        for t in 0..cache_len {
            let k_pos = &k_cache[t * n_kv_heads * head_dim + kv_group * head_dim
                ..t * n_kv_heads * head_dim + (kv_group + 1) * head_dim];
            let dot: f32 = q_head.iter().zip(k_pos.iter()).map(|(a, b)| a * b).sum();
            let mut s = dot * scale;
            if let Some(m) = mask {
                s += m[t];
            }
            scores[t] = s;
        }

        // Causal mask: all cached positions are eligible (cache only holds past tokens).
        // Softmax over the scores.
        let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_scores: Vec<f32> = scores.iter().map(|s| (s - max_score).exp()).collect();
        let sum_exp: f32 = exp_scores.iter().sum();
        let weights: Vec<f32> = exp_scores.iter().map(|e| e / sum_exp).collect();

        // Weighted sum of V.
        let out_head = &mut output[h * head_dim..(h + 1) * head_dim];
        for t in 0..cache_len {
            let v_pos = &v_cache[t * n_kv_heads * head_dim + kv_group * head_dim
                ..t * n_kv_heads * head_dim + (kv_group + 1) * head_dim];
            for d in 0..head_dim {
                out_head[d] += weights[t] * v_pos[d];
            }
        }
    }

    output
}

/// Full Qwen3.5 attention decode step for one layer (before wo projection).
///
/// All inputs are already-projected tensors (the caller runs the GEMMs):
/// - `qg`: `[qg_dim]` = `W_qg @ x`, joint Q+gate projection with interleaved layout.
/// - `k`: `[kv_dim]` = `W_k @ x`.
/// - `v`: `[kv_dim]` = `W_v @ x`.
/// - `q_norm_w`: `[head_dim]` shared Q RMSNorm weight.
/// - `k_norm_w`: `[head_dim]` shared K RMSNorm weight.
/// - `k_cache`, `v_cache`: cached keys (RoPE'd) and values, `[cache_len * kv_dim]`.
/// - `cache_len`: number of positions in the cache.
/// - `pos`: current token position (for RoPE).
/// - `rope_base`: RoPE frequency base.
///
/// # Returns
/// Gated attention output `[q_dim]`, ready for the `wo` projection.
pub fn qwen35_attn_decode_step(
    dims: &Qwen35AttnDims,
    qg: &[f32],
    k: &[f32],
    v: &[f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    cache_len: usize,
    pos: usize,
    rope_base: f32,
) -> Vec<f32> {
    let hd = dims.head_dim;
    let n_rot = dims.n_rot;

    assert_eq!(qg.len(), dims.qg_dim());
    assert_eq!(k.len(), dims.kv_dim());
    assert_eq!(v.len(), dims.kv_dim());
    assert_eq!(q_norm_w.len(), hd);
    assert_eq!(k_norm_w.len(), hd);
    assert_eq!(k_cache.len(), cache_len * dims.kv_dim());
    assert_eq!(v_cache.len(), cache_len * dims.kv_dim());

    // 1. Split QG into Q and gate.
    let (mut q, gate) = split_qg(qg, dims.n_heads, hd);

    // 2. Per-head RMSNorm on Q and K.
    rmsnorm_per_head(&mut q, q_norm_w, hd, dims.eps);
    let mut k_normed = k.to_vec();
    rmsnorm_per_head(&mut k_normed, k_norm_w, hd, dims.eps);

    // 3. RoPE on Q and K (first n_rot dims).
    rope_per_head(&mut q, dims.n_heads, hd, n_rot, pos, rope_base);
    rope_per_head(&mut k_normed, dims.n_kv_heads, hd, n_rot, pos, rope_base);

    // 4. Attention with cache.
    let attn_out = attention_decode(
        &q,
        k_cache,
        v_cache,
        cache_len,
        dims.n_heads,
        dims.n_kv_heads,
        hd,
    );

    // 5. Output gate: sigmoid(gate) * attn_out.
    let mut gated = vec![0.0f32; attn_out.len()];
    for i in 0..attn_out.len() {
        gated[i] = attn_out[i] * sigmoid(gate[i]);
    }

    gated
}

// ---------------------------------------------------------------------------
// Tests — hand-computed anchors
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_per_head_isolation() {
        // Two heads of dim 2: [3,4] and [1,1]. Per-head normalization is the point.
        let mut x = vec![3.0f32, 4.0, 1.0, 1.0];
        let w = vec![1.0f32; 2];
        rmsnorm_per_head(&mut x, &w, 2, 0.0);
        // Head 1: rms([1,1]) = 1 exactly → output = [1,1] * 1 * [1,1] = [1,1].
        assert!((x[2] - 1.0).abs() < 1e-6);
        assert!((x[3] - 1.0).abs() < 1e-6);
        // Head 0: [3,4]/sqrt(12.5) * [1,1].
        let e0 = 3.0 / 12.5f32.sqrt();
        let e1 = 4.0 / 12.5f32.sqrt();
        assert!((x[0] - e0).abs() < 1e-6);
        assert!((x[1] - e1).abs() < 1e-6);
    }

    #[test]
    fn split_qg_interleave_layout() {
        // n_heads=2, head_dim=3: qg layout is [Q0(3), gate0(3), Q1(3), gate1(3)].
        let qg = vec![
            1.0, 2.0, 3.0, // Q0
            4.0, 5.0, 6.0, // gate0
            7.0, 8.0, 9.0, // Q1
            10.0, 11.0, 12.0, // gate1
        ];
        let (q, gate) = split_qg(&qg, 2, 3);
        assert_eq!(q, vec![1.0, 2.0, 3.0, 7.0, 8.0, 9.0]);
        assert_eq!(gate, vec![4.0, 5.0, 6.0, 10.0, 11.0, 12.0]);
    }

    #[test]
    fn rope_identity_at_pos_zero() {
        // At pos=0, all angles are 0 → cos=1, sin=0 → identity rotation.
        let mut x = vec![1.0f32, 2.0, 3.0, 4.0];
        rope_per_head(&mut x, 1, 4, 4, 0, 10000.0);
        assert_eq!(x, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn rope_preserves_norm() {
        // RoPE is a rotation → preserves the L2 norm of each rotated pair.
        let mut x = vec![3.0f32, 4.0];
        let norm_before = (x[0] * x[0] + x[1] * x[1]).sqrt();
        rope_per_head(&mut x, 1, 2, 2, 5, 10000.0);
        let norm_after = (x[0] * x[0] + x[1] * x[1]).sqrt();
        assert!((norm_before - norm_after).abs() < 1e-5);
    }

    #[test]
    fn rope_half_split_pairing() {
        // Half-split: pair (i, i+half). With n_rot=4, half=2: pairs are (0,2) and (1,3).
        // At pos=1, base=10000: freq_0 = 1, freq_1 = 10000^(-1/2) = 0.01.
        let mut x = vec![1.0f32, 0.0, 0.0f32, 1.0];
        rope_per_head(&mut x, 1, 4, 4, 1, 10000.0);
        // Pair (0,2): angle=1 → [cos1, sin1] rotation of (1, 0) → (cos1, sin1) at idx 0,2.
        let c1 = 1.0f32.cos();
        let s1 = 1.0f32.sin();
        assert!((x[0] - c1).abs() < 1e-6); // idx 0 rotated
        assert!((x[2] - s1).abs() < 1e-6); // idx 2 = partner of idx 0
        // Pair (1,3): angle=0.01 → tiny rotation of (0, 1) → (-sin.01, cos.01)...
        // x[1]=0, x[3]=1: x[1]' = 0*cos - 1*sin = -sin(0.01); x[3]' = 0*sin + 1*cos = cos(0.01)
        let c2 = 0.01f32.cos();
        let s2 = 0.01f32.sin();
        assert!((x[1] - (-s2)).abs() < 1e-6);
        assert!((x[3] - c2).abs() < 1e-6);
    }

    #[test]
    fn rope_matches_pesti_rope_config() {
        // Cross-check: rope_per_head with n_rot == head_dim must match
        // pesti's existing RopeConfig::apply_single exactly (same pairing, same freqs).
        use crate::transformer::rope::RopeConfig;
        let n_heads = 2;
        let head_dim = 8;
        let base = 10000.0;
        let pos = 3;

        let mut a = vec![
            0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6,
        ];
        let mut b = a.clone();

        rope_per_head(&mut a, n_heads, head_dim, head_dim, pos, base);

        let cfg = RopeConfig::new(head_dim, base, 4096);
        cfg.apply_single(&mut b, n_heads, 1, pos);

        for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
            assert!((va - vb).abs() < 1e-6, "mismatch at idx {i}: {va} vs {vb}");
        }
    }

    #[test]
    fn attention_decode_single_position() {
        // Single-token cache: attention output = V (softmax of single score = 1).
        let q = vec![1.0f32, 0.0];
        let k_cache = vec![1.0f32, 0.0];
        let v_cache = vec![5.0f32, 7.0];
        let out = attention_decode(&q, &k_cache, &v_cache, 1, 1, 1, 2);
        assert!((out[0] - 5.0).abs() < 1e-6);
        assert!((out[1] - 7.0).abs() < 1e-6);
    }

    #[test]
    fn attention_decode_gqa_tiling() {
        // n_heads=2, n_kv_heads=1: both heads share the same KV.
        // Make Q heads orthogonal → different attention weights, but same V.
        let q = vec![1.0f32, 0.0, 0.0f32, 1.0];
        let k_cache = vec![1.0f32, 1.0]; // single position, shared KV head
        let v_cache = vec![3.0f32, 4.0];
        let out = attention_decode(&q, &k_cache, &v_cache, 1, 2, 1, 2);
        // Single position → weights=[1.0] for both heads → output = V for both.
        assert!((out[0] - 3.0).abs() < 1e-6);
        assert!((out[1] - 4.0).abs() < 1e-6);
        assert!((out[2] - 3.0).abs() < 1e-6);
        assert!((out[3] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn attention_decode_softmax_normalization() {
        // Two positions: verify softmax weights sum to 1 and are causal-friendly.
        let q = vec![1.0f32];
        let k_cache = vec![1.0f32, 0.5]; // two positions
        let v_cache = vec![2.0f32, 4.0];
        let out = attention_decode(&q, &k_cache, &v_cache, 2, 1, 1, 1);
        // scores = [1*1/sqrt(1), 1*0.5/sqrt(1)] = [1.0, 0.5]
        // softmax([1.0, 0.5]) ≈ [0.622, 0.378]
        // out ≈ 0.622*2 + 0.378*4 ≈ 2.756
        assert!(out[0] > 2.0 && out[0] < 3.0);
    }

    #[test]
    fn decode_step_smoke_shapes() {
        let dims = Qwen35AttnDims {
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            n_rot: 2,
            eps: 1e-6,
        };
        let qg = vec![0.1f32; dims.qg_dim()]; // 2*2*4 = 16
        let k = vec![0.2f32; dims.kv_dim()]; // 1*4 = 4
        let v = vec![0.3f32; dims.kv_dim()];
        let q_norm_w = vec![1.0f32; dims.head_dim];
        let k_norm_w = vec![1.0f32; dims.head_dim];
        let k_cache = vec![0.4f32; dims.kv_dim()]; // cache_len=1
        let v_cache = vec![0.5f32; dims.kv_dim()];

        let out = qwen35_attn_decode_step(
            &dims, &qg, &k, &v, &q_norm_w, &k_norm_w, &k_cache, &v_cache, 1, 0, 10000.0,
        );
        assert_eq!(out.len(), dims.q_dim()); // 2*4 = 8
        assert!(out.iter().all(|x| x.is_finite()));
    }
}
