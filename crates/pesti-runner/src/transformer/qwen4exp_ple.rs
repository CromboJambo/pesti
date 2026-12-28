//! PLE — per-layer n-gram embeddings for Qwen4-exp (stage 4d).
//!
//! `ple.layers = [1]`: layer 1 (a GDN/recurrent layer — master throws if a
//! PLE layer is not linear attention, qwen4exp.cpp:200-204) injects hashed
//! n-gram embeddings into the hc trunk *before* the sublayer mix (call site
//! :589, `res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il)`).
//!
//! Three stages, all extracted from master with citations:
//!
//! # 1. Host-side n-gram hash ([`PleHasher`])
//!
//! qwen4exp.cpp:1700-1770 (`llm_graph_input_qwen4exp_ple::set_input`) + the
//! formula comment at :1660-1665. Per token, build the context window
//! `ctx[0..n_gram]` (token itself + predecessors, oldest-last in master's
//! `prev[]`; missing predecessors read as NULL → EOS-cut), then for each
//! n-gram size `n ∈ 2..=n_gram`:
//!
//! ```text
//! mixed = (ctx[0]·m[0]) ^ (ctx[1]·m[1]) ^ ... ^ (ctx[n-1]·m[n-1])   (u64 wrap)
//! row_h = mixed % head_vocab_sizes[h] + head_offsets[h]
//! ```
//!
//! for heads `h ∈ [(n−2)·heads_per_ngram, ...)`. Head mapping resolved:
//! `n_heads = (n_gram−1)·heads_per_ngram` (:144) — heads [0,8) hash the
//! bigram, [8,16) the trigram. **EOS cut**: once a predecessor is missing or
//! equals `ple.eos_token_id`, all deeper context slots become EOS (the token's
//! own EOS does not cut its own context). ggml has no int64/xor, so this runs
//! host-side by design — the graph input is just an I32 row-index tensor.
//!
//! # 2. Row-lazy table gather ([`gather_ple_rows`])
//!
//! `build_inp_ple` (:1819-1841): `get_rows(per_layer_token_embd, rows)` then
//! reshape to `[head_dim·n_heads × T]` — "get_rows lays the head dimension out
//! slowest". The table is IQ4_NL `[128 × 160_003_584]` (verified in the GGUF:
//! 72 B/row, 4 blocks of 32 elements, rows never straddle blocks), so a token
//! needs only its 16 gathered rows dequantized — 2048 f32, trivial per token.
//! This is the tier-T seam: the 81.9 GB eager-f32 table never materializes.
//! No `per_layer_token_embd.scale` tensor exists in this file → no scaling
//! (master's optional `per_layer_tok_embd_s` path stays dormant).
//!
//! # 3. Gated forward ([`ple_forward`])
//!
//! `build_ple` (:1842-1935), all F32:
//!
//! 1. `key = ple_key·emb` `[hc_dim]`, `value = ple_value·emb` `[n_embd]`.
//! 2. Grouped RMSNorm over `n_embd` per hc stream (weights `[n_embd, hc]`,
//!    stream-major slices), applied to key and to the trunk (`query`).
//! 3. Per-stream dot `s = Σ_d key·query`, scaled by `1/√n_embd`.
//! 4. **Signed-sqrt gate**: `gate = sigmoid(sgn(s)·√max(|s|, 1e-6))` —
//!    :1875-1878. s=0 → 0.5; large |s| saturates toward 1/0 by sign.
//! 5. `gated[d,c] = value[d]·gate[c]` (value broadcast across streams).
//! 6. `normalized = grouped_rmsnorm(gated, ple_norm_conv)`.
//! 7. **Dilated depthwise causal conv** (:1893-1896 formula comment):
//!    `out[c,t] = Σ_k w[k,c]·x[c, t−(K−1−k)·dil]` with `K=4`,
//!    `dil = n_gram_size = 3`, history `hist = (K−1)·dil = 9` tokens from the
//!    recurrent-cache row (`build_conv_state_at`). File layout `[4×8192] F16`,
//!    kernel-fastest: `w[k + K·c]`. History is right-aligned with zero prefix
//!    at sequence start (the stored row is the tail of `state ⊕ x`).
//! 8. `conv_out = silu(conv(normalized))`; injection
//!    `res_hc += gated + conv_out` (:1932, master's add order mirrored).
//!
//! # Deviations / gaps (documented)
//!
//! - Text-only decode v1: image/embd-batch positions substitute
//!   `ple.image_token_id` in master (`tok_of`, :1717-1720); multimodal is a
//!   later concern. The hasher takes real token ids.
//! - Prefill must seed the conv ring and hasher window; sequential single-token
//!   steps reproduce master's state machine exactly for decode.
//! - Reduction orders (sum_rows, conv taps) follow pesti's anchored convention:
//!   sequential ascending. RMS association mirrors master's two-op order
//!   `(x·scale)·w` (rms_norm then mul), which differs in the last ulp from
//!   `rmsnorm_per_head`'s fused `v·(scale·w)` — deliberate, cited per site.

use std::collections::VecDeque;

use crate::error::{Result, RunnerError};
use crate::iq_dequant::dequantize_iq4_nl;
use crate::transformer::qwen4exp_moe::{dequant_by_dtype, gemv_colmajor};
use crate::transformer::qwen4exp_native::Qwen4ExpConfig;
use crate::transformer::qwen35_gdn::sigmoid;

/// LLAMA_MAX_PLE_NGRAM / LLAMA_MAX_PLE_HEADS (llama.cpp defines).
const MAX_PLE_NGRAM: usize = 8;
const MAX_PLE_HEADS: usize = 64;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// PLE hyperparameters + per-head row ranges. Mirrors master's validation
/// (qwen4exp.cpp:141-186): n-gram range, head count, array lengths, int32 row
/// index fit, and non-overlapping head ranges.
#[derive(Debug, Clone)]
pub struct PleConfig {
    pub n_gram: usize,
    pub heads_per_ngram: usize,
    /// `(n_gram − 1) · heads_per_ngram` (= 16 for this model).
    pub n_heads: usize,
    pub conv_kernel: usize,
    pub eos_token_id: i64,
    /// 0 = absent in the file (master substitutes EOS for image positions).
    pub image_token_id: i64,
    /// `[n_gram]` u64 multipliers, used as wrapping-multiply terms.
    pub layer_multipliers: Vec<u64>,
    /// `[n_heads]` row-range starts.
    pub head_offsets: Vec<i64>,
    /// `[n_heads]` row-range sizes (per-head vocab).
    pub head_vocab_sizes: Vec<i64>,
}

impl PleConfig {
    pub fn new(
        n_gram: usize,
        heads_per_ngram: usize,
        conv_kernel: usize,
        eos_token_id: i64,
        image_token_id: i64,
        layer_multipliers: Vec<u64>,
        head_offsets: Vec<i64>,
        head_vocab_sizes: Vec<i64>,
    ) -> Result<Self> {
        if !(2..=MAX_PLE_NGRAM).contains(&n_gram) {
            return Err(RunnerError::ModelLoad(format!(
                "ple: n-gram size {n_gram} out of range 2..={MAX_PLE_NGRAM}"
            )));
        }
        if heads_per_ngram == 0 {
            return Err(RunnerError::ModelLoad(
                "ple: heads_per_ngram is zero".into(),
            ));
        }
        let n_heads = (n_gram - 1) * heads_per_ngram;
        if n_heads == 0 || n_heads > MAX_PLE_HEADS {
            return Err(RunnerError::ModelLoad(format!(
                "ple: head count {n_heads} out of range 1..={MAX_PLE_HEADS}"
            )));
        }
        if conv_kernel == 0 {
            return Err(RunnerError::ModelLoad("ple: conv_kernel is zero".into()));
        }
        if layer_multipliers.len() != n_gram {
            return Err(RunnerError::ModelLoad(format!(
                "ple: layer_multipliers len {} != n_gram {n_gram}",
                layer_multipliers.len()
            )));
        }
        if head_offsets.len() != n_heads || head_vocab_sizes.len() != n_heads {
            return Err(RunnerError::ModelLoad(format!(
                "ple: head range arrays len {}/{}/ != n_heads {n_heads}",
                head_offsets.len(),
                head_vocab_sizes.len()
            )));
        }
        for h in 0..n_heads {
            let (off, vocab) = (head_offsets[h], head_vocab_sizes[h]);
            if vocab == 0 || off < 0 || vocab < 0 {
                return Err(RunnerError::ModelLoad(format!(
                    "ple: head {h} range invalid (offset {off}, vocab {vocab})"
                )));
            }
            // master narrows row indices to int32 for the gather (:163-168)
            if off > i32::MAX as i64 || vocab > i32::MAX as i64 || off + vocab > i32::MAX as i64 {
                return Err(RunnerError::ModelLoad(format!(
                    "ple: head {h} range [{off}, {}) does not fit the int32 row index",
                    off + vocab
                )));
            }
        }
        // each head owns its own rows; overlap means corrupt metadata (:172-185)
        for a in 0..n_heads {
            for b in (a + 1)..n_heads {
                if head_offsets[a] < head_offsets[b] + head_vocab_sizes[b]
                    && head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]
                {
                    return Err(RunnerError::ModelLoad(format!(
                        "ple: heads {a} and {b} have overlapping row ranges"
                    )));
                }
            }
        }
        Ok(Self {
            n_gram,
            heads_per_ngram,
            n_heads,
            conv_kernel,
            eos_token_id,
            image_token_id,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
        })
    }

    /// Derive from the stage-2 config (u64 → i64 narrowing with checks).
    pub fn from_qwen4exp_config(cfg: &Qwen4ExpConfig) -> Result<Self> {
        let narrow = |v: &u64, what: &str| -> Result<i64> {
            i64::try_from(*v)
                .map_err(|_| RunnerError::ModelLoad(format!("ple: {what} {v} does not fit i64")))
        };
        let multipliers = cfg
            .ple_layer_multipliers
            .iter()
            .map(|&m| m)
            .collect::<Vec<u64>>();
        let offsets = cfg
            .ple_head_offsets
            .iter()
            .enumerate()
            .map(|(i, v)| narrow(v, &format!("head_offsets[{i}]")))
            .collect::<Result<Vec<i64>>>()?;
        let vocab = cfg
            .ple_head_vocab_sizes
            .iter()
            .enumerate()
            .map(|(i, v)| narrow(v, &format!("head_vocab_sizes[{i}]")))
            .collect::<Result<Vec<i64>>>()?;
        Self::new(
            cfg.ple_ngram_size,
            cfg.ple_heads_per_ngram,
            cfg.ple_conv_kernel,
            cfg.ple_eos_token_id as i64,
            cfg.ple_image_token_id as i64,
            multipliers,
            offsets,
            vocab,
        )
    }

    /// Conv history length: `(K−1) · dilation`, dilation = n_gram_size
    /// (qwen4exp.cpp:1897 `dil = hparams.ple_ngram_size`).
    pub fn hist_len(&self) -> usize {
        (self.conv_kernel - 1) * self.n_gram
    }
}

// ---------------------------------------------------------------------------
// Hasher (host-side window state machine)
// ---------------------------------------------------------------------------

/// Rolling n-gram hash state for sequential decode. Feed one token id at a
/// time; get back the `n_heads` table row indices (head-major, matching
/// master's `idx[i * n_heads + h]` layout).
pub struct PleHasher {
    cfg: PleConfig,
    /// Predecessor tokens, oldest first, at most `n_gram − 1` entries.
    window: VecDeque<i64>,
}

impl PleHasher {
    pub fn new(cfg: PleConfig) -> Self {
        Self {
            cfg,
            window: VecDeque::new(),
        }
    }

    /// Row indices for `tok` at the current sequence position; advances the
    /// window. Missing predecessors (sequence start) read as NULL → EOS-cut,
    /// exactly master's `prev[]` semantics.
    pub fn rows_for_token(&mut self, tok: i64) -> Vec<i32> {
        let cfg = &self.cfg;
        // Context window: ctx[0] = the token itself (its own EOS does not cut
        // its own context, :1735-1737), ctx[s] = predecessor s positions back.
        let mut ctx: Vec<i64> = Vec::with_capacity(cfg.n_gram);
        ctx.push(tok);
        let mut cut = false;
        for s in 1..cfg.n_gram {
            // prev is oldest-first: predecessor s=1 is the most recent entry.
            let t = if cut {
                -1
            } else {
                match self.window.len().checked_sub(s) {
                    Some(i) => self.window[i],
                    None => -1, // LLAMA_TOKEN_NULL stand-in
                }
            };
            cut |= t < 0 || t == cfg.eos_token_id;
            ctx.push(if cut { cfg.eos_token_id } else { t });
        }

        let mut rows = vec![0i32; cfg.n_heads];
        for n in 2..=cfg.n_gram {
            // u64 wrapping multiply + XOR — C's uint64 semantics (:1750-1753).
            let mut mixed = (ctx[0] as u64).wrapping_mul(cfg.layer_multipliers[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(cfg.layer_multipliers[j]);
            }
            let base = (n - 2) * cfg.heads_per_ngram;
            for g in 0..cfg.heads_per_ngram {
                let h = base + g;
                rows[h] =
                    (mixed % cfg.head_vocab_sizes[h] as u64 + cfg.head_offsets[h] as u64) as i32;
            }
        }

        // The KV cells store the real token id for the next step's window.
        self.window.push_back(tok);
        let n_prev = cfg.n_gram - 1;
        while self.window.len() > n_prev {
            self.window.pop_front();
        }
        rows
    }
}

// ---------------------------------------------------------------------------
// Table gather (tier-T seam)
// ---------------------------------------------------------------------------

/// Gather IQ4_NL PLE table rows: `rows[j]` → output block `j`, head-major
/// stacking identical to master's `get_rows` + reshape (:1832-1838). Only the
/// gathered rows are dequantized — the 81.9 GB eager-f32 table never exists.
///
/// `head_dim` is the table row width (128 here; must be a multiple of the
/// IQ4_NL block size 32 so rows never straddle blocks). Row stride is
/// `head_dim/32 · 18` bytes.
pub fn gather_ple_rows(table_raw: &[u8], rows: &[i32], head_dim: usize) -> Result<Vec<f32>> {
    if head_dim == 0 || head_dim % 32 != 0 {
        return Err(RunnerError::ModelLoad(format!(
            "ple: head_dim {head_dim} not a multiple of the IQ4_NL block size 32"
        )));
    }
    let row_bytes = (head_dim / 32) * 18;
    let mut buf = Vec::with_capacity(rows.len() * row_bytes);
    for &r in rows {
        if r < 0 {
            return Err(RunnerError::ModelLoad(format!(
                "ple: negative table row index {r}"
            )));
        }
        let off = r as usize;
        let end = off
            .checked_mul(row_bytes)
            .and_then(|b| b.checked_add(row_bytes))
            .ok_or_else(|| RunnerError::ModelLoad("ple: row offset overflow".into()))?;
        if end > table_raw.len() {
            return Err(RunnerError::ModelLoad(format!(
                "ple: table row {r} out of bounds (need {end} bytes, have {})",
                table_raw.len()
            )));
        }
        buf.extend_from_slice(&table_raw[off * row_bytes..end]);
    }
    dequantize_iq4_nl(&buf)
}

// ---------------------------------------------------------------------------
// Weights (tier-D: dequantized f32)
// ---------------------------------------------------------------------------

/// Raw tensor bundle for [`PleLayerWeights::from_raw`], as they appear in the
/// GGUF (verified inventory, part 1 + table in part 2):
/// `blk.{il}.ple_key.weight [n_embd×hc_dim] BF16`, `ple_value.weight
/// [n_embd×n_embd] BF16`, `ple_norm_{key,query,conv}.weight [hc_dim] F32`,
/// `ple_conv1d.weight [kern×hc_dim] F16`.
#[derive(Clone)]
pub struct PleRawTensors<'a> {
    pub key: (&'a [u8], u32),
    pub value: (&'a [u8], u32),
    pub norm_key: (&'a [u8], u32),
    pub norm_query: (&'a [u8], u32),
    pub norm_conv: (&'a [u8], u32),
    pub conv1d: (&'a [u8], u32),
}

/// Dequantized f32 weights for one PLE layer. Projections keep ggml's colmajor
/// layout (`w[o * in_dim + i]`), consumed by [`gemv_colmajor`].
#[derive(Debug, Clone)]
pub struct PleLayerWeights {
    pub n_embd: usize,
    pub hc: usize,
    /// `[n_embd × hc_dim]`.
    pub key_w: Vec<f32>,
    /// `[n_embd × n_embd]`.
    pub value_w: Vec<f32>,
    /// `[hc_dim]`, stream-major slices `w[c·n_embd..(c+1)·n_embd]`.
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// `[kern × hc_dim]`, kernel-fastest: tap k of channel c at `k + kern·c`
    /// (file dims `[4×8192]`, ne[0]=kern fastest).
    pub conv_w: Vec<f32>,
}

impl PleLayerWeights {
    pub fn from_raw(
        n_embd: usize,
        hc: usize,
        conv_kernel: usize,
        t: &PleRawTensors,
    ) -> Result<Self> {
        let hc_dim = n_embd * hc;
        let deq = |what: &str, (raw, dtype): (&[u8], u32), n: usize| -> Result<Vec<f32>> {
            dequant_by_dtype(dtype, raw, n)
                .map_err(|e| RunnerError::ModelLoad(format!("qwen4exp_ple {what}: {e}")))
        };
        Ok(Self {
            n_embd,
            hc,
            key_w: deq("ple_key", t.key, n_embd * hc_dim)?,
            value_w: deq("ple_value", t.value, n_embd * n_embd)?,
            norm_key: deq("ple_norm_key", t.norm_key, hc_dim)?,
            norm_query: deq("ple_norm_query", t.norm_query, hc_dim)?,
            norm_conv: deq("ple_norm_conv", t.norm_conv, hc_dim)?,
            conv_w: deq("ple_conv1d", t.conv1d, conv_kernel * hc_dim)?,
        })
    }
}

// ---------------------------------------------------------------------------
// State (conv history ring)
// ---------------------------------------------------------------------------

/// Per-layer decode state: the dilated-conv history ring. Holds the last
/// `hist_len` `normalized` vectors (`[hc_dim]` each), oldest first. The master
/// stores the tail of `state ⊕ x` back into a fixed-width recurrent row, so
/// the history is **right-aligned**: at sequence start the missing prefix
/// reads as zeros ([`PleState::hist_at`] mirrors this).
#[derive(Debug)]
pub struct PleState {
    pub hist_len: usize,
    pub conv_hist: VecDeque<Vec<f32>>,
}

impl PleState {
    pub fn new(hist_len: usize) -> Self {
        Self {
            hist_len,
            conv_hist: VecDeque::new(),
        }
    }

    fn push(&mut self, normalized: &[f32]) {
        self.conv_hist.push_back(normalized.to_vec());
        while self.conv_hist.len() > self.hist_len {
            self.conv_hist.pop_front();
        }
    }
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

/// Grouped RMSNorm over `n_embd` per hc stream; weight `[n_embd, hc]` with
/// stream-major slices. Master op order mirrored: rms_norm then mul →
/// `(v · scale) · w` left-associative (:1858-1862 `ggml_mul(ggml_rms_norm(..), w)`).
pub(crate) fn grouped_rmsnorm(x: &mut [f32], w: &[f32], n_embd: usize, hc: usize, eps: f32) {
    assert_eq!(x.len(), n_embd * hc);
    assert_eq!(w.len(), n_embd * hc);
    for c in 0..hc {
        let seg = &mut x[c * n_embd..(c + 1) * n_embd];
        let ws = &w[c * n_embd..(c + 1) * n_embd];
        let mean_sq = seg.iter().map(|v| v * v).sum::<f32>() / n_embd as f32;
        let scale = 1.0 / (mean_sq + eps).sqrt();
        for (i, v) in seg.iter_mut().enumerate() {
            *v = *v * scale * ws[i];
        }
    }
}

/// ggml-exact silu: `x / (1 + exp(−x))` — the scalar tail and every SIMD path
/// of `ggml_vec_silu_f32` agree on this form (ggml-cpu/vec.h:1097-1099).
/// Note: `qwen35_gdn::silu` uses `x·sigmoid(x)`, which differs by ~1 ulp;
/// alignment is deferred to the 4e-iii trace comparison.
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// One PLE injection step for a single decode token.
///
/// - `emb`: gathered table rows for this token, `[n_heads · head_dim]`
///   (= `n_embd` in production; head-major stacking from [`gather_ple_rows`]).
/// - `hidden`: the hc trunk streams `[hc_dim]`, F32 (master casts to F32 —
///   "PLE runs in F32", :1849).
/// - Returns the updated trunk `hidden + gated + conv_out` `[hc_dim]`.
pub fn ple_forward(
    cfg: &PleConfig,
    w: &PleLayerWeights,
    state: &mut PleState,
    emb: &[f32],
    hidden: &[f32],
    eps: f32,
) -> Result<Vec<f32>> {
    let ne = w.n_embd;
    let hc = w.hc;
    let hc_dim = ne * hc;
    if emb.len() != ne {
        return Err(RunnerError::ModelLoad(format!(
            "ple: emb length {} != n_embd {ne}",
            emb.len()
        )));
    }
    if hidden.len() != hc_dim {
        return Err(RunnerError::ModelLoad(format!(
            "ple: hidden length {} != hc_dim {hc_dim}",
            hidden.len()
        )));
    }

    // 1. Projections (colmajor GEMV).
    let key = gemv_colmajor(&w.key_w, emb, ne, hc_dim);
    let value = gemv_colmajor(&w.value_w, emb, ne, ne);

    // 2. Grouped norms: key and trunk query.
    let mut key_g = key.clone();
    grouped_rmsnorm(&mut key_g, &w.norm_key, ne, hc, eps);
    let mut query_g = hidden.to_vec();
    grouped_rmsnorm(&mut query_g, &w.norm_query, ne, hc, eps);

    // 3. Per-stream dot, then scale (master: sum_rows then ggml_scale).
    let inv_sqrt_ne = 1.0 / (ne as f32).sqrt();
    let s: Vec<f32> = (0..hc)
        .map(|c| {
            let dot: f32 = key_g[c * ne..(c + 1) * ne]
                .iter()
                .zip(&query_g[c * ne..(c + 1) * ne])
                .map(|(a, b)| a * b)
                .sum();
            dot * inv_sqrt_ne
        })
        .collect();

    // 4. Signed-sqrt gate: sigmoid(sgn(s) · sqrt(max(|s|, 1e-6))).
    let gate: Vec<f32> = s
        .iter()
        .map(|&v| {
            let mag = v.abs().max(1e-6).sqrt();
            let sgn = if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            };
            sigmoid(sgn * mag)
        })
        .collect();

    // 5. Gated value broadcast across streams: gated[c·ne + d] = value[d]·gate[c].
    let mut gated = Vec::with_capacity(hc_dim);
    for c in 0..hc {
        for d in 0..ne {
            gated.push(value[d] * gate[c]);
        }
    }

    // 6. Conv-input norm.
    let mut normalized = gated.clone();
    grouped_rmsnorm(&mut normalized, &w.norm_conv, ne, hc, eps);

    // 7. Dilated depthwise causal conv over [history | today].
    //    out[c] = Σ_k w[k,c] · xpad[c, hist − (K−1−k)·dil], k ascending.
    let kern = cfg.conv_kernel;
    let dil = cfg.n_gram;
    let hist = state.hist_len;
    debug_assert_eq!(hist, cfg.hist_len());
    let mut conv_out = vec![0.0f32; hc_dim];
    for c in 0..hc_dim {
        let mut acc = 0.0f32;
        for k in 0..kern {
            let pidx = hist - (kern - 1 - k) * dil;
            let val = if pidx == hist {
                normalized[c]
            } else {
                // Right-aligned ring: zero prefix at sequence start.
                let off = hist.saturating_sub(state.conv_hist.len());
                if pidx < off {
                    0.0
                } else {
                    state.conv_hist[pidx - off][c]
                }
            };
            acc += w.conv_w[k + kern * c] * val;
        }
        conv_out[c] = silu(acc);
    }

    // 8. Roll the history (conv already consumed it).
    state.push(&normalized);

    // 9. Injection: hidden + (gated + conv_out) — master's add order (:1932).
    Ok((0..hc_dim)
        .map(|i| hidden[i] + (gated[i] + conv_out[i]))
        .collect())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Hasher anchor config: n_gram=3, heads_per_ngram=2 → 4 heads.
    /// m=[3,5,7], eos=1, vocab=[7,11,13,17], offsets=[0,100,200,300].
    fn hash_cfg() -> PleConfig {
        PleConfig::new(
            3,
            2,
            4,
            1, // eos
            0, // no image token
            vec![3, 5, 7],
            vec![0, 100, 200, 300],
            vec![7, 11, 13, 17],
        )
        .unwrap()
    }

    // -- hand-computed hash anchors ------------------------------------------

    #[test]
    fn hasher_rows_anchor() {
        let mut h = PleHasher::new(hash_cfg());

        // t0=2 at sequence start: no predecessors → EOS-cut → ctx=[2,1,1].
        // n=2: mixed = 2·3 ^ 1·5 = 6 ^ 5 = 3   (0b110 ^ 0b101 = 0b011)
        //      heads 0,1: 3%7+0=3, 3%11+100=103
        // n=3: mixed = 6 ^ 5 ^ 1·7 = 3 ^ 7 = 4 (0b011 ^ 0b111 = 0b100)
        //      heads 2,3: 4%13+200=204, 4%17+300=304
        assert_eq!(h.rows_for_token(2), vec![3, 103, 204, 304]);

        // t1=4, window=[2]: ctx=[4,2,1] (s=2 missing → cut).
        // n=2: 4·3 ^ 2·5 = 12 ^ 10 = 6  → heads 0,1: 6%7=6, 6%11+100=106
        // n=3: 12 ^ 10 ^ 7 = 6 ^ 7 = 1  → heads 2,3: 1%13+200=201, 1%17+300=301
        assert_eq!(h.rows_for_token(4), vec![6, 106, 201, 301]);

        // t2=6, window=[2,4]: ctx=[6,4,2] (full context).
        // n=2: 18 ^ 20 = 6   → [6, 106]
        // n=3: 18 ^ 20 ^ 14 = 6 ^ 14 = 8 → 8%13+200=208, 8%17+300=308
        assert_eq!(h.rows_for_token(6), vec![6, 106, 208, 308]);

        // Fresh sequence, full context [5,6,7] at t=7: ctx=[7,6,5].
        let mut h2 = PleHasher::new(hash_cfg());
        h2.rows_for_token(5);
        h2.rows_for_token(6);
        // n=2: 7·3 ^ 6·5 = 21 ^ 30 = 11 (0b010101 ^ 0b011110 = 0b001011)
        //      heads 0,1: 11%7+0=4, 11%11+100=100
        // n=3: 11 ^ 5·7=35 → 11 ^ 35 = 40 (0b001011 ^ 0b100011 = 0b101000)
        //      heads 2,3: 40%13+200=201, 40%17+300=306
        assert_eq!(h2.rows_for_token(7), vec![4, 100, 201, 306]);
    }

    #[test]
    fn hasher_eos_cut() {
        let mut h = PleHasher::new(hash_cfg());
        h.rows_for_token(2);
        h.rows_for_token(1); // EOS enters the window
        // At t=4 with window=[2,1]: s=1 → most recent pred = 1 == eos → cut;
        // s=2 → NULL under cut → ctx=[4,1,1]. The cut makes the *context*
        // equivalent to a sequence start, but the token itself differs from
        // the anchor's t0 case: n=2: 4·3 ^ 1·5 = 12 ^ 5 = 9 (0b1100^0b0101)
        // → heads 0,1: 9%7+0=2, 9%11+100=109; n=3: 12 ^ 5 ^ 7 = 9 ^ 7 = 14
        // (0b1001^0b0111) → heads 2,3: 14%13+200=201, 14%17+300=314.
        assert_eq!(h.rows_for_token(4), vec![2, 109, 201, 314]);

        // The token's own EOS does not cut its own context (:1735-1737):
        // a fresh hasher fed [5,6] then EOS hashes ctx=[1,6,5] — full window,
        // no cut, because predecessors 6 and 5 are neither EOS nor missing.
        let mut h2 = PleHasher::new(hash_cfg());
        h2.rows_for_token(5);
        h2.rows_for_token(6);
        // n=2: 1·3 ^ 6·5 = 3 ^ 30 = 29 (0b00011 ^ 0b11110 = 0b11101)
        //      heads 0,1: 29%7+0=1, 29%11+100=107
        // n=3: 29 ^ 5·7=35 → 29 ^ 35 = 62? 0b011101 ^ 0b100011 = 0b111110 = 62
        //      heads 2,3: 62%13+200=62-52=10 → 210, 62%17+300=62-51=11 → 311
        assert_eq!(h2.rows_for_token(1), vec![1, 107, 210, 311]);
    }

    // -- config validation -----------------------------------------------------

    #[test]
    fn config_validation_rejects_bad_ranges() {
        // overlapping head ranges (heads 0,1: [0,10) vs [5,15))
        assert!(
            PleConfig::new(3, 2, 4, 1, 0, vec![1; 3], vec![0, 5, 100, 200], vec![10; 4]).is_err()
        );
        // zero vocab
        assert!(
            PleConfig::new(
                3,
                2,
                4,
                1,
                0,
                vec![1; 3],
                vec![0, 100, 200, 300],
                vec![7, 0, 13, 17]
            )
            .is_err()
        );
        // n_gram out of range
        assert!(PleConfig::new(1, 2, 4, 1, 0, vec![1; 1], vec![0, 100], vec![7, 11]).is_err());
        // wrong multiplier length
        assert!(PleConfig::new(3, 2, 4, 1, 0, vec![1, 2], vec![0, 100], vec![7, 11]).is_err());
        // int32 row-index overflow (head 0: off + vocab > i32::MAX)
        assert!(
            PleConfig::new(
                3,
                2,
                4,
                1,
                0,
                vec![1; 3],
                vec![i32::MAX as i64 - 1, 0, 100, 200],
                vec![10, 10, 10, 10]
            )
            .is_err()
        );
    }

    // -- gather equivalence ----------------------------------------------------

    #[test]
    fn gather_ple_rows_matches_whole_table_dequant() {
        // Random IQ4_NL bytes: 8 rows × 128 elems = 8 × 72 B. Both sides run
        // the same anchored kernel on identical block bytes, so bit-equality
        // holds even for NaN payloads (to_bits comparison).
        let mut seed = 0xABCD_1234u32;
        let mut raw = Vec::with_capacity(8 * 72);
        for _ in 0..(8 * 72) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            raw.push((seed >> 24) as u8);
        }
        let whole = dequantize_iq4_nl(&raw).unwrap();
        assert_eq!(whole.len(), 8 * 128);

        let rows = [0i32, 7, 3, 7]; // duplicates + order preserved
        let got = gather_ple_rows(&raw, &rows, 128).unwrap();
        assert_eq!(got.len(), rows.len() * 128);
        for (j, &r) in rows.iter().enumerate() {
            for d in 0..128 {
                assert_eq!(
                    got[j * 128 + d].to_bits(),
                    whole[(r as usize) * 128 + d].to_bits(),
                    "row {j} (table {r}) elem {d}"
                );
            }
        }

        // Out-of-bounds and negative rows are errors, not panics.
        assert!(gather_ple_rows(&raw, &[8], 128).is_err());
        assert!(gather_ple_rows(&raw, &[-1], 128).is_err());
        assert!(gather_ple_rows(&raw, &[0], 100).is_err()); // not block-aligned
    }

    // -- full forward, two tokens, bit-exact vs independent reference ----------

    /// Independent reference for the PLE forward (grouped norm, gate, conv ring
    /// with explicit right-alignment, injection order). Anchored primitives
    /// (gemv_colmajor, sigmoid) are reused.
    #[allow(clippy::too_many_arguments)]
    fn ref_forward(
        w: &PleLayerWeights,
        cfg: &PleConfig,
        ring: &mut Vec<Vec<f32>>,
        emb: &[f32],
        hidden: &[f32],
        eps: f32,
    ) -> Vec<f32> {
        let ne = w.n_embd;
        let hc = w.hc;
        let hc_dim = ne * hc;
        let kern = cfg.conv_kernel;
        let dil = cfg.n_gram;
        let hist = cfg.hist_len();

        let key = gemv_colmajor(&w.key_w, emb, ne, hc_dim);
        let value = gemv_colmajor(&w.value_w, emb, ne, ne);

        let gnorm = |x: &[f32], nw: &[f32]| -> Vec<f32> {
            let mut out = x.to_vec();
            for c in 0..hc {
                let mean_sq: f32 =
                    out[c * ne..(c + 1) * ne].iter().map(|v| v * v).sum::<f32>() / ne as f32;
                let scale = 1.0 / (mean_sq + eps).sqrt();
                for i in 0..ne {
                    out[c * ne + i] = out[c * ne + i] * scale * nw[c * ne + i];
                }
            }
            out
        };

        let key_g = gnorm(&key, &w.norm_key);
        let query_g = gnorm(hidden, &w.norm_query);

        let inv = 1.0 / (ne as f32).sqrt();
        let mut gate = vec![0.0f32; hc];
        for c in 0..hc {
            let dot: f32 = key_g[c * ne..(c + 1) * ne]
                .iter()
                .zip(&query_g[c * ne..(c + 1) * ne])
                .map(|(a, b)| a * b)
                .sum();
            let s = dot * inv;
            let mag = if s.abs() < 1e-6 {
                1e-6f32.sqrt()
            } else {
                s.abs().sqrt()
            };
            let sgn = if s > 0.0 {
                1.0
            } else if s < 0.0 {
                -1.0
            } else {
                0.0
            };
            gate[c] = sigmoid(sgn * mag);
        }

        let mut gated = Vec::with_capacity(hc_dim);
        for c in 0..hc {
            for d in 0..ne {
                gated.push(value[d] * gate[c]);
            }
        }
        let normalized = gnorm(&gated, &w.norm_conv);

        // Explicit padded construction: [zero prefix | ring | today].
        let mut padded = vec![vec![0.0f32; hc_dim]; hist + 1];
        let off = hist.saturating_sub(ring.len());
        for (j, slot) in ring.iter().enumerate() {
            padded[off + j] = slot.clone();
        }
        padded[hist] = normalized.clone();

        let mut conv_out = vec![0.0f32; hc_dim];
        for c in 0..hc_dim {
            let mut acc = 0.0f32;
            for k in 0..kern {
                let pidx = hist - (kern - 1 - k) * dil;
                acc += w.conv_w[k + kern * c] * padded[pidx][c];
            }
            conv_out[c] = acc / (1.0 + (-acc).exp()); // ggml-exact silu (vec.h:1097)
        }

        ring.push(normalized);
        while ring.len() > hist {
            ring.remove(0);
        }

        (0..hc_dim)
            .map(|i| hidden[i] + (gated[i] + conv_out[i]))
            .collect()
    }

    #[test]
    fn ple_forward_two_tokens_bit_exact() {
        // Tiny geometry: n_embd=4, hc=2, kern=3, n_gram=3 → dil=3, hist=6.
        let cfg =
            PleConfig::new(3, 1, 3, 0, 0, vec![1, 2, 3], vec![0, 1000], vec![500, 500]).unwrap();
        assert_eq!(cfg.hist_len(), 6);
        let ne = 4;
        let hc = 2;
        let hc_dim = ne * hc;

        let mut seed = 0x5EED_u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32) / 8388608.0 - 1.0
        };
        let mut mk = |n: usize| -> Vec<f32> { (0..n).map(|_| rnd()).collect() };
        let w = PleLayerWeights {
            n_embd: ne,
            hc,
            key_w: mk(ne * hc_dim),
            value_w: mk(ne * ne),
            norm_key: mk(hc_dim),
            norm_query: mk(hc_dim),
            norm_conv: mk(hc_dim),
            conv_w: mk(3 * hc_dim),
        };

        let mut state = PleState::new(cfg.hist_len());
        let mut ring: Vec<Vec<f32>> = Vec::new();

        for pos in 0..2 {
            let emb: Vec<f32> = (0..ne)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 8) as f32) / 8388608.0 - 1.0
                })
                .collect();
            let hidden: Vec<f32> = (0..hc_dim)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 8) as f32) / 8388608.0 - 1.0
                })
                .collect();

            let got = ple_forward(&cfg, &w, &mut state, &emb, &hidden, 1e-6).unwrap();
            let want = ref_forward(&w, &cfg, &mut ring, &emb, &hidden, 1e-6);
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                "token {pos} diverged"
            );
        }

        // Ring holds both tokens (right-alignment exercised: len 2 < hist 6,
        // so token-1 conv taps read the zero prefix — the reference's explicit
        // padded construction covers the same path).
        assert_eq!(state.conv_hist.len(), 2);
        assert_eq!(ring.len(), 2);
    }

    #[test]
    fn ple_forward_shape_errors() {
        let cfg =
            PleConfig::new(3, 1, 3, 0, 0, vec![1, 2, 3], vec![0, 1000], vec![500, 500]).unwrap();
        let w = PleLayerWeights {
            n_embd: 4,
            hc: 2,
            key_w: vec![0.0; 32],
            value_w: vec![0.0; 16],
            norm_key: vec![1.0; 8],
            norm_query: vec![1.0; 8],
            norm_conv: vec![1.0; 8],
            conv_w: vec![0.0; 24],
        };
        let mut state = PleState::new(6);
        assert!(ple_forward(&cfg, &w, &mut state, &[0.0; 3], &[0.0; 8], 1e-6).is_err());
        assert!(ple_forward(&cfg, &w, &mut state, &[0.0; 4], &[0.0; 7], 1e-6).is_err());
    }

    // -- from_raw geometry (BF16 / F32 / F16) ----------------------------------

    #[test]
    fn from_raw_geometry_and_errors() {
        let ne = 4;
        let hc = 2;
        let kern = 3;
        let hc_dim = ne * hc;
        let bf16 = 30u32;
        let f32t = 0u32;
        let f16t = 1u32;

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
        let mk_f16 = |vals: &[f32]| -> Vec<u8> {
            use half::f16;
            let mut v = Vec::with_capacity(vals.len() * 2);
            for &x in vals {
                v.extend_from_slice(&f16::from_f32(x).to_bits().to_le_bytes());
            }
            v
        };

        // Exactly-representable values so round-trips are exact.
        let key_vals: Vec<f32> = (0..ne * hc_dim)
            .map(|i| [1.0f32, -2.5, 0.75, 2.0][i % 4])
            .collect();
        let value_vals: Vec<f32> = (0..ne * ne).map(|i| [0.5f32, -1.25][i % 2]).collect();
        let norm_vals: Vec<f32> = (0..hc_dim).map(|i| 1.0 + i as f32 * 0.25).collect();
        let conv_vals: Vec<f32> = (0..kern * hc_dim).map(|i| [0.25f32, -0.5][i % 2]).collect();

        let key_raw = mk_bf16(&key_vals);
        let value_raw = mk_bf16(&value_vals);
        let norm_raw = mk_f32(&norm_vals);
        let conv_raw = mk_f16(&conv_vals);

        let t = PleRawTensors {
            key: (&key_raw, bf16),
            value: (&value_raw, bf16),
            norm_key: (&norm_raw, f32t),
            norm_query: (&norm_raw, f32t),
            norm_conv: (&norm_raw, f32t),
            conv1d: (&conv_raw, f16t),
        };

        let w = PleLayerWeights::from_raw(ne, hc, kern, &t).unwrap();
        assert_eq!(w.key_w.len(), ne * hc_dim);
        assert_eq!(w.conv_w.len(), kern * hc_dim);
        assert_eq!(w.key_w[0].to_bits(), 1.0f32.to_bits());
        assert_eq!(w.key_w[1].to_bits(), (-2.5f32).to_bits());
        assert_eq!(w.value_w[1].to_bits(), (-1.25f32).to_bits());
        assert_eq!(w.norm_key, norm_vals);
        assert_eq!(w.conv_w[0].to_bits(), 0.25f32.to_bits());
        assert_eq!(w.conv_w[1].to_bits(), (-0.5f32).to_bits());

        // Truncated raw → error, not panic.
        let bad = PleRawTensors {
            key: (&key_raw[..key_raw.len() - 1], bf16),
            ..t.clone()
        };
        assert!(PleLayerWeights::from_raw(ne, hc, kern, &bad).is_err());
    }
}
