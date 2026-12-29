//! Qwen4-exp MoE FFN native (stage 3).
//!
//! Router → softmax → top-k → renormalized weighted expert sum + sigmoid-gated
//! shared expert. Every semantic choice below is extracted from llama.cpp master
//! (the stage-1 semantic reference); citations are inline.
//!
//! # Recipe (evidence)
//!
//! 1. **Router logits**: `logits[e] = Σ_d x[d] · router[d + e·n_embd]` — the
//!    router tensor is `[n_embd, n_expert]` F32 GGUF column-major (ne[0] fastest;
//!    file fact: `blk.N.ffn_gate_inp.weight dims=(2048, 256) dtype=0`). Master
//!    forces F32 logits (`llama-graph.cpp:2552-2556` region).
//! 2. **Gating = softmax** over all experts (`qwen4exp.cpp:1626`:
//!    `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX`). No router bias
//!    (`gate_inp_b = nullptr`, `qwen4exp.cpp:1627-1628`).
//! 3. **Top-k**: `argsort_top_k(probs, n_expert_used)` → expert ids; selected
//!    weights are the raw softmax probs of those ids (`get_rows`,
//!    `llama-graph.cpp:2642-2643`). Tie-break assumption: lower index wins
//!    (stable descending sort) — exact ties are measure-zero on real router
//!    logits; stage-5 conformance is the arbiter.
//! 4. **Renormalization (norm_w = true**, the `true` arg at `qwen4exp.cpp:1623`**)**:
//!    `weights /= clamp(Σ weights, 6.103515625e-5, ∞)` — qwen4exp does not set
//!    `expert_weights_norm_eps` (default 0.0, `llama-hparams.h:142`) so the
//!    F16-min clamp branch applies (`llama-graph.cpp:2659-2680`). Selected
//!    weights sum to 1 after this.
//! 5. **No weight scaling**: `expert_weights_scale` default 0.0
//!    (`llama-hparams.h:138`, unset by qwen4exp and absent from the file's KV)
//!    → the `w_scale != 0 && != 1` branch is skipped (`llama-graph.cpp:2681-2684`).
//! 6. **Expert FFN = SwiGLU** (`LLM_FFN_SILU`): per selected expert e —
//!    `gate = W_gate[e]ᵀx`, `up = W_up[e]ᵀx`, `act = silu(gate) ⊙ up`,
//!    `out_e = W_down[e]ᵀ act`; separate gate/up tensors (our files ship them
//!    unmerged; merged `ffn_gate_up_exps` path is nullptr here).
//! 7. **Combine**: `moe_out = Σ_s weights[s] · out_{ids[s]}` (per-slot weight,
//!    sum over slots — standard mul_mat_id epilogue).
//! 8. **Shared expert** ("as in the Qwen3Next reference", `qwen4exp.cpp:1630-1652`):
//!    SwiGLU FFN on the per-block 2D tensors (`ffn_gate_shexp/up_shexp [n_embd,
//!    n_ff_shexp]`, `ffn_down_shexp [n_ff_shexp, n_embd]`, Q5_K in UD-Q2_K_XL),
//!    gated by `sigmoid(Σ_d x[d] · gate_inp_shexp[d])` (F32 scalar per token),
//!    then **added**: `cur = moe_out + shared_gate ⊙ shared_ffn`.
//!
//! # Expert slab layout (§6.2, resolved 0c-ii)
//!
//! Fused 3D `[in_dim, out_dim, n_expert]`, experts on the slowest axis: per-expert
//! contiguous slab of `in×out` elements. Block geometry comes from the verified
//! `GgufDtype::block_size()/bytes_per_block()` tables (IQ family + K-quant: 256
//! elements/block; IQ4_NL: 32). Slab byte range for expert e:
//! `[e · blocks_per_slab · block_bytes, …)` with `blocks_per_slab = in·out / block_elems`.
//!
//! # Scope notes
//!
//! - Input `x` is the post-hyper-connection normalized residual (stage 4 wires
//!   this); output is added to the residual by the caller.
//! - Per-call dequantization of selected slabs is correct-but-slow; stage 6
//!   replaces it with expert-cache streaming (§8). Shared experts dequantize
//!   once via [`DequantizedSharedExpert::from_raw`] (dense class, §8.1 tier D).
//! - f32 accumulation everywhere matches master's CPU semantics; GPU/f16 paths
//!   are stage-6 concerns.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use pesti_gguf::types::GgufDtype;

use crate::dequantize::{dequantize_bf16_ggml, dequantize_f16_ggml, dequantize_q8_0_ggml};
use crate::error::{Result, RunnerError};
use crate::gguf_weight_loader::{
    dequantize_q4_k_blocks, dequantize_q5_k_blocks, dequantize_q6_k_blocks,
};
use crate::iq_dequant::{
    dequantize_iq3_s, dequantize_iq3_xxs, dequantize_iq4_nl, dequantize_iq4_xs,
};

/// Smallest normal-ish f16 value; master clamps the top-k weight sum to this
/// before dividing (`llama-graph.cpp:2673`: "clamp to smallest number
/// representable by F16").
const WEIGHT_SUM_F16_CLAMP: f32 = 6.103515625e-5;

/// Borrowed raw weight views for one MoE layer's FFN (routed part).
///
/// Slices point into the model file mapping (or a test buffer); nothing is
/// copied or dequantized at construction.
#[derive(Debug, Clone, Copy)]
pub struct MoeFfnWeights<'a> {
    /// Router `ffn_gate_inp.weight`: `[n_embd × n_expert]` F32, GGUF
    /// column-major (element (d, e) at `d + e·n_embd`).
    pub router: &'a [f32],
    /// Routed gate experts, raw quantized bytes, `[n_embd, n_ff_exp, n_expert]`.
    pub gate_exps: &'a [u8],
    pub gate_dtype: u32,
    /// Routed up experts, raw quantized bytes, same layout.
    pub up_exps: &'a [u8],
    pub up_dtype: u32,
    /// Routed down experts, raw quantized bytes, `[n_ff_exp, n_embd, n_expert]`.
    pub down_exps: &'a [u8],
    pub down_dtype: u32,
    /// Shared-expert gate vector `ffn_gate_inp_shexp.weight`: `[n_embd]` F32.
    pub gate_inp_shexp: &'a [f32],
    /// Layer index — expert-cache key component (0 in synthetic tests).
    pub il: usize,
    /// Budgeted dequant-slab cache (stage 6b-iii); `None` → direct dequant.
    /// Cached bytes are identical to fresh dequant output, so results are
    /// bit-identical either way.
    pub cache: Option<&'a ExpertSlabCache>,
}

/// Dequantized-once shared expert (dense class — eager per §8.1 tier D).
#[derive(Debug, Clone)]
pub struct DequantizedSharedExpert {
    /// `[n_embd × n_ff_shexp]` column-major f32.
    pub gate: Vec<f32>,
    /// `[n_embd × n_ff_shexp]` column-major f32.
    pub up: Vec<f32>,
    /// `[n_ff_shexp × n_embd]` column-major f32.
    pub down: Vec<f32>,
}

impl DequantizedSharedExpert {
    /// Dequantize the three shared-expert tensors from raw GGUF bytes.
    pub fn from_raw(
        gate_raw: &[u8],
        up_raw: &[u8],
        down_raw: &[u8],
        dtype: u32,
        n_embd: usize,
        n_ff_shexp: usize,
    ) -> Result<Self> {
        let ffne = n_embd * n_ff_shexp;
        Ok(Self {
            gate: dequant_by_dtype(dtype, gate_raw, ffne)?,
            up: dequant_by_dtype(dtype, up_raw, ffne)?,
            down: dequant_by_dtype(dtype, down_raw, ffne)?,
        })
    }
}

/// Dequantize a full tensor of `element_count` elements from raw bytes.
///
/// Covers the dtypes present in Qwen4-exp FFN tensors (F32 router/shared-gate,
/// IQ3_XXS/IQ3_S/IQ4_XS routed experts, Q4_K blk.40 experts, Q5_K shared).
pub fn dequant_by_dtype(dtype: u32, raw: &[u8], element_count: usize) -> Result<Vec<f32>> {
    let dt = GgufDtype::from_u32(dtype);
    match dt {
        GgufDtype::F32 => {
            if raw.len() != element_count * 4 {
                return Err(err_len("F32", raw.len(), element_count * 4));
            }
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        GgufDtype::IQ3_XXS => checked(dequantize_iq3_xxs(raw), element_count, "IQ3_XXS"),
        GgufDtype::IQ3_S => checked(dequantize_iq3_s(raw), element_count, "IQ3_S"),
        GgufDtype::IQ4_XS => checked(dequantize_iq4_xs(raw), element_count, "IQ4_XS"),
        GgufDtype::IQ4_NL => {
            // IQ4_NL blocks are 32 elements (not 256) — the dequantizer derives
            // length from raw; geometry check keeps callers honest.
            if element_count % 32 != 0 {
                return Err(RunnerError::ModelLoad(format!(
                    "IQ4_NL element_count {element_count} not a multiple of 32"
                )));
            }
            checked(dequantize_iq4_nl(raw), element_count, "IQ4_NL")
        }
        GgufDtype::Q4_K => k_blocks(raw, element_count, "Q4_K", dequantize_q4_k_blocks),
        GgufDtype::Q5_K => k_blocks(raw, element_count, "Q5_K", dequantize_q5_k_blocks),
        // lm_head `output.weight` (§10.3): 210-byte superblocks of 256 elems —
        // same shape as the K-block types, canonical ggml dequant.
        GgufDtype::Q6_K => k_blocks(raw, element_count, "Q6_K", dequantize_q6_k_blocks),
        GgufDtype::Q8_0 => {
            // Q8_0 blocks are 32 elements (not 256) — the dequantizer derives
            // length from raw; geometry check keeps callers honest.
            if element_count % 32 != 0 {
                return Err(RunnerError::ModelLoad(format!(
                    "Q8_0 element_count {element_count} not a multiple of 32"
                )));
            }
            checked(
                dequantize_q8_0_ggml(raw, element_count),
                element_count,
                "Q8_0",
            )
        }
        GgufDtype::BF16 => {
            // BF16 is 2 bytes per element with no block alignment.
            checked(
                dequantize_bf16_ggml(raw, element_count),
                element_count,
                "BF16",
            )
        }
        GgufDtype::F16 => {
            // F16 is 2 bytes per element with no block alignment.
            checked(
                dequantize_f16_ggml(raw, element_count),
                element_count,
                "F16",
            )
        }
        other => Err(RunnerError::ModelLoad(format!(
            "qwen4exp_moe: unsupported dtype for dequantization: {other:?} ({dtype})"
        ))),
    }
}

fn checked(res: Result<Vec<f32>>, element_count: usize, what: &str) -> Result<Vec<f32>> {
    let v = res?;
    if v.len() != element_count {
        return Err(RunnerError::ModelLoad(format!(
            "{what}: dequantized {} elements, expected {element_count}",
            v.len()
        )));
    }
    Ok(v)
}

fn k_blocks(
    raw: &[u8],
    element_count: usize,
    what: &str,
    f: fn(&[u8], usize, usize) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    if element_count % 256 != 0 {
        return Err(RunnerError::ModelLoad(format!(
            "{what} element_count {element_count} not a multiple of 256"
        )));
    }
    checked(f(raw, 0, element_count / 256), element_count, what)
}

fn err_len(what: &str, have: usize, need: usize) -> RunnerError {
    RunnerError::ModelLoad(format!(
        "qwen4exp_moe: {what} raw length {have}, need {need}"
    ))
}

/// Dequantize one expert's contiguous slab from a fused 3D tensor.
///
/// Layout (§6.2): `[in_dim, out_dim, n_expert]`, experts slowest; slab `e` is
/// `in_dim × out_dim` elements starting at block `e · blocks_per_slab`.
pub fn dequant_expert_slab(
    raw_full: &[u8],
    dtype: u32,
    expert: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>> {
    let dt = GgufDtype::from_u32(dtype);
    let block_elems = dt.block_size().filter(|&b| b > 0).ok_or_else(|| {
        RunnerError::ModelLoad(format!("qwen4exp_moe: dtype {dtype} has no block size"))
    })?;
    let block_bytes = dt.bytes_per_block().ok_or_else(|| {
        RunnerError::ModelLoad(format!("qwen4exp_moe: dtype {dtype} has no block bytes"))
    })?;

    let slab_elems = in_dim * out_dim;
    if slab_elems % block_elems != 0 {
        return Err(RunnerError::ModelLoad(format!(
            "qwen4exp_moe: slab {slab_elems} elems not divisible by {}-elem blocks",
            block_elems
        )));
    }
    let blocks_per_slab = slab_elems / block_elems;

    match dt {
        // K-quant family: block-range API over the full tensor raw.
        GgufDtype::Q4_K => checked(
            dequantize_q4_k_blocks(raw_full, expert * blocks_per_slab, blocks_per_slab),
            slab_elems,
            "Q4_K slab",
        ),
        GgufDtype::Q5_K => checked(
            dequantize_q5_k_blocks(raw_full, expert * blocks_per_slab, blocks_per_slab),
            slab_elems,
            "Q5_K slab",
        ),
        // IQ family: slice the slab's byte range; dequantizers derive length.
        GgufDtype::IQ3_XXS | GgufDtype::IQ3_S | GgufDtype::IQ4_XS | GgufDtype::IQ4_NL => {
            let start = expert * blocks_per_slab * block_bytes;
            let end = start + blocks_per_slab * block_bytes;
            if raw_full.len() < end {
                return Err(err_len(
                    &format!("{dt:?} slab {expert}"),
                    raw_full.len(),
                    end,
                ));
            }
            let slab_raw = &raw_full[start..end];
            let v = match dt {
                GgufDtype::IQ3_XXS => dequantize_iq3_xxs(slab_raw)?,
                GgufDtype::IQ3_S => dequantize_iq3_s(slab_raw)?,
                GgufDtype::IQ4_XS => dequantize_iq4_xs(slab_raw)?,
                _ => dequantize_iq4_nl(slab_raw)?,
            };
            checked(Ok(v), slab_elems, "IQ slab")
        }
        GgufDtype::F32 => {
            let start = expert * slab_elems * 4;
            let end = start + slab_elems * 4;
            if raw_full.len() < end {
                return Err(err_len("F32 slab", raw_full.len(), end));
            }
            checked(
                dequant_by_dtype(dtype, &raw_full[start..end], slab_elems),
                slab_elems,
                "F32 slab",
            )
        }
        other => Err(RunnerError::ModelLoad(format!(
            "qwen4exp_moe: unsupported expert dtype {other:?} ({dtype})"
        ))),
    }
}

/// Router logits: `logits[e] = Σ_d x[d] · router[d + e·n_embd]` (column-major).
pub fn router_logits(router: &[f32], x: &[f32], n_embd: usize, n_expert: usize) -> Vec<f32> {
    debug_assert_eq!(router.len(), n_embd * n_expert);
    (0..n_expert)
        .map(|e| {
            let col = &router[e * n_embd..(e + 1) * n_embd];
            col.iter().zip(x).map(|(w, xv)| w * xv).sum()
        })
        .collect()
}

/// Numerically stable softmax (subtract max).
pub fn softmax_stable(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|v| v / sum).collect()
}

/// Top-k expert ids (descending prob, ties → lower index) + their raw softmax
/// probs. Mirrors `argsort_top_k` + `get_rows(probs, ids)`.
pub fn top_k_router(probs: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    // Stable sort by prob descending preserves index order on ties.
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    order.truncate(k);
    let weights = order.iter().map(|&i| probs[i]).collect();
    (order, weights)
}

/// Renormalize selected weights: `w /= max(Σw, F16_MIN)` (norm_w path,
/// `llama-graph.cpp:2659-2680`). After this the weights sum to 1 (up to f32
/// rounding and the clamp's effect on degenerate inputs).
pub fn normalize_topk_weights(weights: &mut [f32]) {
    let sum: f32 = weights.iter().sum();
    let denom = sum.max(WEIGHT_SUM_F16_CLAMP);
    for w in weights.iter_mut() {
        *w /= denom;
    }
}

/// Column-major GEMV: `y[o] = Σ_i w[i + o·in_dim] · x[i]`.
pub fn gemv_colmajor(w: &[f32], x: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    debug_assert_eq!(w.len(), in_dim * out_dim);
    (0..out_dim)
        .map(|o| {
            let col = &w[o * in_dim..(o + 1) * in_dim];
            col.iter().zip(x).map(|(wi, xi)| wi * xi).sum()
        })
        .collect()
}

/// Row-parallel [`gemv_colmajor`]: each output row is an independent dot
/// product computed in the same sequential order as the serial version
/// (stable `Iterator::sum` does not reassociate fp reductions), so results
/// are bit-identical; rows spread across the rayon pool. Stage 6b: the
/// vocab-sized output GEMV (~311M MACs/step) was 10% of decode wall on
/// jambo while everything else around it parallelized.
pub fn gemv_colmajor_par(w: &[f32], x: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    debug_assert_eq!(w.len(), in_dim * out_dim);
    (0..out_dim)
        .into_par_iter()
        .map(|o| {
            let col = &w[o * in_dim..(o + 1) * in_dim];
            col.iter().zip(x).map(|(wi, xi)| wi * xi).sum()
        })
        .collect()
}

#[cfg(test)]
mod tests_par_gemv {
    use super::{gemv_colmajor, gemv_colmajor_par};

    /// Deterministic xorshift64 → f32 in [-1, 1).
    fn rnd_vec(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                (*seed >> 11) as f32 / (1u64 << 53) as f32 - 1.0
            })
            .collect()
    }

    #[test]
    fn gemv_colmajor_par_is_bit_identical_to_serial() {
        let (k, n) = (2048usize, 4096usize);
        let mut seed = 0x5EED_1234_ABCD_u64;
        let w = rnd_vec(k * n, &mut seed);
        let x = rnd_vec(k, &mut seed);
        let serial: Vec<u32> = gemv_colmajor(&w, &x, k, n)
            .into_iter()
            .map(|v| v.to_bits())
            .collect();
        let par: Vec<u32> = gemv_colmajor_par(&w, &x, k, n)
            .into_iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(serial, par, "par GEMV must be bit-identical to serial");
    }
}

// ---------------------------------------------------------------------------
// Expert slab cache (stage 6b-iii — strata technique #4 lite, spec §16.3)
// ---------------------------------------------------------------------------

/// Matrix roles within an expert triple (cache-key component).
pub const MATRIX_GATE: u8 = 0;
pub const MATRIX_UP: u8 = 1;
pub const MATRIX_DOWN: u8 = 2;

type SlabKey = (u32, u32, u8); // (layer, expert, matrix)

#[derive(Debug)]
struct CacheEntry {
    data: Arc<Vec<f32>>,
    used: u64,
}

#[derive(Debug)]
struct CacheInner {
    map: HashMap<SlabKey, CacheEntry>,
    /// use-counter → key, for O(log n) LRU eviction.
    lru: BTreeMap<u64, SlabKey>,
    counter: u64,
    bytes: usize,
}

/// Budgeted LRU cache of dequantized expert slabs. Converts repeated
/// per-token dequant work into resident memory; cached bytes are exactly
/// what [`dequant_expert_slab`] would produce, so results stay bit-identical.
/// Thread-safe for the rayon expert loop: locks are held only for map
/// operations — dequantization runs outside.
#[derive(Debug)]
pub struct ExpertSlabCache {
    budget_bytes: usize,
    inner: Mutex<CacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

impl ExpertSlabCache {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            inner: Mutex::new(CacheInner {
                map: HashMap::new(),
                lru: BTreeMap::new(),
                counter: 0,
                bytes: 0,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// (hits, misses, evictions, resident bytes). A miss whose dequant raced
    /// a concurrent insert of the same key still counts as a miss.
    pub fn stats(&self) -> (u64, u64, u64, usize) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.evictions.load(Ordering::Relaxed),
            self.inner.lock().map(|i| i.bytes).unwrap_or(0),
        )
    }

    /// Hit → refresh LRU position, return the shared slab. Miss → run
    /// `dequant` outside the lock, then insert; a concurrent inserter of the
    /// same key wins and this thread's work is dropped (dedup). Slabs larger
    /// than the whole budget are returned uncached (no thrash).
    pub fn get_or_dequant(
        &self,
        key: SlabKey,
        dequant: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<Arc<Vec<f32>>> {
        if let Some(data) = self.lookup(key) {
            return Ok(data);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let data = Arc::new(dequant()?);
        let size = data.len() * std::mem::size_of::<f32>();
        if size > self.budget_bytes {
            return Ok(data);
        }
        let mut inner = self.inner.lock().expect("cache mutex");
        // Dedup: another thread may have inserted while we dequantized.
        if let Some(entry) = inner.map.get(&key) {
            let data = entry.data.clone();
            drop(inner);
            return Ok(data);
        }
        inner.counter += 1;
        let used = inner.counter;
        while inner.bytes + size > self.budget_bytes {
            let Some((_, &victim)) = inner.lru.first_key_value() else {
                break;
            };
            inner.lru.pop_first();
            if let Some(e) = inner.map.remove(&victim) {
                inner.bytes -= e.data.len() * std::mem::size_of::<f32>();
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        inner.bytes += size;
        inner.map.insert(
            key,
            CacheEntry {
                data: data.clone(),
                used,
            },
        );
        inner.lru.insert(used, key);
        Ok(data)
    }

    fn lookup(&self, key: SlabKey) -> Option<Arc<Vec<f32>>> {
        let mut inner = self.inner.lock().expect("cache mutex");
        // Read `used` under an immutable borrow that ends before the lru
        // mutation (a MutexGuard field access borrows the whole target).
        let used = inner.map.get(&key)?.used;
        inner.lru.remove(&used);
        inner.counter += 1;
        let used = inner.counter; // local copy: no borrow of `inner` in args below
        let data = {
            let entry = inner.map.get_mut(&key)?;
            entry.used = used;
            entry.data.clone()
        };
        inner.lru.insert(used, key);
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(data)
    }
}

/// Cache-aware slab fetch for [`moe_ffn_forward`]: with a cache, repeated
/// (layer, expert, matrix) touches across tokens become memory hits; without
/// one, direct dequant. Bit-identical either way.
#[allow(clippy::too_many_arguments)]
pub fn expert_slab_cached(
    cache: Option<&ExpertSlabCache>,
    il: usize,
    matrix: u8,
    expert: usize,
    raw_full: &[u8],
    dtype: u32,
    in_dim: usize,
    out_dim: usize,
) -> Result<Arc<Vec<f32>>> {
    match cache {
        None => Ok(Arc::new(dequant_expert_slab(
            raw_full, dtype, expert, in_dim, out_dim,
        )?)),
        Some(c) => c.get_or_dequant((il as u32, expert as u32, matrix), || {
            dequant_expert_slab(raw_full, dtype, expert, in_dim, out_dim)
        }),
    }
}

#[cfg(test)]
mod tests_expert_cache {
    use std::sync::Arc;

    use super::{ExpertSlabCache, MATRIX_DOWN, MATRIX_GATE, MATRIX_UP};

    #[test]
    fn lru_evicts_least_recently_used() {
        // Budget: two 4-elem (16 B) slabs.
        let c = ExpertSlabCache::new(32);
        let k1 = (0, 1, MATRIX_GATE);
        let k2 = (0, 2, MATRIX_UP);
        let k3 = (0, 3, MATRIX_DOWN);

        let a = c.get_or_dequant(k1, || Ok(vec![1.0f32; 4])).unwrap();
        let b = c.get_or_dequant(k2, || Ok(vec![2.0f32; 4])).unwrap();
        assert_eq!(c.stats().0, 0, "no hits yet");
        // Touch k1 → LRU order is now k2, k1.
        let a2 = c.get_or_dequant(k1, || Ok(vec![9.9f32; 4])).unwrap();
        assert!(Arc::ptr_eq(&a, &a2), "hit must return the same slab");
        // k3 misses and evicts k2 (least recently used).
        let _c3 = c.get_or_dequant(k3, || Ok(vec![3.0f32; 4])).unwrap();
        let (h, m, ev, bytes) = c.stats();
        assert_eq!((h, m, ev, bytes), (1, 3, 1, 32));
        // k2 is gone; k1 and k3 still cached.
        let _ = c
            .get_or_dequant(k1, || panic!("k1 should be cached"))
            .unwrap();
        let _ = c
            .get_or_dequant(k3, || panic!("k3 should be cached"))
            .unwrap();
        let (h2, m2, ev2, _) = c.stats();
        assert_eq!((h2, m2, ev2), (3, 3, 1));
        let _ = b;
    }

    #[test]
    fn oversize_slabs_are_not_cached() {
        let c = ExpertSlabCache::new(8); // budget smaller than one slab
        let r = c
            .get_or_dequant((0, 0, MATRIX_GATE), || Ok(vec![0.0f32; 4]))
            .unwrap();
        assert_eq!(r.len(), 4);
        let (_, m, ev, bytes) = c.stats();
        assert_eq!((m, ev, bytes), (1, 0, 0));
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Full MoE FFN forward for one token: routed experts + shared expert.
///
/// Returns `[n_embd]`; the caller adds it to the residual (hyper-connection
/// wrapper is stage 4). `shared` must have been dequantized once per layer.
pub fn moe_ffn_forward(
    x: &[f32],
    w: &MoeFfnWeights,
    shared: &DequantizedSharedExpert,
    cfg: &super::qwen4exp_native::Qwen4ExpConfig,
) -> Result<Vec<f32>> {
    let n_embd = cfg.n_embd;
    let n_expert = cfg.n_expert;
    let k = cfg.n_expert_used;
    if x.len() != n_embd {
        return Err(RunnerError::ModelLoad(format!(
            "qwen4exp_moe: input len {} != n_embd {n_embd}",
            x.len()
        )));
    }
    if w.router.len() != n_embd * n_expert {
        return Err(err_len("router", w.router.len(), n_embd * n_expert));
    }
    if k == 0 || k > n_expert {
        return Err(RunnerError::ModelLoad(format!(
            "qwen4exp_moe: n_expert_used {k} out of range (n_expert={n_expert})"
        )));
    }

    // 1-5. Router → softmax → top-k → renormalize.
    let logits = router_logits(w.router, x, n_embd, n_expert);
    let probs = softmax_stable(&logits);
    let (ids, mut weights) = top_k_router(&probs, k);
    normalize_topk_weights(&mut weights);

    // 6-7. Selected experts: SwiGLU per expert, weighted sum over slots.
    // Stage 6a: per-expert dequant+GEMV is independent work — run the top-k
    // experts in parallel (rayon); the weighted accumulation stays sequential
    // in slot order so fp add order (and therefore results) are bit-identical
    // to the serial loop. Baseline on jambo i7-12700K: this loop single-
    // threaded left decode at ~0.9 of 20 cores (~960M dequant elements/token).
    let n_ff = cfg.n_ff_exp;
    let expert_outs: Result<Vec<Vec<f32>>> = ids
        .par_iter()
        .map(|&e| {
            let gate = expert_slab_cached(
                w.cache,
                w.il,
                MATRIX_GATE,
                e,
                w.gate_exps,
                w.gate_dtype,
                n_embd,
                n_ff,
            )?;
            let up = expert_slab_cached(
                w.cache, w.il, MATRIX_UP, e, w.up_exps, w.up_dtype, n_embd, n_ff,
            )?;
            let g = gemv_colmajor(&gate, x, n_embd, n_ff);
            let u = gemv_colmajor(&up, x, n_embd, n_ff);
            let act: Vec<f32> = g.iter().zip(u).map(|(g, u)| silu(*g) * u).collect();
            let down = expert_slab_cached(
                w.cache,
                w.il,
                MATRIX_DOWN,
                e,
                w.down_exps,
                w.down_dtype,
                n_ff,
                n_embd,
            )?;
            Ok(gemv_colmajor(&down, &act, n_ff, n_embd))
        })
        .collect();
    let mut acc = vec![0.0f32; n_embd];
    for (s, d) in expert_outs?.into_iter().enumerate() {
        let ws = weights[s];
        for (a, dv) in acc.iter_mut().zip(d) {
            *a += ws * dv;
        }
    }

    // 8. Shared expert: sigmoid scalar gate × SwiGLU FFN, added.
    if w.gate_inp_shexp.len() != n_embd {
        return Err(err_len("gate_inp_shexp", w.gate_inp_shexp.len(), n_embd));
    }
    let sh_logit: f32 = x.iter().zip(w.gate_inp_shexp).map(|(a, b)| a * b).sum();
    let g = sigmoid(sh_logit);
    let n_ffs = cfg.n_ff_shexp;
    if shared.gate.len() != n_embd * n_ffs || shared.down.len() != n_ffs * n_embd {
        return Err(RunnerError::ModelLoad(
            "qwen4exp_moe: shared expert shape mismatch".into(),
        ));
    }
    let sg = gemv_colmajor(&shared.gate, x, n_embd, n_ffs);
    let su = gemv_colmajor(&shared.up, x, n_embd, n_ffs);
    let sact: Vec<f32> = sg.iter().zip(su).map(|(g, u)| silu(*g) * u).collect();
    let sd = gemv_colmajor(&shared.down, &sact, n_ffs, n_embd);
    for (a, v) in acc.iter_mut().zip(sd) {
        *a += g * v;
    }

    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::qwen4exp_native::Qwen4ExpConfig;

    /// Deterministic pseudo-random bytes (LCG) — plumbing tests compare bit
    /// patterns, so NaN-producing scale bytes are fine.
    fn pattern_bytes(len: usize, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(12345);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 16) as u8
            })
            .collect()
    }

    fn test_config(
        n_embd: usize,
        n_ff_exp: usize,
        n_expert: usize,
        k: usize,
        n_ff_shexp: usize,
    ) -> Qwen4ExpConfig {
        Qwen4ExpConfig {
            n_layer: 2,
            nextn_predict_layers: 0,
            n_embd,
            vocab_size: 1000,
            context_length: 4096,
            eps: 1e-6,
            n_head: 4,
            n_kv_head: 2,
            head_dim: n_embd / 4,
            value_length: n_embd / 4,
            rope_dim: 32,
            rope_base: 1e4,
            rope_sections: vec![],
            full_attention_interval: 4,
            recurrent_layers: vec![1, 0],
            compress_ratios: vec![0, 4],
            indexer_n_head: 2,
            indexer_key_length: 64,
            indexer_top_k: 128,
            ssm_conv_kernel: 4,
            ssm_group_count: 4,
            ssm_inner_size: n_embd * 2,
            ssm_state_size: 64,
            ssm_time_step_rank: 16,
            hc_count: 4,
            hc_low_rank: 8,
            n_expert,
            n_expert_used: k,
            n_ff_exp,
            n_ff_shexp,
            ple_layers: vec![],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 1,
            ple_conv_kernel: 4,
            ple_head_offsets: vec![],
            ple_head_vocab_sizes: vec![],
            ple_layer_multipliers: vec![],
            ple_eos_token_id: 0,
            ple_image_token_id: 0,
            embed_dim_per_layer_input: 0,
        }
    }

    #[test]
    fn router_logits_colmajor() {
        // [n_embd=2, n_expert=3] column-major: expert e's weights at [2e, 2e+2).
        let router = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = [10.0, 100.0];
        let logits = router_logits(&router, &x, 2, 3);
        assert_eq!(
            logits,
            vec![
                1.0 * 10.0 + 2.0 * 100.0,
                3.0 * 10.0 + 4.0 * 100.0,
                5.0 * 10.0 + 6.0 * 100.0
            ]
        );
    }

    #[test]
    fn softmax_topk_normalize() {
        let logits = [2.0, 1.0, 0.5, 4.0, 3.0];
        let probs = softmax_stable(&logits);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "softmax sum {sum}");
        assert!(probs[3] > probs[4] && probs[4] > probs[0], "ordering");

        let (ids, weights) = top_k_router(&probs, 2);
        assert_eq!(ids, vec![3, 4], "top-2 ids descending");
        assert!((weights[0] - probs[3]).abs() < 1e-9);
        assert!((weights[1] - probs[4]).abs() < 1e-9);

        let mut norm = weights.clone();
        normalize_topk_weights(&mut norm);
        let nsum: f32 = norm.iter().sum();
        assert!((nsum - 1.0).abs() < 1e-6, "normalized sum {nsum}");
        // Relative proportions preserved.
        assert!((norm[0] / norm[1] - probs[3] / probs[4]).abs() < 1e-5);

        // Degenerate tiny weights → F16-min clamp keeps the division finite.
        // (Clamped normalization does NOT renormalize to 1 — degenerate sums
        // stay degenerate; that's the point of the clamp.)
        let mut tiny = [1e-30f32, 1e-30];
        normalize_topk_weights(&mut tiny);
        assert!(tiny[0].is_finite() && tiny[1].is_finite());
        assert!((tiny[0] - tiny[1]).abs() < 1e-40, "clamped split {tiny:?}");
        assert!(tiny[0] < 1e-20, "clamped weights stay tiny: {:?}", tiny[0]);
    }

    #[test]
    fn gemv_bitexact() {
        // [in=2, out=3] column-major.
        let w = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = [7.0, 8.0];
        let y = gemv_colmajor(&w, &x, 2, 3);
        assert_eq!(y[0].to_bits(), (1.0f32 * 7.0 + 2.0 * 8.0).to_bits());
        assert_eq!(y[1].to_bits(), (3.0f32 * 7.0 + 4.0 * 8.0).to_bits());
        assert_eq!(y[2].to_bits(), (5.0f32 * 7.0 + 6.0 * 8.0).to_bits());
    }

    #[test]
    fn slab_extraction_matches_full_dequant() {
        // IQ3_XXS: 256 elems / 98 B per block. Small fused tensor:
        // [in=512, out=256, n_expert=3] → slab = 131072 elems = 512 blocks.
        let (n_embd, n_ff, n_expert) = (512usize, 256usize, 3usize);
        let slab_elems = n_embd * n_ff;
        let blocks_per_slab = slab_elems / 256;
        let raw = pattern_bytes(n_expert * blocks_per_slab * 98, 42);

        // Full-tensor dequant (stage-0b verified path) vs per-slab extraction:
        // identical bits at every position.
        let full = dequant_by_dtype(18 /* IQ3_XXS */, &raw, n_expert * slab_elems).unwrap();
        for e in 0..n_expert {
            let slab = dequant_expert_slab(&raw, 18, e, n_embd, n_ff).unwrap();
            assert_eq!(slab.len(), slab_elems);
            for (j, (&s, &f)) in slab
                .iter()
                .zip(&full[e * slab_elems..(e + 1) * slab_elems])
                .enumerate()
            {
                assert_eq!(s.to_bits(), f.to_bits(), "slab {e} elem {j}");
            }
        }

        // Byte-range arithmetic directly: slab e occupies [e·512·98, (e+1)·512·98).
        let start = 1 * blocks_per_slab * 98;
        assert_eq!(&raw[start..start + 4], &raw[50176..50180]);
    }

    #[test]
    fn q4_k_and_q5_k_slabs() {
        // Q4_K: 256 elems / 144 B. [in=16, out=16, n_expert=2] → slab = 256
        // elems = exactly 1 block per expert.
        let raw = pattern_bytes(2 * 144, 7);
        let s0 = dequant_expert_slab(&raw, 12, 0, 16, 16).unwrap();
        let s1 = dequant_expert_slab(&raw, 12, 1, 16, 16).unwrap();
        assert_eq!(s0.len(), 256);
        assert_ne!(s0[..8], s1[..8], "distinct slabs decode distinctly");
        let full = dequant_by_dtype(12, &raw, 2 * 256).unwrap();
        assert_eq!(
            s0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            full[..256].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Q5_K: 256 elems / 176 B — shared-expert path via dequant_by_dtype.
        let raw5 = pattern_bytes(4 * 176, 9);
        let v = dequant_by_dtype(13, &raw5, 4 * 256).unwrap();
        assert_eq!(v.len(), 1024);
    }

    #[test]
    fn full_forward_synthetic() {
        // Small model: n_embd=64, n_ff_exp=32, n_expert=8, top-2, shexp ff=16.
        let cfg = test_config(64, 32, 8, 2, 16);
        let n_embd = 64;

        // Router F32 [64×8] column-major + shared gate vector.
        let router_f: Vec<f32> = (0..n_embd * 8)
            .map(|i| ((i as f32) * 0.017 - 0.5).sin())
            .collect();
        let sh_gate_vec: Vec<f32> = (0..n_embd)
            .map(|i| ((i as f32) * 0.031).cos() * 0.1)
            .collect();

        // Routed experts IQ3_XXS: gate/up [64×32] per expert → slab 2048 elems
        // = 8 blocks × 98 B; down [32×64] same size.
        let slab_bytes = (64 * 32 / 256) * 98; // 784
        let gate_raw = pattern_bytes(8 * slab_bytes, 101);
        let up_raw = pattern_bytes(8 * slab_bytes, 202);
        let down_raw = pattern_bytes(8 * slab_bytes, 303);

        // Shared experts Q5_K: gate/up [64×16] = 1024 elems = 4 blocks × 176 B;
        // down [16×64] same.
        let sh_bytes = (64 * 16 / 256) * 176; // 704
        let sh_gate_raw = pattern_bytes(sh_bytes, 404);
        let sh_up_raw = pattern_bytes(sh_bytes, 505);
        let sh_down_raw = pattern_bytes(sh_bytes, 606);
        let shared = DequantizedSharedExpert::from_raw(
            &sh_gate_raw,
            &sh_up_raw,
            &sh_down_raw,
            13,
            n_embd,
            16,
        )
        .unwrap();

        let w = MoeFfnWeights {
            router: &router_f,
            gate_exps: &gate_raw,
            gate_dtype: 18,
            up_exps: &up_raw,
            up_dtype: 18,
            down_exps: &down_raw,
            down_dtype: 18,
            gate_inp_shexp: &sh_gate_vec,
            il: 0,
            cache: None,
        };

        let x: Vec<f32> = (0..n_embd).map(|i| ((i as f32) * 0.07).sin()).collect();
        let out = moe_ffn_forward(&x, &w, &shared, &cfg).unwrap();
        assert_eq!(out.len(), n_embd);

        // ── Independent reference (recipe from the module doc, written without
        //    calling module internals except the stage-0b dequantizers) ──
        // Router + softmax + top-2 + renormalize.
        let mut logits = vec![0.0f32; 8];
        for e in 0..8 {
            for d in 0..n_embd {
                logits[e] += router_f[e * n_embd + d] * x[d];
            }
        }
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
        let esum: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|v| v / esum).collect();
        let mut order: Vec<usize> = (0..8).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let ids = vec![order[0], order[1]];
        let mut wts = vec![probs[ids[0]], probs[ids[1]]];
        let wsum = wts[0] + wts[1];
        let denom = wsum.max(6.103515625e-5);
        for wt in wts.iter_mut() {
            *wt /= denom;
        }

        // Experts: dequant slabs directly from byte ranges, SwiGLU, weighted sum.
        let mut ref_out = vec![0.0f32; n_embd];
        for (s, &e) in ids.iter().enumerate() {
            let graw = &gate_raw[e * 784..(e + 1) * 784];
            let uraw = &up_raw[e * 784..(e + 1) * 784];
            let draw = &down_raw[e * 784..(e + 1) * 784];
            let gw = dequantize_iq3_xxs(graw).unwrap();
            let uw = dequantize_iq3_xxs(uraw).unwrap();
            let dw = dequantize_iq3_xxs(draw).unwrap();
            // Full SwiGLU activation vector for this expert first…
            let mut act = [0.0f32; 32];
            for o in 0..32 {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for i in 0..n_embd {
                    g += gw[o * n_embd + i] * x[i];
                    u += uw[o * n_embd + i] * x[i];
                }
                act[o] = (g / (1.0 + (-g).exp())) * u;
            }
            // …then the down projection contracts over f with act[f].
            for d in 0..n_embd {
                let mut acc = 0.0f32;
                for f in 0..32 {
                    acc += dw[d * 32 + f] * act[f];
                }
                ref_out[d] += wts[s] * acc;
            }
        }

        // Shared: sigmoid gate × SwiGLU.
        let mut shl = 0.0f32;
        for d in 0..n_embd {
            shl += sh_gate_vec[d] * x[d];
        }
        let sg = 1.0 / (1.0 + (-shl).exp());
        let gw = &shared.gate;
        let uw = &shared.up;
        let dw = &shared.down;
        for d in 0..n_embd {
            let mut acc = 0.0f32;
            for f in 0..16 {
                let g: f32 = (0..n_embd).map(|i| gw[f * n_embd + i] * x[i]).sum();
                let u: f32 = (0..n_embd).map(|i| uw[f * n_embd + i] * x[i]).sum();
                acc += dw[d * 16 + f] * ((g / (1.0 + (-g).exp())) * u);
            }
            ref_out[d] += sg * acc;
        }

        for (i, (&a, &b)) in out.iter().zip(&ref_out).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "output elem {i}: {} vs {}", a, b);
        }
    }

    #[test]
    fn rejects_bad_inputs() {
        let cfg = test_config(64, 32, 8, 2, 16);
        let router_f = vec![0.0f32; 64 * 8];
        let sh = vec![0.0f32; 64];
        let raw = pattern_bytes(8 * 784, 1);
        let shared = DequantizedSharedExpert {
            gate: vec![0.0; 64 * 16],
            up: vec![0.0; 64 * 16],
            down: vec![0.0; 16 * 64],
        };
        let w = MoeFfnWeights {
            router: &router_f,
            gate_exps: &raw,
            gate_dtype: 18,
            up_exps: &raw,
            up_dtype: 18,
            down_exps: &raw,
            down_dtype: 18,
            gate_inp_shexp: &sh,
            il: 0,
            cache: None,
        };

        // Wrong input length.
        let err = moe_ffn_forward(&[0.0f32; 8], &w, &shared, &cfg).unwrap_err();
        assert!(format!("{err}").contains("n_embd"), "unexpected: {err}");

        // k out of range.
        let mut cfg_bad = test_config(64, 32, 8, 99, 16);
        cfg_bad.n_expert_used = 9;
        let err = moe_ffn_forward(&vec![0.0f32; 64], &w, &shared, &cfg_bad).unwrap_err();
        assert!(
            format!("{err}").contains("out of range"),
            "unexpected: {err}"
        );

        // Unsupported expert dtype.
        let mut cfg_dt = test_config(64, 32, 8, 2, 16);
        let _ = &mut cfg_dt;
        let w_bad = MoeFfnWeights {
            gate_dtype: 99,
            ..w
        };
        let err = moe_ffn_forward(&vec![0.0f32; 64], &w_bad, &shared, &cfg).unwrap_err();
        assert!(
            format!("{err}").contains("unsupported") || format!("{err}").contains("no block"),
            "unexpected: {err}"
        );
    }
}
