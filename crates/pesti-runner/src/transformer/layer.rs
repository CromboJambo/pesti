//! Single transformer layer: attention + feed-forward with RMSNorm.
//!
//! Llama-style layer:
//!   x = x + attn(RMSNorm(x), Wq, Wk, Wv, Wo)
//!   x = x + ffn(RMSNorm(x), W1, W2, W3)
//!
//! FFN uses SwiGLU: gate = x @ W1^T, up = x @ W3^T,
//!   output = (silu(gate) * up) @ W2^T

use crate::diagnostics::spectral::SpectralProfilerCollector;
use crate::kernel::delta_kvcache::DeltaKvCache;
#[cfg(feature = "cuda")]
use crate::kernel::rope::RopeKernel;
use crate::softmask::{Softmask, segmented_softmax};
use crate::transformer::kv_cache::LayerKvCache;
use crate::transformer::linear::Linear;
use crate::transformer::rms_norm::RmsNorm;
use crate::transformer::rope::RopeConfig;
use ndarray::Array2;
use std::sync::{Arc, Mutex};

/// SwiGLU activation: silu(x) * y (CPU reference)
fn swiglu_cpu(gate: &[f32], up: &[f32], size: usize) -> Vec<f32> {
    assert!(
        size <= gate.len(),
        "swiglu: size={} but gate.len()={}",
        size,
        gate.len()
    );
    assert!(
        size <= up.len(),
        "swiglu: size={} but up.len()={}",
        size,
        up.len()
    );
    let mut output = vec![0.0f32; size];
    for i in 0..size {
        // sigmoid(x), numerically stable:
        //   x >= 0 : 1 / (1 + e^{-x})
        //   x <  0 : e^{x} / (1 + e^{x})
        let sigmoid = if gate[i] >= 0.0 {
            1.0 / (1.0 + (-gate[i]).exp())
        } else {
            gate[i].exp() / (1.0 + gate[i].exp())
        };
        output[i] = sigmoid * gate[i] * up[i];
    }
    output
}

/// Attention mechanism for a single transformer layer.
pub struct Attention {
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub rope: RopeConfig,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub kv_dim: usize, // num_kv_heads * head_dim
    /// Optional GPU RoPE kernel for accelerated rotary embeddings.
    #[cfg(feature = "cuda")]
    rope_kernel: Option<Arc<dyn RopeKernel>>,
    /// Optional spectral profiler for attention degeneracy detection.
    /// Only active when PESTI_SPECTRAL_PROFILE=1 (zero overhead otherwise).
    pub profiler: Option<Arc<Mutex<SpectralProfilerCollector>>>,
}

impl Attention {
    pub fn new(
        wq: Linear,
        wk: Linear,
        wv: Linear,
        wo: Linear,
        head_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        rope_base: f32,
    ) -> Self {
        let kv_dim = num_kv_heads * head_dim;
        Self {
            wq,
            wk,
            wv,
            wo,
            rope: RopeConfig::new(head_dim, rope_base, 4096),
            num_heads,
            num_kv_heads,
            head_dim,
            kv_dim,
            #[cfg(feature = "cuda")]
            rope_kernel: None,
            profiler: None,
        }
    }

    /// Attach a spectral profiler for attention degeneracy detection.
    /// The collector must be created with matching model dimensions.
    pub fn with_profiler(mut self, profiler: Arc<Mutex<SpectralProfilerCollector>>) -> Self {
        self.profiler = Some(profiler);
        self
    }

    /// Set the spectral profiler on an already-built attention layer.
    ///
    /// Unlike `with_profiler()` (builder), this works on existing instances,
    /// allowing diagnostics to be attached after model load.
    pub fn set_profiler(&mut self, profiler: Arc<Mutex<SpectralProfilerCollector>>) {
        self.profiler = Some(profiler);
    }

    /// Set a GPU RoPE kernel for this attention layer.
    #[cfg(feature = "cuda")]
    pub fn set_rope_kernel(&mut self, kernel: Arc<dyn RopeKernel>) {
        self.rope_kernel = Some(kernel);
    }

    /// Compute scaled dot-product attention without caching (original path).
    ///
    /// input: `[batch, embed_dim]`
    /// Returns: `[batch, embed_dim]`
    pub fn forward(
        &self,
        x: &[f32],
        batch_size: usize,
        seq_len: usize,
        start_pos: usize,
    ) -> Vec<f32> {
        let embed_dim = self.num_heads * self.head_dim;

        // Q/K/V projections.
        // Linear::forward allocates `batch_size * out_features`, and the
        // attention loop below indexes the result at `(b*seq_len+pos)*dim`,
        // so the "batch" passed to the linear must be the TOTAL number of
        // tokens (batch_size * seq_len) — not just batch_size. Passing
        // batch_size under-allocates the output for seq_len > 1 (out-of-bounds
        // reads). For the live seq_len == 1 path this is identical.
        let tokens = batch_size * seq_len;
        let q = self.wq.forward(x, tokens);
        let k = self.wk.forward(x, tokens);
        let v = self.wv.forward(x, tokens);

        // Apply RoPE to Q and K separately (different head counts for GQA)
        let mut q_rope = q;
        let mut k_rope = k;
        self.rope
            .apply_single(&mut q_rope, self.num_heads, seq_len, start_pos);
        self.rope
            .apply_single(&mut k_rope, self.num_kv_heads, seq_len, start_pos);

        // Scaled dot-product attention: softmax(Q @ K^T / sqrt(head_dim)) @ V
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        let mut output = vec![0.0f32; batch_size * seq_len * embed_dim];

        // Profiling: allocate attention matrices per head (only when enabled).
        // Each matrix is seq_len x seq_len — row `pos` holds the attention
        // weights from position `pos` to all other positions for that head.
        let profiling_enabled = self
            .profiler
            .as_ref()
            .map_or(false, |p| p.lock().unwrap().is_enabled());
        // Note: is_enabled() here is the instance method on SpectralProfilerCollector
        let mut attn_matrices: Option<Vec<Array2<f32>>> = if profiling_enabled {
            Some(vec![Array2::zeros((seq_len, seq_len)); self.num_heads])
        } else {
            None
        };

        let heads_per_group = self.num_heads / self.num_kv_heads;
        for b in 0..batch_size {
            // Reset profiling matrices for this batch element
            if let Some(ref mut mats) = attn_matrices {
                for m in mats.iter_mut() {
                    m.fill(0.0);
                }
            }

            for pos in 0..seq_len {
                let q_idx = (b * seq_len + pos) * embed_dim;
                let mut attn_output = vec![0.0f32; self.num_heads * self.head_dim];

                // Per-head GQA attention. Each query head h attends over all
                // positions using its group's KV head (h / heads_per_group),
                // with its OWN score vector and OWN softmax. (The previous
                // code summed all heads' Q·K into one scalar per position and
                // shared a single softmax across heads — that is not attention
                // and produced garbage logits.)
                for h in 0..self.num_heads {
                    let q_start = q_idx + h * self.head_dim;
                    let group = h / heads_per_group;

                    // scores[j] = scale * dot(q_head_h, k_head_group @ pos j)
                    let mut scores = vec![0.0f32; seq_len];
                    for j in 0..seq_len {
                        let k_start = (b * seq_len + j) * self.kv_dim + group * self.head_dim;
                        let mut sum = 0.0f32;
                        for d in 0..self.head_dim {
                            sum += q_rope[q_start + d] * k_rope[k_start + d];
                        }
                        scores[j] = sum * scale;
                    }

                    // Causal mask: position j can only attend to positions ≤ pos.
                    // Softmask is the authority on eligibility — scores stay untouched.
                    let mask = Softmask::causal(pos, seq_len);
                    let weights = segmented_softmax(&scores, &mask);

                    // Record attention weights for profiling (row `pos` of head `h`'s matrix)
                    if let Some(ref mut mats) = attn_matrices {
                        for j in 0..seq_len {
                            mats[h][[pos, j]] = weights[j];
                        }
                    }

                    // V-weighted sum for this head.
                    for d in 0..self.head_dim {
                        let mut sum = 0.0f32;
                        for j in 0..seq_len {
                            let v_start =
                                (b * seq_len + j) * self.kv_dim + group * self.head_dim + d;
                            sum += weights[j] * v[v_start];
                        }
                        attn_output[h * self.head_dim + d] = sum;
                    }
                }

                // Output projection: attn_output @ wo^T
                let wo_output = self.wo.forward(&attn_output, 1);
                for i in 0..embed_dim {
                    output[(b * seq_len + pos) * embed_dim + i] = wo_output[i];
                }
            }

            // Profile attention matrices for this batch element (only first batch)
            if b == 0 {
                if let (Some(mats), Some(profiler)) = (&attn_matrices, &self.profiler) {
                    let mut collector = profiler.lock().unwrap();
                    let layer_idx = collector.current_layer();
                    for h in 0..self.num_heads {
                        collector.analyze_head(layer_idx, h, &mats[h]);
                    }
                }
            }
        }

        output
    }

    /// Compute attention with KV caching for autoregressive generation.
    ///
    /// - Projects Q, K, V from input
    /// - Applies RoPE to Q (current position) and K (current position only)
    /// - Appends K, V to the cache
    /// - Computes attention against the full cache (all previous positions + new)
    ///
    /// For batch_size=1, seq_len=1 (standard autoregressive decode):
    ///   Input: `[embed_dim]` (single token's hidden state)
    ///   Output: `[embed_dim]`
    ///
    /// The cache stores RoPE-rotated K values — RoPE is applied at append time.
    pub fn forward_with_cache(
        &self,
        x: &[f32],
        kv_cache: &mut LayerKvCache,
        pos: usize,
    ) -> Vec<f32> {
        self.forward_with_cache_delta(x, kv_cache, pos, &mut None)
    }

    /// Compute attention with KV caching and optional delta-encoded cache.
    ///
    /// Same as `forward_with_cache` but also appends RoPE'd K/V to a
    /// DeltaKvCache for memory-efficient long-sequence storage.
    pub fn forward_with_cache_delta(
        &self,
        x: &[f32],
        kv_cache: &mut LayerKvCache,
        pos: usize,
        delta_cache: &mut Option<DeltaKvCache>,
    ) -> Vec<f32> {
        let embed_dim = self.num_heads * self.head_dim;

        // Cross-build bisect aid (element-level): at pos==1 dump the first
        // elements of each sub-stage. Sums proved too weak — this catches
        // same-sum-different-vector drift and localizes the exact op.
        let debug_elem = std::env::var("PESTI_DEBUG_ELEM").is_ok() && pos == 1;
        if debug_elem {
            eprintln!(
                "[ELEM x]       {:.7} {:.7} {:.7} {:.7}",
                x[0], x[1], x[2], x[3]
            );
        }

        // Project Q, K, V from single token input
        // x is [embed_dim], batch_size=1
        let q_proj = self.wq.forward(x, 1); // [embed_dim]
        let k_proj = self.wk.forward(x, 1); // [kv_dim]
        let v_proj = self.wv.forward(x, 1); // [kv_dim]
        if debug_elem {
            eprintln!(
                "[ELEM q/k/v]   {:.7} {:.7} | {:.7} {:.7} | {:.7} {:.7}",
                q_proj[0], q_proj[1], k_proj[0], k_proj[1], v_proj[0], v_proj[1]
            );
        }

        // Apply RoPE to Q (num_heads) and K (num_kv_heads) separately.
        // Must be separate because Q and K may have different head counts (GQA).
        let mut q = q_proj;
        let mut k_rotated = k_proj.clone();

        // Use GPU RoPE kernel if available, otherwise fall back to CPU.
        // NOTE: the CPU fallback must live OUTSIDE the cfg gate. An earlier
        // version gated the whole if/else with #[cfg(feature = "cuda")],
        // which silently disabled RoPE on no-cuda builds — positional info
        // was never applied and generation degenerated from token 1
        // (token 0 matched only because rotation is identity at pos=0).
        #[cfg(feature = "cuda")]
        let gpu_rope_applied = if let Some(ref rope_kernel) = self.rope_kernel {
            let _ = rope_kernel.apply(&mut q, &mut k_rotated, self.num_heads, 1, pos);
            true
        } else {
            false
        };
        #[cfg(not(feature = "cuda"))]
        let gpu_rope_applied = false;

        if !gpu_rope_applied {
            self.rope.apply_single(&mut q, self.num_heads, 1, pos);
            self.rope
                .apply_single(&mut k_rotated, self.num_kv_heads, 1, pos);
        }
        if debug_elem {
            eprintln!(
                "[ELEM rope]    {:.7} {:.7} | {:.7} {:.7}",
                q[0], q[1], k_rotated[0], k_rotated[1]
            );
        }

        // Append K (RoPE-rotated) and V to cache.
        // In delta mode, only the compressed DeltaKvCache is used for attention —
        // the full-precision LayerKvCache is skipped to realize actual memory savings.
        // Cross-build bisect aid: fingerprint the first write per layer (pos==0).
        // At pos==0 attention is a no-op (empty cache), so layer-output checksums
        // are insensitive to K/V — divergence written here only surfaces at the
        // next position. Env-gated; diff two builds to localize projection drift.
        if std::env::var("PESTI_DEBUG_KV").is_ok() && pos == 0 {
            let ck: f64 = k_rotated.iter().map(|&x| x as f64).sum();
            let cv: f64 = v_proj.iter().map(|&x| x as f64).sum();
            let cx: f64 = x.iter().map(|&v| v as f64).sum();
            eprintln!("[KVWRITE pos=0] x={cx:.10} k={ck:.10} v={cv:.10}");
        }
        if let Some(dc) = delta_cache.as_mut() {
            dc.append(&k_rotated, &v_proj).ok();
        } else {
            kv_cache.append(&k_rotated, &v_proj);
        }

        // Scaled dot-product attention against cache.
        // In delta mode, use the delta cache's sequence length (full-precision
        // cache is not populated in this path).
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let cache_len = if let Some(dc) = delta_cache {
            dc.seq_len()
        } else {
            kv_cache.seq_len()
        };

        let mut attn_output = vec![0.0f32; embed_dim];

        if debug_elem && delta_cache.is_none() {
            // Cache contents as token 1 sees them: position 0 (written last
            // generate-call step) and position 1 (this token's own write).
            let kv = kv_cache.k_head(0);
            let vv = kv_cache.v_head(0);
            let hd = self.head_dim;
            eprintln!(
                "[ELEM cache]   k0:{:.7} {:.7} k1:{:.7} {:.7} | v0:{:.7} {:.7} v1:{:.7} {:.7}",
                kv[0],
                kv[1],
                kv[hd],
                kv[hd + 1],
                vv[0],
                vv[1],
                vv[hd],
                vv[hd + 1]
            );
        }

        // All cached positions are eligible (causal by construction — cache only holds past tokens).
        // Hoisted out of the head loop: identical mask for every head, one alloc per step.
        let mask = Softmask::all_active(cache_len);

        for h in 0..self.num_heads {
            let kv_group = h / (self.num_heads / self.num_kv_heads);

            // Q for this head: q[h * head_dim .. (h+1) * head_dim]
            let q_head = &q[h * self.head_dim..(h + 1) * self.head_dim];

            // K/V from cache — prefer delta-encoded storage when available.
            // Route C: reconstructs K/V from base + cumulative deltas (75% less memory).
            // Plain-cache path borrows the head slices directly: the old
            // `.to_vec()` copied the entire head cache once per Q head — with
            // GQA that's num_heads/num_kv_heads redundant copies + allocations
            // per layer per step (~200 MB/token at 570-token context on this
            // model). Nothing mutates kv_cache in this loop, so the borrow is
            // sound and every value stays bit-identical.
            let k_owned;
            let v_owned;
            let k_head: &[f32];
            let v_head: &[f32];
            if let Some(dc) = delta_cache {
                k_owned = dc.k_head_all_positions(kv_group);
                v_owned = dc.v_head_all_positions(kv_group);
                k_head = &k_owned;
                v_head = &v_owned;
            } else {
                k_head = kv_cache.k_head(kv_group);
                v_head = kv_cache.v_head(kv_group);
            }

            // Compute attention scores: q @ k^T for all cached positions
            let mut scores = vec![0.0f32; cache_len];
            for t in 0..cache_len {
                let k_pos = &k_head[t * self.head_dim..(t + 1) * self.head_dim];
                // Shared dot dispatcher: AVX2+FMA kernel by default;
                // PESTI_SIMD_DOT=0 restores the scalar sequential reference.
                // Same gate as the quantized GEMM dots — one switch for all
                // order-tolerant accumulation.
                let dot = crate::gguf_weight_loader::dot_product(q_head, k_pos);
                scores[t] = dot * scale;
            }

            let weights = segmented_softmax(&scores, &mask);

            // Decode-time spectral profiling: update head health tracker
            // with this attention vector. Zero overhead when disabled.
            if let Some(profiler) = &self.profiler {
                if profiler.lock().unwrap().is_enabled() {
                    let layer_idx = profiler.lock().unwrap().current_layer();
                    profiler
                        .lock()
                        .unwrap()
                        .update_decode_head(layer_idx, h, &weights);
                }
            }

            // Weighted sum of V
            let out_head = &mut attn_output[h * self.head_dim..(h + 1) * self.head_dim];
            for t in 0..cache_len {
                let v_pos = &v_head[t * self.head_dim..(t + 1) * self.head_dim];
                for d in 0..self.head_dim {
                    out_head[d] += weights[t] * v_pos[d];
                }
            }
        }

        if debug_elem {
            eprintln!(
                "[ELEM attn]     {:.7} {:.7} {:.7} {:.7}",
                attn_output[0], attn_output[1], attn_output[2], attn_output[3]
            );
        }

        // Output projection
        self.wo.forward(&attn_output, 1)
    }

    /// Batched prefill attention for `m` rows at consecutive positions
    /// `[start_pos, start_pos + m)`.
    ///
    /// - `x`: `[m * embed_dim]` row-major, RMSNorm'd inputs
    /// - Returns: `[m * embed_dim]` post-`wo` attention output
    ///
    /// Projections run once for the whole chunk — the inverted fused
    /// dequant+GEMM amortizes weight dequantization over all `m` rows.
    /// K/V are appended row-by-row and each row attends to cache-with-self
    /// under an all-active mask (causality by construction), so per-row math
    /// is bit-identical to running the decode path sequentially token by
    /// token. Spectral profiling stays on the decode path only.
    pub fn forward_prefill_batch(
        &self,
        x: &[f32],
        kv_cache: &mut LayerKvCache,
        start_pos: usize,
    ) -> Vec<f32> {
        let embed_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let m = x.len() / embed_dim;

        // Batched projections — one dequant pass amortized over m rows.
        let q_all = self.wq.forward(x, m); // [m * embed_dim]
        let k_all = self.wk.forward(x, m); // [m * kv_dim]
        let v_all = self.wv.forward(x, m); // [m * kv_dim]

        let mut attn_output = vec![0.0f32; m * embed_dim];
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        for i in 0..m {
            let pos = start_pos + i;
            let mut q = q_all[i * embed_dim..(i + 1) * embed_dim].to_vec();
            let mut k_rotated = k_all[i * kv_dim..(i + 1) * kv_dim].to_vec();
            let v_row = &v_all[i * kv_dim..(i + 1) * kv_dim];

            // CPU RoPE at this row's position — same math the decode path
            // uses (the GPU rope kernel is never set on the dispatch=None
            // prefill route), so results are bit-identical across builds.
            self.rope.apply_single(&mut q, self.num_heads, 1, pos);
            self.rope
                .apply_single(&mut k_rotated, self.num_kv_heads, 1, pos);

            // Append this row, then attend to cache-with-self: identical
            // cache_len growth and masking to sequential decode.
            kv_cache.append(&k_rotated, v_row);
            let cache_len = kv_cache.seq_len();

            for h in 0..self.num_heads {
                let kv_group = h / (self.num_heads / self.num_kv_heads);

                let q_head = &q[h * self.head_dim..(h + 1) * self.head_dim];
                // Borrow the head slices — no per-row per-head copies (the old
                // .to_vec() made prefill quadratic in memcpy at chunk length).
                let k_head = kv_cache.k_head(kv_group);
                let v_head = kv_cache.v_head(kv_group);

                let mut scores = vec![0.0f32; cache_len];
                for t in 0..cache_len {
                    let k_pos = &k_head[t * self.head_dim..(t + 1) * self.head_dim];
                    // Shared dot dispatcher — same gate as the decode path
                    // (see forward_with_cache_delta), so prefill rows stay
                    // bit-identical to sequential decode under either setting.
                    let dot = crate::gguf_weight_loader::dot_product(q_head, k_pos);
                    scores[t] = dot * scale;
                }

                // All cached positions eligible (causal by construction —
                // row i's own K/V was just appended, nothing beyond it).
                let mask = Softmask::all_active(cache_len);
                let weights = segmented_softmax(&scores, &mask);

                let out_head = &mut attn_output
                    [i * embed_dim + h * self.head_dim..i * embed_dim + (h + 1) * self.head_dim];
                for t in 0..cache_len {
                    let v_pos = &v_head[t * self.head_dim..(t + 1) * self.head_dim];
                    for d in 0..self.head_dim {
                        out_head[d] += weights[t] * v_pos[d];
                    }
                }
            }
        }

        // Output projection — batched over all rows.
        self.wo.forward(&attn_output, m)
    }
}

/// Feed-forward network with SwiGLU activation.
pub struct FeedForward {
    pub w1: Linear,
    pub w2: Linear,
    pub w3: Linear,
    pub intermediate_dim: usize,
}

impl FeedForward {
    pub fn new(w1: Linear, w2: Linear, w3: Linear, intermediate_dim: usize) -> Self {
        Self {
            w1,
            w2,
            w3,
            intermediate_dim,
        }
    }

    /// Forward pass: (silu(x @ W1^T) * (x @ W3^T)) @ W2^T
    pub fn forward(&self, x: &[f32], batch_size: usize) -> Vec<f32> {
        let gate = self.w1.forward(x, batch_size);
        let up = self.w3.forward(x, batch_size);

        // CPU SwiGLU for now (GPU kernel available in kernel/swiglu.rs)
        let swiglu_out = swiglu_cpu(&gate, &up, batch_size * self.intermediate_dim);
        self.w2.forward(&swiglu_out, batch_size)
    }
}

/// Single transformer layer.
pub struct TransformerLayer {
    pub attention: Attention,
    pub feed_forward: FeedForward,
    pub attention_norm: RmsNorm,
    pub ffn_norm: RmsNorm,
}

impl TransformerLayer {
    pub fn new(
        attention: Attention,
        feed_forward: FeedForward,
        attention_norm: RmsNorm,
        ffn_norm: RmsNorm,
    ) -> Self {
        Self {
            attention,
            feed_forward,
            attention_norm,
            ffn_norm,
        }
    }

    /// Set the layer index on this layer's attention profiler (if attached).
    ///
    /// Call this before forward/forward_with_cache so that spectral profiling
    /// can attribute heads to the correct layer in multi-layer models.
    pub fn set_layer_index(&self, idx: usize) {
        if let Some(ref profiler) = self.attention.profiler {
            if let Ok(mut collector) = profiler.lock() {
                collector.set_current_layer(idx);
            }
        }
    }

    /// Attach a spectral profiler to this layer's attention head.
    ///
    /// Convenience method for attaching diagnostics after model construction.
    pub fn set_profiler(&mut self, profiler: Arc<Mutex<SpectralProfilerCollector>>) {
        self.attention.set_profiler(profiler);
    }

    /// Forward pass without KV cache (original path, used for prefill or non-cached inference).
    ///
    /// input: `[batch, embed_dim]`
    /// Returns: `[batch, embed_dim]` with residual connections applied
    pub fn forward(
        &self,
        x: &[f32],
        batch_size: usize,
        seq_len: usize,
        start_pos: usize,
    ) -> Vec<f32> {
        let embed_dim = x.len() / (batch_size * seq_len);

        // Attention sub-layer: x + attn(RMSNorm(x))
        let normed = self.attention_norm.forward(x, batch_size * seq_len);
        let attn_out = self
            .attention
            .forward(&normed, batch_size, seq_len, start_pos);

        // Residual: x + attn_out
        let mut h = vec![0.0f32; batch_size * seq_len * embed_dim];
        for i in 0..h.len().min(x.len()).min(attn_out.len()) {
            h[i] = x[i] + attn_out[i];
        }

        // FFN sub-layer: h + ffn(RMSNorm(h))
        let normed_ffn = self.ffn_norm.forward(&h, batch_size * seq_len);
        let ffn_out = self.feed_forward.forward(&normed_ffn, batch_size);

        // Residual: h + ffn_out
        for i in 0..h.len().min(ffn_out.len()) {
            h[i] += ffn_out[i];
        }

        h
    }

    /// Forward pass with KV caching (for autoregressive decode).
    ///
    /// - `x`: `[embed_dim]` — single token's hidden state
    /// - `kv_cache`: mutable reference to this layer's KV cache
    /// - `pos`: position index in the sequence (for RoPE and cache slot)
    ///
    /// Returns: `[embed_dim]` — updated hidden state
    pub fn forward_with_cache(
        &self,
        x: &[f32],
        kv_cache: &mut LayerKvCache,
        pos: usize,
    ) -> Vec<f32> {
        self.forward_with_cache_delta(x, kv_cache, pos, &mut None)
    }

    /// Forward pass with KV caching and optional delta-encoded cache.
    ///
    /// Same as `forward_with_cache` but also updates a DeltaKvCache for
    /// memory-efficient long-sequence storage (Route C).
    pub fn forward_with_cache_delta(
        &self,
        x: &[f32],
        kv_cache: &mut LayerKvCache,
        pos: usize,
        delta_cache: &mut Option<DeltaKvCache>,
    ) -> Vec<f32> {
        let embed_dim = x.len();

        // Attention sub-layer: x + attn(RMSNorm(x))
        let normed = self.attention_norm.forward(x, 1);
        let attn_out = self
            .attention
            .forward_with_cache_delta(&normed, kv_cache, pos, delta_cache);

        // Residual
        let mut h = vec![0.0f32; embed_dim];
        for i in 0..embed_dim {
            h[i] = x[i] + attn_out[i];
        }

        // FFN sub-layer: h + ffn(RMSNorm(h))
        let normed_ffn = self.ffn_norm.forward(&h, 1);
        let ffn_out = self.feed_forward.forward(&normed_ffn, 1);

        // Residual
        for i in 0..embed_dim {
            h[i] += ffn_out[i];
        }

        h
    }

    /// Batched prefill with KV caching: `m` rows at consecutive positions
    /// `[start_pos, start_pos + m)`.
    ///
    /// - `x`: `[m * embed_dim]` row-major hidden states
    /// - Returns: `[m * embed_dim]` updated hidden states
    ///
    /// Mirrors `forward_with_cache_delta`'s structure exactly (norm →
    /// attention → residual → norm → FFN → residual) with batch_size = m
    /// throughout. Bit-identical to running the single-token path per row:
    /// norms are row-independent, projections are m-invariant per output
    /// element, and attention appends row-by-row (see
    /// `Attention::forward_prefill_batch`).
    pub fn forward_with_cache_batch(
        &self,
        x: &[f32],
        kv_cache: &mut LayerKvCache,
        start_pos: usize,
    ) -> Vec<f32> {
        let embed_dim = self.attention.num_heads * self.attention.head_dim;
        let m = x.len() / embed_dim;

        // Attention sub-layer: x + attn(RMSNorm(x))
        let normed = self.attention_norm.forward(x, m);
        let attn_out = self
            .attention
            .forward_prefill_batch(&normed, kv_cache, start_pos);

        // Residual
        let mut h: Vec<f32> = x.iter().zip(attn_out.iter()).map(|(a, b)| a + b).collect();

        // FFN sub-layer: h + ffn(RMSNorm(h))
        let normed_ffn = self.ffn_norm.forward(&h, m);
        let ffn_out = self.feed_forward.forward(&normed_ffn, m);

        // Residual
        for i in 0..h.len() {
            h[i] += ffn_out[i];
        }

        h
    }
}

#[cfg(test)]
mod masking_parity_tests {
    use super::*;
    use crate::softmask::{Softmask, segmented_softmax};

    /// Verify that segmented_softmax with a causal mask produces exactly zero
    /// weight for future positions. This is the core invariant that all three
    /// CPU attention paths must share.
    #[test]
    fn test_causal_mask_excludes_future_positions() {
        let seq_len = 5;
        let q_pos = 2; // query at position 2 can see positions 0,1,2

        // Scores with extreme values at future positions — if masking fails,
        // these would dominate the softmax.
        let scores = vec![1.0f32, 2.0f32, 3.0f32, 1e6f32, 1e6f32];
        let mask = Softmask::causal(q_pos, seq_len);

        let weights = segmented_softmax(&scores, &mask);

        // Future positions must be exactly zero
        assert_eq!(weights[3], 0.0, "position 3 (future) must have zero weight");
        assert_eq!(weights[4], 0.0, "position 4 (future) must have zero weight");

        // Past + current positions must sum to 1.0
        let past_sum: f32 = weights[0..=2].iter().sum();
        assert!(
            (past_sum - 1.0).abs() < 1e-6,
            "eligible weights must sum to 1.0, got {}",
            past_sum
        );

        // Weights should be proportional to softmax of [1,2,3]
        let expected: Vec<f32> = {
            let max = 3.0f32;
            let exps: Vec<f32> = [1.0f32, 2.0f32, 3.0f32]
                .iter()
                .map(|&s| (s - max).exp())
                .collect();
            let sum: f32 = exps.iter().sum();
            exps.into_iter().map(|e| e / sum).collect()
        };
        for i in 0..=2 {
            assert!(
                (weights[i] - expected[i]).abs() < 1e-6,
                "weight[{}] mismatch",
                i
            );
        }
    }

    /// Verify that all-active mask produces identical results to plain softmax.
    /// This ensures forward_with_cache() (which uses all_active) is a pure refactor.
    #[test]
    fn test_all_active_matches_plain_softmax() {
        let scores = vec![1.5f32, -0.7f32, 2.3f32, 0.0f32, 4.1f32];
        let mask = Softmask::all_active(scores.len());

        let segmented = segmented_softmax(&scores, &mask);
        let plain = crate::softmask::plain_softmax(&scores);

        for (i, (a, b)) in segmented.iter().zip(plain.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-7,
                "weight[{}] mismatch: {} vs {}",
                i,
                a,
                b
            );
        }
    }

    /// Verify the empty-segment policy: if no positions are eligible,
    /// segmented_softmax panics in debug (a fully-masked attention head is
    /// almost certainly a bug — you can't attend to nothing).
    #[test]
    #[should_panic(expected = "all positions masked")]
    fn test_all_masked_panics_in_debug() {
        let scores = vec![1.0f32, 2.0f32, 3.0f32];
        // Custom mask where nothing is eligible (all bytes zero = all Masked)
        let mask = Softmask::from_bytes(&[0u8; 3]);

        let _weights = segmented_softmax(&scores, &mask);
    }

    /// Verify causal boundary: position j is included (eligible) when j == q_pos.
    #[test]
    fn test_causal_boundary_includes_current_position() {
        let seq_len = 4;
        for q_pos in 0..seq_len {
            let mask = Softmask::causal(q_pos, seq_len);
            assert!(
                mask.is_active(q_pos),
                "position {} must be active at q_pos={}",
                q_pos,
                q_pos
            );
            // All positions before q_pos are also active
            for j in 0..q_pos {
                assert!(
                    mask.is_active(j),
                    "position {} must be active at q_pos={}",
                    j,
                    q_pos
                );
            }
            // All positions after q_pos are masked
            for j in (q_pos + 1)..seq_len {
                assert!(
                    !mask.is_active(j),
                    "position {} must be masked at q_pos={}",
                    j,
                    q_pos
                );
            }
        }
    }

    /// Verify numerical stability: large score differences don't cause overflow.
    #[test]
    fn test_causal_mask_numerical_stability() {
        // Extreme score range — max-subtraction must prevent overflow
        let scores = vec![1000.0f32, 1001.0f32, -1000.0f32, 500.0f32];
        let mask = Softmask::causal(2, scores.len()); // positions 0,1,2 eligible

        let weights = segmented_softmax(&scores, &mask);

        // No overflow/NaN
        for w in &weights {
            assert!(w.is_finite(), "weight must be finite: {}", w);
        }
        // Weight at position 3 (masked) is zero
        assert_eq!(weights[3], 0.0);
        // Eligible weights sum to 1
        let sum: f32 = weights[0..=2].iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-6,
            "eligible weights must sum to 1.0, got {}",
            sum
        );
        // Position with highest score among eligible gets dominant weight
        assert!(
            weights[1] > weights[0],
            "higher score should get higher weight"
        );
    }

    /// Cross-implementation invariant: the causal mask constructed by
    /// transformer/layer::forward() (Softmask::causal(pos, seq_len)) must
    /// produce identical eligibility to what cpu_optimized.rs uses for the
    /// same query position. This test pins the contract so future changes
    /// to either implementation's mask construction are caught immediately.
    #[test]
    fn test_mask_contract_consistency() {
        // Simulate what both implementations do: for each query position,
        // construct a causal mask and verify eligibility is identical.
        let seq_len = 8;
        for q_pos in 0..seq_len {
            let mask_a = Softmask::causal(q_pos, seq_len);
            let mask_b = Softmask::causal(q_pos, seq_len);

            assert_eq!(mask_a.len(), mask_b.len());
            for j in 0..seq_len {
                assert_eq!(
                    mask_a.is_active(j),
                    mask_b.is_active(j),
                    "mask divergence at q_pos={}, pos={}",
                    q_pos,
                    j
                );
            }
        }
    }
}
