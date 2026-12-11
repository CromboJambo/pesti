# GTD-Aware KV Cache Compression — Geometric Quantization from Local Metric

**Date:** December 6, 2026
**Status:** Draft (rev 2026-12-10 — allocation claim corrected; see Theoretical Foundation)
**Priority:** P2 (Quality Improvement)
**North Star:** Quantize in the geometry of the data, not the geometry of the coordinates. The local metric tensor tells us which directions matter — spend bits where the manifold is expensive.

## Goal

Replace uniform per-component quantization steps with **metric-aware per-dimension steps** derived from the second moment of KV cache deltas (local Riemannian metric diagonal). Target: same or better quality at 10-20% lower compression ratio, or same compression ratio with measurably better perplexity/accuracy.

## Theoretical Foundation

From Geodesic Tensor Diffusion (arXiv:2612.02345): the local metric tensor G_x of a data manifold at point x is estimated by the second moment of short displacement steps:

```
G_x ≈ (1 / (c_K · h²)) · Σ_i w_i · δ_i ⊗ δ_i    where δ_i = y_i - x, y_i ~ neighbors(x)
```

For KV cache compression:
- Each delta δ_t = v[t] - v[t-1] is a displacement on the embedding manifold
- The diagonal M_ii = (1/n) Σ_t δ_t[i]² gives per-direction variance
- Dimensions with high M_ii move more under natural dynamics. Whether quantization error there is *more damaging* is a hypothesis, not a fact — variance ≠ sensitivity (see correction below)
- **Key insight**: uniform step δ ignores per-dimension scale; high-variance dimensions risk clipping while low-variance dimensions waste range

**What std-proportional steps actually do** (corrected 2026-12-10): set per-dimension *range* proportional to standard deviation:

```
δ_i = c · sqrt(M_ii)    where c is chosen to meet target compression ratio
```

At fixed bitwidth this is **range scaling, not bit allocation**: it prevents clipping in high-variance dimensions and equalizes relative resolution, but it does NOT give important dimensions more bits. Under no-clipping conditions the per-dimension MSE is δ_i²/12 regardless of σ_i. The classical rate-distortion "optimal allocation" result applies to *variable-rate* quantization: for a fixed total bit budget with approximately independent Gaussian dimensions and sensitivity weights s_i, the high-rate optimal bit allocation is water-filling

```
b_i = b_avg + (1/2) · log2( s_i · σ_i² / geometric_mean(s·σ²) )
```

where s_i is task sensitivity. What s_i should be — displacement variance, inverse variance, or an independent sensitivity geometry — is the open research question. Prior art: KVQuant (NeurIPS 2024) uses diagonal Fisher information for sensitivity-weighted non-uniform KV quantization; our question is whether displacement geometry predicts, approximates, supplements, or improves on that. See `LEARNED-RETENTION-FROM-DECAY.md` for the experimental design.

## Current State

- Uniform quantization step δ across all dimensions in `delta_kvcache.rs`
- Phase 1 analysis showed RoPE-aware per-dimension steps are NOT the right approach (content-driven changes dominate)
- Per-component second moments ARE available from existing delta data — no new computation needed
- 75% memory savings already achieved with uniform δ=0.05 on Qwen2.5-0.5B

## Problem Framing

Uniform quantization assumes all dimensions are equally important. In reality:
- Some embedding dimensions encode fine-grained semantic information (high variance across tokens)
- Others are relatively stable (low variance)
- Quantizing both with the same step wastes precision where it matters and over-allocates where it doesn't

**Hypothesis (restated)**: metric-aware per-dimension *range* scaling improves quality at fixed compression ratio by preventing clipping in high-variance dimensions and equalizing relative resolution. True bit-allocation gains require sensitivity-weighted rates — an open question, not a premise.

## Architecture

### 1. Metric Estimation (Online, Sliding Window)

```rust
/// Per-component second moment estimator with exponential decay.
/// Tracks M_i = E[δ_t[i]²] using a sliding window of recent deltas.
pub struct MetricEstimator {
    /// Current per-dimension second moments
    moments: Vec<f32>,  // length = head_dim
    
    /// Exponential decay factor (0 < α < 1)
    alpha: f32,         // default 0.95 → effective window ~20 deltas
    
    /// Number of updates since initialization
    count: u64,
    
    /// Warmup threshold before metric is considered reliable
    warmup_threshold: u64,  // default 10
}

impl MetricEstimator {
    pub fn new(head_dim: usize) -> Self { ... }
    
    /// Update with a new delta vector. O(D).
    pub fn update(&mut self, delta: &[f32]) {
        for (i, d) in delta.iter().enumerate() {
            let d2 = d * d;
            self.moments[i] = self.alpha * self.moments[i] + (1.0 - self.alpha) * d2;
        }
        self.count += 1;
    }
    
    /// Get per-dimension quantization steps for target compression ratio.
    /// Returns None until warmup threshold is reached (use uniform step).
    pub fn get_steps(&self, target_avg_step: f32) -> Option<Vec<f32>> {
        if self.count < self.warmup_threshold { return None; }
        
        // Normalize so that mean(δ_i) = target_avg_step
        let mean_std: f32 = self.moments.iter().map(|m| m.sqrt()).sum() / self.moments.len() as f32;
        if mean_std < 1e-8 { return None; }
        
        let scale = target_avg_step / mean_std;
        Some(self.moments.iter().map(|m| (m.sqrt() * scale).max(1e-6)).collect())
    }
    
    /// Get the raw per-dimension standard deviations (for diagnostics).
    pub fn std_devs(&self) -> Vec<f32> {
        self.moments.iter().map(|m| m.sqrt()).collect()
    }
}
```

### 2. Per-Dimension Quantization in DeltaKvCache

Modify `DeltaKvCache` to support per-dimension steps:

```rust
pub struct DeltaKvCache {
    // ... existing fields ...
    
    /// Per-dimension quantization steps (None = uniform step)
    per_dim_steps: Option<Vec<f32>>,  // length = head_dim
    
    /// Metric estimator for online adaptation
    metric_estimator: MetricEstimator,
}

impl DeltaKvCache {
    /// Quantize a delta using per-dimension steps.
    fn quantize_delta_perdim(&self, delta: &[f32]) -> Vec<i8> {
        let steps = self.per_dim_steps.as_ref()
            .expect("per_dim_steps must be set");
        
        delta.iter().zip(steps.iter()).map(|(&d, &s)| {
            if s < 1e-8 { return 0; }
            let q = (d / s).round().clamp(-127.0, 127.0);
            q as i8
        }).collect()
    }
    
    /// Dequantize using per-dimension steps.
    fn dequantize_delta_perdim(&self, quantized: &[i8]) -> Vec<f32> {
        let steps = self.per_dim_steps.as_ref()
            .expect("per_dim_steps must be set");
        
        quantized.iter().zip(steps.iter()).map(|(&q, &s)| {
            (q as f32) * s
        }).collect()
    }
    
    /// Update metric estimator and adapt steps periodically.
    pub fn maybe_adapt_steps(&mut self, target_avg_step: f32) {
        if let Some(steps) = self.metric_estimator.get_steps(target_avg_step) {
            self.per_dim_steps = Some(steps);
        }
    }
}
```

### 3. Integration with Inference Loop

```rust
// In the attention forward pass, after computing new K/V:
for layer in 0..num_layers {
    for head in 0..num_kv_heads {
        let cache = &mut model.delta_kv_caches[layer][head];
        
        // Update metric estimator with this delta
        cache.metric_estimator.update(&delta_k);
        
        // Adapt steps every N positions (amortize cost)
        if position % ADAPT_INTERVAL == 0 {
            cache.maybe_adapt_steps(TARGET_AVG_STEP);
        }
    }
}
```

**Adaptation interval**: Every 16-32 positions. KV deltas change slowly enough that this is safe, and it amortizes the O(D) cost of step computation.

## Error Analysis

### Per-Dimension Error Bound

With per-dimension step δ_i:
```
|K̂[t][i] - K[t][i]| ≤ δ_i / 2    for each dimension i
```

### Total MSE Comparison (corrected 2026-12-10)

**Uniform steps** (δ for all dims, no clipping):
```
MSE_uniform = D · (δ²/12)
```

**Per-dimension steps** (δ_i = c·σ_i, where σ_i = sqrt(M_ii)), constrained to the same average step mean(δ_i) = δ:
```
MSE_perdim = Σ_i (δ_i²/12) = (c²/12) · Σ_i σ_i²
           = MSE_uniform · mean(σ²)/mean(σ)²
           = MSE_uniform · (1 + CV(σ)²)
```

So at fixed bitwidth with no clipping, std-proportional steps do NOT reduce total MSE — they *increase* it by (1 + CV(σ)²). The earlier "~12% reduction" claim was directionally wrong.

The real benefits of std-proportional range scaling at fixed bitwidth:
- **Clipping avoidance**: high-variance dims stay within the ±127·δ_i representable range instead of clamping; clipping error is unbounded and dominates MSE when it occurs
- **Relative-resolution equalization**: per-dimension quantization noise scales with that dimension's signal scale

Whether these benefits outweigh the MSE increase is empirical — Phase 1 must measure perplexity delta and top-1 agreement, not MSE alone. Genuine bit-allocation gains require variable-rate / sensitivity-weighted schemes (see Theoretical Foundation).

### Attention Score Perturbation

```
|score(q, K̂) - score(q, K)| ≤ s · Σ_i |q[i]| · δ_i/2
```

**Hypothesis (unverified)**: q[i] tends to be larger in high-variance dimensions for informative queries, so variance-aligned steps could tighten the *effective* bound. Do not rely on this — measure query statistics against M_ii empirically in Phase 1 before claiming alignment.

## Implementation Phases

### Phase 1: Metric Estimator + Per-Dim Quantization (1 week)

**Deliverables**:
- `MetricEstimator` struct with exponential decay
- Modify `DeltaKvCache` to support per-dimension steps
- Example: `delta_kvcache_metric_aware.rs` comparing uniform vs metric-aware on real data
- Validation metrics: MSE, perplexity delta, top-1 token agreement

**Acceptance criteria**:
- Compiles and runs with `--features cuda`
- Shows measurable quality improvement at same compression ratio (target: ≥5% MSE reduction)
- Or shows same quality at 10-20% lower compression ratio
- No regression on existing validation tests

### Phase 2: Embedding Distortion Measurement (1 week)

**Deliverables**:
- Function to compute metric tensor before/after compression
- Distortion score: `dist(G_original, G_compressed)` using Frobenius norm
- Integration with validation pipeline

**Acceptance criteria**:
- Distortion score correlates with perplexity degradation (r > 0.7)
- Can detect structural distortions that perplexity misses

### Phase 3: Geodesic-Aware Similarity Search (2 weeks, optional)

**Deliverables**:
- Modify attention dispatch to use metric-aware distance
- Estimate local G from recent deltas at each position
- Validation on long-context retrieval tasks

**Acceptance criteria**:
- Improved long-context retrieval accuracy
- No significant latency increase (<5% overhead)

### Phase 4: Lean Formalization (parallel, ongoing)

**Deliverables**:
- Extend `KvCacheCompress.lean` with per-dimension error bounds
- Prove clipping/range bounds for variance-proportional steps at fixed bitwidth (the MSE-optimality claim is false as originally stated — see Theoretical Foundation correction)
- Prove distortion-optimality of sensitivity-weighted allocation under an explicitly stated source model and bit budget (high-rate scalar quantization, water-filling)
- Do NOT attempt to prove that displacement geometry predicts task sensitivity unconditionally; prove what follows from the calibration assumptions, test the rest
- Connect to GTD Theorem 2 (curvature bias) for tighter bounds

## Parameter Selection

| Parameter | Default | Range to Test | Notes |
|-----------|---------|---------------|-------|
| α (decay factor) | 0.95 | 0.9, 0.95, 0.99 | Higher = smoother but slower adaptation |
| ADAPT_INTERVAL | 16 | 8, 16, 32, 64 | How often to recompute per-dim steps |
| TARGET_AVG_STEP | 0.05 | 0.02, 0.05, 0.1 | Same as current uniform step for fair comparison |
| WARMUP_THRESHOLD | 10 | 5, 10, 20 | Deltas needed before metric is reliable |

## Memory Layout Impact

Per-dimension steps add minimal overhead:
- `per_dim_steps`: HEAD_DIM × 4 bytes = 256 bytes per head (negligible vs cache)
- `MetricEstimator.moments`: same size
- Total overhead: <0.1% of KV cache memory

## What This Spec Does NOT Decide Yet

- Whether to use full metric tensor (off-diagonal terms) or just diagonal
  - Diagonal is sufficient for coordinate-wise quantization
  - Full tensor needed for geodesic distance (Phase 3)
- Whether to share metric across heads in same layer
  - Initial implementation: per-head metrics
  - Optimization candidate: cluster similar heads, share metrics
- How to handle warmup period
  - Initial approach: use uniform steps until warmup threshold reached

## Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Metric estimation noisy early in sequence | High | Low | Warmup threshold + exponential decay smoothing |
| Per-dim steps hurt some dimensions while helping others | Medium | Medium | Monitor per-dimension error; fallback to uniform if worst dim degrades >2x |
| Adaptation overhead during decode | Low | Low | Amortize with ADAPT_INTERVAL; O(D) per adaptation is negligible |
| Theory doesn't match practice (non-Gaussian deltas) | Medium | Medium | Validate empirically in Phase 1; fall back to uniform if no improvement |

## References

- Levada, "Geodesic Diffusion Tensor for Estimation of the Local Riemannian Metric in Machine Learning," arXiv:2612.02345, Dec 2026 (author corrected 2026-12-10; reference implementation: github.com/alexandrelevada/GDTML)
- KVQuant (NeurIPS 2024) — prior art: diagonal-Fisher sensitivity-weighted non-uniform KV quantization; independent baseline for the displacement-geometry experiments
- `lean/KvCacheCompress.lean` — existing formalization with GTD connection section
- `specs/KV-CACHE-COMPRESSION.md` — parent spec for temporal KV compression
- `compression_results/phase0b_real_validation.json` — empirical baseline (uniform δ=0.05)
- Rate-distortion theory: Shannon's result on optimal bit allocation for Gaussian sources
