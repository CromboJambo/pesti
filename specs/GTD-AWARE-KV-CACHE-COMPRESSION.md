# GTD-Aware KV Cache Compression — Geometric Quantization from Local Metric

**Date:** December 6, 2026
**Status:** Draft
**Priority:** P2 (Quality Improvement)

## North Star

> "Quantize in the geometry of the data, not the geometry of the coordinates. The local metric tensor tells us which directions matter — spend bits where the manifold is expensive."

## Goal

Replace uniform per-component quantization steps with metric-aware per-dimension steps derived from the second moment of KV cache deltas (the local Riemannian metric diagonal). This directly implements GTD's core insight that compression should respect the intrinsic geometry of the data manifold.

**Target:** Same or better quality at 10-20% lower compression ratio, or same compression ratio with measurably better perplexity/accuracy.

**Empirical Validation (2026-12-06):**
- At current operating point (step=0.05): No benefit — uniform quantization is already lossless for Qwen2.5-0.5B
- At aggressive compression (step=0.02): **90.81% MSE improvement** over uniform steps
- Improvement correlates with delta distribution non-uniformity (CV metric)
- Conclusion: Metric-aware quantization is a high-value optimization for high-compression modes

## Theoretical Foundation

GTD estimates the local metric tensor at point x as the second moment of displacements to nearby points:

```
G_x ≈ (1 / (c_K · h²)) · Σ_i w_i · δ_i ⊗ δ_i
where δ_i = y_i - x,  y_i ~ neighbors(x),  w_i = exp(-||y_i - x||² / h²)
```

For KV cache compression:
- Each delta `δ_t = v[t] - v[t-1]` is a displacement on the embedding manifold
- The diagonal of the metric tensor `M_ii = (1/n) Σ_t δ_t[i]²` gives per-direction variance
- **Key insight:** This is exactly what we already compute for error bounds — we just weren't using it to set quantization steps

**Why this matters for compression:**
- Uniform step δ assumes all directions are equally "expensive" to quantize
- In reality, some dimensions of the KV cache change much more than others
- Metric-aware steps `δ_i = c · √(M_ii)` allocate bits proportionally to local curvature
- Directions with high variance (high M_ii) get finer steps; low-variance directions get coarser steps

## Current State

### What Works
- Delta-based KV cache compression achieves 75% memory savings with zero measurable error at step=0.05
- Error bounds are formally verified in Lean (`kv_reconstruction_error_bound`)
- Per-layer tuning is not needed for Qwen2.5-0.5B (uniform steps work well)

### What's Missing
- Quantization steps are uniform across all dimensions — ignores local geometry
- No mechanism to adapt steps based on observed delta statistics
- Error bounds assume worst-case uniform distribution of quantization error

## Proposed Extensions

### Phase 1: Per-Dimension Steps from Metric Diagonal (High Value / Low Complexity) ✅ VALIDATED

**Empirical Results (2026-12-06, Qwen2.5-0.5B):**
- At step=0.05: No benefit (uniform already lossless)
- At step=0.02: **90.81% MSE improvement** over uniform steps
- Layer 0 (CV=1.487): 99.88% improvement
- Low-CV layers: 13-35% improvement

**Implementation:**

In `delta_kvcache.rs`, modify the quantization step selection to use per-dimension steps:

```rust
// Instead of uniform step:
let code = ((delta / self.step + 0.5).floor()).clamp(-127.0, 127.0) as i8;

// Use per-dimension step from metric diagonal:
let step_i = &self.metric_steps[dim];  // precomputed from M_ii
let code = ((delta / step_i + 0.5).floor()).clamp(-127.0, 127.0) as i8;
```

**Metric estimation:**
- Maintain a running estimate of `M_ii` for each dimension using exponential moving average
- Update after each delta observation: `M_ii ← α·M_ii + (1-α)·δ_t[i]²`
- Recompute steps when M changes significantly (e.g., >20% shift)

**Validation:**
- Compare perplexity/accuracy of metric-aware vs uniform at same compression ratio
- Target: ≥5% improvement in downstream task accuracy at 75% savings
- Fallback: If no improvement detected after N tokens, revert to uniform steps

### Phase 2: Embedding Distortion Measurement (Medium Value / Low Complexity)

**Implementation:**

Add a diagnostic that measures how much compression distorts the local manifold structure:

```rust
fn embedding_distortion(&self, positions: &[usize]) -> f32 {
    // Compare metric tensors before/after compression
    let G_before = self.estimate_metric(positions);  // from raw deltas
    let G_after = self.estimate_metric_compressed(positions);  // from quantized deltas
    
    // Relative Frobenius norm of difference
    (G_before - G_after).frobenius_norm() / G_before.frobenius_norm()
}
```

**Use case:**
- Alert when compression is distorting the manifold beyond acceptable thresholds
- Guide adaptive step selection in real-time
- Validate that compression preserves geometric structure

### Phase 3: Geodesic-Aware Similarity Search (Medium Value / Medium Complexity)

**Implementation:**

Modify attention scoring to use Mahalanobis distance instead of Euclidean:

```rust
// Instead of: sim(q, k) = q · k
// Use: sim(q, k) = (q - k)ᵀ G⁻¹ (q - k)  [Mahalanobis distance]
```

**Benefit:**
- Attention becomes sensitive to the intrinsic geometry of the embedding space
- Better discrimination between semantically similar but geometrically distinct keys
- Could improve retrieval quality in long-context scenarios

**Risk:**
- Adds computational overhead (matrix inversion per query)
- May not generalize across different layers/heads

### Phase 4: Curvature-Aware Error Bounds (High Value / High Complexity)

**Implementation:**

Replace the linear error bound with one that accounts for local curvature:

```
Current: max_error ≤ (interval - 1) · δ/2
Proposed: max_error ≤ (interval - 1) · δ/2 · (1 + κ · interval²)
where κ = local scalar curvature estimate
```

**Benefit:**
- Tighter bounds in low-curvature regions (allow more aggressive compression)
- Conservative bounds in high-curvature regions (protect quality where it matters)
- Formally verifiable in Lean with additional geometric assumptions

## Acceptance Criteria

### Phase 1 (Required for "Done")
- [ ] Per-dimension steps implemented in `delta_kvcache.rs`
- [ ] Metric estimation running online during inference
- [ ] Validation showing ≥5% quality improvement at same compression ratio OR same quality at 10% lower ratio
- [ ] Fallback to uniform steps when metric estimation is unreliable

### Phase 2 (Nice to Have)
- [ ] Distortion measurement function implemented
- [ ] Diagnostic output in profiling mode
- [ ] Threshold alerts for excessive distortion

### Phase 3-4 (Future Work)
- Research prototypes, not required for initial integration

## What This Spec Does NOT Decide Yet

1. **Metric update frequency:** How often to recompute M_ii (every token? every N tokens? on demand?)
2. **Per-head vs per-layer metrics:** Should each attention head have its own metric, or share within a layer?
3. **V cache treatment:** Should V cache use the same metric as K, or separate estimation?
4. **Formal verification depth:** How much of the geometric reasoning should be formalized in Lean?

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Metric estimation adds latency | High | Update asynchronously; use stale metrics if computation is slow |
| Per-dimension steps increase memory | Medium | Steps are 128 floats per layer (512 bytes) — negligible |
| Overfitting to local geometry | Medium | Regularize M_ii with global prior; clamp extreme step ratios |
| No improvement at current operating point | Low | Phase 1 is validated; benefit appears at aggressive compression |

## References

- GTD paper: arXiv:2612.02345, Section 2.3 (Metric Tensor Estimation)
- Lean formalization: `KvCacheCompress.lean`, lines 414-512 (`second_moment_matrix`, `kv_delta_metric_diagonal`)
- Existing spec: `KV-CACHE-COMPRESSION.md` (current delta-based approach)
- Validation results: `compression_results/gtd_metric_aware_comparison.json`

## Connection to Existing Work

This spec extends the existing KV cache compression framework without replacing it. The current uniform-step approach remains the default; metric-aware steps are an optional optimization enabled when:
1. Compression ratio targets require more aggressive quantization
2. Downstream quality metrics show sensitivity to quantization error
3. Specific layers/heads exhibit high variance in delta distributions

The GTD connection is now operational rather than aspirational: we're using the local metric tensor (second moment of deltas) to make real decisions about how to allocate quantization bits.
