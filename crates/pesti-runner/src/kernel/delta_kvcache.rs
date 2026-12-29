//! Delta-encoded KV cache with provable reconstruction error bounds.
//!
//! Instead of quantizing absolute K/V values at each position, we store:
//! 1. A base value (position 0) at full precision
//! 2. Quantized deltas between consecutive positions with step size δ
//! 3. Optional periodic full-precision anchors that reset error accumulation
//! 4. Optional per-dimension steps derived from local metric (GTD-aware)
//!
//! Reconstruction at position n: x̂_n = x_anchor + Σ_{i=anchor+1}^{n} q(δ_i)
//! where δ_i = x_i - x_{i-1} and q() is the quantization function.
//!
//! **Error bound (the "floor")**: If each delta quantization satisfies
//! |δ_i - q(δ_i)| ≤ δ/2, then by triangle inequality:
//!
//!   |x_n - x̂_n| ≤ dist_to_anchor(n) · δ / 2
//!
//! where dist_to_anchor(n) is the distance from n to the nearest preceding anchor.
//! With periodic anchors every A positions: max error ≤ (A-1) · δ/2.
//!
//! **GTD-Aware Extension**: Per-dimension steps δ_i = c·√(M_ii) where M_ii is the
//! second moment of deltas in dimension i. This allocates bits according to local
//! manifold geometry (arXiv:2612.02345).
//!
//! This gives a predictable, bounded error floor that does NOT grow with sequence
//! length when anchors are used. For KV cache this is powerful because:
//!
//! 1. K vectors change smoothly across positions (RoPE is continuous), so
//!    deltas are small and can be quantized with finer steps than absolute values
//! 2. We know exactly when the cache has degraded enough to need re-quantization
//! 3. The bound is Lean-provable via induction on n
//!
//! ## Format
//!
//! Each head-dimension channel stores:
//! - Base value: f32 (full precision anchor at position 0)
//! - Optional periodic anchors: f32 at positions A, 2A, 3A, ...
//! - Deltas: sequence of i8 codes between anchors, each representing a
//!   quantized delta with step δ (uniform) or δ_i (per-dimension, GTD-aware).
//!   Code c maps to delta = c * δ (or c * δ_i for dimension i).
//!
//! Memory per position per channel: 1 byte (i8) vs 4 bytes (f32) or 2 bytes (f16).
//! Compression ratio: 4x vs f32, 2x vs f16, with a known error bound.

use crate::kernel::decay_trace::DecayTracer;

/// Delta quantizer with configurable step size.
///
/// Quantizes a delta value to the nearest multiple of δ, represented as i8.
/// The maximum quantization error is exactly δ/2 (rounding to nearest).
#[derive(Debug, Clone)]
pub struct DeltaQuantizer {
    /// Quantization step size. Maximum error per delta = δ/2.
    pub delta: f32,
    /// Maximum representable code (i8::MAX as f32).
    max_code: f32,
}

impl DeltaQuantizer {
    /// Create a new delta quantizer with the given step size.
    ///
    /// The step size δ determines both precision and error bound:
    /// - Smaller δ → better precision, larger code range needed
    /// - Larger δ → coarser precision, smaller code range
    pub fn new(delta: f32) -> Self {
        assert!(delta > 0.0, "Delta step size must be positive");
        Self {
            delta,
            max_code: i8::MAX as f32,
        }
    }

    /// Maximum representable delta magnitude without clipping.
    pub fn max_representable(&self) -> f32 {
        self.max_code * self.delta
    }

    /// Quantize a delta value to an i8 code.
    ///
    /// Uses round-half-up via floor: k = ⌊d/δ + 1/2⌋, matching the Lean theorem
    /// exactly. Clamped to [-127*δ, 127*δ]. Returns (code, actual_quantized_delta, was_clipped).
    ///
    /// The floor-based rounding (vs f32::round's ties-away-from-zero) ensures the
    /// feedback invariant e ∈ [−δ/2, δ/2) is maintained inductively: when |Δ| ≤ 127δ
    /// and e < δ/2, we get d/δ + 1/2 < 128 so ⌊·⌋ ≤ 127 (no clip).
    pub fn quantize(&self, delta: f32) -> (i8, f32, bool) {
        let raw = delta / self.delta;
        // k = ⌊d/δ + 1/2⌋ — exact match to the Lean theorem's rounding mode
        let code_f32 = (raw + 0.5).floor();
        // Clipping only if the floored code actually exceeds representable range
        let clipped = code_f32 < -self.max_code || code_f32 > self.max_code;
        let code = code_f32.clamp(-self.max_code, self.max_code) as i8;
        let quantized = code as f32 * self.delta;
        (code, quantized, clipped)
    }

    /// Dequantize an i8 code back to a delta value.
    pub fn dequantize(&self, code: i8) -> f32 {
        code as f32 * self.delta
    }

    /// Error bound after n steps from the nearest anchor: n · δ/2.
    pub fn error_bound_at(&self, steps_from_anchor: usize) -> f32 {
        steps_from_anchor as f32 * self.delta / 2.0
    }

    /// Choose a step size that guarantees max_error at max_steps from anchor.
    pub fn step_size_for_bound(max_steps: usize, max_error: f32) -> f32 {
        if max_steps == 0 {
            return 1e-6;
        }
        2.0 * max_error / max_steps as f32
    }
}

/// Per-dimension delta quantizer for GTD-aware compression.
///
/// Uses per-dimension step sizes δ_i derived from the local metric tensor diagonal.
/// Dimensions with higher variance get finer steps, low-variance dimensions get
/// coarser steps. NOTE: at fixed bitwidth this is *range scaling* (clipping
/// avoidance + relative-resolution equalization), not MSE-optimal bit allocation —
/// see specs/GTD-AWARE-KV-COMPRESSION.md §"What std-proportional steps actually do".
#[derive(Debug, Clone)]
pub struct PerDimQuantizer {
    /// Per-dimension step sizes. Length = head_dim * num_kv_heads.
    pub steps: Vec<f32>,
    /// Maximum representable code (i8::MAX as f32).
    max_code: f32,
}

impl PerDimQuantizer {
    /// Create a new per-dimension quantizer with the given step sizes.
    pub fn new(steps: Vec<f32>) -> Self {
        assert!(!steps.is_empty(), "steps must not be empty");
        assert!(steps.iter().all(|&s| s > 0.0), "all steps must be positive");
        Self {
            steps,
            max_code: i8::MAX as f32,
        }
    }

    /// Create from a uniform step size (all dimensions get the same step).
    pub fn from_uniform(step: f32, num_dims: usize) -> Self {
        Self::new(vec![step; num_dims])
    }

    /// Number of dimensions this quantizer covers.
    pub fn num_dims(&self) -> usize {
        self.steps.len()
    }

    /// Average step size across all dimensions.
    pub fn avg_step(&self) -> f32 {
        self.steps.iter().sum::<f32>() / self.steps.len() as f32
    }

    /// Minimum step size (finest quantization).
    pub fn min_step(&self) -> f32 {
        *self
            .steps
            .iter()
            .min_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap_or(&0.0)
    }

    /// Maximum step size (coarsest quantization).
    pub fn max_step(&self) -> f32 {
        *self
            .steps
            .iter()
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap_or(&0.0)
    }

    /// Step size ratio (max/min). Indicates how non-uniform the allocation is.
    pub fn step_ratio(&self) -> f32 {
        if self.min_step() < 1e-8 {
            return f32::INFINITY;
        }
        self.max_step() / self.min_step()
    }

    /// Quantize a delta value in dimension i to an i8 code.
    pub fn quantize_dim(&self, dim: usize, delta: f32) -> (i8, f32, bool) {
        let step = self.steps[dim];
        let raw = delta / step;
        let code_f32 = (raw + 0.5).floor();
        let clipped = code_f32 < -self.max_code || code_f32 > self.max_code;
        let code = code_f32.clamp(-self.max_code, self.max_code) as i8;
        let quantized = code as f32 * step;
        (code, quantized, clipped)
    }

    /// Dequantize an i8 code in dimension i back to a delta value.
    pub fn dequantize_dim(&self, dim: usize, code: i8) -> f32 {
        (code as f32) * self.steps[dim]
    }

    /// Quantize an entire delta vector.
    pub fn quantize(&self, deltas: &[f32]) -> Vec<(i8, f32, bool)> {
        assert_eq!(deltas.len(), self.steps.len(), "dimension mismatch");
        deltas
            .iter()
            .enumerate()
            .map(|(i, &d)| self.quantize_dim(i, d))
            .collect()
    }

    /// Dequantize an entire code vector.
    pub fn dequantize(&self, codes: &[i8]) -> Vec<f32> {
        assert_eq!(codes.len(), self.steps.len(), "dimension mismatch");
        codes
            .iter()
            .enumerate()
            .map(|(i, &c)| self.dequantize_dim(i, c))
            .collect()
    }

    /// Error bound after n steps from anchor in dimension i: n · δ_i/2.
    pub fn error_bound_at_dim(&self, dim: usize, steps_from_anchor: usize) -> f32 {
        steps_from_anchor as f32 * self.steps[dim] / 2.0
    }

    /// Maximum error bound across all dimensions after n steps.
    pub fn max_error_bound_at(&self, steps_from_anchor: usize) -> f32 {
        self.max_step() * steps_from_anchor as f32 / 2.0
    }
}

/// Online estimator of per-dimension second moments (local metric diagonal).
///
/// Tracks M_i = E[δ_t[i]²] using exponential moving average with decay factor α.
/// This is the GTD connection: the diagonal of the local metric tensor on the
/// embedding manifold estimated from short displacement steps.
///
/// Reference: arXiv:2612.02345, Section 2.3
#[derive(Debug, Clone)]
pub struct MetricEstimator {
    /// Current per-dimension second moments M_i.
    moments: Vec<f32>,
    /// Exponential decay factor (0 < α < 1). Higher = smoother but slower adaptation.
    alpha: f32,
    /// Number of updates since initialization.
    count: u64,
    /// Warmup threshold before metric is considered reliable.
    warmup_threshold: u64,
}

impl MetricEstimator {
    /// Create a new metric estimator for the given number of dimensions.
    pub fn new(num_dims: usize) -> Self {
        Self::with_alpha(num_dims, 0.95)
    }

    /// Create with custom decay factor.
    pub fn with_alpha(num_dims: usize, alpha: f32) -> Self {
        assert!(alpha > 0.0 && alpha < 1.0, "alpha must be in (0, 1)");
        Self {
            moments: vec![0.0; num_dims],
            alpha,
            count: 0,
            warmup_threshold: 10,
        }
    }

    /// Set the warmup threshold (number of updates before metric is reliable).
    pub fn with_warmup(mut self, threshold: u64) -> Self {
        self.warmup_threshold = threshold;
        self
    }

    /// Update with a new delta vector. O(D).
    ///
    /// Uses exponential moving average: M_i ← α·M_i + (1-α)·δ[i]²
    pub fn update(&mut self, delta: &[f32]) {
        assert_eq!(delta.len(), self.moments.len(), "dimension mismatch");
        for (i, d) in delta.iter().enumerate() {
            let d2 = d * d;
            self.moments[i] = self.alpha * self.moments[i] + (1.0 - self.alpha) * d2;
        }
        self.count += 1;
    }

    /// Update with a batch of delta vectors (e.g., from multiple positions).
    pub fn update_batch(&mut self, deltas: &[&[f32]]) {
        for delta in deltas {
            self.update(delta);
        }
    }

    /// Whether the estimator has enough data to be reliable.
    pub fn is_warm(&self) -> bool {
        self.count >= self.warmup_threshold
    }

    /// Number of updates processed.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Get per-dimension standard deviations (√M_i).
    pub fn std_devs(&self) -> Vec<f32> {
        self.moments.iter().map(|m| m.sqrt()).collect()
    }

    /// Get per-dimension second moments.
    pub fn moments(&self) -> &[f32] {
        &self.moments
    }

    /// Compute per-dimension quantization steps for a target average step size.
    ///
    /// Sets δ_i = c·√(M_ii) where c is chosen so that mean(δ_i) = target_avg_step.
    ///
    /// NOTE (rev 2026-12-10): at fixed bitwidth this is *range scaling*, not bit
    /// allocation — per-dim MSE is δ_i²/12 regardless of σ_i, so std-proportional
    /// steps actually raise total MSE by (1 + CV(σ)²) absent clipping. The real
    /// benefit is clipping avoidance and relative-resolution equalization; true
    /// allocation needs task sensitivity under a bit budget (water-filling).
    /// See specs/GTD-AWARE-KV-COMPRESSION.md §"What std-proportional steps actually do".
    ///
    /// Returns None if not yet warm or if moments are too small to be reliable.
    pub fn get_steps(&self, target_avg_step: f32) -> Option<Vec<f32>> {
        if !self.is_warm() {
            return None;
        }

        let std_devs = self.std_devs();
        let mean_std: f32 = std_devs.iter().sum::<f32>() / std_devs.len() as f32;

        // If all dimensions have near-zero variance, metric is unreliable
        if mean_std < 1e-8 {
            return None;
        }

        let scale = target_avg_step / mean_std;
        Some(
            std_devs
                .into_iter()
                .map(|s| (s * scale).max(1e-6))
                .collect(),
        )
    }

    /// Get the coefficient of variation of standard deviations.
    /// CV = std(σ_i) / mean(σ_i). Higher CV means more non-uniform geometry,
    /// and thus more potential benefit from per-dimension quantization.
    pub fn std_cv(&self) -> f32 {
        let std_devs = self.std_devs();
        if std_devs.is_empty() {
            return 0.0;
        }
        let mean: f32 = std_devs.iter().sum::<f32>() / std_devs.len() as f32;
        if mean < 1e-8 {
            return 0.0;
        }
        let variance: f32 =
            std_devs.iter().map(|s| (s - mean).powi(2)).sum::<f32>() / std_devs.len() as f32;
        (variance.sqrt()) / mean
    }

    /// Reset the estimator.
    pub fn reset(&mut self) {
        self.moments.fill(0.0);
        self.count = 0;
    }
}

/// Stores K and V values using delta encoding from a full-precision base,
/// with optional periodic anchors that reset error accumulation,
/// and optional per-dimension steps for GTD-aware compression.
#[derive(Debug)]
pub struct DeltaKvCache {
    /// Base K values at position 0 (full precision).
    k_base: Vec<f32>,
    /// Base V values at position 0 (full precision).
    v_base: Vec<f32>,
    /// Quantized K deltas. Layout: [pos][head][dim] where pos starts at 1.
    k_deltas: Vec<Vec<i8>>,
    /// Quantized V deltas. Layout: [pos][head][dim] where pos starts at 1.
    v_deltas: Vec<Vec<i8>>,
    /// Previous K values (for computing next delta). Full precision.
    k_prev: Vec<f32>,
    /// Previous V values (for computing next delta). Full precision.
    v_prev: Vec<f32>,
    /// Number of KV heads.
    num_kv_heads: usize,
    /// Dimension per head.
    head_dim: usize,
    /// Current sequence length (valid positions).
    seq_len: usize,
    /// Delta quantizer for K values (uniform step).
    k_quantizer: DeltaQuantizer,
    /// Delta quantizer for V values (uniform step).
    v_quantizer: DeltaQuantizer,
    /// Maximum allowed sequence length.
    max_seq: usize,
    /// Count of K deltas that were clipped (exceeded i8 range).
    clipped_k_deltas: usize,
    /// Count of V deltas that were clipped (exceeded i8 range).
    clipped_v_deltas: usize,
    /// Periodic anchor interval. Every Nth position stores a full-precision anchor.
    /// usize::MAX means no periodic anchors (only position 0 is an anchor).
    anchor_interval: usize,
    /// Full-precision K anchors at periodic positions. Layout: [(position, values)].
    k_anchors: Vec<(usize, Vec<f32>)>,
    /// Full-precision V anchors at periodic positions. Layout: [(position, values)].
    v_anchors: Vec<(usize, Vec<f32>)>,

    // GTD-Aware fields (optional)
    /// Per-dimension quantizer for K values (None = use uniform k_quantizer).
    k_perdim_quantizer: Option<PerDimQuantizer>,
    /// Per-dimension quantizer for V values (None = use uniform v_quantizer).
    v_perdim_quantizer: Option<PerDimQuantizer>,
    /// Metric estimator for K deltas.
    k_metric: MetricEstimator,
    /// Metric estimator for V deltas.
    v_metric: MetricEstimator,
    /// How often to adapt per-dimension steps (in positions). 0 = never adapt.
    adapt_interval: usize,

    // Decay-trace capture (Phase A of LEARNED-RETENTION-FROM-DECAY.md):
    // snapshots the metric diagonals over time so the TAF tier can anchor
    // corrections to the fast estimator. None = zero-cost, no tracing.
    decay_tracer: Option<DecayTracer>,
}

impl DeltaKvCache {
    /// Create a new delta-encoded KV cache with default settings (no periodic anchors, uniform steps).
    pub fn new(
        num_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        k_step: f32,
        v_step: f32,
    ) -> Self {
        Self::with_anchor_interval(num_kv_heads, head_dim, max_seq, k_step, v_step, usize::MAX)
    }

    /// Create a new delta-encoded KV cache with periodic anchors.
    ///
    /// `anchor_interval`: Store full-precision K/V every N positions to reset error accumulation.
    /// With anchor_interval = A, max reconstruction error is bounded by (A-1) · δ/2.
    pub fn with_anchor_interval(
        num_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        k_step: f32,
        v_step: f32,
        anchor_interval: usize,
    ) -> Self {
        let channels = num_kv_heads * head_dim;
        Self {
            k_base: vec![0.0; channels],
            v_base: vec![0.0; channels],
            k_deltas: Vec::with_capacity(max_seq),
            v_deltas: Vec::with_capacity(max_seq),
            k_prev: vec![0.0; channels],
            v_prev: vec![0.0; channels],
            num_kv_heads,
            head_dim,
            seq_len: 0,
            k_quantizer: DeltaQuantizer::new(k_step),
            v_quantizer: DeltaQuantizer::new(v_step),
            max_seq,
            clipped_k_deltas: 0,
            clipped_v_deltas: 0,
            anchor_interval: if anchor_interval < 2 {
                usize::MAX
            } else {
                anchor_interval
            },
            k_anchors: Vec::new(),
            v_anchors: Vec::new(),
            k_perdim_quantizer: None,
            v_perdim_quantizer: None,
            k_metric: MetricEstimator::new(channels),
            v_metric: MetricEstimator::new(channels),
            adapt_interval: 0,
            decay_tracer: None,
        }
    }

    /// Enable GTD-aware per-dimension quantization with adaptive steps.
    ///
    /// `target_avg_step`: Target average step size (same as uniform step for fair comparison).
    /// `adapt_interval`: How often to recompute per-dimension steps (in positions).
    ///                    0 = compute once when warm and never adapt again.
    pub fn enable_gtd_aware(&mut self, target_avg_step: f32, adapt_interval: usize) {
        let channels = self.num_kv_heads * self.head_dim;
        // Initialize per-dim quantizers with uniform steps (will be updated when metric is warm)
        self.k_perdim_quantizer = Some(PerDimQuantizer::from_uniform(target_avg_step, channels));
        self.v_perdim_quantizer = Some(PerDimQuantizer::from_uniform(target_avg_step, channels));
        self.adapt_interval = adapt_interval;
    }

    /// Enable decay-trace capture (Phase A instrumentation for the TAF tier).
    ///
    /// Snapshots the K and V metric diagonals every `sample_interval` metric
    /// updates, keeping at most `max_snapshots` per tensor in a ring buffer.
    /// After decode, extract records via [`DeltaKvCache::decay_tracer`] and
    /// export with `decay_trace::append_jsonl` (gym-compatible format).
    pub fn enable_decay_tracing(&mut self, sample_interval: usize, max_snapshots: usize) {
        self.decay_tracer = Some(DecayTracer::new(sample_interval, max_snapshots));
    }

    /// Borrow the decay tracer, if enabled.
    pub fn decay_tracer(&self) -> Option<&DecayTracer> {
        self.decay_tracer.as_ref()
    }

    /// Mutably borrow the decay tracer, if enabled.
    pub fn decay_tracer_mut(&mut self) -> Option<&mut DecayTracer> {
        self.decay_tracer.as_mut()
    }

    /// Snapshot metric diagonals into the decay tracer when enabled and the
    /// update count lands on the sampling grid. Called from `append`.
    fn trace_metrics(&mut self) {
        let Some(tracer) = self.decay_tracer.as_mut() else {
            return;
        };
        let count = self.k_metric.count();
        if count == 0 || count % tracer.sample_interval() != 0 {
            return;
        }
        // Clone first: keep the tracer borrow independent of the metric fields.
        let k_moments = self.k_metric.moments().to_vec();
        let v_moments = self.v_metric.moments().to_vec();
        tracer.record("k", count, &k_moments);
        tracer.record("v", count, &v_moments);
    }

    /// Get the K metric estimator (for diagnostics).
    pub fn k_metric(&self) -> &MetricEstimator {
        &self.k_metric
    }

    /// Get the V metric estimator (for diagnostics).
    pub fn v_metric(&self) -> &MetricEstimator {
        &self.v_metric
    }

    /// Check if GTD-aware per-dimension quantization is enabled.
    pub fn is_gtd_aware(&self) -> bool {
        self.k_perdim_quantizer.is_some()
    }

    /// Reset per-dimension quantization, reverting to uniform steps.
    pub fn reset_perdim(&mut self) {
        self.k_perdim_quantizer = None;
        self.v_perdim_quantizer = None;
        self.adapt_interval = 0;
    }

    /// Get the current K per-dimension steps (if GTD-aware).
    pub fn k_perdim_steps(&self) -> Option<&[f32]> {
        self.k_perdim_quantizer.as_ref().map(|q| q.steps.as_slice())
    }

    /// Create with step sizes chosen to meet error bounds at max_seq (no periodic anchors).
    pub fn new_with_error_bound(
        num_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        k_max_error: f32,
        v_max_error: f32,
    ) -> Self {
        let k_step = DeltaQuantizer::step_size_for_bound(max_seq, k_max_error);
        let v_step = DeltaQuantizer::step_size_for_bound(max_seq, v_max_error);
        Self::new(num_kv_heads, head_dim, max_seq, k_step, v_step)
    }

    /// Create with step sizes and anchor interval chosen to meet error bounds.
    pub fn new_with_anchor_error_bound(
        num_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        k_max_error: f32,
        v_max_error: f32,
        anchor_interval: usize,
    ) -> Self {
        let effective_steps = if anchor_interval < 2 || anchor_interval > max_seq {
            max_seq
        } else {
            anchor_interval - 1
        };
        let k_step = DeltaQuantizer::step_size_for_bound(effective_steps, k_max_error);
        let v_step = DeltaQuantizer::step_size_for_bound(effective_steps, v_max_error);
        Self::with_anchor_interval(
            num_kv_heads,
            head_dim,
            max_seq,
            k_step,
            v_step,
            anchor_interval,
        )
    }

    /// Number of positions currently cached.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Maximum capacity.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Current anchor interval setting.
    pub fn anchor_interval(&self) -> usize {
        self.anchor_interval
    }

    /// Number of periodic anchors stored (excluding position 0).
    pub fn num_anchors(&self) -> usize {
        self.k_anchors.len()
    }

    /// Number of K deltas that were clipped during encoding.
    /// If > 0, the error bound may not hold at those positions.
    pub fn clipped_k_deltas(&self) -> usize {
        self.clipped_k_deltas
    }

    /// Number of V deltas that were clipped during encoding.
    /// If > 0, the error bound may not hold at those positions.
    pub fn clipped_v_deltas(&self) -> usize {
        self.clipped_v_deltas
    }

    /// Total number of clipped deltas (K + V).
    pub fn total_clipped(&self) -> usize {
        self.clipped_k_deltas + self.clipped_v_deltas
    }

    /// Error bound for K reconstruction at current sequence length.
    /// With periodic anchors, this is bounded by (anchor_interval-1) · δ/2.
    pub fn k_error_bound(&self) -> f32 {
        if let Some(q) = &self.k_perdim_quantizer {
            // GTD-aware: use max per-dim step for conservative bound
            if self.anchor_interval < 2 || self.anchor_interval == usize::MAX {
                q.max_error_bound_at(self.seq_len.saturating_sub(1))
            } else {
                let max_dist = (self.seq_len % self.anchor_interval).max(1);
                q.max_error_bound_at(max_dist)
            }
        } else {
            // Uniform: use single step
            if self.anchor_interval < 2 || self.anchor_interval == usize::MAX {
                self.k_quantizer
                    .error_bound_at(self.seq_len.saturating_sub(1))
            } else {
                let max_dist = (self.seq_len % self.anchor_interval).max(1);
                self.k_quantizer.error_bound_at(max_dist)
            }
        }
    }

    /// Error bound for V reconstruction at current sequence length.
    pub fn v_error_bound(&self) -> f32 {
        if let Some(q) = &self.v_perdim_quantizer {
            if self.anchor_interval < 2 || self.anchor_interval == usize::MAX {
                q.max_error_bound_at(self.seq_len.saturating_sub(1))
            } else {
                let max_dist = (self.seq_len % self.anchor_interval).max(1);
                q.max_error_bound_at(max_dist)
            }
        } else {
            if self.anchor_interval < 2 || self.anchor_interval == usize::MAX {
                self.v_quantizer
                    .error_bound_at(self.seq_len.saturating_sub(1))
            } else {
                let max_dist = (self.seq_len % self.anchor_interval).max(1);
                self.v_quantizer.error_bound_at(max_dist)
            }
        }
    }

    /// Find the nearest anchor position at or before `pos`.
    fn nearest_anchor_pos(&self, pos: usize) -> usize {
        if self.k_anchors.is_empty() || self.anchor_interval == usize::MAX {
            return 0;
        }
        match self.k_anchors.binary_search_by(|&(ap, _)| ap.cmp(&pos)) {
            Ok(i) => i,
            Err(0) => 0usize,
            Err(i) => i - 1,
        }
    }

    /// Quantize a K delta using the appropriate quantizer (uniform or per-dim).
    fn quantize_k_delta(&self, dim: usize, delta: f32) -> (i8, f32, bool) {
        if let Some(q) = &self.k_perdim_quantizer {
            q.quantize_dim(dim, delta)
        } else {
            self.k_quantizer.quantize(delta)
        }
    }

    /// Dequantize a K delta code using the appropriate quantizer.
    fn dequantize_k_delta(&self, dim: usize, code: i8) -> f32 {
        if let Some(q) = &self.k_perdim_quantizer {
            q.dequantize_dim(dim, code)
        } else {
            self.k_quantizer.dequantize(code)
        }
    }

    /// Quantize a V delta using the appropriate quantizer.
    fn quantize_v_delta(&self, dim: usize, delta: f32) -> (i8, f32, bool) {
        if let Some(q) = &self.v_perdim_quantizer {
            q.quantize_dim(dim, delta)
        } else {
            self.v_quantizer.quantize(delta)
        }
    }

    /// Dequantize a V delta code using the appropriate quantizer.
    fn dequantize_v_delta(&self, dim: usize, code: i8) -> f32 {
        if let Some(q) = &self.v_perdim_quantizer {
            q.dequantize_dim(dim, code)
        } else {
            self.v_quantizer.dequantize(code)
        }
    }

    /// Adapt per-dimension steps from current metric estimates.
    /// Only called if GTD-aware mode is enabled and adapt_interval > 0.
    fn maybe_adapt_steps(&mut self, target_avg_step: f32) {
        let _channels = self.num_kv_heads * self.head_dim;

        if let Some(steps) = self.k_metric.get_steps(target_avg_step) {
            self.k_perdim_quantizer = Some(PerDimQuantizer::new(steps));
        }

        if let Some(steps) = self.v_metric.get_steps(target_avg_step) {
            self.v_perdim_quantizer = Some(PerDimQuantizer::new(steps));
        }
    }

    /// Append a single position's K and V values.
    ///
    /// For position 0: stores full-precision base values.
    /// For positions that are anchors: stores full-precision anchor + resets prev.
    /// For other positions > 0: computes deltas from previous position, quantizes them.
    ///
    /// `k`: `[num_kv_heads * head_dim]` — RoPE-rotated key for this position
    /// `v`: `[num_kv_heads * head_dim]` — value for this position
    ///
    /// Returns the position index where data was written.
    pub fn append(&mut self, k: &[f32], v: &[f32]) -> Result<usize, DeltaKvError> {
        let channels = self.num_kv_heads * self.head_dim;
        if k.len() != channels || v.len() != channels {
            return Err(DeltaKvError::DimensionMismatch {
                expected: channels,
                got_k: k.len(),
                got_v: v.len(),
            });
        }
        if self.seq_len >= self.max_seq {
            return Err(DeltaKvError::SeqLenExceeded {
                current: self.seq_len,
                max: self.max_seq,
            });
        }

        let pos = self.seq_len;
        let is_anchor =
            pos > 0 && self.anchor_interval != usize::MAX && pos % self.anchor_interval == 0;

        if pos == 0 {
            // Store full-precision base values
            self.k_base.copy_from_slice(k);
            self.v_base.copy_from_slice(v);
            self.k_prev.copy_from_slice(k);
            self.v_prev.copy_from_slice(v);
        } else if is_anchor {
            // Store full-precision anchor and reset prev to true value
            self.k_anchors.push((pos, k.to_vec()));
            self.v_anchors.push((pos, v.to_vec()));

            let mut k_delta_codes = vec![0i8; channels];
            let mut v_delta_codes = vec![0i8; channels];

            let mut k_deltas_vec = vec![0.0f32; channels];
            let mut v_deltas_vec = vec![0.0f32; channels];

            for i in 0..channels {
                k_deltas_vec[i] = k[i] - self.k_prev[i];
                v_deltas_vec[i] = v[i] - self.v_prev[i];
            }

            // Update metric estimators with true deltas (full vector)
            self.k_metric.update(&k_deltas_vec);
            self.v_metric.update(&v_deltas_vec);

            for i in 0..channels {
                let k_delta = k_deltas_vec[i];
                let v_delta = v_deltas_vec[i];

                let (k_code, _, k_clipped) = self.quantize_k_delta(i, k_delta);
                let (v_code, _, v_clipped) = self.quantize_v_delta(i, v_delta);
                if k_clipped {
                    self.clipped_k_deltas += 1;
                }
                if v_clipped {
                    self.clipped_v_deltas += 1;
                }

                k_delta_codes[i] = k_code;
                v_delta_codes[i] = v_code;

                // Update previous to the quantized reconstruction
                self.k_prev[i] += self.dequantize_k_delta(i, k_code);
                self.v_prev[i] += self.dequantize_v_delta(i, v_code);
            }

            self.k_deltas.push(k_delta_codes);
            self.v_deltas.push(v_delta_codes);

            // Reset prev to the TRUE anchor value
            self.k_prev.copy_from_slice(k);
            self.v_prev.copy_from_slice(v);
        } else {
            // Normal delta encoding from previous position
            let mut k_delta_codes = vec![0i8; channels];
            let mut v_delta_codes = vec![0i8; channels];

            let mut k_deltas_vec = vec![0.0f32; channels];
            let mut v_deltas_vec = vec![0.0f32; channels];

            for i in 0..channels {
                k_deltas_vec[i] = k[i] - self.k_prev[i];
                v_deltas_vec[i] = v[i] - self.v_prev[i];
            }

            // Update metric estimators with true deltas (full vector)
            self.k_metric.update(&k_deltas_vec);
            self.v_metric.update(&v_deltas_vec);

            for i in 0..channels {
                let k_delta = k_deltas_vec[i];
                let v_delta = v_deltas_vec[i];

                let (k_code, _, k_clipped) = self.quantize_k_delta(i, k_delta);
                let (v_code, _, v_clipped) = self.quantize_v_delta(i, v_delta);
                if k_clipped {
                    self.clipped_k_deltas += 1;
                }
                if v_clipped {
                    self.clipped_v_deltas += 1;
                }

                k_delta_codes[i] = k_code;
                v_delta_codes[i] = v_code;

                // Update previous to the quantized reconstruction
                self.k_prev[i] += self.dequantize_k_delta(i, k_code);
                self.v_prev[i] += self.dequantize_v_delta(i, v_code);
            }

            self.k_deltas.push(k_delta_codes);
            self.v_deltas.push(v_delta_codes);
        }

        // Adapt per-dimension steps if enabled and interval reached
        if self.adapt_interval > 0 && pos > 0 && pos % self.adapt_interval == 0 {
            let target_step = self.k_quantizer.delta;
            self.maybe_adapt_steps(target_step);
        }

        // Decay-trace capture (TAF anchor log): no-op unless enabled.
        self.trace_metrics();

        self.seq_len += 1;
        Ok(pos)
    }

    /// Reconstruct K and V at a specific position by summing deltas from the nearest anchor.
    ///
    /// Returns `(k_values, v_values)` each of length `num_kv_heads * head_dim`.
    pub fn reconstruct_at(&self, pos: usize) -> Result<(Vec<f32>, Vec<f32>), DeltaKvError> {
        if pos >= self.seq_len {
            return Err(DeltaKvError::PositionOutOfRange {
                pos,
                seq_len: self.seq_len,
            });
        }

        let channels = self.num_kv_heads * self.head_dim;

        let anchor_idx = self.nearest_anchor_pos(pos);
        let (anchor_pos, k_start, v_start) = if self.k_anchors.is_empty()
            || anchor_idx >= self.k_anchors.len()
            || self.k_anchors[anchor_idx].0 > pos
        {
            (0usize, self.k_base.clone(), self.v_base.clone())
        } else {
            let (ap, kv) = &self.k_anchors[anchor_idx];
            (*ap, kv.clone(), self.v_anchors[anchor_idx].1.clone())
        };

        let mut k_recon = k_start;
        let mut v_recon = v_start;

        // Sum deltas from anchor_pos+1 to pos
        for p in (anchor_pos + 1)..=pos {
            if p - 1 < self.k_deltas.len() {
                let k_deltas = &self.k_deltas[p - 1];
                let v_deltas = &self.v_deltas[p - 1];

                for i in 0..channels {
                    k_recon[i] += self.dequantize_k_delta(i, k_deltas[i]);
                    v_recon[i] += self.dequantize_v_delta(i, v_deltas[i]);
                }
            }
        }

        Ok((k_recon, v_recon))
    }

    /// Reconstruct all K values for a specific head across all positions.
    pub fn k_head_all_positions(&self, head: usize) -> Vec<f32> {
        let mut result = Vec::with_capacity(self.seq_len * self.head_dim);
        for pos in 0..self.seq_len {
            if let Ok((k_recon, _)) = self.reconstruct_at(pos) {
                let start = head * self.head_dim;
                result.extend_from_slice(&k_recon[start..start + self.head_dim]);
            }
        }
        result
    }

    /// Reconstruct all V values for a specific head across all positions.
    pub fn v_head_all_positions(&self, head: usize) -> Vec<f32> {
        let mut result = Vec::with_capacity(self.seq_len * self.head_dim);
        for pos in 0..self.seq_len {
            if let Ok((_, v_recon)) = self.reconstruct_at(pos) {
                let start = head * self.head_dim;
                result.extend_from_slice(&v_recon[start..start + self.head_dim]);
            }
        }
        result
    }

    /// Returns the K base vector for a specific head (position 0 values).
    pub fn k_base_head(&self, head: usize) -> &[f32] {
        let start = head * self.head_dim;
        &self.k_base[start..start + self.head_dim]
    }

    /// Returns the V base vector for a specific head (position 0 values).
    pub fn v_base_head(&self, head: usize) -> &[f32] {
        let start = head * self.head_dim;
        &self.v_base[start..start + self.head_dim]
    }

    /// Returns K delta codes for a specific head in flat row-major layout.
    pub fn k_deltas_head_flat(&self, head: usize) -> Vec<i8> {
        let mut result = Vec::with_capacity((self.seq_len.saturating_sub(1)) * self.head_dim);
        for pos in 0..self.seq_len.saturating_sub(1) {
            let start = head * self.head_dim;
            result.extend_from_slice(&self.k_deltas[pos][start..start + self.head_dim]);
        }
        result
    }

    /// Returns V delta codes for a specific head in flat row-major layout.
    pub fn v_deltas_head_flat(&self, head: usize) -> Vec<i8> {
        let mut result = Vec::with_capacity((self.seq_len.saturating_sub(1)) * self.head_dim);
        for pos in 0..self.seq_len.saturating_sub(1) {
            let start = head * self.head_dim;
            result.extend_from_slice(&self.v_deltas[pos][start..start + self.head_dim]);
        }
        result
    }

    /// Returns the K quantization step size (uniform mode only).
    pub fn k_step(&self) -> f32 {
        self.k_quantizer.delta
    }

    /// Returns the V quantization step size (uniform mode only).
    pub fn v_step(&self) -> f32 {
        self.v_quantizer.delta
    }

    /// Total memory used by this cache in bytes.
    pub fn memory_bytes(&self) -> usize {
        let channels = self.num_kv_heads * self.head_dim;
        let base_bytes = 2 * channels * std::mem::size_of::<f32>();
        let anchor_bytes = 2 * self.k_anchors.len() * channels * std::mem::size_of::<f32>();
        let delta_bytes = 2 * self.seq_len * channels * std::mem::size_of::<i8>();
        // Per-dim steps overhead (negligible)
        let perdim_bytes = if self.is_gtd_aware() {
            2 * channels * std::mem::size_of::<f32>()
        } else {
            0
        };
        base_bytes + anchor_bytes + delta_bytes + perdim_bytes
    }

    /// Memory savings percentage vs full-precision f32 cache at current seq_len.
    pub fn memory_savings_vs_f32(&self) -> f32 {
        let channels = self.num_kv_heads * self.head_dim;
        let f32_bytes = 2 * self.seq_len * channels * std::mem::size_of::<f32>();
        let current_bytes = self.memory_bytes();
        if f32_bytes == 0 {
            return 0.0;
        }
        ((f32_bytes as f32 - current_bytes as f32) / f32_bytes as f32) * 100.0
    }

    /// Reset the cache (clear all positions).
    pub fn clear(&mut self) {
        self.k_base.fill(0.0);
        self.v_base.fill(0.0);
        self.k_deltas.clear();
        self.v_deltas.clear();
        self.k_prev.fill(0.0);
        self.v_prev.fill(0.0);
        self.seq_len = 0;
        self.k_anchors.clear();
        self.v_anchors.clear();
        self.k_metric.reset();
        self.v_metric.reset();
        // Reset per-dim quantizers to uniform if enabled
        if let Some(q) = &self.k_perdim_quantizer {
            self.k_perdim_quantizer = Some(PerDimQuantizer::from_uniform(
                self.k_quantizer.delta,
                q.num_dims(),
            ));
        }
        if let Some(q) = &self.v_perdim_quantizer {
            self.v_perdim_quantizer = Some(PerDimQuantizer::from_uniform(
                self.v_quantizer.delta,
                q.num_dims(),
            ));
        }
    }
}

/// Errors for delta-encoded KV cache operations.
#[derive(Debug, thiserror::Error)]
pub enum DeltaKvError {
    #[error("dimension mismatch: expected {expected}, got k={got_k}, v={got_v}")]
    DimensionMismatch {
        expected: usize,
        got_k: usize,
        got_v: usize,
    },

    #[error("position {pos} out of range (seq_len={seq_len})")]
    PositionOutOfRange { pos: usize, seq_len: usize },

    #[error("sequence length exceeded: current={current}, max={max}")]
    SeqLenExceeded { current: usize, max: usize },
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Phase A wiring: enable_decay_tracing → append → snapshot on grid.
    #[test]
    fn decay_tracing_captures_snapshots_during_append() {
        let mut cache = DeltaKvCache::with_anchor_interval(2, 4, 64, 0.1, 0.1, usize::MAX);
        cache.enable_decay_tracing(10, 32);

        let channels = 8;
        // 30 appends: pos 0 stores the base (no metric update), pos 1..29 update it.
        for t in 0..30u64 {
            let k: Vec<f32> = (0..channels)
                .map(|i| (t as f32 * 0.01 + i as f32) % 1.0)
                .collect();
            let v: Vec<f32> = (0..channels)
                .map(|i| ((t as f32 + i as f32) * 0.02) % 1.0)
                .collect();
            cache.append(&k, &v).unwrap();
        }

        let tracer = cache.decay_tracer().expect("tracer enabled");
        // Metric updates happen at pos >= 1, so count after 30 appends is 29;
        // grid hits are counts 10 and 20.
        let snaps = tracer.snapshots("k");
        assert_eq!(snaps.len(), 2);
        assert_eq!(snaps[0].update_count, 10);
        assert_eq!(snaps[1].update_count, 20);
        assert_eq!(snaps[0].moments.len(), channels);

        let records = tracer.to_records(0.95);
        assert_eq!(records.len(), 2); // one per tensor (k and v)
        assert!(records.iter().all(|r| r.station == "pesti_decay_trace"));
    }

    /// Tracing is off by default: zero-cost path, no snapshots captured.
    #[test]
    fn tracing_disabled_by_default() {
        let mut cache = DeltaKvCache::with_anchor_interval(1, 4, 64, 0.1, 0.1, usize::MAX);
        assert!(cache.decay_tracer().is_none());
        for t in 0..5u64 {
            let k = vec![0.1 * t as f32; 4];
            let v = vec![0.2 * t as f32; 4];
            cache.append(&k, &v).unwrap();
        }
        assert!(cache.decay_tracer().is_none());
    }
}
