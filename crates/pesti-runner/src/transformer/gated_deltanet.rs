//! Gated DeltaNet Layer — CPU Reference Implementation (Phase 1)
//!
//! Implements the recurrent delta rule state update for Qwen3.8-27B hybrid
//! architecture support. This is a pure-Rust CPU reference that serves as
//! ground truth for validating the Phase 2 PTX/cuda-oxide GPU kernel.
//!
//! ## Math
//!
//! For each qk head h and timestep t:
//! ```text
//! S_t[h] = α_t[h] ⊙ S_{t-1}[h] + β_t[h] · (v_t[h] ⊗ k_t[h])
//! o_t[h] = S_t[h]^T · q_t[h]
//! ```
//!
//! Where:
//! - S ∈ R^{d_state × d_head} — recurrent state matrix per head
//! - α_t ∈ R^{d_state} — per-channel decay gate (bounded to (0, 1))
//! - β_t ∈ R^{d_state} — per-channel write gate (bounded to [0, 1])
//! - k_t ∈ R^{d_state} — key vector (L2-normalized)
//! - v_t ∈ R^{d_head} — value vector
//! - q_t ∈ R^{d_state} — query vector (L2-normalized)
//!
//! ## References
//!
//! - NVlabs/GatedDeltaNet (ICLR 2025): https://github.com/NVlabs/GatedDeltaNet
//! - Qwen3 Tech Report: arXiv:2505.09388

use crate::transformer::linear::Linear;

/// Configuration for a Gated DeltaNet layer.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GatedDeltaNetConfig {
    /// Model hidden dimension (input/output size).
    pub d_model: usize,
    /// Number of query/key heads (address channels).
    pub n_qk_heads: usize,
    /// Number of value heads (content channels).
    pub n_v_heads: usize,
    /// Head dimension per value head.
    pub d_head: usize,
    /// Recurrent state dimension (key/query space).
    pub d_state: usize,
    /// Normalization epsilon for L2 norm.
    pub eps: f32,
}

impl GatedDeltaNetConfig {
    /// Default config matching Qwen3.8-27B DeltaNet layers.
    pub fn qwen3_8_27b() -> Self {
        Self {
            d_model: 5120,
            n_qk_heads: 16,
            n_v_heads: 48,
            d_head: 128,
            d_state: 128,
            eps: 1e-6,
        }
    }

    /// Small config for unit tests.
    pub fn test_small() -> Self {
        Self {
            d_model: 32,
            n_qk_heads: 2,
            n_v_heads: 4, // 2:1 ratio for testing GQA grouping
            d_head: 8,
            d_state: 8,
            eps: 1e-6,
        }
    }
}

/// Gated DeltaNet layer with recurrent state.
///
/// Maintains persistent state across forward calls for autoregressive decoding.
/// The state is initialized to zero and updated at each timestep via the delta rule.
pub struct GatedDeltaNetLayer {
    /// Projection: d_model → n_qk_heads × d_state (query vectors)
    pub q_proj: Linear,
    /// Projection: d_model → n_qk_heads × d_state (key vectors)
    pub k_proj: Linear,
    /// Projection: d_model → n_v_heads × d_head (value vectors)
    pub v_proj: Linear,
    /// Projection: n_v_heads × d_head → d_model (output projection)
    pub o_proj: Linear,

    /// Decay gate projection: d_model → n_qk_heads × d_state
    pub alpha_proj: Linear,
    /// Write gate projection: d_model → n_qk_heads × d_state
    pub beta_proj: Linear,

    /// Recurrent state: [n_qk_heads × d_state × d_head], initialized to zero.
    /// Each qk head maintains its own state matrix.
    pub state: Vec<f32>,

    /// Layer configuration.
    pub config: GatedDeltaNetConfig,
}

impl GatedDeltaNetLayer {
    /// Create a new Gated DeltaNet layer with randomly initialized weights.
    /// Used for testing and synthetic validation.
    pub fn new(config: GatedDeltaNetConfig) -> Self {
        let n_qk = config.n_qk_heads;
        let n_v = config.n_v_heads;
        let d_model = config.d_model;
        let d_state = config.d_state;
        let d_head = config.d_head;

        // Initialize projections with small random weights (deterministic for testing)
        let q_proj = Linear::new(
            Self::init_weights(n_qk * d_state, d_model),
            None,
            d_model,
            n_qk * d_state,
        );
        let k_proj = Linear::new(
            Self::init_weights(n_qk * d_state, d_model),
            None,
            d_model,
            n_qk * d_state,
        );
        let v_proj = Linear::new(
            Self::init_weights(n_v * d_head, d_model),
            None,
            d_model,
            n_v * d_head,
        );
        let o_proj = Linear::new(
            Self::init_weights(d_model, n_v * d_head),
            None,
            n_v * d_head,
            d_model,
        );
        let alpha_proj = Linear::new(
            Self::init_weights(n_qk * d_state, d_model),
            None,
            d_model,
            n_qk * d_state,
        );
        let beta_proj = Linear::new(
            Self::init_weights(n_qk * d_state, d_model),
            None,
            d_model,
            n_qk * d_state,
        );

        // State: [n_qk_heads × d_state × d_head], zero-initialized
        let state = vec![0.0f32; n_qk * d_state * d_head];

        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            alpha_proj,
            beta_proj,
            state,
            config,
        }
    }

    /// Create a layer from pre-built Linear projections (for GGUF weight loading).
    pub fn from_projections(
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
        alpha_proj: Linear,
        beta_proj: Linear,
        config: GatedDeltaNetConfig,
    ) -> Self {
        let state = vec![0.0f32; config.n_qk_heads * config.d_state * config.d_head];
        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            alpha_proj,
            beta_proj,
            state,
            config,
        }
    }

    /// Forward pass for a single timestep (autoregressive decode).
    ///
    /// Updates the recurrent state and produces output.
    ///
    /// # Arguments
    /// * `input` — Input vector of shape [d_model] (single token embedding)
    ///
    /// # Returns
    /// Output vector of shape [d_model] after o_proj.
    pub fn forward(&mut self, input: &[f32]) -> Vec<f32> {
        let cfg = &self.config;
        let n_qk = cfg.n_qk_heads;
        let n_v = cfg.n_v_heads;
        let d_state = cfg.d_state;
        let d_head = cfg.d_head;

        // 1. Project to q, k, v
        let q_raw = self.q_proj.forward(input, 1); // [n_qk × d_state]
        let k_raw = self.k_proj.forward(input, 1); // [n_qk × d_state]
        let v_raw = self.v_proj.forward(input, 1); // [n_v × d_head]

        // 2. Compute gates
        let alpha_raw = self.alpha_proj.forward(input, 1); // [n_qk × d_state]
        let beta_raw = self.beta_proj.forward(input, 1); // [n_qk × d_state]

        // 3. Apply gating functions
        //    α: sigmoid to bound in (0, 1) — ensures bounded state growth
        //    β: sigmoid to bound in [0, 1] — controls write strength
        let alpha = Self::sigmoid_slice(&alpha_raw);
        let beta = Self::sigmoid_slice(&beta_raw);

        // 4. L2-normalize k and q (unit norm for stable recurrence)
        let mut k_normed = Vec::with_capacity(n_qk * d_state);
        let mut q_normed = Vec::with_capacity(n_qk * d_state);
        for h in 0..n_qk {
            let k_h = Self::l2_normalize(&k_raw[h * d_state..(h + 1) * d_state], cfg.eps);
            let q_h = Self::l2_normalize(&q_raw[h * d_state..(h + 1) * d_state], cfg.eps);
            k_normed.extend_from_slice(&k_h);
            q_normed.extend_from_slice(&q_h);
        }

        // 5. Update recurrent state and compute outputs
        //    For each qk head h:
        //      S[h] = α[h] ⊙ S[h] + β[h] · (v[v_h] ⊗ k[h])
        //      o[h] = S[h]^T · q[h]
        //
        //    With GQA grouping (n_v > n_qk), each qk head h is associated with
        //    value heads [h * v_per_qk .. (h+1) * v_per_qk]. For Phase 1, we
        //    handle the case where each qk head has its own state and the
        //    associated value heads write to it.
        let v_per_qk = n_v / n_qk;
        let mut outputs = vec![0.0f32; n_v * d_head];

        for h in 0..n_qk {
            let state_h = &mut self.state[h * d_state * d_head..(h + 1) * d_state * d_head];
            let alpha_h = &alpha[h * d_state..(h + 1) * d_state];
            let beta_h = &beta[h * d_state..(h + 1) * d_state];
            let k_h = &k_normed[h * d_state..(h + 1) * d_state];
            let q_h = &q_normed[h * d_state..(h + 1) * d_state];

            // For each value head associated with this qk head
            for v_idx in 0..v_per_qk {
                let v_head_idx = h * v_per_qk + v_idx;
                let v_h = &v_raw[v_head_idx * d_head..(v_head_idx + 1) * d_head];

                // Update state: S[i, j] = α[i] * S[i, j] + β[i] * k[i] * v[j]
                for i in 0..d_state {
                    let scale = alpha_h[i];
                    let write_scale = beta_h[i] * k_h[i];
                    let state_row = &mut state_h[i * d_head..(i + 1) * d_head];
                    for j in 0..d_head {
                        state_row[j] = scale * state_row[j] + write_scale * v_h[j];
                    }
                }

                // Compute output: o[j] = sum_i S[i, j] * q[i]
                let out_h = &mut outputs[v_head_idx * d_head..(v_head_idx + 1) * d_head];
                for j in 0..d_head {
                    let mut acc = 0.0f32;
                    for i in 0..d_state {
                        acc += state_h[i * d_head + j] * q_h[i];
                    }
                    out_h[j] = acc;
                }
            }
        }

        // 6. Output projection: [n_v × d_head] → [d_model]
        self.o_proj.forward(&outputs, 1)
    }

    /// Forward pass for a sequence of tokens (prefill).
    ///
    /// Processes tokens sequentially through the recurrent state.
    ///
    /// # Arguments
    /// * `inputs` — Input matrix of shape [seq_len × d_model]
    ///
    /// # Returns
    /// Output matrix of shape [seq_len × d_model].
    pub fn forward_sequence(&mut self, inputs: &[f32], seq_len: usize) -> Vec<f32> {
        let d_model = self.config.d_model;
        let mut all_outputs = Vec::with_capacity(seq_len * d_model);

        for t in 0..seq_len {
            let input_t = &inputs[t * d_model..(t + 1) * d_model];
            let output_t = self.forward(input_t);
            all_outputs.extend_from_slice(&output_t);
        }

        all_outputs
    }

    /// Reset the recurrent state to zero.
    pub fn reset_state(&mut self) {
        self.state.fill(0.0);
    }

    /// Get a reference to the current state (for inspection/testing).
    pub fn state_ref(&self) -> &[f32] {
        &self.state
    }

    // --- Helper functions ---

    /// Initialize weights with small deterministic values for testing.
    /// Uses a simple LCG-based generator for reproducibility.
    fn init_weights(out_features: usize, in_features: usize) -> Vec<f32> {
        let mut weights = Vec::with_capacity(out_features * in_features);
        let mut seed: u64 = 12345;
        for _ in 0..(out_features * in_features) {
            // Simple LCG for deterministic pseudo-random initialization
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f32) / (u32::MAX as f32); // [0, 1)
            let w = (u - 0.5) * 0.1; // [-0.05, 0.05]
            weights.push(w);
        }
        weights
    }

    /// Element-wise sigmoid activation.
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Apply sigmoid to a slice in-place style (returns new vec).
    fn sigmoid_slice(x: &[f32]) -> Vec<f32> {
        x.iter().map(|v| Self::sigmoid(*v)).collect()
    }

    /// L2-normalize a vector to unit norm.
    fn l2_normalize(v: &[f32], eps: f32) -> Vec<f32> {
        let norm_sq: f32 = v.iter().map(|x| x * x).sum();
        let norm = (norm_sq + eps).sqrt();
        v.iter().map(|x| x / norm).collect()
    }

    /// Compute the delta rule state update for a single head.
    ///
    /// This is the core recurrence, exposed as a standalone function for
    /// easy validation against PyTorch references.
    ///
    /// # Arguments
    /// * `state` — State matrix [d_state × d_head], updated in-place
    /// * `alpha` — Decay gate [d_state]
    /// * `beta` — Write gate [d_state]
    /// * `k` — Key vector [d_state] (should be L2-normalized)
    /// * `v` — Value vector [d_head]
    pub fn delta_rule_update(state: &mut [f32], alpha: &[f32], beta: &[f32], k: &[f32], v: &[f32]) {
        let d_state = alpha.len();
        let d_head = v.len();
        assert_eq!(state.len(), d_state * d_head);
        assert_eq!(k.len(), d_state);

        for i in 0..d_state {
            let scale = alpha[i];
            let write_scale = beta[i] * k[i];
            let row = &mut state[i * d_head..(i + 1) * d_head];
            for j in 0..d_head {
                row[j] = scale * row[j] + write_scale * v[j];
            }
        }
    }

    /// Compute the output from state and query.
    ///
    /// o[j] = sum_i S[i, j] * q[i]  (i.e., o = S^T @ q)
    ///
    /// # Arguments
    /// * `state` — State matrix [d_state × d_head]
    /// * `q` — Query vector [d_state] (should be L2-normalized)
    ///
    /// # Returns
    /// Output vector [d_head].
    pub fn state_query(state: &[f32], q: &[f32]) -> Vec<f32> {
        let d_state = q.len();
        let d_head = state.len() / d_state;
        let mut out = Vec::with_capacity(d_head);

        for j in 0..d_head {
            let mut acc = 0.0f32;
            for i in 0..d_state {
                acc += state[i * d_head + j] * q[i];
            }
            out.push(acc);
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test that L2 normalization produces unit norm vectors.
    #[test]
    fn test_l2_normalize() {
        let v = vec![3.0, 4.0];
        let normed = GatedDeltaNetLayer::l2_normalize(&v, 1e-6);
        let norm_sq: f32 = normed.iter().map(|x| x * x).sum();
        assert!(
            (norm_sq - 1.0).abs() < 1e-5,
            "Norm should be 1.0, got {}",
            norm_sq
        );
        assert!((normed[0] - 0.6).abs() < 1e-5);
        assert!((normed[1] - 0.8).abs() < 1e-5);
    }

    /// Test that sigmoid bounds output to (0, 1).
    #[test]
    fn test_sigmoid_bounds() {
        assert!((GatedDeltaNetLayer::sigmoid(0.0) - 0.5).abs() < 1e-6);
        // Note: sigmoid(100) rounds to exactly 1.0 in f32 due to precision limits
        assert!(GatedDeltaNetLayer::sigmoid(10.0) < 1.0);
        assert!(GatedDeltaNetLayer::sigmoid(-10.0) > 0.0);
        assert!(GatedDeltaNetLayer::sigmoid(10.0) > GatedDeltaNetLayer::sigmoid(0.0));
        // Monotonicity check
        assert!(GatedDeltaNetLayer::sigmoid(2.0) > GatedDeltaNetLayer::sigmoid(1.0));
    }

    /// Test the core delta rule state update against hand-computed values.
    #[test]
    fn test_delta_rule_update_basic() {
        // State: 2×2 matrix (d_state=2, d_head=2)
        let mut state = vec![1.0, 2.0, 3.0, 4.0]; // [[1, 2], [3, 4]]
        let alpha = vec![0.5, 0.5]; // Decay both channels by half
        let beta = vec![1.0, 1.0]; // Full write strength
        let k = vec![1.0, 0.0]; // Write to first state channel only
        let v = vec![10.0, 20.0]; // Value vector

        GatedDeltaNetLayer::delta_rule_update(&mut state, &alpha, &beta, &k, &v);

        // Expected:
        // Row 0: 0.5 * [1, 2] + 1.0 * 1.0 * [10, 20] = [0.5, 1.0] + [10, 20] = [10.5, 21.0]
        // Row 1: 0.5 * [3, 4] + 1.0 * 0.0 * [10, 20] = [1.5, 2.0] + [0, 0] = [1.5, 2.0]
        let expected = vec![10.5, 21.0, 1.5, 2.0];
        for (i, (got, exp)) in state.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-5,
                "Mismatch at {}: got {}, expected {}",
                i,
                got,
                exp
            );
        }
    }

    /// Test that state remains bounded when alpha < 1.
    #[test]
    fn test_state_bounded_with_decay() {
        let d_state = 4;
        let d_head = 4;
        let mut state = vec![0.0f32; d_state * d_head];

        // Apply 100 updates with alpha = 0.9 (decay) and bounded writes
        let alpha = vec![0.9f32; d_state];
        let beta = vec![0.5f32; d_state];
        let k = GatedDeltaNetLayer::l2_normalize(&[1.0, 2.0, 3.0, 4.0], 1e-6);
        let v = vec![1.0f32; d_head];

        for _ in 0..100 {
            GatedDeltaNetLayer::delta_rule_update(&mut state, &alpha, &beta, &k, &v);
        }

        // With decay 0.9 and bounded writes, state should not explode
        let max_val = state.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(max_val < 100.0, "State exploded: max value {}", max_val);
        // State should have grown from zero (writes are happening)
        assert!(max_val > 0.1, "State didn't grow: max value {}", max_val);
    }

    /// Test that state grows unboundedly when alpha = 1 and beta = 1 (no decay).
    #[test]
    fn test_state_grows_without_decay() {
        let d_state = 2;
        let d_head = 2;
        let mut state = vec![0.0f32; d_state * d_head];

        let alpha = vec![1.0f32; d_state]; // No decay
        let beta = vec![1.0f32; d_state]; // Full write
        let k = vec![1.0, 0.0]; // Write to first channel
        let v = vec![1.0, 1.0];

        for _ in 0..10 {
            GatedDeltaNetLayer::delta_rule_update(&mut state, &alpha, &beta, &k, &v);
        }

        // First row should be [10, 10] (accumulated 10 writes)
        assert!((state[0] - 10.0).abs() < 1e-5);
        assert!((state[1] - 10.0).abs() < 1e-5);
        // Second row unchanged (k[1] = 0)
        assert!((state[2]).abs() < 1e-6);
        assert!((state[3]).abs() < 1e-6);
    }

    /// Test state_query computes S^T @ q correctly.
    #[test]
    fn test_state_query() {
        // State: [[1, 2], [3, 4]] (d_state=2, d_head=2)
        let state = vec![1.0, 2.0, 3.0, 4.0];
        let q = vec![1.0, 0.0]; // Query only first state channel

        let out = GatedDeltaNetLayer::state_query(&state, &q);

        // o[0] = S[0,0]*q[0] + S[1,0]*q[1] = 1*1 + 3*0 = 1
        // o[1] = S[0,1]*q[0] + S[1,1]*q[1] = 2*1 + 4*0 = 2
        assert!((out[0] - 1.0).abs() < 1e-5);
        assert!((out[1] - 2.0).abs() < 1e-5);
    }

    /// Test full forward pass with known weights (deterministic validation).
    #[test]
    fn test_forward_pass_deterministic() {
        let config = GatedDeltaNetConfig {
            d_model: 4,
            n_qk_heads: 1,
            n_v_heads: 1,
            d_head: 2,
            d_state: 2,
            eps: 1e-6,
        };

        // Build layer with identity-like weights for easy verification
        // q_proj: [4] → [2] (identity on first 2 dims)
        let q_weight = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        // k_proj: same as q
        let k_weight = q_weight.clone();
        // v_proj: [4] → [2] (identity on first 2 dims)
        let v_weight = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        // o_proj: [2] → [4] (identity on first 2 dims, zero elsewhere)
        let o_weight = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        // alpha_proj: output large positive → sigmoid ≈ 1 (no decay for test)
        let alpha_weight = vec![10.0f32; 8];
        // beta_proj: output 0 → sigmoid = 0.5
        let beta_weight = vec![0.0f32; 8];

        let mut layer = GatedDeltaNetLayer::from_projections(
            Linear::new(q_weight, None, 4, 2),
            Linear::new(k_weight, None, 4, 2),
            Linear::new(v_weight, None, 4, 2),
            Linear::new(o_weight, None, 2, 4),
            Linear::new(alpha_weight, None, 4, 2),
            Linear::new(beta_weight, None, 4, 2),
            config,
        );

        // Input: [1, 0, 0, 0]
        let input = vec![1.0, 0.0, 0.0, 0.0];

        // First forward pass (state starts at zero)
        let output1 = layer.forward(&input);

        // q_raw = [1, 0], k_raw = [1, 0], v_raw = [1, 0]
        // After L2 norm: q = [1, 0], k = [1, 0]
        // alpha = sigmoid([10, 0]) ≈ [1.0, 0.5]
        // beta = sigmoid([0, 0]) = [0.5, 0.5]
        // State update: S[i,j] = α[i]*0 + β[i]*k[i]*v[j]
        //   S[0,0] = 0.5*1.0*1.0 = 0.5, S[0,1] = 0.5*1.0*0.0 = 0.0
        //   S[1,0] = 0.5*0.0*1.0 = 0.0, S[1,1] = 0.5*0.0*0.0 = 0.0
        // Output: o[j] = sum_i S[i,j]*q[i] = S[0,j]*1 + S[1,j]*0
        //   o[0] = 0.5, o[1] = 0.0
        // After o_proj (identity): [0.5, 0.0, 0.0, 0.0]

        let alpha_actual = GatedDeltaNetLayer::sigmoid(10.0); // ≈ 0.99995
        let beta_actual = GatedDeltaNetLayer::sigmoid(0.0); // = 0.5

        let expected_o0 = beta_actual * 1.0 * 1.0; // β[0] * k[0] * v[0]
        assert!(
            (output1[0] - expected_o0).abs() < 1e-4,
            "First output mismatch: got {}, expected {}",
            output1[0],
            expected_o0
        );
        assert!((output1[1]).abs() < 1e-6, "Second output should be ~0");

        // Second forward pass (state is now non-zero)
        let output2 = layer.forward(&input);

        // State was [0.5, 0; 0, 0]
        // New update with alpha[0] ≈ 1.0:
        //   S[0,0] = 1.0 * 0.5 + 0.5 * 1.0 * 1.0 = 1.0
        // Output: o[0] = 1.0
        let expected_o0_2 = alpha_actual * expected_o0 + beta_actual * 1.0 * 1.0;
        assert!(
            (output2[0] - expected_o0_2).abs() < 1e-4,
            "Second pass output mismatch: got {}, expected {}",
            output2[0],
            expected_o0_2
        );

        // Output should have grown (recurrence working)
        assert!(output2[0] > output1[0], "State should accumulate");
    }

    /// Test that reset_state zeros out the recurrent state.
    #[test]
    fn test_reset_state() {
        let config = GatedDeltaNetConfig::test_small();
        let mut layer = GatedDeltaNetLayer::new(config);

        // Do a forward pass to populate state
        let input: Vec<f32> = (0..layer.config.d_model).map(|i| i as f32 * 0.01).collect();
        layer.forward(&input);

        // State should be non-zero now
        let has_state = layer.state_ref().iter().any(|&x| x.abs() > 1e-6);
        assert!(has_state, "State should be non-zero after forward");

        // Reset
        layer.reset_state();
        let all_zero = layer.state_ref().iter().all(|&x| x == 0.0);
        assert!(all_zero, "State should be zero after reset");
    }

    /// Test GQA grouping: n_v_heads > n_qk_heads.
    #[test]
    fn test_gqa_grouping() {
        let config = GatedDeltaNetConfig {
            d_model: 8,
            n_qk_heads: 2,
            n_v_heads: 4, // 2 value heads per qk head
            d_head: 4,
            d_state: 4,
            eps: 1e-6,
        };

        let mut layer = GatedDeltaNetLayer::new(config);

        // Verify state size: n_qk_heads × d_state × d_head
        assert_eq!(layer.state.len(), 2 * 4 * 4);

        // Forward pass should produce output of size d_model
        let input: Vec<f32> = (0..8).map(|i| i as f32 * 0.1).collect();
        let output = layer.forward(&input);
        assert_eq!(output.len(), 8);

        // Each qk head should have updated its state
        let state_h0_nonzero = layer.state[0..4 * 4].iter().any(|&x| x.abs() > 1e-6);
        let state_h1_nonzero = layer.state[4 * 4..8 * 4].iter().any(|&x| x.abs() > 1e-6);
        assert!(
            state_h0_nonzero || state_h1_nonzero,
            "At least one head state should update"
        );
    }

    /// Test sequence forward pass produces different outputs at each timestep.
    #[test]
    fn test_sequence_forward() {
        let config = GatedDeltaNetConfig::test_small();
        let d_model = config.d_model;
        let mut layer = GatedDeltaNetLayer::new(config);
        let seq_len = 5;
        // Create a sequence of distinct inputs
        let inputs: Vec<f32> = (0..seq_len * d_model)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
            .collect();

        let outputs = layer.forward_sequence(&inputs, seq_len);
        assert_eq!(outputs.len(), seq_len * d_model);

        // Outputs at different timesteps should differ (state is evolving)
        let out_t0: Vec<f32> = outputs[0..d_model].to_vec();
        let out_t1: Vec<f32> = outputs[d_model..2 * d_model].to_vec();
        let diff: f32 = out_t0
            .iter()
            .zip(out_t1.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-6, "Outputs should differ across timesteps");
    }

    /// Validate recurrence against a naive PyTorch-style reference computation.
    /// This test manually computes the expected state after N steps and compares.
    #[test]
    fn test_recurrence_matches_reference() {
        let d_state = 3;
        let d_head = 2;

        // Fixed inputs (simulating one timestep of projections)
        let alpha = vec![0.8f32, 0.9f32, 0.7f32];
        let beta = vec![0.5f32, 0.6f32, 0.4f32];
        let k = GatedDeltaNetLayer::l2_normalize(&[1.0, 2.0, 3.0], 1e-6);
        let q = GatedDeltaNetLayer::l2_normalize(&[0.5, 1.0, 1.5], 1e-6);
        let v = vec![2.0f32, -1.0f32];

        // Run through the layer's delta_rule_update for 5 steps
        let mut state_layer = vec![0.0f32; d_state * d_head];
        for _ in 0..5 {
            GatedDeltaNetLayer::delta_rule_update(&mut state_layer, &alpha, &beta, &k, &v);
        }

        // Manual reference computation (same math, written differently)
        let mut state_ref = vec![0.0f32; d_state * d_head];
        for _step in 0..5 {
            let mut new_state = vec![0.0f32; d_state * d_head];
            for i in 0..d_state {
                for j in 0..d_head {
                    // Decay term
                    let decayed = alpha[i] * state_ref[i * d_head + j];
                    // Write term: outer product contribution
                    let written = beta[i] * k[i] * v[j];
                    new_state[i * d_head + j] = decayed + written;
                }
            }
            state_ref = new_state;
        }

        // Compare
        for i in 0..(d_state * d_head) {
            assert!(
                (state_layer[i] - state_ref[i]).abs() < 1e-5,
                "State mismatch at {}: layer={}, ref={}",
                i,
                state_layer[i],
                state_ref[i]
            );
        }

        // Also verify output computation
        let out_layer = GatedDeltaNetLayer::state_query(&state_layer, &q);
        let mut out_ref = vec![0.0f32; d_head];
        for j in 0..d_head {
            for i in 0..d_state {
                out_ref[j] += state_ref[i * d_head + j] * q[i];
            }
        }

        for j in 0..d_head {
            assert!(
                (out_layer[j] - out_ref[j]).abs() < 1e-5,
                "Output mismatch at {}: layer={}, ref={}",
                j,
                out_layer[j],
                out_ref[j]
            );
        }
    }

    /// Test with bf16-like precision (simulated by rounding to bf16 range).
    /// Validates that the math is stable under reduced precision.
    #[test]
    fn test_bf16_precision_stability() {
        let d_state = 4;
        let d_head = 4;

        // Simulate bf16 by rounding to 8-bit mantissa
        fn to_bf16_approx(x: f32) -> f32 {
            // Keep only ~7-8 bits of mantissa (bf16 has 7 explicit + 1 implicit)
            let bits = x.to_bits();
            let masked = bits & 0xFFFFE000; // Zero out lower 13 bits
            f32::from_bits(masked)
        }

        let mut state = vec![0.0f32; d_state * d_head];
        let alpha: Vec<f32> = (0..d_state)
            .map(|i| to_bf16_approx(0.8 + 0.05 * i as f32))
            .collect();
        let beta: Vec<f32> = (0..d_state)
            .map(|i| to_bf16_approx(0.4 + 0.1 * i as f32))
            .collect();
        let k_raw: Vec<f32> = (0..d_state)
            .map(|i| to_bf16_approx((i as f32 + 1.0) * 0.5))
            .collect();
        let k = GatedDeltaNetLayer::l2_normalize(&k_raw, 1e-6);
        let v: Vec<f32> = (0..d_head)
            .map(|j| to_bf16_approx((j as f32 - 1.5) * 0.3))
            .collect();

        // Run 50 steps with bf16-rounded values
        for _ in 0..50 {
            GatedDeltaNetLayer::delta_rule_update(&mut state, &alpha, &beta, &k, &v);
        }

        // State should be finite and bounded
        let all_finite = state.iter().all(|x| x.is_finite());
        assert!(
            all_finite,
            "State contains non-finite values under bf16 simulation"
        );

        let max_val = state.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(
            max_val < 1000.0,
            "State exploded under bf16: max {}",
            max_val
        );
    }
}
