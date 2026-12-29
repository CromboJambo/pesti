//! Hybrid block scheduling for Qwen3.5 hybrid models.
//!
//! Qwen3.5 uses a mixture of standard attention and Gated DeltaNet layers.
//! For example, Qwen3.5-9B has 32 layers: full attention on layers
//! [3, 7, 11, 15, 19, 23, 27, 31] (every 4th), Gated DeltaNet on the rest.
//!
//! This module provides:
//! - [`AttentionType`]: Per-layer attention mechanism selector
//! - [`HybridDeltaNetConfig`]: Configuration for Qwen3.5 hybrid DeltaNet layers
//! - [`QwenHybridDeltaNetLayer`]: The DeltaNet attention mechanism (Q/K/V projections + recurrent state)
//! - [`DeltaNetLayer`]: Complete transformer layer using DeltaNet attention (norms + DeltaNet + FFN)
//! - [`HybridBlock`]: Enum dispatching between standard and DeltaNet layers
//!
//! ## Qwen3.5 DeltaNet Tensor Layout
//!
//! ```text
//! linear_attn.in_proj_qkv.weight    (d_model × 2·d_head·n_qk_heads) — fused Q, K projections
//! linear_attn.in_proj_z.weight      (d_model × d_head·n_v_heads)    — value projection
//! linear_attn.in_proj_ba.weight     (d_model × 2·n_v_heads)         — fused β and α gates
//! linear_attn.dt_bias               (n_v_heads,)                    — Δ bias per V head
//! linear_attn.A_log                 (n_v_heads,)                    — log decay rates
//! linear_attn.norm.weight           (d_head,)                       — RMSNorm scale
//! linear_attn.out_proj.weight       (d_head·n_v_heads × d_model)    — output projection
//! ```
//!
//! ## Forward Pass (per V head h)
//!
//! 1. q_h, k_h = in_proj_qkv(x) split into Q and K parts (from n_qk_heads)
//! 2. v_h = in_proj_z(x)
//! 3. β_h, α_gate_h = in_proj_ba(x) — per-V-head scalar gates
//! 4. dt_h = softplus(dt_bias[h] + α_gate_h)
//! 5. decay_h = exp(-exp(A_log[h]) · dt_h)
//! 6. S_t[h] = decay_h ⊙ S_{t-1}[h] + β_h · (v_h ⊗ k_h)  — delta rule update
//! 7. o_h = S_t[h]^T · q_h                                — readout
//! 8. out = out_proj(concat(o_h))

use crate::Result;
use crate::transformer::layer::{FeedForward, TransformerLayer};
use crate::transformer::linear::Linear;
use crate::transformer::qwen35_deltanet::Qwen35DeltaNetLayer;
use crate::transformer::rms_norm::RmsNorm;

/// Per-layer attention mechanism type for hybrid models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AttentionType {
    /// Standard full self-attention with KV cache.
    FullAttention,
    /// Gated DeltaNet linear attention (recurrent state).
    GatedDeltaNet,
}

impl std::fmt::Display for AttentionType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AttentionType::FullAttention => write!(f, "full"),
            AttentionType::GatedDeltaNet => write!(f, "gated_delta_net"),
        }
    }
}

/// Configuration for Qwen3.5 hybrid DeltaNet layers.
#[derive(Debug, Clone)]
pub struct HybridDeltaNetConfig {
    /// Model hidden dimension (d_model).
    pub d_model: usize,
    /// Number of query/key heads for DeltaNet.
    pub n_qk_heads: usize,
    /// Number of value heads for DeltaNet.
    pub n_v_heads: usize,
    /// Head dimension (d_head = d_k = d_v).
    pub d_head: usize,
    /// Recurrent state dimension per head (typically d_head).
    pub d_state: usize,
    /// RMSNorm epsilon.
    pub eps: f32,
}

impl HybridDeltaNetConfig {
    /// Qwen3.5-9B hybrid configuration.
    pub fn qwen3_5_9b() -> Self {
        // Qwen3.5-9B: d_model=4096, 32 layers
        // Standard attention: 32 heads × 128 = 4096
        // DeltaNet: n_qk_heads=32, n_v_heads=32, d_head=128
        Self {
            d_model: 4096,
            n_qk_heads: 32,
            n_v_heads: 32,
            d_head: 128,
            d_state: 128,
            eps: 1e-6,
        }
    }

    /// Qwen3.5-4B hybrid configuration.
    pub fn qwen3_5_4b() -> Self {
        // Qwen3.5-4B: d_model=2560, 32 layers
        // Standard attention: 16 heads × 128 = 2048 (with GQA)
        // DeltaNet: n_qk_heads=16, n_v_heads=16, d_head=128
        Self {
            d_model: 2560,
            n_qk_heads: 16,
            n_v_heads: 16,
            d_head: 128,
            d_state: 128,
            eps: 1e-6,
        }
    }

    /// Qwen3.5-2B hybrid configuration.
    pub fn qwen3_5_2b() -> Self {
        // Qwen3.5-2B: d_model=2048, 24 layers
        // DeltaNet: n_qk_heads=16, n_v_heads=16, d_head=128
        Self {
            d_model: 2048,
            n_qk_heads: 16,
            n_v_heads: 16,
            d_head: 128,
            d_state: 128,
            eps: 1e-6,
        }
    }

    /// Qwen3.5-0.8B hybrid configuration.
    pub fn qwen3_5_0_8b() -> Self {
        // Qwen3.5-0.8B: d_model=1024, 24 layers
        // DeltaNet: n_qk_heads=16, n_v_heads=16, d_head=64
        Self {
            d_model: 1024,
            n_qk_heads: 16,
            n_v_heads: 16,
            d_head: 64,
            d_state: 64,
            eps: 1e-6,
        }
    }

    /// Small test configuration.
    pub fn test_small() -> Self {
        Self {
            d_model: 64,
            n_qk_heads: 2,
            n_v_heads: 2,
            d_head: 8,
            d_state: 8,
            eps: 1e-5,
        }
    }

    /// Total Q+K projection output dimension.
    pub fn qk_dim(&self) -> usize {
        2 * self.d_head * self.n_qk_heads
    }

    /// Total V projection output dimension.
    pub fn v_dim(&self) -> usize {
        self.d_head * self.n_v_heads
    }

    /// Total gate projection output dimension (β and α per V head).
    pub fn gate_dim(&self) -> usize {
        2 * self.n_v_heads
    }
}

/// Recurrent state for a single DeltaNet layer.
/// Stored as [n_v_heads][d_state][d_head] — one state matrix per V head.
#[derive(Debug)]
pub struct DeltaNetState {
    /// Per-head recurrent states: S[h] ∈ R^{d_state × d_head}.
    pub states: Vec<Vec<Vec<f32>>>,
    /// Whether the state has been initialized (non-zero).
    pub is_initialized: bool,
}

impl DeltaNetState {
    /// Create a new zero-initialized state for all heads.
    pub fn new_for_heads(n_v_heads: usize, d_state: usize, d_head: usize) -> Self {
        let mut states = Vec::with_capacity(n_v_heads);
        for _ in 0..n_v_heads {
            states.push(vec![vec![0.0f32; d_head]; d_state]);
        }
        Self {
            states,
            is_initialized: false,
        }
    }

    /// Reset all states to zero.
    pub fn reset(&mut self) {
        for head_states in &mut self.states {
            for row in head_states.iter_mut() {
                row.fill(0.0);
            }
        }
        self.is_initialized = false;
    }

    /// Number of heads this state tracks.
    pub fn n_heads(&self) -> usize {
        self.states.len()
    }
}

/// Qwen3.5-specific Gated DeltaNet attention mechanism.
///
/// Matches the actual GGUF tensor layout for Qwen3.5 hybrid models:
/// - Fused Q+K projection (`in_proj_qkv`) with n_qk_heads
/// - Separate V projection (`in_proj_z`) with n_v_heads
/// - Fused per-head scalar gates (`in_proj_ba`) with 2·n_v_heads outputs
/// - Per-V-head `dt_bias` and `A_log` for decay computation
/// - RMSNorm over head dimension before output projection
pub struct QwenHybridDeltaNetLayer {
    /// Layer index within the model.
    pub layer_idx: usize,
    /// DeltaNet configuration.
    pub config: HybridDeltaNetConfig,

    // Projections (matching Qwen3.5 GGUF tensor names)
    /// Fused Q+K projection: d_model → 2·d_head·n_qk_heads
    pub in_proj_qkv: Linear,
    /// V projection: d_model → d_head·n_v_heads
    pub in_proj_z: Linear,
    /// Fused β+α gate projection: d_model → 2·n_v_heads (per-V-head scalars)
    pub in_proj_ba: Linear,

    // Per-V-head scalar parameters
    /// Δ bias per V head: [n_v_heads]
    pub dt_bias: Vec<f32>,
    /// Log decay rates per V head: [n_v_heads]
    pub a_log: Vec<f32>,

    // Normalization and output
    /// RMSNorm over d_head dimension (applied to readout before out_proj).
    pub norm: RmsNorm,
    /// Output projection: d_head·n_v_heads → d_model
    pub out_proj: Linear,

    // Recurrent state (maintained across forward calls)
    /// Per-V-head recurrent states for autoregressive decoding.
    pub state: DeltaNetState,
}

impl std::fmt::Debug for QwenHybridDeltaNetLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QwenHybridDeltaNetLayer")
            .field("layer_idx", &self.layer_idx)
            .field("config", &self.config)
            .finish()
    }
}

impl QwenHybridDeltaNetLayer {
    /// Create a new layer with the given configuration and weights.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layer_idx: usize,
        config: HybridDeltaNetConfig,
        in_proj_qkv: Linear,
        in_proj_z: Linear,
        in_proj_ba: Linear,
        dt_bias: Vec<f32>,
        a_log: Vec<f32>,
        norm: RmsNorm,
        out_proj: Linear,
    ) -> Self {
        assert_eq!(dt_bias.len(), config.n_v_heads, "dt_bias length mismatch");
        assert_eq!(a_log.len(), config.n_v_heads, "a_log length mismatch");

        Self {
            layer_idx,
            config: config.clone(),
            in_proj_qkv,
            in_proj_z,
            in_proj_ba,
            dt_bias,
            a_log,
            norm,
            out_proj,
            state: DeltaNetState::new_for_heads(config.n_v_heads, config.d_state, config.d_head),
        }
    }

    /// Build from f32 weight bytes (for GGUF loading).
    #[allow(clippy::too_many_arguments)]
    pub fn from_f32_weights(
        layer_idx: usize,
        config: HybridDeltaNetConfig,
        in_proj_qkv_data: &[u8],
        in_proj_z_data: &[u8],
        in_proj_ba_data: &[u8],
        dt_bias_data: &[f32],
        a_log_data: &[f32],
        norm_weight_data: &[f32],
        out_proj_data: &[u8],
    ) -> Result<Self> {
        let d_model = config.d_model;
        let qk_dim = config.qk_dim();
        let v_dim = config.v_dim();
        let gate_dim = config.gate_dim();

        // in_proj_qkv: [d_model, 2*d_head*n_qk_heads] in GGUF → Linear needs [out, in]
        let in_proj_qkv =
            Linear::from_f32_weight_with_dims(in_proj_qkv_data, None, d_model, qk_dim);
        let in_proj_z = Linear::from_f32_weight_with_dims(in_proj_z_data, None, d_model, v_dim);
        let in_proj_ba =
            Linear::from_f32_weight_with_dims(in_proj_ba_data, None, d_model, gate_dim);

        // out_proj: [d_head*n_v_heads, d_model] in GGUF → Linear needs [out, in]
        let out_proj = Linear::from_f32_weight_with_dims(out_proj_data, None, v_dim, d_model);

        let norm = RmsNorm::new(norm_weight_data.to_vec(), config.eps);

        Ok(Self::new(
            layer_idx,
            config,
            in_proj_qkv,
            in_proj_z,
            in_proj_ba,
            dt_bias_data.to_vec(),
            a_log_data.to_vec(),
            norm,
            out_proj,
        ))
    }

    /// Reset recurrent state (call before starting a new sequence).
    pub fn reset_state(&mut self) {
        self.state.reset();
    }

    /// Compute softplus activation: log(1 + exp(x)).
    #[inline]
    fn softplus(x: f32) -> f32 {
        if x > 20.0 {
            x // saturation
        } else if x < -20.0 {
            0.0 // underflow
        } else {
            (1.0 + x.exp()).ln()
        }
    }

    /// Forward pass for a single token (autoregressive decoding).
    ///
    /// Updates the recurrent state and returns the attention output.
    /// This is the O(1) per-token path for DeltaNet layers.
    pub fn forward(&mut self, x: &[f32]) -> Vec<f32> {
        let d_model = self.config.d_model;
        let n_qk_heads = self.config.n_qk_heads;
        let n_v_heads = self.config.n_v_heads;
        let d_head = self.config.d_head;
        let d_state = self.config.d_state;

        assert_eq!(x.len(), d_model, "input dimension mismatch");

        // 1. Project to Q, K (fused): output is [2*d_head*n_qk_heads]
        let qk = self.in_proj_qkv.forward(x, 1);
        // 2. Project to V: output is [d_head*n_v_heads]
        let v = self.in_proj_z.forward(x, 1);
        // 3. Project to gates (β and α per V head): output is [2*n_v_heads]
        let gates = self.in_proj_ba.forward(x, 1);

        // 4. Compute per-V-head dt and decay, update state, readout
        let mut outputs = vec![0.0f32; d_head * n_v_heads];

        for h in 0..n_v_heads {
            // For GQA-like DeltaNet: map V head h to QK head
            // If n_qk_heads == n_v_heads, direct mapping
            // If n_qk_heads < n_v_heads, round-robin: qk_head = h % n_qk_heads
            let qk_head = if n_qk_heads >= n_v_heads {
                h.min(n_qk_heads - 1)
            } else {
                h % n_qk_heads
            };

            // Extract q_h, k_h from fused QK projection
            let q_start = qk_head * d_head;
            let q_end = q_start + d_head;
            let k_start = n_qk_heads * d_head + qk_head * d_head;
            let k_end = k_start + d_head;

            let q_h: Vec<f32> = qk[q_start..q_end].to_vec();
            let k_h: Vec<f32> = qk[k_start..k_end].to_vec();

            // Extract v_h
            let v_start = h * d_head;
            let v_end = v_start + d_head;
            let v_h: Vec<f32> = v[v_start..v_end].to_vec();

            // Extract per-V-head scalar gates
            let beta_h = gates[h]; // write gate (scalar)
            let alpha_gate_h = gates[n_v_heads + h]; // decay modulation (scalar)

            // Compute dt with softplus and bias
            let dt_h = Self::softplus(self.dt_bias[h] + alpha_gate_h);

            // Compute decay rate: exp(ssm_a[h] * dt)
            // GGUF ssm_a stores -exp(A_Log) (converted during HF→GGUF), so we use it directly.
            // This matches llama.cpp: gate = ssm_a * softplus(alpha), then exp(gate) for decay.
            let decay_h = (self.a_log[h] * dt_h).exp();

            // 5. Delta rule state update:
            //    S_t[h] = decay_h ⊙ S_{t-1}[h] + β_h · (v_h ⊗ k_h)
            //
            // S is [d_state × d_head]. For Qwen3.5, d_state = d_head typically.
            // v_h is [d_head], k_h is [d_head]. The outer product v⊗k gives [d_head × d_head].
            let beta_sigmoid = 1.0 / (1.0 + (-beta_h).exp()); // sigmoid for write gate

            if d_head == d_state {
                // Standard case: d_head == d_state
                let state_h = &mut self.state.states[h];
                for s in 0..d_state {
                    for k in 0..d_head {
                        let outer = v_h[s] * k_h[k];
                        state_h[s][k] = decay_h * state_h[s][k] + beta_sigmoid * outer;
                    }
                }
            } else {
                // d_head != d_state: use first min(d_head, d_state) dimensions
                let dim = d_head.min(d_state);
                let state_h = &mut self.state.states[h];
                for s in 0..dim {
                    for k in 0..d_head {
                        let outer = v_h[s] * k_h[k];
                        state_h[s][k] = decay_h * state_h[s][k] + beta_sigmoid * outer;
                    }
                }
            }

            // 6. Readout: o_h = S_t[h]^T · q_h
            //    S is [d_state × d_head], q is [d_head], result is [d_state]
            //    Output dimension for this head is min(d_head, d_state)
            let state_h = &self.state.states[h];
            let readout_dim = d_head.min(d_state);
            for s in 0..readout_dim {
                let mut dot = 0.0f32;
                for k in 0..d_head {
                    dot += state_h[s][k] * q_h[k];
                }
                outputs[h * d_head + s] = dot;
            }
        }

        // 7. RMSNorm over head dimension (applied per position across heads)
        //    For single-token case, normalize the output vector
        let normalized = self.norm.forward(&outputs, 1);

        // 8. Output projection
        self.out_proj.forward(&normalized, 1)
    }

    /// Forward pass for a batch of tokens (prefill).
    ///
    /// Processes tokens sequentially to maintain correct recurrent state.
    /// For production, this should be replaced with a chunked parallel scan
    /// (see Phase 2 GPU kernel work).
    pub fn forward_batch(&mut self, x: &[Vec<f32>]) -> Vec<Vec<f32>> {
        x.iter().map(|token| self.forward(token)).collect()
    }

    /// Get the current state for a specific head (for debugging/profiling).
    pub fn get_head_state(&self, head: usize) -> Option<&Vec<Vec<f32>>> {
        self.state.states.get(head)
    }

    /// Compute state norm for monitoring (useful for detecting divergence).
    pub fn state_norm(&self) -> f32 {
        let mut sum_sq = 0.0f64;
        for head_states in &self.state.states {
            for row in head_states {
                for val in row {
                    sum_sq += (*val as f64) * (*val as f64);
                }
            }
        }
        (sum_sq.sqrt()) as f32
    }
}

/// MoE (Mixture of Experts) FFN layer for Qwen3.8-Flash-Next style models.
///
/// Stores 3D expert weight tensors [out_dim × in_dim × n_experts] plus a
/// shared expert and router gate. At inference time, the router selects
/// `n_expert_used` experts per token and computes a weighted sum of their outputs.
pub struct MoeFFNLayer {
    /// Gate projection weights: [n_ff_exp × n_embd × n_experts]
    pub gate_exps: Vec<f32>,
    /// Up projection weights: [n_ff_exp × n_embd × n_experts]
    pub up_exps: Vec<f32>,
    /// Down projection weights: [n_embd × n_ff_exp × n_experts]
    pub down_exps: Vec<f32>,
    /// Shared expert gate weight: [n_ff_exp × n_embd]
    pub shared_gate: Vec<f32>,
    /// Shared expert up weight: [n_ff_exp × n_embd]
    pub shared_up: Vec<f32>,
    /// Shared expert down weight: [n_embd × n_ff_exp]
    pub shared_down: Vec<f32>,
    /// Router gate weight: [n_experts × n_embd]
    pub router_gate: Vec<f32>,
    /// Shared expert gate scale (sigmoid gate): [n_embd]
    /// Applied as: shared_out *= sigmoid(shexp_gate_scale @ x)
    pub shexp_gate_scale: Vec<f32>,
    /// Number of experts.
    pub n_experts: usize,
    /// Number of experts used per token (top-k).
    pub n_expert_used: usize,
    /// Expert intermediate dimension (n_ff_exp).
    pub n_ff_exp: usize,
    /// Model embedding dimension for FFN input (n_embd).
    pub n_embd: usize,
}

impl std::fmt::Debug for MoeFFNLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MoeFFNLayer")
            .field("n_experts", &self.n_experts)
            .field("n_expert_used", &self.n_expert_used)
            .field("n_ff_exp", &self.n_ff_exp)
            .field("n_embd", &self.n_embd)
            .finish()
    }
}

impl MoeFFNLayer {
    /// Compute SwiGLU activation: x * sigmoid(x).
    #[inline]
    fn swiglu(x: f32) -> f32 {
        let sig = 1.0 / (1.0 + (-x).exp());
        x * sig
    }

    /// Forward pass for a single token through the MoE FFN.
    ///
    /// 1. Router computes expert scores and selects top-k experts
    /// 2. Each selected expert computes SwiGLU: down(swiglu(gate(x)) * up(x))
    /// 3. Shared expert always runs
    /// 4. Weighted sum of all expert outputs + gated shared expert output
    ///
    /// Tensor layouts (GGUF convention):
    /// - router_gate: [n_embd][n_experts] — score[e] = sum_i W[i*n_experts+e] * x[i]
    /// - gate_exps/up_exps: [n_embd][n_ff_exp][n_experts]
    /// - down_exps: [n_ff_exp][n_embd][n_experts]
    /// - shared_gate/shared_up: [n_ff_exp][n_embd] (ML convention)
    /// - shared_down: [n_embd][n_ff_exp] (ML convention)
    /// - shexp_gate_scale: [n_embd] — scalar gate = sigmoid(sum_i W[i]*x[i])
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let n_embd = self.n_embd;
        let n_ff_exp = self.n_ff_exp;
        let n_experts = self.n_experts;
        let k = self.n_expert_used;

        assert_eq!(x.len(), n_embd, "input dimension mismatch");

        // 1. Router: compute scores for all experts
        //    GGUF layout [n_embd][n_experts]: score[e] = sum_i W[i*n_experts + e] * x[i]
        let mut scores = vec![0.0f32; n_experts];
        for i in 0..n_embd {
            let xi = x[i];
            for e in 0..n_experts {
                scores[e] += self.router_gate[i * n_experts + e] * xi;
            }
        }

        // 2. Select top-k experts
        let mut expert_indices: Vec<(usize, f32)> =
            scores.iter().enumerate().map(|(i, &s)| (i, s)).collect();
        expert_indices.sort_by(|a, b| b.1.total_cmp(&a.1));
        let selected: Vec<usize> = expert_indices[..k].iter().map(|&(i, _)| i).collect();
        let selected_scores: Vec<f32> = expert_indices[..k].iter().map(|&(_, s)| s).collect();

        // 3. Softmax over selected scores for weighting
        let max_score = selected_scores
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut weights: Vec<f32> = selected_scores
            .iter()
            .map(|&s| (s - max_score).exp())
            .collect();
        let weight_sum: f32 = weights.iter().sum();
        for w in weights.iter_mut() {
            *w /= weight_sum;
        }

        // 4. Compute expert outputs
        let mut output = vec![0.0f32; n_embd];

        for (idx, &expert_id) in selected.iter().enumerate() {
            let weight = weights[idx];

            // Compute intermediate: gate(x) and up(x) for this expert
            // GGUF layout [n_embd][n_ff_exp][n_experts]: W[i][j][e] at offset i*n_ff_exp*n_experts + j*n_experts + e
            let mut gated = vec![0.0f32; n_ff_exp];
            let mut up_out = vec![0.0f32; n_ff_exp];
            for j in 0..n_ff_exp {
                let mut g_dot = 0.0f32;
                let mut u_dot = 0.0f32;
                for i in 0..n_embd {
                    g_dot +=
                        self.gate_exps[i * n_ff_exp * n_experts + j * n_experts + expert_id] * x[i];
                    u_dot +=
                        self.up_exps[i * n_ff_exp * n_experts + j * n_experts + expert_id] * x[i];
                }
                gated[j] = Self::swiglu(g_dot);
                up_out[j] = u_dot;
            }

            // SwiGLU: gated * up
            let mut intermediate = vec![0.0f32; n_ff_exp];
            for j in 0..n_ff_exp {
                intermediate[j] = gated[j] * up_out[j];
            }

            // Down projection — GGUF layout [n_ff_exp][n_embd][n_experts]: W[i][j][e] at offset i*n_embd*n_experts + j*n_experts + e
            for j in 0..n_embd {
                let mut dot = 0.0f32;
                for i in 0..n_ff_exp {
                    dot += self.down_exps[i * n_embd * n_experts + j * n_experts + expert_id]
                        * intermediate[i];
                }
                output[j] += weight * dot;
            }
        }

        // 5. Shared expert (always runs, no routing weight)
        //    ML layout [n_ff_exp][n_embd]: out[j] = sum_i W[j*n_embd + i] * x[i]
        let mut shared_gated = vec![0.0f32; n_ff_exp];
        let mut shared_up_out = vec![0.0f32; n_ff_exp];
        for j in 0..n_ff_exp {
            let mut g_dot = 0.0f32;
            let mut u_dot = 0.0f32;
            for i in 0..n_embd {
                g_dot += self.shared_gate[j * n_embd + i] * x[i];
                u_dot += self.shared_up[j * n_embd + i] * x[i];
            }
            shared_gated[j] = Self::swiglu(g_dot);
            shared_up_out[j] = u_dot;
        }

        let mut shared_intermediate = vec![0.0f32; n_ff_exp];
        for j in 0..n_ff_exp {
            shared_intermediate[j] = shared_gated[j] * shared_up_out[j];
        }

        // Shared down projection — ML layout [n_embd][n_ff_exp]: out[j] = sum_i W[j*n_ff_exp + i] * x[i]
        let mut shared_down_out = vec![0.0f32; n_embd];
        for j in 0..n_embd {
            let mut dot = 0.0f32;
            for i in 0..n_ff_exp {
                dot += self.shared_down[j * n_ff_exp + i] * shared_intermediate[i];
            }
            shared_down_out[j] = dot;
        }

        // Apply sigmoid gate (scalar): gate_val = sigmoid(sum_i W[i] * x[i])
        let mut gate_scalar = 0.0f32;
        for i in 0..n_embd {
            gate_scalar += self.shexp_gate_scale[i] * x[i];
        }
        let gate_val = 1.0 / (1.0 + (-gate_scalar).exp());

        // Combine: routed experts + gated shared expert
        for j in 0..n_embd {
            output[j] += gate_val * shared_down_out[j];
        }

        output
    }
}

/// Complete transformer layer using Gated DeltaNet attention.
///
/// Mirrors [`TransformerLayer`] but replaces standard attention with the
/// recurrent DeltaNet mechanism. Both block types in a Qwen3.5 hybrid model
/// share the same sub-layer structure:
///   1. x = x + delta_net(RMSNorm(x))     [attention sub-layer]
///   2. x = x + ffn(RMSNorm(x))           [FFN sub-layer]
pub struct DeltaNetLayer {
    /// Input layernorm (before attention).
    pub attention_norm: RmsNorm,
    /// The DeltaNet attention mechanism.
    pub delta_net: QwenHybridDeltaNetLayer,
    /// Post-attention layernorm (before FFN).
    pub ffn_norm: RmsNorm,
    /// Feed-forward network with SwiGLU activation.
    pub feed_forward: FeedForwardType,
}

/// FFN type for DeltaNet layers — either dense or MoE.
pub enum FeedForwardType {
    /// Standard dense SwiGLU FFN.
    Dense(FeedForward),
    /// Mixture of Experts FFN (Qwen3.8-Flash-Next style).
    Moe(MoeFFNLayer),
}

impl std::fmt::Debug for FeedForwardType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FeedForwardType::Dense(_) => write!(f, "FeedForwardType::Dense"),
            FeedForwardType::Moe(moe) => write!(f, "FeedForwardType::Moe({:?})", moe),
        }
    }
}

impl FeedForwardType {
    /// Forward pass for a single token.
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        match self {
            FeedForwardType::Dense(ffn) => ffn.forward(x, 1),
            FeedForwardType::Moe(moe) => moe.forward(x),
        }
    }
}

impl std::fmt::Debug for DeltaNetLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeltaNetLayer")
            .field("attention_norm", &self.attention_norm)
            .field("delta_net", &self.delta_net)
            .field("ffn_norm", &self.ffn_norm)
            .finish()
    }
}

impl DeltaNetLayer {
    /// Create a new DeltaNet layer.
    pub fn new(
        attention_norm: RmsNorm,
        delta_net: QwenHybridDeltaNetLayer,
        ffn_norm: RmsNorm,
        feed_forward: FeedForwardType,
    ) -> Self {
        Self {
            attention_norm,
            delta_net,
            ffn_norm,
            feed_forward,
        }
    }

    /// Build from GGUF weight data (dense FFN).
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf_weights(
        layer_idx: usize,
        config: HybridDeltaNetConfig,
        // DeltaNet mechanism weights
        in_proj_qkv_data: &[u8],
        in_proj_z_data: &[u8],
        in_proj_ba_data: &[u8],
        dt_bias_data: &[f32],
        a_log_data: &[f32],
        norm_weight_data: &[f32],
        out_proj_data: &[u8],
        // Layer norms and FFN weights
        attention_norm_data: &[f32],
        ffn_norm_data: &[f32],
        w1_data: &[u8],
        w2_data: &[u8],
        w3_data: &[u8],
        ffn_intermediate_dim: usize,
        eps: f32,
    ) -> Result<Self> {
        let d_model = config.d_model;

        // Build DeltaNet mechanism
        let delta_net = QwenHybridDeltaNetLayer::from_f32_weights(
            layer_idx,
            config,
            in_proj_qkv_data,
            in_proj_z_data,
            in_proj_ba_data,
            dt_bias_data,
            a_log_data,
            norm_weight_data,
            out_proj_data,
        )?;

        // Build norms and FFN
        let attention_norm = RmsNorm::new(attention_norm_data.to_vec(), eps);
        let ffn_norm = RmsNorm::new(ffn_norm_data.to_vec(), eps);

        let w1 = Linear::from_f32_weight_with_dims(w1_data, None, d_model, ffn_intermediate_dim);
        let w2 = Linear::from_f32_weight_with_dims(w2_data, None, ffn_intermediate_dim, d_model);
        let w3 = Linear::from_f32_weight_with_dims(w3_data, None, d_model, ffn_intermediate_dim);
        let feed_forward =
            FeedForwardType::Dense(FeedForward::new(w1, w2, w3, ffn_intermediate_dim));

        Ok(Self::new(attention_norm, delta_net, ffn_norm, feed_forward))
    }

    /// Build from GGUF weight data with MoE FFN.
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf_weights_moe(
        layer_idx: usize,
        config: HybridDeltaNetConfig,
        // DeltaNet mechanism weights
        in_proj_qkv_data: &[u8],
        in_proj_z_data: &[u8],
        in_proj_ba_data: &[u8],
        dt_bias_data: &[f32],
        a_log_data: &[f32],
        norm_weight_data: &[f32],
        out_proj_data: &[u8],
        // Layer norms
        attention_norm_data: &[f32],
        ffn_norm_data: &[f32],
        // MoE FFN weights (3D expert tensors as flat f32 slices)
        gate_exps_data: &[f32],
        up_exps_data: &[f32],
        down_exps_data: &[f32],
        shared_gate_data: &[f32],
        shared_up_data: &[f32],
        shared_down_data: &[f32],
        router_gate_data: &[f32],
        shexp_gate_scale_data: &[f32],
        n_experts: usize,
        n_expert_used: usize,
        n_ff_exp: usize,
        n_embd: usize,
        eps: f32,
    ) -> Result<Self> {
        let _d_model = config.d_model;

        // Build DeltaNet mechanism
        let delta_net = QwenHybridDeltaNetLayer::from_f32_weights(
            layer_idx,
            config,
            in_proj_qkv_data,
            in_proj_z_data,
            in_proj_ba_data,
            dt_bias_data,
            a_log_data,
            norm_weight_data,
            out_proj_data,
        )?;

        // Build norms
        let attention_norm = RmsNorm::new(attention_norm_data.to_vec(), eps);
        let ffn_norm = RmsNorm::new(ffn_norm_data.to_vec(), eps);

        // Build MoE FFN
        let moe_ffn = MoeFFNLayer {
            gate_exps: gate_exps_data.to_vec(),
            up_exps: up_exps_data.to_vec(),
            down_exps: down_exps_data.to_vec(),
            shared_gate: shared_gate_data.to_vec(),
            shared_up: shared_up_data.to_vec(),
            shared_down: shared_down_data.to_vec(),
            router_gate: router_gate_data.to_vec(),
            shexp_gate_scale: shexp_gate_scale_data.to_vec(),
            n_experts,
            n_expert_used,
            n_ff_exp,
            n_embd,
        };

        let feed_forward = FeedForwardType::Moe(moe_ffn);

        Ok(Self::new(attention_norm, delta_net, ffn_norm, feed_forward))
    }

    /// Forward pass for a single token (autoregressive decoding).
    ///
    /// - `x`: `[embed_dim]` — single token's hidden state
    /// Returns: `[embed_dim]` — updated hidden state with residuals applied
    pub fn forward(&mut self, x: &[f32]) -> Vec<f32> {
        let embed_dim = x.len();

        // Attention sub-layer: x + delta_net(RMSNorm(x))
        let normed = self.attention_norm.forward(x, 1);
        let attn_out = self.delta_net.forward(&normed);

        // Residual
        let mut h = vec![0.0f32; embed_dim];
        for i in 0..embed_dim {
            h[i] = x[i] + attn_out[i];
        }

        // FFN sub-layer: h + ffn(RMSNorm(h))
        let normed_ffn = self.ffn_norm.forward(&h, 1);
        let ffn_out = self.feed_forward.forward(&normed_ffn);

        // Residual
        for i in 0..embed_dim {
            h[i] += ffn_out[i];
        }

        h
    }

    /// Forward pass for a batch of tokens (prefill).
    pub fn forward_batch(&mut self, x: &[Vec<f32>]) -> Vec<Vec<f32>> {
        x.iter().map(|token| self.forward(token)).collect()
    }

    /// Reset recurrent state.
    pub fn reset_state(&mut self) {
        self.delta_net.reset_state();
    }

    /// Get the layer index.
    pub fn layer_idx(&self) -> usize {
        self.delta_net.layer_idx
    }
}

/// Hybrid block that can be either standard attention or Gated DeltaNet.
///
/// This enum allows the model to mix layer types while maintaining a
/// uniform forward interface. Both variants are complete transformer layers
/// with input/output layernorms and FFN.
pub enum HybridBlock {
    /// Standard transformer layer (attention + FFN).
    Attention(TransformerLayer),
    /// Gated DeltaNet layer (DeltaNet attention + FFN) — Phase 1 reference implementation.
    DeltaNet(DeltaNetLayer),
    /// Qwen3.8-27B specific DeltaNet with conv1d, per-V-head decay, gated output.
    Qwen35DeltaNet(Qwen35DeltaNetLayer),
}

impl std::fmt::Debug for HybridBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HybridBlock::Attention(_) => write!(f, "HybridBlock::Attention"),
            HybridBlock::DeltaNet(_) => write!(f, "HybridBlock::DeltaNet"),
            HybridBlock::Qwen35DeltaNet(_) => write!(f, "HybridBlock::Qwen35DeltaNet"),
        }
    }
}

impl HybridBlock {
    /// Get the block type.
    pub fn block_type(&self) -> AttentionType {
        match self {
            HybridBlock::Attention(_) => AttentionType::FullAttention,
            HybridBlock::DeltaNet(_) | HybridBlock::Qwen35DeltaNet(_) => {
                AttentionType::GatedDeltaNet
            }
        }
    }

    /// Get a reference to the inner TransformerLayer if this is an attention block.
    pub fn as_attention(&self) -> Option<&TransformerLayer> {
        match self {
            HybridBlock::Attention(layer) => Some(layer),
            HybridBlock::DeltaNet(_) | HybridBlock::Qwen35DeltaNet(_) => None,
        }
    }

    /// Get a mutable reference to the inner TransformerLayer if this is an attention block.
    pub fn as_attention_mut(&mut self) -> Option<&mut TransformerLayer> {
        match self {
            HybridBlock::Attention(layer) => Some(layer),
            HybridBlock::DeltaNet(_) | HybridBlock::Qwen35DeltaNet(_) => None,
        }
    }

    /// Get a reference to the inner DeltaNetLayer if this is a Phase 1 DeltaNet block.
    pub fn as_delta_net(&self) -> Option<&DeltaNetLayer> {
        match self {
            HybridBlock::Attention(_) | HybridBlock::Qwen35DeltaNet(_) => None,
            HybridBlock::DeltaNet(layer) => Some(layer),
        }
    }

    /// Get a mutable reference to the inner DeltaNetLayer if this is a Phase 1 DeltaNet block.
    pub fn as_delta_net_mut(&mut self) -> Option<&mut DeltaNetLayer> {
        match self {
            HybridBlock::Attention(_) | HybridBlock::Qwen35DeltaNet(_) => None,
            HybridBlock::DeltaNet(layer) => Some(layer),
        }
    }

    /// Get a reference to the inner Qwen35DeltaNetLayer if this is a qwen35 DeltaNet block.
    pub fn as_qwen35_delta_net(&self) -> Option<&Qwen35DeltaNetLayer> {
        match self {
            HybridBlock::Attention(_) | HybridBlock::DeltaNet(_) => None,
            HybridBlock::Qwen35DeltaNet(layer) => Some(layer),
        }
    }

    /// Get a mutable reference to the inner Qwen35DeltaNetLayer if this is a qwen35 DeltaNet block.
    pub fn as_qwen35_delta_net_mut(&mut self) -> Option<&mut Qwen35DeltaNetLayer> {
        match self {
            HybridBlock::Attention(_) | HybridBlock::DeltaNet(_) => None,
            HybridBlock::Qwen35DeltaNet(layer) => Some(layer),
        }
    }

    /// Forward pass for a single token (autoregressive decoding).
    ///
    /// Both block types implement the same interface:
    /// - `x`: `[embed_dim]` — single token's hidden state
    /// Returns: `[embed_dim]` — updated hidden state with residuals applied
    pub fn forward(&mut self, x: &[f32]) -> Vec<f32> {
        match self {
            HybridBlock::Attention(layer) => {
                // For autoregressive decode without cache (seq_len=1).
                // Use the cached path when KV cache is available via forward_with_cache.
                layer.forward(x, 1, 1, 0)
            }
            HybridBlock::DeltaNet(layer) => layer.forward(x),
            HybridBlock::Qwen35DeltaNet(layer) => layer.forward_decode(x),
        }
    }

    /// Forward pass with KV cache for attention layers.
    /// DeltaNet layers maintain their own recurrent state internally.
    pub fn forward_with_cache(
        &mut self,
        x: &[f32],
        kv_cache: &mut crate::transformer::kv_cache::LayerKvCache,
        pos: usize,
    ) -> Vec<f32> {
        match self {
            HybridBlock::Attention(layer) => layer.forward_with_cache(x, kv_cache, pos),
            HybridBlock::DeltaNet(layer) => layer.forward(x),
            HybridBlock::Qwen35DeltaNet(layer) => layer.forward_decode(x),
        }
    }

    /// Batched prefill with KV caching: `m` rows at consecutive positions
    /// `[start_pos, start_pos + m)`.
    ///
    /// Attention layers take the batched path (projections amortized over
    /// the chunk). DeltaNet variants are recurrent/stateful and fall back to
    /// per-row sequential processing — identical math to single-token decode,
    /// row by row in position order.
    pub fn forward_with_cache_batch(
        &mut self,
        x: &[f32], // [m * dim] row-major
        kv_cache: &mut crate::transformer::kv_cache::LayerKvCache,
        start_pos: usize,
        m: usize,
    ) -> Vec<f32> {
        if let HybridBlock::Attention(layer) = self {
            return layer.forward_with_cache_batch(x, kv_cache, start_pos);
        }

        // DeltaNet variants: per-row sequential fallback. Rows are processed
        // in position order so recurrent state evolves exactly as in the
        // single-token path.
        let dim = x.len() / m;
        let mut h = Vec::with_capacity(x.len());
        for j in 0..m {
            let row_out =
                self.forward_with_cache(&x[j * dim..(j + 1) * dim], kv_cache, start_pos + j);
            h.extend_from_slice(&row_out);
        }
        h
    }

    /// Forward pass for a batch of tokens (prefill).
    pub fn forward_batch(&mut self, x: &[Vec<f32>]) -> Vec<Vec<f32>> {
        match self {
            HybridBlock::Attention(layer) => {
                // Process each token through the attention layer sequentially
                x.iter()
                    .map(|token| layer.forward(token, 1, 1, 0))
                    .collect()
            }
            HybridBlock::DeltaNet(layer) => layer.forward_batch(x),
            HybridBlock::Qwen35DeltaNet(layer) => {
                // Process tokens sequentially through the recurrent layer
                x.iter().map(|token| layer.forward_decode(token)).collect()
            }
        }
    }

    /// Reset any internal state (KV cache for attention, recurrent state for DeltaNet).
    pub fn reset_state(&mut self) {
        match self {
            HybridBlock::Attention(_) => {
                // KV cache is managed externally in LlamaModel.kv_caches
            }
            HybridBlock::DeltaNet(layer) => layer.reset_state(),
            HybridBlock::Qwen35DeltaNet(layer) => layer.reset_state(),
        }
    }

    /// Get the attention norm (input layernorm).
    pub fn attention_norm(&self) -> &RmsNorm {
        match self {
            HybridBlock::Attention(layer) => &layer.attention_norm,
            HybridBlock::DeltaNet(layer) => &layer.attention_norm,
            HybridBlock::Qwen35DeltaNet(layer) => &layer.attn_norm,
        }
    }

    /// Get the layer index for DeltaNet blocks.
    pub fn layer_idx(&self) -> Option<usize> {
        match self {
            HybridBlock::Attention(_) => None,
            HybridBlock::DeltaNet(layer) => Some(layer.layer_idx()),
            HybridBlock::Qwen35DeltaNet(_) => None, // Qwen35DeltaNetLayer doesn't track layer index
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::linear::Linear;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    fn make_test_delta_net() -> QwenHybridDeltaNetLayer {
        let config = HybridDeltaNetConfig::test_small();
        let d_model = config.d_model;
        let qk_dim = config.qk_dim();
        let v_dim = config.v_dim();
        let gate_dim = config.gate_dim();

        // Create small random weights
        let mut rng = StdRng::seed_from_u64(42);
        let scale = 0.02;

        let qk_weight: Vec<f32> = (0..d_model * qk_dim)
            .map(|_| rng.random_range(-scale..scale))
            .collect();
        let v_weight: Vec<f32> = (0..d_model * v_dim)
            .map(|_| rng.random_range(-scale..scale))
            .collect();
        let gate_weight: Vec<f32> = (0..d_model * gate_dim)
            .map(|_| rng.random_range(-scale..scale))
            .collect();
        let out_weight: Vec<f32> = (0..v_dim * d_model)
            .map(|_| rng.random_range(-scale..scale))
            .collect();

        let qk_bytes: Vec<u8> = qk_weight.iter().flat_map(|v| v.to_le_bytes()).collect();
        let v_bytes: Vec<u8> = v_weight.iter().flat_map(|v| v.to_le_bytes()).collect();
        let gate_bytes: Vec<u8> = gate_weight.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out_bytes: Vec<u8> = out_weight.iter().flat_map(|v| v.to_le_bytes()).collect();

        let dt_bias = vec![0.1f32; config.n_v_heads];
        let a_log = vec![-2.0f32; config.n_v_heads]; // exp(-2) ≈ 0.135 decay rate
        let norm_weight = vec![1.0f32; config.d_head];

        QwenHybridDeltaNetLayer::from_f32_weights(
            0,
            config.clone(),
            &qk_bytes,
            &v_bytes,
            &gate_bytes,
            &dt_bias,
            &a_log,
            &norm_weight,
            &out_bytes,
        )
        .unwrap()
    }

    fn make_test_delta_net_layer() -> DeltaNetLayer {
        let config = HybridDeltaNetConfig::test_small();
        let d_model = config.d_model;
        let ffn_intermediate = 128;
        let eps = 1e-5;

        let delta_net = make_test_delta_net();

        // Create random norms and FFN weights
        let mut rng = StdRng::seed_from_u64(99);
        let scale = 0.02;

        let attn_norm_weight: Vec<f32> = (0..d_model)
            .map(|_| 1.0 + rng.random_range(-0.01..0.01))
            .collect();
        let ffn_norm_weight: Vec<f32> = (0..d_model)
            .map(|_| 1.0 + rng.random_range(-0.01..0.01))
            .collect();

        // Generate projection weights for DeltaNet
        let qk_dim = config.qk_dim();
        let v_dim = config.v_dim();
        let gate_dim = config.gate_dim();

        let in_proj_qkv: Vec<f32> = (0..d_model * qk_dim)
            .map(|_| rng.random_range(-scale..scale))
            .collect();
        let in_proj_z: Vec<f32> = (0..d_model * v_dim)
            .map(|_| rng.random_range(-scale..scale))
            .collect();
        let in_proj_ba: Vec<f32> = (0..d_model * gate_dim)
            .map(|_| rng.random_range(-scale..scale))
            .collect();
        let out_proj: Vec<f32> = (0..v_dim * d_model)
            .map(|_| rng.random_range(-scale..scale))
            .collect();

        let w1_weight: Vec<f32> = (0..d_model * ffn_intermediate)
            .map(|_| rng.random_range(-scale..scale))
            .collect();
        let w2_weight: Vec<f32> = (0..ffn_intermediate * d_model)
            .map(|_| rng.random_range(-scale..scale))
            .collect();
        let w3_weight: Vec<f32> = (0..d_model * ffn_intermediate)
            .map(|_| rng.random_range(-scale..scale))
            .collect();

        let in_proj_qkv_bytes: Vec<u8> = in_proj_qkv.iter().flat_map(|v| v.to_le_bytes()).collect();
        let in_proj_z_bytes: Vec<u8> = in_proj_z.iter().flat_map(|v| v.to_le_bytes()).collect();
        let in_proj_ba_bytes: Vec<u8> = in_proj_ba.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out_proj_bytes: Vec<u8> = out_proj.iter().flat_map(|v| v.to_le_bytes()).collect();

        let w1_bytes: Vec<u8> = w1_weight.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w2_bytes: Vec<u8> = w2_weight.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w3_bytes: Vec<u8> = w3_weight.iter().flat_map(|v| v.to_le_bytes()).collect();

        let dt_bias = vec![0.1f32; config.n_v_heads];
        let a_log = vec![-2.0f32; config.n_v_heads];
        let norm_weight = vec![1.0f32; config.d_head];

        DeltaNetLayer::from_gguf_weights(
            0,
            config.clone(),
            &in_proj_qkv_bytes,
            &in_proj_z_bytes,
            &in_proj_ba_bytes,
            &dt_bias,
            &a_log,
            &norm_weight,
            &out_proj_bytes,
            &attn_norm_weight,
            &ffn_norm_weight,
            &w1_bytes,
            &w2_bytes,
            &w3_bytes,
            ffn_intermediate,
            eps,
        )
        .unwrap_or_else(|_| {
            // Fallback: construct manually if from_gguf_weights fails
            let attention_norm = RmsNorm::new(attn_norm_weight.clone(), eps);
            let ffn_norm = RmsNorm::new(ffn_norm_weight.clone(), eps);

            let w1 = Linear::from_f32_weight_with_dims(&w1_bytes, None, d_model, ffn_intermediate);
            let w2 = Linear::from_f32_weight_with_dims(&w2_bytes, None, ffn_intermediate, d_model);
            let w3 = Linear::from_f32_weight_with_dims(&w3_bytes, None, d_model, ffn_intermediate);
            let feed_forward =
                FeedForwardType::Dense(FeedForward::new(w1, w2, w3, ffn_intermediate));

            DeltaNetLayer::new(attention_norm, delta_net, ffn_norm, feed_forward)
        })
    }

    #[test]
    fn test_config_qk_dim() {
        let config = HybridDeltaNetConfig::qwen3_5_9b();
        assert_eq!(config.qk_dim(), 2 * 128 * 32); // 8192
        assert_eq!(config.v_dim(), 128 * 32); // 4096
        assert_eq!(config.gate_dim(), 2 * 32); // 64
    }

    #[test]
    fn test_forward_single_token() {
        let mut layer = make_test_delta_net();
        let d_model = layer.config.d_model;

        // Create a test input
        let mut rng = StdRng::seed_from_u64(123);
        let x: Vec<f32> = (0..d_model)
            .map(|_| rng.random_range(-1.0f32..1.0))
            .collect();

        // Forward pass should work and produce output of correct size
        let out = layer.forward(&x);
        assert_eq!(out.len(), d_model, "output dimension should match d_model");

        // Output should be finite
        assert!(
            out.iter().all(|v| v.is_finite()),
            "output contains non-finite values"
        );
    }

    #[test]
    fn test_forward_multiple_tokens() {
        let mut layer = make_test_delta_net();
        let d_model = layer.config.d_model;

        let mut rng = StdRng::seed_from_u64(456);
        for step in 0..10 {
            let x: Vec<f32> = (0..d_model)
                .map(|_| rng.random_range(-1.0f32..1.0))
                .collect();
            let out = layer.forward(&x);
            assert_eq!(out.len(), d_model);
            assert!(out.iter().all(|v| v.is_finite()));

            // State should grow with each step (delta rule accumulates)
            if step > 0 {
                let norm = layer.state_norm();
                assert!(norm > 0.0, "state norm should be positive after updates");
            }
        }
    }

    #[test]
    fn test_state_reset() {
        let mut layer = make_test_delta_net();
        let d_model = layer.config.d_model;

        // Run a few steps to build up state
        let x: Vec<f32> = vec![0.5f32; d_model];
        for _ in 0..5 {
            layer.forward(&x);
        }
        assert!(
            layer.state_norm() > 0.0,
            "state should be non-zero after forward"
        );

        // Reset and verify state is zero
        layer.reset_state();
        assert_eq!(layer.state_norm(), 0.0, "state should be zero after reset");
    }

    #[test]
    fn test_softplus() {
        assert!((QwenHybridDeltaNetLayer::softplus(0.0) - 0.6931).abs() < 1e-4); // ln(2)
        assert!(QwenHybridDeltaNetLayer::softplus(20.0) > 19.0); // saturation
        assert!(QwenHybridDeltaNetLayer::softplus(-20.0) < 0.001); // underflow
    }

    #[test]
    fn test_hybrid_block_type() {
        let block = HybridBlock::DeltaNet(make_test_delta_net_layer());
        assert_eq!(block.block_type(), AttentionType::GatedDeltaNet);
    }

    #[test]
    fn test_delta_net_state_size() {
        let state = DeltaNetState::new_for_heads(4, 16, 8);
        assert_eq!(state.n_heads(), 4);
        assert_eq!(state.states[0].len(), 16); // d_state rows
        assert_eq!(state.states[0][0].len(), 8); // d_head cols
    }

    #[test]
    fn test_delta_net_layer_forward() {
        let mut layer = make_test_delta_net_layer();
        let d_model = 64; // test_small config

        let mut rng = StdRng::seed_from_u64(789);
        let x: Vec<f32> = (0..d_model)
            .map(|_| rng.random_range(-1.0f32..1.0))
            .collect();

        let out = layer.forward(&x);
        assert_eq!(out.len(), d_model, "output dimension should match d_model");
        assert!(
            out.iter().all(|v| v.is_finite()),
            "output contains non-finite values"
        );
    }

    #[test]
    fn test_hybrid_block_forward_dispatch() {
        let mut block = HybridBlock::DeltaNet(make_test_delta_net_layer());
        let d_model = 64;

        let x: Vec<f32> = vec![0.1f32; d_model];
        let out = block.forward(&x);
        assert_eq!(out.len(), d_model);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
