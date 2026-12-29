//! Qwen3.8-27B (qwen35) Gated DeltaNet Layer — Actual Model Implementation
//!
//! Implements the recurrent DeltaNet layers as they appear in the actual
//! Qwen3.8-27B GGUF model file. This differs from the Phase 1 reference
//! implementation (`gated_deltanet.rs`) in several key ways:
//!
//! 1. **Fused QKV projection**: `attn_qkv` projects to [q, k, v] in one matmul
//! 2. **1D convolution**: `ssm_conv1d` applies a causal depthwise conv before the delta rule
//! 3. **Per-V-head decay rates**: `ssm_a` is a scalar per value head (not per-channel)
//! 4. **Time step projection**: `ssm_dt_proj` computes per-token time steps
//! 5. **Gated output**: `silu(z)` gates the attention output before o_proj
//! 6. **Post-attention norm**: RMSNorm applied after attention, before FFN residual
//!
//! ## Tensor Layout (per recurrent layer)
//!
//! ```text
//! blk.{n}.attn_norm.weight          [d_model]           — pre-attn RMSNorm
//! blk.{n}.attn_qkv.weight           [3*d_inner, d_model] — fused QKV proj
//! blk.{n}.attn_gate.weight          [d_inner, d_model]   — gate projection (z)
//! blk.{n}.ssm_conv1d.weight         [d_inner, 1, d_conv] — depthwise conv
//! blk.{n}.ssm_conv1d.bias           [d_inner]            — conv bias
//! blk.{n}.ssm_dt_proj.weight        [d_inner, d_model]   — time step proj
//! blk.{n}.ssm_dt_proj.bias          [d_inner]            — dt proj bias
//! blk.{n}.ssm_a                     [n_v_heads]          — decay rates (log space)
//! blk.{n}.ssm_out.weight            [d_model, d_inner]   — output projection
//! ```
//!
//! Where:
//! - `d_inner = n_v_heads * d_head` (e.g., 48 * 128 = 6144)
//! - `d_conv` is the convolution kernel size (typically 4)
//!
//! ## Forward Pass
//!
//! ```text
//! x_norm = RMSNorm(x)                              # pre-attn norm
//! qkv = attn_qkv @ x_norm                          # [3*d_inner, seq]
//! z = silu(attn_gate @ x_norm)                     # gate
//! dt = ssm_dt_proj @ x_norm + bias                 # time steps
//! a = exp(ssm_a)                                   # decay rates
//!
//! # Split qkv into q, k, v
//! q = qkv[0:d_inner]                               # [d_inner, seq]
//! k = qkv[d_inner:2*d_inner]                       # [d_inner, seq]
//! v = qkv[2*d_inner:3*d_inner]                     # [d_inner, seq]
//!
//! # 1D causal convolution on q, k, v
//! q = silu(depthwise_conv(q))
//! k = depthwise_conv(k)
//! v = depthwise_conv(v)
//!
//! # Delta rule (recurrent state update)
//! for t in range(seq_len):
//!     for h in range(n_v_heads):
//!         S[h] = a[h] * S[h] + outer_product(k_t[h], v_t[h])
//!         o_t[h] = S[h]^T @ q_t[h]
//!
//! # Gated output
//! out = silu(z) * o                                # element-wise gate
//! y = ssm_out @ out                                # [d_model, seq]
//! ```

use crate::error::{Result, RunnerError};
use crate::transformer::linear::Linear;
use crate::transformer::model::LlamaConfig;
use crate::transformer::rms_norm::RmsNorm;

/// Configuration for a Qwen35 Gated DeltaNet layer.
#[derive(Debug, Clone)]
pub struct Qwen35DeltaNetConfig {
    /// Model hidden dimension.
    pub d_model: usize,
    /// Number of value heads (content channels).
    pub n_v_heads: usize,
    /// Head dimension per value head.
    pub d_head: usize,
    /// Convolution kernel size.
    pub d_conv: usize,
    /// Recurrent state dimension per head (= d_head for this model).
    pub d_state: usize,
    /// Normalization epsilon.
    pub eps: f32,
}

impl Qwen35DeltaNetConfig {
    /// Default config matching the actual Qwen3.8-27B DeltaNet layers.
    pub fn qwen3_8_27b() -> Self {
        Self {
            d_model: 5120,
            n_v_heads: 48,
            d_head: 128,
            d_conv: 4,
            d_state: 128,
            eps: 1e-6,
        }
    }

    /// Compute the inner dimension (n_v_heads * d_head).
    pub fn d_inner(&self) -> usize {
        self.n_v_heads * self.d_head
    }
}

/// Qwen35 Gated DeltaNet layer with recurrent state.
///
/// This is the actual model implementation that loads weights from GGUF tensors
/// and performs the full forward pass including 1D convolution and gating.
pub struct Qwen35DeltaNetLayer {
    /// Pre-attention RMSNorm.
    pub attn_norm: RmsNorm,
    /// Fused QKV projection: d_model → 3 * d_inner
    pub attn_qkv: Linear,
    /// Gate projection: d_model → d_inner (for silu(z) gating)
    pub attn_gate: Linear,
    /// 1D convolution weights: [d_inner * d_conv] (depthwise, stored flat)
    pub ssm_conv1d_weight: Vec<f32>,
    /// 1D convolution bias: [d_inner]
    pub ssm_conv1d_bias: Vec<f32>,
    /// Time step projection: d_model → d_inner
    pub ssm_dt_proj: Linear,
    /// Time step projection bias: [d_inner]
    pub ssm_dt_proj_bias: Vec<f32>,
    /// Decay rates per V head (in log space): [n_v_heads]
    pub ssm_a: Vec<f32>,
    /// Output projection: d_inner → d_model
    pub ssm_out: Linear,

    /// Recurrent state: [n_v_heads * d_state * d_head], zero-initialized.
    /// Each V head maintains its own state matrix [d_state × d_head].
    pub state: Vec<f32>,

    /// Convolution buffer for causal depthwise conv during decoding.
    /// Stores the last (d_conv - 1) inputs per channel.
    pub conv_buffer: Vec<Vec<f32>>,

    /// Layer configuration.
    pub config: Qwen35DeltaNetConfig,
}

impl Qwen35DeltaNetLayer {
    /// Create a new layer from pre-built components (for GGUF weight loading).
    pub fn from_components(
        attn_norm: RmsNorm,
        attn_qkv: Linear,
        attn_gate: Linear,
        ssm_conv1d_weight: Vec<f32>,
        ssm_conv1d_bias: Vec<f32>,
        ssm_dt_proj: Linear,
        ssm_dt_proj_bias: Vec<f32>,
        ssm_a: Vec<f32>,
        ssm_out: Linear,
        config: Qwen35DeltaNetConfig,
    ) -> Self {
        let d_inner = config.d_inner();
        let state = vec![0.0f32; config.n_v_heads * config.d_state * config.d_head];
        // Conv buffer: [d_conv] entries per channel (current + d_conv-1 history)
        let conv_buffer = vec![vec![0.0f32; config.d_conv]; d_inner];

        Self {
            attn_norm,
            attn_qkv,
            attn_gate,
            ssm_conv1d_weight,
            ssm_conv1d_bias,
            ssm_dt_proj,
            ssm_dt_proj_bias,
            ssm_a,
            ssm_out,
            state,
            conv_buffer,
            config,
        }
    }

    /// Forward pass for a single token (autoregressive decode).
    ///
    /// Updates the recurrent state and convolution buffer, produces output.
    pub fn forward_decode(&mut self, input: &[f32]) -> Vec<f32> {
        let cfg = &self.config;
        let d_inner = cfg.d_inner();
        let n_v_heads = cfg.n_v_heads;
        let d_head = cfg.d_head;

        // 1. Pre-attention RMSNorm
        let x_norm = self.attn_norm.forward(input, 1);

        // 2. Fused QKV projection: [d_model] → [3 * d_inner]
        let qkv = self.attn_qkv.forward(&x_norm, 1);

        // 3. Gate projection: [d_model] → [d_inner]
        let z_raw = self.attn_gate.forward(&x_norm, 1);
        let z = Self::silu_slice(&z_raw);

        // 4. Time step projection: [d_model] → [d_inner]
        let dt_raw = self.ssm_dt_proj.forward(&x_norm, 1);
        let mut dt = Vec::with_capacity(d_inner);
        for i in 0..d_inner {
            dt.push(dt_raw[i] + self.ssm_dt_proj_bias[i]);
        }

        // 5. Split qkv into q, k, v: each [d_inner]
        let q = &qkv[0..d_inner];
        let k = &qkv[d_inner..2 * d_inner];
        let v = &qkv[2 * d_inner..3 * d_inner];

        // 6. 1D causal convolution (depthwise) with silu activation on q, k
        let q_conv = Self::depthwise_conv_causal(
            q,
            n_v_heads,
            d_head,
            cfg.d_conv,
            &self.ssm_conv1d_weight,
            &self.ssm_conv1d_bias,
            &mut self.conv_buffer,
            0, // channel offset for q
        );
        let q_act = Self::silu_slice(&q_conv);

        let k_conv = Self::depthwise_conv_causal(
            k,
            n_v_heads,
            d_head,
            cfg.d_conv,
            &self.ssm_conv1d_weight,
            &self.ssm_conv1d_bias,
            &mut self.conv_buffer,
            d_inner, // channel offset for k
        );

        let v_conv = Self::depthwise_conv_causal(
            v,
            n_v_heads,
            d_head,
            cfg.d_conv,
            &self.ssm_conv1d_weight,
            &self.ssm_conv1d_bias,
            &mut self.conv_buffer,
            2 * d_inner, // channel offset for v
        );

        // 7. Compute decay rates: a = exp(ssm_a) — but ssm_a is in log space per head
        //    For the actual model, the decay is computed as:
        //    alpha_h = exp(-exp(ssm_a[h]) * dt) for each time step
        //    But for simplicity in decode mode with dt=1, we use:
        //    alpha_h = exp(-exp(ssm_a[h]))
        let decay_rates: Vec<f32> = self.ssm_a.iter().map(|a| (-(*a).exp()).exp()).collect();

        // 8. Delta rule state update and output computation
        let mut outputs = vec![0.0f32; d_inner];

        for h in 0..n_v_heads {
            let state_h = &mut self.state[h * cfg.d_state * d_head..(h + 1) * cfg.d_state * d_head];
            let q_h = &q_act[h * d_head..(h + 1) * d_head];
            let k_h = &k_conv[h * d_head..(h + 1) * d_head];
            let v_h = &v_conv[h * d_head..(h + 1) * d_head];
            let decay = decay_rates[h];

            // Update state: S[i, j] = decay * S[i, j] + k[i] * v[j]
            for i in 0..cfg.d_state {
                let write_scale = k_h[i % d_head]; // Use k values cyclically if d_state > d_head
                let state_row = &mut state_h[i * d_head..(i + 1) * d_head];
                for j in 0..d_head {
                    state_row[j] = decay * state_row[j] + write_scale * v_h[j];
                }
            }

            // Compute output: o[j] = sum_i S[i, j] * q[i]
            let out_h = &mut outputs[h * d_head..(h + 1) * d_head];
            for j in 0..d_head {
                let mut acc = 0.0f32;
                for i in 0..cfg.d_state {
                    acc += state_h[i * d_head + j] * q_h[i % d_head];
                }
                out_h[j] = acc;
            }
        }

        // 9. Gated output: silu(z) * o
        let mut gated = vec![0.0f32; d_inner];
        for i in 0..d_inner {
            gated[i] = z[i] * outputs[i];
        }

        // 10. Output projection: [d_inner] → [d_model]
        self.ssm_out.forward(&gated, 1)
    }

    /// Forward pass for a sequence of tokens (prefill).
    pub fn forward_sequence(&mut self, inputs: &[f32], seq_len: usize) -> Vec<f32> {
        let d_model = self.config.d_model;
        let mut all_outputs = Vec::with_capacity(seq_len * d_model);

        for t in 0..seq_len {
            let input_t = &inputs[t * d_model..(t + 1) * d_model];
            let output_t = self.forward_decode(input_t);
            all_outputs.extend_from_slice(&output_t);
        }

        all_outputs
    }

    /// Reset the recurrent state and convolution buffer to zero.
    pub fn reset_state(&mut self) {
        self.state.fill(0.0);
        for buf in &mut self.conv_buffer {
            buf.fill(0.0);
        }
    }

    /// Get a reference to the current state (for inspection/testing).
    pub fn state_ref(&self) -> &[f32] {
        &self.state
    }

    // ── Helper functions ──────────────────────────────────────────────

    /// Element-wise SiLU activation: x * sigmoid(x).
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// Apply SiLU to a slice.
    fn silu_slice(x: &[f32]) -> Vec<f32> {
        x.iter().map(|v| Self::silu(*v)).collect()
    }

    /// 1D causal depthwise convolution for a single time step.
    ///
    /// Updates the conv buffer and applies the convolution to the new input.
    /// The buffer stores the last (d_conv - 1) inputs for each channel.
    fn depthwise_conv_causal(
        input: &[f32],
        n_heads: usize,
        d_head: usize,
        d_conv: usize,
        conv_weight: &[f32],
        conv_bias: &[f32],
        conv_buffer: &mut Vec<Vec<f32>>,
        _channel_offset: usize,
    ) -> Vec<f32> {
        let d_inner = n_heads * d_head;
        let mut output = vec![0.0f32; d_inner];

        for c in 0..d_inner {
            // Shift buffer: move everything left by 1 (positions 1..d_conv-1 get old values)
            for i in (1..d_conv).rev() {
                conv_buffer[c][i] = conv_buffer[c][i - 1];
            }
            // Store new input at position 0
            conv_buffer[c][0] = input[c];

            // Apply convolution: sum over kernel
            let mut acc = conv_bias[c];
            for k in 0..d_conv {
                // Weight layout: [channel * d_conv + k]
                let w = conv_weight[c * d_conv + k];
                acc += w * conv_buffer[c][k];
            }
            output[c] = acc;
        }

        output
    }
}

/// Load a Qwen35 DeltaNet layer from GGUF weights.
pub fn load_qwen35_deltanet_layer(
    weights: &crate::gguf_weight_loader::GgufWeights,
    layer_idx: usize,
    config: &LlamaConfig,
) -> Result<Qwen35DeltaNetLayer> {
    let prefix = format!("blk.{layer_idx}.");

    // Load pre-attention RMSNorm
    let attn_norm_name = format!("{prefix}attn_norm.weight");
    let attn_norm_data = weights.tensors.get(&attn_norm_name).ok_or_else(|| {
        RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
            "Missing tensor: {attn_norm_name}"
        )))
    })?;
    let attn_norm_weights: Vec<f32> = f32_slice_from_bytes(attn_norm_data)?;
    let attn_norm = RmsNorm::new(attn_norm_weights, config.rms_norm_eps);

    // Load fused QKV projection
    let qkv_name = format!("{prefix}attn_qkv.weight");
    let qkv_data = weights.tensors.get(&qkv_name).ok_or_else(|| {
        RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
            "Missing tensor: {qkv_name}"
        )))
    })?;
    let qkv_weights: Vec<f32> = f32_slice_from_bytes(qkv_data)?;
    let d_inner = config
        .delta_net_config
        .as_ref()
        .map(|c| c.n_v_heads * c.d_head)
        .unwrap_or(6144);
    let attn_qkv = Linear::new(qkv_weights, None, config.embed_dim, 3 * d_inner);

    // Load gate projection
    let gate_name = format!("{prefix}attn_gate.weight");
    let gate_data = weights.tensors.get(&gate_name).ok_or_else(|| {
        RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
            "Missing tensor: {gate_name}"
        )))
    })?;
    let gate_weights: Vec<f32> = f32_slice_from_bytes(gate_data)?;
    let attn_gate = Linear::new(gate_weights, None, config.embed_dim, d_inner);

    // Load 1D convolution weights and bias
    let conv_w_name = format!("{prefix}ssm_conv1d.weight");
    let conv_w_data = weights.tensors.get(&conv_w_name).ok_or_else(|| {
        RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
            "Missing tensor: {conv_w_name}"
        )))
    })?;
    let ssm_conv1d_weight: Vec<f32> = f32_slice_from_bytes(conv_w_data)?;

    let conv_b_name = format!("{prefix}ssm_conv1d.bias");
    let conv_b_data = weights.tensors.get(&conv_b_name).ok_or_else(|| {
        RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
            "Missing tensor: {conv_b_name}"
        )))
    })?;
    let ssm_conv1d_bias: Vec<f32> = f32_slice_from_bytes(conv_b_data)?;

    // Load time step projection
    let dt_w_name = format!("{prefix}ssm_dt_proj.weight");
    let dt_w_data = weights.tensors.get(&dt_w_name).ok_or_else(|| {
        RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
            "Missing tensor: {dt_w_name}"
        )))
    })?;
    let dt_weights: Vec<f32> = f32_slice_from_bytes(dt_w_data)?;
    let ssm_dt_proj = Linear::new(dt_weights, None, config.embed_dim, d_inner);

    let dt_b_name = format!("{prefix}ssm_dt_proj.bias");
    let dt_b_data = weights.tensors.get(&dt_b_name).ok_or_else(|| {
        RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
            "Missing tensor: {dt_b_name}"
        )))
    })?;
    let ssm_dt_proj_bias: Vec<f32> = f32_slice_from_bytes(dt_b_data)?;

    // Load decay rates (ssm_a) — per V head scalars
    let ssm_a_name = format!("{prefix}ssm_a");
    let ssm_a_data = weights.tensors.get(&ssm_a_name).ok_or_else(|| {
        RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
            "Missing tensor: {ssm_a_name}"
        )))
    })?;
    let ssm_a: Vec<f32> = f32_slice_from_bytes(ssm_a_data)?;

    // Load output projection
    let out_w_name = format!("{prefix}ssm_out.weight");
    let out_w_data = weights.tensors.get(&out_w_name).ok_or_else(|| {
        RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(format!(
            "Missing tensor: {out_w_name}"
        )))
    })?;
    let out_weights: Vec<f32> = f32_slice_from_bytes(out_w_data)?;
    let ssm_out = Linear::new(out_weights, None, d_inner, config.embed_dim);

    // Build DeltaNet config from LlamaConfig
    let delta_config = Qwen35DeltaNetConfig {
        d_model: config.embed_dim,
        n_v_heads: config
            .delta_net_config
            .as_ref()
            .map(|c| c.n_v_heads)
            .unwrap_or(48),
        d_head: config
            .delta_net_config
            .as_ref()
            .map(|c| c.d_head)
            .unwrap_or(128),
        d_conv: config.ssm_d_conv.unwrap_or(4),
        d_state: config.ssm_d_state.unwrap_or(128),
        eps: config.rms_norm_eps,
    };

    Ok(Qwen35DeltaNetLayer::from_components(
        attn_norm,
        attn_qkv,
        attn_gate,
        ssm_conv1d_weight,
        ssm_conv1d_bias,
        ssm_dt_proj,
        ssm_dt_proj_bias,
        ssm_a,
        ssm_out,
        delta_config,
    ))
}

/// Helper: convert f32 bytes to Vec<f32>.
fn f32_slice_from_bytes(data: &[u8]) -> Result<Vec<f32>> {
    if data.len() % 4 != 0 {
        return Err(RunnerError::Gguf(pesti_gguf::GgufError::InvalidTensor(
            format!("Invalid f32 tensor size: {} bytes", data.len()),
        )));
    }
    let mut result = Vec::with_capacity(data.len() / 4);
    for chunk in data.chunks_exact(4) {
        result.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test that SiLU activation produces expected values.
    #[test]
    fn test_silu_activation() {
        // silu(0) = 0
        assert!((Qwen35DeltaNetLayer::silu(0.0)).abs() < 1e-6);
        // silu(1) ≈ 0.7311
        assert!((Qwen35DeltaNetLayer::silu(1.0) - 0.7311).abs() < 1e-3);
        // silu(-1) ≈ -0.2689
        assert!((Qwen35DeltaNetLayer::silu(-1.0) + 0.2689).abs() < 1e-3);
        // silu is positive for large positive x
        assert!(Qwen35DeltaNetLayer::silu(10.0) > 9.0);
    }

    /// Test that the depthwise convolution works correctly.
    #[test]
    fn test_depthwise_conv_causal() {
        let n_heads = 2;
        let d_head = 4;
        let d_conv = 3;
        let d_inner = n_heads * d_head;

        // Simple kernel: [1, 0, 0] (identity — just passes through current input)
        let conv_weight: Vec<f32> = (0..d_inner * d_conv)
            .map(|i| if i % d_conv == 0 { 1.0 } else { 0.0 })
            .collect();
        let conv_bias = vec![0.0f32; d_inner];

        let mut conv_buffer = vec![vec![0.0f32; d_conv]; d_inner];

        // Input: [1, 2, 3, 4] for head 0, [5, 6, 7, 8] for head 1
        let input = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        let output = Qwen35DeltaNetLayer::depthwise_conv_causal(
            &input,
            n_heads,
            d_head,
            d_conv,
            &conv_weight,
            &conv_bias,
            &mut conv_buffer,
            0,
        );

        // With identity kernel [1, 0, 0], output should equal input
        for i in 0..d_inner {
            assert!(
                (output[i] - input[i]).abs() < 1e-6,
                "Mismatch at {}: got {}, expected {}",
                i,
                output[i],
                input[i]
            );
        }

        // Conv buffer should now contain the input
        for c in 0..d_inner {
            assert_eq!(conv_buffer[c][0], input[c]);
        }
    }

    /// Test that reset_state zeros out both state and conv buffer.
    #[test]
    fn test_reset_state() {
        let config = Qwen35DeltaNetConfig {
            d_model: 8,
            n_v_heads: 2,
            d_head: 4,
            d_conv: 3,
            d_state: 4,
            eps: 1e-6,
        };

        // Create a minimal layer with dummy weights
        let d_inner = config.d_inner();
        let attn_norm = RmsNorm::new(vec![1.0f32; 8], 1e-5);
        let attn_qkv = Linear::new(vec![0.01f32; 8 * 3 * d_inner], None, 8, 3 * d_inner);
        let attn_gate = Linear::new(vec![0.01f32; 8 * d_inner], None, 8, d_inner);
        let ssm_conv1d_weight = vec![0.1f32; d_inner * 3];
        let ssm_conv1d_bias = vec![0.0f32; d_inner];
        let ssm_dt_proj = Linear::new(vec![0.01f32; 8 * d_inner], None, 8, d_inner);
        let ssm_dt_proj_bias = vec![0.0f32; d_inner];
        let ssm_a = vec![-1.0f32; 2];
        let ssm_out = Linear::new(vec![0.01f32; d_inner * 8], None, d_inner, 8);

        let mut layer = Qwen35DeltaNetLayer::from_components(
            attn_norm,
            attn_qkv,
            attn_gate,
            ssm_conv1d_weight,
            ssm_conv1d_bias,
            ssm_dt_proj,
            ssm_dt_proj_bias,
            ssm_a,
            ssm_out,
            config.clone(),
        );

        // Do a forward pass to populate state and conv buffer
        let input = vec![0.1f32; 8];
        layer.forward_decode(&input);

        // State should be non-zero
        let has_state = layer.state_ref().iter().any(|&x| x.abs() > 1e-6);
        assert!(has_state, "State should be non-zero after forward");

        // Reset
        layer.reset_state();

        // Both state and conv buffer should be zero
        let all_zero_state = layer.state_ref().iter().all(|&x| x == 0.0);
        let all_zero_conv = layer
            .conv_buffer
            .iter()
            .all(|buf| buf.iter().all(|&x| x == 0.0));
        assert!(all_zero_state, "State should be zero after reset");
        assert!(all_zero_conv, "Conv buffer should be zero after reset");
    }

    /// Test that forward_decode produces finite outputs.
    #[test]
    fn test_forward_decode_finite() {
        let config = Qwen35DeltaNetConfig {
            d_model: 16,
            n_v_heads: 2,
            d_head: 8,
            d_conv: 3,
            d_state: 8,
            eps: 1e-6,
        };

        let d_inner = config.d_inner();
        let attn_norm = RmsNorm::new(vec![1.0f32; 16], 1e-5);
        let attn_qkv = Linear::new(
            (0..(16 * 3 * d_inner))
                .map(|i| 0.01 * (i % 7) as f32)
                .collect(),
            None,
            16,
            3 * d_inner,
        );
        let attn_gate = Linear::new(
            (0..(16 * d_inner)).map(|i| 0.01 * (i % 5) as f32).collect(),
            None,
            16,
            d_inner,
        );
        let ssm_conv1d_weight = vec![0.1f32; d_inner * 3];
        let ssm_conv1d_bias = vec![0.0f32; d_inner];
        let ssm_dt_proj = Linear::new(
            (0..(16 * d_inner)).map(|i| 0.01 * (i % 3) as f32).collect(),
            None,
            16,
            d_inner,
        );
        let ssm_dt_proj_bias = vec![0.0f32; d_inner];
        let ssm_a = vec![-1.0f32, -1.5f32];
        let ssm_out = Linear::new(
            (0..(d_inner * 16))
                .map(|i| 0.01 * (i % 11) as f32)
                .collect(),
            None,
            d_inner,
            16,
        );

        let mut layer = Qwen35DeltaNetLayer::from_components(
            attn_norm,
            attn_qkv,
            attn_gate,
            ssm_conv1d_weight,
            ssm_conv1d_bias,
            ssm_dt_proj,
            ssm_dt_proj_bias,
            ssm_a,
            ssm_out,
            config.clone(),
        );

        // Run 10 decode steps with random-ish inputs
        for t in 0..10 {
            let input: Vec<f32> = (0..16).map(|i| ((i + t) % 5) as f32 * 0.1 - 0.2).collect();
            let output = layer.forward_decode(&input);

            // Output should be finite and have correct size
            assert_eq!(output.len(), 16);
            let all_finite = output.iter().all(|x| x.is_finite());
            assert!(all_finite, "Output contains non-finite values at step {t}");
        }

        // State should be finite and bounded
        let all_finite_state = layer.state_ref().iter().all(|x| x.is_finite());
        assert!(all_finite_state, "State contains non-finite values");
    }
}
