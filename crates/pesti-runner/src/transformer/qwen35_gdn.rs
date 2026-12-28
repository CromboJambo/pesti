//! Correct Qwen3.5 gated delta net (GDN) decode reference — Phase 3, stage 2.
//!
//! Numerical ground truth: llama.cpp `src/models/qwen35.cpp`
//! (`build_layer_attn_linear`, `build_norm_gated`) and
//! `src/models/delta-net-base.cpp` (`build_delta_net_autoregressive`), plus
//! the ggml-cpu op formulas (`ggml_compute_forward_l2_norm_f32`,
//! `ggml_compute_softplus_f32`). Full gap analysis and staged plan:
//! `docs/spec-qwen35-native-reference.md`.
//!
//! This module is pure math over slices — no weights, no IO, no CUDA — so it
//! can be unit-tested against hand-computed vectors and later reused by both
//! the CPU reference path and the GPU dispatch path. It implements the
//! **decode step** (one token); prefill/chunked processing is a later stage.
//!
//! # Per-layer computation (mirrors llama.cpp exactly)
//!
//! 1. Depthwise causal short conv over the fused `qkv` projection
//!    (`ssm_conv1d.weight`, kernel K), SiLU applied to **all** channels
//!    (qwen35.cpp applies `ggml_silu` to the whole conv output).
//! 2. Split into Q `[n_qk_heads * head_dim]`, K (same), V `[n_v_heads * head_dim]`.
//! 3. Per-head L2 norm on Q and K: `x / max(||x||₂, eps)` where eps is the
//!    model's `f_norm_rms_eps` (ggml-cpu formula — eps is a norm FLOOR, not
//!    added under the root like RMSNorm). V is raw.
//! 4. Q scaled by `1/sqrt(head_dim)` (delta-net-base.cpp AR path; applied
//!    after the L2 norm, matching llama.cpp op order).
//! 5. Per V-head `h`: GQA tiling maps to Q/K head `h % n_qk_heads`
//!    (ggml_repeat tiles); gates from projections:
//!    `gate_h = ssm_a[h] * softplus(alpha_raw[h] + dt_bias[h])` (log-decay),
//!    `beta_h = sigmoid(beta_raw[h])`; then the delta rule:
//!    ```text
//!    S      *= exp(gate_h)                 // decay
//!    sk[b]   = Σ_a S[a,b] · k[a]           // state readout against key
//!    d[b]    = beta_h · (v[b] − sk[b])     // delta correction
//!    S[a,b] += k[a] · d[b]                 // rank-1 update (outer product)
//!    o[b]    = Σ_a S[a,b] · q[a]           // readout from UPDATED state
//!    ```
//!    State layout is row-major `S[a * dim + b]`: `a` indexes the key dim
//!    (contracted with q/k), `b` the value dim (aligned with v / readout).
//!    The readout uses the post-update state — llama.cpp AR-path order.
//! 6. Concatenate per-head readouts, then per-head gated RMSNorm:
//!    RMSNorm over `head_dim` with shared weight `[head_dim]`, multiplied by
//!    `silu(z)` where `z = attn_gate @ x` (qwen35.cpp `build_norm_gated`).
//!    The result is the concatenated readout ready for `ssm_out` projection.

/// Dimensions of a Qwen3.5 gated delta net layer.
#[derive(Debug, Clone, Copy)]
pub struct Qwen35GdnDims {
    /// Number of Q/K heads (`ssm.group_count`, 16 for Qwen3.5-4B).
    pub n_qk_heads: usize,
    /// Number of V heads / recurrent state matrices (`ssm.time_step_rank`, 32).
    pub n_v_heads: usize,
    /// Head dim = state size per head (`ssm.state_size` = `d_head` = `d_state`, 128).
    pub head_dim: usize,
    /// Short-conv kernel size (`ssm.conv_kernel`, 4).
    pub kernel: usize,
    /// Norm eps — the model's `f_norm_rms_eps`; used for both the per-head
    /// L2 norm on q/k (as a norm floor) and the gated RMSNorm.
    pub eps: f32,
}

impl Qwen35GdnDims {
    /// Fused projection width of one Q or K block: `n_qk_heads * head_dim`.
    pub fn key_dim(&self) -> usize {
        self.n_qk_heads * self.head_dim
    }

    /// Value/readout width: `n_v_heads * head_dim`.
    pub fn value_dim(&self) -> usize {
        self.n_v_heads * self.head_dim
    }

    /// Fused qkv conv channels: `2 * key_dim + value_dim` (8192 for Qwen3.5-4B).
    pub fn conv_channels(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// Mutable per-layer recurrent state for decode.
#[derive(Debug, Clone)]
pub struct Qwen35GdnState {
    /// Short-conv history, flat `[channels][kernel - 1]`, chronological
    /// (oldest first): `ring[c * (kernel - 1) + t]`. Zero-initialized, as in
    /// llama.cpp (`ssm_conv_states` starts at zero).
    pub conv_ring: Vec<f32>,
    /// Delta-rule state per V-head: `[n_v_heads][head_dim * head_dim]`,
    /// row-major `S[a * head_dim + b]` (see module docs). Zero-initialized.
    pub ssm_state: Vec<f32>,
}

impl Qwen35GdnState {
    /// Allocate zeroed state for the given dims.
    pub fn new(dims: &Qwen35GdnDims) -> Self {
        let channels = dims.conv_channels();
        Self {
            conv_ring: vec![0.0; channels * dims.kernel.saturating_sub(1)],
            ssm_state: vec![0.0; dims.n_v_heads * dims.head_dim * dims.head_dim],
        }
    }
}

// ---------------------------------------------------------------------------
// Elementwise helpers (ggml-faithful)
// ---------------------------------------------------------------------------

/// Logistic sigmoid.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// SiLU / swish: `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Softplus with ggml's threshold shortcut: `(x > 20) ? x : log(1 + exp(x))`
/// (ggml-impl.h `ggml_compute_softplus_f32`; same convention as the mamba
/// triton kernel ggml cites).
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

// ---------------------------------------------------------------------------
// Primitives
// ---------------------------------------------------------------------------

/// In-place L2 norm matching `ggml_compute_forward_l2_norm_f32`:
/// `scale = 1 / max(||x||₂, eps)` — eps is a norm FLOOR (not added under the
/// root). qwen35.cpp passes `f_norm_rms_eps` as this eps.
pub fn l2_norm_inplace(x: &mut [f32], eps: f32) {
    let sum_sq: f32 = x.iter().map(|v| v * v).sum();
    let norm = sum_sq.sqrt();
    let scale = 1.0 / norm.max(eps);
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// Per-head RMSNorm over `head_dim` with shared weight, then SiLU gating:
/// `out[i] = x[i] / sqrt(mean(x²) + eps) * w[i % head_dim] * silu(z[i])`.
///
/// Mirrors qwen35.cpp `build_norm_gated`: the norm operates along the head
/// dim independently for each head (weight is `[head_dim]`, broadcast across
/// heads), and the gate `z` has the same layout as `out`.
pub fn gated_rmsnorm_silu(out: &mut [f32], z: &[f32], w: &[f32], head_dim: usize, eps: f32) {
    assert_eq!(out.len() % head_dim, 0, "out must be whole heads");
    assert_eq!(z.len(), out.len());
    assert_eq!(w.len(), head_dim);
    for h in 0..out.len() / head_dim {
        let seg = &mut out[h * head_dim..(h + 1) * head_dim];
        let mean_sq = seg.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
        let scale = 1.0 / (mean_sq + eps).sqrt();
        for (i, v) in seg.iter_mut().enumerate() {
            *v = *v * scale * w[i] * silu(z[h * head_dim + i]);
        }
    }
}

/// Per-head RMSNorm over `head_dim` with shared weight, then sigmoid gating:
/// `out[i] = x[i] / sqrt(mean(x²) + eps) * w[i % head_dim] * sigmoid(z[i])`.
///
/// Qwen4-exp variant (qwen4exp.cpp `build_norm_gated`, :796-810): "the one
/// numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu".
pub fn gated_rmsnorm_sigmoid(out: &mut [f32], z: &[f32], w: &[f32], head_dim: usize, eps: f32) {
    assert_eq!(out.len() % head_dim, 0, "out must be whole heads");
    assert_eq!(z.len(), out.len());
    assert_eq!(w.len(), head_dim);
    for h in 0..out.len() / head_dim {
        let seg = &mut out[h * head_dim..(h + 1) * head_dim];
        let mean_sq = seg.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
        let scale = 1.0 / (mean_sq + eps).sqrt();
        for (i, v) in seg.iter_mut().enumerate() {
            *v = *v * scale * w[i] * sigmoid(z[h * head_dim + i]);
        }
    }
}

/// z-gate activation of the final gated RMSNorm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnGateAct {
    /// Qwen3.5: `silu(z)` (qwen35.cpp `build_norm_gated`).
    Silu,
    /// Qwen4-exp: `sigmoid(z)` — the one numerical difference from Qwen3.5's
    /// GDN (qwen4exp.cpp:806).
    Sigmoid,
}

/// One decode token of the causal depthwise short conv over fused qkv
/// channels, followed by SiLU on **all** channels (qwen35.cpp applies
/// `ggml_silu` to the entire conv output).
///
/// # Layout contracts
/// - `ring`: `[channels][kernel - 1]` flat, chronological (oldest first),
///   shifted in place (drop oldest, append current frame).
/// - `conv_w`: per-channel contiguous kernel weights, `conv_w[c * kernel + k]`
///   (matches ggml's `ne[0] = kernel_size` contiguous layout and pesti's
///   existing flat `ssm_conv1d_weight` convention). **Loader wiring must
///   verify the GGUF byte order matches this contract.**
/// - `x`: current frame `[channels]`.
///
/// Returns `silu(conv_out)` `[channels]`.
pub fn conv_silu_step(
    ring: &mut [f32],
    conv_w: &[f32],
    x: &[f32],
    kernel: usize,
    channels: usize,
) -> Vec<f32> {
    let kh = kernel.saturating_sub(1); // history slots per channel
    assert_eq!(ring.len(), channels * kh);
    assert_eq!(x.len(), channels);
    assert_eq!(conv_w.len(), channels * kernel);

    let mut out = vec![0.0f32; channels];
    for c in 0..channels {
        let hist = &mut ring[c * kh..(c + 1) * kh];
        // Frames are [history (oldest..newest), current].
        let mut acc = 0.0f32;
        for k in 0..kernel {
            let val = if k < kh { hist[k] } else { x[c] };
            acc += conv_w[c * kernel + k] * val;
        }
        out[c] = silu(acc);
        // Shift ring left, append current frame.
        if kh > 0 {
            hist.copy_within(1..kh, 0);
            hist[kh - 1] = x[c];
        }
    }
    out
}

/// Single-head delta-rule decode step (delta-net-base.cpp AR path).
///
/// # Contracts
/// - `state`: this head's matrix, flat row-major `S[a * dim + b]`, length
///   `dim * dim`. Updated in place.
/// - `q`: pre-scaled by `1/sqrt(dim)` and L2-normalized (caller's job —
///   llama.cpp applies the scale inside `build_delta_net`).
/// - `k`: L2-normalized. `v`: raw (post conv+SiLU).
/// - `gate`: log-decay for this head (`ssm_a * softplus(alpha + dt_bias)`);
///   the decay factor applied is `exp(gate)`.
/// - `beta`: sigmoid-gated scalar in (0, 1).
///
/// Returns the readout `o[b] = Σ_a S[a,b] · q[a]` computed from the
/// **updated** state (llama.cpp order: decay → correct → update → read out).
pub fn delta_rule_step(
    state: &mut [f32],
    dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: f32,
    beta: f32,
) -> Vec<f32> {
    assert_eq!(state.len(), dim * dim);
    assert_eq!(q.len(), dim);
    assert_eq!(k.len(), dim);
    assert_eq!(v.len(), dim);

    // Decay: S *= exp(gate).
    let decay = gate.exp();
    for s in state.iter_mut() {
        *s *= decay;
    }

    // sk[b] = Σ_a S[a,b] · k[a];  d = β(v − sk).
    let mut d = vec![0.0f32; dim];
    for b in 0..dim {
        let mut sk = 0.0f32;
        for a in 0..dim {
            sk += state[a * dim + b] * k[a];
        }
        d[b] = beta * (v[b] - sk);
    }

    // Rank-1 update: S[a,b] += k[a] · d[b].
    for a in 0..dim {
        let ka = k[a];
        if ka != 0.0 {
            let row = &mut state[a * dim..(a + 1) * dim];
            for b in 0..dim {
                row[b] += ka * d[b];
            }
        }
    }

    // Readout from the updated state: o[b] = Σ_a S[a,b] · q[a].
    let mut o = vec![0.0f32; dim];
    for b in 0..dim {
        let mut acc = 0.0f32;
        for a in 0..dim {
            acc += state[a * dim + b] * q[a];
        }
        o[b] = acc;
    }
    o
}

// ---------------------------------------------------------------------------
// Orchestrator: full decode step
// ---------------------------------------------------------------------------

/// Full Qwen3.5 gated delta net decode step for one layer.
///
/// All inputs are already-projected tensors (the caller runs the GEMMs):
/// - `qkv`: `[conv_channels]` = `W_qkv @ x`, laid out `[Q | K | V]` with
///   Q/K blocks of `key_dim()` and V block of `value_dim()`.
/// - `z`: `[value_dim]` = `attn_gate @ x` (output gate).
/// - `beta_raw`: `[n_v_heads]` pre-sigmoid beta projection.
/// - `alpha_raw`: `[n_v_heads]` pre-softplus alpha projection.
/// - `conv_w`: `[channels * kernel]`, per-channel contiguous
///   (`conv_w[c * kernel + k]`).
/// - `ssm_a`: `[n_v_heads]` decay coefficients (typically negative).
/// - `dt_bias`: `[n_v_heads]`.
/// - `norm_w`: `[head_dim]` shared per-head gated-RMSNorm weight.
///
/// Returns the gated-normed concatenated readout `[value_dim]`, ready for
/// the `ssm_out` projection.
pub fn qwen35_gdn_decode_step(
    state: &mut Qwen35GdnState,
    dims: &Qwen35GdnDims,
    qkv: &[f32],
    z: &[f32],
    beta_raw: &[f32],
    alpha_raw: &[f32],
    conv_w: &[f32],
    ssm_a: &[f32],
    dt_bias: &[f32],
    norm_w: &[f32],
) -> Vec<f32> {
    gdn_decode_step(
        state,
        dims,
        GdnGateAct::Silu,
        qkv,
        z,
        beta_raw,
        alpha_raw,
        conv_w,
        ssm_a,
        dt_bias,
        norm_w,
    )
}

/// Parameterized decode step — [`qwen35_gdn_decode_step`] with an explicit
/// z-gate activation (Qwen4-exp uses [`GdnGateAct::Sigmoid`], qwen4exp.cpp:806).
#[allow(clippy::too_many_arguments)]
pub fn gdn_decode_step(
    state: &mut Qwen35GdnState,
    dims: &Qwen35GdnDims,
    gate_act: GdnGateAct,
    qkv: &[f32],
    z: &[f32],
    beta_raw: &[f32],
    alpha_raw: &[f32],
    conv_w: &[f32],
    ssm_a: &[f32],
    dt_bias: &[f32],
    norm_w: &[f32],
) -> Vec<f32> {
    let channels = dims.conv_channels();
    let key_dim = dims.key_dim();
    let value_dim = dims.value_dim();
    let hd = dims.head_dim;

    assert_eq!(qkv.len(), channels);
    assert_eq!(z.len(), value_dim);
    assert_eq!(beta_raw.len(), dims.n_v_heads);
    assert_eq!(alpha_raw.len(), dims.n_v_heads);
    assert_eq!(conv_w.len(), channels * dims.kernel);
    assert_eq!(ssm_a.len(), dims.n_v_heads);
    assert_eq!(dt_bias.len(), dims.n_v_heads);
    assert_eq!(norm_w.len(), hd);
    assert_eq!(
        state.conv_ring.len(),
        channels * dims.kernel.saturating_sub(1)
    );
    assert_eq!(state.ssm_state.len(), value_dim * hd);

    // 1. Depthwise causal conv + SiLU over the fused qkv (all channels).
    let conv_out = conv_silu_step(&mut state.conv_ring, conv_w, qkv, dims.kernel, channels);

    // 2. Split Q | K | V.
    let (q_raw, rest) = conv_out.split_at(key_dim);
    let (k_raw, v_raw) = rest.split_at(key_dim);

    // 3./4. Per-head L2 norm on q/k, then scale q by 1/sqrt(head_dim).
    // Order matches llama.cpp: L2 norm in qwen35.cpp, scale inside
    // build_delta_net. The eps floor makes the order observable only for
    // degenerate inputs; we follow the reference exactly.
    let q_scale = 1.0 / (hd as f32).sqrt();
    let mut q_normed = q_raw.to_vec();
    let mut k_normed = k_raw.to_vec();
    for h in 0..dims.n_qk_heads {
        l2_norm_inplace(&mut q_normed[h * hd..(h + 1) * hd], dims.eps);
        l2_norm_inplace(&mut k_normed[h * hd..(h + 1) * hd], dims.eps);
    }

    // 5. Per-V-head delta rule with GQA tiling (v_head h uses q/k head
    // h % n_qk_heads — ggml_repeat tiles).
    let mut out = vec![0.0f32; value_dim];
    for hv in 0..dims.n_v_heads {
        let qk = hv % dims.n_qk_heads;
        let gate = ssm_a[hv] * softplus(alpha_raw[hv] + dt_bias[hv]);
        let beta = sigmoid(beta_raw[hv]);

        let mut q_seg = vec![0.0f32; hd];
        for i in 0..hd {
            q_seg[i] = q_normed[qk * hd + i] * q_scale;
        }

        let o = delta_rule_step(
            &mut state.ssm_state[hv * hd * hd..(hv + 1) * hd * hd],
            hd,
            &q_seg,
            &k_normed[qk * hd..(qk + 1) * hd],
            &v_raw[hv * hd..(hv + 1) * hd],
            gate,
            beta,
        );
        out[hv * hd..(hv + 1) * hd].copy_from_slice(&o);
    }

    // 6. Per-head gated RMSNorm × activation(z) — silu for Qwen3.5,
    //    sigmoid for Qwen4-exp (qwen4exp.cpp:806).
    match gate_act {
        GdnGateAct::Silu => gated_rmsnorm_silu(&mut out, z, norm_w, hd, dims.eps),
        GdnGateAct::Sigmoid => gated_rmsnorm_sigmoid(&mut out, z, norm_w, hd, dims.eps),
    }
    out
}

// ---------------------------------------------------------------------------
// Tests — hand-computed anchors
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random inputs in [-0.5, 0.5).
    fn lcg(seed: u32) -> impl Iterator<Item = f32> {
        let mut s = seed;
        std::iter::from_fn(move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            Some(((s >> 8) as f32) / 8_388_608.0 - 0.5)
        })
    }

    fn vec_from_iter(it: impl Iterator<Item = f32>, n: usize) -> Vec<f32> {
        it.take(n).collect()
    }

    // -- elementwise helpers -------------------------------------------------

    #[test]
    fn sigmoid_silu_anchors() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert_eq!(silu(0.0), 0.0);
        // silu(2) = 2 / (1 + e^-2) = 1.7615941559557646
        assert!((silu(2.0) - 1.7615942).abs() < 1e-6);
        // Large-|x| behavior: silu(x) ≈ x for x >> 0, → 0⁻ for x << 0.
        assert!((silu(30.0) - 30.0).abs() < 1e-6);
        assert!(silu(-30.0).abs() < 1e-9);
    }

    #[test]
    fn softplus_threshold_and_anchor() {
        // softplus(0) = ln 2
        assert!((softplus(0.0) - 0.6931472).abs() < 1e-6);
        // Threshold branch: exact identity above 20.
        assert_eq!(softplus(30.0), 30.0);
        // At the threshold both branches agree to ~e^-20.
        assert!((softplus(20.0) - 20.0).abs() < 1e-6);
        // softplus(-1) = log(1 + e^-1) = 0.3132617
        assert!((softplus(-1.0) - 0.3132617).abs() < 1e-6);
    }

    // -- L2 norm --------------------------------------------------------------

    #[test]
    fn l2_norm_unit_vector() {
        let mut x = vec![3.0f32, 4.0];
        l2_norm_inplace(&mut x, 1e-6);
        assert!((x[0] - 0.6).abs() < 1e-6);
        assert!((x[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn l2_norm_eps_floor() {
        // ||x|| = 1e-4 < eps = 1e-3 → scale = 1/eps (floor engages).
        // Tolerance accounts for f32 rounding of 1/1e-3; a missing floor
        // would be off by ~0.54, so 1e-6 still discriminates.
        let mut x = vec![6e-5f32, 8e-5];
        l2_norm_inplace(&mut x, 1e-3);
        assert!((x[0] - 0.06).abs() < 1e-6);
        assert!((x[1] - 0.08).abs() < 1e-6);
    }

    // -- short conv -----------------------------------------------------------

    #[test]
    fn conv_step_single_channel() {
        // kernel=3, channels=1: ring=[h0, h1], current frame v.
        let mut ring = vec![0.5f32, -0.25];
        let w = [0.5f32, -0.5, 0.25];
        let x = [1.0f32];
        let out = conv_silu_step(&mut ring, &w, &x, 3, 1);
        // raw = 0.5*0.5 + (-0.5)*(-0.25) + 0.25*1.0 = 0.625; silu(0.625).
        let expected = 0.625 / (1.0 + (-0.625f32).exp());
        assert!((out[0] - expected).abs() < 1e-6);
        // Ring shifted: oldest dropped, current appended → [-0.25, 1.0].
        assert!((ring[0] - (-0.25)).abs() < 1e-7);
        assert!((ring[1] - 1.0).abs() < 1e-7);
    }

    #[test]
    fn conv_step_multichannel_layout() {
        // kernel=2, channels=2: channel c uses conv_w[c*2 + k].
        let mut ring = vec![1.0f32, 2.0]; // ch0 hist=[1.0], ch1 hist=[2.0]
        let w = [10.0f32, 1.0, 100.0, 1.0]; // ch0: w=[10,1], ch1: w=[100,1]
        let x = [0.5f32, -0.5];
        let out = conv_silu_step(&mut ring, &w, &x, 2, 2);
        // ch0 raw = 10*1.0 + 1*0.5 = 10.5; ch1 raw = 100*2.0 + 1*(-0.5) = 199.5
        let e0 = 10.5 / (1.0 + (-10.5f32).exp());
        let e1 = 199.5 / (1.0 + (-199.5f32).exp()); // silu(199.5) == 199.5 in f32
        assert!((out[0] - e0).abs() < 1e-4);
        assert!((out[1] - e1).abs() < 1e-3);
        // Rings: ch0 → [0.5], ch1 → [-0.5].
        assert!((ring[0] - 0.5).abs() < 1e-7);
        assert!((ring[1] - (-0.5)).abs() < 1e-7);
    }

    // -- delta rule -----------------------------------------------------------

    #[test]
    fn delta_rule_hand_computed_exact() {
        // dim=2, S rows (a-major): a=0 → [1, 2], a=1 → [3, 4].
        // gate=0 → decay=1 (exact in f32). k=[1,0], q=[1,0], v=[1,1], β=1.
        let mut s = vec![1.0f32, 2.0, 3.0, 4.0];
        let o = delta_rule_step(&mut s, 2, &[1.0, 0.0], &[1.0, 0.0], &[1.0, 1.0], 0.0, 1.0);
        // sk = [1, 2]; d = v − sk = [0, −1]
        // S += k⊗d: row a=0 += 1·[0,−1] → [[1, 1], [3, 4]]
        assert_eq!(s, vec![1.0, 1.0, 3.0, 4.0]);
        // o[b] = Σ_a S[a,b]·q[a] = row a=0 → [1, 1]
        assert_eq!(o, vec![1.0, 1.0]);
    }

    #[test]
    fn delta_rule_hand_computed_with_decay() {
        // Same setup with gate = ln(0.5) → decay 0.5 (f32 rounding ~1e-7).
        let mut s = vec![1.0f32, 2.0, 3.0, 4.0];
        let gate = 0.5f32.ln();
        let o = delta_rule_step(&mut s, 2, &[1.0, 0.0], &[1.0, 0.0], &[1.0, 1.0], gate, 1.0);
        // S' = [[0.5, 1], [1.5, 2]]; sk = [0.5, 1]; d = [0.5, 0]
        // S'' = [[1, 1], [1.5, 2]] (row a=1 unchanged: k[1]=0)
        let expected_s = [1.0f32, 1.0, 1.5, 2.0];
        for (got, exp) in s.iter().zip(expected_s) {
            assert!((got - exp).abs() < 1e-5, "state mismatch: {got} vs {exp}");
        }
        // o = [1, 1]
        assert!((o[0] - 1.0).abs() < 1e-5);
        assert!((o[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn delta_rule_beta_scales_correction() {
        // β=0 → d=0 → state only decays; readout from decayed state.
        let mut s = vec![2.0f32];
        let o = delta_rule_step(&mut s, 1, &[1.0], &[1.0], &[5.0], 0.0, 0.0);
        assert_eq!(s, vec![2.0]); // decay=exp(0)=1, d=β(v−sk)=0
        assert!((o[0] - 2.0).abs() < 1e-6); // o = S·q = 2
    }

    // -- gated RMSNorm ----------------------------------------------------------

    #[test]
    fn gated_rmsnorm_per_head_isolation() {
        // Two heads of dim 2: [3,4] and [1,1]. Per-head normalization is the
        // point: head 1 has rms([1,1]) = 1 exactly, so its output pins to
        // silu(z) regardless of head 0's magnitude.
        let mut out = vec![3.0f32, 4.0, 1.0, 1.0];
        let z = vec![1.0f32; 4];
        let w = vec![1.0f32; 2];
        gated_rmsnorm_silu(&mut out, &z, &w, 2, 0.0);
        // silu(1) = 1/(1 + e^-1) = 0.7310585786300049
        let silu1 = 1.0 / (1.0 + (-1.0f32).exp());
        assert!((out[2] - silu1).abs() < 1e-6, "head1[0]: {}", out[2]);
        assert!((out[3] - silu1).abs() < 1e-6, "head1[1]: {}", out[3]);
        // Head 0: [3,4]/sqrt(12.5) · silu(1) — computed with raw std math.
        let e0 = 3.0 / 12.5f32.sqrt() * silu1;
        let e1 = 4.0 / 12.5f32.sqrt() * silu1;
        assert!((out[0] - e0).abs() < 1e-6);
        assert!((out[1] - e1).abs() < 1e-6);
    }

    // -- orchestrator -----------------------------------------------------------

    fn smoke_dims() -> Qwen35GdnDims {
        Qwen35GdnDims {
            n_qk_heads: 1,
            n_v_heads: 2,
            head_dim: 4,
            kernel: 2,
            eps: 1e-6,
        }
    }

    #[test]
    fn decode_step_smoke_shapes_and_determinism() {
        let dims = smoke_dims();
        let channels = dims.conv_channels(); // 2*4 + 2*4 = 16
        assert_eq!(channels, 16);

        let mut rng = lcg(42);
        let qkv = vec_from_iter(&mut rng, channels);
        let z = vec_from_iter(&mut rng, dims.value_dim());
        let beta_raw = vec_from_iter(&mut rng, dims.n_v_heads);
        let alpha_raw = vec_from_iter(&mut rng, dims.n_v_heads);
        let conv_w = vec_from_iter(&mut rng, channels * dims.kernel);
        let dt_bias = vec_from_iter(&mut rng, dims.n_v_heads);
        let norm_w = vec_from_iter(&mut rng, dims.head_dim);
        // Negative decay coefficients (realistic A-log style).
        let ssm_a = [-2.0f32, -1.0];

        let mut state = Qwen35GdnState::new(&dims);
        assert_eq!(state.conv_ring.len(), channels * (dims.kernel - 1));
        assert_eq!(state.ssm_state.len(), dims.value_dim() * dims.head_dim);

        // Three decode steps; outputs must be finite and correctly shaped.
        for _ in 0..3 {
            let out = qwen35_gdn_decode_step(
                &mut state, &dims, &qkv, &z, &beta_raw, &alpha_raw, &conv_w, &ssm_a, &dt_bias,
                &norm_w,
            );
            assert_eq!(out.len(), dims.value_dim());
            assert!(out.iter().all(|v| v.is_finite()), "non-finite readout");
        }

        // Determinism: identical state + identical inputs → bitwise-identical output.
        let mut state_clone = state.clone();
        let out_a = qwen35_gdn_decode_step(
            &mut state, &dims, &qkv, &z, &beta_raw, &alpha_raw, &conv_w, &ssm_a, &dt_bias, &norm_w,
        );
        let out_b = qwen35_gdn_decode_step(
            &mut state_clone,
            &dims,
            &qkv,
            &z,
            &beta_raw,
            &alpha_raw,
            &conv_w,
            &ssm_a,
            &dt_bias,
            &norm_w,
        );
        assert_eq!(out_a, out_b);
    }

    #[test]
    fn decode_step_gqa_tiling_zero_head() {
        // n_qk=2, n_v=4: v_head h uses q/k head h % 2. Zero the q/k segments
        // of head 1 → v_heads 1 and 3 must read out exactly zero (o = Σ S·q
        // with q = 0), while heads 0 and 2 (tiled to head 0) stay nonzero.
        let dims = Qwen35GdnDims {
            n_qk_heads: 2,
            n_v_heads: 4,
            head_dim: 4,
            kernel: 2,
            eps: 1e-6,
        };
        let channels = dims.conv_channels(); // 2*8 + 16 = 32
        let key_dim = dims.key_dim(); // 8

        let mut rng = lcg(7);
        let mut qkv = vec_from_iter(&mut rng, channels);
        // Layout [Q(8) | K(8) | V(16)]; zero Q head 1 (qkv[4..8]) and
        // K head 1 (qkv[12..16]). Depthwise conv keeps those channels zero.
        for v in &mut qkv[4..8] {
            *v = 0.0;
        }
        for v in &mut qkv[key_dim + 4..key_dim + 8] {
            *v = 0.0;
        }
        let z = vec_from_iter(&mut rng, dims.value_dim());
        let beta_raw = vec_from_iter(&mut rng, dims.n_v_heads);
        let alpha_raw = vec_from_iter(&mut rng, dims.n_v_heads);
        let conv_w = vec_from_iter(&mut rng, channels * dims.kernel);
        let dt_bias = vec_from_iter(&mut rng, dims.n_v_heads);
        let norm_w = vec_from_iter(&mut rng, dims.head_dim);
        let ssm_a = [-2.0f32, -1.0, -2.0, -1.0];

        let mut state = Qwen35GdnState::new(&dims);
        // Two steps so the state is warm (step 1 readout could be degenerate).
        let mut out = Vec::new();
        for _ in 0..2 {
            out = qwen35_gdn_decode_step(
                &mut state, &dims, &qkv, &z, &beta_raw, &alpha_raw, &conv_w, &ssm_a, &dt_bias,
                &norm_w,
            );
        }

        let hd = dims.head_dim;
        // Heads 1 and 3 (tiled to zeroed q/k head): exactly zero.
        assert!(
            out[hd..2 * hd].iter().all(|v| *v == 0.0),
            "v_head 1 must be zero"
        );
        assert!(
            out[3 * hd..4 * hd].iter().all(|v| *v == 0.0),
            "v_head 3 must be zero"
        );
        // Heads 0 and 2 (tiled to live q/k head 0): at least one nonzero.
        let head0_nonzero = out[0..hd].iter().any(|v| v.abs() > 1e-12);
        let head2_nonzero = out[2 * hd..3 * hd].iter().any(|v| v.abs() > 1e-12);
        assert!(
            head0_nonzero || head2_nonzero,
            "tiled-to-head-0 readouts must be nonzero"
        );
    }
}
