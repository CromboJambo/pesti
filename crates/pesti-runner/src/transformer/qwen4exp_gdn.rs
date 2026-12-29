//! Qwen4-exp GDN (gated delta net) layer forward — stage 4b.
//!
//! Wiring reference: master `qwen4exp.cpp` `build_layer_attn_linear`
//! (:1451-1596). The recurrence itself is the shared `llm_build_delta_net_base`
//! algorithm that [`crate::transformer::qwen35_gdn`] already implements and
//! anchors — Qwen4-exp differs in three ways, all handled here:
//!
//! 1. **z-gate activation**: the final gated RMSNorm multiplies by `sigmoid(z)`,
//!    not `silu(z)` ("the one numerical difference from Qwen3.5's GDN",
//!    qwen4exp.cpp:806) → [`GdnGateAct::Sigmoid`].
//! 2. **Merged projections**: `attn_qkv_gate` = `[q|k|v|z]` (split at
//!    `conv_channels`, :775-780) and `ssm_beta_alpha_cat` = `[beta|alpha]`
//!    (:1487-1495, `[a|b]` merge convention).
//! 3. **Tensor dtypes**: qkv_gate Q5_K, beta_alpha/out Q8_0, conv/a/dt/norm
//!    F32 — dequantized once at load (tier D in spec §8);
//!    [`GdnLayerWeights::from_raw`] is the production seam.
//!
//! Dimension mapping from `Qwen4ExpConfig` (identical hparam names to Qwen3.5):
//! `n_qk_heads = ssm.group_count` (16), `n_v_heads = ssm.time_step_rank` (32),
//! `head_dim = ssm.state_size` (128), `kernel = ssm.conv_kernel` (4).

use crate::error::{Result, RunnerError};
use crate::transformer::qwen4exp_model::phase_timing;
use crate::transformer::qwen4exp_moe::{dequant_by_dtype, gemv_colmajor, gemv_colmajor_par};
use crate::transformer::qwen35_gdn::{GdnGateAct, Qwen35GdnDims, Qwen35GdnState, gdn_decode_step};

/// Dequantized weights for one GDN layer (tier D: dense, materialized once).
///
/// Projection matrices use ggml's `[ne0 = in_dim, ne1 = out_dim]` layout, i.e.
/// column-major flat `w[o * in_dim + i]` — exactly what [`gemv_colmajor`] eats.
pub struct GdnLayerWeights {
    /// Embedding width (`n_embd`, 2048).
    pub n_embd: usize,
    /// `attn_qkv_gate`: `[n_embd × (conv_channels + value_dim)]`, Q5_K in the
    /// file; output columns `[q | k | v | z]`.
    pub qkv_gate_w: Vec<f32>,
    /// `ssm_beta_alpha`: `[n_embd × (2 * n_v_heads)]`, Q8_0; columns
    /// `[beta | alpha]` (:1487-1495).
    pub beta_alpha_w: Vec<f32>,
    /// `ssm_conv1d`: flat `[channels * kernel]` in file order
    /// (`conv_w[c * kernel + k]`). The GGUF tensor is `(ne0 = kernel,
    /// ne1 = channels)`, so the raw F32 bytes map 1:1 onto this layout.
    pub conv_w: Vec<f32>,
    /// `ssm_a`: `[n_v_heads]` (stores `-exp(A_log)`; gate =
    /// `ssm_a * softplus(alpha + dt_bias)`, :1509-1513).
    pub ssm_a: Vec<f32>,
    /// `ssm_dt.bias`: `[n_v_heads]`.
    pub dt_bias: Vec<f32>,
    /// `ssm_norm`: `[head_dim]` shared RMSNorm weight.
    pub norm_w: Vec<f32>,
    /// `ssm_out`: `[value_dim × n_embd]`, Q8_0.
    pub out_w: Vec<f32>,
}

impl GdnLayerWeights {
    /// Build from raw GGUF tensor bytes (production load seam, spec §8 tier D).
    ///
    /// Every tensor is a `(raw, dtype)` pair as it appears in the file;
    /// geometry is checked against `dims` via [`dequant_by_dtype`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw(
        n_embd: usize,
        dims: &Qwen35GdnDims,
        qkv_gate: (&[u8], u32),
        beta_alpha: (&[u8], u32),
        conv1d: (&[u8], u32),
        ssm_a_raw: (&[u8], u32),
        dt_bias_raw: (&[u8], u32),
        norm_raw: (&[u8], u32),
        out: (&[u8], u32),
    ) -> Result<Self> {
        let channels = dims.conv_channels();
        let value_dim = dims.value_dim();
        let n_v = dims.n_v_heads;

        Ok(Self {
            n_embd,
            qkv_gate_w: dequant_by_dtype(qkv_gate.1, qkv_gate.0, n_embd * (channels + value_dim))?,
            beta_alpha_w: dequant_by_dtype(beta_alpha.1, beta_alpha.0, n_embd * 2 * n_v)?,
            conv_w: dequant_by_dtype(conv1d.1, conv1d.0, channels * dims.kernel)?,
            ssm_a: dequant_by_dtype(ssm_a_raw.1, ssm_a_raw.0, n_v)?,
            dt_bias: dequant_by_dtype(dt_bias_raw.1, dt_bias_raw.0, n_v)?,
            norm_w: dequant_by_dtype(norm_raw.1, norm_raw.0, dims.head_dim)?,
            out_w: dequant_by_dtype(out.1, out.0, value_dim * n_embd)?,
        })
    }
}

/// One decode token through a GDN layer (qwen4exp.cpp `build_layer_attn_linear`).
///
/// `x` is the hc-mixed single-stream input `[n_embd]`; returns the projected
/// output `[n_embd]` ready for `hc_combine`. Recurrent state advances in place.
pub fn gdn_layer_forward(
    w: &GdnLayerWeights,
    dims: &Qwen35GdnDims,
    state: &mut Qwen35GdnState,
    x: &[f32],
) -> Result<Vec<f32>> {
    let channels = dims.conv_channels();
    let value_dim = dims.value_dim();
    if x.len() != w.n_embd {
        return Err(RunnerError::ModelLoad(format!(
            "qwen4exp_gdn: input length {}, expected n_embd {}",
            x.len(),
            w.n_embd
        )));
    }

    // 1. Fused qkvz projection → [q | k | v | z]; split at conv_channels
    //    (build_qkvz, :775-780).
    let qkvz = {
        let _t = phase_timing::tick(phase_timing::GDN_QKVZ);
        // Stage 6b-ii: row-parallel (bit-identical); 73% of GDN wall.
        gemv_colmajor_par(&w.qkv_gate_w, x, w.n_embd, channels + value_dim)
    };
    let (qkv, z) = qkvz.split_at(channels);

    // 2. beta/alpha projection → [beta | alpha] (:1487-1495). The delta net
    //    reads F32 gates; sigmoid(beta) and softplus(alpha + dt_bias) happen
    //    inside the decode step.
    let ba = {
        let _t = phase_timing::tick(phase_timing::GDN_BA);
        gemv_colmajor(&w.beta_alpha_w, x, w.n_embd, 2 * dims.n_v_heads)
    };
    let (beta_raw, alpha_raw) = ba.split_at(dims.n_v_heads);

    // 3. Conv + L2 norm + delta rule + sigmoid-gated RMSNorm (:806).
    let out = {
        let _t = phase_timing::tick(phase_timing::GDN_DECODE);
        gdn_decode_step(
            state,
            dims,
            GdnGateAct::Sigmoid,
            qkv,
            z,
            beta_raw,
            alpha_raw,
            &w.conv_w,
            &w.ssm_a,
            &w.dt_bias,
            &w.norm_w,
        )
    };

    // 4. Output projection [value_dim → n_embd] (:1590).
    Ok({
        let _t = phase_timing::tick(phase_timing::GDN_OUT);
        // Stage 6b-ii: row-parallel (bit-identical); 23% of GDN wall.
        gemv_colmajor_par(&w.out_w, &out, value_dim, w.n_embd)
    })
}

// ---------------------------------------------------------------------------
// Tests — synthetic anchors (stage-3 pattern: independent reference, exact)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::qwen35_gdn::{
        delta_rule_step, gated_rmsnorm_sigmoid, l2_norm_inplace, qwen35_gdn_decode_step, sigmoid,
        silu, softplus,
    };

    /// Deterministic pseudo-random inputs in [-0.5, 0.5).
    fn lcg(seed: u32) -> impl Iterator<Item = f32> {
        let mut s = seed;
        std::iter::from_fn(move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            Some(((s >> 8) as f32) / 8_388_608.0 - 0.5)
        })
    }

    /// Small dims so the whole layer fits in a test: key_dim=16, value_dim=32,
    /// conv_channels=64, qkvz width=96.
    fn small_dims() -> Qwen35GdnDims {
        Qwen35GdnDims {
            n_qk_heads: 2,
            n_v_heads: 4,
            head_dim: 8,
            kernel: 4,
            eps: 1e-6,
        }
    }

    #[test]
    fn gated_rmsnorm_sigmoid_anchor() {
        // out=[1,3], z=[0, ln 3] → sigmoid(z) = [0.5, 0.75]; w=[1,2]; eps=0.
        let mut out = vec![1.0f32, 3.0];
        let z = vec![0.0f32, 3.0f32.ln()];
        let w = vec![1.0f32, 2.0];
        gated_rmsnorm_sigmoid(&mut out, &z, &w, 2, 0.0);
        let scale = 1.0 / ((1.0 + 9.0) / 2.0f32).sqrt(); // mean_sq = 5
        assert!(
            (out[0] - 1.0 * scale * 1.0 * 0.5).abs() < 1e-6,
            "{}",
            out[0]
        );
        assert!(
            (out[1] - 3.0 * scale * 2.0 * 0.75).abs() < 1e-6,
            "{}",
            out[1]
        );
    }

    #[test]
    fn decode_step_silu_path_unchanged() {
        // Refactor guard: gdn_decode_step(Silu) must be bit-exact with the
        // pre-existing qwen35_gdn_decode_step wrapper.
        let dims = small_dims();
        let mut s1 = Qwen35GdnState::new(&dims);
        let mut s2 = Qwen35GdnState::new(&dims);
        let channels = dims.conv_channels();
        let value_dim = dims.value_dim();
        let mut rng = lcg(42);
        let qkv: Vec<f32> = (&mut rng).take(channels).collect();
        let z: Vec<f32> = (&mut rng).take(value_dim).collect();
        let beta_raw: Vec<f32> = (&mut rng).take(dims.n_v_heads).collect();
        let alpha_raw: Vec<f32> = (&mut rng).take(dims.n_v_heads).collect();
        let conv_w: Vec<f32> = (&mut rng).take(channels * dims.kernel).collect();
        let ssm_a: Vec<f32> = (&mut rng).take(dims.n_v_heads).collect();
        let dt_bias: Vec<f32> = (&mut rng).take(dims.n_v_heads).collect();
        let norm_w: Vec<f32> = (&mut rng).take(dims.head_dim).collect();

        let a = qwen35_gdn_decode_step(
            &mut s1, &dims, &qkv, &z, &beta_raw, &alpha_raw, &conv_w, &ssm_a, &dt_bias, &norm_w,
        );
        let b = gdn_decode_step(
            &mut s2,
            &dims,
            GdnGateAct::Silu,
            &qkv,
            &z,
            &beta_raw,
            &alpha_raw,
            &conv_w,
            &ssm_a,
            &dt_bias,
            &norm_w,
        );
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn gdn_layer_forward_synthetic_two_tokens() {
        // Independent reference: naive conv with explicit history, naive split
        // + L2 norm, the anchored delta_rule_step for the recurrence (covered
        // by qwen35_gdn's own hand-computed anchors), mirrored gating and
        // matmul order. Two tokens exercise conv-ring shifting and state
        // evolution across steps.
        let dims = small_dims();
        let n_embd = 12;
        let channels = dims.conv_channels(); // 64
        let value_dim = dims.value_dim(); // 32
        let hd = dims.head_dim; // 8
        let key_dim = dims.key_dim(); // 16

        let mut rng = lcg(7);
        let w = GdnLayerWeights {
            n_embd,
            qkv_gate_w: (&mut rng).take(n_embd * (channels + value_dim)).collect(),
            beta_alpha_w: (&mut rng).take(n_embd * 2 * dims.n_v_heads).collect(),
            conv_w: (&mut rng).take(channels * dims.kernel).collect(),
            ssm_a: (&mut rng).take(dims.n_v_heads).collect(),
            dt_bias: (&mut rng).take(dims.n_v_heads).collect(),
            norm_w: (&mut rng).take(hd).collect(),
            out_w: (&mut rng).take(value_dim * n_embd).collect(),
        };
        let mut state = Qwen35GdnState::new(&dims);
        let mut ref_state = Qwen35GdnState::new(&dims);
        // Reference conv history: [channels][kernel-1], chronological.
        let mut hist = vec![0.0f32; channels * (dims.kernel - 1)];

        for step in 0..2 {
            let x: Vec<f32> = (&mut rng).take(n_embd).collect();

            // Matmuls — mirror gemv_colmajor's ascending-i accumulation.
            let qkvz: Vec<f32> = (0..channels + value_dim)
                .map(|o| {
                    (0..n_embd)
                        .map(|i| w.qkv_gate_w[o * n_embd + i] * x[i])
                        .sum()
                })
                .collect();
            let ba: Vec<f32> = (0..2 * dims.n_v_heads)
                .map(|o| {
                    (0..n_embd)
                        .map(|i| w.beta_alpha_w[o * n_embd + i] * x[i])
                        .sum()
                })
                .collect();
            let qkv_ref = &qkvz[..channels];
            let z_ref = &qkvz[channels..];

            // Conv + SiLU — mirror conv_silu_step accumulation and ring shift
            // (per-channel window, exactly like the kernel's slicing).
            let kh = dims.kernel - 1;
            let mut conv_out = vec![0.0f32; channels];
            for c in 0..channels {
                let mut acc = 0.0f32;
                for k in 0..dims.kernel {
                    let val = if k < kh { hist[c * kh + k] } else { qkv_ref[c] };
                    acc += w.conv_w[c * dims.kernel + k] * val;
                }
                conv_out[c] = silu(acc);
                let slot = &mut hist[c * kh..(c + 1) * kh];
                slot.copy_within(1..kh, 0);
                slot[kh - 1] = qkv_ref[c];
            }

            // Split [q | k | v], per-head L2 norm on q/k (decode-step order).
            let q_scale = 1.0 / (hd as f32).sqrt();
            let mut q_normed = vec![0.0f32; key_dim];
            let mut k_normed = vec![0.0f32; key_dim];
            for h in 0..dims.n_qk_heads {
                q_normed[h * hd..(h + 1) * hd].copy_from_slice(&conv_out[h * hd..(h + 1) * hd]);
                k_normed[h * hd..(h + 1) * hd]
                    .copy_from_slice(&conv_out[key_dim + h * hd..key_dim + (h + 1) * hd]);
            }
            for h in 0..dims.n_qk_heads {
                l2_norm_inplace(&mut q_normed[h * hd..(h + 1) * hd], dims.eps);
                l2_norm_inplace(&mut k_normed[h * hd..(h + 1) * hd], dims.eps);
            }

            // Delta rule per v-head with GQA tiling (anchored kernel; the
            // reference state evolves identically because it receives the
            // same calls in the same order).
            let mut out_ref = vec![0.0f32; value_dim];
            for hv in 0..dims.n_v_heads {
                let qk = hv % dims.n_qk_heads;
                let gate = w.ssm_a[hv] * softplus(ba[dims.n_v_heads + hv] + w.dt_bias[hv]);
                let beta = sigmoid(ba[hv]);
                let mut q_seg = vec![0.0f32; hd];
                for i in 0..hd {
                    q_seg[i] = q_normed[qk * hd + i] * q_scale;
                }
                let v_seg = &conv_out[2 * key_dim + hv * hd..2 * key_dim + (hv + 1) * hd];
                let o = delta_rule_step(
                    &mut ref_state.ssm_state[hv * hd * hd..(hv + 1) * hd * hd],
                    hd,
                    &q_seg,
                    &k_normed[qk * hd..(qk + 1) * hd],
                    v_seg,
                    gate,
                    beta,
                );
                out_ref[hv * hd..(hv + 1) * hd].copy_from_slice(&o);
            }

            // Sigmoid-gated RMSNorm — mirror gated_rmsnorm_sigmoid exactly.
            for h in 0..value_dim / hd {
                let seg = &mut out_ref[h * hd..(h + 1) * hd];
                let mean_sq = seg.iter().map(|v| v * v).sum::<f32>() / hd as f32;
                let scale = 1.0 / (mean_sq + dims.eps).sqrt();
                for (i, v) in seg.iter_mut().enumerate() {
                    *v = *v * scale * w.norm_w[i] * sigmoid(z_ref[h * hd + i]);
                }
            }

            // Output projection.
            let expect: Vec<f32> = (0..n_embd)
                .map(|o| {
                    (0..value_dim)
                        .map(|i| w.out_w[o * value_dim + i] * out_ref[i])
                        .sum()
                })
                .collect();

            let got = gdn_layer_forward(&w, &dims, &mut state, &x).unwrap();
            assert_eq!(got.len(), expect.len());
            for (g, e) in got.iter().zip(&expect) {
                assert_eq!(g.to_bits(), e.to_bits(), "step {step}: {g} vs {e}");
            }
        }
    }

    #[test]
    fn from_raw_q8_0_f32_geometry() {
        // Q8_0 synthesis: 34-byte block = f16 scale (1.0 → 0x3C00) + 32 i8.
        let dims = small_dims();
        let n_embd = 32; // keeps every element count a multiple of 32
        let channels = dims.conv_channels();
        let value_dim = dims.value_dim();

        let q8_pattern = |n_elements: usize| -> Vec<u8> {
            let mut v = Vec::new();
            for b in 0..n_elements.div_ceil(32) {
                v.extend_from_slice(&0x3C00u16.to_le_bytes()); // f16 1.0
                for i in 0..32 {
                    let e = b * 32 + i;
                    if e < n_elements {
                        v.push(((e % 7) as i8) as u8);
                    } else {
                        v.push(0);
                    }
                }
            }
            v
        };
        let f32_bytes =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|f| f.to_le_bytes()).collect() };

        let conv_vals: Vec<f32> = lcg(1).take(channels * dims.kernel).collect();
        let a_vals: Vec<f32> = lcg(2).take(dims.n_v_heads).collect();
        let dt_vals: Vec<f32> = lcg(3).take(dims.n_v_heads).collect();
        let norm_vals: Vec<f32> = lcg(4).take(dims.head_dim).collect();

        const F32: u32 = 0;
        const Q8_0: u32 = 8;

        let w = GdnLayerWeights::from_raw(
            n_embd,
            &dims,
            // qkv_gate as F32 for the geometry test (Q5_K dequant is covered
            // by stage-3 DequantizedSharedExpert tests).
            (
                &f32_bytes(&vec![0.25f32; n_embd * (channels + value_dim)]),
                F32,
            ),
            (&q8_pattern(n_embd * 2 * dims.n_v_heads), Q8_0),
            (&f32_bytes(&conv_vals), F32),
            (&f32_bytes(&a_vals), F32),
            (&f32_bytes(&dt_vals), F32),
            (&f32_bytes(&norm_vals), F32),
            (&q8_pattern(value_dim * n_embd), Q8_0),
        )
        .unwrap();

        // F32 passthrough is bit-exact.
        assert_eq!(w.conv_w[0].to_bits(), conv_vals[0].to_bits());
        assert_eq!(w.ssm_a.len(), dims.n_v_heads);
        assert_eq!(w.norm_w, norm_vals);
        assert_eq!(w.qkv_gate_w[0], 0.25);

        // Q8_0: scale 1.0 → value = q as f32; element e holds (e % 7).
        assert_eq!(w.beta_alpha_w.len(), n_embd * 2 * dims.n_v_heads);
        assert_eq!(w.beta_alpha_w[5], 5.0);
        assert_eq!(w.beta_alpha_w[40], (40 % 7) as f32); // block 1, i 8
        assert_eq!(w.out_w.len(), value_dim * n_embd);
        assert_eq!(
            w.out_w[value_dim * n_embd - 1],
            ((value_dim * n_embd - 1) % 7) as f32
        );

        // Geometry violation is rejected (qkv_gate raw far too small).
        let err = GdnLayerWeights::from_raw(
            n_embd,
            &dims,
            (&[0u8; 4], F32),
            (&q8_pattern(n_embd * 2 * dims.n_v_heads), Q8_0),
            (&f32_bytes(&conv_vals), F32),
            (&f32_bytes(&a_vals), F32),
            (&f32_bytes(&dt_vals), F32),
            (&f32_bytes(&norm_vals), F32),
            (&q8_pattern(value_dim * n_embd), Q8_0),
        );
        assert!(err.is_err());
    }
}
