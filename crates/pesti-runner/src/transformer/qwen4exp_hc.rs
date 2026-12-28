//! Hyper-connections (hc) — trunk init, per-sublayer mix, scatter combine for
//! Qwen4-exp (stage 4e-i). Extracted from llama.cpp master `qwen4exp.cpp`:
//!
//! - **hc_init** (:570-575): the wide residual starts as `hc` identical copies
//!   of the token embedding, in the activation type.
//! - **build_hc_mix** (:423-497), two modules per layer (attn + ffn) plus the
//!   head:
//!   1. `xn = RMSNorm(trunk) ⊙ gamma` — grouped over one stream (`n_embd`),
//!      gamma `[n_embd, hc]` (file: flat `(8192,)` F32; the converter folded
//!      each gamma to `1 + w`). Same op as PLE's grouped norm → shared.
//!   2. Merged projection `lo_inject = (w_down_inject · xn) / hc` — one matmul
//!      for both: `[hc_dim → hc_lr + hc]` = `(8192, 260)` Q8_0; scaled by
//!      `1/hc` *before* the split into `lo[256] | inject[4]` (:455-461).
//!   3. `lo = silu(lo)`; `gate = w_up · lo` — `[hc_lr → hc_dim]` Q8_0.
//!   4. `gated = xn ⊙ sigmoid(gate)`; **mixed = mean over the streams** —
//!      master's non-fused path is a sequential add chain
//!      `((s0+s1)+s2)+s3` then `·(1/hc)` (:487-495); mirrored exactly.
//! - **build_hc_combine** (:499-537): `w = 2·sigmoid(inject)` per stream —
//!   "2*sigmoid centres the scatter weights on 1, so a zero injection is a
//!   plain residual add"; identity comb: every stream receives the same block
//!   output scaled by its own weight.
//! - **Final mixer** (:650-663): `build_hc_mix` with `nullptr` inject tensors —
//!   the head passes `(hc_head_norm, hc_head_down, hc_head_up)`, taking the
//!   down-only branch with `inject = None`; there is no separate output norm.
//!   Logits: `output.weight [2048×248320] Q6_K` — **untied** lm_head (the
//!   `token_embd.weight [2048×248320] IQ4_NL` embedding is a separate tensor;
//!   row-lazy gather reuses the PLE table path at 1152 B/row).
//! - **build_cvec** (:640) is the Hadamard/cvec correction hook
//!   (llama-graph.cpp:1841); this file declares zero cvec/hadamard tensors →
//!   identity, skipped in native assembly.
//!
//! # Numerical conventions (cited)
//!
//! - silu = `x / (1 + exp(−x))` — ggml's exact form; the scalar tail and every
//!   SIMD path of `ggml_vec_silu_f32` agree (ggml-cpu/vec.h:1097-1099,
//!   vec.cpp:495+). Note `qwen35_gdn::silu` uses `x·sigmoid(x)` (~1 ulp apart);
//!   alignment deferred to the 4e-iii trace comparison.
//! - Stream-mean accumulation order mirrors master's sequential add chain.
//! - The separate `w_down`/`w_inject` branch (:463, :490-493) is unreachable
//!   for this file (every layer ships the merged `down_inject`; the head ships
//!   neither) — only the merged and down-only paths are implemented.

use crate::error::{Result, RunnerError};
use crate::transformer::qwen4exp_moe::gemv_colmajor;
use crate::transformer::qwen4exp_ple::grouped_rmsnorm;
use crate::transformer::qwen35_gdn::sigmoid;

/// ggml-exact silu (ggml-cpu/vec.h:1097-1099).
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// hc_init (:570-575): the trunk starts as `hc` identical copies of the
/// embedding, stream-major (`res[c·n_embd + d] = emb[d]`).
pub fn hc_init(emb: &[f32], hc: usize) -> Vec<f32> {
    let mut res = Vec::with_capacity(emb.len() * hc);
    for _ in 0..hc {
        res.extend_from_slice(emb);
    }
    res
}

/// Weights for one hc mixer (a layer's attn or ffn module, or the head).
/// All projections in ggml colmajor layout (`w[o·in_dim + i]`), consumed by
/// [`gemv_colmajor`].
#[derive(Debug, Clone)]
pub struct HcMixWeights {
    /// `[hc_dim]` F32 gamma, stream-major; converter folded to `1 + w`.
    pub gamma: Vec<f32>,
    /// Merged `[hc_dim → hc_lr + hc]`; layers ship this (Some), the head None.
    pub down_inject: Option<Vec<f32>>,
    /// Separate down `[hc_dim → hc_lr]`; head-only (when `down_inject` is None).
    pub down: Option<Vec<f32>>,
    /// `[hc_lr → hc_dim]`.
    pub up: Vec<f32>,
}

/// [`hc_mix`] output: the single-stream sublayer input plus per-stream scatter
/// weights (`None` on the head path — the head never combines).
#[derive(Debug, Clone)]
pub struct HcMixOut {
    /// `[n_embd]`.
    pub mixed: Vec<f32>,
    /// `[hc]`; None for the head mixer.
    pub inject: Option<Vec<f32>>,
}

/// build_hc_mix (:423-497), single decode token (T=1).
pub fn hc_mix(x: &[f32], w: &HcMixWeights, n_embd: usize, eps: f32) -> Result<HcMixOut> {
    if n_embd == 0 || x.is_empty() || x.len() % n_embd != 0 {
        return Err(RunnerError::ModelLoad(format!(
            "hc_mix: trunk length {} not a multiple of n_embd {n_embd}",
            x.len()
        )));
    }
    let hc_dim = x.len();
    let hc = hc_dim / n_embd;
    if w.gamma.len() != hc_dim {
        return Err(RunnerError::ModelLoad(format!(
            "hc_mix: gamma length {} != hc_dim {hc_dim}",
            w.gamma.len()
        )));
    }

    // 1. Grouped RMSNorm ⊙ gamma (master: rms_norm then mul, :441-443).
    let mut xn = x.to_vec();
    grouped_rmsnorm(&mut xn, &w.gamma, n_embd, hc, eps);

    // 2. lo (+ inject): merged projection scaled by 1/hc before the split.
    let inv_hc = 1.0 / hc as f32;
    let (lo, inject) = match (&w.down_inject, &w.down) {
        (Some(di), _) => {
            if di.len() % hc_dim != 0 {
                return Err(RunnerError::ModelLoad(
                    "hc_mix: down_inject length not a multiple of hc_dim".into(),
                ));
            }
            let out_dim = di.len() / hc_dim;
            if out_dim <= hc {
                return Err(RunnerError::ModelLoad(format!(
                    "hc_mix: down_inject out_dim {out_dim} <= hc {hc}, no lo rows"
                )));
            }
            let scaled: Vec<f32> = gemv_colmajor(di, &xn, hc_dim, out_dim)
                .into_iter()
                .map(|v| v * inv_hc)
                .collect();
            let n_lo = out_dim - hc;
            (scaled[..n_lo].to_vec(), Some(scaled[n_lo..].to_vec()))
        }
        (None, Some(d)) => {
            if d.len() % hc_dim != 0 {
                return Err(RunnerError::ModelLoad(
                    "hc_mix: down length not a multiple of hc_dim".into(),
                ));
            }
            let out_dim = d.len() / hc_dim;
            let lo: Vec<f32> = gemv_colmajor(d, &xn, hc_dim, out_dim)
                .into_iter()
                .map(|v| v * inv_hc)
                .collect();
            // head path (:656-658): no inject tensors → inject stays None.
            (lo, None)
        }
        (None, None) => {
            return Err(RunnerError::ModelLoad(
                "hc_mix: need down_inject or down weights".into(),
            ));
        }
    };

    // 3. silu(lo), then the up projection → gate [hc_dim].
    let hc_lr = lo.len();
    if w.up.len() != hc_lr * hc_dim {
        return Err(RunnerError::ModelLoad(format!(
            "hc_mix: up length {} != hc_lr·hc_dim {}",
            w.up.len(),
            hc_lr * hc_dim
        )));
    }
    let lo_silu: Vec<f32> = lo.iter().map(|&v| silu(v)).collect();
    let gate = gemv_colmajor(&w.up, &lo_silu, hc_lr, hc_dim);

    // 4. Gated streams collapsed by their mean — master's sequential add chain
    //    (s0 + s1 + ... ) then ·(1/hc), :487-495. Per-d accumulation order is
    //    c-ascending, identical to the ggml view/add sequence.
    let mut mixed = vec![0.0f32; n_embd];
    for c in 0..hc {
        for d in 0..n_embd {
            let gated = xn[c * n_embd + d] * sigmoid(gate[c * n_embd + d]);
            mixed[d] += gated;
        }
    }
    for v in &mut mixed {
        *v *= inv_hc;
    }

    Ok(HcMixOut { mixed, inject })
}

/// build_hc_combine (:499-537), single decode token: `w[c] = 2·sigmoid(inject[c])`,
/// `res[c·n_embd + d] += block[d] · w[c]` (mul then add, master's order).
pub fn hc_combine(
    residual: &[f32],
    block_out: &[f32],
    inject: &[f32],
    n_embd: usize,
) -> Result<Vec<f32>> {
    if n_embd == 0 || residual.is_empty() || residual.len() % n_embd != 0 {
        return Err(RunnerError::ModelLoad(
            "hc_combine: residual length not a multiple of n_embd".into(),
        ));
    }
    let hc_dim = residual.len();
    let hc = hc_dim / n_embd;
    if block_out.len() != n_embd {
        return Err(RunnerError::ModelLoad(format!(
            "hc_combine: block_out length {} != n_embd {n_embd}",
            block_out.len()
        )));
    }
    if inject.len() != hc {
        return Err(RunnerError::ModelLoad(format!(
            "hc_combine: inject length {} != hc {hc}",
            inject.len()
        )));
    }

    let mut out = residual.to_vec();
    for c in 0..hc {
        // sigmoid then ·2 — master's op order (:510-511). Zero injection →
        // w = 1 exactly → plain residual add.
        let w = 2.0 * sigmoid(inject[c]);
        for d in 0..n_embd {
            out[c * n_embd + d] += block_out[d] * w;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((*seed >> 8) as f32) / 8388608.0 - 1.0
    }

    /// Independent reference for hc_mix (naive GEMV, own grouped norm, explicit
    /// stream sum). Primitives use the ggml-exact forms verified against master
    /// source: silu = x/(1+e^−x), sigmoid = 1/(1+e^−x).
    #[allow(clippy::too_many_arguments)]
    fn ref_hc_mix(
        x: &[f32],
        gamma: &[f32],
        down_inject: Option<&[f32]>,
        down: Option<&[f32]>,
        up: &[f32],
        n_embd: usize,
        eps: f32,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let hc_dim = x.len();
        let hc = hc_dim / n_embd;

        // grouped rmsnorm: per-stream scale then ·gamma
        let mut xn = x.to_vec();
        for c in 0..hc {
            let mean_sq: f32 = xn[c * n_embd..(c + 1) * n_embd]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                / n_embd as f32;
            let scale = 1.0 / (mean_sq + eps).sqrt();
            for i in 0..n_embd {
                xn[c * n_embd + i] = xn[c * n_embd + i] * scale * gamma[c * n_embd + i];
            }
        }

        // naive colmajor GEMV: out[o] = Σ_i w[o·in + i]·x[i]
        let gemv = |wgt: &[f32], inp: &[f32], in_dim: usize, out_dim: usize| -> Vec<f32> {
            (0..out_dim)
                .map(|o| {
                    let mut acc = 0.0f32;
                    for i in 0..in_dim {
                        acc += wgt[o * in_dim + i] * inp[i];
                    }
                    acc
                })
                .collect()
        };

        let inv_hc = 1.0 / hc as f32;
        let (lo, inject) = match (down_inject, down) {
            (Some(di), _) => {
                let out_dim = di.len() / hc_dim;
                let scaled: Vec<f32> = gemv(di, &xn, hc_dim, out_dim)
                    .into_iter()
                    .map(|v| v * inv_hc)
                    .collect();
                let n_lo = out_dim - hc;
                (scaled[..n_lo].to_vec(), Some(scaled[n_lo..].to_vec()))
            }
            (None, Some(d)) => {
                let out_dim = d.len() / hc_dim;
                (
                    gemv(d, &xn, hc_dim, out_dim)
                        .into_iter()
                        .map(|v| v * inv_hc)
                        .collect(),
                    None,
                )
            }
            (None, None) => panic!("no weights"),
        };

        let hc_lr = lo.len();
        let gate = gemv(
            up,
            &lo.iter()
                .map(|&v| v / (1.0 + (-v).exp()))
                .collect::<Vec<f32>>(),
            hc_lr,
            hc_dim,
        );

        // explicit stream sum: ((s0+s1)+s2)+... then ·(1/hc). Master's gated
        // form is mul(xn, sigmoid(gate)) — reciprocal-form sigmoid times xn,
        // NOT division (x·(1/y) ≠ x/y for arbitrary x; the ·2 in hc_combine
        // is exact because 2 is a power of two).
        let mut mixed = vec![0.0f32; n_embd];
        for c in 0..hc {
            for d in 0..n_embd {
                let sig = 1.0 / (1.0 + (-gate[c * n_embd + d]).exp());
                mixed[d] += xn[c * n_embd + d] * sig;
            }
        }
        for v in &mut mixed {
            *v *= inv_hc;
        }
        (mixed, inject)
    }

    #[test]
    fn hc_mix_merged_bit_exact() {
        // n_embd=4, hc=2 → hc_dim=8; hc_lr=6 → merged out_dim = 6+2 = 8.
        let (n_embd, hc, hc_lr) = (4usize, 2usize, 6usize);
        let hc_dim = n_embd * hc;
        let mut seed = 0xC0FFEEu32;
        let x: Vec<f32> = (0..hc_dim).map(|_| lcg(&mut seed)).collect();
        let gamma: Vec<f32> = (0..hc_dim).map(|_| lcg(&mut seed)).collect();
        let down_inject: Vec<f32> = (0..hc_dim * (hc_lr + hc)).map(|_| lcg(&mut seed)).collect();
        let up: Vec<f32> = (0..hc_lr * hc_dim).map(|_| lcg(&mut seed)).collect();

        let w = HcMixWeights {
            gamma: gamma.clone(),
            down_inject: Some(down_inject.clone()),
            down: None,
            up: up.clone(),
        };
        let got = hc_mix(&x, &w, n_embd, 1e-6).unwrap();
        let (want_mixed, want_inject) =
            ref_hc_mix(&x, &gamma, Some(&down_inject), None, &up, n_embd, 1e-6);

        assert_eq!(
            got.mixed.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
            want_mixed.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
        );
        let wi = want_inject.expect("merged path yields inject");
        assert_eq!(wi.len(), hc);
        assert_eq!(
            got.inject
                .as_ref()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<u32>>(),
            wi.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
        );
    }

    #[test]
    fn hc_mix_head_path_bit_exact() {
        // Head mixer: down-only, no inject tensors → inject = None (:656-658).
        let (n_embd, hc, hc_lr) = (4usize, 2usize, 6usize);
        let hc_dim = n_embd * hc;
        let mut seed = 0xF00Du32;
        let x: Vec<f32> = (0..hc_dim).map(|_| lcg(&mut seed)).collect();
        let gamma: Vec<f32> = (0..hc_dim).map(|_| lcg(&mut seed)).collect();
        let down: Vec<f32> = (0..hc_dim * hc_lr).map(|_| lcg(&mut seed)).collect();
        let up: Vec<f32> = (0..hc_lr * hc_dim).map(|_| lcg(&mut seed)).collect();

        let w = HcMixWeights {
            gamma: gamma.clone(),
            down_inject: None,
            down: Some(down.clone()),
            up: up.clone(),
        };
        let got = hc_mix(&x, &w, n_embd, 1e-5).unwrap();
        assert!(got.inject.is_none());
        let (want_mixed, want_inject) =
            ref_hc_mix(&x, &gamma, None, Some(&down), &up, n_embd, 1e-5);
        assert!(want_inject.is_none());
        assert_eq!(
            got.mixed.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
            want_mixed.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
        );
    }

    #[test]
    fn hc_mix_validation_errors() {
        let gamma = vec![1.0f32; 8];
        let up_ok = vec![0.5f32; 6 * 8];
        // neither down_inject nor down
        let w = HcMixWeights {
            gamma: gamma.clone(),
            down_inject: None,
            down: None,
            up: up_ok.clone(),
        };
        assert!(hc_mix(&[0.0; 8], &w, 4, 1e-6).is_err());
        // up length mismatch (hc_lr=6 needs 48)
        let di = vec![0.25f32; 8 * 8];
        let w2 = HcMixWeights {
            gamma,
            down_inject: Some(di),
            down: None,
            up: vec![0.5; 7],
        };
        assert!(hc_mix(&[0.0; 8], &w2, 4, 1e-6).is_err());
        // gamma length mismatch
        let w3 = HcMixWeights {
            gamma: vec![1.0; 7],
            down_inject: Some(vec![0.25; 64]),
            down: None,
            up: up_ok,
        };
        assert!(hc_mix(&[0.0; 8], &w3, 4, 1e-6).is_err());
    }

    #[test]
    fn hc_init_copies() {
        let emb = vec![1.0f32, -2.5, 0.75, 2.0];
        let res = hc_init(&emb, 3);
        assert_eq!(res.len(), 12);
        for c in 0..3 {
            assert_eq!(&res[c * 4..(c + 1) * 4], &emb[..]);
        }
    }

    #[test]
    fn hc_combine_zero_inject_is_residual() {
        // w = 2·sigmoid(0) = 1 exactly → plain residual add, bit-exact.
        let n_embd = 4;
        let residual = vec![1.5f32, -0.5, 2.25, 0.125, 0.75, -1.5, 3.0, -0.25];
        let block = vec![0.5f32, -1.25, 0.75, 2.0];
        let inject = vec![0.0f32; 2];
        let out = hc_combine(&residual, &block, &inject, n_embd).unwrap();
        for c in 0..2 {
            for d in 0..n_embd {
                assert_eq!(
                    out[c * n_embd + d].to_bits(),
                    (residual[c * n_embd + d] + block[d]).to_bits()
                );
            }
        }
    }

    #[test]
    fn hc_combine_bit_exact_and_errors() {
        let (n_embd, hc) = (4usize, 2usize);
        let mut seed = 0xBEEFu32;
        let residual: Vec<f32> = (0..n_embd * hc).map(|_| lcg(&mut seed)).collect();
        let block: Vec<f32> = (0..n_embd).map(|_| lcg(&mut seed)).collect();
        let inject: Vec<f32> = (0..hc).map(|_| lcg(&mut seed)).collect();

        let out = hc_combine(&residual, &block, &inject, n_embd).unwrap();
        for c in 0..hc {
            let w = 2.0 / (1.0 + (-inject[c]).exp());
            for d in 0..n_embd {
                assert_eq!(
                    out[c * n_embd + d].to_bits(),
                    (residual[c * n_embd + d] + block[d] * w).to_bits()
                );
            }
        }

        assert!(hc_combine(&residual, &block[..3], &inject, n_embd).is_err());
        assert!(hc_combine(&residual, &block, &inject[..1], n_embd).is_err());
        assert!(hc_combine(&residual[..7], &block, &inject, n_embd).is_err());
    }
}
