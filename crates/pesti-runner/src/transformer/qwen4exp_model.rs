//! Qwen4-exp native model orchestration (stage 4e-ii).
//!
//! Composes stages 2–4e-i into a full decode step, mirroring master
//! `qwen4exp.cpp` graph (:560-663):
//!
//! ```text
//! emb = token_embd[token]                     (IQ4_NL row-lazy gather)
//! trunk = hc_init(emb)                        (:570-575 — FRESH per token:
//!                                             the hc residual is a per-token
//!                                             wide stream, not recurrent;
//!                                             cross-token memory lives in the
//!                                             GDN states / QSA caches / PLE ring)
//! for il in 0..n_layer:                       (:577-640)
//!     [PLE if is_ple(il)]                     (:587-589 — before attn hc_mix;
//!                                              emb computed ONCE per step,
//!                                              shared by all PLE layers)
//!     attn_mix = hc_mix(trunk, hc_attn)       (:592)
//!     block_out = GDN | QSA attention         (:607-611)
//!     trunk = hc_combine(trunk, block_out)    (:624)
//!     ffn_mix = hc_mix(trunk, hc_ffn)         (:626)
//!     ffn_out = MoE FFN                       (build_layer_ffn)
//!     trunk = hc_combine(trunk, ffn_out)      (:638)
//! head_mix = hc_mix(trunk, output_hc_*)       (:650-663 — down-only, no inject;
//!                                              there is no separate final norm)
//! logits = output.weight · head_mix.mixed     (:663 — untied Q6_K lm_head)
//! ```
//!
//! `build_cvec` (:640) is the Hadamard/cvec hook and this file declares zero
//! cvec/hadamard tensors → identity, skipped (§10.3). The MTP block (blk.40)
//! reads `trunk_final` (the hc-wide residual before the final mixer, :645-647)
//! — deferred per §9.6.
//!
//! # Weight tiers (§8)
//!
//! - Tier D (dequantized f32, colmajor): hc mixers, GDN/QSA projections,
//!   shared expert, lm_head (`output.weight` Q6_K → [`dequant_by_dtype`]).
//! - Tier T (raw bytes, gathered/dequantized per step): PLE table + token
//!   embedding (IQ4_NL row gathers), routed MoE experts (per-selected-expert
//!   slab dequant inside [`moe_ffn_forward`]).

use std::borrow::Cow;

use crate::error::{Result, RunnerError};
use crate::transformer::qwen4exp_attn::{
    QsaLayerWeights, QsaState, Qwen4ExpAttnDims, qwen4exp_attn_decode_step,
};
use crate::transformer::qwen4exp_gdn::{GdnLayerWeights, gdn_layer_forward};
use crate::transformer::qwen4exp_hc::{HcMixWeights, hc_combine, hc_init, hc_mix};
use crate::transformer::qwen4exp_moe::{
    DequantizedSharedExpert, ExpertSlabCache, MoeFfnWeights, gemv_colmajor, gemv_colmajor_par,
    moe_ffn_forward,
};
use crate::transformer::qwen4exp_native::Qwen4ExpConfig;
use crate::transformer::qwen4exp_ple::{
    PleConfig, PleHasher, PleLayerWeights, PleState, gather_ple_rows, ple_forward,
};
use crate::transformer::qwen35_gdn::{Qwen35GdnDims, Qwen35GdnState};

// ---------------------------------------------------------------------------
// Phase timing (stage 6b tooling — spec §16.3 item 1)
// ---------------------------------------------------------------------------

/// Decode-phase attribution accumulators, gated by `PESTI_Q4_PHASE_TIMING=1`.
///
/// Wall-nanoseconds per phase, cumulative across all decode steps in the
/// process. Disabled overhead: one relaxed atomic load per phase site. Trace
/// collection is deliberately NOT timed (production serves without traces);
/// unattributed wall time beyond `report()` sums includes it.
pub mod phase_timing {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;

    pub const EMB: usize = 0;
    pub const PLE_GATHER: usize = 1;
    pub const HC_INIT: usize = 2;
    pub const PLE_FWD: usize = 3;
    pub const HC_MIX_ATTN: usize = 4;
    pub const GDN: usize = 5;
    pub const QSA: usize = 6;
    pub const HC_COMB_ATTN: usize = 7;
    pub const HC_MIX_FFN: usize = 8;
    pub const MOE: usize = 9;
    pub const HC_COMB_FFN: usize = 10;
    pub const HEAD_MIX: usize = 11;
    pub const OUT_GEMV: usize = 12;
    // GDN sub-phases (stage 6b-ii): fire inside gdn_layer_forward.
    pub const GDN_QKVZ: usize = 13;
    pub const GDN_BA: usize = 14;
    pub const GDN_DECODE: usize = 15;
    pub const GDN_OUT: usize = 16;

    const NAMES: [&str; 17] = [
        "emb",
        "ple_gather",
        "hc_init",
        "ple_fwd",
        "hc_mix_attn",
        "gdn",
        "qsa",
        "hc_comb_attn",
        "hc_mix_ffn",
        "moe",
        "hc_comb_ffn",
        "head_mix",
        "out_gemv",
        "gdn_qkvz",
        "gdn_ba",
        "gdn_decode",
        "gdn_out",
    ];

    static ON: AtomicBool = AtomicBool::new(false);
    static INIT: OnceLock<()> = OnceLock::new();
    static NS: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];

    #[inline]
    fn enabled() -> bool {
        INIT.get_or_init(|| {
            ON.store(
                std::env::var_os("PESTI_Q4_PHASE_TIMING").is_some(),
                Ordering::Relaxed,
            );
        });
        ON.load(Ordering::Relaxed)
    }

    /// Scope timer: accumulates into slot `idx` when dropped (no-op when
    /// disabled). Bind as `let _t = tick(SLOT);` inside the phase's block.
    #[inline]
    pub fn tick(idx: usize) -> Option<Tick> {
        enabled().then(|| Tick {
            idx,
            t: Instant::now(),
        })
    }

    pub struct Tick {
        idx: usize,
        t: Instant,
    }

    impl Drop for Tick {
        fn drop(&mut self) {
            NS[self.idx].fetch_add(self.t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    /// Cumulative seconds per phase, in `NAMES` order.
    pub fn report() -> Vec<(&'static str, f64)> {
        NAMES
            .iter()
            .zip(NS.iter())
            .map(|(n, a)| (*n, a.load(Ordering::Relaxed) as f64 / 1e9))
            .collect()
    }

    /// Zero all accumulators (between runs in one process).
    pub fn reset() {
        for a in NS.iter() {
            a.store(0, Ordering::Relaxed);
        }
    }
}

/// IQ4_NL row geometry: 32 elements per 18-byte block.
const IQ4_NL_BLOCK_ELEMS: usize = 32;
const IQ4_NL_BLOCK_BYTES: usize = 18;

// ---------------------------------------------------------------------------
// Dims construction (shared by tests and the real GGUF wiring)
// ---------------------------------------------------------------------------

/// GDN dims from config (§9.3): `n_qk_heads = ssm.group_count`,
/// `n_v_heads = ssm.time_step_rank`, `head_dim = ssm.state_size`.
pub fn gdn_dims_from_cfg(cfg: &Qwen4ExpConfig) -> Qwen35GdnDims {
    Qwen35GdnDims {
        n_qk_heads: cfg.ssm_group_count,
        n_v_heads: cfg.ssm_time_step_rank,
        head_dim: cfg.ssm_state_size,
        kernel: cfg.ssm_conv_kernel,
        eps: cfg.eps,
    }
}

/// QSA dims for layer `il` (§9.4); `kpool = compress_ratios[il]` is the
/// indexer's pool block size and varies per attention layer in general.
pub fn qsa_dims_from_cfg(cfg: &Qwen4ExpConfig, il: usize) -> Qwen4ExpAttnDims {
    Qwen4ExpAttnDims {
        n_heads: cfg.n_head,
        n_kv_heads: cfg.n_kv_head,
        head_dim: cfg.head_dim,
        n_rot: cfg.rope_dim,
        rope_base: cfg.rope_base,
        eps: cfg.eps,
        idx_dim: cfg.indexer_key_length,
        n_idx_heads: cfg.indexer_n_head,
        indexer_top_k: cfg.indexer_top_k,
        kpool: cfg.compress_ratios.get(il).copied().unwrap_or(0) as usize,
    }
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// One main-stack layer. Role flags derive from the config lists; weights are
/// tier-D f32 except the raw MoE expert slabs (tier T — borrowed, e.g. mmap-
/// backed by the GGUF loader) and optional PLE table.
pub struct Qwen4ExpLayer<'a> {
    pub il: usize,
    /// `recurrent_layers[il] == 1` → GDN sublayer; else full attention + QSA.
    pub is_recr: bool,
    /// `ple_layers.contains(il)` → PLE injection before the attn hc_mix.
    pub is_ple: bool,
    pub hc_attn: HcMixWeights,
    pub hc_ffn: HcMixWeights,
    /// GDN projections (Some iff `is_recr`).
    pub gdn: Option<GdnLayerWeights>,
    /// QSA attention + indexer projections (Some iff `!is_recr`).
    pub qsa: Option<QsaLayerWeights>,
    /// PLE projections (Some iff `is_ple`).
    pub ple: Option<PleLayerWeights>,
    // --- MoE FFN (raw slices; `MoeFfnWeights` borrowed per step) ---
    /// Router `[n_embd × n_expert]` F32 colmajor.
    pub moe_router: Vec<f32>,
    /// Routed gate experts, raw `[n_embd, n_ff_exp, n_expert]`.
    pub gate_exps: Cow<'a, [u8]>,
    pub gate_dtype: u32,
    /// Routed up experts, raw, same layout.
    pub up_exps: Cow<'a, [u8]>,
    pub up_dtype: u32,
    /// Routed down experts, raw `[n_ff_exp, n_embd, n_expert]`.
    pub down_exps: Cow<'a, [u8]>,
    pub down_dtype: u32,
    /// Shared-expert gate vector `[n_embd]` F32.
    pub gate_inp_shexp: Vec<f32>,
    /// Dequantized-once shared expert (tier D).
    pub shared: DequantizedSharedExpert,
}

/// Full native model: config + per-layer weights + head + tier-T tables.
/// Tier-T raw tensors are borrowed (GGUF loader mmaps the split parts and
/// hands out `'static` slices); owned `Cow::Owned` keeps synthetic tests
/// self-contained.
pub struct Qwen4ExpModel<'a> {
    pub cfg: Qwen4ExpConfig,
    /// Main-stack layers only (MTP/nextn deferred, §9.6).
    pub layers: Vec<Qwen4ExpLayer<'a>>,
    /// Final mixer = output norm (`output_hc_{norm,down,up}`); down-only path,
    /// `down_inject = None` (:650-663).
    pub head: HcMixWeights,
    /// Shared GDN dims (all recurrent layers use the same ssm geometry).
    pub gdn_dims: Qwen35GdnDims,
    /// Tier T: `token_embd.weight` IQ4_NL `[n_embd × vocab]` row-lazy.
    pub token_embd_raw: Option<Cow<'a, [u8]>>,
    /// Tier T: `per_layer_token_embd.weight` IQ4_NL PLE table.
    pub ple_table_raw: Option<Cow<'a, [u8]>>,
    /// PLE config (Some iff any layer `is_ple`).
    pub ple_cfg: Option<PleConfig>,
    /// Tier D lm_head (`output.weight` Q6_K dequantized, colmajor f32).
    /// None → [`DecodeOut::logits`] is None (traces still work).
    pub output_w: Option<Vec<f32>>,
    /// Budgeted LRU cache of dequantized expert slabs (stage 6b-iii);
    /// `Some` iff `PESTI_Q4_EXPERT_CACHE_MB` was set at load.
    pub expert_cache: Option<ExpertSlabCache>,
}

impl Qwen4ExpModel<'_> {
    /// Consistency checks over roles, dims and tier-T geometry. The real GGUF
    /// wiring calls this once at load; tests call it explicitly.
    pub fn validate(&self) -> Result<()> {
        let cfg = &self.cfg;
        if self.layers.len() != cfg.n_layer {
            return Err(RunnerError::ModelLoad(format!(
                "qwen4exp: {} layers, config says {}",
                self.layers.len(),
                cfg.n_layer
            )));
        }
        let any_ple = self.layers.iter().any(|l| l.is_ple);
        if any_ple != self.ple_cfg.is_some() {
            return Err(RunnerError::ModelLoad(
                "qwen4exp: ple_cfg presence disagrees with layer roles".into(),
            ));
        }
        for (il, l) in self.layers.iter().enumerate() {
            if l.il != il {
                return Err(RunnerError::ModelLoad(format!(
                    "qwen4exp: layer order broken at {il}"
                )));
            }
            match (l.is_recr, &l.gdn, &l.qsa) {
                (true, Some(_), None) | (false, None, Some(_)) => {}
                _ => {
                    return Err(RunnerError::ModelLoad(format!(
                        "qwen4exp: layer {il} role/weight mismatch (recr={}, gdn={}, qsa={})",
                        l.is_recr,
                        l.gdn.is_some(),
                        l.qsa.is_some()
                    )));
                }
            }
            if !l.is_recr && cfg.compress_ratios.get(il).copied().unwrap_or(0) == 0 {
                return Err(RunnerError::ModelLoad(format!(
                    "qwen4exp: attention layer {il} has compress_ratio 0 (no QSA kpool)"
                )));
            }
            // PLE layers must be GDN layers (master :200-202 throws otherwise).
            if l.is_ple && (!l.is_recr || l.ple.is_none() || self.ple_table_raw.is_none()) {
                return Err(RunnerError::ModelLoad(format!(
                    "qwen4exp: PLE layer {il} requires a GDN sublayer, ple weights and table"
                )));
            }
        }
        if let Some(w) = &self.output_w {
            if w.len() != cfg.n_embd * cfg.vocab_size {
                return Err(RunnerError::ModelLoad(
                    "qwen4exp: output.weight length != n_embd·vocab".into(),
                ));
            }
        }
        if let Some(raw) = &self.token_embd_raw {
            if cfg.n_embd % IQ4_NL_BLOCK_ELEMS != 0 {
                return Err(RunnerError::ModelLoad(
                    "qwen4exp: token embedding row not block-aligned".into(),
                ));
            }
            let row_bytes = cfg.n_embd / IQ4_NL_BLOCK_ELEMS * IQ4_NL_BLOCK_BYTES;
            if raw.len() < cfg.vocab_size * row_bytes {
                return Err(RunnerError::ModelLoad(
                    "qwen4exp: token_embd table too small for vocab".into(),
                ));
            }
        }
        if let Some(raw) = &self.ple_table_raw {
            if cfg.embed_dim_per_layer_input % IQ4_NL_BLOCK_ELEMS != 0 {
                return Err(RunnerError::ModelLoad(
                    "qwen4exp: PLE row width not block-aligned".into(),
                ));
            }
            let _ = raw; // row bounds are checked per-gather by gather_ple_rows.
        }
        Ok(())
    }

    /// Token embedding via the row-lazy IQ4_NL gather (same path as the PLE
    /// table: 1152 B/row at n_embd=2048, dequantized on demand).
    pub fn embed_token(&self, token: i64) -> Result<Vec<f32>> {
        let raw = self.token_embd_raw.as_ref().ok_or_else(|| {
            RunnerError::ModelLoad("qwen4exp: token_embd table not loaded".into())
        })?;
        if token < 0 || token as usize >= self.cfg.vocab_size {
            return Err(RunnerError::ModelLoad(format!(
                "qwen4exp: token {token} out of vocab range 0..{}",
                self.cfg.vocab_size
            )));
        }
        gather_ple_rows(raw, &[token as i32], self.cfg.n_embd)
    }

    /// One decode step from a token id (embedding gathered internally).
    pub fn decode_step(
        &self,
        state: &mut Qwen4ExpState,
        token: i64,
        traces: Option<&mut Vec<LayerTrace>>,
    ) -> Result<DecodeOut> {
        let emb = {
            let _t = phase_timing::tick(phase_timing::EMB);
            self.embed_token(token)?
        };
        self.decode_step_emb(state, token, &emb, traces)
    }

    /// One decode step from a caller-provided embedding (test seam: bypasses
    /// the IQ4_NL token table; production path is [`Self::decode_step`]).
    pub fn decode_step_emb(
        &self,
        state: &mut Qwen4ExpState,
        token: i64,
        emb: &[f32],
        mut traces: Option<&mut Vec<LayerTrace>>,
    ) -> Result<DecodeOut> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let hc = cfg.hc_count;
        let eps = cfg.eps;

        if emb.len() != n_embd {
            return Err(RunnerError::ModelLoad(format!(
                "qwen4exp: emb length {} != n_embd {n_embd}",
                emb.len()
            )));
        }
        if token < 0 || token as usize >= cfg.vocab_size {
            return Err(RunnerError::ModelLoad(format!(
                "qwen4exp: token {token} out of vocab range 0..{}",
                cfg.vocab_size
            )));
        }

        // PLE embedding computed ONCE per step (master builds `ple_emb` before
        // the layer loop, :587) — the hasher window must advance exactly once
        // per token even if several layers used PLE.
        let ple_emb = {
            let _t = phase_timing::tick(phase_timing::PLE_GATHER);
            if self.layers.iter().any(|l| l.is_ple) {
                let table = self.ple_table_raw.as_ref().ok_or_else(|| {
                    RunnerError::ModelLoad("qwen4exp: PLE layer without table".into())
                })?;
                let hasher = state
                    .ple_hasher
                    .as_mut()
                    .ok_or_else(|| RunnerError::ModelLoad("qwen4exp: PLE hasher missing".into()))?;
                let rows = hasher.rows_for_token(token);
                Some(gather_ple_rows(
                    table,
                    &rows,
                    cfg.embed_dim_per_layer_input,
                )?)
            } else {
                None
            }
        };

        // hc_init (:570-575): fresh per-token wide residual.
        let mut trunk = {
            let _t = phase_timing::tick(phase_timing::HC_INIT);
            hc_init(emb, hc)
        };

        for (il, layer) in self.layers.iter().enumerate() {
            if layer.is_ple {
                let ple_cfg = self.ple_cfg.as_ref().ok_or_else(|| {
                    RunnerError::ModelLoad("qwen4exp: PLE layer without config".into())
                })?;
                let pw = layer.ple.as_ref().ok_or_else(|| {
                    RunnerError::ModelLoad("qwen4exp: PLE weights missing".into())
                })?;
                let ps = state
                    .ple_state
                    .as_mut()
                    .ok_or_else(|| RunnerError::ModelLoad("qwen4exp: PLE state missing".into()))?;
                trunk = {
                    let _t = phase_timing::tick(phase_timing::PLE_FWD);
                    ple_forward(
                        ple_cfg,
                        pw,
                        ps,
                        ple_emb.as_ref().expect("checked above"),
                        &trunk,
                        eps,
                    )?
                };
            }

            let attn_mix = {
                let _t = phase_timing::tick(phase_timing::HC_MIX_ATTN);
                hc_mix(&trunk, &layer.hc_attn, n_embd, eps)?
            };
            let block_out = {
                let _t = phase_timing::tick(if layer.is_recr {
                    phase_timing::GDN
                } else {
                    phase_timing::QSA
                });
                if layer.is_recr {
                    let gw = layer.gdn.as_ref().ok_or_else(|| {
                        RunnerError::ModelLoad("qwen4exp: GDN weights missing".into())
                    })?;
                    let gs = state.gdn_states[il].as_mut().ok_or_else(|| {
                        RunnerError::ModelLoad("qwen4exp: GDN state missing".into())
                    })?;
                    gdn_layer_forward(gw, &self.gdn_dims, gs, &attn_mix.mixed)?
                } else {
                    let qw = layer.qsa.as_ref().ok_or_else(|| {
                        RunnerError::ModelLoad("qwen4exp: QSA weights missing".into())
                    })?;
                    let qs = state.qsa_states[il].as_mut().ok_or_else(|| {
                        RunnerError::ModelLoad("qwen4exp: QSA state missing".into())
                    })?;
                    qwen4exp_attn_decode_step(
                        &qsa_dims_from_cfg(cfg, il),
                        qw,
                        qs,
                        &attn_mix.mixed,
                        state.pos,
                    )?
                }
            };
            let inject = attn_mix.inject.as_ref().ok_or_else(|| {
                RunnerError::ModelLoad("qwen4exp: layer mixer yielded no inject".into())
            })?;
            trunk = {
                let _t = phase_timing::tick(phase_timing::HC_COMB_ATTN);
                hc_combine(&trunk, &block_out, inject, n_embd)?
            };

            let ffn_mix = {
                let _t = phase_timing::tick(phase_timing::HC_MIX_FFN);
                hc_mix(&trunk, &layer.hc_ffn, n_embd, eps)?
            };
            let mw = MoeFfnWeights {
                router: &layer.moe_router,
                gate_exps: &layer.gate_exps,
                gate_dtype: layer.gate_dtype,
                up_exps: &layer.up_exps,
                up_dtype: layer.up_dtype,
                down_exps: &layer.down_exps,
                down_dtype: layer.down_dtype,
                gate_inp_shexp: &layer.gate_inp_shexp,
                il,
                cache: self.expert_cache.as_ref(),
            };
            let ffn_out = {
                let _t = phase_timing::tick(phase_timing::MOE);
                moe_ffn_forward(&ffn_mix.mixed, &mw, &layer.shared, cfg)?
            };
            trunk = {
                let _t = phase_timing::tick(phase_timing::HC_COMB_FFN);
                hc_combine(
                    &trunk,
                    &ffn_out,
                    ffn_mix.inject.as_ref().expect("layer mixer"),
                    n_embd,
                )?
            };

            if let Some(t) = traces.as_deref_mut() {
                t.push(LayerTrace {
                    il,
                    attn_input: attn_mix.mixed.clone(),
                    ffn_input: ffn_mix.mixed.clone(),
                    trunk_after: trunk.clone(),
                });
            }
        }

        // Final mixer = output norm (:650-663): down-only, no inject.
        let head_mix = {
            let _t = phase_timing::tick(phase_timing::HEAD_MIX);
            hc_mix(&trunk, &self.head, n_embd, eps)?
        };
        let logits = {
            let _t = phase_timing::tick(phase_timing::OUT_GEMV);
            match &self.output_w {
                // gemv_colmajor_par is infallible (length-checked by construction);
                // row-parallel, bit-identical to the serial GEMV (stage 6b).
                Some(w) => Some(gemv_colmajor_par(
                    w,
                    &head_mix.mixed,
                    n_embd,
                    cfg.vocab_size,
                )),
                None => None,
            }
        };

        state.pos += 1;
        Ok(DecodeOut {
            mixed: head_mix.mixed,
            logits,
            trunk_final: trunk,
        })
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// Per-sequence recurrent state. The hc trunk is NOT here — it is rebuilt
/// from the embedding every step (:570-575); cross-token memory lives in the
/// GDN conv/ssm states, the QSA caches and the PLE ring/hasher.
pub struct Qwen4ExpState {
    /// Indexed by layer il; Some iff `is_recr(il)`.
    pub gdn_states: Vec<Option<Qwen35GdnState>>,
    /// Indexed by layer il; Some iff `!is_recr(il)`.
    pub qsa_states: Vec<Option<QsaState>>,
    pub ple_state: Option<PleState>,
    pub ple_hasher: Option<PleHasher>,
    /// Position id of the NEXT token to decode (QSA pos input).
    pub pos: usize,
}

impl Qwen4ExpState {
    /// Allocate zeroed per-role states for `model` (QSA caches sized to
    /// `cfg.context_length`).
    pub fn new(model: &Qwen4ExpModel) -> Result<Self> {
        let cfg = &model.cfg;
        let mut gdn_states = Vec::with_capacity(cfg.n_layer);
        let mut qsa_states = Vec::with_capacity(cfg.n_layer);
        for (il, layer) in model.layers.iter().enumerate() {
            if il != layer.il || il >= cfg.n_layer {
                return Err(RunnerError::ModelLoad(
                    "qwen4exp: state/model layer mismatch".into(),
                ));
            }
            gdn_states.push(if layer.is_recr {
                Some(Qwen35GdnState::new(&model.gdn_dims))
            } else {
                None
            });
            qsa_states.push(if layer.is_recr {
                None
            } else {
                Some(QsaState::new(
                    cfg.context_length,
                    &qsa_dims_from_cfg(cfg, il),
                ))
            });
        }
        let (ple_state, ple_hasher) = match &model.ple_cfg {
            Some(pc) => (
                Some(PleState::new(pc.hist_len())),
                Some(PleHasher::new(pc.clone())),
            ),
            None => (None, None),
        };
        Ok(Self {
            gdn_states,
            qsa_states,
            ple_state,
            ple_hasher,
            pos: 0,
        })
    }
}

// ---------------------------------------------------------------------------
// Outputs
// ---------------------------------------------------------------------------

/// Per-layer trace snapshot for the 4e-iii strata comparison (sublayer inputs
/// are the hc_mix outputs; `trunk_after` is post both combines).
#[derive(Debug, Clone)]
pub struct LayerTrace {
    pub il: usize,
    /// `hc_mix(attn).mixed` — GDN/QSA sublayer input `[n_embd]`.
    pub attn_input: Vec<f32>,
    /// `hc_mix(ffn).mixed` — MoE sublayer input `[n_embd]`.
    pub ffn_input: Vec<f32>,
    /// `res_hc` after the layer's two combines `[hc_dim]`.
    pub trunk_after: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DecodeOut {
    /// Head-mixer output `[n_embd]` — the lm_head input.
    pub mixed: Vec<f32>,
    /// Logits `[vocab]`; None until `output_w` is loaded (Q6_K wiring).
    pub logits: Option<Vec<f32>>,
    /// hc-wide residual before the final mixer `[hc_dim]` — the MTP tap point
    /// (`t_h_nextn`, :645-647).
    pub trunk_final: Vec<f32>,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_weight_loader::dequantize_q6_k_blocks;

    fn lcg(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((*seed >> 8) as f32) / 8388608.0 - 1.0
    }

    fn rand_vec(seed: &mut u32, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| lcg(seed) * scale).collect()
    }

    /// F32-dtype raw bytes (dtype 0 passthrough arm of `dequant_by_dtype`).
    fn f32_raw(vals: &[f32]) -> Vec<u8> {
        let mut v = Vec::with_capacity(vals.len() * 4);
        for x in vals {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }

    /// Clean IQ4_NL block: d = f16(1.0), nibbles deterministic → every value
    /// is a finite KVALUES_IQ4NL constant (no NaN flow through smoke tests).
    fn iq4_nl_clean_blocks(n_blocks: usize, seed: u32) -> Vec<u8> {
        let mut v = Vec::new();
        let mut s = seed;
        for _ in 0..n_blocks {
            v.extend_from_slice(&[0x00, 0x3C]); // d = f16 1.0 LE
            for _ in 0..16 {
                s = s.wrapping_mul(2891336453).wrapping_add(1);
                v.push((s >> 16) as u8);
            }
        }
        v
    }

    /// Synthetic 3-layer model: [GDN, GDN, QSA(attn)], n_embd=512, hc=2.
    /// `with_ple` turns layer 0 into a PLE+GDN layer (PLE requires GDN,
    /// master :200-202) and adds the tier-T table + config.
    fn synth_model(with_ple: bool) -> Qwen4ExpModel<'static> {
        let mut seed = 0x51_7E_4E_u32;
        let (n_embd, hc, hc_lr, vocab, ctx) = (512usize, 2usize, 6usize, 16usize, 16usize);
        let hc_dim = n_embd * hc;

        let cfg = Qwen4ExpConfig {
            n_layer: 3,
            nextn_predict_layers: 1,
            n_embd,
            vocab_size: vocab,
            context_length: ctx,
            eps: 1e-5,
            n_head: 2,
            n_kv_head: 1,
            head_dim: 4,
            value_length: 4,
            rope_dim: 4,
            rope_base: 10000.0,
            rope_sections: vec![4, 0, 0, 0],
            full_attention_interval: 3,
            recurrent_layers: vec![1, 1, 0],
            compress_ratios: vec![0, 0, 4],
            indexer_n_head: 2,
            indexer_key_length: 4,
            indexer_top_k: 8,
            ssm_conv_kernel: 4,
            ssm_group_count: 2,
            ssm_inner_size: 8,
            ssm_state_size: 4,
            ssm_time_step_rank: 2,
            hc_count: hc,
            hc_low_rank: hc_lr,
            n_expert: 4,
            n_expert_used: 2,
            n_ff_exp: 8,
            n_ff_shexp: 6,
            ple_layers: if with_ple { vec![0] } else { vec![] },
            ple_ngram_size: 3,
            ple_heads_per_ngram: 8,
            ple_conv_kernel: 4,
            // 16 heads × vocab 4 → offsets spaced by 4 (non-overlapping).
            ple_head_offsets: (0..16u64).map(|h| h * 4).collect(),
            ple_head_vocab_sizes: vec![4; 16],
            ple_layer_multipliers: vec![3, 5, 7],
            ple_eos_token_id: 999, // never a test token (0..16)
            ple_image_token_id: 998,
            embed_dim_per_layer_input: 32,
        };

        let gdn_dims = gdn_dims_from_cfg(&cfg);
        // GDN geometry from §9.3 formulas at synthetic dims.
        let key_dim = gdn_dims.n_qk_heads * gdn_dims.head_dim; // 8
        let value_dim = gdn_dims.n_v_heads * gdn_dims.head_dim; // 8
        let conv_channels = key_dim * 2 + value_dim; // 24

        let mut layers = Vec::new();
        for il in 0..cfg.n_layer {
            let is_recr = cfg.recurrent_layers[il] == 1;
            let is_ple = with_ple && cfg.ple_layers.contains(&(il as u64));

            let mk_hc = |seed: &mut u32| HcMixWeights {
                gamma: rand_vec(seed, hc_dim, 0.1),
                down_inject: Some(rand_vec(seed, hc_dim * (hc_lr + hc), 0.1)),
                down: None,
                up: rand_vec(seed, hc_lr * hc_dim, 0.1),
            };

            let gdn = is_recr.then(|| GdnLayerWeights {
                n_embd,
                qkv_gate_w: rand_vec(&mut seed, n_embd * (conv_channels + value_dim), 0.1),
                beta_alpha_w: rand_vec(&mut seed, n_embd * 2 * gdn_dims.n_v_heads, 0.1),
                conv_w: rand_vec(&mut seed, conv_channels * gdn_dims.kernel, 0.1),
                // ssm_a stores −exp(A_log) → negative decay per v-head.
                ssm_a: vec![-0.5; gdn_dims.n_v_heads],
                dt_bias: rand_vec(&mut seed, gdn_dims.n_v_heads, 0.1),
                norm_w: vec![1.0; gdn_dims.head_dim],
                out_w: rand_vec(&mut seed, value_dim * n_embd, 0.1),
            });

            let qsa = (!is_recr).then(|| QsaLayerWeights {
                n_embd,
                q_w: rand_vec(&mut seed, n_embd * cfg.n_head * 2 * cfg.head_dim, 0.1),
                k_w: rand_vec(&mut seed, n_embd * cfg.n_kv_head * cfg.head_dim, 0.1),
                v_w: rand_vec(&mut seed, n_embd * cfg.n_kv_head * cfg.head_dim, 0.1),
                wo_w: rand_vec(&mut seed, cfg.n_head * cfg.head_dim * n_embd, 0.1),
                q_norm_w: vec![1.0; cfg.head_dim],
                k_norm_w: vec![1.0; cfg.head_dim],
                idx_q_w: rand_vec(
                    &mut seed,
                    n_embd * cfg.indexer_n_head * cfg.indexer_key_length,
                    0.1,
                ),
                idx_k_w: rand_vec(&mut seed, n_embd * cfg.indexer_key_length, 0.1),
                idx_q_norm_w: vec![1.0; cfg.indexer_key_length],
                idx_k_norm_w: vec![1.0; cfg.indexer_key_length],
            });

            let ple = is_ple.then(|| PleLayerWeights {
                n_embd,
                hc,
                key_w: rand_vec(&mut seed, n_embd * hc_dim, 0.1),
                value_w: rand_vec(&mut seed, n_embd * n_embd, 0.1),
                norm_key: vec![1.0; hc_dim],
                norm_query: vec![1.0; hc_dim],
                norm_conv: vec![1.0; hc_dim],
                conv_w: rand_vec(&mut seed, cfg.ple_conv_kernel * hc_dim, 0.1),
            });

            // MoE: F32 expert slabs (dtype 0 passthrough arm of
            // dequant_expert_slab), F32 router + shared gate.
            let n_expert = cfg.n_expert;
            let slab_elems = n_embd * cfg.n_ff_exp;
            let mk_exps = |seed: &mut u32| {
                (0..n_expert)
                    .map(|_| f32_raw(&rand_vec(seed, slab_elems, 0.1)))
                    .collect::<Vec<_>>()
                    .concat()
            };
            let gate_exps = mk_exps(&mut seed);
            let up_exps = mk_exps(&mut seed);
            let down_exps = mk_exps(&mut seed);
            let shared = DequantizedSharedExpert::from_raw(
                &f32_raw(&rand_vec(&mut seed, n_embd * cfg.n_ff_shexp, 0.1)),
                &f32_raw(&rand_vec(&mut seed, n_embd * cfg.n_ff_shexp, 0.1)),
                &f32_raw(&rand_vec(&mut seed, cfg.n_ff_shexp * n_embd, 0.1)),
                0, // F32 passthrough
                n_embd,
                cfg.n_ff_shexp,
            )
            .unwrap();

            layers.push(Qwen4ExpLayer {
                il,
                is_recr,
                is_ple,
                hc_attn: mk_hc(&mut seed),
                hc_ffn: mk_hc(&mut seed),
                gdn,
                qsa,
                ple,
                moe_router: rand_vec(&mut seed, n_embd * n_expert, 0.1),
                gate_exps: Cow::Owned(gate_exps),
                gate_dtype: 0, // F32 passthrough
                up_exps: Cow::Owned(up_exps),
                up_dtype: 0,
                down_exps: Cow::Owned(down_exps),
                down_dtype: 0,
                gate_inp_shexp: rand_vec(&mut seed, n_embd, 0.1),
                shared,
            });
        }

        let head = HcMixWeights {
            gamma: rand_vec(&mut seed, hc_dim, 0.1),
            down_inject: None, // head path (:656-658)
            down: Some(rand_vec(&mut seed, hc_dim * hc_lr, 0.1)),
            up: rand_vec(&mut seed, hc_lr * hc_dim, 0.1),
        };

        // Token embedding: IQ4_NL clean rows, vocab × n_embd elems.
        let row_blocks = n_embd / IQ4_NL_BLOCK_ELEMS;
        let token_embd_raw = iq4_nl_clean_blocks(vocab * row_blocks, 0xA11CE);

        let (ple_table_raw, ple_cfg) = if with_ple {
            // 64 rows (16 heads × vocab 4), one 32-elem block per row.
            (
                Some(Cow::Owned(iq4_nl_clean_blocks(64, 0xB0B))),
                PleConfig::from_qwen4exp_config(&cfg).ok(),
            )
        } else {
            (None, None)
        };

        let model = Qwen4ExpModel {
            cfg,
            layers,
            head,
            gdn_dims,
            token_embd_raw: Some(Cow::Owned(token_embd_raw)),
            ple_table_raw,
            ple_cfg,
            output_w: Some(rand_vec(&mut seed, n_embd * vocab, 0.1)),
            expert_cache: None,
        };
        model.validate().expect("synthetic model must validate");
        model
    }

    #[test]
    fn validate_rejects_broken_roles() {
        let mut m = synth_model(true);
        // PLE on an attention layer violates master's :200-202 constraint.
        m.layers[2].is_ple = true;
        assert!(m.validate().is_err());

        let mut m2 = synth_model(false);
        m2.layers[0].gdn = None; // role/weight mismatch
        assert!(m2.validate().is_err());
    }

    #[test]
    fn mini_stack_decode_shapes_and_logits() {
        let m = synth_model(false);
        let mut st = Qwen4ExpState::new(&m).unwrap();
        let n_embd = m.cfg.n_embd;
        let hc_dim = n_embd * m.cfg.hc_count;

        let mut traces = Vec::new();
        let out = m.decode_step(&mut st, 3, Some(&mut traces)).unwrap();
        assert_eq!(out.mixed.len(), n_embd);
        assert_eq!(out.trunk_final.len(), hc_dim);
        let logits = out.logits.expect("output_w loaded");
        assert_eq!(logits.len(), m.cfg.vocab_size);
        assert!(out.mixed.iter().all(|v| v.is_finite()));
        assert!(logits.iter().all(|v| v.is_finite()));

        // Traces: one per layer, right shapes.
        assert_eq!(traces.len(), 3);
        for (i, t) in traces.iter().enumerate() {
            assert_eq!(t.il, i);
            assert_eq!(t.attn_input.len(), n_embd);
            assert_eq!(t.ffn_input.len(), n_embd);
            assert_eq!(t.trunk_after.len(), hc_dim);
        }

        // Second step advances pos and keeps shapes.
        let out2 = m.decode_step(&mut st, 7, None).unwrap();
        assert_eq!(st.pos, 2);
        assert_eq!(out2.mixed.len(), n_embd);
    }

    #[test]
    fn mini_stack_deterministic() {
        let m = synth_model(false);
        let run = || {
            let mut st = Qwen4ExpState::new(&m).unwrap();
            let a = m.decode_step(&mut st, 5, None).unwrap();
            let b = m.decode_step(&mut st, 9, None).unwrap();
            (a.mixed, b.logits.unwrap(), a.trunk_final)
        };
        let (m1, l1, t1) = run();
        let (m2, l2, t2) = run();
        assert_eq!(
            m1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            m2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            l1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            l2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            t1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            t2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn mini_stack_state_progresses() {
        let m = synth_model(false);
        let mut st = Qwen4ExpState::new(&m).unwrap();
        assert_eq!(st.pos, 0);
        // GDN conv rings start zeroed.
        assert!(
            st.gdn_states[0]
                .as_ref()
                .unwrap()
                .conv_ring
                .iter()
                .all(|&v| v == 0.0)
        );

        m.decode_step(&mut st, 1, None).unwrap();
        assert_eq!(st.pos, 1);
        // GDN conv ring filled by the short conv.
        assert!(
            st.gdn_states[0]
                .as_ref()
                .unwrap()
                .conv_ring
                .iter()
                .any(|&v| v != 0.0)
        );
        // QSA cache grew by one cell.
        let qs = st.qsa_states[2].as_ref().unwrap();
        assert_eq!(qs.cache_len, 1);
        assert!(qs.k_cache.iter().any(|&v| v != 0.0));

        m.decode_step(&mut st, 2, None).unwrap();
        assert_eq!(st.qsa_states[2].as_ref().unwrap().cache_len, 2);
    }

    #[test]
    fn mini_stack_with_ple_runs() {
        let m = synth_model(true);
        let mut st = Qwen4ExpState::new(&m).unwrap();
        assert!(st.ple_state.is_some() && st.ple_hasher.is_some());
        let hist_len = st.ple_state.as_ref().unwrap().hist_len;

        let out = m.decode_step(&mut st, 4, None).unwrap();
        assert!(out.mixed.iter().all(|v| v.is_finite()));
        // PLE conv ring advanced (one token pushed).
        assert_eq!(
            st.ple_state.as_ref().unwrap().conv_hist.len(),
            1.min(hist_len)
        );

        let out2 = m.decode_step(&mut st, 6, None).unwrap();
        assert!(out2.mixed.iter().all(|v| v.is_finite()));
        assert_eq!(
            st.ple_state.as_ref().unwrap().conv_hist.len(),
            2.min(hist_len)
        );
    }

    #[test]
    fn q6_k_arm_matches_canonical_blocks() {
        // dequant_by_dtype's Q6_K arm (dtype 14) must equal the canonical
        // gguf_weight_loader superblock dequant.
        let mut seed = 0xC7A6E5_u32;
        let n_blocks = 4usize;
        let raw: Vec<u8> = (0..n_blocks * 210)
            .map(|_| (lcg(&mut seed) * 128.0) as u8)
            .collect();
        let ec = n_blocks * 256;
        let via_arm = crate::transformer::qwen4exp_moe::dequant_by_dtype(14, &raw, ec).unwrap();
        let direct = dequantize_q6_k_blocks(&raw, 0, n_blocks).unwrap();
        assert_eq!(via_arm.len(), ec);
        assert_eq!(
            via_arm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            direct.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn embed_token_gathers_embedding_row() {
        let m = synth_model(false);
        let emb = m.embed_token(5).unwrap();
        assert_eq!(emb.len(), m.cfg.n_embd);
        assert!(emb.iter().all(|v| v.is_finite()));
        // Out-of-range token rejected.
        assert!(m.embed_token(m.cfg.vocab_size as i64).is_err());
        assert!(m.embed_token(-1).is_err());
    }
}
