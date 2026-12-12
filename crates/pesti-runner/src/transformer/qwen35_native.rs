//! End-to-end native Qwen3.5 forward path (spec stage 4).
//!
//! Composes the stage-2/3 reference primitives ([`qwen35_gdn`] gated delta net,
//! [`qwen35_attn`] full attention) over dequantized f32 GGUF weights, giving a
//! self-contained greedy-decode engine used as pesti's side of the llama.cpp
//! conformance gate.
//!
//! # Architecture facts (verified against llama.cpp `models/qwen35.cpp` and
//! the unsloth Qwen3.5-4B GGUFs on 2026-12-12)
//!
//! - Hybrid layers: GDN (gated delta net) except every `full_attention_interval`
//!   -th layer (interval = 4 → full attention at layers 3, 7, 11, …). Layer kind
//!     is taken from tensor presence and cross-checked against the formula.
//! - MTP/nextn blocks (`qwen35.nextn_predict_layers`, trailing `blk.N` with
//!   `nextn.*` tensors) are excluded from the normal forward — llama.cpp runs
//!   `block_count - nextn_predict_layers` layers for greedy decode (verified
//!   empirically: the 33-block MTP GGUF reports `n_layer=32`).
//! - Block structure per layer:
//!   `h += attn/rtn(RMSNorm(h, attn_norm)); h += ffn(RMSNorm(h, post_attn_norm))`.
//! - Weights are stored GGUF-layout `[in, out]` with `ne[0]` (input dim)
//!   fastest: `y[o] = Σ_i W[i + o*ne0] * x[i]`.
//! - LM head is tied to `token_embd.weight` unless a separate `output.weight`
//!   exists.
//! - Text-only RoPE reduces to standard half-split RoPE over the first
//!   `rope.dimension_count` (64) dims — see [`qwen35_attn::rope_per_head`].

use std::path::Path;

use crate::error::{Result, RunnerError};
use crate::gguf_weight_loader::{load_gguf_weights_f32_only, GgufWeights};
use crate::transformer::qwen35_attn::{
    attention_decode, rmsnorm_per_head, rope_per_head, split_qg,
};
use crate::transformer::qwen35_gdn::{
    qwen35_gdn_decode_step, sigmoid, silu, Qwen35GdnDims, Qwen35GdnState,
};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Derived Qwen3.5 geometry for the native reference forward.
#[derive(Debug, Clone)]
pub struct Qwen35NativeConfig {
    /// Layers executed in a normal forward (`block_count - nextn_predict_layers`).
    pub n_layer: usize,
    pub n_embd: usize,
    pub vocab_size: usize,
    /// Query heads (full-attention layers).
    pub n_head: usize,
    /// Key/value heads.
    pub n_kv_head: usize,
    /// Attention head dim (`key_length`, 256 for Qwen3.5-4B).
    pub head_dim: usize,
    pub ffn_dim: usize,
    /// Rotary dims per head (`rope.dimension_count`, 64).
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    /// GDN geometry.
    pub gdn: Qwen35GdnDims,
    /// `full_attention_interval` (4): layers with `(i + 1) % interval == 0`
    /// are full attention.
    pub full_attention_interval: usize,
}

impl Qwen35NativeConfig {
    fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
    fn kv_dim(&self) -> usize {
        self.n_kv_head * self.head_dim
    }
}

// ---------------------------------------------------------------------------
// Layers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LayerKind {
    /// Gated delta net (linear attention).
    #[default]
    Gdn,
    /// Full softmax attention with fused Q+gate projection.
    Attn,
}

/// Per-layer weights. Kind-inactive fields are empty vecs.
#[derive(Debug, Clone, Default)]
struct LayerWeights {
    kind: LayerKind,
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_down: Vec<f32>,
    // GDN-only (shapes in comments are Qwen3.5-4B):
    gdn_qkv: Vec<f32>,     // [n_embd, 8192] fused q|k|v
    gdn_z: Vec<f32>,       // [n_embd, 4096] output-gate projection
    gdn_conv: Vec<f32>,    // [kernel * channels] channel-major (c * kernel + k)
    gdn_dt_bias: Vec<f32>, // [n_v_heads]
    gdn_a: Vec<f32>,       // [n_v_heads] decay multiplier
    gdn_beta: Vec<f32>,    // [n_embd, n_v_heads]
    gdn_alpha: Vec<f32>,   // [n_embd, n_v_heads]
    gdn_norm: Vec<f32>,    // [head_v_dim] gated RMSNorm weight
    gdn_out: Vec<f32>,     // [value_dim, n_embd]
    // Attn-only:
    wq: Vec<f32>,     // [n_embd, 2 * n_head * head_dim] fused Q|gate per head
    wk: Vec<f32>,     // [n_embd, kv_dim]
    wv: Vec<f32>,     // [n_embd, kv_dim]
    wo: Vec<f32>,     // [q_dim, n_embd]
    q_norm: Vec<f32>, // [head_dim]
    k_norm: Vec<f32>, // [head_dim]
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// Greedy-decode output: generated tokens plus the logits that produced each.
#[derive(Debug, Clone, Default)]
pub struct Qwen35DecodeOutput {
    /// Generated tokens (excluding the prompt).
    pub tokens: Vec<u32>,
    /// `logits[s]` is the vocab distribution whose argmax is `tokens[s]`.
    pub logits: Vec<Vec<f32>>,
}

/// Per-op-class wall-clock accumulation for one decode step (stage 5
/// profiling). All fields are nanoseconds; sum across steps for a profile.
#[derive(Debug, Clone, Default)]
pub struct StepTiming {
    /// Attention sublayers (incl. q/k/v/o projections), all layers summed.
    pub attn_ns: u128,
    /// GDN sublayers (incl. in_proj/out_proj), all layers summed.
    pub gdn_ns: u128,
    /// FFN sublayers: 3 matvecs + SwiGLU activation, all layers summed.
    pub ffn_ns: u128,
    /// RMSNorm calls (pre-sublayer norms; FFN pre-norm is inside `ffn_ns`).
    pub norm_ns: u128,
    /// Final norm + LM head matvec.
    pub head_ns: u128,
    /// Embedding gather, residual adds, misc overhead.
    pub other_ns: u128,
}

impl StepTiming {
    /// Total measured nanoseconds for the step.
    pub fn total_ns(&self) -> u128 {
        self.attn_ns + self.gdn_ns + self.ffn_ns + self.norm_ns + self.head_ns + self.other_ns
    }

    /// Merge another step's timing into this one (in place).
    pub fn accumulate(&mut self, other: &StepTiming) {
        self.attn_ns += other.attn_ns;
        self.gdn_ns += other.gdn_ns;
        self.ffn_ns += other.ffn_ns;
        self.norm_ns += other.norm_ns;
        self.head_ns += other.head_ns;
        self.other_ns += other.other_ns;
    }
}

/// Native Qwen3.5 reference model with persistent decode state.
pub struct Qwen35NativeModel {
    cfg: Qwen35NativeConfig,
    /// `[vocab_size * n_embd]`; embedding row for token `t` at `t * n_embd`.
    tok_embd: Vec<f32>,
    /// Separate LM head when `output.weight` exists; otherwise the head is
    /// tied to [`Self::tok_embd`].
    output_head: Option<Vec<f32>>,
    output_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
    /// Per-layer GDN state (None for attention layers).
    gdn_states: Vec<Option<Qwen35GdnState>>,
    /// Per-layer KV caches, `[max_ctx * kv_dim]` each (empty for GDN layers).
    k_caches: Vec<Vec<f32>>,
    v_caches: Vec<Vec<f32>>,
    cache_lens: Vec<usize>,
    /// Position of the next token to process.
    pos: usize,
    /// Stage 5a: device-resident f16 FFN + LM head session (None = pure CPU).
    #[cfg(feature = "cuda")]
    gpu_ffn: Option<crate::kernel::qwen35_gpu_ffn::Qwen35GpuFfn>,
}

impl Qwen35NativeModel {
    /// Load a Qwen3.5 GGUF and build the native reference model.
    ///
    /// `max_ctx` sizes the attention KV caches (prompt + generated tokens).
    pub fn from_gguf(gguf_path: &Path, max_ctx: usize) -> Result<Self> {
        let mut weights = load_gguf_weights_f32_only(gguf_path)?;
        let cfg = derive_config(&weights)?;

        // Layer kinds from tensor presence (ground truth), cross-checked
        // against the interval formula.
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = format!("blk.{i}.");
            let is_attn = weights.tensors.contains_key(&format!("{p}attn_q.weight"));
            let is_gdn = weights
                .tensors
                .contains_key(&format!("{p}ssm_conv1d.weight"));
            let kind = if is_attn && !is_gdn {
                LayerKind::Attn
            } else if is_gdn && !is_attn {
                LayerKind::Gdn
            } else {
                return Err(RunnerError::ModelLoad(format!(
                    "blk.{i}: ambiguous layer kind (attn_q={is_attn}, ssm_conv1d={is_gdn})"
                )));
            };
            // Cross-check against llama.cpp's formula.
            let formula_attn = (i + 1) % cfg.full_attention_interval == 0;
            if (kind == LayerKind::Attn) != formula_attn {
                return Err(RunnerError::ModelLoad(format!(
                    "blk.{i}: tensor-presence kind {:?} disagrees with interval formula ({:?})",
                    kind,
                    if formula_attn {
                        LayerKind::Attn
                    } else {
                        LayerKind::Gdn
                    }
                )));
            }

            let mut lw = LayerWeights {
                kind,
                ..Default::default()
            };
            lw.attn_norm = take_f32(&mut weights, &format!("{p}attn_norm.weight"))?;
            lw.post_attn_norm = take_f32(&mut weights, &format!("{p}post_attention_norm.weight"))?;
            lw.ffn_gate = take_f32(&mut weights, &format!("{p}ffn_gate.weight"))?;
            lw.ffn_up = take_f32(&mut weights, &format!("{p}ffn_up.weight"))?;
            lw.ffn_down = take_f32(&mut weights, &format!("{p}ffn_down.weight"))?;

            match kind {
                LayerKind::Gdn => {
                    lw.gdn_qkv = take_f32(&mut weights, &format!("{p}attn_qkv.weight"))?;
                    lw.gdn_z = take_f32(&mut weights, &format!("{p}attn_gate.weight"))?;
                    lw.gdn_conv = take_f32(&mut weights, &format!("{p}ssm_conv1d.weight"))?;
                    lw.gdn_dt_bias = take_f32(&mut weights, &format!("{p}ssm_dt.bias"))?;
                    lw.gdn_a = take_f32(&mut weights, &format!("{p}ssm_a"))?;
                    lw.gdn_beta = take_f32(&mut weights, &format!("{p}ssm_beta.weight"))?;
                    lw.gdn_alpha = take_f32(&mut weights, &format!("{p}ssm_alpha.weight"))?;
                    lw.gdn_norm = take_f32(&mut weights, &format!("{p}ssm_norm.weight"))?;
                    lw.gdn_out = take_f32(&mut weights, &format!("{p}ssm_out.weight"))?;
                }
                LayerKind::Attn => {
                    lw.wq = take_f32(&mut weights, &format!("{p}attn_q.weight"))?;
                    lw.wk = take_f32(&mut weights, &format!("{p}attn_k.weight"))?;
                    lw.wv = take_f32(&mut weights, &format!("{p}attn_v.weight"))?;
                    lw.wo = take_f32(&mut weights, &format!("{p}attn_output.weight"))?;
                    lw.q_norm = take_f32(&mut weights, &format!("{p}attn_q_norm.weight"))?;
                    lw.k_norm = take_f32(&mut weights, &format!("{p}attn_k_norm.weight"))?;
                }
            }
            layers.push(lw);
        }

        let tok_embd = take_f32(&mut weights, "token_embd.weight")?;
        let output_norm = take_f32(&mut weights, "output_norm.weight")?;
        // Tied head unless a separate output.weight exists.
        let output_head = if weights.tensors.contains_key("output.weight") {
            Some(take_f32(&mut weights, "output.weight")?)
        } else {
            None
        };

        let kv_dim = cfg.kv_dim();
        let mut gdn_states = Vec::with_capacity(cfg.n_layer);
        let mut k_caches = Vec::with_capacity(cfg.n_layer);
        let mut v_caches = Vec::with_capacity(cfg.n_layer);
        let mut cache_lens = vec![0usize; cfg.n_layer];
        for lw in &layers {
            match lw.kind {
                LayerKind::Gdn => {
                    gdn_states.push(Some(Qwen35GdnState::new(&cfg.gdn)));
                    k_caches.push(Vec::new());
                    v_caches.push(Vec::new());
                }
                LayerKind::Attn => {
                    gdn_states.push(None);
                    k_caches.push(vec![0.0f32; max_ctx * kv_dim]);
                    v_caches.push(vec![0.0f32; max_ctx * kv_dim]);
                }
            }
        }

        Ok(Self {
            cfg,
            tok_embd,
            output_head,
            output_norm,
            layers,
            gdn_states,
            k_caches,
            v_caches,
            cache_lens,
            pos: 0,
            #[cfg(feature = "cuda")]
            gpu_ffn: None,
        })
    }

    pub fn config(&self) -> &Qwen35NativeConfig {
        &self.cfg
    }

    /// Borrowed FFN weights for layer `li` in GGUF layout:
    /// `(gate [n_embd, ffn_dim], up [n_embd, ffn_dim], down [ffn_dim, n_embd])`.
    /// Used to build device-resident GPU sessions without copying.
    pub fn layer_ffn(&self, li: usize) -> (&[f32], &[f32], &[f32]) {
        let lw = &self.layers[li];
        (&lw.ffn_gate, &lw.ffn_up, &lw.ffn_down)
    }

    /// LM head weights `[vocab_size, n_embd]` (tied embeddings when no
    /// separate `output.weight` is present).
    pub fn lm_head_weights(&self) -> &[f32] {
        self.output_head.as_deref().unwrap_or(&self.tok_embd)
    }

    /// Attach a device-resident f16 FFN + LM head session (stage 5a). While
    /// attached, `forward_step` routes the FFN sublayers and LM head through
    /// the GPU; norms, attention, and GDN state updates stay on CPU.
    #[cfg(feature = "cuda")]
    pub fn attach_gpu_ffn(&mut self, session: crate::kernel::qwen35_gpu_ffn::Qwen35GpuFfn) {
        self.gpu_ffn = Some(session);
    }

    /// Whether a GPU FFN session is attached.
    #[cfg(feature = "cuda")]
    pub fn gpu_ffn_attached(&self) -> bool {
        self.gpu_ffn.is_some()
    }

    /// Position of the next token to process.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Zero all recurrent state and KV caches (fresh sequence).
    pub fn reset(&mut self) {
        for s in self.gdn_states.iter_mut().flatten() {
            *s = Qwen35GdnState::new(&self.cfg.gdn);
        }
        for k in self.k_caches.iter_mut() {
            k.fill(0.0);
        }
        for v in self.v_caches.iter_mut() {
            v.fill(0.0);
        }
        self.cache_lens.iter_mut().for_each(|l| *l = 0);
        self.pos = 0;
    }

    /// One decode step: consume `token` at the current position, return logits.
    pub fn forward_step(&mut self, token: u32) -> Vec<f32> {
        self.forward_step_inner(token, None, None)
    }

    /// Diagnostic forward: identical to [`Self::forward_step`] but also
    /// returns the L2 norm of the residual stream after each sublayer
    /// (2 entries per layer: post-attention/GDN, post-FFN) — used to
    /// localize numerical divergence against llama.cpp.
    pub fn forward_step_with_trace(&mut self, token: u32) -> (Vec<f32>, Vec<f32>) {
        let mut trace = Vec::new();
        let logits = self.forward_step_inner(token, Some(&mut trace), None);
        (logits, trace)
    }

    /// Decode step with per-op-class wall-clock accumulation — the stage 5
    /// profiling entry point. Classes: attention sublayer (incl. its
    /// projections), GDN sublayer (incl. its projections), FFN (3 matvecs +
    /// SwiGLU), norms, LM head, and residual/misc overhead.
    pub fn forward_step_timed(&mut self, token: u32) -> (Vec<f32>, StepTiming) {
        let mut timing = StepTiming::default();
        let logits = self.forward_step_inner(token, None, Some(&mut timing));
        (logits, timing)
    }

    fn forward_step_inner(
        &mut self,
        token: u32,
        mut trace: Option<&mut Vec<f32>>,
        mut timing: Option<&mut StepTiming>,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let pos = self.pos;
        assert!((token as usize) < cfg.vocab_size, "token id out of vocab");

        // Disjoint field borrows so layer weights (read) and decode state
        // (write) can coexist.
        let layers = &self.layers;
        let gdn_states = &mut self.gdn_states;
        let k_caches = &mut self.k_caches;
        let v_caches = &mut self.v_caches;
        let cache_lens = &mut self.cache_lens;

        // Token embedding.
        let t_emb = std::time::Instant::now();
        let mut h: Vec<f32> =
            self.tok_embd[token as usize * cfg.n_embd..(token + 1) as usize * cfg.n_embd].to_vec();
        if let Some(t) = timing.as_deref_mut() {
            t.other_ns += t_emb.elapsed().as_nanos();
        }

        for li in 0..cfg.n_layer {
            let layer = &layers[li];

            // --- attention / GDN sublayer (pre-norm, residual out) ---
            let t_norm = std::time::Instant::now();
            let x = rms_norm(&h, &layer.attn_norm, cfg.eps);
            if let Some(t) = timing.as_deref_mut() {
                t.norm_ns += t_norm.elapsed().as_nanos();
            }
            let t_sub = std::time::Instant::now();
            let y = match layer.kind {
                LayerKind::Gdn => {
                    let state = gdn_states[li].as_mut().expect("GDN layer without state");
                    gdn_sublayer(state, &cfg.gdn, layer, &x)
                }
                LayerKind::Attn => attn_sublayer(
                    &mut k_caches[li],
                    &mut v_caches[li],
                    &mut cache_lens[li],
                    cfg,
                    layer,
                    &x,
                    pos,
                ),
            };
            if let Some(t) = timing.as_deref_mut() {
                let dt = t_sub.elapsed().as_nanos();
                match layer.kind {
                    LayerKind::Gdn => t.gdn_ns += dt,
                    LayerKind::Attn => t.attn_ns += dt,
                }
            }
            let t_add = std::time::Instant::now();
            add_in_place(&mut h, &y);
            if let Some(t) = timing.as_deref_mut() {
                t.other_ns += t_add.elapsed().as_nanos();
            }
            if let Some(t) = trace.as_deref_mut() {
                t.push(l2_norm(&h));
            }

            // --- FFN sublayer (pre-norm SwiGLU, residual out) ---
            let t_ffn = std::time::Instant::now();
            let x2 = rms_norm(&h, &layer.post_attn_norm, cfg.eps);
            #[cfg(feature = "cuda")]
            let y2 = match self.gpu_ffn.as_mut() {
                Some(gpu) => gpu.ffn_sublayer(li, &x2).expect("stage 5a GPU FFN failed"),
                None => cpu_ffn_sublayer(&layer, cfg, &x2),
            };
            #[cfg(not(feature = "cuda"))]
            let y2 = cpu_ffn_sublayer(&layer, cfg, &x2);
            if let Some(t) = timing.as_deref_mut() {
                t.ffn_ns += t_ffn.elapsed().as_nanos();
            }
            let t_add2 = std::time::Instant::now();
            add_in_place(&mut h, &y2);
            if let Some(t) = timing.as_deref_mut() {
                t.other_ns += t_add2.elapsed().as_nanos();
            }
            if let Some(t) = trace.as_deref_mut() {
                t.push(l2_norm(&h));
            }
        }

        self.pos += 1;

        // Final norm + LM head (tied to token_embd unless output.weight given).
        let t_head = std::time::Instant::now();
        let h = rms_norm(&h, &self.output_norm, cfg.eps);
        #[cfg(feature = "cuda")]
        let logits = match self.gpu_ffn.as_mut() {
            Some(gpu) => gpu.lm_head(&h).expect("stage 5a GPU LM head failed"),
            None => {
                let head: &[f32] = self.output_head.as_deref().unwrap_or(&self.tok_embd);
                matvec(head, cfg.n_embd, cfg.vocab_size, &h)
            }
        };
        #[cfg(not(feature = "cuda"))]
        let logits = {
            let head: &[f32] = self.output_head.as_deref().unwrap_or(&self.tok_embd);
            matvec(head, cfg.n_embd, cfg.vocab_size, &h)
        };
        if let Some(t) = timing.as_deref_mut() {
            t.head_ns += t_head.elapsed().as_nanos();
        }
        logits
    }

    /// Greedy decode: consume `prompt` token-by-token, then generate up to
    /// `n_gen` tokens (stopping early on `eog`). Returns the generated tokens
    /// and the logits that produced each.
    pub fn greedy_decode(
        &mut self,
        prompt: &[u32],
        n_gen: usize,
        eog: Option<u32>,
    ) -> Qwen35DecodeOutput {
        self.reset();
        let mut out = Qwen35DecodeOutput::default();
        let mut last: Vec<f32> = Vec::new();
        for &t in prompt {
            last = self.forward_step(t);
        }
        assert!(!last.is_empty(), "empty prompt produces no logits");
        for _ in 0..n_gen {
            let next = argmax(&last);
            out.tokens.push(next);
            out.logits.push(std::mem::take(&mut last));
            if eog == Some(next) {
                break;
            }
            last = self.forward_step(next);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Sublayer forwards
// ---------------------------------------------------------------------------

/// GDN sublayer: fused projections → gated delta net → output projection.
fn gdn_sublayer(
    state: &mut Qwen35GdnState,
    dims: &Qwen35GdnDims,
    layer: &LayerWeights,
    x: &[f32],
) -> Vec<f32> {
    let n_embd = x.len();
    let qkv = matvec(&layer.gdn_qkv, n_embd, dims.conv_channels(), x);
    let z = matvec(&layer.gdn_z, n_embd, dims.value_dim(), x);
    let beta_raw = matvec(&layer.gdn_beta, n_embd, dims.n_v_heads, x);
    let alpha_raw = matvec(&layer.gdn_alpha, n_embd, dims.n_v_heads, x);

    let gated = qwen35_gdn_decode_step(
        state,
        dims,
        &qkv,
        &z,
        &beta_raw,
        &alpha_raw,
        &layer.gdn_conv,
        &layer.gdn_a,
        &layer.gdn_dt_bias,
        &layer.gdn_norm,
    );
    matvec(&layer.gdn_out, dims.value_dim(), n_embd, &gated)
}

/// Full-attention sublayer: fused QG projection → per-head norms → RoPE →
/// cache append → attention → sigmoid gate → output projection.
///
/// Mirrors [`crate::transformer::qwen35_attn::qwen35_attn_decode_step`] but
/// appends the rotated K / raw V to the caches itself (the reference step
/// function expects an already-appended cache).
#[allow(clippy::too_many_arguments)]
fn attn_sublayer(
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    cache_len: &mut usize,
    cfg: &Qwen35NativeConfig,
    layer: &LayerWeights,
    x: &[f32],
    pos: usize,
) -> Vec<f32> {
    let n_embd = x.len();
    let hd = cfg.head_dim;
    let kv_dim = cfg.kv_dim();

    let qg = matvec(&layer.wq, n_embd, 2 * cfg.q_dim(), x);
    let k = matvec(&layer.wk, n_embd, kv_dim, x);
    let v = matvec(&layer.wv, n_embd, kv_dim, x);

    let (mut q, gate) = split_qg(&qg, cfg.n_head, hd);
    rmsnorm_per_head(&mut q, &layer.q_norm, hd, cfg.eps);
    let mut k_n = k.clone();
    rmsnorm_per_head(&mut k_n, &layer.k_norm, hd, cfg.eps);
    rope_per_head(&mut q, cfg.n_head, hd, cfg.n_rot, pos, cfg.rope_base);
    rope_per_head(&mut k_n, cfg.n_kv_head, hd, cfg.n_rot, pos, cfg.rope_base);

    // Append current token's rotated K and raw V at `pos`.
    assert_eq!(*cache_len, pos, "KV cache position mismatch");
    let off = pos * kv_dim;
    k_cache[off..off + kv_dim].copy_from_slice(&k_n);
    v_cache[off..off + kv_dim].copy_from_slice(&v);
    *cache_len += 1;

    let attn_out = attention_decode(
        &q,
        &k_cache[..*cache_len * kv_dim],
        &v_cache[..*cache_len * kv_dim],
        *cache_len,
        cfg.n_head,
        cfg.n_kv_head,
        hd,
    );
    let gated: Vec<f32> = attn_out
        .iter()
        .zip(gate.iter())
        .map(|(a, g)| a * sigmoid(*g))
        .collect();
    matvec(&layer.wo, cfg.q_dim(), n_embd, &gated)
}

// ---------------------------------------------------------------------------
// Numeric helpers
// ---------------------------------------------------------------------------

/// CPU FFN sublayer: `y2 = down(silu(gate(x2)) * up(x2))` (SwiGLU).
/// Extracted so the GPU-routed path and the pure-CPU path share one body.
fn cpu_ffn_sublayer(layer: &LayerWeights, cfg: &Qwen35NativeConfig, x2: &[f32]) -> Vec<f32> {
    let gate = matvec(&layer.ffn_gate, cfg.n_embd, cfg.ffn_dim, x2);
    let up = matvec(&layer.ffn_up, cfg.n_embd, cfg.ffn_dim, x2);
    let act: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(g, u)| silu(*g) * u)
        .collect();
    matvec(&layer.ffn_down, cfg.ffn_dim, cfg.n_embd, &act)
}

/// `y[o] = Σ_i W[i + o*ne0] * x[i]` for a GGUF-layout weight `[in=ne0, out=ne1]`
/// (input dim fastest). Parallelized over output rows for large matvecs.
fn matvec(w: &[f32], ne0: usize, ne1: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), ne0, "matvec input length");
    assert_eq!(w.len(), ne0 * ne1, "matvec weight length");
    let mut y = vec![0.0f32; ne1];

    // Spawn threads only when the work amortizes spawn cost (~1M MACs).
    let n_threads = if ne0.saturating_mul(ne1) >= (1 << 20) {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(ne1)
            .min(32)
    } else {
        1
    };

    if n_threads <= 1 {
        dot_rows(w, ne0, x, &mut y, 0);
        return y;
    }

    let chunk = ne1.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (i, part) in y.chunks_mut(chunk).enumerate() {
            let base = i * chunk;
            s.spawn(move || dot_rows(w, ne0, x, part, base));
        }
    });
    y
}

/// Dot-product rows `[base, base + part.len())` of the output.
fn dot_rows(w: &[f32], ne0: usize, x: &[f32], part: &mut [f32], base: usize) {
    for (j, slot) in part.iter_mut().enumerate() {
        let o = base + j;
        let row = &w[o * ne0..(o + 1) * ne0];
        *slot = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    }
}

/// RMSNorm: `y[i] = x[i] * rsqrt(mean(x²) + eps) * w[i]` (ggml `LLM_NORM_RMS`).
fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), w.len());
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter().zip(w.iter()).map(|(v, wi)| v * inv * wi).collect()
}

fn add_in_place(h: &mut [f32], y: &[f32]) {
    assert_eq!(h.len(), y.len());
    for (a, b) in h.iter_mut().zip(y.iter()) {
        *a += *b;
    }
}

fn l2_norm(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum::<f32>().sqrt()
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

// ---------------------------------------------------------------------------
// Loading helpers
// ---------------------------------------------------------------------------

/// Move a tensor out of the weight map and reinterpret its f32-LE bytes.
fn take_f32(weights: &mut GgufWeights, name: &str) -> Result<Vec<f32>> {
    let bytes = weights
        .tensors
        .remove(name)
        .ok_or_else(|| RunnerError::ModelLoad(format!("missing tensor '{name}' in store")))?;
    Ok(bytes_to_f32(&bytes))
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0, "f32 byte length");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// ---------------------------------------------------------------------------
// Config derivation
// ---------------------------------------------------------------------------

fn kv_u32(weights: &GgufWeights, key: &str) -> Option<u32> {
    weights
        .header
        .kv_pairs
        .iter()
        .find(|p| p.key == key)
        .and_then(|p| p.value.as_u32())
}

fn kv_f32(weights: &GgufWeights, key: &str) -> Option<f32> {
    weights
        .header
        .kv_pairs
        .iter()
        .find(|p| p.key == key)
        .and_then(|p| match p.value.as_f32() {
            Some(v) => Some(v),
            None => p.value.as_f64().map(|v| v as f32),
        })
}

fn derive_config(weights: &GgufWeights) -> Result<Qwen35NativeConfig> {
    let header = &weights.header;
    let arch = header.architecture().unwrap_or_default();
    if arch != "qwen35" && arch != "qwen35moe" {
        return Err(RunnerError::ModelLoad(format!(
            "native reference supports qwen35, got '{arch}'"
        )));
    }

    let block_count = kv_u32(weights, "qwen35.block_count")
        .or_else(|| kv_u32(weights, "llama.block_count"))
        .ok_or_else(|| RunnerError::ModelLoad("missing block_count".into()))?
        as usize;
    let nextn = kv_u32(weights, "qwen35.nextn_predict_layers").unwrap_or(0) as usize;
    let n_layer = block_count
        .checked_sub(nextn)
        .ok_or_else(|| RunnerError::ModelLoad("nextn_predict_layers >= block_count".into()))?;

    let n_embd = header
        .embedding_length()
        .ok_or_else(|| RunnerError::ModelLoad("missing embedding_length".into()))?
        as usize;
    let vocab_size = header
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .and_then(|t| t.shape.get(1).copied())
        .ok_or_else(|| RunnerError::ModelLoad("missing token_embd.weight".into()))?
        as usize;
    let n_head = kv_u32(weights, "qwen35.attention.head_count")
        .ok_or_else(|| RunnerError::ModelLoad("missing head_count".into()))?
        as usize;
    let n_kv_head = kv_u32(weights, "qwen35.attention.head_count_kv")
        .ok_or_else(|| RunnerError::ModelLoad("missing head_count_kv".into()))?
        as usize;
    let head_dim = kv_u32(weights, "qwen35.attention.key_length")
        .ok_or_else(|| RunnerError::ModelLoad("missing key_length".into()))?
        as usize;
    let value_length = kv_u32(weights, "qwen35.attention.value_length")
        .map(|v| v as usize)
        .unwrap_or(head_dim);
    if value_length != head_dim {
        return Err(RunnerError::ModelLoad(
            "key_length != value_length (unsupported)".into(),
        ));
    }
    let ffn_dim = kv_u32(weights, "qwen35.feed_forward_length")
        .or_else(|| kv_u32(weights, "llama.feed_forward_length"))
        .ok_or_else(|| RunnerError::ModelLoad("missing feed_forward_length".into()))?
        as usize;
    let n_rot = kv_u32(weights, "qwen35.rope.dimension_count")
        .ok_or_else(|| RunnerError::ModelLoad("missing rope.dimension_count".into()))?
        as usize;
    let rope_base = kv_f32(weights, "qwen35.rope.freq_base")
        .ok_or_else(|| RunnerError::ModelLoad("missing rope.freq_base".into()))?;
    let eps = kv_f32(weights, "qwen35.attention.layer_norm_rms_epsilon")
        .ok_or_else(|| RunnerError::ModelLoad("missing layer_norm_rms_epsilon".into()))?;
    let interval = kv_u32(weights, "qwen35.full_attention_interval").unwrap_or(4) as usize;

    // GDN geometry.
    let gdn = Qwen35GdnDims {
        n_qk_heads: kv_u32(weights, "qwen35.ssm.group_count")
            .ok_or_else(|| RunnerError::ModelLoad("missing ssm.group_count".into()))?
            as usize,
        n_v_heads: kv_u32(weights, "qwen35.ssm.time_step_rank")
            .ok_or_else(|| RunnerError::ModelLoad("missing ssm.time_step_rank".into()))?
            as usize,
        head_dim: kv_u32(weights, "qwen35.ssm.state_size")
            .ok_or_else(|| RunnerError::ModelLoad("missing ssm.state_size".into()))?
            as usize,
        kernel: kv_u32(weights, "qwen35.ssm.conv_kernel")
            .ok_or_else(|| RunnerError::ModelLoad("missing ssm.conv_kernel".into()))?
            as usize,
        eps,
    };

    // Cross-check GDN dims against tensor shapes when present.
    if let Some(qkv_shape) = header
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.attn_qkv.weight")
        .map(|t| t.shape.clone())
    {
        if qkv_shape.len() == 2 {
            let expected = (2 * gdn.key_dim() + gdn.value_dim()) as u64;
            if qkv_shape[1] != expected {
                return Err(RunnerError::ModelLoad(format!(
                    "attn_qkv out-dim {} != derived conv channels {expected}",
                    qkv_shape[1]
                )));
            }
        }
    }

    Ok(Qwen35NativeConfig {
        n_layer,
        n_embd,
        vocab_size,
        n_head,
        n_kv_head,
        head_dim,
        ffn_dim,
        n_rot,
        rope_base,
        eps,
        gdn,
        full_attention_interval: interval,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matvec_gguf_layout_serial_matches_manual() {
        // W stored [in=2, out=3], ne0 fastest: element (i, o) at i + o*2.
        let w = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = vec![10.0f32, 100.0];
        // y[0] = 1*10 + 2*100 = 210; y[1] = 3*10 + 4*100 = 430; y[2] = 5*10 + 6*100 = 650.
        let y = matvec(&w, 2, 3, &x);
        assert_eq!(y, vec![210.0, 430.0, 650.0]);
    }

    #[test]
    fn matvec_parallel_matches_serial() {
        // Force the parallel path with a large matvec; compare against a
        // manual serial computation on a few rows.
        let ne0 = 1024usize;
        let ne1 = 4096usize;
        let w: Vec<f32> = (0..ne0 * ne1)
            .map(|i| ((i % 97) as f32) * 0.01 - 0.5)
            .collect();
        let x: Vec<f32> = (0..ne0).map(|i| ((i % 53) as f32) * 0.02 - 0.5).collect();
        let y = matvec(&w, ne0, ne1, &x);
        assert_eq!(y.len(), ne1);
        for o in [0usize, 1, ne1 / 2, ne1 - 1] {
            let expect: f32 = (0..ne0).map(|i| w[o * ne0 + i] * x[i]).sum();
            assert!(
                (y[o] - expect).abs() < 1e-3,
                "row {o}: {} != {expect}",
                y[o]
            );
        }
    }

    #[test]
    fn rms_norm_matches_ggml_formula() {
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let w = vec![1.0f32; 4];
        let eps = 1e-6f32;
        let mean_sq = (1.0 + 4.0 + 9.0 + 16.0) / 4.0;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        let y = rms_norm(&x, &w, eps);
        for (yv, xv) in y.iter().zip(x.iter()) {
            assert!((yv - xv * inv).abs() < 1e-6);
        }
    }

    #[test]
    fn bytes_to_f32_roundtrip() {
        let vals = vec![0.5f32, -1.25, std::f32::consts::PI, 0.0];
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(bytes_to_f32(&bytes), vals);
    }

    #[test]
    fn argmax_picks_first_max() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[-1.0, -2.0]), 0);
    }
}
