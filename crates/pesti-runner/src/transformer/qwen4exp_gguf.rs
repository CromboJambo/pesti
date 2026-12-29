//! Qwen4-exp GGUF loader — stage 4e-ii wiring (real files → [`Qwen4ExpModel`]).
//!
//! # Memory strategy (§8 tiers, §11)
//!
//! The UD-Q2_K_XL split set is ~27.7 GB of raw tensors; jambo-class hosts do
//! not have that much free RAM, so the loader never copies tier-T data:
//!
//! - **Tier T** (routed experts IQ3_XXS/IQ3_S ≈ 12.8 GB, PLE table IQ4_NL
//!   ≈ 11.5 GB in part 2, token embedding IQ4_NL ≈ 0.29 GB): each split part
//!   is `mmap`ed once and tensors are borrowed as `'static` slices
//!   (`Cow::Borrowed`). Pages fault in on first touch and stay evictable in
//!   the page cache — resident cost is only what decode actually reads.
//! - **Tier D** (hc mixers, GDN/QSA projections, shared experts, lm_head):
//!   dequantized to owned f32 at load — ≈ 9 GB resident at real dims
//!   (dominated by `output.weight` Q6_K → 2 GB and the 36× GDN qkvz Q5_K).
//!
//! The mmap lifetime is process-wide via `Box::leak` — correct for a batch
//! harness (load once, decode, exit); the serving path replaces this with
//! proper `pesti-expert-cache` ownership (§0c design note).
//!
//! # Split handling
//!
//! [`parse_gguf_split`] merges part 1's full header with the part-2..M
//! mini-headers (Qwen4-exp's PLE table lives in part 2), so one canonical
//! `-0000N-of-0000M.gguf` path resolves every tensor. The MTP block
//! (`blk.40.*`) is deliberately not loaded (§9.6 deferral); its tensors stay
//! untouched in the index.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use pesti_gguf::split::parse_gguf_split;

use crate::error::{Result, RunnerError};
use crate::transformer::qwen4exp_attn::{QsaLayerWeights, QsaRawTensors};
use crate::transformer::qwen4exp_gdn::GdnLayerWeights;
use crate::transformer::qwen4exp_hc::HcMixWeights;
use crate::transformer::qwen4exp_model::{
    Qwen4ExpLayer, Qwen4ExpModel, gdn_dims_from_cfg, qsa_dims_from_cfg,
};
use crate::transformer::qwen4exp_moe::{
    DequantizedSharedExpert, ExpertSlabCache, dequant_by_dtype,
};
use crate::transformer::qwen4exp_native::derive_config;
use crate::transformer::qwen4exp_ple::{PleConfig, PleLayerWeights};

/// One indexed tensor: mmap-backed slice + dtype number + file shape.
struct RawTensor {
    data: &'static [u8],
    dtype: u32,
    shape: Vec<u64>,
}

fn load_err(what: &str, e: impl std::fmt::Display) -> RunnerError {
    RunnerError::ModelLoad(format!("qwen4exp gguf {what}: {e}"))
}

/// mmap a whole part file and leak it for `'static` slices (harness lifetime;
/// see module docs).
fn mmap_static(path: &Path) -> Result<&'static [u8]> {
    let file =
        std::fs::File::open(path).map_err(|e| load_err(&format!("open {}", path.display()), e))?;
    let mmap = unsafe { Mmap::map(&file) }
        .map_err(|e| load_err(&format!("mmap {}", path.display()), e))?;
    let m: &'static Mmap = Box::leak(Box::new(mmap));
    Ok(&m[..])
}

/// Load the full native model from a canonical split-GGUF path.
pub fn load_qwen4exp_model(path: &Path) -> Result<Qwen4ExpModel<'static>> {
    let split = parse_gguf_split(path)?;
    let cfg = derive_config(&split.header)?;

    // ---- tensor index over the merged directory (all parts) ----
    let mut maps: HashMap<PathBuf, &'static [u8]> = HashMap::new();
    let mut index: HashMap<String, RawTensor> = HashMap::with_capacity(split.header.tensors.len());
    for (i, t) in split.header.tensors.iter().enumerate() {
        let seg_idx = *split
            .tensor_segments
            .get(i)
            .ok_or_else(|| load_err("directory", format!("no segment for {}", t.name)))?
            as usize;
        let seg = split
            .segments
            .get(seg_idx)
            .ok_or_else(|| load_err("directory", format!("segment {seg_idx} out of range")))?;
        if !maps.contains_key(&seg.path) {
            maps.insert(seg.path.clone(), mmap_static(&seg.path)?);
        }
        let base = &maps[&seg.path];
        let start = (seg.data_section_start + t.offset) as usize;
        let size = t.stored_size()? as usize;
        let end = start
            .checked_add(size)
            .ok_or_else(|| load_err("range", format!("{}: overflow", t.name)))?;
        if end > base.len() {
            return Err(load_err(
                "range",
                format!(
                    "{}: {}..{} beyond part ({} bytes)",
                    t.name,
                    start,
                    end,
                    base.len()
                ),
            ));
        }
        index.insert(
            t.name.clone(),
            RawTensor {
                data: &base[start..end],
                dtype: t.dtype,
                shape: t.shape.clone(),
            },
        );
    }

    // ---- accessors ----
    let need = |name: &str| -> Result<(&'static [u8], u32)> {
        index
            .get(name)
            .map(|t| (t.data, t.dtype))
            .ok_or_else(|| load_err("missing tensor", name))
    };
    let check = |name: &str, expected: &[usize]| -> Result<()> {
        let t = index
            .get(name)
            .ok_or_else(|| load_err("missing tensor", name))?;
        if t.shape.len() != expected.len()
            || t.shape.iter().zip(expected).any(|(a, b)| *a as usize != *b)
        {
            return Err(load_err(
                "shape",
                format!("{name}: file {:?} != expected {expected:?}", t.shape),
            ));
        }
        Ok(())
    };
    let deq = |name: &str, n_elems: usize| -> Result<Vec<f32>> {
        let (raw, dtype) = need(name)?;
        dequant_by_dtype(dtype, raw, n_elems).map_err(|e| load_err(name, e))
    };

    // ---- dims (§9.3/§9.4; cross-checked against file shapes below) ----
    let b = cfg.n_embd;
    let hc = cfg.hc_count;
    let hc_lr = cfg.hc_low_rank;
    let hc_dim = b * hc;
    let gdn_dims = gdn_dims_from_cfg(&cfg);
    let channels = gdn_dims.conv_channels();
    let value_dim = gdn_dims.value_dim();
    let n_v = gdn_dims.n_v_heads;

    // ---- top-level shape contracts ----
    check("token_embd.weight", &[b, cfg.vocab_size])?;
    check("output.weight", &[b, cfg.vocab_size])?;
    check("output_hc_norm.weight", &[hc_dim])?;
    check("output_hc_down.weight", &[hc_dim, hc_lr])?;
    check("output_hc_up.weight", &[hc_lr, hc_dim])?;

    // ---- per-layer assembly ----
    let mut layers = Vec::with_capacity(cfg.n_layer);
    for il in 0..cfg.n_layer {
        let p = format!("blk.{il}");
        let is_recr = cfg.recurrent_layers.get(il).copied().unwrap_or(0) == 1;
        let is_ple = cfg.ple_layers.contains(&(il as u64));

        // hc mixers (merged down_inject path, §10.1-10.2)
        let mut mk_hc = |which: &str| -> Result<HcMixWeights> {
            check(&format!("{p}.hc_{which}_norm.weight"), &[hc_dim])?;
            check(
                &format!("{p}.hc_{which}_down_inject.weight"),
                &[hc_dim, hc_lr + hc],
            )?;
            check(&format!("{p}.hc_{which}_up.weight"), &[hc_lr, hc_dim])?;
            Ok(HcMixWeights {
                gamma: deq(&format!("{p}.hc_{which}_norm.weight"), hc_dim)?,
                down_inject: Some(deq(
                    &format!("{p}.hc_{which}_down_inject.weight",),
                    hc_dim * (hc_lr + hc),
                )?),
                down: None,
                up: deq(&format!("{p}.hc_{which}_up.weight"), hc_lr * hc_dim)?,
            })
        };
        let hc_attn = mk_hc("attn")?;
        let hc_ffn = mk_hc("ffn")?;

        // GDN sublayer (recurrent layers)
        let gdn = if is_recr {
            check(
                &format!("{p}.attn_qkv_gate.weight"),
                &[b, channels + value_dim],
            )?;
            check(&format!("{p}.ssm_beta_alpha.weight"), &[b, 2 * n_v])?;
            check(
                &format!("{p}.ssm_conv1d.weight"),
                &[cfg.ssm_conv_kernel, channels],
            )?;
            check(&format!("{p}.ssm_a"), &[n_v])?;
            check(&format!("{p}.ssm_dt.bias"), &[n_v])?;
            check(&format!("{p}.ssm_norm.weight"), &[gdn_dims.head_dim])?;
            check(&format!("{p}.ssm_out.weight"), &[value_dim, b])?;
            Some(
                GdnLayerWeights::from_raw(
                    b,
                    &gdn_dims,
                    need(&format!("{p}.attn_qkv_gate.weight"))?,
                    need(&format!("{p}.ssm_beta_alpha.weight"))?,
                    need(&format!("{p}.ssm_conv1d.weight"))?,
                    // ssm_a is SSM_A_NOSCAN: already −exp(A_log) (master
                    // qwen4exp.cpp:324, :1507) — passed through as-is.
                    need(&format!("{p}.ssm_a"))?,
                    need(&format!("{p}.ssm_dt.bias"))?,
                    need(&format!("{p}.ssm_norm.weight"))?,
                    need(&format!("{p}.ssm_out.weight"))?,
                )
                .map_err(|e| load_err(&format!("blk.{il} gdn"), e))?,
            )
        } else {
            None
        };

        // QSA attention sublayer (full-attention layers)
        let qsa = if !is_recr {
            let dims = qsa_dims_from_cfg(&cfg, il);
            check(&format!("{p}.attn_q.weight"), &[b, dims.qg_dim()])?;
            check(&format!("{p}.attn_k.weight"), &[b, dims.kv_dim()])?;
            check(&format!("{p}.attn_v.weight"), &[b, dims.kv_dim()])?;
            check(
                &format!("{p}.attn_output.weight"),
                &[dims.n_heads * dims.head_dim, b],
            )?;
            check(&format!("{p}.attn_q_norm.weight"), &[dims.head_dim])?;
            check(&format!("{p}.attn_k_norm.weight"), &[dims.head_dim])?;
            check(
                &format!("{p}.indexer.q_proj.weight"),
                &[b, dims.idx_q_dim()],
            )?;
            check(&format!("{p}.indexer.k_proj.weight"), &[b, dims.idx_dim])?;
            check(&format!("{p}.indexer.q_norm.weight"), &[dims.idx_dim])?;
            check(&format!("{p}.indexer.k_norm.weight"), &[dims.idx_dim])?;
            Some(
                QsaLayerWeights::from_raw(
                    b,
                    &dims,
                    &QsaRawTensors {
                        attn_q: need(&format!("{p}.attn_q.weight"))?,
                        attn_k: need(&format!("{p}.attn_k.weight"))?,
                        attn_v: need(&format!("{p}.attn_v.weight"))?,
                        attn_output: need(&format!("{p}.attn_output.weight"))?,
                        attn_q_norm: need(&format!("{p}.attn_q_norm.weight"))?,
                        attn_k_norm: need(&format!("{p}.attn_k_norm.weight"))?,
                        idx_q_proj: need(&format!("{p}.indexer.q_proj.weight"))?,
                        idx_k_proj: need(&format!("{p}.indexer.k_proj.weight"))?,
                        idx_q_norm: need(&format!("{p}.indexer.q_norm.weight"))?,
                        idx_k_norm: need(&format!("{p}.indexer.k_norm.weight"))?,
                    },
                )
                .map_err(|e| load_err(&format!("blk.{il} qsa"), e))?,
            )
        } else {
            None
        };

        // PLE projections (GDN layers only, master :200-202)
        let ple = if is_ple {
            check(&format!("{p}.ple_key.weight"), &[b, hc_dim])?;
            check(&format!("{p}.ple_value.weight"), &[b, b])?;
            check(&format!("{p}.ple_norm_key.weight"), &[hc_dim])?;
            check(&format!("{p}.ple_norm_query.weight"), &[hc_dim])?;
            check(&format!("{p}.ple_norm_conv.weight"), &[hc_dim])?;
            check(
                &format!("{p}.ple_conv1d.weight"),
                &[cfg.ple_conv_kernel, hc_dim],
            )?;
            Some(PleLayerWeights {
                n_embd: b,
                hc,
                key_w: deq(&format!("{p}.ple_key.weight"), b * hc_dim)?,
                value_w: deq(&format!("{p}.ple_value.weight"), b * b)?,
                norm_key: deq(&format!("{p}.ple_norm_key.weight"), hc_dim)?,
                norm_query: deq(&format!("{p}.ple_norm_query.weight"), hc_dim)?,
                norm_conv: deq(&format!("{p}.ple_norm_conv.weight"), hc_dim)?,
                conv_w: deq(
                    &format!("{p}.ple_conv1d.weight"),
                    cfg.ple_conv_kernel * hc_dim,
                )?,
            })
        } else {
            None
        };

        // MoE FFN: tier-D router/shared, tier-T routed experts (borrowed)
        check(&format!("{p}.ffn_gate_inp.weight"), &[b, cfg.n_expert])?;
        check(&format!("{p}.ffn_gate_inp_shexp.weight"), &[b])?;
        check(
            &format!("{p}.ffn_gate_exps.weight"),
            &[b, cfg.n_ff_exp, cfg.n_expert],
        )?;
        check(
            &format!("{p}.ffn_up_exps.weight"),
            &[b, cfg.n_ff_exp, cfg.n_expert],
        )?;
        check(
            &format!("{p}.ffn_down_exps.weight"),
            &[cfg.n_ff_exp, b, cfg.n_expert],
        )?;
        check(&format!("{p}.ffn_gate_shexp.weight"), &[b, cfg.n_ff_shexp])?;
        check(&format!("{p}.ffn_up_shexp.weight"), &[b, cfg.n_ff_shexp])?;
        check(&format!("{p}.ffn_down_shexp.weight"), &[cfg.n_ff_shexp, b])?;
        let (gate_raw, gate_dtype) = need(&format!("{p}.ffn_gate_exps.weight"))?;
        let (up_raw, up_dtype) = need(&format!("{p}.ffn_up_exps.weight"))?;
        let (down_raw, down_dtype) = need(&format!("{p}.ffn_down_exps.weight"))?;
        let (shexp_gate_raw, shexp_dtype) = need(&format!("{p}.ffn_gate_shexp.weight"))?;
        let shared = DequantizedSharedExpert::from_raw(
            shexp_gate_raw,
            need(&format!("{p}.ffn_up_shexp.weight"))?.0,
            need(&format!("{p}.ffn_down_shexp.weight"))?.0,
            shexp_dtype,
            b,
            cfg.n_ff_shexp,
        )
        .map_err(|e| load_err(&format!("blk.{il} shared expert"), e))?;

        layers.push(Qwen4ExpLayer {
            il,
            is_recr,
            is_ple,
            hc_attn,
            hc_ffn,
            gdn,
            qsa,
            ple,
            moe_router: deq(&format!("{p}.ffn_gate_inp.weight"), b * cfg.n_expert)?,
            gate_exps: Cow::Borrowed(gate_raw),
            gate_dtype,
            up_exps: Cow::Borrowed(up_raw),
            up_dtype,
            down_exps: Cow::Borrowed(down_raw),
            down_dtype,
            gate_inp_shexp: deq(&format!("{p}.ffn_gate_inp_shexp.weight"), b)?,
            shared,
        });
    }

    // ---- head mixer (output norm; down-only, no inject — §10.4) ----
    let head = HcMixWeights {
        gamma: deq("output_hc_norm.weight", hc_dim)?,
        down_inject: None,
        down: Some(deq("output_hc_down.weight", hc_dim * hc_lr)?),
        up: deq("output_hc_up.weight", hc_lr * hc_dim)?,
    };

    // ---- tier-T tables (borrowed from the mmaps) ----
    let any_ple = layers.iter().any(|l| l.is_ple);
    let token_embd_raw = Some(Cow::Borrowed(need("token_embd.weight")?.0));
    let ple_table_raw = if any_ple {
        // Rows = Σ head_vocab_sizes + 498 converter-reserved (stage-2 note:
        // cross-check must be ≤, the file carries padding beyond the heads).
        let ple_rows = cfg.ple_head_vocab_sizes.iter().sum::<u64>() + 498;
        check(
            "per_layer_token_embd.weight",
            &[cfg.embed_dim_per_layer_input, ple_rows as usize],
        )?;
        Some(Cow::Borrowed(need("per_layer_token_embd.weight")?.0))
    } else {
        None
    };
    let ple_cfg = if any_ple {
        Some(PleConfig::from_qwen4exp_config(&cfg).map_err(|e| load_err("ple config", e))?)
    } else {
        None
    };

    // ---- lm_head: output.weight Q6_K → tier-D f32 (~2 GB at real dims) ----
    let output_w = Some(deq("output.weight", b * cfg.vocab_size)?);

    // Stage 6b-iii: budgeted expert-slab cache, opt-in via env (MB). Absent
    // or 0 → no cache (direct dequant per call; bit-identical either way).
    let expert_cache = std::env::var("PESTI_Q4_EXPERT_CACHE_MB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|mb| *mb > 0)
        .map(|mb| ExpertSlabCache::new(mb.saturating_mul(1 << 20)));

    let model = Qwen4ExpModel {
        cfg,
        layers,
        head,
        gdn_dims,
        token_embd_raw,
        ple_table_raw,
        ple_cfg,
        output_w,
        expert_cache,
    };
    model.validate()?;
    Ok(model)
}
