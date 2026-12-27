//! Round-trip conformance (F-10): tile decoding vs whole-tensor decoding on
//! REAL GGUF bytes from the conformance corpus / local model cache.
//!
//! The golden-vector test (`k_quant_golden.rs`) gates decode *formulas* against
//! an independent numpy transcription. This test gates *indexing*: for real
//! tensor payloads, every window decoded via `tile_dequant::*_tile` (flat
//! offsets, mid-superblock starts included) must equal the corresponding slice
//! of an independent whole-tensor decode — the loader's canonical block
//! decoders (K-family) or `dequantize::dequantize_q8_0_ggml` (legacy), i.e.
//! the same code the f32 load path uses, empirically validated by FFI text
//! agreement.
//!
//! Note: the corpus 0.5B file is a custom mixed conversion (attn_q/k/output
//! Q5_0, attn_v Q8_0, ffn_down Q6_K); the 1.5B coder file is standard Q4_K_M.
//! Probes match on (name, dtype), so each model exercises whatever it has.
//! Q5_0 has no tile path and is not wired into `apply_quantized_weights` —
//! out of F-10 scope, deliberately unprobed.
//!
//! Skips gracefully when no model is present.

use std::path::PathBuf;

use pesti_gguf::{GgufDtype, extract_tensor_bytes_from_path, parse_gguf};
use pesti_runner::dequantize::dequantize_q8_0_ggml;
use pesti_runner::gguf_weight_loader::{dequantize_q4_k_blocks, dequantize_q6_k_blocks};
use pesti_runner::tile_dequant::{
    dequantize_q4_k_tile, dequantize_q6_k_tile, dequantize_q8_0_tile,
};

fn candidate_models() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("PESTI_TILE_CONFORMANCE_MODEL") {
        v.push(PathBuf::from(p));
    }
    // Repo conformance corpus (relative to this crate's manifest).
    v.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf"),
    );
    // Standard Q4_K_M conversion (same default as examples/benchmark_native_vs_ffi.rs).
    v.push(PathBuf::from(
        "/home/crombo/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct-GGUF/snapshots/f86cb2c1fa58255f8052cc32aeede1b7482d4361/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
    ));
    v
}

/// (tensor name, expected dtype) pairs probed when present in a candidate file.
const PROBES: &[(&str, GgufDtype)] = &[
    ("blk.0.attn_q.weight", GgufDtype::Q4_K), // standard Q4_K_M
    ("blk.0.attn_v.weight", GgufDtype::Q6_K), // standard Q4_K_M promotion
    ("blk.0.ffn_down.weight", GgufDtype::Q6_K),
    ("blk.0.attn_v.weight", GgufDtype::Q8_0), // corpus 0.5B mixed conversion
];

/// Decode the whole tensor with an implementation independent of tile_dequant.
fn whole_tensor_oracle(dtype: GgufDtype, raw: &[u8], elems: usize) -> Vec<f32> {
    match dtype {
        GgufDtype::Q4_K => dequantize_q4_k_blocks(raw, 0, elems.div_ceil(256)).unwrap(),
        GgufDtype::Q6_K => dequantize_q6_k_blocks(raw, 0, elems.div_ceil(256)).unwrap(),
        GgufDtype::Q8_0 => dequantize_q8_0_ggml(raw, elems).unwrap(),
        other => panic!("unhandled probe dtype {other:?}"),
    }
}

fn tile_window(dtype: GgufDtype, raw: &[u8], start: usize, len: usize) -> Vec<f32> {
    match dtype {
        GgufDtype::Q4_K => dequantize_q4_k_tile(raw, start, len),
        GgufDtype::Q6_K => dequantize_q6_k_tile(raw, start, len),
        GgufDtype::Q8_0 => dequantize_q8_0_tile(raw, start, len),
        _ => unreachable!(),
    }
    .unwrap()
}

#[test]
fn tile_windows_match_whole_tensor_on_real_gguf() {
    let models: Vec<PathBuf> = candidate_models()
        .into_iter()
        .filter(|p| p.exists())
        .collect();
    if models.is_empty() {
        eprintln!("skip: no conformance GGUF found (set PESTI_TILE_CONFORMANCE_MODEL)");
        return;
    }

    let mut probed = 0usize;
    for model in &models {
        let header = parse_gguf(model).unwrap_or_else(|e| panic!("parse {}: {e}", model.display()));
        for &(name, expect_dtype) in PROBES {
            let Some(t) = header.tensors.iter().find(|t| t.name == name) else {
                continue;
            };
            if GgufDtype::from_u32(t.dtype) != expect_dtype {
                continue; // different mix in this file; another probe may match
            }
            probed += 1;

            let raw = extract_tensor_bytes_from_path(
                model,
                header.data_section_start + t.offset,
                t.stored_size().expect("stored_size") as usize,
            )
            .unwrap_or_else(|e| panic!("extract {name}: {e}"));
            let elems = t.element_count() as usize;
            let in_features = t.shape[0] as usize; // ne0-first: fastest-varying dim
            let oracle = whole_tensor_oracle(expect_dtype, &raw, elems);
            assert!(
                oracle.len() >= elems,
                "{name}: oracle shorter than element count"
            );

            // Windows: aligned start, mid-superblock/mid-block starts, a
            // boundary-crossing window, row-1 start (in_features % block_elems
            // != 0 for Qwen2.5-0.5B hidden=896 → rows begin mid-superblock),
            // and the tensor tail.
            let mut windows: Vec<(usize, usize)> = vec![
                (0, elems.min(512)),
                (64, elems.saturating_sub(64).min(448)),
                (200, elems.saturating_sub(200).min(300)), // crosses block boundary
            ];
            if elems > in_features + 256 {
                windows.push((in_features, 384)); // exact row-1 start
            }
            if elems >= 512 {
                windows.push((elems - 512, 512)); // tail
            }

            for &(start, len) in &windows {
                if len == 0 || start + len > elems {
                    continue;
                }
                let tile = tile_window(expect_dtype, &raw, start, len);
                assert_eq!(tile.len(), len, "{name} tile({start},{len}) length");
                for (i, (&g, &e)) in tile.iter().zip(&oracle[start..start + len]).enumerate() {
                    assert!(
                        (g - e).abs() <= 1e-6 * e.abs().max(1.0),
                        "{name} elem {start}+{i}: tile={g} oracle={e}"
                    );
                }
            }
            eprintln!(
                "ok {} :: {name} ({:?}): {} windows verified (elems={elems})",
                model
                    .file_name()
                    .unwrap_or(model.as_os_str())
                    .to_string_lossy(),
                expect_dtype,
                windows.len()
            );
        }
    }

    assert!(
        probed > 0,
        "no probe tensors matched in any candidate model"
    );
}
