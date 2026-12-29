//! Split-GGUF conformance against a real model part set.
//!
//! Skipped unless the reference file exists (large local model, not in repo).
//! Set PESTI_SPLIT_GGUF to override the default path.
//!
//! Verified set: unsloth Qwen4-35B-A3B-GGUF/UD-Q2_K_XL (2 parts, 912 tensors,
//! part 2 carries the PLE table `per_layer_token_embd.weight [128×160003584]`
//! IQ4_NL declared only in the mini-header).

use std::path::PathBuf;

use pesti_gguf::split::parse_gguf_split;

fn reference_split_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("PESTI_SPLIT_GGUF") {
        let path = PathBuf::from(p);
        return path.exists().then_some(path);
    }
    let home = std::env::var("HOME").ok()?;
    let path =
        PathBuf::from(home).join("models/hf/hub/qwen4-35b-a3b-ud-q2-k-xl-00001-of-00002.gguf");
    path.exists().then_some(path)
}

#[test]
fn real_split_set_parses_and_resolves() {
    let Some(path) = reference_split_path() else {
        eprintln!("skipping: no reference split GGUF (set PESTI_SPLIT_GGUF)");
        return;
    };

    let split = parse_gguf_split(&path).expect("split set should parse");

    // Two segments, 912 merged tensors (911 in part 1 + 1 in part 2).
    assert_eq!(split.segments.len(), 2, "expected 2 parts");
    assert_eq!(split.header.tensors.len(), 912, "merged tensor count");
    assert_eq!(split.tensor_segments.len(), 912);

    // Part 2's PLE table resolves to segment 1 with the declared stored size.
    let ple_idx = split
        .header
        .tensors
        .iter()
        .position(|t| t.name == "per_layer_token_embd.weight")
        .expect("PLE tensor should be in merged list");
    assert_eq!(
        split.tensor_segments[ple_idx], 1,
        "PLE table lives in part 2"
    );
    let ple = &split.header.tensors[ple_idx];
    assert_eq!(ple.stored_size().unwrap(), 11_520_258_048);

    // Extraction works from both segments (boundary validation already ran
    // inside parse_gguf_split: every tensor fits its declaring part).
    let ple_seg = split.tensor_segment(ple_idx).unwrap();
    let ple_offset = split.tensor_file_offset(ple_idx).unwrap();
    let raw = pesti_gguf::parser::extract_tensor_bytes_from_path(
        &ple_seg.path,
        ple_offset,
        4096, // head only — full table is 10.7 GiB
    )
    .expect("PLE head extract");
    assert_eq!(raw.len(), 4096);

    // A part-1 tensor resolves to segment 0 and extracts.
    // (Real name per header dump: fused QKV+gate projection.)
    let qkv_idx = split
        .header
        .tensors
        .iter()
        .position(|t| t.name == "blk.0.attn_qkv_gate.weight")
        .expect("blk.0 attn_qkv_gate");
    assert_eq!(split.tensor_segments[qkv_idx], 0);
    let qkv_seg = split.tensor_segment(qkv_idx).unwrap();
    let qkv_offset = split.tensor_file_offset(qkv_idx).unwrap();
    let raw_qkv =
        pesti_gguf::parser::extract_tensor_bytes_from_path(&qkv_seg.path, qkv_offset, 1024)
            .expect("qkv head extract");
    assert_eq!(raw_qkv.len(), 1024);

    eprintln!(
        "✓ split set OK: {} tensors across {} segments (PLE @ seg {}, offset {})",
        split.header.tensors.len(),
        split.segments.len(),
        ple_idx,
        ple_offset
    );
}
