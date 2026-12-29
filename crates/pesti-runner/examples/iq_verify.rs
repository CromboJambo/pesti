//! IQ dequant verification + memory-budget tool (stage 0b/0c).
//!
//! Modes:
//!   scan:    list every IQ-family tensor in a (possibly split) GGUF with its
//!            segment, offset and total block count.
//!   budget:  aggregate the eager-f32-materialization memory budget — per-dtype
//!            histogram plus expert/table/dense class totals (stored vs f32).
//!            Answers "can `load_gguf_weights` materialize this file?" with real
//!            numbers instead of an OOM surprise.
//!   extract: dump the first `n_blocks` raw blocks of the first tensor whose
//!            name contains <substr> to `<prefix>.raw`, decode them with the
//!            pure-Rust iq_dequant kernels, and write f32-LE output to
//!            `<prefix>.f32`. The C reference harness (llama.cpp master) can be
//!            run on the same `.raw` file for a bit-exact comparison:
//!              ./iq_ref_bin <prefix>.raw <block_bytes> <n_blocks> <fmt> > ref.f32
//!              cmp <prefix>.f32 ref.f32
//!
//! Usage:
//!   cargo run -p pesti-runner --release --example iq_verify -- <gguf> --scan
//!   cargo run -p pesti-runner --release --example iq_verify -- <gguf> --budget
//!   cargo run -p pesti-runner --release --example iq_verify -- <gguf> <substr> <n_blocks> <prefix>

use pesti_gguf::split::{SplitGguf, parse_gguf_split};
use pesti_gguf::types::GgufDtype;
use pesti_runner::iq_dequant;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// (block_bytes, elements_per_block, harness fmt name) per IQ dtype.
fn iq_layout(dtype: u32) -> Option<(usize, usize, &'static str)> {
    match GgufDtype::from_u32(dtype) {
        GgufDtype::IQ3_XXS => Some((iq_dequant::IQ3_XXS_BLOCK_BYTES, 256, "iq3_xxs")),
        GgufDtype::IQ3_S => Some((iq_dequant::IQ3_S_BLOCK_BYTES, 256, "iq3_s")),
        GgufDtype::IQ4_XS => Some((iq_dequant::IQ4_XS_BLOCK_BYTES, 256, "iq4_xs")),
        GgufDtype::IQ4_NL => Some((iq_dequant::IQ4_NL_BLOCK_BYTES, 32, "iq4_nl")),
        _ => None,
    }
}

fn decode(dtype: u32, raw: &[u8]) -> Result<Vec<f32>, String> {
    match GgufDtype::from_u32(dtype) {
        GgufDtype::IQ3_XXS => iq_dequant::dequantize_iq3_xxs(raw).map_err(|e| e.to_string()),
        GgufDtype::IQ3_S => iq_dequant::dequantize_iq3_s(raw).map_err(|e| e.to_string()),
        GgufDtype::IQ4_XS => iq_dequant::dequantize_iq4_xs(raw).map_err(|e| e.to_string()),
        GgufDtype::IQ4_NL => iq_dequant::dequantize_iq4_nl(raw).map_err(|e| e.to_string()),
        other => Err(format!("not an IQ dtype: {:?}", other)),
    }
}

enum Mode {
    Scan(String),
    Budget(String),
    Extract {
        path: String,
        substr: String,
        n_blocks: usize,
        prefix: String,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = match args.as_slice() {
        [path, flag] if flag == "--scan" => Mode::Scan(path.clone()),
        [path, flag] if flag == "--budget" => Mode::Budget(path.clone()),
        [path, substr, nb, prefix] => Mode::Extract {
            path: path.clone(),
            substr: substr.clone(),
            n_blocks: nb.parse()?,
            prefix: prefix.clone(),
        },
        _ => {
            eprintln!(
                "usage: iq_verify <gguf> --scan | --budget | <substr> <n_blocks> <out_prefix>"
            );
            std::process::exit(2);
        }
    };

    let gguf_path = match &mode {
        Mode::Scan(p) | Mode::Budget(p) => p.as_str(),
        Mode::Extract { path, .. } => path.as_str(),
    };
    let split = parse_gguf_split(Path::new(gguf_path))?;
    println!(
        "file: {} ({} segment(s), {} tensor(s) declared)",
        gguf_path,
        split.segments.len(),
        split.header.tensors.len()
    );

    if let Mode::Budget(_) = mode {
        budget(&split)?;
        return Ok(());
    }

    // Scan mode: inventory every IQ tensor.
    if let Mode::Scan(_) = mode {
        for (i, t) in split.header.tensors.iter().enumerate() {
            if let Some((bsz, epb, fmt)) = iq_layout(t.dtype) {
                let seg = split.tensor_segments[i];
                let off = split.tensor_file_offset(i)?;
                let n_blocks = t.stored_size()? as usize / bsz;
                println!(
                    "{:<48} dtype={:<2} fmt={:<8} block={}B elem/blk={} seg={} off={} blocks={} elems={}",
                    t.name,
                    t.dtype,
                    fmt,
                    bsz,
                    epb,
                    seg,
                    off,
                    n_blocks,
                    n_blocks * epb
                );
            }
        }
        return Ok(());
    }

    // Extract mode: first tensor whose name contains substr.
    let Mode::Extract {
        substr,
        n_blocks,
        prefix,
        ..
    } = mode
    else {
        unreachable!()
    };
    let idx = split
        .header
        .tensors
        .iter()
        .position(|t| t.name.contains(&substr))
        .ok_or_else(|| format!("no tensor matching '{substr}'"))?;
    let tensor = &split.header.tensors[idx];
    let (bsz, epb, fmt) = iq_layout(tensor.dtype).ok_or("tensor is not IQ dtype")?;
    let off = split.tensor_file_offset(idx)?;
    let seg_path = &split.segments[split.tensor_segments[idx] as usize].path;

    let raw_len = n_blocks * bsz;
    let mut f = File::open(seg_path)?;
    f.seek(SeekFrom::Start(off))?;
    let mut raw = vec![0u8; raw_len];
    f.read_exact(&mut raw)?;

    let y = decode(tensor.dtype, &raw)?;
    assert_eq!(y.len(), n_blocks * epb);

    let raw_path = format!("{prefix}.raw");
    let f32_path = format!("{prefix}.f32");
    File::create(&raw_path)?.write_all(&raw)?;
    let mut out = Vec::with_capacity(y.len() * 4);
    for v in &y {
        out.extend_from_slice(&v.to_le_bytes());
    }
    File::create(&f32_path)?.write_all(&out)?;

    println!(
        "tensor={} dtype={} fmt={} seg_blocks={} elems={} -> {} + {}",
        tensor.name,
        tensor.dtype,
        fmt,
        n_blocks,
        y.len(),
        raw_path,
        f32_path
    );
    Ok(())
}

/// Tensor class for budget aggregation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    /// Routed/shared MoE expert tensors (the streaming candidates).
    Expert,
    /// Large lookup tables: token embedding, PLE table, output head.
    Table,
    /// Everything else (attention, ssm, hc, norms, router): dense weights.
    Dense,
}

fn classify(name: &str) -> Class {
    if name.contains("_exps") {
        Class::Expert
    } else if name.contains("token_embd") || name == "output.weight" {
        Class::Table
    } else {
        Class::Dense
    }
}

const GB: f64 = 1e9;

fn budget(split: &SplitGguf) -> Result<(), Box<dyn std::error::Error>> {
    // (count, stored_bytes, f32_bytes)
    let mut by_dtype: BTreeMap<&'static str, (u64, u64, u64)> = BTreeMap::new();
    let mut by_class: [(u64, u64, u64); 3] = [(0, 0, 0); 3];
    let mut total_stored = 0u64;
    let mut total_f32 = 0u64;

    for t in &split.header.tensors {
        let elems = t.element_count();
        let stored = t.stored_size()?;
        let f32_bytes = elems * 4;
        let dtype_name = GgufDtype::from_u32(t.dtype).name();
        let e = by_dtype.entry(dtype_name).or_insert((0, 0, 0));
        e.0 += 1;
        e.1 += stored;
        e.2 += f32_bytes;

        let c = match classify(&t.name) {
            Class::Expert => 0,
            Class::Table => 1,
            Class::Dense => 2,
        };
        by_class[c].0 += 1;
        by_class[c].1 += stored;
        by_class[c].2 += f32_bytes;
        total_stored += stored;
        total_f32 += f32_bytes;
    }

    println!("\n== dtype histogram (stored = on-disk bytes, f32 = eager materialization) ==");
    println!(
        "{:<10} {:>7} {:>12} {:>12}",
        "dtype", "count", "stored_GB", "f32_GB"
    );
    for (name, (count, stored, f32b)) in &by_dtype {
        println!(
            "{:<10} {:>7} {:>12.2} {:>12.2}",
            name,
            count,
            *stored as f64 / GB,
            *f32b as f64 / GB
        );
    }

    println!("\n== class totals ==");
    println!(
        "{:<10} {:>7} {:>12} {:>12}",
        "class", "tensors", "stored_GB", "f32_GB"
    );
    for (label, row) in [
        ("experts", by_class[0]),
        ("tables", by_class[1]),
        ("dense", by_class[2]),
    ] {
        println!(
            "{:<10} {:>7} {:>12.2} {:>12.2}",
            label,
            row.0,
            row.1 as f64 / GB,
            row.2 as f64 / GB
        );
    }
    println!(
        "{:<10} {:>7} {:>12.2} {:>12.2}",
        "TOTAL",
        split.header.tensors.len(),
        total_stored as f64 / GB,
        total_f32 as f64 / GB
    );

    println!(
        "\neager f32 materialization estimate: {:.1} GB \
         (load_gguf_weights today; experts+tables must stream/stay-quantized \
         to fit anything short of datacenter RAM)",
        total_f32 as f64 / GB
    );
    Ok(())
}
