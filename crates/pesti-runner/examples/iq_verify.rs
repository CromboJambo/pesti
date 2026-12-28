//! IQ dequant verification tool (stage 0b).
//!
//! Two modes:
//!   scan:    list every IQ-family tensor in a (possibly split) GGUF with its
//!            segment, offset and total block count.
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
//!   cargo run -p pesti-runner --release --example iq_verify -- <gguf> <substr> <n_blocks> <prefix>

use pesti_gguf::split::parse_gguf_split;
use pesti_runner::iq_dequant;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// (block_bytes, elements_per_block, harness fmt name) per IQ dtype.
fn iq_layout(dtype: u32) -> Option<(usize, usize, &'static str)> {
    use pesti_gguf::types::GgufDtype;
    match GgufDtype::from_u32(dtype) {
        GgufDtype::IQ3_XXS => Some((iq_dequant::IQ3_XXS_BLOCK_BYTES, 256, "iq3_xxs")),
        GgufDtype::IQ3_S => Some((iq_dequant::IQ3_S_BLOCK_BYTES, 256, "iq3_s")),
        GgufDtype::IQ4_XS => Some((iq_dequant::IQ4_XS_BLOCK_BYTES, 256, "iq4_xs")),
        GgufDtype::IQ4_NL => Some((iq_dequant::IQ4_NL_BLOCK_BYTES, 32, "iq4_nl")),
        _ => None,
    }
}

fn decode(dtype: u32, raw: &[u8]) -> Result<Vec<f32>, String> {
    use pesti_gguf::types::GgufDtype;
    match GgufDtype::from_u32(dtype) {
        GgufDtype::IQ3_XXS => iq_dequant::dequantize_iq3_xxs(raw).map_err(|e| e.to_string()),
        GgufDtype::IQ3_S => iq_dequant::dequantize_iq3_s(raw).map_err(|e| e.to_string()),
        GgufDtype::IQ4_XS => iq_dequant::dequantize_iq4_xs(raw).map_err(|e| e.to_string()),
        GgufDtype::IQ4_NL => iq_dequant::dequantize_iq4_nl(raw).map_err(|e| e.to_string()),
        other => Err(format!("not an IQ dtype: {:?}", other)),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (gguf_path, substr, n_blocks, prefix) = match args.as_slice() {
        [path, flag] if flag == "--scan" => (path.clone(), None::<String>, 0usize, String::new()),
        [path, substr, nb, prefix] => (
            path.clone(),
            Some(substr.clone()),
            nb.parse()?,
            prefix.clone(),
        ),
        _ => {
            eprintln!("usage: iq_verify <gguf> --scan | <substr> <n_blocks> <out_prefix>");
            std::process::exit(2);
        }
    };

    let split = parse_gguf_split(Path::new(&gguf_path))?;
    println!(
        "file: {} ({} segment(s), {} tensor(s) declared)",
        gguf_path,
        split.segments.len(),
        split.header.tensors.len()
    );

    // Scan mode: inventory every IQ tensor.
    if substr.is_none() {
        for (i, t) in split.header.tensors.iter().enumerate() {
            if let Some((bsz, epb, fmt)) = iq_layout(t.dtype) {
                let seg = split.tensor_segments[i];
                let off = split.tensor_file_offset(i)?;
                let n_blocks = t.stored_size()? as usize / bsz;
                println!(
                    "{:<48} dtype={:<2} fmt={:<8} block={}B elem/blk={} seg={} off={} blocks={} elems={}",
                    t.name, t.dtype, fmt, bsz, epb, seg, off, n_blocks, n_blocks * epb
                );
            }
        }
        return Ok(());
    }

    // Extract mode: first tensor whose name contains substr.
    let substr = substr.unwrap();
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
