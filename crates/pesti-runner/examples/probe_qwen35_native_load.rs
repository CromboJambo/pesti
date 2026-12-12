//! Probe: load Qwen3.5-4B (arch=qwen35) through the NATIVE Rust path.
//!
//! Verifies Stage 1 config fixes (head_dim=256, ffn=9216, MTP exclusion) and
//! reports exactly where `LlamaModel::from_gguf_weights` succeeds or fails.
//! Usage: cargo run -p pesti-runner --example probe_qwen35_native_load -- <path.gguf>

use pesti_runner::gguf_weight_loader::load_gguf_weights;
use pesti_runner::transformer::model::{LlamaConfig, LlamaModel};
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = PathBuf::from(
        args.get(1).cloned().unwrap_or_else(|| {
            "/home/crombo/models/hf/hub/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/Qwen3.5-4B-UD-Q4_K_XL.gguf".to_string()
        }),
    );
    println!("== native load probe: {} ==", path.display());

    // 1. Config from header (cheap — no weight dequantization).
    let weights = match load_gguf_weights(&path) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("FAIL load_gguf_weights: {e}");
            std::process::exit(1);
        }
    };
    println!("weights loaded: {} tensors", weights.tensors.len());

    let config = match LlamaConfig::from_gguf_header(&weights.header) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("FAIL from_gguf_header: {e}");
            std::process::exit(1);
        }
    };
    println!("arch            = {:?}", config.arch);
    println!(
        "num_layers      = {} (expect 32: 33 - 1 MTP)",
        config.num_layers
    );
    println!("embed_dim       = {} (expect 2560)", config.embed_dim);
    println!(
        "head_dim        = {} (expect 256 from attention.key_length)",
        config.head_dim
    );
    println!(
        "num_heads/kv    = {}/{}",
        config.num_heads, config.num_kv_heads
    );
    println!(
        "intermediate    = {} (expect 9216)",
        config.intermediate_dim
    );
    println!("max_seq_len     = {}", config.max_seq_len);
    println!("rope_base       = {}", config.rope_base);
    if let Some(dn) = &config.delta_net_config {
        println!(
            "delta_net_config: n_qk_heads={} n_v_heads={} d_head={} d_state={} eps={}",
            dn.n_qk_heads, dn.n_v_heads, dn.d_head, dn.d_state, dn.eps
        );
    } else {
        println!("delta_net_config: NONE (unexpected for qwen35)");
    }
    if let Some(pat) = &config.recurrent_layers {
        let n_rec = pat.iter().filter(|&&b| b).count();
        println!(
            "recurrent pattern: {} recurrent / {} total",
            n_rec,
            pat.len()
        );
    }

    // 2. Key tensor shapes/dtypes as the loader sees them.
    for name in [
        "blk.0.attn_qkv.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_norm.weight",
        "blk.0.ssm_out.weight",
        "blk.3.attn_q.weight",
    ] {
        let shape = weights.tensor_full_shape(name);
        let dtype = weights.tensor_dtype(name).unwrap_or("?".into());
        let present = weights.tensors.get(name).map(|d| d.len()).unwrap_or(0);
        println!("tensor {name}: shape={shape:?} dtype={dtype} bytes={present}");
    }

    // 3. Full weight load — the real gate.
    match LlamaModel::from_gguf_weights(weights) {
        Ok(model) => {
            println!("OK from_gguf_weights: {} layers built", model.layers.len());
        }
        Err(e) => {
            eprintln!("FAIL from_gguf_weights: {e}");
            std::process::exit(1);
        }
    }
}
