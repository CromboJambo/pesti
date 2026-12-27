//! F-7 empirical verification: delta decode kernel capacity guard.
//!
//! `ptx/fused_decode_attention_delta.ptx` allocates fixed 512-float shared
//! arrays (scores/weights/suffix_w); launching with seq_len > 512 writes past
//! the shared allocation into adjacent state (conformance register F-7,
//! fixed 2026-12-27).
//!
//! This example verifies the launcher-guard layer of the fix on real CUDA:
//! `DeltaFusedDecodeAttentionKernel::launch` must reject seq_len > MAX_SEQ_LEN
//! with a descriptive error BEFORE any device interaction — dummy pointers are
//! safe because the guard is launch()'s first statement.
//!
//! Not covered here (by design):
//! - The dispatch routing cap (`start_pos + 1 <= MAX_SEQ_LEN` in dispatch.rs)
//!   is a one-line condition verified by inspection. Exercising it end-to-end
//!   needs an implemented native generation entry, which does not exist today:
//!   Runtime::generate_rust is a silent-empty stub (register F-9) and the GGUF
//!   path (LlamaRunner / llama.cpp FFI) bypasses dispatch layers entirely.
//! - seq_len <= MAX_SEQ_LEN launches need real device buffers; those are
//!   covered by delta_attention_benchmark.rs, whose sweep caps at 512 — the
//!   PTX limit was informally known before MAX_SEQ_LEN made it explicit.
//!
//! Usage: cargo run --package pesti-runner --features cuda \
//!            --example verify_f7_delta_capacity_guard

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use cudarc::driver::CudaContext;
    use pesti_runner::kernel::fused_decode_attention_delta::{
        DeltaFusedDecodeAttentionKernel, build_delta_fused_decode_attention_kernel,
    };

    println!("=== F-7 delta decode capacity guard verification ===\n");

    // The constant must match the PTX shared-array layout (512 floats each).
    assert_eq!(
        DeltaFusedDecodeAttentionKernel::MAX_SEQ_LEN,
        512,
        "MAX_SEQ_LEN drifted from the PTX shared-array capacity"
    );
    println!(
        "MAX_SEQ_LEN = {} (matches PTX shared arrays)",
        DeltaFusedDecodeAttentionKernel::MAX_SEQ_LEN
    );

    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let kernel = build_delta_fused_decode_attention_kernel(context, stream)?;
    println!("delta decode kernel built on device 0\n");

    // Guard test: one past capacity must be rejected with a descriptive error.
    let over = kernel.launch(0, 0, 0, 0, 0, 1.0, 1.0, 0.125, 513, 64, 0);
    match over {
        Err(e) if e.contains("capacity exceeded") => {
            println!("✅ seq_len=513 rejected: {e}");
        }
        Ok(()) => {
            eprintln!("❌ seq_len=513 was ACCEPTED — guard missing or broken");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("❌ unexpected error (not the capacity guard): {e}");
            std::process::exit(1);
        }
    }

    // Sanity: far past capacity also rejected.
    let way_over = kernel.launch(0, 0, 0, 0, 0, 1.0, 1.0, 0.125, 4096, 64, 0);
    match way_over {
        Err(e) if e.contains("capacity exceeded") => {
            println!("✅ seq_len=4096 rejected: {e}");
        }
        Ok(()) => {
            eprintln!("❌ seq_len=4096 was ACCEPTED — guard missing or broken");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("❌ unexpected error (not the capacity guard): {e}");
            std::process::exit(1);
        }
    }

    println!("\n✅ F-7 launcher guard verified on device 0");
    Ok(())
}
