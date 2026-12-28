//! Stage 4e-iii bisect probe: dump pesti's raw token embeddings for the
//! conformance token sequence, for comparison against master's
//! hc_stream_mean(hc_init) layer-0 tap (== raw embedding).
//!
//! Run: cargo run -p pesti-runner --example qwen4exp_embed_probe -- \
//!      <gguf> <out.bin>
//! Out format: u32 n_tokens, then [tok][n_embd] f32 LE.

use pesti_runner::transformer::qwen4exp_gguf::load_qwen4exp_model;

const TOKENS: [u32; 6] = [11, 2083, 198, 752, 304, 617];

fn main() {
    let mut args = std::env::args().skip(1);
    let gguf = args
        .next()
        .expect("usage: qwen4exp_embed_probe <gguf> <out.bin>");
    let out = args
        .next()
        .expect("usage: qwen4exp_embed_probe <gguf> <out.bin>");

    let model = load_qwen4exp_model(std::path::Path::new(&gguf)).expect("load model");
    let n_embd = model.cfg.n_embd;

    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(&(TOKENS.len() as u32).to_le_bytes());
    for &tok in &TOKENS {
        let e = model.embed_token(tok as i64).expect("embed_token");
        assert_eq!(e.len(), n_embd, "embedding width");
        let norm: f32 = e.iter().map(|x| x * x).sum::<f32>().sqrt();
        println!(
            "tok {tok}: |e|={norm:.6} first4=[{:.6} {:.6} {:.6} {:.6}]",
            e[0], e[1], e[2], e[3]
        );
        for x in &e {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    std::fs::write(&out, &buf).expect("write out");
    println!("wrote {out} ({} bytes)", buf.len());
}
