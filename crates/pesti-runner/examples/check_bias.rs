use pesti_runner::transformer::LlamaModel;
use std::error::Error;
use std::path::Path;

fn main() -> Result<(), Box<dyn Error>> {
    let model_path = Path::new("conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf");
    let mut model = LlamaModel::load_gguf(model_path)?;

    // Check layer 0 attention biases
    let layer0 = &model.layers[0];
    println!(
        "Layer 0 attn_q bias: {:?}",
        layer0
            .attention
            .wq
            .bias
            .as_ref()
            .map(|b| (b.len(), b.iter().take(5).cloned().collect::<Vec<_>>()))
    );
    println!(
        "Layer 0 attn_k bias: {:?}",
        layer0
            .attention
            .wk
            .bias
            .as_ref()
            .map(|b| (b.len(), b.iter().take(5).cloned().collect::<Vec<_>>()))
    );
    println!(
        "Layer 0 attn_v bias: {:?}",
        layer0
            .attention
            .wv
            .bias
            .as_ref()
            .map(|b| (b.len(), b.iter().take(5).cloned().collect::<Vec<_>>()))
    );
    println!(
        "Layer 0 attn_o bias: {:?}",
        layer0
            .attention
            .wo
            .bias
            .as_ref()
            .map(|b| (b.len(), b.iter().take(5).cloned().collect::<Vec<_>>()))
    );

    // Check if biases are all zeros
    if let Some(ref b) = layer0.attention.wq.bias {
        let non_zero = b.iter().filter(|&&v| v != 0.0).count();
        let max_val = b.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        println!(
            "attn_q bias: {} non-zero values, max abs = {}",
            non_zero, max_val
        );
    }

    Ok(())
}
