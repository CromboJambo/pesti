# qwen2-bpe

Pure-Rust byte-level BPE tokenizer for the Qwen2 vocabulary. No C dependencies,
no build scripts — just the merge tables and regex pre-tokenizer in Rust.

Powers the `rust-tokenizer` feature of `pesti-runner`; also usable standalone.

Part of the [PESTI workspace](https://github.com/CromboJambo/pesti). MIT licensed.