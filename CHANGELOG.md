# Changelog

## [0.1.17] - 2026-12-31

### Changed
- Bump version to 0.1.17

### Added
- Mark CONTINUOUS-BATCHING-SPEC On-Hold with stalled annotation
- chore(conformance): lock re-resolved against published registry versions (runner 0.1.15, gguf 0.2.6)
- fix(publish): unblock server/jev-training/conformance for crates.io


### Bug Fixes

* **publish:** unblock server/jev-training/conformance for crates.io ([34a077b](https://github.com/CromboJambo/pesti/commit/34a077b496caed4b370bdccb75cb80cd7a5a854a))

## [0.1.16](https://github.com/CromboJambo/pesti/compare/v0.1.15...v0.1.16) (2026-12-29)


### Bug Fixes

* **manifests:** inherited license/repository on publish-target crates ([5aaf6ee](https://github.com/CromboJambo/pesti/commit/5aaf6eef35c4e84f7de32318a2e8125170a1b550))

## [0.1.15](https://github.com/CromboJambo/pesti/compare/v0.1.14...v0.1.15) (2026-12-29)

## [0.1.14](https://github.com/CromboJambo/pesti/compare/v0.1.13...v0.1.14) (2026-12-29)

## [0.1.13](https://github.com/CromboJambo/pesti/compare/v0.1.12...v0.1.13) (2026-12-29)

## [0.1.12](https://github.com/CromboJambo/pesti/compare/v0.1.11...v0.1.12) (2026-12-29)

## [0.1.11](https://github.com/CromboJambo/pesti/compare/v0.1.10...v0.1.11) (2026-12-29)

## [0.1.10](https://github.com/CromboJambo/pesti/compare/v0.1.9...v0.1.10) (2026-12-29)

## [0.1.9](https://github.com/CromboJambo/pesti/compare/v0.1.8...v0.1.9) (2026-12-29)

## [0.1.8](https://github.com/CromboJambo/pesti/compare/v0.1.7...v0.1.8) (2026-12-29)

## [0.1.7](https://github.com/CromboJambo/pesti/compare/v0.1.6...v0.1.7) (2026-12-29)


### Bug Fixes

* **lints:** cfg-gate cuda-only code paths — no-cuda build 17 warnings → 0 ([f3bb1d3](https://github.com/CromboJambo/pesti/commit/f3bb1d3a0fcde28dcd061d2f38792df5e9f3b853))

## [0.1.6](https://github.com/CromboJambo/pesti/compare/v0.1.5...v0.1.6) (2026-12-29)

## [0.1.5](https://github.com/CromboJambo/pesti/compare/v0.1.0-pesti-structural-tokenizer...v0.1.5) (2026-12-29)


### Bug Fixes

* add missing .gitmodules for pesti-gguf-standalone submodule ([8d3ff44](https://github.com/CromboJambo/pesti/commit/8d3ff44f4dbc215a714fc21aac58c6c764e8ef30))
* add missing SeedableRng import to benchmark example ([d87db73](https://github.com/CromboJambo/pesti/commit/d87db73f78a21f79dce4bbb720a1e4ac193dcbdb))
* address CodeQL and Dependabot findings ([78820ba](https://github.com/CromboJambo/pesti/commit/78820ba92206b181b922f9f8204bcc502d2780b0))
* **benchmark:** resolve borrow checker errors in tokenizer references ([7ca73eb](https://github.com/CromboJambo/pesti/commit/7ca73eb9ec6727eccdb61c498257dc3ad49ecc8a))
* **benchmark:** UTF-8 safe slice + tracing init for GPU debug ([10f76cf](https://github.com/CromboJambo/pesti/commit/10f76cfd9ade6ba4e777ca4f963c7281477009a2))
* **build:** add -fpermissive for llama-cpp-sys-2 C++ build ([1cf9f4f](https://github.com/CromboJambo/pesti/commit/1cf9f4fbc9130dfd13b4b666200de55bcdbf6a81))
* **build:** feature-gate CUDA-specific code paths ([c650829](https://github.com/CromboJambo/pesti/commit/c650829d0736d97b605501e62ed924c4ed7f0a67))
* **candle_bridge:** include shape in weight cache key to prevent cross-layer collisions ([d21298f](https://github.com/CromboJambo/pesti/commit/d21298f3d7516e95886249b3cf0d4cf63d0bbaa0))
* **ci:** install CUDA toolkit on runner for cudarc build script ([d674148](https://github.com/CromboJambo/pesti/commit/d6741485cbccc8670b862ad9e88398c759df327d))
* **ci:** set CUDA_COMPUTE_CAP for candle-kernels on CI runners ([47931cb](https://github.com/CromboJambo/pesti/commit/47931cbe3002157810eb7ea754761642b0b6559e))
* **ci:** use ubuntu2204 CUDA repo URL for GitHub runners ([e9b3485](https://github.com/CromboJambo/pesti/commit/e9b348574a611a5d270f55976a394b7ca91d0df1))
* **cli:** update run_diagnostics to match current pesti-runner API ([db8f9d6](https://github.com/CromboJambo/pesti/commit/db8f9d62839c6e449dd767bc786d1d014a6128e0))
* complete LlamaModel initializations in model.rs ([2edb93a](https://github.com/CromboJambo/pesti/commit/2edb93a50d1cf65d887b4abce22b2685923ce5e6))
* compute rope_embeddings directly in f16 to avoid GPU dtype conversion ([2d87f53](https://github.com/CromboJambo/pesti/commit/2d87f53721d10581bb761b055b9863c33f1a472c))
* compute rope_embeddings in pure Rust to avoid PTX version incompatibility ([f9a0226](https://github.com/CromboJambo/pesti/commit/f9a0226fde314de585a58411eecc755caf9f4be5))
* **conformance:** gate candle-core cuda behind pesti-runner cuda feature ([bbfd62c](https://github.com/CromboJambo/pesti/commit/bbfd62c9451258bb4074877194823a77ba201fb4))
* correct token embedding out_features dimension for Qwen2/Qwen3 ([60c8a2f](https://github.com/CromboJambo/pesti/commit/60c8a2fa4d1341b6f493ea63d64cb89494a4e909))
* **cuda:** apply bias in GpuLinearLayer + causal mask position 0 fix ([24ac339](https://github.com/CromboJambo/pesti/commit/24ac33934f7c18104e476b2e931071e4f9aa8665))
* **cuda:** correct cuBLAS GEMM transpose/layout for row-major data ([e9dce09](https://github.com/CromboJambo/pesti/commit/e9dce097be721e5e0fd3cb18ebda01d0af7079e8))
* **cuda:** correct PTX syntax and target arch for RTX 3070 Ti (sm_86) ([58c4052](https://github.com/CromboJambo/pesti/commit/58c405212671f1ecfb239b0bc0673ff78691281c))
* **cuda:** handle HybridBlock enum in all dispatch layer access paths ([2f20b08](https://github.com/CromboJambo/pesti/commit/2f20b088d355dde2f060b6b345a3f9309729d016))
* **cuda:** handle HybridBlock enum in init_gpu_decode_session ([b20ac87](https://github.com/CromboJambo/pesti/commit/b20ac87a43821eb6c64947989b463c2d5253844f))
* **deltanet:** correct conv buffer size and shift range ([fbc2a7b](https://github.com/CromboJambo/pesti/commit/fbc2a7b5c1ee732d4dd95d84cc6764bebd764553))
* derive Eq for CacheKey ([bf08c79](https://github.com/CromboJambo/pesti/commit/bf08c795188b387760c258929f77e21ace57c7e8))
* **diagnostics:** correct spectral drift detector baseline logic ([91a0fe9](https://github.com/CromboJambo/pesti/commit/91a0fe9d4f929e4e7763f6617753a56462b129a8))
* **diagnostics:** force-enable profiler in diagnose_attention ([ec23662](https://github.com/CromboJambo/pesti/commit/ec236625267ef3c9525768be2998aa2c5e5b9497))
* **diagnostics:** spectral matrix products used elementwise * instead of .dot() ([0ad8fb8](https://github.com/CromboJambo/pesti/commit/0ad8fb8d89457df8ea6e5cd24121a31661ab5dfc))
* **dispatch:** use f32 weights directly in LinearDispatch, skip f16 round-trip ([50f02bb](https://github.com/CromboJambo/pesti/commit/50f02bbec32aee5510a0e6182fc0dd636d6643f0))
* downgrade rope PTX to .version 8.7 for CUDA driver compatibility ([0422967](https://github.com/CromboJambo/pesti/commit/042296736a3e6589cf641d1f46932485a70172c2))
* **embeddings:** remove unused cross-project path dependency ([37c06d1](https://github.com/CromboJambo/pesti/commit/37c06d1a9bdd6f08020a595da335fa7287129f0d))
* **embeddings:** use forward_batch for transformer layer processing ([cb6e54a](https://github.com/CromboJambo/pesti/commit/cb6e54aeabfb18ef5f5b77773ae66a02b22f2c00))
* **examples:** repair spectral_profile against current spectral API ([8332460](https://github.com/CromboJambo/pesti/commit/83324602e47297bd20bb07c653b7a78228baa211))
* **gated-deltanet:** correct ssm_a decay encoding to match llama.cpp ([9c0d217](https://github.com/CromboJambo/pesti/commit/9c0d2175eacfc70fb183e617976d008ce3a51707))
* initialize output_weight_t_f16 in Model::new constructor ([8fc38e8](https://github.com/CromboJambo/pesti/commit/8fc38e8e87b5431ce6e606944abedf8e087cb5c7))
* llama-cpp-2 0.1.157 penalties() requires n_vocab arg ([4683544](https://github.com/CromboJambo/pesti/commit/46835448eef4a06d563750fe3a58784b48d6a03c))
* llama-cpp-2 v0.1.161 and rand 0.10 API compatibility ([6020442](https://github.com/CromboJambo/pesti/commit/6020442d901617804ab80247deda005306da5b1c))
* map weight cache error to RunnerError::Kernel ([ca0d8ea](https://github.com/CromboJambo/pesti/commit/ca0d8ea608576e0817ecc82732e934b2489c8718))
* **moe-ffn:** correct GGUF tensor layouts for MoE FFN forward pass ([2540051](https://github.com/CromboJambo/pesti/commit/2540051d96385c7a5c1099ab794882b0f0e9912c))
* override CUDARC_CUDA_VERSION for CUDA 13.5 compatibility ([6557a68](https://github.com/CromboJambo/pesti/commit/6557a681ae0b138bafb0f17656546f5489e53560))
* **pesti-jav-training:** correct constraint novelty calculation against selected embeddings ([8f18628](https://github.com/CromboJambo/pesti/commit/8f18628430ecaace795149d40f920bc9b0db4b3c))
* **pesti-mcp:** keep server alive with running.waiting().await ([4fd1186](https://github.com/CromboJambo/pesti/commit/4fd118660428817bfc8ffd647c4fc206becedb4e))
* **pesti-runner:** blocked GEMM overwrote C across k-tiles when beta=0 (F-1) ([1bf3e23](https://github.com/CromboJambo/pesti/commit/1bf3e2368335bcd93f06c944a94e1e44524c3c10))
* **pesti-runner:** cap delta decode routing at PTX shared-array capacity (F-7) ([bcf159a](https://github.com/CromboJambo/pesti/commit/bcf159a4fc61d2205cdc0bdd2847661c707215de))
* **pesti-runner:** correct multi-token sequence handling in TransformerLayer::forward ([ee2c1d7](https://github.com/CromboJambo/pesti/commit/ee2c1d7f22f4daa6bf7c76ee335fa28209968e2f))
* **pesti-runner:** CPU-only GEMM stub was a silent no-op (F-2) ([fb4ba27](https://github.com/CromboJambo/pesti/commit/fb4ba27344df072a009475d71ac24c1e1d34d918))
* **pesti-runner:** device-aware CUDA memory layer (F-6) — register complete 9/9 ([b803f9d](https://github.com/CromboJambo/pesti/commit/b803f9d61d821c8996563b2c156c45be32c0c8de))
* **pesti-runner:** F-10 — canonical K-quant GEMM live on real GGUF files ([a00af13](https://github.com/CromboJambo/pesti/commit/a00af13945e239d4a4105979685cfb522fe12aa0))
* **pesti-runner:** fail loudly on weight-tile dequant error instead of silent skip (F-8) ([10e9ca8](https://github.com/CromboJambo/pesti/commit/10e9ca878643e0c68f248a142f443655ccb634a9))
* **pesti-runner:** FFI generate() emitted N+1 tokens — off-by-one behind every A/B "divergence" ([c0483f9](https://github.com/CromboJambo/pesti/commit/c0483f917f3d38ddd6cd2826d83ef1c5c2bdd51c))
* **pesti-runner:** FFI prefill must chunk at n_batch — segfault on >512-token prompts ([e1e2272](https://github.com/CromboJambo/pesti/commit/e1e2272acdf168590a887926803ca7e5488e728f))
* **pesti-runner:** generate_rust fails loudly instead of silent-empty success (F-9) ([4868aa7](https://github.com/CromboJambo/pesti/commit/4868aa775b21120c2e31b7098d19b1fe0c271183))
* **pesti-runner:** harness char-boundary panic + remove DEBUG eprintln spam from decode() ([9f4adbc](https://github.com/CromboJambo/pesti/commit/9f4adbcf34a1857bdae801d194a89ec62c9d617a))
* **pesti-runner:** honest availability for fake-GPU backends (F-4, F-5) ([0abfa1d](https://github.com/CromboJambo/pesti/commit/0abfa1dc7c4b7c2908e3638804788d6afc18789a))
* **pesti-runner:** initialize CUDA device info in DeviceBuffer::from_cuda_stream ([aa5d81e](https://github.com/CromboJambo/pesti/commit/aa5d81eda8a5dd663653f32b27151afef902f0ff))
* **pesti-runner:** native generate() stops on EOG tokens, matching llama.cpp ([0073745](https://github.com/CromboJambo/pesti/commit/0073745cd4afdfeb52399d6f96a059bc1414e4c8))
* **pesti-runner:** Qwen3.5 hybrid GGUF shape wiring + generic-path load guard ([b1375cf](https://github.com/CromboJambo/pesti/commit/b1375cf08ed4e1d03a59b0096de0480264f137ec))
* **pesti-runner:** resolve CUDA feature compilation errors ([2171b0c](https://github.com/CromboJambo/pesti/commit/2171b0c877d8b5f5d9a5c6e36a8c3ace83e95f60))
* **pesti-runner:** restore IQ4_NL/IQ4_XS kvalues signs dropped by table extraction ([8297a28](https://github.com/CromboJambo/pesti/commit/8297a28b6914d418ce070ede1f4b3338cd4b5b60))
* **pesti-runner:** RoPE was silently disabled on no-cuda builds (cfg scope) ([a61a834](https://github.com/CromboJambo/pesti/commit/a61a83491def4773b6ea7d52a9a27fb1656c2901))
* **pesti-safetensors:** work around 0.7.0 empty-tensor metadata serialize corruption ([f376939](https://github.com/CromboJambo/pesti/commit/f376939c6e5f8bf49532e83ec42b10bd2f04d3cc))
* **pesti-server:** thread safety, chat templates, SSE streaming ([f58e465](https://github.com/CromboJambo/pesti/commit/f58e465da4770f3cbf24c93c82bd3fd76ceffb23))
* **pesti-structural-tokenizer:** budget counter increment in body walkers ([e7e2771](https://github.com/CromboJambo/pesti/commit/e7e277199cd2cbfc2fe0472c2ced9af9c2d34077))
* **pesti-structural-tokenizer:** update generate_state_doc example for syn migration ([f559ac6](https://github.com/CromboJambo/pesti/commit/f559ac62a3ad4e98dd6c3a3f9c16dae7b2ce6771))
* **pesti-structural:** grammar and lexer fixes for real-world Rust coverage ([3e792b6](https://github.com/CromboJambo/pesti/commit/3e792b624b13936de716bb6b02d1b0c46f8cf930))
* **pesti-structural:** multi-param functions, macro calls, and feature extraction ([173a821](https://github.com/CromboJambo/pesti/commit/173a8216c2d05c583821e2a14d92eb04cd318280))
* **pesti-weightspace:** declare missing half dependency for f16 invariant tests ([2b524c1](https://github.com/CromboJambo/pesti/commit/2b524c1cf44a20c16e83650d33edb0afd4b0441f))
* **q4k:** correct scale computation for positive-value groups + rustfmt ([e0421e3](https://github.com/CromboJambo/pesti/commit/e0421e37efbd81471f577fa5a2738500f523d292))
* remove unused serde and tracing dependencies from qwen2-bpe ([abfddef](https://github.com/CromboJambo/pesti/commit/abfddef2c5833b7cfdbf47e5a65b2d378f075b1c))
* remove unused tracing dependency from pesti-structural-tokenizer ([31e280d](https://github.com/CromboJambo/pesti/commit/31e280d97b447ac2677cd2c3c2c12750e995906f))
* resolve CUDA build errors for Route C delta KV cache integration ([eb88cb9](https://github.com/CromboJambo/pesti/commit/eb88cb9d2968ceee2761b046a709c693b17919cc))
* resolve global weight cache collision causing V projection corruption ([b8d829a](https://github.com/CromboJambo/pesti/commit/b8d829a96d7f5c20d107ad0305c553d4f655e61b))
* resolve unused variable and field warnings in pesti-structural-tokenizer ([d7deb1e](https://github.com/CromboJambo/pesti/commit/d7deb1e6ae26915c556868213e6d148156854112))
* **runner:** correct Q4_K min-offset packing for groups 4-7 ([b656736](https://github.com/CromboJambo/pesti/commit/b656736c938fe78cb1d075721b03a3a3507adf46))
* **runner:** decode GGUF f16 tensors little-endian + property suite for the GGUF backend path ([e82da87](https://github.com/CromboJambo/pesti/commit/e82da87cb97bc0e3a7c656f1bf6ada1f1b2717e9))
* **runner:** lower decode-path PTX to ISA 8.7/sm_86 for older-driver JIT ([944f146](https://github.com/CromboJambo/pesti/commit/944f146c947e9f3570b37cc1bf7d4ff03c4808f6))
* **safetensors:** writer emitted corrupt files — offsets, header length, padding ([553e3c1](https://github.com/CromboJambo/pesti/commit/553e3c1960878ef7812357005101940d0295b49e))
* target sm_86 for RTX 3070 Ti compatibility in Phase 3 kernels ([2795a56](https://github.com/CromboJambo/pesti/commit/2795a564e13455136cf5148b3536ffaa16a9a63d))
* **transformer:** add input shape safety check to quantized GEMM path ([19cc075](https://github.com/CromboJambo/pesti/commit/19cc0758dc15acd33d5f07f2b836269ad74cf2b3))
* use absolute model path for ftw3 benchmarks ([d2c4b08](https://github.com/CromboJambo/pesti/commit/d2c4b0881c31414a22216cecbb5e2cee00a00f4c))


### Features

* add model router and kernel dispatch improvements ([a1a232d](https://github.com/CromboJambo/pesti/commit/a1a232dac6a612ce4d72c02ab37a3c80b7d504b5))
* add pesti-mcp-server crate exposing structural tokenizer via MCP protocol ([9ad55eb](https://github.com/CromboJambo/pesti/commit/9ad55ebfcc1f43082a068a34389e5b529f07b5be))
* add pesti-training crate for QLoRA fine-tuning of decision engine ([7f28dc9](https://github.com/CromboJambo/pesti/commit/7f28dc9f648de0c0a799419090cf2e1895acfebb))
* add precise span tracking to structural tokens ([d481f4f](https://github.com/CromboJambo/pesti/commit/d481f4f7022c8753be3085b3f71c2692f7cec517))
* add profiler integration to benchmark example for Week 26 profiling ([e358726](https://github.com/CromboJambo/pesti/commit/e358726aac70b3a5f11d6ccca4aed45b9f46edc5))
* **batching:** continuous batching scheduler + spec-driven conformance testing ([aa77ce3](https://github.com/CromboJambo/pesti/commit/aa77ce349c488247d85d758d561de7c604afa3cd))
* **batching:** register batch_scheduler module + spec docs ([d579a4d](https://github.com/CromboJambo/pesti/commit/d579a4daf4eee59e1a65340fc267320a9be78c35))
* **benchmark:** add kernel timing profiler for GEMM vs attention split ([143dbb0](https://github.com/CromboJambo/pesti/commit/143dbb0e2076c4afc1c5d5c3ef6696b5fa5afbf2))
* **cli:** add quantization comparison mode to --diagnose ([c411f2f](https://github.com/CromboJambo/pesti/commit/c411f2fca6904035e4a0e8d38625fc2b06b10947))
* **conformance:** device-ordinal parameterization + register F-6 (CUDA layer is device-0-only) ([d31cf69](https://github.com/CromboJambo/pesti/commit/d31cf6905512f26d1006e1bc8bf4892722cafd93))
* **conformance:** differential kernel conformance harness (determinism contract) ([30937ad](https://github.com/CromboJambo/pesti/commit/30937adedf2962f5b9cf892a3cb0ebeb0b4f9387))
* **conformance:** softmax precision + delta-KV derived-bound cases; register F-4/F-5 ([d503e01](https://github.com/CromboJambo/pesti/commit/d503e01da197078ef3ee6b98a40c1946e3804d47))
* CPU RoPE fallback and benchmark improvements ([02a3d30](https://github.com/CromboJambo/pesti/commit/02a3d303d1b18d3cd68867f9e95b3e20d77a301d))
* **diagnostics:** add --diagnose CLI flag for attention spectral analysis ([9627431](https://github.com/CromboJambo/pesti/commit/9627431c6a521e655c4eae3284f6dd3e6ee767a5))
* **diagnostics:** add RMT-based attention spectral analysis (Phase 1) ([029b148](https://github.com/CromboJambo/pesti/commit/029b14872f9c3a9b68f7f1a9953915a83db47cc9))
* **diagnostics:** add spectral drift detection for long-generation monitoring ([899d32d](https://github.com/CromboJambo/pesti/commit/899d32de964d9b4f69a664c562bf473648982f02))
* **diagnostics:** hook spectral profiler into real attention dispatch (Phase 2) ([05961c7](https://github.com/CromboJambo/pesti/commit/05961c77e9a91097e8e565fba5c33ebfb52717f0))
* **diagnostics:** online head health monitoring for decode-time profiling ([8450b84](https://github.com/CromboJambo/pesti/commit/8450b849df4d1550dd9e4899961458d64b30ed5d))
* **diagnostics:** Phase 3 adaptive response for attention degeneracy ([e3a2a4a](https://github.com/CromboJambo/pesti/commit/e3a2a4acc772511471b237d7d3a525cc34587b11))
* **diagnostics:** wire adaptive response into generation loop ([4a910a5](https://github.com/CromboJambo/pesti/commit/4a910a5c53bf0631ce1e02edc275fde89e32b04e))
* **error:** add GGUF and model loading error variants ([87aaf94](https://github.com/CromboJambo/pesti/commit/87aaf943e56a9b508dcd5eab653a147ddfcb8322))
* execution mode architecture + Route C delta KV cache integration ([d1eb866](https://github.com/CromboJambo/pesti/commit/d1eb866db1544398a81b83e3c6bc1646f25c434a))
* ExecutionPlan abstraction, expert-cache crate, and integration specs ([a26fd8d](https://github.com/CromboJambo/pesti/commit/a26fd8d0982da6170220a0f05ef8dfc1099c6ce0))
* **gated-deltanet:** implement and validate delta rule PTX kernel ([f11856e](https://github.com/CromboJambo/pesti/commit/f11856ed03c1ff4d4174a3b6227df15f89a70740))
* **gated-deltanet:** multi-head delta rule kernel with Grid(n_heads) parallelism ([101fa3f](https://github.com/CromboJambo/pesti/commit/101fa3f31d51b572273d75f938977bfde73f9455))
* **gated-deltanet:** Phase 1 CPU reference implementation ([ba071da](https://github.com/CromboJambo/pesti/commit/ba071da40d9d0e16412fc86dd359633ec773fead))
* **gated-deltanet:** Phase 2 CUDA kernel module ([f4c1cee](https://github.com/CromboJambo/pesti/commit/f4c1ceee54f57096b298498074377653f21b6dc6))
* **gated-deltanet:** VRAM state management for autoregressive decoding ([72eab86](https://github.com/CromboJambo/pesti/commit/72eab86b6215e1dbf5fc9ff872ab7e89329abb71))
* **gguf:** map Qwen3.5 DeltaNet tensor names for GGUF weight loading ([3c0c016](https://github.com/CromboJambo/pesti/commit/3c0c0162732da00d46e4f6eb071b2720236379eb))
* GPU weight caching for candle bridge GEMM ops ([9831285](https://github.com/CromboJambo/pesti/commit/9831285d53eb57831bc165465237428ee35ec5cd))
* GPU weight caching for candle bridge GEMM ops ([03f7ce5](https://github.com/CromboJambo/pesti/commit/03f7ce5cbbd1bccc55858b02c65a1cfe40891937))
* **gtd:** Implement and validate all four GTD extensions for KV cache compression ([54ccdfb](https://github.com/CromboJambo/pesti/commit/54ccdfb2b1db18dc8dc80fd4937de100959dec5e))
* **hybrid-block:** add HybridBlock enum with routing for attention/DeltaNet layers ([0d259de](https://github.com/CromboJambo/pesti/commit/0d259deb17b331e4ed1cc36f19c6e1d649157100))
* implement chunked parallel prefill for GPU ([3e12d60](https://github.com/CromboJambo/pesti/commit/3e12d600122fbbd8929190f3106f10f180c3e726))
* **kernel:** Phase A decay-trace capture for TAF anchor log ([0da09d0](https://github.com/CromboJambo/pesti/commit/0da09d0de3bfdfa2c8d4f21edaf19782f590cf09))
* **kv-cache:** delta-KV compression with per-layer step tuning ([5c23c14](https://github.com/CromboJambo/pesti/commit/5c23c14bd93e4f22e35e30c3ca909643a161aa61))
* **mcp-server:** add crabjar-sandbox proxy tools ([7b2909f](https://github.com/CromboJambo/pesti/commit/7b2909f7c2760c87b4212e7d5ed4b945e67f4e7c))
* **mcp:** add spectral_analyze tool for RMT-based attention diagnostics ([12b9f69](https://github.com/CromboJambo/pesti/commit/12b9f692aef1f2a2a35437f6ee4a73cbc2a79073))
* **moe:** add MoeFFNLayer and MoE weight loading for hybrid DeltaNet layers ([979135e](https://github.com/CromboJambo/pesti/commit/979135e4607e3b39c6fe810d564e9a93a8dca1ad))
* persistent GPU weight buffers to eliminate redundant H2D transfers ([938868c](https://github.com/CromboJambo/pesti/commit/938868cd2242dc5b9adfbb89b3f25a807cbd3b17))
* persistent GPU weight buffers to eliminate redundant H2D transfers ([257f123](https://github.com/CromboJambo/pesti/commit/257f123262aa718a3fd34c926a4b80b8c97287c1))
* persistent GPU weight caching via upload_weights_to_gpu ([c37a3b3](https://github.com/CromboJambo/pesti/commit/c37a3b38ac7cdf5d89969c9ff54caa770cc4aec5))
* **pesti-cli:** add CLI binary with llama.cpp-compatible interface ([5bc0dd4](https://github.com/CromboJambo/pesti/commit/5bc0dd4f70bbacd182437ac79a50921eb5b7f454))
* **pesti-durable-objects:** durable objects layer from herdr's session architecture ([82d9bca](https://github.com/CromboJambo/pesti/commit/82d9bca175ae43ffa9e9526527abf68e0db2088d))
* **pesti-durable-objects:** hermes agent memory integration via mirror-log ([b789a7f](https://github.com/CromboJambo/pesti/commit/b789a7fc32ab7cbc6a462a8a15be1e01229ef4b9))
* **pesti-embeddings:** add embedding model inference crate ([64d2aff](https://github.com/CromboJambo/pesti/commit/64d2aff166e57c318df588a882263300b0bd4358))
* **pesti-embeddings:** embedding model runner using pesti-runner transformer primitives ([a0af8ac](https://github.com/CromboJambo/pesti/commit/a0af8ac28452f3aecef4145dbb0f1e512e238f78)), closes [hi#level](https://github.com/hi/issues/level)
* **pesti-embeddings:** real GGUF model comparison example using structure-aware embeddings ([ec1b6d6](https://github.com/CromboJambo/pesti/commit/ec1b6d6195b7a35182d74c2782307e12895a4e08))
* **pesti-embeddings:** support tokenizer.json fallback for non-BPE models ([0b47d6f](https://github.com/CromboJambo/pesti/commit/0b47d6f9ef5ccdd998be5581cf93b3f1ccbf6ada))
* **pesti-embeddings:** use layer.forward() for GPU-ready embedding inference ([bd179db](https://github.com/CromboJambo/pesti/commit/bd179db15ff5dc242d7d4eda0193f9592f9f83f2))
* **pesti-embeddings:** wire PEG features into embeddings with recovery parsing ([07f6e6a](https://github.com/CromboJambo/pesti/commit/07f6e6a19c534b80405ead8e4d1b0ab2fb52ad29))
* **pesti-embeddings:** wire pesti-structural PEG features into embedding pipeline ([d424b5f](https://github.com/CromboJambo/pesti/commit/d424b5fdd599407721388cc2a5ae7f1ac9799935))
* **pesti-gguf,pesti-runner:** split-GGUF loading (stage 0a) ([ca8a28e](https://github.com/CromboJambo/pesti/commit/ca8a28e9914dfce827457a6a9ef41c3e0b15a637))
* **pesti-gguf:** release 0.2.5 — cli gguf-inspect, defensive tests, workspace vendoring ([c6b7a51](https://github.com/CromboJambo/pesti/commit/c6b7a51873610472cf003bcde98b65fcd8cdce73))
* **pesti-jav-training:** JEV training data selection via constraint propagation ([c42229e](https://github.com/CromboJambo/pesti/commit/c42229eefd7c1a9f75b41da14701de35c14b953e))
* **pesti-runner:** add KernelSelector module (Phase 1) ([c207562](https://github.com/CromboJambo/pesti/commit/c207562e7c8b8521c9888af656af41950c230d60))
* **pesti-runner:** add layered weight storage foundation (Phase 1) ([d183c0a](https://github.com/CromboJambo/pesti/commit/d183c0a1a8fe7c8eb7030a828e1eb3de66ddbe22))
* **pesti-runner:** add Softmask type-safe masking module (Phase 1) ([63920d2](https://github.com/CromboJambo/pesti/commit/63920d291c59bebac20f05fa31c4cba4875c7204))
* **pesti-runner:** complete Tensor Layer Separation Phase 3 ([9dab993](https://github.com/CromboJambo/pesti/commit/9dab99313c98915407dca935252312c7d8981e8c))
* **pesti-runner:** eager-materialization guard + streaming load design (stage 0c-i) ([cb91fd4](https://github.com/CromboJambo/pesti/commit/cb91fd44c1077c0f9af810a9e5e3fc06f5a847c9))
* **pesti-runner:** enable CUDA support and use model chat template ([3cf729d](https://github.com/CromboJambo/pesti/commit/3cf729d57d6774a1b4666d1221ae0eaa1f720c6d))
* **pesti-runner:** hyper-connections — hc_init/hc_mix/hc_combine + ggml-exact silu (stage 4e-i) ([a212d8c](https://github.com/CromboJambo/pesti/commit/a212d8ce7c3f4b868b13b3b64f30b9349650ea78))
* **pesti-runner:** IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL dequant — bit-exact vs llama.cpp master (stage 0b) ([2f9e04b](https://github.com/CromboJambo/pesti/commit/2f9e04bdd1a4ea7c524ab9c8bcb89609d519ca56))
* **pesti-runner:** migrate cpu_optimized attention to Softmask (Phase 2) ([f67cb31](https://github.com/CromboJambo/pesti/commit/f67cb31461c99bcaf95f70630c2f4f6267413472))
* **pesti-runner:** migrate transformer/layer attention to Softmask (Phase 3) ([44c8fb6](https://github.com/CromboJambo/pesti/commit/44c8fb62373769e5ade01009bbb9b4e43f7cc3a0))
* **pesti-runner:** native MoE FFN for qwen4exp (stage 3) ([63f7a9b](https://github.com/CromboJambo/pesti/commit/63f7a9bcea0f0351ab0b3af262b312a81a55800f))
* **pesti-runner:** qwen4exp config derivation + arch routing (stage 2) ([2596b48](https://github.com/CromboJambo/pesti/commit/2596b48ffd527a0971c23d4245c8648e15b29f44))
* **pesti-runner:** qwen4exp GDN layer forward (stage 4b) ([80002b9](https://github.com/CromboJambo/pesti/commit/80002b996a82c8b0786039ad04e357d3f2c81aab))
* **pesti-runner:** qwen4exp GGUF loader — real split-set wiring (stage 4e-ii) ([769191e](https://github.com/CromboJambo/pesti/commit/769191e98f9fc74f28acf3f41d015c1728122230))
* **pesti-runner:** qwen4exp model orchestration — full decode step (stage 4e-ii) ([c7091a4](https://github.com/CromboJambo/pesti/commit/c7091a4a91e0b82d6c57824ed0233b90f3cdee9a))
* **pesti-runner:** qwen4exp PLE — n-gram hash gather + gated conv injection (stage 4d) ([f5ad97c](https://github.com/CromboJambo/pesti/commit/f5ad97c05cb042a588b1a88499c5c3fb28469e52))
* **pesti-runner:** qwen4exp QSA attention + lightning indexer (stage 4c) ([ac68b82](https://github.com/CromboJambo/pesti/commit/ac68b820548a22335b6a8a2b6d548f14658a5635))
* **pesti-runner:** stage 6b-iii expert-slab LRU cache — measured net loss, kept dormant ([ea6f534](https://github.com/CromboJambo/pesti/commit/ea6f53461d34e1ff3a21847406c796de1e8a6226))
* **pesti-runner:** Tensor Layer Separation Phase 2 — SystemFactors and InferenceReader ([cbe2349](https://github.com/CromboJambo/pesti/commit/cbe2349865f21607fcefaa34ea54a63a4c30420b))
* **pesti-server:** Phase 4 enhanced server with model hot-swapping, connection pooling, SSE streaming ([f1546d8](https://github.com/CromboJambo/pesti/commit/f1546d8a788cdaeea0651d62383e8b13cba194d5))
* **pesti-state:** CLI query interface ([5d83f9e](https://github.com/CromboJambo/pesti/commit/5d83f9ed5f4aa0de85b297c67d50f1860fe51c53))
* **pesti-state:** SQLite-backed state persistence layer ([cb58f12](https://github.com/CromboJambo/pesti/commit/cb58f12d3143ae0c0d7fc7c0106ba5cc1d0ceba6))
* **pesti-structural-tokenizer:** add complexity analysis module ([abd6941](https://github.com/CromboJambo/pesti/commit/abd69419773c6d428e5b263e35821e045a39718b)), closes [#3](https://github.com/CromboJambo/pesti/issues/3)
* **pesti-structural-tokenizer:** add crabjar vs jcode comparison example, bump to 0.1.3 ([bdd7bbe](https://github.com/CromboJambo/pesti/commit/bdd7bbe8b0728c1be0c80e520cc5916cf29ae7f8))
* **pesti-structural-tokenizer:** add semantic annotation layer ([0b7f47f](https://github.com/CromboJambo/pesti/commit/0b7f47fc7e44b49814b08470bc188f2e39103206))
* **pesti-structural-tokenizer:** add structured error types for JEV decision-making ([9ebd2ed](https://github.com/CromboJambo/pesti/commit/9ebd2edf6394fe4a25d6ef6b8f79b1d107ca9132)), closes [#5](https://github.com/CromboJambo/pesti/issues/5)
* **pesti-structural-tokenizer:** budget-aware collapsing with Elided spans ([00a47ff](https://github.com/CromboJambo/pesti/commit/00a47ffb4e1fe9e8d692a16c480d4179efcaeb1e))
* **pesti-structural-tokenizer:** budget-aware collapsing with Elided spans ([22bf94f](https://github.com/CromboJambo/pesti/commit/22bf94fb97edc7d62c12b557685b986ecb00d5d3))
* **pesti-structural-tokenizer:** folded-map span folding with examples and README ([ad1c17a](https://github.com/CromboJambo/pesti/commit/ad1c17aa546629f5561a963e435b13c5cc6b5ec1))
* **pesti-structural:** add benchmark example for performance and similarity ([b6af138](https://github.com/CromboJambo/pesti/commit/b6af13873aa3933f4f700537cce2b7560d4a8a30))
* **pesti-structural:** partial parse semantics and error recovery ([e1312e3](https://github.com/CromboJambo/pesti/commit/e1312e36041515a13f09a81dbe0ac4fd701e40e2))
* **pesti-structural:** Phase 1 — grammar AST, .peg parser, validation engine ([2dfce6c](https://github.com/CromboJambo/pesti/commit/2dfce6c9e273e295b33e32c3e2d78e19fa79aa85))
* **pesti-structural:** Phase 2 — PEG evaluator, Rust lexer, end-to-end pipeline ([bfc059e](https://github.com/CromboJambo/pesti/commit/bfc059ec2e32f58ac5da1e3b0eda640abe54e8a7))
* **pesti-structural:** Python grammar + lexer integration with error recovery ([26cbe41](https://github.com/CromboJambo/pesti/commit/26cbe41964ac91df9fbe61cf611d32485919e2ef))
* **pesti-studio:** hardware-aware CLI with auto-tuning recommendations ([80e7b62](https://github.com/CromboJambo/pesti/commit/80e7b62994b2d83557011757282fee7147e4289e))
* **pesti-studio:** model management with HF Hub download support ([359b004](https://github.com/CromboJambo/pesti/commit/359b0043347a00838011d97df90ea1d6fb4f052e))
* **pesti-studio:** Phase 2 model management with HF Hub search and download ([1e64f0d](https://github.com/CromboJambo/pesti/commit/1e64f0d518032d092aab1f21d7f1d7baffaee77b))
* **pesti-studio:** Phase 3 auto-tuning engine with benchmarking ([fdf94ad](https://github.com/CromboJambo/pesti/commit/fdf94ade92c09001ad3334618ea0782e4621dffa))
* **pesti-studio:** Phase 3 auto-tuning engine with benchmarking ([7bbda3c](https://github.com/CromboJambo/pesti/commit/7bbda3cc237a86e8dbd14f427e4f39a3b8c67730))
* **pesti-weightspace:** tracked sessions with operation audit trail ([d20c31b](https://github.com/CromboJambo/pesti/commit/d20c31b4f6cd6ab3c1ad43c160cbc5aed2f6e44d))
* **pesti-weightspace:** Week 30 weight-space training foundation ([8928e00](https://github.com/CromboJambo/pesti/commit/8928e009373ab4d99139ae1b314b245b7e9d6ac2))
* **profiler:** add kernel timing profiler module ([4613819](https://github.com/CromboJambo/pesti/commit/4613819e6b0f0ed1d7cc961597f6c1813596df9d))
* pure Rust safetensors inference path (no llama.cpp FFI) ([edce69e](https://github.com/CromboJambo/pesti/commit/edce69e484a8b07013f400ad2dca5679d0d63dc2))
* **qwen35:** add Qwen35 architecture support and config parsing ([8bc50f0](https://github.com/CromboJambo/pesti/commit/8bc50f0b318db7b81fd0561d688c70bcf665796d))
* **qwen35:** implement Qwen3.8-27B Gated DeltaNet layer ([e2a980f](https://github.com/CromboJambo/pesti/commit/e2a980fae298c8e2abdcc291ef6dabd191660ed2))
* **runner:** correct Qwen3.5 attention decode reference (Phase 3 stage 3) ([999e10c](https://github.com/CromboJambo/pesti/commit/999e10cd3e3a800b90d2d57b80123e03c07254fa))
* **runner:** correct Qwen3.5 gated delta net decode reference (Phase 3 stage 2) ([47673f0](https://github.com/CromboJambo/pesti/commit/47673f0021166d63ae879dfe8c5b52931169d1bd))
* **runner:** FWSP weight-space surgery example on HF safetensors ([4f063bf](https://github.com/CromboJambo/pesti/commit/4f063bfd9e8c13f3874a7cc12b536516cbec0129))
* **runner:** native Qwen3.5 forward + end-to-end llama.cpp conformance (Phase 3 stage 4) ([ca64d6f](https://github.com/CromboJambo/pesti/commit/ca64d6f5fe9368faa12595402b7e3dacbd566e39))
* **runner:** Qwen3.5-4B native load support (Phase 3 stage 1) ([4b67ee7](https://github.com/CromboJambo/pesti/commit/4b67ee72cdd864719f299739a80e74bcf7447c90))
* **runner:** stage 5a — device-resident f16 FFN + LM head for Qwen3.5 native engine ([880b6df](https://github.com/CromboJambo/pesti/commit/880b6df08384cede541eebf39c0a32c8077bc322))
* **transformer:** Phase 1 - quantized GEMM for pure-Rust inference ([576f3b4](https://github.com/CromboJambo/pesti/commit/576f3b4576832e36c55cd2d2e596f59d436fedaf))
* Week 26 deep profiling - instrument memory transfers and sync ([c419cbf](https://github.com/CromboJambo/pesti/commit/c419cbfcacafe0ecf6594d3841a465c9c6094b00))
* Week 26 persistent GPU weight buffers - upload weights once at construction instead of every forward pass ([3a09bf2](https://github.com/CromboJambo/pesti/commit/3a09bf2b2e693d5179acba622e58cabccd6fc2ef))
* Week 26 persistent GPU weight buffers - upload weights once at construction instead of every forward pass ([8fa6c16](https://github.com/CromboJambo/pesti/commit/8fa6c1650bd01d7d9fd38d6de7786756d5e3bd3c))
* Week 26 profiling infrastructure - kernel timing with GEMM/attention breakdown ([7a7b00a](https://github.com/CromboJambo/pesti/commit/7a7b00a0eadc26693c2c0bd660e05981e69c3e2d))
* Week 27 GPU weight caching via lazy upload ([7013a30](https://github.com/CromboJambo/pesti/commit/7013a304751fb276f39b9f10ff3ee88f4b54f933))
* Week 28 cuBLASLt integration for CUTLASS-optimized GEMM ([5cf1eb8](https://github.com/CromboJambo/pesti/commit/5cf1eb8169a14028ea8abb8ce6f5279d29aff3d2))
* Week 28 cuBLASLt integration for CUTLASS-optimized GEMM ([e04e71f](https://github.com/CromboJambo/pesti/commit/e04e71f2813c45390c4bd6459831dab4fa39081e))
* **weightspace:** LoRA round-trip study — merge, surgery, inversion ([d5281ad](https://github.com/CromboJambo/pesti/commit/d5281ad36fe9d2469dc9e0550fb928d059bcd75e))
* **weightspace:** make stage-4 fault structurally meaningful in surgery example ([b2f26cd](https://github.com/CromboJambo/pesti/commit/b2f26cd8e45ec0b9e675911bf0862083877cd231))
* **weightspace:** quantization-ladder surgery study (F16→Q2_K) ([2112e6a](https://github.com/CromboJambo/pesti/commit/2112e6a09bf776d52ef02d17f931b477fbdfebd0))
* **weightspace:** WeightBackend abstraction — session API over safetensors ([b1166ec](https://github.com/CromboJambo/pesti/commit/b1166ec4ea75edaa8742992f56dee5c445947efe))
* **weightspace:** write_tensor bulk API, dtype() accessor, deterministic save order ([b057b1a](https://github.com/CromboJambo/pesti/commit/b057b1aecd32ef69b4f07feb02cf0aa49a9e7e03))


### Performance Improvements

* **attention:** GEMM-based Flash Attention for chunked prefill ([d94e514](https://github.com/CromboJambo/pesti/commit/d94e514c3ec33a509bccd4cf8c87b2e5b4555779))
* GEMM weight caching for output head ([083151e](https://github.com/CromboJambo/pesti/commit/083151e3a43c8f88a93d0ce36d55a4428522c355))
* GPU weight caching + remove per-GEMM stream sync in cuda_bridge ([ff3bbce](https://github.com/CromboJambo/pesti/commit/ff3bbce3ffbf4f47fdf2c6bd4052ed3f970523c7))
* optimize CPU GEMM via candle-core for 20x speedup ([3329ab7](https://github.com/CromboJambo/pesti/commit/3329ab7807160837867c02ba41156167c4e0df28))
* persistent GEMM buffer cache for output tensor ([8f2c466](https://github.com/CromboJambo/pesti/commit/8f2c466a43a8e0c8652f4713c9790624127d5d9f))
* persistent GPU weight caching + GQA optimization (4.5x speedup) ([68be4ef](https://github.com/CromboJambo/pesti/commit/68be4ef75a76a5b967cb890eb72e9829ed9e14e6))
* **pesti-runner:** attention borrows KV head slices — no per-head copies ([55e3bd2](https://github.com/CromboJambo/pesti/commit/55e3bd2e1f326c202cefcd4497fd06ca01a95d82))
* **pesti-runner:** AVX2 attention score dots via shared dispatcher — long-context decode +40% cumulative ([90371cd](https://github.com/CromboJambo/pesti/commit/90371cd0dc641a7642b096211608f68a07033fee))
* **pesti-runner:** AVX2 Q4_K/Q6_K block dequant — bit-identical, decode 2.19x ([bcbd750](https://github.com/CromboJambo/pesti/commit/bcbd750a0bb17cd4aa8381ca6a194df12d079092))
* **pesti-runner:** AVX2+FMA dot kernel for quantized GEMM — PESTI_SIMD_DOT, default OFF ([4793030](https://github.com/CromboJambo/pesti/commit/479303034309308acc405d0a5d52ab69973655a3))
* **pesti-runner:** batched CPU prefill — chunked m-row forward, bit-identical ([3db16f6](https://github.com/CromboJambo/pesti/commit/3db16f674edc860bfcbf583150194b3da08e8979))
* **pesti-runner:** coarse rayon chunks for int8 GEMV — +3.7% decode ([9a05d57](https://github.com/CromboJambo/pesti/commit/9a05d579113740785b22ff55b1c0473df0b7c251))
* **pesti-runner:** hoist f16 scale decode + geometry out of the int8 GEMV inner loop ([a3d3c79](https://github.com/CromboJambo/pesti/commit/a3d3c79a91f3601cafb6f1131848638ddbe6e39e))
* **pesti-runner:** int8 GEMV default ON (PESTI_INT8_GEMV=0 opts out) ([2ff4ac5](https://github.com/CromboJambo/pesti/commit/2ff4ac5b9209992071740a4f31d86a51331780d2))
* **pesti-runner:** int8 GEMV for decode — q4_K weights × int8 activations (PESTI_INT8_GEMV, opt-in) ([2b5e579](https://github.com/CromboJambo/pesti/commit/2b5e5798c549bf8379329b96f505a169ccc384e5)), closes [hi#nibble](https://github.com/hi/issues/nibble)
* **pesti-runner:** invert fused dequant+GEMM — dequantize once per weight row ([1fcc500](https://github.com/CromboJambo/pesti/commit/1fcc5005fd839a2ec1f5c3e52f4559465bd4a3f6))
* **pesti-runner:** Q6_K int8 GEMV — decode +13-15%, native/FFI ratio 0.93 under load ([ccb4948](https://github.com/CromboJambo/pesti/commit/ccb49487cd18a176582096e2a0e128d216dc798e))
* **pesti-runner:** SIMD dot default ON (PESTI_SIMD_DOT=0 opts out) + harness conformance reporting ([e65dc8e](https://github.com/CromboJambo/pesti/commit/e65dc8ecc71c9bc61af6c36124eeafc27977c770))
* **pesti-runner:** stage 6a — rayon-parallel expert dequant+GEMV, bit-identical, 2.1× decode ([159a689](https://github.com/CromboJambo/pesti/commit/159a6894555842d44385310d36f75fd375082e8f))
* **pesti-runner:** stage 6b — decode phase timers + rayon output GEMV ([334e821](https://github.com/CromboJambo/pesti/commit/334e821abffec28455b7d2388df394e8b6f4a749))
* **pesti-runner:** stage 6b-ii — GDN sub-phase timers + parallel projections (7.6× gdn) ([5845022](https://github.com/CromboJambo/pesti/commit/5845022d03ba46afc986dd7aafcf11b878409265))
* **runner:** op-class decode profiling for Qwen3.5 native engine (stage 5 prep) ([d352116](https://github.com/CromboJambo/pesti/commit/d352116e601d12e3167d9b1bd84b5895110bd7cc))


### Reverts

* drop weight caching, use simple per-call H2D transfer for weights ([576e752](https://github.com/CromboJambo/pesti/commit/576e752af2b3968e5a3e68c52939ce033929cb9d))
* remove candle-core/cuda feature (PTX incompatibility on ftw3) ([2a261e5](https://github.com/CromboJambo/pesti/commit/2a261e5942be6cea5eadd0add163079c2cc2d763))
* simple per-call weight upload (no caching) - focus on GEMM compute optimization ([2429acc](https://github.com/CromboJambo/pesti/commit/2429acc41753c38d1bcd925717d04b6430aaf5bb))

# [0.1.0-pesti-structural-tokenizer](https://github.com/CromboJambo/pesti/compare/74a51569b462555a9fdffdbb9a04659a516c3ca3...v0.1.0-pesti-structural-tokenizer) (2026-09-24)


### Bug Fixes

* add Qwen/Qwen3 QKV attention bias and fix tokenizer fields ([4fafd60](https://github.com/CromboJambo/pesti/commit/4fafd60f06b558b05b43180293ee081766fc2ea7))
* Apply Clippy auto-fixes for production code quality ([d11fa84](https://github.com/CromboJambo/pesti/commit/d11fa8415b6d4d594733d44bcf7e9cd7363280e2))
* **bench:** fix borrow checker issues in bench_phase6 example ([758db4e](https://github.com/CromboJambo/pesti/commit/758db4e652aa3dc925c9c35aadf2a89d84f287d1))
* **bench:** import SeedableRng for bench_phase6 example ([3b2bb51](https://github.com/CromboJambo/pesti/commit/3b2bb51a13aa0adc3fe0af910db16c0883d1a6bb))
* **benchmark:** make tokenizer mutable for init_bpe() ([f0dcc50](https://github.com/CromboJambo/pesti/commit/f0dcc50fe622dfd1036d057f5a6a66d49395fa8e))
* **benchmark:** pass Path to load_gguf_weights ([a751694](https://github.com/CromboJambo/pesti/commit/a7516947c7719059e4dc4b0e8f01092a5b24f7fb))
* **benchmark:** use correct LlamaModel API (forward, not embedding/layers) ([3c38dbd](https://github.com/CromboJambo/pesti/commit/3c38dbd10d7f2ac978df460ec1a9325dfe2021e9))
* **benchmark:** use correct pesti-runner API with internal KV cache ([91bc764](https://github.com/CromboJambo/pesti/commit/91bc7646ed42c5780bdd80a2f2764f9f8963222d))
* **benchmark:** use correct pesti-runner API with internal KV cache ([9c127aa](https://github.com/CromboJambo/pesti/commit/9c127aa096148677156ecd4c05baf0c879b154bf))
* **benchmark:** use correct pesti-runner API with internal KV cache ([3dbac38](https://github.com/CromboJambo/pesti/commit/3dbac38a2bf76cf30ffd9d9838a4844d9f950011))
* **benchmark:** use correct pesti-runner API with internal KV cache ([d302d60](https://github.com/CromboJambo/pesti/commit/d302d60f65ad2fc23abebc66b55399c65c8838be))
* **benchmark:** use embed/forward_layers_with_cache API ([8cb81d9](https://github.com/CromboJambo/pesti/commit/8cb81d9cad4b2d73c114eb7bc13ce0d1277c9e7d))
* **benchmark:** use hardcoded token IDs to bypass tokenizer issues ([2da0850](https://github.com/CromboJambo/pesti/commit/2da085006808664e90be6fffd3ea91ae41a34f54))
* **benchmark:** use LlamaToken type and fix embed API calls ([8040663](https://github.com/CromboJambo/pesti/commit/80406637adf0d6c80dd9c48513221aafe5ec7223))
* **benchmark:** use pesti-runner's own Tokenizer instead of llama FFI ([700b142](https://github.com/CromboJambo/pesti/commit/700b14276a9f20771248f123238458229ed7eeef))
* clean up batched generation spike for llama-cpp-2 0.1.156 API ([c6c2390](https://github.com/CromboJambo/pesti/commit/c6c2390bf619302ac70b5cfa9e0b633285f12612))
* **corpus:** gguf_shapes.py — parse via gguf crate instead of hand-rolled struct parser ([d016d84](https://github.com/CromboJambo/pesti/commit/d016d8479cf616a9f3ac8541e8c9859682382611))
* correct LlamaBatch API calls for llama-cpp-2 0.1.156 ([f105577](https://github.com/CromboJambo/pesti/commit/f105577895681d68d52b7ebca0000aa4aaab5ac0))
* correct Q5_0/Q5_1/Q6_K dequant layout and SwiGLU sigmoid ([96be171](https://github.com/CromboJambo/pesti/commit/96be171797689cb2f814629f12a2752c14a00246))
* Correct V-weighted sum computation in fused attention kernel ([0b3cb8d](https://github.com/CromboJambo/pesti/commit/0b3cb8dad02a1b5378eca90d2f88b268f26ffdb1))
* **cuda:** iteration 10 - explicitly import Gemm trait for method resolution ([6862bb2](https://github.com/CromboJambo/pesti/commit/6862bb2fc4f6a767ab024d5c811c44ef71739a2e))
* **cuda:** iteration 10b - import Gemm from cudarc::cublas (re-exported) ([2143231](https://github.com/CromboJambo/pesti/commit/214323114870ce41c9a263ffa4a733d5c60752f3))
* **cuda:** iteration 7 - use cudarc result::hgemm wrapper ([0f7d75c](https://github.com/CromboJambo/pesti/commit/0f7d75c48d2b5687007e4dd89b4670224130fe0c))
* **cuda:** iteration 8 - use cudarc result API with proper hgemm wrapper ([59f8177](https://github.com/CromboJambo/pesti/commit/59f8177d522b669d1391ec6e995696acaf9dea19))
* **cuda:** iteration 9 - clean safe CudaBlas API with proper layout handling ([a8ceb2c](https://github.com/CromboJambo/pesti/commit/a8ceb2c1f1a1a09ebe812dc581d8b0e336a8d411))
* **cuda:** use as_cuda_slice() for ptr access in hgemm call ([2f512ba](https://github.com/CromboJambo/pesti/commit/2f512ba702e0f7b3d4a086b1e9f95de5d0891745))
* **cuda:** use cudarc result API with hgemm for F16 GEMM ([a68aaf5](https://github.com/CromboJambo/pesti/commit/a68aaf51d144a9077186f8604e62c2d8f54b8c2b))
* **cuda:** use cudarc result API with hgemm for F16 GEMM ([a4a6e04](https://github.com/CromboJambo/pesti/commit/a4a6e04bb48ebcea8a59b63c32b1797952ccaf89))
* **cuda:** use cudarc safe CudaBlas API with GemmConfig for F16 GEMM ([1a5cdf2](https://github.com/CromboJambo/pesti/commit/1a5cdf232f1c2f3fd4c5cf8b6dc3b2cb6155ed89))
* **cuda:** use cudarc safe CudaBlas API with GemmConfig for F16 GEMM ([2d1f1d4](https://github.com/CromboJambo/pesti/commit/2d1f1d4e52ce2b204185d6fdfe0b1004c73d2e7d))
* **cuda:** use cudarc's CudaBlas safe API with proven test pattern ([b68308e](https://github.com/CromboJambo/pesti/commit/b68308ed61bdcf9f7adda5d8f8c7c8a3ac768464))
* **cuda:** use cudarc's result::hgemm wrapper for F16 GEMM ([de85e9e](https://github.com/CromboJambo/pesti/commit/de85e9e3e83f8940e5498c6c5083bbcdd935eab5))
* **cuda:** use cudarc's result::hgemm wrapper for F16 GEMM ([49927ae](https://github.com/CromboJambo/pesti/commit/49927ae8f2133ac1a123f9b0ca25dc894788a763))
* **cuda:** use cudarc's result::hgemm wrapper for F16 GEMM ([5ad50fa](https://github.com/CromboJambo/pesti/commit/5ad50fae4f52f9ef8f6ddc651c2b073c8aee9348))
* **cuda:** use cudarc's result::hgemm wrapper for F16 GEMM ([4c13325](https://github.com/CromboJambo/pesti/commit/4c13325f905d061ad461a095ca825f243897085c))
* **debt:** resolve Week 22 test and lint failures ([feb3296](https://github.com/CromboJambo/pesti/commit/feb3296d8b7f65b13c325eddf8d6680660a59f85))
* **debt:** resolve Week 22 test and lint failures ([707c8ba](https://github.com/CromboJambo/pesti/commit/707c8bab6c2ae8d3f078426692e2946c510fc488))
* event-based stream sync (cuStreamSynchronize no-op under CU_CTX_SCHED_AUTO) ([e9cfac6](https://github.com/CromboJambo/pesti/commit/e9cfac644ac6d2620198c77402485d632ff738b0))
* **examples:** fix tokenize/encode_tokens/decode_tokens for current API ([19aa65c](https://github.com/CromboJambo/pesti/commit/19aa65c07c763e8784d69e84d2d36e8c1e46dce6))
* **examples:** properly fix tokenize/encode_tokens/decode_tokens for current API ([1651549](https://github.com/CromboJambo/pesti/commit/16515494506e388c5f2bd5601dafb1c3123d7c4b))
* expose LlamaRunner::context() for batched spike example ([a79638e](https://github.com/CromboJambo/pesti/commit/a79638edd37abc08c831f237f4356d0fd966e61f))
* **gguf:** enforce version-appropriate KV key lengths ([6879652](https://github.com/CromboJambo/pesti/commit/6879652afa65c514838c857b857d793c07d0e7ff))
* GPU GEMM fallback counter + stop swallowing matmul errors ([dcdee2a](https://github.com/CromboJambo/pesti/commit/dcdee2a9e4c0e88b604babc896d8dc7025275125))
* import LlamaToken in batched generation spike example ([7478c10](https://github.com/CromboJambo/pesti/commit/7478c10ae6247e711d40e7a240d753134468ea5c))
* **kernel:** fused attention long-sequence correctness ([8ac2b6c](https://github.com/CromboJambo/pesti/commit/8ac2b6c63865c34ed76109e0ac3aca1f733ebe6a))
* **kernel:** resolve build errors in inference engine imports ([0c28566](https://github.com/CromboJambo/pesti/commit/0c28566fe932d647d93d4294674f542e27c7404b))
* **kernel:** softmax numerical stability for long sequences ([5246bfe](https://github.com/CromboJambo/pesti/commit/5246bfe9c1b000f28e13ef5ebdfd39fc370f2891))
* **kernel:** use CpuGemmKernel methods instead of non-existent gemm_f32 free function ([3b0dc24](https://github.com/CromboJambo/pesti/commit/3b0dc2499cee5a224756650df856b9e71563219a))
* **llama:** correct penalties sampler arg order for llama-cpp-2 0.1.156 ([cab1637](https://github.com/CromboJambo/pesti/commit/cab163709e629cb73787ec4744e81848a58e5d4a))
* **llama:** pass n_vocab to penalties sampler for llama-cpp-2 0.1.156 ([60f0e39](https://github.com/CromboJambo/pesti/commit/60f0e396d689acebc24df25615b40783f5c07aaa))
* **llama:** restore repetition_penalty guard around cfg branches ([d2df9ab](https://github.com/CromboJambo/pesti/commit/d2df9ab1146bc653216b8bb709a2a895ec030cb3))
* **llama:** support both llama-cpp-2 0.1.154 and 0.1.156 penalties API ([9a91b00](https://github.com/CromboJambo/pesti/commit/9a91b0057e112a1fbeb0934dcafc6890e613c1ce))
* **llama:** update LlamaSampler::penalties call for llama-cpp-2 0.1.156 API ([e083bbd](https://github.com/CromboJambo/pesti/commit/e083bbdad597d657c9da84dc1ed8b33789016475))
* numerical conformance checks for long-sequence and autoregressive tests ([4dc4fb1](https://github.com/CromboJambo/pesti/commit/4dc4fb17d42ab71b495150161c04f1f94138ca2e))
* **pesti-runner:** correct cuda_dev.ordinal usage, add missing Arc imports ([46805a6](https://github.com/CromboJambo/pesti/commit/46805a663ff9dc626740fe1c34858da954fa4163))
* **pesti-runner:** use cuda_dev.ordinal field access for device selection ([76d6e6d](https://github.com/CromboJambo/pesti/commit/76d6e6d3da4668ea70019a4aeab14d8c9e21c030))
* **pesti-runner:** use cuda_dev.ordinal() method for device selection ([b41e3fd](https://github.com/CromboJambo/pesti/commit/b41e3fdab73ff4c139db0202f64a521a1fff8cbd))
* **pesti-runner:** use ordinal 0 for CudaRuntime (candle_core::CudaDevice has no .ordinal()) ([ce08ae8](https://github.com/CromboJambo/pesti/commit/ce08ae8a748a6a627dc6f35e98612cc6b5c4aad9))
* **pesti-runner:** use Result<T> type alias, fix cuda_dev field access ([e3cd92c](https://github.com/CromboJambo/pesti/commit/e3cd92c3d0316fcb93f532ff1666e051cf8cdd00))
* **pesti-runner:** use Result<T> type alias, fix cuda_dev field access ([bf4125f](https://github.com/CromboJambo/pesti/commit/bf4125f4dbe2d4bea41665f43ea910bb3f54103f))
* **pesti-structural-tokenizer:** remove unused import and variable warnings ([35c8c91](https://github.com/CromboJambo/pesti/commit/35c8c91bea8b47a100804c7b22cdb5a6922a160c))
* **pure-rust:** resolve F16/F32 dtype mismatches in candle_bridge GEMM ([b6c507b](https://github.com/CromboJambo/pesti/commit/b6c507bd94e5252957fb5a29bd0c4f363455cf1d))
* Relax numerical tolerance to 1e-2 for fused attention test ([190b37a](https://github.com/CromboJambo/pesti/commit/190b37a63786094b105b618c19469ee9da774fc1))
* remove broken enable_fused_attention method with API mismatches ([77c14ee](https://github.com/CromboJambo/pesti/commit/77c14eefdf911232cfbcc45ac3d71aa1ad172339))
* RoPE position bug and debug spam cleanup ([9563bc7](https://github.com/CromboJambo/pesti/commit/9563bc79e2b6fccc092e3dcd26ee4a5908c2ac82))
* **rope:** correct apply_rope to use element-wise multiply for proper RoPE rotation ([d51f63f](https://github.com/CromboJambo/pesti/commit/d51f63f1516b48785e68aa2570be6f6c9687a224))
* **rope:** correct RoPE broadcasting for candle-core tensors ([85883b7](https://github.com/CromboJambo/pesti/commit/85883b7714e7d9ca6dd3872e62af5a973e38d9a9))
* **rope:** correct RoPE broadcasting for candle-core tensors ([6ffeda8](https://github.com/CromboJambo/pesti/commit/6ffeda85a78c05a9a44d48ab9d736c60d9487257))
* **rope:** correct tensor layout broadcasting for GPU RoPE ([49649b4](https://github.com/CromboJambo/pesti/commit/49649b46fe10870c8de5382785f236b6b59404a5))
* **rope:** correct unsqueeze dimensions for [batch,seq,heads,half] layout ([bb4f6af](https://github.com/CromboJambo/pesti/commit/bb4f6afc4b7b1c3f41faefb02b4128b5f20efc8c))
* **rope:** use explicit expand() for tensor broadcasting instead of relying on implicit broadcasting ([35dec0d](https://github.com/CromboJambo/pesti/commit/35dec0d05b80b80cc0bc5ac50c73a353ce7317b1))
* **rope:** use unsqueeze for broadcasting instead of reshape ([895fefd](https://github.com/CromboJambo/pesti/commit/895fefd3f67827a848e27d763aac8958d734a6b8))
* run batched test first on fresh context, avoid KV cache position conflict ([44a5050](https://github.com/CromboJambo/pesti/commit/44a5050dbed276e0cf041666143340a01717cbf8))
* **safetensors:** correct K-family dequantization and model config extraction ([1c696f4](https://github.com/CromboJambo/pesti/commit/1c696f495afdf40e2d50c0f84fa3719ebca744ef))
* sync non-blocking stream after kernel launch before D2H readback ([63ef0b5](https://github.com/CromboJambo/pesti/commit/63ef0b58e57cfd9606280361ae2cfa393255f310))
* update llama_sampler::penalties() call for llama-cpp-2 0.1.156 API ([c699840](https://github.com/CromboJambo/pesti/commit/c699840222aa28515c7c836b7c5ed860f6fa45ed))
* update LlamaSampler::penalties call for llama-cpp-2 API change ([bfb3e7b](https://github.com/CromboJambo/pesti/commit/bfb3e7b334de07e593b1070a2df5bf64af0cf46b))
* use LlamaToken wrapper for llama-cpp-2 0.1.156 API ([b668c65](https://github.com/CromboJambo/pesti/commit/b668c65342c9f814cb66bef693a95129b4dc87b0))


### Features

* Add comprehensive GGUF and tokenizer constant definitions ([8d0aaab](https://github.com/CromboJambo/pesti/commit/8d0aaab121860495f16a7013113d1dc3ce1f2227))
* Add comprehensive scaling benchmark suite ([6ae073a](https://github.com/CromboJambo/pesti/commit/6ae073a54302f49765bafd6a7dfd1559514e4977))
* add fused_kernel field to AttentionDispatch for GPU acceleration ([52d13b2](https://github.com/CromboJambo/pesti/commit/52d13b2e3d47f84d499a29d33af336df0e278433))
* Add GPU benchmark framework comparing CPU vs CUDA ([e544169](https://github.com/CromboJambo/pesti/commit/e5441694d6c6edfd374497f340224829bd3478b0))
* add inference profiling instrumentation to generate() ([c96334f](https://github.com/CromboJambo/pesti/commit/c96334f6e3c82e954ccf095764a98a6cdee0740d))
* Add large batch size benchmark and profiling docs ([4b72fdd](https://github.com/CromboJambo/pesti/commit/4b72fdd5f8476c70e08505f0547cea66fb102c62))
* Add memory pool for 10-15% allocation overhead improvement ([30ea1be](https://github.com/CromboJambo/pesti/commit/30ea1bedef9fdd4b4ebbc34f3cc4f59f888fafc9))
* Add ndarray-based CPU reference implementation ([a4e716c](https://github.com/CromboJambo/pesti/commit/a4e716cf4ba31fb599f95612597726925ce5097f))
* Add optimized attention kernel with RoPE caching optimization ([1e23b70](https://github.com/CromboJambo/pesti/commit/1e23b70a2138803a7274567a00b3a33102cc8efe))
* Add optimized CPU fused attention with SIMD and parallelism ([e81baeb](https://github.com/CromboJambo/pesti/commit/e81baebdba2000ea56599b2ea706c1235e8b9fd0))
* add tok/s metric to attention CPU vs GPU benchmark ([c828c06](https://github.com/CromboJambo/pesti/commit/c828c06ac864deeb48c1e0aaca61070fb309e821))
* Add V-weighted sum to fused attention kernel with shared memory softmax ([5a410f1](https://github.com/CromboJambo/pesti/commit/5a410f1559a6838b6f3954e305d98bb7f0d99460))
* add week 20 real tok/s benchmark ([1112881](https://github.com/CromboJambo/pesti/commit/1112881f3e2812d85dc4a94fe9f07ccc5565729b))
* benchmark pesti-runner's own CUDA stack (not llama.cpp FFI) ([6aad26a](https://github.com/CromboJambo/pesti/commit/6aad26a3cadea859505ce09b73f3f55aa463f4d4))
* benchmark pesti-runner's own CUDA stack (not llama.cpp FFI) ([adc541c](https://github.com/CromboJambo/pesti/commit/adc541cc02d9379070791c956924c937f8311162))
* benchmark pesti-runner's own CUDA stack (not llama.cpp FFI) ([de0ce56](https://github.com/CromboJambo/pesti/commit/de0ce56ba6adccfe38a5ee860c44791fa4858210))
* **benchmark:** add pesti-runner vs llama.cpp tok/s benchmark ([077ea28](https://github.com/CromboJambo/pesti/commit/077ea2833ac5d7f9024f8ec88616f15a6209c714))
* **examples:** comprehensive benchmark and validation suite ([edf53df](https://github.com/CromboJambo/pesti/commit/edf53dfece25954c55fc09801d47d641e15aea12))
* fused CUDA kernels for LLM inference ([deadf85](https://github.com/CromboJambo/pesti/commit/deadf8556b1a08fccdf066e36d20ba0a7dafd3a4))
* Implement Parameter-Efficient Fine-Tuning (PEFT) adapters ([726dbd3](https://github.com/CromboJambo/pesti/commit/726dbd3a37a78bb0aeb32e37c5776d73fad890f1))
* **kernel:** cache transposed GPU weights + pre-built dispatch layers ([82a1edb](https://github.com/CromboJambo/pesti/commit/82a1edb51ecc26982fb57ff6759e46b4a5d6b700))
* **kernel:** direct CUDA cuBLAS bridge for true F16 inference (Phase 1) ([75d115d](https://github.com/CromboJambo/pesti/commit/75d115dc3ba2dc859952c8d23d6107b8136fec81))
* **kernel:** direct CUDA cuBLAS bridge for true F16 inference (Phase 1) ([3749a9b](https://github.com/CromboJambo/pesti/commit/3749a9b9ffe83ab93195da850d190c002a8a0099))
* **kernel:** GPU-accelerated attention via candle_bridge ([86de78e](https://github.com/CromboJambo/pesti/commit/86de78e303e4463c52acadc9264a179f7bd86100))
* **kvcache:** implement Q4_K quantized KV cache for reduced memory bandwidth ([70462f9](https://github.com/CromboJambo/pesti/commit/70462f976b1822a34fc0fefbfb22d924c9d95d3b))
* mistral.rs integration with candle tensor backend ([9607688](https://github.com/CromboJambo/pesti/commit/9607688188b4cf346a9a58db7b7706ef59552450))
* **pesti-runner:** prove pure Rust inference path and document F16 optimization target ([bd5bffd](https://github.com/CromboJambo/pesti/commit/bd5bffd542babc0bda77e43c80fd93da2a0abfac))
* SIMD-optimized CPU attention kernel + tok/s benchmark metrics ([c5bdffe](https://github.com/CromboJambo/pesti/commit/c5bdffeccf2e752de4411771c8833111cab55631))
* **slow-friend:** G1 drift signal detection with EMA low-pass reference ([523be1e](https://github.com/CromboJambo/pesti/commit/523be1e081e8551884501f898fdcdd6b990cbee0))
* **slow-friend:** G2 expert scoping prior from stable memory ([ae6ba1c](https://github.com/CromboJambo/pesti/commit/ae6ba1c1d3e6c1a521b9ec2681476461948559cf))
* **slow-friend:** G5 session logging for routing-alignment training data ([b8ac624](https://github.com/CromboJambo/pesti/commit/b8ac624d7a86d1bcdaa0f9e6f7e2238ce173ccc3))
* **slow-friend:** G6 compaction, G7 E2E integration — complete Phase 5 substrate ([01f957e](https://github.com/CromboJambo/pesti/commit/01f957eaf7cb14be691f6d0da5ac681e6cc43c26))
* **slow-friend:** G6 compaction, G7 E2E integration — complete Phase 5 substrate ([a86658f](https://github.com/CromboJambo/pesti/commit/a86658ff4932588c9cd3a1db8f633841331003ac))
* structural tokenizer crate with AST-based tokenization ([623830e](https://github.com/CromboJambo/pesti/commit/623830ee4dbae56ddcabc53896409ba3e8b728e5))
* **train-extract:** Implement training dataset generation pipeline ([74a5156](https://github.com/CromboJambo/pesti/commit/74a51569b462555a9fdffdbb9a04659a516c3ca3))
* **transformer:** end-to-end GPU generation with candle bridge ([2d9984a](https://github.com/CromboJambo/pesti/commit/2d9984a37523cce13381d3fe5771c2f817a67bf0))
* working GEMM-based attention on RTX 5060 Ti + CPU vs GPU benchmark ([1522ff6](https://github.com/CromboJambo/pesti/commit/1522ff610e814db1201fb6d5fa0234f677fdf88d))


### Performance Improvements

* **attention:** Phase 3 - optimized attention kernel with logsumexp trick ([ee6c2ff](https://github.com/CromboJambo/pesti/commit/ee6c2ff134663f415302b97f6dbda30e585f1d84))
* **attention:** Phase 3 - optimized softmax with logsumexp trick ([dea0d06](https://github.com/CromboJambo/pesti/commit/dea0d0687520d1372a5db4b3c8143331b9af309c))
* **cudarc:** Phase 6 cudarc API conformance ([93ce407](https://github.com/CromboJambo/pesti/commit/93ce4076f183a00b01450f2e6e81b3c337feb831))
* **dequant:** Phase 4 - AVX2 SIMD-accelerated dequantization kernels ([0d915f4](https://github.com/CromboJambo/pesti/commit/0d915f4f30d3ca1808d59aa240fbaf3525ebc730))
* **kernel:** optimized CPU GEMM with blocked/tiled computation ([440fd4d](https://github.com/CromboJambo/pesti/commit/440fd4d116db0f35213ca107230e55e52e04af55))
* **kernel:** Phase 1 - optimized CPU GEMM with blocked/tiled computation ([7f22262](https://github.com/CromboJambo/pesti/commit/7f22262be415babd3ceb6e3b257d012f14a098cc))
* **kvcache:** Phase 5 - F16 KV cache optimization (+6.7% tok/s) ([1ff852a](https://github.com/CromboJambo/pesti/commit/1ff852ad2298a9e30fa7e99b2cd119bd0d601e43))
* **memory:** drop context-wide sync after every cuMemAlloc ([6e992cc](https://github.com/CromboJambo/pesti/commit/6e992cc0e5c9ac899e07f55a40b37f1b39764648))
* **quant:** Phase 2 - fused dequantize+GEMM for quantized weights ([e604bc7](https://github.com/CromboJambo/pesti/commit/e604bc7c335e7aed38db9f9face5b3e193c07d3d))


### Reverts

* **benchmark:** use llama.cpp FFI for tokenization, pesti-runner for inference only ([31fd1c8](https://github.com/CromboJambo/pesti/commit/31fd1c8fd69c04348e2b917c692394e9698447c0))
* **cuda:** restore original Phase 1 working CudaBridge implementation ([a575321](https://github.com/CromboJambo/pesti/commit/a5753210ceb9f5d91276042b3553ef819c3ccf37))

<!-- preserved-history -->

# Hand-Written History

Narrative history moved out of README.md on 2026-12-29 (README par-down).
Everything above this marker is regenerated by conventional-changelog on each
release; everything below it is preserved verbatim. CI keys on the
`<!-- preserved-history -->` marker line — don't move or duplicate it.

## Recent Work

### Late December 2026 (post-week-52) — release automation & publishing readiness

- **Release loop closed end-to-end** (v0.1.6→v0.1.8): divergence rebase; changelog preservation marker verified in production across two bot runs; conformance manifest+lock auto-sync fixed (bump-loop and staging glob gaps); stale root Cargo.lock discovered and refreshed.
- **README/CHANGELOG par-down**: README 409 → 259 lines (current-state reference only); narrative history moved below the preservation marker with a regeneration-proof workflow step.
- **crates.io readiness audit + Phase A surgery** (`e55e67b` + `84cdcaf`): version requirements on every versionless path dep (workspace crates → 0.1, gguf → 0.2, mirror-log verified == published 0.1.9); workspace repository metadata; publish-first set (qwen2-bpe, pesti-structural, pesti-expert-cache, pesti-mcp-server) with minimal READMEs; qwen2-bpe packaging-verified; unused plug-in deps pruned (uuid, safetensors — 42/42 safetensors tests re-verified).
- **Roadmap refresh**: root ROADMAP.md rewritten from verified state; docs/ROADMAP.md week-itemization retired (findings already preserved above); dead spec links fixed; stale known-issues lines retired against re-run tests.
- **Dependency security audit + fixes**: cargo audit found 12 vulnerabilities — zip 7.4.0 ×8 (transitive via candle-core 0.10.2's npy module; incl. critical RCE GHSA-m665-v7pm-7grj "Zip Cloaking", patched upstream in 9.0.5), serde_json 1.0.154 ×3, libsqlite3-sys 0.35.0 ×1 (SQLite CVE-2026-119375). Fixed 11 of 12: candle 0.10.2→0.11.1 pulls zip ^9.1.3 (resolves 9.10.1; the documented toolchain blocker was already cleared by 4f60053's 1.101.0 pin) + serde_json lock-bump to 1.0.157. Exposure note: pesti has zero npy/npz usage — vulnerable zip paths were unreachable from our code. Remaining: libsqlite3-sys ≥0.39 needs rusqlite ≥0.42, which hard-conflicts with mirror-log's rusqlite ^0.37 pin (sqlite3 `links` permits one version graph-wide) — blocked on the sibling-repo bump; impact limited to the local state DB.

### Weeks 50-52 — December 2026

- **Qwen4exp native inference** (through stage 6b): decode-phase timing instrumentation and rayon output GEMV, shipped bit-identical (trace md5 verified through every change); expert-slab LRU cache measured a net loss and stays dormant; MoE floor cost model documented in spec §16.8.
- **Repository hygiene**: fossil examples/tests referencing removed APIs deleted; dead state trimmed; unsafe operations wrapped in contained `unsafe {}` blocks; lint inheritance restructured (`[workspace.lints]`) and unused dependencies pruned.
- **CI green after weeks of red**: Kernel Conformance restored by gating candle-core's `cuda` feature behind pesti-runner's `cuda` feature (dummy-backend CPU fallback by design — no nvcc needed on runners). Release & Version Bump repaired end-to-end: hermetic `.deps/llama-cpp-sys-2` reconstruction (crates.io upstream + committed qwen4 pre-tokenizer delta), mirror-lab sibling clone, gcc-13 nvcc host pinning, ubuntu-22.04 runner image. First automated release cut: v0.1.5.

### Weeks 30-49

**Hybrid Architecture Support (Gated DeltaNet + MoE FFN):**
- **Gated DeltaNet layers** — linear attention with gated recurrent state. **Correction (2026-09-12):** the earlier "conformant vs llama.cpp reference (max Δ ~1e-4)" claim was wrong — pesti's native reference is missing conv1d+SiLU, L2 q/k norms, the delta correction term, per-head gated RMSNorm, and the output gate (see [ROADMAP.md](ROADMAP.md))
- **MoE FFN implementation** — router scoring, top-K expert selection, shared expert gating, weighted output combination
- **GGUF tensor mapping** for Qwen3.5 hybrid models (DeltaNet + MoE tensor names and layouts)
- **HybridBlock dispatch** — runtime layer routing between attention and linear-attention blocks
- **Qwen3.5-4B loads natively** (verified via `examples/probe_qwen35_native_load.rs`); DeltaNet reference semantics incomplete per the correction above — the ~12.5 tok/s figure is the llama.cpp-FFI baseline

**Major Architecture Simplification (Weeks 27-29):**
Major refactor completed to improve code maintainability and eliminate technical debt:
- **Removed dead inference engine variants** — consolidated to a single maintained path
- **Cleaned up unused kernel modules** — removed 15+ obsolete GPU kernel implementations
- **Simplified weight caching** — eliminated LRU eviction overhead, now uploads weights once at construction time
- **GQA optimization** — reduced redundant K/V cache transfers across query heads
- **Moved broken/obsolete examples** to `examples-disabled/` (git-tracked, not deleted)

Post-refactor baseline was ~16 tok/s; persistent weight caching + GQA optimizations brought it to ~73 tok/s.

## Conformance Verification (2026-08-22)

Verified against an independent pure-numpy float32 reference on
`qwen2.5-0.5b-instruct-q4_k_m.gguf` (Qwen2.5-0.5B, 24 layers, hidden 896).

**Result (2026-08-22, Q4_K_M, 10-token "fox" prompt, last position):**

| Check | Rust (pesti) | numpy (ref) | Verdict |
|-------|--------------|-------------|---------|
| All 24 layer norms | e.g. L0 3.8732 … L23 50.5135 | L0 3.8731 … L23 50.5135 | max Δ 1e-4 ✅ |
| Pre-head norm | 298.7678 | 298.7678 | Δ 0 ✅ |
| Top-8 token ids | `[220, 1416, 3555, 2585, 1096, 576, 758, 715]` | identical | ✅ |
| Argmax | 220 | 220 | ✅ |
| **Full-vector (896 d × 24 L)** | — | — | max Δ 7.6e-5, corr 1.000000 ✅ |
| **Full logits (151,936 d)** | — | — | max Δ 7.0e-5, corr 1.000000 ✅ |

**VERDICT: PASS** — pesti's full 24-layer forward pass is numerically
conformant with the independent numpy reference to within f32 accumulation
order. The sub-1e-3 deltas are the expected difference between pesti's Rust
Q4_K dequant/accumulation order and gguf's numpy order.

The wiring that was historically buggy is now conformant end-to-end:
QKV **bias** applied, **SwiGLU** = `silu(gate) * up` (sigmoid-based SiLU, not
silu²), **RoPE** at the true token position, and per-head **GQA**
(`n_head=14`, `n_head_kv=2`).

Reproduce:
```bash
MODEL=conformance-corpus/qwen2.5-0.5b-instruct-q4_k_m.gguf

# numpy oracle
python3 conformance-corpus/ref_forward.py "$MODEL" > /tmp/ref_all_layers.txt

# Rust dumper (same output grammar). NOTE: dump_all_layers was quarantined to
# crates/pesti-runner/examples-disabled/ during the Weeks 27-29 simplification —
# copy it back to crates/pesti-runner/examples/ before building.
cargo build -p pesti-runner --release --features cuda --example dump_all_layers
./target/release/examples/dump_all_layers "$MODEL" > /tmp/rust_all_layers.txt

# head-8 / norm / top-8 / argmax diff
python3 conformance-corpus/compare_all_layers.py \
  /tmp/rust_all_layers.txt /tmp/ref_all_layers.txt --tol=1e-3

# gold-standard full-vector diff (all 896 dims × 24 layers + full logits)
python3 conformance-corpus/probe_all_layers.py "$MODEL" --out /tmp/probe_all_layers
./target/release/examples/dump_all_layers --dump /tmp/rust_probe "$MODEL"
python3 conformance-corpus/compare_full_vectors.py \
  /tmp/rust_probe /tmp/probe_all_layers --tol=1e-3
```

## Performance History

### Measured
| Metric | Value | Source |
|--------|-------|--------|
| CPU forward-pass correctness | max per-layer Δ 7.6e-5 vs numpy | `compare_full_vectors.py` |
| pesti-runner F16 GPU inference (current) | **~73 tok/s** (Qwen2.5-0.5B-Instruct, RTX 3070 Ti) | Week 29 measurement after weight caching optimization — point-in-time, no artifact committed |
| pesti-runner post-refactor baseline | ~16 tok/s | After architecture simplification (Weeks 27-28) |
| llama.cpp baseline | 504.04 tok/s (same model/hardware) | Reference comparison |
| llama.cpp FFI runner (TinyLlama-1.1B, CPU) | ~218 tok/s, <3% variance across Q3_K_M–Q8_0 | historical; recorded in `test_models/README.md` (no committed artifact) |

### Optimization Journey
| Phase | Change | Result | Improvement |
|-------|--------|--------|-------------|
| Pre-refactor (Week 25) | F16 compute via cuBLAS Hgemm | 307.68 tok/s | — |
| Post-refactor baseline (Weeks 27-28) | Architecture simplification, dead code removal | ~16 tok/s | Cleaner codebase |
| Week 29 | Persistent weight caching + GQA optimization | **~73 tok/s** | **4.5x speedup** from post-refactor baseline |
| Target | Match llama.cpp baseline | 504.04 tok/s | ~6.9x remaining gap |

### Key Findings (Weeks 26-28)
- **cuBLASLt/CUTLASS integration tested but slower** for LLM decode shapes (m=1, tall-skinny) due to heuristic selection overhead
- **Plain cuBLAS + shape-based algorithm caching** is optimal for current architecture
- **GEMM compute path at practical optimum** — remaining gap stems from non-GEMM operations and memory bandwidth

### Structural Tokenizer Benchmarks
Validated across diverse Rust codebases:
- pesti workspace (450 files): **19.2x** compression vs BPE
- ~/projects/ (5,282 files, 12 projects): **24.0x** compression vs BPE
- ripgrep (110 files): ~23x compression vs BPE

Benchmark infrastructure: `crates/pesti-structural-tokenizer/examples/benchmark.rs`

## Completed Milestones

- [x] GGUF v3 parsing + byte-exact K-family dequantization
- [x] CPU transformer forward pass, **24-layer conformant vs numpy**
- [x] Self-contained GGUF-embedded tokenizer
- [x] CUDA dispatch path (feature-gated)
- [x] Conformance tooling (numpy oracle + full-vector diffs)
- [x] pesti-structural-tokenizer v0.1.2 published to crates.io
- [x] pesti-runner F16 GPU inference — ~73 tok/s achieved after architecture simplification (point-in-time measurement)
- [x] Major codebase simplification and deduplication (Weeks 27-29)
- [x] Persistent GPU weight caching optimization
- [x] **Gated DeltaNet linear attention layers** — Stage 1 (config + loader) landed; native reference corrected 2026-09-12, semantics incomplete (see [ROADMAP.md](ROADMAP.md))
- [x] **MoE FFN implementation** — router, top-K experts, shared expert gating
- [x] **Qwen3.5 hybrid model support** — GGUF tensor mapping + native load verified (`examples/probe_qwen35_native_load.rs`); DeltaNet reference semantics incomplete per correction note
- [x] **pesti-cli binary** — CLI interface for inference with GPU layer control
