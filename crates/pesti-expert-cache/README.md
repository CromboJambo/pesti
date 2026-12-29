# pesti-expert-cache

Three-tier expert memory for Mixture-of-Experts models: VRAM → RAM → SSD,
with eviction and prefetch policies tuned for sparse expert activation.

Used by the native inference path in `pesti-runner` when running MoE
checkpoints that don't fit entirely in GPU memory.

Part of the [PESTI workspace](https://github.com/CromboJambo/pesti). AGPL-3.0-or-later.