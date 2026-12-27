# Security Advisory: Transitive Dependency Vulnerabilities (zip crate)

**Date**: 2026-12-26  
**Status**: Documented risk — no immediate action required  
**Severity**: Critical (1), High (3), Medium (1) per GitHub Dependabot

## Summary

GitHub Dependabot flagged 5 vulnerabilities in the `zip` crate (versions 7.x):
- **Critical**: Zip Cloaking RCE via dual-header inconsistencies (arbitrary file overwrite)
- **High**: Legacy Shrink/Reduce/Implode decoder DoS from attacker-controlled ZIP64 size
- **High**: Arbitrary file write outside extraction directory (symlink validation bypass)
- **High**: Unbounded symlink-target handling can abort or exhaust memory during extraction
- **Medium**: AES Entry HMAC authentication bypass on premature EOF

All five are fixed in `zip` 9.0.0+ (critical fix in 9.0.5).

## Root Cause

The vulnerable `zip 7.4.0` enters pesti's dependency tree transitively:
```
pesti-runner → mistralrs-core 0.8.1 → candle-core 0.10.2 → zip 7.4.0
```

candle-core 0.11.1 uses `zip ^9.1.3` (all fixes included), but upgrading requires:
- `smallvec 2.x` → rustc 1.100+
- Conflicts with ADR-019's pinned toolchain (rustc 1.97.1)

## Risk Assessment

**Attack surface**: Limited. The `zip` crate is used by candle-core for model file extraction during loading. Pesti loads models from:
1. Local filesystem (user-controlled, trusted)
2. HuggingFace Hub downloads (HTTPS, checksum-verified by safetensors/candle)
3. Internal fleet storage (Tailscale-networked, authenticated)

Exploitation requires an attacker to supply a maliciously crafted zip file that bypasses all transport/auth layers above. This is a **supply-chain attack vector**, not a runtime vulnerability in pesti's inference path.

**Current mitigation**: None beyond trust in model sources. The vulnerabilities are in the *extraction* logic, not inference computation.

## Resolution Path

Two options, in priority order:

### Option A: Toolchain Bump (Preferred)
Update rust-toolchain.toml from 1.97.1 → 1.100+ and upgrade candle-core to 0.11.1.

**Prerequisites**:
- Verify all workspace crates build/test under 1.100+
- Check for other MSRV conflicts in the dependency tree
- Update ADR-019 with rationale and migration plan

**Effort**: Medium (1–2 days including validation)  
**Risk**: Low (candle-core 0.10→0.11 is semver-compatible; CUDA bridge unchanged)

### Option B: Wait for Backport
Monitor candle-core for a 0.10.x patch release that backports the zip 9.x fix without pulling smallvec 2.x.

**Likelihood**: Low. candle-core follows semver strictly; backporting a major dependency bump to a minor version is unlikely unless there's strong user demand.

**Effort**: Zero (passive monitoring)  
**Risk**: Medium (vulnerabilities remain unpatched indefinitely)

## Recommendation

**Pursue Option A** when the next scheduled toolchain review occurs. The critical RCE warrants resolution before any production deployment where pesti processes untrusted model files. For current fleet usage (trusted internal models only), the risk is acceptable short-term.

## References

- Dependabot alerts: https://github.com/CromboJambo/pesti/security/dependabot
- zip-rs/zip security advisories: https://github.com/zip-rs/zip/security/advisories
- candle-core 0.11.1 dependencies: https://crates.io/crates/candle-core/0.11.1/dependencies
- ADR-019 (toolchain pinning): `specs/ADRs/ADR-019*.md`