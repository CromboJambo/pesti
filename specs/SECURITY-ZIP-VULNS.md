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

**Corrected 2026-12-26 during ADR-019-A1 execution**: bumping candle-core to 0.11.1 does NOT clear these alerts. `mistralrs-core 0.8.1` (the latest published release) pins candle-nn/candle-core to 0.10.x, so zip 7.4.0 remains in the dependency graph via:

```
pesti-runner → mistralrs-core 0.8.1 → candle-nn 0.10.x → candle-core 0.10.2 → zip 7.4.0
```

A direct candle bump to 0.11.1 would add a *second* candle version to the tree (verified: both coexist in `cargo tree`) while the vulnerable branch survives — zero security gain, added complexity. The alerts are blocked on mistralrs, not on pesti's manifests or the toolchain.

### Option A: Track mistralrs-core (primary path)
Watch for a mistralrs-core release that migrates to candle 0.11+ (which carries `zip ^9.1.3`). When it lands: bump mistralrs + candle stack together, and bump the toolchain to ≥1.100 in the same change (candle 0.11's tree requires smallvec 2.x → rustc 1.100+; ADR-019-A1 covers the toolchain mechanics).

**Effort**: Low when unblocked (dependency bumps)  
**Timeline**: Unknown — depends on upstream mistralrs release cadence

### Option B: Architectural — drop or replace mistralrs-core
pesti-runner's GPU path is cudarc-based; mistralrs serves a narrower role. Removing or replacing it would eliminate the candle 0.10 branch entirely and unblock the zip fix immediately.

**Effort**: High (architectural decision + migration work)  
**Status**: Separate project question, not a security-fix task

### Option C: Fork/vendor mistralrs with candle pinned to 0.11
Rejected per ADR-019 vendoring stance: permanent divergence from upstream for a transitive dependency patch; the riod/guard vendoring pattern exists for API-surface pins, not this.

## Recommendation

**Option A (track mistralrs)** as the primary path; interim risk posture stands as assessed above. Option B is worth an architectural conversation if pesti's mistralrs usage stays narrow — it would dissolve this class of problem (transitive candle/zip vulns via a stalled upstream) permanently.

## References

- Dependabot alerts: https://github.com/CromboJambo/pesti/security/dependabot
- zip-rs/zip security advisories: https://github.com/zip-rs/zip/security/advisories
- candle-core 0.11.1 dependencies: https://crates.io/crates/candle-core/0.11.1/dependencies
- ADR-019 (toolchain pinning): `specs/ADRs/ADR-019*.md`