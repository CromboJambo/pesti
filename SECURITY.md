# Security Policy

## Supported Versions

pesti is pre-1.0 and developed as a workspace monorepo; there are no long-term
support branches. Security fixes land on `main` and ship with the next release
tag (automated versioning — see CHANGELOG). Only the latest tagged release is
supported; if you run an older tag, upgrade first before reporting anything
against it.

| Version | Supported |
|---------|-----------|
| Latest `v0.1.x` tag | :white_check_mark: |
| Older tags / in-development commits | :x: |

## Scope

**In scope:** the Rust workspace in this repository (inference engine, kernels,
GGUF/safetensors loading, state persistence, MCP server), the build and release
automation, and dependency versions as resolved by `Cargo.lock`.

**Out of scope:** upstream-dependency issues that are already fixed in a newer
upstream release (report those upstream; a version bump here to pick up the fix
is in scope), llama.cpp FFI backend behavior not originating from pesti's own
patches, social engineering, and fleet infrastructure.

## Reporting a Vulnerability

Report privately through GitHub private vulnerability reporting for this
repository, or email projects@crombo.dev. Do not open a public issue for an
unpatched vulnerability.

This is a small best-effort project: expect acknowledgment within about a week.
Accepted fixes land on `main` with a CHANGELOG entry once verified against the
test suite and conformance gates. If a fix requires a breaking change, the
report thread discusses migration before release.

## Dependency Posture

- `cargo audit` runs as a CI gate (`.github/workflows/audit.yml`) on push, PR,
  and a weekly schedule — the schedule catches RUSTSEC-only advisories that
  never surface as Dependabot alerts against an unchanged lockfile. It parses
  `Cargo.lock` directly, so it works in a bare checkout.
- No Dependabot cargo version updates: this workspace requires the mirror-lab
  sibling clone and a `.deps/` llama-cpp reconstruction for *any* cargo
  resolution (verified 2026-12-29 — fresh-clone `cargo metadata` fails on the
  durable-objects path dep), and Dependabot does neither. Version bumps are
  done manually on dev machines; security coverage is the audit gate above.
- Status at 2026-12-29: **0 known vulnerabilities**. Remaining advisories are
  warnings-class (unmaintained/yanked transitives), tracked in ROADMAP known
  issues.
- Policy: no silent ignores. Any future `.cargo/audit.toml` ignore carries a
  written justification — mechanism, why it is safe here, and the upstream
  change that triggers revisit.