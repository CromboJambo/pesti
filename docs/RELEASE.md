# Release Process

## Versioning Strategy

PESTI follows [Semantic Versioning (SemVer)](https://semver.org/) with the following guidelines:

- **MAJOR** (0.x.0): Breaking API changes, significant refactors
- **MINOR** (x.y.0): New features, backwards-compatible additions
- **PATCH** (x.y.z): Bug fixes, internal improvements

## Current Version

**v0.1.5** — cut automatically on 2026-12-29 by the first successful run of the Release & Version Bump workflow (bump commit + tag `v0.1.5` on main). History: v0.1.1 was never cut; the repo's earlier only tag was `v0.1.0-pesti-structural-tokenizer`; the CHANGELOG entry dated 2026-08-05 ("Initial Production Release") records intent, not a published release.

## Release Checklist

### Pre-Release
- [ ] All tests passing (`cargo test --workspace`)
- [ ] Clippy warnings resolved (`cargo clippy --all-features`)
- [ ] Code formatted (`cargo fmt`)
- [ ] Documentation updated
- [ ] CHANGELOG.md generated

### Release Steps

#### Option A: Automated (GitHub Actions)
1. Push to `main` → the "Release & Version Bump" workflow runs automatically (default: patch bump)
2. Or trigger it manually via workflow_dispatch, selecting `patch`, `minor`, or `major`
3. Workflow verifies the build, bumps `[workspace.package]` version (members inherit),
   regenerates CHANGELOG.md, commits, and tags — GITHUB_TOKEN pushes don't re-trigger
   the workflow, so there's no loop

#### Option B: Manual
```bash
# 1. Update version in root Cargo.toml ([workspace.package]) — members inherit
sed -i 's/^version = "[0-9]\+\.[0-9]\+\.[0-9]+"/version = "0.1.6"/g' Cargo.toml

# 2. Align the workspace-excluded crate (members need no edit; pesti-gguf,
#    pesti-expert-cache, and pesti-structural-tokenizer version independently)
sed -i 's/^version = "[0-9]\+\.[0-9]\+\.[0-9]+"/version = "0.1.6"/' crates/pesti-conformance/Cargo.toml

# 3. Regenerate lockfiles with the new versions (no build needed)
cargo metadata --format-version 1 > /dev/null
(cd crates/pesti-conformance && cargo metadata --format-version 1 > /dev/null)

# 4. Regenerate the generated log, preserving hand-written history below the marker
#    (NEW_VERSION = the version you're cutting; layout mirrors release.yml —
#    new-release block first, empty conventional-changelog "unreleased" stub
#    headings filtered out)
NEW_VERSION=0.1.9
{ echo "# Changelog"; echo ""; echo "## [${NEW_VERSION}] - $(date +%Y-%m-%d)"; echo ""; echo "### Changed"; echo "- Bump version to ${NEW_VERSION}"; echo ""; echo "### Added"; git log --pretty=format:"- %s" $(git describe --tags --abbrev=0 HEAD^)..HEAD 2>/dev/null || true; echo ""; conventional-changelog -p angular -r 0 > /tmp/cc_raw.md; sed -E '/^#+ \[\]\(.*\) \([0-9]{4}-[0-9]{2}-[0-9]{2}\)$/d' /tmp/cc_raw.md; echo ""; } > /tmp/cl.md
grep -q '^<!-- preserved-history -->' CHANGELOG.md && sed -n '/^<!-- preserved-history -->/,$p' CHANGELOG.md >> /tmp/cl.md
mv /tmp/cl.md CHANGELOG.md

# 5. Commit and tag
git add Cargo.toml Cargo.lock CHANGELOG.md crates/pesti-conformance/Cargo.toml crates/pesti-conformance/Cargo.lock
git commit -m "chore: bump version to 0.1.6"
git tag v0.1.6
git push
git push origin v0.1.6
```

### Post-Release
- [ ] Verify GitHub Actions workflow ran successfully
- [ ] Check CHANGELOG.md for completeness
- [ ] Announce release (if applicable)

## Breaking Changes in 0.x

Since we're in pre-1.0, breaking changes are expected. They will be:
- Documented in CHANGELOG.md under "Breaking Changes"
- Accompanied by migration notes where possible
- Bumped as MAJOR version (0.x → 0.y)

## Example Release Flow

```bash
# Developer workflow
git checkout main
git pull origin main
cargo test --workspace
cargo clippy --all-features
cargo fmt

# When ready to release
nano RELEASE.md  # Update changelog entries
git add CHANGELOG.md
git commit -m "docs: update CHANGELOG for v0.1.1"

# Trigger automated release (via GitHub UI or CLI)
gh workflow run release.yml -f version_bump=patch
```

## Version Bump Guidelines

| Change Type | Example | Bump Type |
|-------------|---------|-----------|
| Bug fix in dequantization | Fixed Q4_0 dequant error | `patch` (0.1.0 → 0.1.1) |
| New feature | Added Q8_0 support | `minor` (0.1.0 → 0.2.0) |
| Breaking API change | Removed old FFI layer | `major` (0.1.0 → 1.0.0) |

## Notes

- Workspace-managed versions use `version.workspace = true` in package Cargo.toml files
- Root `Cargo.toml` defines the canonical version
- All workspace members inherit from root unless explicitly overridden
