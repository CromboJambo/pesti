#!/usr/bin/env python3
"""Build-time PTX kernel quality check.

Adapted from Strata's tools/check_cuda_spills.py.

Rules:
1. Every PESTI-written PTX kernel must register STACK: 0 and LOCAL: 0 (no spills)
2. Exceptions tracked in ptx_spill_baseline.json with strict maximums
3. Regressions above baseline cause the check to fail

Usage:
    python tools/check_ptx_spills.py [PTX_DIR] [--update-baseline] [--verbose]

Exit codes:
    0 — all kernels within baseline
    1 — regression detected (kernels exceed baseline)
    2 — usage error / missing files
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Default PTX directory relative to repo root
DEFAULT_PTX_DIR = "crates/pesti-runner/src/kernel/ptx"
BASELINE_FILE = "tools/ptx_spill_baseline.json"

# Regex patterns for parsing PTX register allocation
STACK_RE = re.compile(r"\.reg\s+\.b\d+\s+stack\[(\d+)\]", re.IGNORECASE)
LOCAL_RE = re.compile(r"\.local\s+(\.\w+)\s+(\w+)\[(\d+)\]", re.IGNORECASE)
KERNEL_RE = re.compile(r"\.entry\s+(\w+)", re.IGNORECASE)


def parse_ptx_spills(ptx_path: Path) -> Dict[str, Dict[str, int]]:
    """Parse a PTX file and extract stack/local register counts per kernel.

    Returns dict: {kernel_name: {"stack": N, "local": M}}
    """
    content = ptx_path.read_text()
    kernels: Dict[str, Dict[str, int]] = {}

    # Find all kernel entries
    for match in KERNEL_RE.finditer(content):
        kernel_name = match.group(1)
        # Extract the kernel body (from .entry to next .entry or end of file)
        start = match.start()
        next_entry = content.find(".entry", match.end())
        if next_entry == -1:
            next_entry = len(content)
        body = content[start:next_entry]

        # Count stack registers (shared memory spills show up as .reg .bXX stack[N])
        stack_count = 0
        for stack_match in STACK_RE.finditer(body):
            stack_count += int(stack_match.group(1))

        # Count local registers (local memory spills)
        local_count = 0
        for local_match in LOCAL_RE.finditer(body):
            local_count += int(local_match.group(3))

        kernels[kernel_name] = {"stack": stack_count, "local": local_count}

    return kernels


def load_baseline(baseline_path: Path) -> Dict[str, Dict[str, int]]:
    """Load the spill baseline JSON file."""
    if not baseline_path.exists():
        return {}
    with open(baseline_path) as f:
        return json.load(f)


def save_baseline(baseline_path: Path, data: Dict[str, Dict[str, int]]) -> None:
    """Save the spill baseline JSON file."""
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    with open(baseline_path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def check_kernels(
    ptx_dir: Path,
    baseline: Dict[str, Dict[str, int]],
    verbose: bool = False,
) -> Tuple[List[str], List[str]]:
    """Check all PTX kernels against baseline.

    Returns (regressions, warnings).
    """
    regressions: List[str] = []
    warnings: List[str] = []
    checked_files = 0

    for ptx_file in sorted(ptx_dir.glob("*.ptx")):
        if not ptx_file.exists():
            continue

        kernels = parse_ptx_spills(ptx_file)
        if not kernels:
            if verbose:
                print(f"  SKIP {ptx_file.name}: no kernels found")
            continue

        checked_files += 1
        for kernel_name, spills in kernels.items():
            key = f"{ptx_file.stem}::{kernel_name}"
            baseline_entry = baseline.get(key)

            if baseline_entry is None:
                # New kernel — warn but don't fail
                warnings.append(
                    f"NEW KERNEL {key}: stack={spills['stack']} local={spills['local']} "
                    f"(add to baseline)"
                )
                continue

            # Check for regressions
            if spills["stack"] > baseline_entry.get("stack", 0):
                regressions.append(
                    f"REGRESSION {key}: stack {baseline_entry['stack']} → {spills['stack']}"
                )
            if spills["local"] > baseline_entry.get("local", 0):
                regressions.append(
                    f"REGRESSION {key}: local {baseline_entry['local']} → {spills['local']}"
                )

            if verbose:
                status = "OK" if not any(r.startswith(f"REGRESSION {key}") for r in regressions) else "FAIL"
                print(
                    f"  {status} {key}: stack={spills['stack']} local={spills['local']} "
                    f"(baseline: stack={baseline_entry.get('stack', '?')} "
                    f"local={baseline_entry.get('local', '?')})"
                )

    if verbose and checked_files == 0:
        print(f"WARNING: No PTX files found in {ptx_dir}")

    return regressions, warnings


def update_baseline(ptx_dir: Path, baseline_path: Path) -> Dict[str, Dict[str, int]]:
    """Update the baseline file with current measurements."""
    new_baseline: Dict[str, Dict[str, int]] = {}

    for ptx_file in sorted(ptx_dir.glob("*.ptx")):
        kernels = parse_ptx_spills(ptx_file)
        for kernel_name, spills in kernels.items():
            key = f"{ptx_file.stem}::{kernel_name}"
            new_baseline[key] = spills

    save_baseline(baseline_path, new_baseline)
    print(f"Updated baseline with {len(new_baseline)} kernel entries")
    return new_baseline


def main() -> int:
    parser = argparse.ArgumentParser(description="PTX kernel spill checker")
    parser.add_argument(
        "ptx_dir",
        nargs="?",
        default=DEFAULT_PTX_DIR,
        help=f"Directory containing PTX files (default: {DEFAULT_PTX_DIR})",
    )
    parser.add_argument(
        "--baseline",
        default=BASELINE_FILE,
        help=f"Path to baseline JSON file (default: {BASELINE_FILE})",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Update baseline with current measurements and exit",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show per-kernel results",
    )
    args = parser.parse_args()

    ptx_dir = Path(args.ptx_dir)
    baseline_path = Path(args.baseline)

    if not ptx_dir.exists():
        print(f"ERROR: PTX directory not found: {ptx_dir}", file=sys.stderr)
        return 2

    if args.update_baseline:
        update_baseline(ptx_dir, baseline_path)
        return 0

    baseline = load_baseline(baseline_path)
    regressions, warnings = check_kernels(ptx_dir, baseline, verbose=args.verbose)

    for warning in warnings:
        print(f"WARNING: {warning}")

    if regressions:
        print(f"\nFAILED: {len(regressions)} regression(s) detected:", file=sys.stderr)
        for reg in regressions:
            print(f"  {reg}", file=sys.stderr)
        return 1

    total_kernels = sum(
        len(parse_ptx_spills(f)) for f in ptx_dir.glob("*.ptx") if f.exists()
    )
    print(f"PASSED: {total_kernels} kernel(s) checked, no regressions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
