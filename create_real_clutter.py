"""
Create clutter dataset from real GPR background (v00 format).

Reads v00 files from a directory, extracts 128x128 (or configurable) patches,
and saves them as gprMax-compatible HDF5 .out files under
output_base/<run_id>/clutter_0001raw/clutter/ so the existing training pipeline
(dataset.py discover_triplets, GPRBscanDataset) can use them.

Usage (run from project root; v00readerV2.py in same dir is used automatically):
  python create_real_clutter.py \\
    --real_data_dir /path/to/GRED_HD \\
    --output_base /nas/DATA1/GPRsimulated_aircavity/test \\
    --patch_ht 128 --patch_wd 128 \\
    [--run_id my_run] [--max_files 10] [--max_patches_per_file 50] [--mute_rows 0]
  Optional: export CURSOR_GPR_PATH=/path/to/dir or --v00_reader_path if v00readerV2 is elsewhere.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime

import h5py
import numpy as np

# Project root on path for optional imports
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

# Default output base and patch size (match training image_size)
DEFAULT_OUTPUT_BASE = "/nas/DATA1/GPRsimulated_aircavity/test"
DEFAULT_PATCH_HT = 128
DEFAULT_PATCH_WD = 128
CLUTTER_SUBDIR = "clutter"
OUT_SUFFIX = ".out"
V00_PATTERN = re.compile(r".*\.v00$", re.IGNORECASE)


def list_v00_files(real_data_dir: str) -> list[str]:
    """Return sorted list of paths to .v00 files under real_data_dir (non-recursive)."""
    if not os.path.isdir(real_data_dir):
        return []
    paths = []
    for name in sorted(os.listdir(real_data_dir)):
        if V00_PATTERN.match(name):
            paths.append(os.path.join(real_data_dir, name))
    return paths


def extract_patches(
    bscan: np.ndarray,
    patch_ht: int,
    patch_wd: int,
    max_patches: int | None,
    mute_rows: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """
    Extract patches of shape (patch_ht, patch_wd) from bscan (time_steps, num_traces).
    Optionally skip top mute_rows when choosing start row. Uses sliding or random sampling.
    """
    H, W = bscan.shape
    if H < patch_ht or W < patch_wd:
        # Resize or pad to at least one patch
        return []
    start_row = mute_rows
    end_row = H - patch_ht + 1
    start_col = 0
    end_col = W - patch_wd + 1
    if start_row >= end_row or start_col >= end_col:
        return []

    positions = []
    # Sliding with step = half patch to get overlapping coverage
    step_h = max(1, patch_ht // 2)
    step_w = max(1, patch_wd // 2)
    for r in range(start_row, end_row, step_h):
        for c in range(start_col, end_col, step_w):
            positions.append((r, c))

    if max_patches is not None and len(positions) > max_patches:
        indices = rng.choice(len(positions), size=max_patches, replace=False)
        positions = [positions[i] for i in indices]

    patches = []
    for r, c in positions:
        patch = bscan[r : r + patch_ht, c : c + patch_wd].copy()
        patches.append(np.asarray(patch, dtype=np.float32))
    return patches


def save_patch_as_out(filepath: str, patch: np.ndarray) -> None:
    """
    Save a 2D patch as gprMax-compatible HDF5 .out (rxs/rx1/Ez).
    dataset.py read_bscan_ez_rx1 expects f['rxs']['rx1']['Ez'][:] -> (time, traces).
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with h5py.File(filepath, "w") as f:
        g_rxs = f.create_group("rxs")
        g_rx1 = g_rxs.create_group("rx1")
        # Store as (patch_ht, patch_wd) so Ez[:] gives 2D
        g_rx1.create_dataset("Ez", data=patch, dtype=np.float32)


def parse_args():
    p = argparse.ArgumentParser(
        description="Create clutter .out files from real GPR v00 background data."
    )
    p.add_argument(
        "--real_data_dir",
        type=str,
        required=True,
        help="Directory containing .v00 files (e.g. GRED_HD survey folder).",
    )
    p.add_argument(
        "--output_base",
        type=str,
        default=DEFAULT_OUTPUT_BASE,
        help=f"Base output directory (default: {DEFAULT_OUTPUT_BASE}). Each run writes to output_base/<run_id>/.",
    )
    p.add_argument(
        "--patch_ht",
        type=int,
        default=DEFAULT_PATCH_HT,
        help="Patch height in time samples (default: 128).",
    )
    p.add_argument(
        "--patch_wd",
        type=int,
        default=DEFAULT_PATCH_WD,
        help="Patch width in traces (default: 128).",
    )
    p.add_argument(
        "--run_id",
        type=str,
        default=None,
        help="Subfolder name under output_base. Default: real_clutter_YYYYMMDD_HHMMSS.",
    )
    p.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Max number of v00 files to process (default: all).",
    )
    p.add_argument(
        "--max_patches_per_file",
        type=int,
        default=None,
        help="Max patches to extract per v00 file (default: all sliding positions).",
    )
    p.add_argument(
        "--mute_rows",
        type=int,
        default=0,
        help="Skip this many top rows when extracting patches (muted/direct-wave zone).",
    )
    p.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Only use the top N rows (time samples) of each B-scan before patch extraction. "
        "Use this if you know the useful depth corresponds to a fixed row count.",
    )
    p.add_argument(
        "--max_depth_m",
        type=float,
        default=None,
        help="Only use data up to this depth (meters) before patch extraction (e.g. 1.5). "
        "Requires --sample_interval_ns and --velocity_m_per_ns unless v00readerV2 depth axis is available.",
    )
    p.add_argument(
        "--sample_interval_ns",
        type=float,
        default=None,
        help="Sampling interval in nanoseconds (needed to convert depth->rows when using --max_depth_m).",
    )
    p.add_argument(
        "--velocity_m_per_ns",
        type=float,
        default=None,
        help="Propagation velocity in m/ns (needed with --max_depth_m). Typical values: ~0.1 (dry) to ~0.06 (wet).",
    )
    p.add_argument(
        "--v00_reader_path",
        type=str,
        default=None,
        help="Path to directory containing v00readerV2.py and gpr_readers (else use CURSOR_GPR_PATH).",
    )
    p.add_argument(
        "--samples_per_trace",
        type=int,
        default=512,
        help="v00 reader fallback: samples per trace (default: 512).",
    )
    p.add_argument(
        "--num_traces",
        type=int,
        default=None,
        help="v00 reader fallback: number of traces (default: infer from file size).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for patch sampling when limiting max_patches_per_file.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    from scripts.v00_reader import load_v00_reader as _load_v00_reader
    read_v00 = _load_v00_reader(
        args.v00_reader_path,
        samples_per_trace=args.samples_per_trace,
        num_traces=args.num_traces,
    )

    v00_files = list_v00_files(args.real_data_dir)
    if not v00_files:
        print(f"No .v00 files found under {args.real_data_dir}", file=sys.stderr)
        sys.exit(1)

    if args.max_files is not None:
        v00_files = v00_files[: args.max_files]
    print(f"Processing {len(v00_files)} v00 file(s).")

    run_id = args.run_id or ("real_clutter_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out_root = os.path.join(args.output_base, run_id)
    # One clutter folder for all patches: clutter_0001raw/clutter/
    clutter_folder = os.path.join(out_root, "clutter_0001raw", CLUTTER_SUBDIR)
    os.makedirs(clutter_folder, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    total_saved = 0
    patch_idx = 0

    for file_idx, v00_path in enumerate(v00_files):
        try:
            bscan = read_v00(v00_path)
        except Exception as e:
            print(f"  Skip {os.path.basename(v00_path)}: {e}", file=sys.stderr)
            continue

        # Limit to top section (quality control): either direct row cap, or depth->row conversion.
        if args.max_rows is not None and args.max_rows > 0:
            bscan = bscan[: args.max_rows, :]
        elif args.max_depth_m is not None and args.max_depth_m > 0:
            # Convert depth (m) to 2-way travel time and then to row count.
            # depth = v * t/2  =>  t = 2*depth/v
            if args.sample_interval_ns is None or args.velocity_m_per_ns is None:
                print(
                    f"  Warn {os.path.basename(v00_path)}: --max_depth_m set but missing "
                    f"--sample_interval_ns/--velocity_m_per_ns; skipping depth crop.",
                    file=sys.stderr,
                )
            else:
                t_ns = (2.0 * float(args.max_depth_m)) / float(args.velocity_m_per_ns)
                max_rows = int(np.floor(t_ns / float(args.sample_interval_ns)))
                if max_rows > 0:
                    bscan = bscan[:max_rows, :]

        patches = extract_patches(
            bscan,
            args.patch_ht,
            args.patch_wd,
            args.max_patches_per_file,
            args.mute_rows,
            rng,
        )
        for patch in patches:
            patch_idx += 1
            name = f"clutter_0001_{patch_idx:04d}{OUT_SUFFIX}"
            out_path = os.path.join(clutter_folder, name)
            save_patch_as_out(out_path, patch)
            total_saved += 1
        print(f"  {os.path.basename(v00_path)} -> {len(patches)} patches")

    print(f"Saved {total_saved} clutter patches to {clutter_folder}")
    print(f"Use with training: --data_root {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
