"""
Build full triplets (raw, labeled, clutter) for training with real clutter and muted target.

Combines target .out files (synthetic hyperbola or direct+hyperbola) with real clutter
.out files: applies muted crop to target T, then saves:
  raw  = T_muted + C  (and optional noise)
  label = T_muted
  clutter = C

Output layout: output_root/clutter_0001raw/raw/, labeled/, clutter/ so that
train.py --data_root output_root works with discover_triplets.

Usage:
  python build_triplets_real_clutter.py \\
    --target_dir /path/to/synthetic_target_out \\
    --clutter_dir /nas/DATA1/GPRsimulated_aircavity/test/run_xxx/clutter_0001raw/clutter \\
    --output_root /nas/DATA1/GPRsimulated_aircavity/test/run_xxx \\
    --n_mute 20
"""

from __future__ import annotations

import argparse
import os
import sys

import h5py
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from dataset import read_bscan_ez_rx1
from scripts.muted_crop import crop_target_muted_region

RAW_PREFIX = "RAW_"
LABEL_PREFIX = "label_"
OUT_SUFFIX = ".out"
CLUTTER_SUBDIR = "clutter"
LABELED_SUBDIR = "labeled"
RAW_DIRNAME = "raw"


def list_out_files(directory: str) -> list[str]:
    """Return sorted paths to .out files in directory (non-recursive)."""
    if not os.path.isdir(directory):
        return []
    paths = []
    for name in sorted(os.listdir(directory)):
        if name.endswith(OUT_SUFFIX):
            paths.append(os.path.join(directory, name))
    return paths


def save_bscan_as_out(filepath: str, bscan: np.ndarray) -> None:
    """Save 2D B-scan as gprMax-compatible HDF5 .out (rxs/rx1/Ez)."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    bscan = np.asarray(bscan, dtype=np.float32)
    with h5py.File(filepath, "w") as f:
        g_rxs = f.create_group("rxs")
        g_rx1 = g_rxs.create_group("rx1")
        g_rx1.create_dataset("Ez", data=bscan, dtype=np.float32)


def parse_args():
    p = argparse.ArgumentParser(
        description="Build raw/labeled/clutter triplets with muted target and real clutter."
    )
    p.add_argument(
        "--target_dir",
        type=str,
        required=True,
        help="Directory containing target .out files (synthetic hyperbola or direct+hyperbola).",
    )
    p.add_argument(
        "--clutter_dir",
        type=str,
        required=True,
        help="Directory containing clutter .out files (e.g. from create_real_clutter.py).",
    )
    p.add_argument(
        "--output_root",
        type=str,
        required=True,
        help="Root under which to create clutter_0001raw/raw/, labeled/, clutter/.",
    )
    p.add_argument(
        "--n_mute",
        type=int,
        default=0,
        help="Number of top rows to zero in target (muted region).",
    )
    p.add_argument(
        "--mute_fraction",
        type=float,
        default=None,
        help="Fraction of height to zero (e.g. 0.2) if n_mute not set.",
    )
    p.add_argument(
        "--max_pairs",
        type=int,
        default=None,
        help="Max number of (target, clutter) pairs to build (default: min of both lists).",
    )
    p.add_argument(
        "--add_noise",
        action="store_true",
        help="Add small random noise to raw (optional N in D=T+C+N).",
    )
    p.add_argument(
        "--noise_std",
        type=float,
        default=0.02,
        help="Std of additive Gaussian noise when --add_noise.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    target_paths = list_out_files(args.target_dir)
    clutter_paths = list_out_files(args.clutter_dir)
    if not target_paths:
        print(f"No .out files in target_dir: {args.target_dir}", file=sys.stderr)
        sys.exit(1)
    if not clutter_paths:
        print(f"No .out files in clutter_dir: {args.clutter_dir}", file=sys.stderr)
        sys.exit(1)

    n_pairs = min(len(target_paths), len(clutter_paths))
    if args.max_pairs is not None:
        n_pairs = min(n_pairs, args.max_pairs)

    base_dir = os.path.join(args.output_root, "clutter_0001raw")
    raw_dir = os.path.join(base_dir, RAW_DIRNAME)
    label_dir = os.path.join(base_dir, LABELED_SUBDIR)
    clutter_out_dir = os.path.join(base_dir, CLUTTER_SUBDIR)
    for d in (raw_dir, label_dir, clutter_out_dir):
        os.makedirs(d, exist_ok=True)

    rng = np.random.default_rng(42)
    for i in range(n_pairs):
        t_path = target_paths[i % len(target_paths)]
        c_path = clutter_paths[i % len(clutter_paths)]
        base_id = f"triplet_{i + 1:04d}"

        try:
            T = read_bscan_ez_rx1(t_path)
            C = read_bscan_ez_rx1(c_path)
        except Exception as e:
            print(f"  Skip pair {i}: {e}", file=sys.stderr)
            continue

        # Align sizes: crop to minimum dimensions
        min_h = min(T.shape[0], C.shape[0])
        min_w = min(T.shape[1], C.shape[1])
        T = T[:min_h, :min_w].copy()
        C = C[:min_h, :min_w].copy()

        T_muted = crop_target_muted_region(
            T,
            n_mute=args.n_mute,
            mute_fraction=args.mute_fraction,
            copy=True,
        )

        raw = T_muted + C
        if args.add_noise:
            raw = raw + rng.normal(0, args.noise_std, raw.shape).astype(np.float32)

        save_bscan_as_out(os.path.join(raw_dir, RAW_PREFIX + base_id + OUT_SUFFIX), raw)
        save_bscan_as_out(os.path.join(label_dir, LABEL_PREFIX + base_id + OUT_SUFFIX), T_muted)
        save_bscan_as_out(os.path.join(clutter_out_dir, base_id + OUT_SUFFIX), C)

    print(f"Built {n_pairs} triplets under {base_dir}")
    print(f"Use with training: --data_root {args.output_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
