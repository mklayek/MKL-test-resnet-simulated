"""
Plot clutter .out files (gprMax-style HDF5) and save PNGs.

Reads each file's B-scan from: rxs/rx1/Ez (same as dataset.py).
Saves images to an output folder (default: <input_dir>/png).
"""

from __future__ import annotations

import argparse
import os
from typing import Iterable

import h5py
import numpy as np


def read_bscan_out(path: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        ez = np.asarray(f["rxs"]["rx1"]["Ez"][:], dtype=np.float32)
    ez = np.squeeze(ez)
    if ez.ndim == 1:
        ez = ez[:, np.newaxis]
    return ez


def list_out_files(input_dir: str) -> list[str]:
    if not os.path.isdir(input_dir):
        return []
    paths: list[str] = []
    for name in sorted(os.listdir(input_dir)):
        if name.startswith("."):
            continue
        if name.lower().endswith(".out"):
            paths.append(os.path.join(input_dir, name))
    return paths


def robust_vmin_vmax(x: np.ndarray, p_lo: float, p_hi: float) -> tuple[float, float]:
    lo, hi = np.percentile(x, [p_lo, p_hi])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return float(np.min(x)), float(np.max(x))
    return float(lo), float(hi)


def chunks(xs: Iterable[str], n: int) -> Iterable[list[str]]:
    batch: list[str] = []
    for x in xs:
        batch.append(x)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch


def parse_args():
    p = argparse.ArgumentParser(description="Plot clutter .out files and save PNGs.")
    p.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing clutter .out files (e.g. .../clutter_0001raw/clutter).",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Where to save PNGs (default: <input_dir>/png).",
    )
    p.add_argument("--max_files", type=int, default=50, help="Max .out files to plot (default: 50).")
    p.add_argument("--p_lo", type=float, default=2.0, help="Lower percentile for display scaling (default: 2).")
    p.add_argument("--p_hi", type=float, default=98.0, help="Upper percentile for display scaling (default: 98).")
    p.add_argument("--cmap", type=str, default="gray", help="Matplotlib colormap (default: gray).")
    p.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="PNG DPI (default: 150).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    out_dir = args.output_dir or os.path.join(args.input_dir, "png")
    os.makedirs(out_dir, exist_ok=True)

    paths = list_out_files(args.input_dir)
    if not paths:
        raise SystemExit(f"No .out files found under: {args.input_dir}")

    if args.max_files is not None:
        paths = paths[: args.max_files]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for path in paths:
        bscan = read_bscan_out(path)
        vmin, vmax = robust_vmin_vmax(bscan, args.p_lo, args.p_hi)

        base = os.path.splitext(os.path.basename(path))[0]
        png_path = os.path.join(out_dir, base + ".png")

        fig = plt.figure(figsize=(6, 4))
        ax = fig.add_subplot(1, 1, 1)
        im = ax.imshow(bscan, aspect="auto", cmap=args.cmap, vmin=vmin, vmax=vmax)
        ax.set_title(base)
        ax.set_xlabel("Trace")
        ax.set_ylabel("Time sample")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(png_path, dpi=args.dpi)
        plt.close(fig)

    print(f"Saved {len(paths)} PNG(s) to {os.path.abspath(out_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

