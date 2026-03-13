"""
Inspect one raw and one label .out file side-by-side to verify label content.
If the label looks like the raw (direct wave bright, hyperbola faint), the model
will learn "target = direct wave" instead of "target = hyperbola".
Labels should be masks: 1 on hyperbola only, 0 elsewhere.
"""

import argparse
import os
import sys

import numpy as np

from dataset import DATA_ROOT, discover_pairs, preprocess_bscan


def read_bscan(filepath: str) -> np.ndarray:
    import h5py
    with h5py.File(filepath, "r") as f:
        if "rxs" not in f or "rx1" not in f["rxs"]:
            raise ValueError(f"No rxs/rx1 in {filepath}")
        ez = np.asarray(f["rxs"]["rx1"]["Ez"][:], dtype=np.float32)
    ez = np.squeeze(ez)
    if ez.ndim == 1:
        ez = ez[:, np.newaxis]
    return ez


def parse_args():
    p = argparse.ArgumentParser(description="Inspect raw vs label content (check if label is a mask)")
    p.add_argument("--data_root", type=str, default=os.environ.get("GPR_DATA_ROOT", DATA_ROOT))
    p.add_argument("--folder", type=int, default=6, help="e.g. 6 for clutter_0006raw")
    p.add_argument("--output_dir", type=str, default="inspect_labels")
    p.add_argument("--sample_idx", type=int, default=0, help="Which pair (0-based) to plot")
    return p.parse_args()


def main():
    args = parse_args()
    folder_name = f"clutter_{args.folder:04d}raw"
    pairs = discover_pairs(data_root=args.data_root, clutter_dirs=[folder_name])
    if not pairs:
        print(f"No pairs in {folder_name} under {args.data_root}", file=sys.stderr)
        sys.exit(1)
    idx = min(args.sample_idx, len(pairs) - 1)
    raw_path, label_path = pairs[idx]
    print(f"Raw:  {raw_path}")
    print(f"Label: {label_path}")

    raw = read_bscan(raw_path)
    label = read_bscan(label_path)
    min_t = min(raw.shape[0], label.shape[0])
    min_r = min(raw.shape[1], label.shape[1])
    raw_crop = raw[:min_t, :min_r]
    label_crop = label[:min_t, :min_r]

    print(f"\nRaw  shape {raw_crop.shape}  min={raw_crop.min():.4f}  max={raw_crop.max():.4f}  mean={raw_crop.mean():.4f}")
    print(f"Label shape {label_crop.shape}  min={label_crop.min():.4f}  max={label_crop.max():.4f}  mean={label_crop.mean():.4f}")

    # Resize to 128x128 for a compact view (same as training)
    raw_prep = preprocess_bscan(raw_crop, target_size=(128, 128), scale_labels_0_1=False, contrast_enhance="none")
    label_prep = preprocess_bscan(label_crop, target_size=(128, 128), scale_labels_0_1=True, contrast_enhance="none")
    print(f"After prep (128x128, label scaled [0,1]): raw min/max={raw_prep.min():.4f}/{raw_prep.max():.4f}  label min/max={label_prep.min():.4f}/{label_prep.max():.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(raw_prep, aspect="auto", cmap="gray")
    axes[0].set_title("Raw (preprocessed)")
    axes[0].axis("off")
    axes[1].imshow(label_prep, aspect="auto", cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Label (preprocessed, [0,1])")
    axes[1].axis("off")
    plt.suptitle("If label looks like raw → model learns target = direct wave. Label should be mask (hyperbola=1, rest=0).")
    plt.tight_layout()
    out_path = os.path.join(args.output_dir, "raw_vs_label.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
