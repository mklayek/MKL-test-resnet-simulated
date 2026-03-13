"""
Transform real B-scan images (PNG/JPG) into the input format expected by the trained model.

Reads images from the source directory, applies the same preprocessing stored in the
checkpoint (log, TVG, robust norm, contrast, background removal, resize), and saves
the result as float32 .npy arrays. Use these with run_real_cavity.py --input_dir <transformed>.

Usage:
  1. Transform images:
     python transform_real_to_model_input.py \\
       --checkpoint /data1/mklresnetchecks/trainmute/exp_20260310_103307_60151caa/fold_0/checkpoint_best.pt \\
       --input_dir "/nas/DATA1/GPRDATA_opendata/original/train/images/TS_B scan_cavity_asymmetry" \\
       --output_dir /nas/DATA1/GPRsimulated_aircavity/test/transformed

  2. Run inference on transformed data:
     python run_real_cavity.py \\
       --checkpoint .../checkpoint_best.pt \\
       --input_dir /nas/DATA1/GPRsimulated_aircavity/test/transformed \\
       --output_dir /nas/DATA1/GPRsimulated_aircavity/test --num_samples 20
"""

import argparse
import os
import sys

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from dataset import preprocess_bscan

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_image(filepath: str) -> np.ndarray:
    """Read one B-scan from PNG/JPG; return 2D float32 in [0, 1]."""
    try:
        import cv2
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    except ImportError:
        from PIL import Image
        img = np.array(Image.open(filepath).convert("L"))
    if img is None:
        raise ValueError(f"Failed to read: {filepath}")
    return img.astype(np.float32) / 255.0


def discover_images(input_dir: str) -> list[str]:
    """Return sorted list of image paths under input_dir."""
    if not os.path.isdir(input_dir):
        return []
    paths = []
    for name in sorted(os.listdir(input_dir)):
        if any(name.lower().endswith(ext) for ext in IMAGE_EXTENSIONS):
            paths.append(os.path.join(input_dir, name))
    return paths


def parse_args():
    p = argparse.ArgumentParser(
        description="Transform real B-scan images to model input format (checkpoint preprocessing)"
    )
    p.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint_best.pt (for preprocessing args)")
    p.add_argument(
        "--input_dir",
        type=str,
        default="/nas/DATA1/GPRDATA_opendata/original/train/images/TS_B scan_cavity_asymmetry",
        help="Directory of PNG/JPG B-scan images",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="/nas/DATA1/GPRsimulated_aircavity/test/transformed",
        help="Where to save .npy transformed arrays",
    )
    p.add_argument("--num_samples", type=int, default=None, help="Max number to transform (default: all)")
    return p.parse_args()


def main():
    args = parse_args()

    ckpt_path = os.path.abspath(args.checkpoint)
    if not os.path.isfile(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}", file=sys.stderr)
        sys.exit(1)

    state = torch.load(ckpt_path, map_location="cpu")
    ckpt_args = state.get("args", {})
    img_size = ckpt_args.get("image_size", [128, 128])
    if isinstance(img_size, list):
        img_size = tuple(img_size)
    else:
        img_size = tuple(img_size)

    apply_log = ckpt_args.get("apply_log", False)
    apply_tvg = ckpt_args.get("apply_tvg", False)
    apply_robust = ckpt_args.get("apply_robust_norm", False)
    contrast = ckpt_args.get("contrast_enhance", "none")
    perc = ckpt_args.get("contrast_percentiles", [2.0, 98.0])
    if isinstance(perc, (list, tuple)) and len(perc) >= 2:
        contrast_percentiles = (float(perc[0]), float(perc[1]))
    else:
        contrast_percentiles = (2.0, 98.0)
    apply_background_removal = ckpt_args.get("apply_background_removal", False)
    background_removal_method = ckpt_args.get("background_removal_method", "mean")

    print(
        f"Preprocessing from checkpoint: log={apply_log}, tvg={apply_tvg}, robust={apply_robust}, "
        f"contrast={contrast}, background_removal={apply_background_removal}, image_size={img_size}"
    )

    input_dir = os.path.abspath(args.input_dir)
    if not os.path.isdir(input_dir):
        print(f"Input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    image_paths = discover_images(input_dir)
    if not image_paths:
        print(f"No PNG/JPG images in {input_dir}", file=sys.stderr)
        sys.exit(1)
    if args.num_samples is not None:
        image_paths = image_paths[: args.num_samples]

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Transforming {len(image_paths)} images -> {args.output_dir}")

    for img_path in image_paths:
        try:
            raw = read_image(img_path)
        except Exception as e:
            print(f"  Skip {os.path.basename(img_path)}: {e}", file=sys.stderr)
            continue
        if raw.ndim != 2:
            print(f"  Skip {os.path.basename(img_path)}: expected 2D", file=sys.stderr)
            continue

        transformed = preprocess_bscan(
            raw,
            apply_log=apply_log,
            apply_tvg=apply_tvg,
            apply_robust_norm=apply_robust,
            target_size=img_size,
            scale_labels_0_1=False,
            contrast_enhance=contrast,
            contrast_percentiles=contrast_percentiles,
            apply_background_removal=apply_background_removal,
            background_removal_method=background_removal_method,
        )
        base = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(args.output_dir, f"{base}.npy")
        np.save(out_path, transformed.astype(np.float32))
        print(f"  Saved {out_path}")

    print(f"Done. Transformed {len(image_paths)} files in {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
