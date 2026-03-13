"""
Run the best model on real B-scan images (PNG/JPG) and save target vs background separation.

No labels: output is a 3-panel figure per image: Raw (preprocessed) | Target (hyperbola) | Background.
Uses the same checkpoint and preprocessing as run_best_on_folder6.py so input matches training.

Example (real cavity data and trainmute checkpoint):
  python run_real_cavity.py \\
    --checkpoint /data1/mklresnetchecks/trainmute/exp_20260310_103307_60151caa/fold_0/checkpoint_best.pt \\
    --input_dir "/nas/DATA1/GPRDATA_opendata/original/train/images/TS_B scan_cavity_asymmetry" \\
    --output_dir /nas/DATA1/GPRsimulated_aircavity/test \\
    --num_samples 20
"""

import argparse
import os
import sys

import numpy as np
import torch

# Ensure project root is on path when run from resnet directory
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from dataset import preprocess_bscan
from model import GPRResNetSplit

# Supported image extensions and preprocessed .npy
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
NPY_EXTENSION = ".npy"


def read_bscan_image(filepath: str) -> np.ndarray:
    """Read one B-scan from PNG/JPG; return 2D float32 (grayscale)."""
    path_lower = filepath.lower()
    if not any(path_lower.endswith(ext) for ext in IMAGE_EXTENSIONS):
        raise ValueError(f"Unsupported image format: {filepath}")

    try:
        import cv2
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    except ImportError:
        from PIL import Image
        img = np.array(Image.open(filepath).convert("L"))
    if img is None:
        raise ValueError(f"Failed to read image: {filepath}")
    return img.astype(np.float32) / 255.0


def read_preprocessed_npy(filepath: str) -> np.ndarray:
    """Load a preprocessed .npy from transform_real_to_model_input.py; return 2D float32."""
    x = np.load(filepath)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {x.shape}")
    return np.asarray(x, dtype=np.float32)


def discover_inputs(input_dir: str) -> list[str]:
    """Return sorted list of input paths: .npy (preprocessed) or image files."""
    if not os.path.isdir(input_dir):
        return []
    paths = []
    for name in sorted(os.listdir(input_dir)):
        low = name.lower()
        if low.endswith(NPY_EXTENSION) or any(low.endswith(ext) for ext in IMAGE_EXTENSIONS):
            paths.append(os.path.join(input_dir, name))
    return paths


def is_preprocessed_npy(filepath: str) -> bool:
    """True if file is a .npy saved by transform_real_to_model_input.py (skip preprocessing)."""
    return filepath.lower().endswith(NPY_EXTENSION)


def parse_args():
    p = argparse.ArgumentParser(
        description="Run best model on real B-scan images (PNG/JPG); save target vs background"
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to best model (e.g. .../fold_0/checkpoint_best.pt)",
    )
    p.add_argument(
        "--input_dir",
        type=str,
        default="/nas/DATA1/GPRDATA_opendata/original/train/images/TS_B scan_cavity_asymmetry",
        help="Directory of PNG/JPG B-scan images",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="/nas/DATA1/GPRsimulated_aircavity/test",
        help="Where to save 3-panel figures",
    )
    p.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Max number of images to process (default: all)",
    )
    p.add_argument("--gpu", type=int, default=None, choices=[0, 1, 2, 3, 4])
    p.add_argument("--no_cuda", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.gpu is not None and not args.no_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")

    ckpt_path = os.path.abspath(args.checkpoint)
    if not os.path.isfile(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}", file=sys.stderr)
        sys.exit(1)

    state = torch.load(ckpt_path, map_location="cpu")
    ckpt_args = state.get("args", {})
    latent_dim = ckpt_args.get("latent_dim", 512)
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
        f"contrast={contrast}, background_removal={apply_background_removal}"
    )

    model = GPRResNetSplit(
        in_channels=1,
        latent_dim=latent_dim,
        encoder_pretrained=False,
        image_size=img_size,
    )
    state_dict = state["model_state_dict"]
    if next(iter(state_dict.keys()), "").startswith("module."):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()

    input_dir = os.path.abspath(args.input_dir)
    if not os.path.isdir(input_dir):
        print(f"Input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    input_paths = discover_inputs(input_dir)
    if not input_paths:
        print(f"No .npy or PNG/JPG files in {input_dir}", file=sys.stderr)
        sys.exit(1)
    if args.num_samples is not None:
        input_paths = input_paths[: args.num_samples]
    n_preprocessed = sum(1 for p in input_paths if is_preprocessed_npy(p))
    print(f"Processing {len(input_paths)} inputs from {input_dir} ({n_preprocessed} preprocessed .npy)")

    os.makedirs(args.output_dir, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved = 0
    with torch.no_grad():
        for idx, inp_path in enumerate(input_paths):
            if is_preprocessed_npy(inp_path):
                try:
                    raw_prep = read_preprocessed_npy(inp_path)
                except Exception as e:
                    print(f"  Skip {os.path.basename(inp_path)}: {e}", file=sys.stderr)
                    continue
            else:
                try:
                    raw = read_bscan_image(inp_path)
                except Exception as e:
                    print(f"  Skip {os.path.basename(inp_path)}: {e}", file=sys.stderr)
                    continue
                if raw.ndim != 2:
                    print(f"  Skip {os.path.basename(inp_path)}: expected 2D, got {raw.ndim}D", file=sys.stderr)
                    continue
                raw_prep = preprocess_bscan(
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
            x = torch.from_numpy(raw_prep).float().unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)

            target_out, background_out, _, _ = model(x)
            target_out = target_out.cpu().squeeze().numpy()
            background_out = background_out.cpu().squeeze().numpy()

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(raw_prep, aspect="auto", cmap="gray")
            axes[0].set_title("Raw (preprocessed)")
            axes[0].axis("off")

            t_min, t_max = float(np.min(target_out)), float(np.max(target_out))
            if t_max <= t_min:
                t_min, t_max = 0.0, 1.0
            axes[1].imshow(target_out, aspect="auto", cmap="gray", vmin=t_min, vmax=t_max)
            axes[1].set_title(f"Target (hyperbola) [{t_min:.3f}-{t_max:.3f}]")
            axes[1].axis("off")

            b_min, b_max = float(np.min(background_out)), float(np.max(background_out))
            if b_max <= b_min:
                b_min, b_max = 0.0, 1.0
            axes[2].imshow(background_out, aspect="auto", cmap="gray", vmin=b_min, vmax=b_max)
            axes[2].set_title(f"Background [{b_min:.3f}-{b_max:.3f}]")
            axes[2].axis("off")

            base = os.path.splitext(os.path.basename(inp_path))[0]
            plt.suptitle(base)
            plt.tight_layout()
            out_path = os.path.join(args.output_dir, f"{base}_split.png")
            plt.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"  Saved {out_path}")
            saved += 1

    print(f"Done. {saved} figures in {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
