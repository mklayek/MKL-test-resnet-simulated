"""
Run the best model on raw B-scans from a single clutter folder (e.g. folder 6)
and visualize how it separates cavity/hyperbola (target) vs background.

Output: for each sample, a 4-panel figure: Raw | Target (hyperbola) | Background | Label.
Uses checkpoint preprocessing so input matches training.
"""

import argparse
import os
import sys

import numpy as np
import torch

from dataset import (
    DATA_ROOT,
    discover_pairs,
    preprocess_bscan,
)
from model import GPRResNetSplit


def read_bscan(filepath: str) -> np.ndarray:
    """Read one gprMax .out (HDF5), return 2D B-scan Ez rx1 as float32."""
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
    p = argparse.ArgumentParser(
        description="Run best model on raw data from one folder; show target vs background separation"
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to best model (e.g. .../checkpoint_best_fold_0.pt)",
    )
    p.add_argument("--data_root", type=str, default=os.environ.get("GPR_DATA_ROOT", DATA_ROOT))
    p.add_argument(
        "--folder",
        type=int,
        default=6,
        help="Clutter folder index (e.g. 6 for clutter_0006raw)",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="best_on_folder6",
        help="Where to save figures",
    )
    p.add_argument("--num_samples", type=int, default=5, help="Number of B-scans to process and plot")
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

    print(f"Preprocessing from checkpoint: log={apply_log}, tvg={apply_tvg}, robust={apply_robust}, contrast={contrast}, background_removal={apply_background_removal}")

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

    folder_name = f"clutter_{args.folder:04d}raw"
    pairs = discover_pairs(data_root=args.data_root, clutter_dirs=[folder_name])
    if not pairs:
        print(f"No (raw, label) pairs in {folder_name} under {args.data_root}", file=sys.stderr)
        sys.exit(1)
    pairs = pairs[: args.num_samples]
    print(f"Processing {len(pairs)} samples from {folder_name}")

    os.makedirs(args.output_dir, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with torch.no_grad():
        for idx, (raw_path, label_path) in enumerate(pairs):
            raw = read_bscan(raw_path)
            label = read_bscan(label_path)
            min_t = min(raw.shape[0], label.shape[0])
            min_r = min(raw.shape[1], label.shape[1])
            raw_crop = raw[:min_t, :min_r]
            label_crop = label[:min_t, :min_r]

            raw_prep = preprocess_bscan(
                raw_crop,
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

            label_prep = preprocess_bscan(
                label_crop,
                apply_log=apply_log,
                apply_tvg=apply_tvg,
                apply_robust_norm=apply_robust,
                target_size=img_size,
                scale_labels_0_1=True,
                contrast_enhance="none",
                contrast_percentiles=contrast_percentiles,
                apply_background_removal=apply_background_removal,
                background_removal_method=background_removal_method,
            )

            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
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

            axes[3].imshow(label_prep, aspect="auto", cmap="gray", vmin=0, vmax=1)
            axes[3].set_title("Label (GT)")
            axes[3].axis("off")

            plt.suptitle(f"Folder {args.folder} — sample {idx + 1}/{len(pairs)}")
            plt.tight_layout()
            out_path = os.path.join(args.output_dir, f"split_{idx + 1:02d}.png")
            plt.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"  Saved {out_path}  (target range [{t_min:.3f}, {t_max:.3f}], background [{b_min:.3f}, {b_max:.3f}])")

    print(f"Done. Figures in {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
