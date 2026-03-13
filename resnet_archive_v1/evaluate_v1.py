"""
Evaluation script: load trained checkpoint, generate Raw | Predicted | Label comparison plots,
and compute Dice score and SSIM. Saves images to compare/ (e.g. compare_001.png, ...).
ARCHIVE _v1: pre-split version. Imports from dataset_v1, model_v1.
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset_v1 import (
    GPRBscanDataset,
    discover_pairs,
    train_val_split_by_folder,
    DATA_ROOT,
    CLUTTER_DIRS,
    IMAGE_SIZE,
)
from model_v1 import GPRResNetVAE


def dice_score_batch(pred: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-6) -> float:
    """Mean Dice over batch. pred/target (N,C,H,W)."""
    p = pred.contiguous().view(pred.size(0), -1)
    t = target.contiguous().view(target.size(0), -1)
    inter = (p * t).sum(dim=1)
    union = p.sum(dim=1) + t.sum(dim=1) + epsilon
    dice = (2.0 * inter + epsilon) / union
    return dice.mean().item()


def ssim_simple(x: np.ndarray, y: np.ndarray, win_size: int = 7) -> float:
    """
    Simple SSIM for 2D arrays (single channel). Returns scalar.
    Uses constant mean/std over a window for stability.
    """
    try:
        from skimage.metrics import structural_similarity as ssim
        return float(ssim(x, y, data_range=1.0, win_size=min(win_size, min(x.shape) - 1 or 1)))
    except ImportError:
        # Fallback: correlation-like score
        x = x.ravel()
        y = y.ravel()
        x = x - x.mean()
        y = y - y.mean()
        c = np.corrcoef(x, y)[0, 1]
        return float(np.clip((c + 1) / 2, 0, 1))


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate GPR ResNet50-VAE and save comparison plots")
    p.add_argument("--checkpoint", type=str, default="checkpoint_best.pt",
                   help="Path to checkpoint (e.g. checkpoint_best.pt)")
    p.add_argument("--data_root", type=str, default=os.environ.get("GPR_DATA_ROOT", DATA_ROOT))
    p.add_argument("--output_dir", type=str, default="compare",
                   help="Directory for comparison PNGs (compare_001.png, ...)")
    p.add_argument("--output_dir_abs", type=str, default=None,
                   help="Absolute output dir; overrides output_dir if set")
    p.add_argument("--num_samples", type=int, default=10, help="Number of comparison images to save")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--image_size", type=int, nargs=2, default=list(IMAGE_SIZE), metavar=("H", "W"))
    p.add_argument("--val_folders", type=str, nargs="*", default=None)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--no_cuda", action="store_true")
    p.add_argument("--tvg", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    image_size = tuple(args.image_size)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")

    # Load checkpoint
    ckpt_path = args.checkpoint
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", ckpt_path)
    if not os.path.isfile(ckpt_path):
        ckpt_path = args.checkpoint
    if not os.path.isfile(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}", file=sys.stderr)
        sys.exit(1)
    state = torch.load(ckpt_path, map_location="cpu")
    ckpt_args = state.get("args", {})
    latent_dim = ckpt_args.get("latent_dim", 512)
    img_size_ckpt = ckpt_args.get("image_size", image_size)
    if isinstance(img_size_ckpt, list):
        img_size_ckpt = tuple(img_size_ckpt)
    image_size = img_size_ckpt

    model = GPRResNetVAE(
        in_channels=1,
        out_channels=1,
        latent_dim=latent_dim,
        encoder_pretrained=False,
        image_size=image_size,
    )
    model.load_state_dict(state["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()

    pairs = discover_pairs(data_root=args.data_root, clutter_dirs=CLUTTER_DIRS)
    if not pairs:
        print("No pairs found.", file=sys.stderr)
        sys.exit(1)
    _, val_pairs = train_val_split_by_folder(
        pairs,
        data_root=args.data_root,
        val_folders=args.val_folders,
        val_ratio=args.val_ratio,
    )
    if not val_pairs:
        print("No validation pairs.", file=sys.stderr)
        sys.exit(1)

    val_ds = GPRBscanDataset(
        val_pairs,
        image_size=image_size,
        apply_log=True,
        apply_tvg=args.tvg,
        scale_labels_0_1=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    out_dir = args.output_dir_abs or args.output_dir
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), out_dir)
    os.makedirs(out_dir, exist_ok=True)

    n_save = min(args.num_samples, len(val_ds))
    all_dice = []
    all_ssim = []
    saved = 0

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with torch.no_grad():
        for i, (raw, label) in enumerate(val_loader):
            if saved >= n_save:
                break
            raw_g = raw.to(device)
            pred, _, _ = model(raw_g)
            pred = pred.cpu()
            raw_np = raw.squeeze(1).numpy()
            label_np = label.squeeze(1).numpy()
            pred_np = pred.squeeze(1).numpy()

            for b in range(raw.size(0)):
                if saved >= n_save:
                    break
                r = raw_np[b]
                l = label_np[b]
                p = pred_np[b]
                d = dice_score_batch(
                    torch.from_numpy(p).unsqueeze(0).unsqueeze(0),
                    torch.from_numpy(l).unsqueeze(0).unsqueeze(0),
                )
                s = ssim_simple(p, l)
                all_dice.append(d)
                all_ssim.append(s)

                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                axes[0].imshow(r, aspect="auto", cmap="gray")
                axes[0].set_title("Raw")
                axes[0].axis("off")
                axes[1].imshow(p, aspect="auto", cmap="gray", vmin=0, vmax=1)
                axes[1].set_title("Predicted")
                axes[1].axis("off")
                axes[2].imshow(l, aspect="auto", cmap="gray", vmin=0, vmax=1)
                axes[2].set_title("Label")
                axes[2].axis("off")
                plt.suptitle(f"Dice={d:.4f}  SSIM={s:.4f}")
                plt.tight_layout()
                path = os.path.join(out_dir, f"compare_{saved + 1:03d}.png")
                plt.savefig(path, dpi=150, bbox_inches="tight")
                plt.close()
                saved += 1

    if all_dice:
        print(f"Mean Dice: {np.mean(all_dice):.4f}  Mean SSIM: {np.mean(all_ssim):.4f}")
    print(f"Saved {saved} comparison images to {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
