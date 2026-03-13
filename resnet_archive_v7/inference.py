"""
Inference-only mode: load trained split model and run target/background separation on new data.
Saves target and background outputs to output_dir/target/ and output_dir/background/.
Optional comparison plots: raw | target | background | label (if available).
All outputs to NAS or user-specified path (no GPU disk).
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import TrainConfig, get_device, resolve_output_dir
from dataset import (
    CLUTTER_DIRS,
    GPRBscanDataset,
    discover_pairs,
    train_val_split_by_folder,
    DATA_ROOT,
    IMAGE_SIZE,
)
from model import GPRResNetSplit


def parse_args():
    p = argparse.ArgumentParser(description="Inference: split model target/background extraction")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint_best.pt or checkpoint_last.pt (split model)")
    p.add_argument("--data_root", type=str, default=os.environ.get("GPR_DATA_ROOT", DATA_ROOT))
    p.add_argument("--output_dir", type=str, default="inference_output",
                   help="Output dir (target/, background/, compare/). Will be resolved to NAS if needed.")
    p.add_argument("--val_folders", type=str, nargs="*", default=None)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--num_samples", type=int, default=None, help="Limit number of samples; default all")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--gpu", type=int, default=None, choices=[0, 1, 2, 3, 4])
    p.add_argument("--no_cuda", action="store_true")
    p.add_argument("--save_plots", action="store_true", help="Save raw|target|background|label comparison PNGs")
    p.add_argument("--log", action="store_true")
    p.add_argument("--tvg", action="store_true")
    p.add_argument("--robust", action="store_true")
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
    image_size = ckpt_args.get("image_size", list(IMAGE_SIZE))
    if isinstance(image_size, list):
        image_size = tuple(image_size)
    latent_dim = ckpt_args.get("latent_dim", 512)

    model = GPRResNetSplit(
        in_channels=1,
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
    if args.num_samples is not None:
        val_pairs = val_pairs[: args.num_samples]

    dataset = GPRBscanDataset(
        val_pairs,
        image_size=image_size,
        apply_log=args.log,
        apply_tvg=args.tvg,
        apply_robust_norm=args.robust,
        scale_labels_0_1=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    out_dir = resolve_output_dir(args.output_dir, allow_non_nas=True)
    target_dir = os.path.join(out_dir, "target")
    background_dir = os.path.join(out_dir, "background")
    os.makedirs(target_dir, exist_ok=True)
    os.makedirs(background_dir, exist_ok=True)
    if args.save_plots:
        compare_dir = os.path.join(out_dir, "compare")
        os.makedirs(compare_dir, exist_ok=True)

    plt = None
    if args.save_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as _plt
            plt = _plt
        except ImportError:
            pass

    n_saved = 0
    with torch.no_grad():
        for batch_idx, (raw, label) in enumerate(loader):
            raw = raw.to(device)
            target_out, background_out, _, _ = model(raw)
            target_out = target_out.cpu().numpy()
            background_out = background_out.cpu().numpy()
            raw_np = raw.cpu().numpy()
            label_np = label.numpy()

            for i in range(raw.size(0)):
                idx = batch_idx * args.batch_size + i
                base = f"sample_{idx:05d}"
                np.save(os.path.join(target_dir, f"{base}.npy"), target_out[i])
                np.save(os.path.join(background_dir, f"{base}.npy"), background_out[i])

                if args.save_plots and plt is not None:
                    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
                    axes[0].imshow(raw_np[i].squeeze(), aspect="auto", cmap="gray")
                    axes[0].set_title("Raw")
                    axes[0].axis("off")
                    axes[1].imshow(target_out[i].squeeze(), aspect="auto", cmap="gray", vmin=0, vmax=1)
                    axes[1].set_title("Target")
                    axes[1].axis("off")
                    axes[2].imshow(background_out[i].squeeze(), aspect="auto", cmap="gray", vmin=0, vmax=1)
                    axes[2].set_title("Background")
                    axes[2].axis("off")
                    axes[3].imshow(label_np[i].squeeze(), aspect="auto", cmap="gray", vmin=0, vmax=1)
                    axes[3].set_title("Label")
                    axes[3].axis("off")
                    plt.tight_layout()
                    plt.savefig(os.path.join(compare_dir, f"{base}.png"), dpi=120, bbox_inches="tight")
                    plt.close()
                n_saved += 1

    print(f"Saved {n_saved} target and background outputs to {os.path.abspath(out_dir)}")
    print(f"  target/   -> {target_dir}")
    print(f"  background/ -> {background_dir}")
    if args.save_plots:
        print(f"  compare/  -> {compare_dir}")


if __name__ == "__main__":
    main()
