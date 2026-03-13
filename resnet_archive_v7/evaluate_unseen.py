"""
Evaluate the best ResNet split model on unseen clutter folders (e.g. 6, 7, 8).
Reports Dice and SSIM. Supports GPU selection and max_ram_gb like train.py.
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import resolve_output_dir
from dataset import (
    DATA_ROOT,
    IMAGE_SIZE,
    GPRBscanDataset,
    discover_pairs,
)
from model import GPRResNetSplit


def get_system_ram_used_gb() -> float | None:
    """Return current system RAM used in GB (Linux /proc/meminfo)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            data = f.read()
        total_kb = None
        avail_kb = None
        for line in data.splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
        if total_kb is not None and avail_kb is not None:
            used_kb = total_kb - avail_kb
            return used_kb / (1024 * 1024)
    except Exception:
        pass
    return None


def discover_clutter_dirs(
    data_root: str,
    folder_from: int | None,
    folder_to: int | None,
) -> list[str]:
    """Discover clutter_*raw folders and optionally restrict to numeric range."""
    if not os.path.isdir(data_root):
        return []
    all_dirs = []
    for name in os.listdir(data_root):
        full = os.path.join(data_root, name)
        if not os.path.isdir(full):
            continue
        if not (name.startswith("clutter_") and name.endswith("raw")):
            continue
        all_dirs.append(name)
    if not all_dirs:
        return []
    all_dirs.sort()
    if folder_from is None and folder_to is None:
        return all_dirs

    def _extract_idx(folder_name: str) -> int | None:
        core = folder_name[len("clutter_") : -len("raw")]
        try:
            return int(core)
        except ValueError:
            return None

    start = folder_from if folder_from is not None else -(10**9)
    end = folder_to if folder_to is not None else 10**9
    filtered = []
    for d in all_dirs:
        idx = _extract_idx(d)
        if idx is None:
            continue
        if start <= idx <= end:
            filtered.append(d)
    return filtered or all_dirs


def dice_score_batch(pred: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Per-sample Dice over batch. pred/target (N,C,H,W). Returns (N,) tensor."""
    p = pred.contiguous().view(pred.size(0), -1)
    t = target.contiguous().view(target.size(0), -1)
    inter = (p * t).sum(dim=1)
    union = p.sum(dim=1) + t.sum(dim=1) + epsilon
    return (2.0 * inter + epsilon) / union


def ssim_simple(x: np.ndarray, y: np.ndarray, win_size: int = 7) -> float:
    """SSIM for 2D arrays (single channel). Uses skimage if available."""
    try:
        from skimage.metrics import structural_similarity as ssim_func
        return float(
            ssim_func(
                x, y,
                data_range=1.0,
                win_size=min(win_size, min(x.shape) - 1 or 1),
            )
        )
    except ImportError:
        x = x.ravel()
        y = y.ravel()
        x = x - x.mean()
        y = y - y.mean()
        c = np.corrcoef(x, y)[0, 1]
        return float(np.clip((c + 1) / 2, 0, 1))


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate best ResNet split model on unseen clutter folders (Dice + SSIM)"
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to best model (e.g. .../bestmodel/checkpoint_best_fold_0.pt)",
    )
    p.add_argument("--data_root", type=str, default=os.environ.get("GPR_DATA_ROOT", DATA_ROOT))
    p.add_argument(
        "--output_dir",
        type=str,
        default="eval_unseen",
        help="Directory for report and optional comparison images",
    )
    p.add_argument(
        "--folder_from",
        type=int,
        default=None,
        help="Unseen clutter start index (e.g. 6 for clutter_0006raw)",
    )
    p.add_argument(
        "--folder_to",
        type=int,
        default=None,
        help="Unseen clutter end index inclusive (e.g. 8 for clutter_0008raw)",
    )
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--image_size", type=int, nargs=2, default=list(IMAGE_SIZE), metavar=("H", "W"))
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_ram_gb", type=float, default=60.0)
    p.add_argument("--max_test_samples", type=int, default=None, help="Cap number of samples (for RAM)")
    p.add_argument("--gpu", type=int, default=None, choices=[0, 1, 2, 3, 4])
    p.add_argument("--no_cuda", action="store_true")
    p.add_argument("--log", action="store_true", help="Apply log amplitude (match training)")
    p.add_argument("--robust", action="store_true", help="Apply robust norm (match training)")
    p.add_argument("--tvg", action="store_true", help="Apply time-varying gain (match training)")
    p.add_argument(
        "--contrast_enhance",
        type=str,
        default="none",
        choices=["none", "percentile", "clahe"],
    )
    p.add_argument("--contrast_percentiles", type=str, default="2,98")
    p.add_argument(
        "--allow_local_output",
        action="store_true",
        help="Allow output_dir outside /nas",
    )
    p.add_argument(
        "--save_compare",
        type=int,
        default=0,
        help="Save up to N comparison images (0 = none)",
    )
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
    img_size = ckpt_args.get("image_size", args.image_size)
    if isinstance(img_size, list):
        img_size = tuple(img_size)
    if not isinstance(img_size, tuple):
        img_size = tuple(args.image_size)
    # Use checkpoint preprocessing so eval input matches training (avoids blank/wrong predictions)
    ckpt_apply_log = ckpt_args.get("apply_log", False)
    ckpt_apply_tvg = ckpt_args.get("apply_tvg", False)
    ckpt_apply_robust = ckpt_args.get("apply_robust_norm", False)
    ckpt_contrast = ckpt_args.get("contrast_enhance", "none")
    ckpt_percentiles = ckpt_args.get("contrast_percentiles", [2.0, 98.0])
    if isinstance(ckpt_percentiles, (list, tuple)) and len(ckpt_percentiles) >= 2:
        ckpt_percentiles = (float(ckpt_percentiles[0]), float(ckpt_percentiles[1]))
    else:
        ckpt_percentiles = (2.0, 98.0)
    ckpt_apply_background_removal = ckpt_args.get("apply_background_removal", False)
    ckpt_background_removal_method = ckpt_args.get("background_removal_method", "mean")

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

    clutter_dirs = discover_clutter_dirs(args.data_root, args.folder_from, args.folder_to)
    if not clutter_dirs:
        print(
            f"No clutter_*raw folders in range folder_from={args.folder_from} folder_to={args.folder_to} under {args.data_root}",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"Unseen folders: {clutter_dirs}")
    print(f"Preprocessing from checkpoint: log={ckpt_apply_log}, tvg={ckpt_apply_tvg}, robust={ckpt_apply_robust}, contrast={ckpt_contrast}")

    pairs = discover_pairs(data_root=args.data_root, clutter_dirs=clutter_dirs)
    if not pairs:
        print("No (raw, label) pairs found in unseen folders.", file=sys.stderr)
        sys.exit(1)
    if args.max_test_samples is not None:
        pairs = pairs[: args.max_test_samples]
        print(f"Capped to {len(pairs)} samples (--max_test_samples)")
    print(f"Evaluating on {len(pairs)} samples.")

    def _parse_percentiles(s: str) -> tuple[float, float]:
        a, b = s.split(",", 1)
        return (float(a.strip()), float(b.strip()))

    ckpt_label_percentile = ckpt_args.get("label_percentile_scale")
    if isinstance(ckpt_label_percentile, list) and len(ckpt_label_percentile) >= 2:
        ckpt_label_percentile = (float(ckpt_label_percentile[0]), float(ckpt_label_percentile[1]))
    elif ckpt_label_percentile is not None and not isinstance(ckpt_label_percentile, tuple):
        ckpt_label_percentile = (2.0, 98.0)
    dataset = GPRBscanDataset(
        pairs,
        image_size=img_size,
        apply_log=ckpt_apply_log,
        apply_tvg=ckpt_apply_tvg,
        apply_robust_norm=ckpt_apply_robust,
        scale_labels_0_1=True,
        contrast_enhance=ckpt_contrast,
        contrast_percentiles=ckpt_percentiles,
        label_percentile_scale=ckpt_label_percentile if ckpt_label_percentile is not None else (2.0, 98.0),
        apply_background_removal=ckpt_apply_background_removal,
        background_removal_method=ckpt_background_removal_method,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    out_dir = resolve_output_dir(args.output_dir, allow_non_nas=args.allow_local_output)
    os.makedirs(out_dir, exist_ok=True)

    all_dice: list[float] = []
    all_ssim: list[float] = []
    max_ram_gb = args.max_ram_gb
    saved_compare = 0

    with torch.no_grad():
        for raw, label in tqdm(loader, desc="Eval"):
            ram_gb = get_system_ram_used_gb()
            if ram_gb is not None and max_ram_gb > 0 and ram_gb >= max_ram_gb:
                print(f"RAM {ram_gb:.1f} GB >= {max_ram_gb} GB; stopping evaluation.")
                break

            raw_g = raw.to(device, non_blocking=True)
            target_out, _, _, _ = model(raw_g)
            pred = target_out.cpu()

            dice_per = dice_score_batch(pred, label)
            for b in range(raw.size(0)):
                all_dice.append(dice_per[b].item())
                p_np = pred[b].squeeze(0).numpy()
                l_np = label[b].squeeze(0).numpy()
                all_ssim.append(ssim_simple(p_np, l_np))

            if args.save_compare and saved_compare < args.save_compare:
                try:
                    import matplotlib
                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt
                    for b in range(min(raw.size(0), args.save_compare - saved_compare)):
                        r = raw[b].squeeze(0).numpy()
                        p = pred[b].squeeze(0).numpy()
                        l = label[b].squeeze(0).numpy()
                        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                        axes[0].imshow(r, aspect="auto", cmap="gray")
                        axes[0].set_title("Raw")
                        axes[0].axis("off")
                        p_min, p_max = float(p.min()), float(p.max())
                        if p_max <= p_min:
                            p_min, p_max = 0.0, 1.0
                        axes[1].imshow(p, aspect="auto", cmap="gray", vmin=p_min, vmax=p_max)
                        axes[1].set_title(f"Predicted [{p_min:.3f}-{p_max:.3f}]")
                        axes[1].axis("off")
                        axes[2].imshow(l, aspect="auto", cmap="gray", vmin=0, vmax=1)
                        axes[2].set_title("Label")
                        axes[2].axis("off")
                        d = all_dice[-raw.size(0) + b] if len(all_dice) >= raw.size(0) else all_dice[-1]
                        s = all_ssim[-raw.size(0) + b] if len(all_ssim) >= raw.size(0) else all_ssim[-1]
                        plt.suptitle(f"Dice={d:.4f}  SSIM={s:.4f}")
                        plt.tight_layout()
                        path = os.path.join(out_dir, f"compare_{saved_compare + 1:03d}.png")
                        plt.savefig(path, dpi=150, bbox_inches="tight")
                        plt.close()
                        saved_compare += 1
                except Exception as e:
                    print(f"Could not save comparison image: {e}", file=sys.stderr)

    if not all_dice:
        print("No samples evaluated.", file=sys.stderr)
        sys.exit(1)

    mean_dice = float(np.mean(all_dice))
    mean_ssim = float(np.mean(all_ssim))
    print(f"Unseen data (n={len(all_dice)})  Mean Dice: {mean_dice:.4f}  Mean SSIM: {mean_ssim:.4f}")

    report_path = os.path.join(out_dir, "eval_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Checkpoint: {ckpt_path}\n")
        f.write(f"Data root: {args.data_root}\n")
        f.write(f"Unseen folders: {clutter_dirs}\n")
        f.write(f"N samples: {len(all_dice)}\n")
        f.write(f"Mean Dice: {mean_dice:.4f}\n")
        f.write(f"Mean SSIM: {mean_ssim:.4f}\n")
    print(f"Report written to {report_path}")
    if args.save_compare and saved_compare > 0:
        print(f"Saved {saved_compare} comparison images to {out_dir}")


if __name__ == "__main__":
    main()
