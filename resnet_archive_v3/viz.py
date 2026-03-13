"""
Visualization: loss curves, prediction panels (raw | target | background | label), metrics CSV.
All writes go to provided output dir (must be NAS or allowed path; no GPU disk).
"""

import csv
import os
from typing import Any

import numpy as np
import torch


def _safe_plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def plot_loss_curves(
    output_dir: str,
    metric_history: list[dict],
    fold_idx: int | None,
    title_suffix: str = "",
) -> str | None:
    """
    Plot train/val loss and dice, target/background loss. Save to output_dir/loss_curves.png.
    metric_history: list of dicts with keys train_loss, val_loss, train_dice, val_dice,
    train_target_loss, train_background_loss, val_target_loss, val_background_loss.
    """
    plt = _safe_plt()
    if plt is None or not metric_history:
        return None
    epochs = list(range(1, len(metric_history) + 1))
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    ax1, ax2, ax3, ax4 = axes.flat

    ax1.plot(epochs, [m["train_loss"] for m in metric_history], label="Train")
    ax1.plot(epochs, [m["val_loss"] for m in metric_history], label="Val")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Total loss")
    ax1.legend()

    ax2.plot(epochs, [m["train_dice"] for m in metric_history], label="Train")
    ax2.plot(epochs, [m["val_dice"] for m in metric_history], label="Val")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Dice")
    ax2.set_title("Dice score")
    ax2.legend()

    ax3.plot(epochs, [m.get("train_target_loss", 0) for m in metric_history], label="Train target")
    ax3.plot(epochs, [m.get("val_target_loss", 0) for m in metric_history], label="Val target")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Loss")
    ax3.set_title("Target loss")
    ax3.legend()

    ax4.plot(epochs, [m.get("train_background_loss", 0) for m in metric_history], label="Train bg")
    ax4.plot(epochs, [m.get("val_background_loss", 0) for m in metric_history], label="Val bg")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Loss")
    ax4.set_title("Background loss")
    ax4.legend()

    fold_str = f" fold_{fold_idx}" if fold_idx is not None else ""
    fig.suptitle(f"Loss curves{fold_str}{title_suffix}")
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "loss_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_prediction_panel(
    output_dir: str,
    epoch: int,
    raw: np.ndarray,
    target: np.ndarray,
    background: np.ndarray,
    label: np.ndarray | None = None,
    sample_idx: int = 0,
) -> str | None:
    """Save one panel: raw | target | background | label (if provided)."""
    plt = _safe_plt()
    if plt is None:
        return None
    n_cols = 4 if label is not None else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
    axes[0].imshow(raw, aspect="auto", cmap="gray")
    axes[0].set_title("Raw")
    axes[0].axis("off")
    axes[1].imshow(target, aspect="auto", cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Target")
    axes[1].axis("off")
    axes[2].imshow(background, aspect="auto", cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Background")
    axes[2].axis("off")
    if label is not None:
        axes[3].imshow(label, aspect="auto", cmap="gray", vmin=0, vmax=1)
        axes[3].set_title("Label")
        axes[3].axis("off")
    fig.suptitle(f"Epoch {epoch} sample {sample_idx}")
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"pred_epoch{epoch:04d}_sample{sample_idx}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    return path


def save_prediction_visualization(
    fold_output_dir: str,
    epoch: int,
    raw_list: list[torch.Tensor],
    target_list: list[torch.Tensor],
    background_list: list[torch.Tensor],
    label_list: list[torch.Tensor],
    max_samples: int = 3,
) -> list[str]:
    """Save prediction panels for up to max_samples from the first batch(s)."""
    out_dir = os.path.join(fold_output_dir, "pred_viz")
    paths = []
    saved = 0
    for r, t, b, l in zip(raw_list, target_list, background_list, label_list):
        for i in range(r.size(0)):
            if saved >= max_samples:
                return paths
            raw_np = r[i].squeeze().numpy()
            target_np = t[i].squeeze().numpy()
            bg_np = b[i].squeeze().numpy()
            label_np = l[i].squeeze().numpy()
            p = plot_prediction_panel(out_dir, epoch, raw_np, target_np, bg_np, label_np, sample_idx=saved)
            if p:
                paths.append(p)
            saved += 1
    return paths


def append_metrics_csv(
    filepath: str,
    epoch: int,
    fold_idx: int | None,
    metrics: dict[str, float],
    lr: float | None = None,
) -> None:
    """Append one row to CSV. Creates file with header if needed."""
    row = {"epoch": epoch, "fold": fold_idx if fold_idx is not None else -1, **metrics}
    if lr is not None:
        row["lr"] = lr
    file_exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            w.writeheader()
        w.writerow(row)
