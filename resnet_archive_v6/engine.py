"""
Modular training engine: one-epoch train/validation, metrics, and resume checkpoint handling.
No CLI parsing; used by train.py with config and model/loss/loaders.
"""

import os
from typing import Any

import torch
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import TrainConfig, resolve_output_dir
from loss import GPRSplitLoss, soft_dice_loss


def dice_score(pred: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Dice score (0-1, higher better). pred/target (N,C,H,W)."""
    p = pred.contiguous().view(pred.size(0), -1)
    t = target.contiguous().view(target.size(0), -1)
    inter = (p * t).sum(dim=1)
    union = p.sum(dim=1) + t.sum(dim=1) + epsilon
    return (2.0 * inter + epsilon) / union


def train_one_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    criterion: GPRSplitLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: GradScaler | None,
    cfg: TrainConfig,
    max_ram_gb: float | None = None,
    ram_check_every_batches: int = 50,
    get_ram_gb: Any = None,
) -> dict[str, float]:
    """One epoch training with split model. Returns dict of metrics. May include ram_stop=True if stopped due to RAM."""
    model.train()
    train_loss_sum = 0.0
    train_dice_sum = 0.0
    target_loss_sum = 0.0
    background_loss_sum = 0.0
    n_batches = 0
    ram_stop = False

    pbar = tqdm(train_loader, desc="Train", leave=False)
    for batch in pbar:
        raw, label = batch[0], batch[1]
        clutter = batch[2] if len(batch) > 2 else None
        raw = raw.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        if clutter is not None:
            clutter = clutter.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=(scaler is not None)):
            target_out, background_out, mu, log_var = model(raw)
            total, target_loss, background_loss, dice_loss, kld = criterion(
                target_out, background_out, raw, label, mu, log_var, clutter=clutter
            )
        if scaler is not None:
            scaler.scale(total).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            total.backward()
            optimizer.step()

        with torch.no_grad():
            d = dice_score(target_out, label).mean().item()
        train_loss_sum += total.item()
        train_dice_sum += d
        target_loss_sum += target_loss.item()
        background_loss_sum += background_loss.item()
        n_batches += 1
        pbar.set_postfix(loss=total.item(), dice=d)

        if (
            max_ram_gb is not None
            and get_ram_gb is not None
            and ram_check_every_batches > 0
            and n_batches % ram_check_every_batches == 0
        ):
            ram_gb = get_ram_gb()
            if ram_gb is not None and ram_gb >= max_ram_gb:
                ram_stop = True
                break

    n = max(n_batches, 1)
    out = {
        "train_loss": train_loss_sum / n,
        "train_dice": train_dice_sum / n,
        "train_target_loss": target_loss_sum / n,
        "train_background_loss": background_loss_sum / n,
    }
    if ram_stop:
        out["ram_stop"] = True
    return out


def validate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    criterion: GPRSplitLoss,
    device: torch.device,
    scaler: GradScaler | None,
    max_viz_batches: int = 1,
) -> tuple[dict[str, float], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """
    Run validation. Returns (metrics_dict, raw_list, label_list, target_list, background_list).
    Only the first max_viz_batches are kept in raw_list/etc. for visualization (saves RAM).
    """
    model.eval()
    val_loss_sum = 0.0
    val_dice_sum = 0.0
    target_loss_sum = 0.0
    background_loss_sum = 0.0
    val_n = 0
    raw_list, label_list, target_list, background_list = [], [], [], []
    batches_stored = 0

    with torch.no_grad():
        for batch in val_loader:
            raw, label = batch[0], batch[1]
            clutter = batch[2] if len(batch) > 2 else None
            raw = raw.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            if clutter is not None:
                clutter = clutter.to(device, non_blocking=True)
            with autocast("cuda", enabled=(scaler is not None)):
                target_out, background_out, mu, log_var = model(raw)
                total, target_loss, background_loss, _, _ = criterion(
                    target_out, background_out, raw, label, mu, log_var, clutter=clutter
                )
            val_loss_sum += total.item() * raw.size(0)
            d = dice_score(target_out, label).mean().item() * raw.size(0)
            val_dice_sum += d
            target_loss_sum += target_loss.item() * raw.size(0)
            background_loss_sum += background_loss.item() * raw.size(0)
            val_n += raw.size(0)
            if batches_stored < max_viz_batches:
                raw_list.append(raw.cpu())
                label_list.append(label.cpu())
                target_list.append(target_out.cpu())
                background_list.append(background_out.cpu())
                batches_stored += 1

    val_n = max(val_n, 1)
    metrics = {
        "val_loss": val_loss_sum / val_n,
        "val_dice": val_dice_sum / val_n,
        "val_target_loss": target_loss_sum / val_n,
        "val_background_loss": background_loss_sum / val_n,
    }
    return metrics, raw_list, label_list, target_list, background_list


# --- Resume checkpoint (separate from best/last) ---

RESUME_KEY = "checkpoint_resume.pt"


def save_resume_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    fold_idx: int,
    best_val_dice: float,
    epochs_no_improve: int,
    metric_history: list[dict],
    cfg: TrainConfig,
) -> None:
    """Save resume state. path should be under NAS (no GPU disk)."""
    path = os.path.abspath(path)
    dirpath = os.path.dirname(path)
    if not dirpath.startswith("/nas") and not os.path.isabs(dirpath):
        dirpath = resolve_output_dir(dirpath, allow_non_nas=True)
        path = os.path.join(dirpath, os.path.basename(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "model_state_dict": model.module.state_dict() if hasattr(model, "module") else model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "fold_idx": fold_idx,
        "best_val_dice": best_val_dice,
        "epochs_no_improve": epochs_no_improve,
        "metric_history": metric_history,
        "config": cfg.to_dict(),
    }
    torch.save(state, path)


def load_resume_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
) -> tuple[int, int, float, int, list[dict], dict]:
    """
    Load resume checkpoint. Returns (epoch, fold_idx, best_val_dice, epochs_no_improve, metric_history, config_dict).
    """
    state = torch.load(path, map_location="cpu")
    state_dict = state["model_state_dict"]
    if isinstance(model, torch.nn.DataParallel):
        # Checkpoints save the underlying module state_dict when using DataParallel
        model.module.load_state_dict(state_dict, strict=True)
    else:
        model.load_state_dict(state_dict, strict=True)
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None and state.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    epoch = state.get("epoch", 0)
    fold_idx = state.get("fold_idx", 0)
    best_val_dice = state.get("best_val_dice", -1.0)
    epochs_no_improve = state.get("epochs_no_improve", 0)
    metric_history = state.get("metric_history", [])
    config_dict = state.get("config", {})
    return epoch, fold_idx, best_val_dice, epochs_no_improve, metric_history, config_dict
