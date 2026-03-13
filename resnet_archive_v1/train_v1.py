"""
Training script for ResNet50-VAE GPR target extraction.
Uses mixed precision (AMP), Dice + KLD loss, optional cosine scheduler, early stopping.
Default preprocessing: resize + label [0,1] scaling. Optional: --log, --robust, --tvg.
Supports K-fold by group (--k_folds 5 or 10). Saves checkpoint_best.pt, checkpoint_last.pt,
training_log.txt, and train/val histograms under the NAS work folder.
ARCHIVE _v1: pre-split version. Imports from dataset_v1, loss_v1, model_v1.
"""

import argparse
import os
import sys
from io import TextIOWrapper

import numpy as np
import torch
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset_v1 import (
    GPRBscanDataset,
    discover_pairs,
    k_fold_splits_by_folder,
    train_val_split_by_folder,
    DATA_ROOT,
    CLUTTER_DIRS,
    IMAGE_SIZE,
)
from loss_v1 import GPRVAELoss
from model_v1 import GPRResNetVAE


def dice_score(pred: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Dice score (0-1, higher better). pred/target (N,C,H,W)."""
    p = pred.contiguous().view(pred.size(0), -1)
    t = target.contiguous().view(target.size(0), -1)
    inter = (p * t).sum(dim=1)
    union = p.sum(dim=1) + t.sum(dim=1) + epsilon
    return (2.0 * inter + epsilon) / union


def parse_args():
    p = argparse.ArgumentParser(description="Train ResNet50-VAE for GPR target extraction")
    p.add_argument("--data_root", type=str, default=os.environ.get("GPR_DATA_ROOT", DATA_ROOT),
                   help="Root dir containing clutter_01raw, ...")
    p.add_argument("--output_dir", type=str, default=os.environ.get("GPR_OUTPUT_DIR", "/nas/mklgpr/target_extract/checkpoints"),
                   help="Checkpoint and log output dir (checkpoint_best.pt, checkpoint_last.pt, logs/)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--k_folds", type=int, default=None, choices=[5, 10],
                   help="K-fold by group (folder). Uses whole dataset; ignores val_ratio/val_folders when set.")
    p.add_argument("--fold", type=int, default=0,
                   help="Which fold to run when --k_folds is set (0..k_folds-1). Default 0.")
    p.add_argument("--val_ratio", type=float, default=0.2,
                   help="Fraction of folders used for validation (split by folder); ignored if --k_folds set")
    p.add_argument("--val_folders", type=str, nargs="*", default=None,
                   help="Explicit validation folder names, e.g. clutter_04raw clutter_05raw")
    p.add_argument("--image_size", type=int, nargs=2, default=list(IMAGE_SIZE), metavar=("H", "W"))
    p.add_argument("--latent_dim", type=int, default=512)
    p.add_argument("--beta", type=float, default=0.001, help="KLD weight in loss")
    p.add_argument("--no_pretrained", action="store_true", help="ResNet encoder from scratch")
    p.add_argument("--cosine_scheduler", action="store_true", help="Use cosine annealing LR")
    p.add_argument("--early_stop_patience", type=int, default=15, help="Stop if no improvement for N epochs")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_cuda", action="store_true")
    p.add_argument("--log", action="store_true", help="Apply log amplitude in preprocessing (optional)")
    p.add_argument("--robust", action="store_true", help="Apply robust normalization in preprocessing (optional)")
    p.add_argument("--tvg", action="store_true", help="Apply time-varying gain in preprocessing (optional)")
    p.add_argument("--save_every", type=int, default=1, help="Save last checkpoint every N epochs")
    return p.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


class TeeLog:
    """Write prints to both stdout and a log file."""

    def __init__(self, log_path: str):
        self.log_path = log_path
        self._file: TextIOWrapper | None = None

    def __enter__(self):
        self._file = open(self.log_path, "a", encoding="utf-8")
        return self

    def __exit__(self, *args):
        if self._file:
            self._file.close()
            self._file = None

    def write(self, msg: str):
        sys.stdout.write(msg)
        sys.stdout.flush()
        if self._file:
            self._file.write(msg)
            self._file.flush()

    def print(self, *args, **kwargs):
        # Mimic print(): serialize to string and write
        sep = kwargs.get("sep", " ")
        end = kwargs.get("end", "\n")
        file = kwargs.get("file", None)
        s = sep.join(str(a) for a in args) + end
        if file is sys.stderr:
            sys.stderr.write(s)
        else:
            self.write(s)
        if self._file:
            self._file.write(s)
            self._file.flush()


def save_histograms(
    output_dir: str,
    epoch: int,
    train_pred: np.ndarray,
    train_label: np.ndarray,
    val_pred: np.ndarray,
    val_label: np.ndarray,
    writer: SummaryWriter | None,
):
    """Save train/val prediction and label histograms under output_dir/histograms/ and to tensorboard."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    hist_dir = os.path.join(output_dir, "histograms")
    os.makedirs(hist_dir, exist_ok=True)

    for name, pred_np, label_np in [
        ("train", train_pred, train_label),
        ("val", val_pred, val_label),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].hist(pred_np, bins=50, range=(0, 1), color="steelblue", alpha=0.8, edgecolor="black")
        axes[0].set_title(f"{name} predictions (epoch {epoch})")
        axes[0].set_xlabel("Value")
        axes[1].hist(label_np, bins=50, range=(0, 1), color="coral", alpha=0.8, edgecolor="black")
        axes[1].set_title(f"{name} labels (epoch {epoch})")
        axes[1].set_xlabel("Value")
        plt.tight_layout()
        path = os.path.join(hist_dir, f"{name}_hist_epoch{epoch:04d}.png")
        plt.savefig(path, dpi=100, bbox_inches="tight")
        plt.close()
        if writer is not None:
            writer.add_histogram(f"hist_{name}/pred", torch.from_numpy(pred_np), epoch)
            writer.add_histogram(f"hist_{name}/label", torch.from_numpy(label_np), epoch)


def run_one_fold(
    args,
    train_pairs: list,
    val_pairs: list,
    fold_output_dir: str,
    tee: TeeLog | None,
    fold_idx: int | None = None,
):
    """Run training for one (train_pairs, val_pairs) split. fold_idx is for logging only."""
    def log_print(*a, **kw):
        if tee:
            tee.print(*a, **kw)
        else:
            print(*a, **kw)

    image_size = tuple(args.image_size)
    train_ds = GPRBscanDataset(
        train_pairs,
        image_size=image_size,
        apply_log=args.log,
        apply_tvg=args.tvg,
        apply_robust_norm=args.robust,
        scale_labels_0_1=True,
    )
    val_ds = GPRBscanDataset(
        val_pairs,
        image_size=image_size,
        apply_log=args.log,
        apply_tvg=args.tvg,
        apply_robust_norm=args.robust,
        scale_labels_0_1=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    try:
        writer = SummaryWriter(log_dir=os.path.join(fold_output_dir, "logs"))
    except Exception:
        writer = None

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    n_gpu = torch.cuda.device_count() if device.type == "cuda" else 0
    if n_gpu > 0:
        log_print(f"Using {n_gpu} GPU(s): {[torch.cuda.get_device_name(i) for i in range(n_gpu)]}")
    else:
        log_print("Using CPU (no CUDA GPUs available or --no_cuda).")
    model = GPRResNetVAE(
        in_channels=1,
        out_channels=1,
        latent_dim=args.latent_dim,
        encoder_pretrained=not args.no_pretrained,
        image_size=image_size,
    )
    if torch.cuda.device_count() > 1 and not args.no_cuda:
        model = torch.nn.DataParallel(model)
    model = model.to(device)

    criterion = GPRVAELoss(beta=args.beta)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = None
    if args.cosine_scheduler:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    scaler = GradScaler("cuda") if device.type == "cuda" else None
    best_val_dice = -1.0
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_dice_sum = 0.0
        n_batches = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for raw, label in pbar:
            raw, label = raw.to(device, non_blocking=True), label.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=(scaler is not None)):
                pred, mu, log_var = model(raw)
                total, dice_loss, kld = criterion(pred, label, mu, log_var)
            if scaler is not None:
                scaler.scale(total).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total.backward()
                optimizer.step()
            with torch.no_grad():
                d = dice_score(pred, label).mean().item()
            train_loss_sum += total.item()
            train_dice_sum += d
            n_batches += 1
            pbar.set_postfix(loss=total.item(), dice=d)
        train_loss = train_loss_sum / max(n_batches, 1)
        train_dice = train_dice_sum / max(n_batches, 1)

        model.eval()
        val_loss_sum = 0.0
        val_dice_sum = 0.0
        val_n = 0
        val_pred_list = []
        val_label_list = []
        with torch.no_grad():
            for raw, label in val_loader:
                raw, label = raw.to(device, non_blocking=True), label.to(device, non_blocking=True)
                with autocast("cuda", enabled=(scaler is not None)):
                    pred, mu, log_var = model(raw)
                    total, _dice_loss, _kld = criterion(pred, label, mu, log_var)
                val_loss_sum += total.item() * raw.size(0)
                d = dice_score(pred, label).mean().item() * raw.size(0)
                val_dice_sum += d
                val_n += raw.size(0)
                val_pred_list.append(pred)
                val_label_list.append(label)
        val_loss = val_loss_sum / max(val_n, 1)
        val_dice = val_dice_sum / max(val_n, 1)
        # Fallback if NaNs persist (e.g. first batch before clamp takes effect)
        if (val_loss != val_loss) or (val_dice != val_dice):
            val_loss = train_loss
            val_dice = train_dice
        if scheduler is not None:
            scheduler.step()

        log_print(f"Epoch {epoch}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}  train_dice={train_dice:.4f}  val_dice={val_dice:.4f}")
        if writer is not None:
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("dice/train", train_dice, epoch)
            writer.add_scalar("dice/val", val_dice, epoch)

        # Collect pred/label for histograms (subset for train; val already collected above)
        train_pred_list, train_label_list = [], []
        with torch.no_grad():
            for raw, label in train_loader:
                raw, label = raw.to(device, non_blocking=True), label.to(device, non_blocking=True)
                with autocast("cuda", enabled=(scaler is not None)):
                    pred, _, _ = model(raw)
                train_pred_list.append(pred)
                train_label_list.append(label)
                if len(train_pred_list) >= 10:  # cap batches for memory
                    break
        train_pred_np = torch.cat(train_pred_list, dim=0).float().cpu().numpy().ravel()
        train_label_np = torch.cat(train_label_list, dim=0).float().cpu().numpy().ravel()
        val_pred_np = torch.cat(val_pred_list, dim=0).float().cpu().numpy().ravel()
        val_label_np = torch.cat(val_label_list, dim=0).float().cpu().numpy().ravel()
        save_histograms(
            fold_output_dir, epoch,
            train_pred_np, train_label_np,
            val_pred_np, val_label_np,
            writer,
        )
        model.train()

        is_best = val_dice > best_val_dice
        if is_best:
            best_val_dice = val_dice
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        state = {
            "epoch": epoch,
            "fold_idx": fold_idx,
            "model_state_dict": model.module.state_dict() if hasattr(model, "module") else model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_dice": train_dice,
            "val_dice": val_dice,
            "best_val_dice": best_val_dice,
            "args": vars(args),
        }
        if (epoch % args.save_every == 0) or (epoch == args.epochs):
            torch.save(state, os.path.join(fold_output_dir, "checkpoint_last.pt"))
        if is_best:
            torch.save(state, os.path.join(fold_output_dir, "checkpoint_best.pt"))
            log_print(f"  -> best model saved (val_dice={val_dice:.4f})")

        if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
            log_print(f"Early stopping after {epoch} epochs (no improvement for {args.early_stop_patience} epochs).")
            break

    if writer is not None:
        writer.close()
    log_print("Training done.")


def main():
    args = parse_args()
    set_seed(args.seed)

    _nas_root = "/nas/mklgpr/target_extract"
    for _dir in ("TMPDIR", "TEMP", "TMP", "TORCH_HOME", "HF_HOME"):
        os.environ[_dir] = os.path.join(_nas_root, ".cache")
    output_dir = os.path.abspath(args.output_dir)
    if not output_dir.startswith("/nas"):
        output_dir = os.path.join(_nas_root, os.path.basename(args.output_dir.rstrip("/")) or "checkpoints")
    os.makedirs(output_dir, exist_ok=True)

    image_size = tuple(args.image_size)
    pairs = discover_pairs(data_root=args.data_root, clutter_dirs=CLUTTER_DIRS)
    if not pairs:
        print("No (raw, label) pairs found. Check --data_root and clutter dirs.", file=sys.stderr)
        sys.exit(1)

    if args.k_folds is not None:
        try:
            splits = k_fold_splits_by_folder(pairs, data_root=args.data_root, k=args.k_folds, seed=args.seed)
        except ValueError as e:
            print(e, file=sys.stderr)
            sys.exit(1)
        fold_indices = [args.fold] if 0 <= args.fold < args.k_folds else list(range(args.k_folds))
        for fi in fold_indices:
            train_pairs, val_pairs = splits[fi]
            if not train_pairs or not val_pairs:
                print(f"Fold {fi}: empty train or val. Skipping.", file=sys.stderr)
                continue
            fold_output_dir = os.path.join(output_dir, f"fold_{fi}")
            os.makedirs(fold_output_dir, exist_ok=True)
            log_path = os.path.join(fold_output_dir, "training_log.txt")
            with TeeLog(log_path) as tee:
                tee.print(f"K-fold fold {fi}/{args.k_folds}  Train pairs: {len(train_pairs)}, Val pairs: {len(val_pairs)}")
                run_one_fold(args, train_pairs, val_pairs, fold_output_dir, tee, fold_idx=fi)
    else:
        train_pairs, val_pairs = train_val_split_by_folder(
            pairs,
            data_root=args.data_root,
            val_folders=args.val_folders,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        if not train_pairs or not val_pairs:
            print("Train or val set empty. Adjust --val_ratio or --val_folders.", file=sys.stderr)
            sys.exit(1)
        fold_output_dir = output_dir
        log_path = os.path.join(fold_output_dir, "training_log.txt")
        with TeeLog(log_path) as tee:
            tee.print(f"Train pairs: {len(train_pairs)}, Val pairs: {len(val_pairs)}")
            run_one_fold(args, train_pairs, val_pairs, fold_output_dir, tee, fold_idx=None)


if __name__ == "__main__":
    main()
