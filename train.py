"""
Training script for ResNet50 split-DL GPR target extraction.
Split model (target + background branches), GPU selection, K-fold (default 2, optional 5),
resume checkpoint, config, and visualization. All outputs to NAS (no GPU disk).
RAM: max_ram_gb stops the run when exceeded (epoch start, post-epoch, and every 50 batches).
With --ram_pause_resume, exceeding max_ram_gb triggers pause -> clear RAM -> wait until
available RAM >= ram_resume_available_gb (default 3 GB) -> resume; mid-epoch the same
epoch is re-run after one pause. Pause/resume uses /proc/meminfo (Linux only).
Use --num_workers 0 when RAM is tight to avoid duplicate dataset in worker processes.
"""

import argparse
import gc
import os
import shutil
import signal
import sys
import time
from dataclasses import asdict
from datetime import datetime
from io import TextIOWrapper

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import (
    TrainConfig,
    config_from_args,
    ensure_experiment_dir,
    get_device,
    load_config,
    resolve_output_dir,
    save_config,
    set_gpu_and_get_device,
)
from dataset import (
    CLUTTER_DIRS,
    GPRBscanDataset,
    discover_pairs,
    discover_triplets,
    discover_background_samples,
    k_fold_splits_by_folder,
    train_val_split_by_folder,
    DATA_ROOT,
    IMAGE_SIZE,
)
from engine import (
    load_resume_checkpoint,
    save_resume_checkpoint,
    train_one_epoch,
    validate,
    RESUME_KEY,
)
from loss import GPRSplitLoss
from model import GPRResNetSplit
from viz import append_metrics_csv, plot_loss_curves, save_prediction_visualization

# Set by SIGINT handler; training loop checks this and exits cleanly.
_stop_requested = False


def _sigint_handler(signum, frame):
    global _stop_requested
    _stop_requested = True
    print("\nCtrl+C received. Stopping after current epoch...", flush=True)


def get_system_ram_used_gb() -> float | None:
    """
    Return current system RAM used in GB (Linux /proc/meminfo).
    Returns None if unavailable (e.g. non-Linux).
    """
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


def get_system_ram_available_gb() -> float | None:
    """
    Return current system RAM available in GB (Linux /proc/meminfo MemAvailable).
    Returns None if unavailable (e.g. non-Linux). Used for pause-resume when
    waiting until available RAM is above a threshold before resuming.
    """
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            data = f.read()
        for line in data.splitlines():
            if line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
                return avail_kb / (1024 * 1024)
    except Exception:
        pass
    return None


def pause_until_ram_available(
    resume_available_gb: float,
    get_avail,
    poll_interval_sec: float = 5.0,
    max_wait_sec: float | None = 3600.0,
    log_print=None,
) -> None:
    """
    Clear RAM (gc + CUDA cache) then wait until available RAM >= resume_available_gb.
    get_avail() should return available RAM in GB or None (e.g. get_system_ram_available_gb).
    If get_avail() returns None (non-Linux), returns immediately.
    max_wait_sec: stop waiting after this many seconds (default 1 hour); then return anyway.
    """
    if log_print is None:
        log_print = print
    log_print(
        f"RAM over limit. Pausing until available >= {resume_available_gb:.1f} GB (poll every {poll_interval_sec}s)...",
        flush=True,
    )
    start = time.monotonic()
    first = True
    while True:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        avail = get_avail()
        if avail is None:
            log_print("Cannot read available RAM (non-Linux?). Resuming.", flush=True)
            return
        if avail >= resume_available_gb:
            if not first:
                log_print(f"Available RAM {avail:.1f} GB >= {resume_available_gb:.1f} GB. Resuming.", flush=True)
            return
        if max_wait_sec is not None and (time.monotonic() - start) >= max_wait_sec:
            log_print(
                f"Max wait {max_wait_sec}s reached (available={avail:.1f} GB). Resuming anyway.",
                flush=True,
            )
            return
        first = False
        time.sleep(poll_interval_sec)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # reproducibility


class TeeLog:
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

    def print(self, *a, **kw):
        sep = kw.get("sep", " ")
        end = kw.get("end", "\n")
        s = sep.join(str(x) for x in a) + end
        sys.stdout.write(s)
        sys.stdout.flush()
        if self._file:
            self._file.write(s)
            self._file.flush()


class _StreamTee:
    """
    Simple stream tee: duplicates writes to primary (e.g. real stdout) and a log file.
    Used to create Resnet_{Date&time}.txt capturing everything printed during training.
    """

    def __init__(self, primary, secondary):
        self._primary = primary
        self._secondary = secondary

    def write(self, s):
        self._primary.write(s)
        self._primary.flush()
        try:
            self._secondary.write(s)
            self._secondary.flush()
        except Exception:
            # If logging fails, continue writing to primary only.
            pass

    def flush(self):
        try:
            self._primary.flush()
        except Exception:
            pass
        try:
            self._secondary.flush()
        except Exception:
            pass


def parse_args():
    p = argparse.ArgumentParser(description="Train ResNet50 split-DL for GPR target/background extraction")
    p.add_argument("--config", type=str, default=None, help="Config JSON/YAML (optional)")
    p.add_argument("--data_root", type=str, default=os.environ.get("GPR_DATA_ROOT", DATA_ROOT))
    p.add_argument("--output_dir", type=str, default=os.environ.get("GPR_OUTPUT_DIR", os.path.join(os.path.expanduser("."), "checkpoints")), help="Output directory for checkpoints and logs")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--k_folds", type=int, default=2, choices=[1, 2, 5, 10], help="K-fold; default 2")
    p.add_argument("--fold", type=int, default=-1, help="Run single fold (0..k_folds-1); -1 = all folds")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2, help="DataLoader workers; use 0 when RAM is tight")
    p.add_argument("--max_ram_gb", type=float, default=60.0, help="Stop run if system RAM used exceeds this (avoids freeze)")
    p.add_argument("--ram_pause_resume", action="store_true", help="When RAM exceeds max_ram_gb, pause and wait until available >= ram_resume_available_gb then resume (default: stop and save)")
    p.add_argument("--ram_resume_available_gb", type=float, default=3.0, help="Resume after pause when available RAM (GB) is at least this")
    p.add_argument(
        "--ram_poll_interval_sec",
        type=float,
        default=300.0,
        help="When pausing for RAM, poll every this many seconds (default 300 = 5 min)",
    )
    p.add_argument("--image_size", type=int, nargs=2, default=list(IMAGE_SIZE), metavar=("H", "W"))
    p.add_argument("--latent_dim", type=int, default=512)
    p.add_argument("--beta", type=float, default=0.001)
    p.add_argument("--weight_target_loss", type=float, default=1.0)
    p.add_argument("--weight_background_loss", type=float, default=0.5)
    p.add_argument("--weight_kld", type=float, default=0.001)
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--log", action="store_true", help="Log amplitude preprocessing")
    p.add_argument("--robust", action="store_true")
    p.add_argument("--tvg", action="store_true")
    p.add_argument("--cosine_scheduler", action="store_true")
    p.add_argument("--early_stop_patience", type=int, default=20)
    p.add_argument("--save_every", type=int, default=1)
    p.add_argument("--resume_save_every", type=int, default=5)
    p.add_argument("--resume_save_named_every", type=int, default=0, help="Additionally save checkpoint_resume_{epoch}.pt every N epochs (e.g. 50); 0=disabled")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint_resume.pt to resume")
    p.add_argument("--gpu", type=int, default=None, choices=[0, 1, 2, 3, 4], help="GPU id (0-4)")
    p.add_argument("--no_cuda", action="store_true")
    p.add_argument("--pred_viz_every", type=int, default=20, help="Save prediction viz every N epochs")
    p.add_argument("--no_pred_viz", action="store_true", help="Skip prediction visualizations (including epoch 1)")
    p.add_argument("--plot_loss_every", type=int, default=1, help="Plot loss curves every N epochs; 0 = skip")
    p.add_argument("--no_metrics_csv", action="store_true", help="Skip appending to metrics_epoch.csv")
    p.add_argument(
        "--folder_from",
        type=int,
        default=None,
        help="Optional start index for clutter folders (e.g. 1 for clutter_0001raw). Default: use all.",
    )
    p.add_argument(
        "--folder_to",
        type=int,
        default=None,
        help="Optional end index for clutter folders (inclusive, e.g. 50 for clutter_0050raw). Default: use all.",
    )
    p.add_argument(
        "--quick_run",
        action="store_true",
        help="Lightweight run: 10 epochs, 1 fold, for fast sanity check.",
    )
    p.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Cap training set size (for quick runs).",
    )
    p.add_argument(
        "--max_val_samples",
        type=int,
        default=None,
        help="Cap validation set size (for quick runs).",
    )
    p.add_argument(
        "--contrast_enhance",
        type=str,
        default="none",
        choices=["none", "percentile", "clahe"],
        help="Contrast enhancement for raw input: none, percentile stretch, or CLAHE.",
    )
    p.add_argument(
        "--contrast_percentiles",
        type=str,
        default="2,98",
        help="Percentile range for contrast (e.g. 2,98). Used when contrast_enhance=percentile.",
    )
    p.add_argument(
        "--apply_background_removal",
        action="store_true",
        help="GPR background removal: subtract mean/median trace per B-scan to suppress direct wave and horizontal noise.",
    )
    p.add_argument(
        "--background_removal_method",
        type=str,
        default="mean",
        choices=["mean", "median"],
        help="Method for background removal: mean or median trace.",
    )
    p.add_argument(
        "--preload_ram",
        action="store_true",
        help="Load full train/val into RAM once (avoids slow NAS reads each batch). Uses ~2–3 GB for 20k samples at 128x128.",
    )
    p.add_argument(
        "--allow_local_output",
        action="store_true",
        help="Allow any output_dir path (default: True; no redirect).",
    )
    p.add_argument(
        "--label_percentile_scale",
        type=str,
        default="2,98",
        help="Scale label to [0,1] by percentile so hyperbola isn't squashed by direct wave (e.g. 2,98).",
    )
    p.add_argument(
        "--no_label_percentile_scale",
        action="store_true",
        help="Use min-max label scaling instead of percentile (old behavior).",
    )
    p.add_argument(
        "--hyperbola_region_weight",
        type=float,
        default=2.0,
        help="Weight for lower part of B-scan in Dice so model learns hyperbola (1.0 = no weighting).",
    )
    p.add_argument(
        "--hyperbola_region_fraction",
        type=float,
        default=0.6,
        help="Fraction of rows (from bottom) to upweight for hyperbola (e.g. 0.6 = bottom 60%%).",
    )
    p.add_argument(
        "--direct_wave_region_fraction",
        type=float,
        default=0.2,
        help="Top fraction of rows (direct wave) to downweight in Dice (e.g. 0.2 = top 20%%).",
    )
    p.add_argument(
        "--direct_wave_region_weight",
        type=float,
        default=0.3,
        help="Dice weight for direct-wave region (e.g. 0.3 = less important).",
    )
    p.add_argument(
        "--no_hyperbola_only_label",
        action="store_true",
        help="Use full label (direct_wave + hyperbola) as target. Default: use clutter to derive hyperbola-only (label - clutter).",
    )
    return p.parse_args()


def _discover_clutter_dirs(data_root: str, folder_from: int | None, folder_to: int | None) -> list[str]:
    """
    Discover clutter_*raw folders under data_root and optionally restrict to a numeric range.
    Example folder names: clutter_0001raw .. clutter_0100raw.
    """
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

    start = folder_from if folder_from is not None else -10**9
    end = folder_to if folder_to is not None else 10**9
    filtered = []
    for d in all_dirs:
        idx = _extract_idx(d)
        if idx is None:
            continue
        if start <= idx <= end:
            filtered.append(d)
    return filtered or all_dirs


def run_one_fold(
    cfg: TrainConfig,
    train_pairs: list,
    val_pairs: list,
    fold_output_dir: str,
    fold_idx: int,
    tee: TeeLog | None,
    start_epoch: int = 1,
    initial_best_val_dice: float = -1.0,
    initial_epochs_no_improve: int = 0,
    metric_history: list | None = None,
    resume_path: str | None = None,
    resume_optimizer_state: dict | None = None,
    resume_scheduler_state: dict | None = None,
) -> list[dict]:
    """Train one fold; optionally resume from start_epoch with given state or from resume_path."""
    def log_print(*a, **kw):
        if tee:
            tee.print(*a, **kw)
        else:
            print(*a, **kw)

    log_print(f"[run_one_fold] Starting fold {fold_idx} with {len(train_pairs)} train and {len(val_pairs)} val samples.")

    image_size = tuple(cfg.image_size)
    log_print("[run_one_fold] Building train/val datasets...")
    use_hyperbola_only = getattr(cfg, "use_hyperbola_only_label", False)
    train_ds = GPRBscanDataset(
        train_pairs,
        image_size=image_size,
        apply_log=cfg.apply_log,
        apply_tvg=cfg.apply_tvg,
        apply_robust_norm=cfg.apply_robust_norm,
        scale_labels_0_1=True,
        contrast_enhance=cfg.contrast_enhance,
        contrast_percentiles=cfg.contrast_percentiles,
        label_percentile_scale=getattr(cfg, "label_percentile_scale", (2.0, 98.0)),
        use_hyperbola_only_label=use_hyperbola_only,
        data_root=getattr(cfg, "data_root", None),
        apply_background_removal=getattr(cfg, "apply_background_removal", False),
        background_removal_method=getattr(cfg, "background_removal_method", "mean"),
    )
    log_print("[run_one_fold] Datasets ready.")
    val_ds = GPRBscanDataset(
        val_pairs,
        image_size=image_size,
        apply_log=cfg.apply_log,
        apply_tvg=cfg.apply_tvg,
        apply_robust_norm=cfg.apply_robust_norm,
        scale_labels_0_1=True,
        contrast_enhance=cfg.contrast_enhance,
        contrast_percentiles=cfg.contrast_percentiles,
        label_percentile_scale=getattr(cfg, "label_percentile_scale", (2.0, 98.0)),
        use_hyperbola_only_label=use_hyperbola_only,
        data_root=getattr(cfg, "data_root", None),
        apply_background_removal=getattr(cfg, "apply_background_removal", False),
        background_removal_method=getattr(cfg, "background_removal_method", "mean"),
    )
    if getattr(cfg, "preload_ram", False):
        log_print("Preloading training set into RAM (one-time read from NAS); data stays on CPU, no GPU storage used.")
        train_raw_list, train_label_list, train_clutter_list = [], [], []
        for i in tqdm(range(len(train_ds)), desc="Preload train", leave=False):
            r, l, c = train_ds[i]
            train_raw_list.append(r.cpu())
            train_label_list.append(l.cpu())
            train_clutter_list.append(c.cpu())
        train_ds = TensorDataset(torch.stack(train_raw_list), torch.stack(train_label_list), torch.stack(train_clutter_list))
        log_print("Preloading validation set into RAM...")
        val_raw_list, val_label_list, val_clutter_list = [], [], []
        for i in tqdm(range(len(val_ds)), desc="Preload val", leave=False):
            r, l, c = val_ds[i]
            val_raw_list.append(r.cpu())
            val_label_list.append(l.cpu())
            val_clutter_list.append(c.cpu())
        val_ds = TensorDataset(torch.stack(val_raw_list), torch.stack(val_label_list), torch.stack(val_clutter_list))
        log_print("Preload done. Epochs will run from CPU RAM (no NAS I/O, no GPU storage for cache).")
    log_print("[run_one_fold] Getting device and creating DataLoaders...")
    device = get_device(cfg)
    pin_memory = device.type == "cuda"  # faster host-to-device transfer when using GPU
    num_workers = 0 if getattr(cfg, "preload_ram", False) else cfg.num_workers  # avoid copying big tensors to workers

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    log_print("[run_one_fold] DataLoaders ready. Creating model and optimizer...")
    try:
        writer = SummaryWriter(log_dir=os.path.join(fold_output_dir, "logs"))
    except Exception:
        writer = None

    model = GPRResNetSplit(
        in_channels=1,
        latent_dim=cfg.latent_dim,
        encoder_pretrained=not cfg.no_pretrained,
        image_size=image_size,
    )
    if torch.cuda.device_count() > 1 and not cfg.no_cuda:
        model = torch.nn.DataParallel(model)
    model = model.to(device)
    log_print("[run_one_fold] Model moved to device.")

    criterion = GPRSplitLoss(
        weight_target=cfg.weight_target_loss,
        weight_background=cfg.weight_background_loss,
        weight_kld=cfg.weight_kld,
        hyperbola_region_weight=getattr(cfg, "hyperbola_region_weight", 2.0),
        hyperbola_region_fraction=getattr(cfg, "hyperbola_region_fraction", 0.6),
        direct_wave_region_fraction=getattr(cfg, "direct_wave_region_fraction", 0.2),
        direct_wave_region_weight=getattr(cfg, "direct_wave_region_weight", 0.3),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = None
    if cfg.cosine_scheduler:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    if resume_path and os.path.isfile(resume_path) and start_epoch > 1:
        state = torch.load(resume_path, map_location="cpu")
        state_dict = state["model_state_dict"]
        if isinstance(model, torch.nn.DataParallel):
            # Checkpoints save the underlying module state_dict when using DataParallel
            model.module.load_state_dict(state_dict, strict=True)
        else:
            model.load_state_dict(state_dict, strict=True)
        if state.get("optimizer_state_dict"):
            optimizer.load_state_dict(state["optimizer_state_dict"])
        if scheduler is not None and state.get("scheduler_state_dict"):
            scheduler.load_state_dict(state["scheduler_state_dict"])
    elif resume_optimizer_state is not None:
        optimizer.load_state_dict(resume_optimizer_state)
    if resume_scheduler_state is not None and scheduler is not None and not (resume_path and start_epoch > 1):
        scheduler.load_state_dict(resume_scheduler_state)

    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    log_print(
        f"[run_one_fold] Setup done. Starting training loop at epoch {start_epoch}/{cfg.epochs} "
        f"(resume_path={resume_path}, best_val_dice={initial_best_val_dice:.4f})."
    )
    best_val_dice = initial_best_val_dice
    epochs_no_improve = initial_epochs_no_improve
    history = list(metric_history) if metric_history else []

    csv_path = os.path.join(fold_output_dir, "metrics_epoch.csv")

    max_ram_gb = getattr(cfg, "max_ram_gb", 60.0)
    history_cap = 80  # cap metric history in resume checkpoint to limit RAM and file size

    for epoch in range(start_epoch, cfg.epochs + 1):
        if _stop_requested:
            log_print("Stop requested (Ctrl+C). Saving resume checkpoint and exiting.")
            last_epoch = (epoch - 1) if epoch > start_epoch else max(0, start_epoch - 1)
            save_resume_checkpoint(
                os.path.join(fold_output_dir, RESUME_KEY),
                model, optimizer, scheduler,
                last_epoch, fold_idx, best_val_dice, epochs_no_improve, history[-history_cap:], cfg,
            )
            break
        ram_gb = get_system_ram_used_gb()
        if ram_gb is not None and ram_gb >= max_ram_gb:
            if getattr(cfg, "ram_pause_resume", False):
                # Pause indefinitely until RAM is below threshold; no training runs during pause.
                pause_until_ram_available(
                    getattr(cfg, "ram_resume_available_gb", 3.0),
                    get_system_ram_available_gb,
                    poll_interval_sec=getattr(cfg, "ram_poll_interval_sec", 300.0),
                    max_wait_sec=None,
                    log_print=log_print,
                )
            else:
                log_print(f"System RAM used {ram_gb:.1f} GB >= {max_ram_gb} GB limit. Stopping to avoid server freeze.")
                last_epoch = (epoch - 1) if epoch > start_epoch else max(0, start_epoch - 1)
                save_resume_checkpoint(
                    os.path.join(fold_output_dir, RESUME_KEY),
                    model, optimizer, scheduler,
                    last_epoch, fold_idx, best_val_dice, epochs_no_improve, history[-history_cap:], cfg,
                )
                break
        log_print(f"Epoch {epoch}/{cfg.epochs}  {datetime.now().strftime('%Y%m%d_%H:%M:%S')}")
        ram_pause_resume = getattr(cfg, "ram_pause_resume", False)
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, cfg,
            max_ram_gb=max_ram_gb,
            ram_check_every_batches=50,
            get_ram_gb=get_system_ram_used_gb,
            ram_pause_resume=ram_pause_resume,
        )
        # If per-batch RAM over limit and pause mode: pause repeatedly until RAM clears, then retry epoch.
        if train_metrics.get("ram_paused") and ram_pause_resume:
            while train_metrics.get("ram_paused"):
                log_print("Per-batch RAM over limit; pausing until available >= ram_resume_available_gb...")
                pause_until_ram_available(
                    getattr(cfg, "ram_resume_available_gb", 3.0),
                    get_system_ram_available_gb,
                    poll_interval_sec=getattr(cfg, "ram_poll_interval_sec", 300.0),
                    max_wait_sec=None,
                    log_print=log_print,
                )
                # After pause completes (RAM below threshold), rerun the entire epoch.
                train_metrics = train_one_epoch(
                    model, train_loader, criterion, optimizer, device, scaler, cfg,
                    max_ram_gb=max_ram_gb,
                    ram_check_every_batches=50,
                    get_ram_gb=get_system_ram_used_gb,
                    ram_pause_resume=ram_pause_resume,
                )
        # Only treat RAM over limit as a hard stop when not in pause-resume mode.
        if train_metrics.get("ram_stop") and not ram_pause_resume:
            log_print("Per-batch RAM check: over limit. Saving resume and exiting.")
            save_resume_checkpoint(
                os.path.join(fold_output_dir, RESUME_KEY),
                model, optimizer, scheduler,
                epoch, fold_idx, best_val_dice, epochs_no_improve, history[-history_cap:], cfg,
            )
            break
        val_metrics, raw_list, label_list, target_list, background_list = validate(
            model, val_loader, criterion, device, scaler, max_viz_batches=1
        )
        if np.isnan(val_metrics["val_loss"]) or np.isnan(val_metrics["val_dice"]):
            val_metrics["val_loss"] = train_metrics["train_loss"]
            val_metrics["val_dice"] = train_metrics["train_dice"]
        if scheduler is not None:
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]

        merged = {**train_metrics, **val_metrics}
        history.append(merged)

        # Post-epoch RAM check: if over limit, optionally pause indefinitely until RAM clears
        # before starting the next epoch (catches post-validation spike).
        ram_gb = get_system_ram_used_gb()
        if ram_gb is not None and ram_gb >= max_ram_gb:
            if getattr(cfg, "ram_pause_resume", False):
                pause_until_ram_available(
                    getattr(cfg, "ram_resume_available_gb", 3.0),
                    get_system_ram_available_gb,
                    poll_interval_sec=getattr(cfg, "ram_poll_interval_sec", 300.0),
                    max_wait_sec=None,
                    log_print=log_print,
                )
            else:
                log_print(f"System RAM used {ram_gb:.1f} GB >= {max_ram_gb} GB after epoch. Saving and exiting.")
                save_resume_checkpoint(
                    os.path.join(fold_output_dir, RESUME_KEY),
                    model, optimizer, scheduler,
                    epoch, fold_idx, best_val_dice, epochs_no_improve, history[-history_cap:], cfg,
                )
                break
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        log_print(
            f"Epoch {epoch}  train_loss={merged['train_loss']:.6f}  val_loss={merged['val_loss']:.6f}  "
            f"train_dice={merged['train_dice']:.4f}  val_dice={merged['val_dice']:.4f}"
        )
        if _stop_requested:
            log_print("Stop requested (Ctrl+C). Saving resume checkpoint and exiting.")
            save_resume_checkpoint(
                os.path.join(fold_output_dir, RESUME_KEY),
                model, optimizer, scheduler,
                epoch, fold_idx, best_val_dice, epochs_no_improve, history[-history_cap:], cfg,
            )
            break
        if writer is not None:
            for k, v in merged.items():
                writer.add_scalar(k, v, epoch)

        if not cfg.no_metrics_csv:
            append_metrics_csv(csv_path, epoch, fold_idx, merged, lr=lr)

        if cfg.plot_loss_every > 0 and (epoch % cfg.plot_loss_every == 0 or epoch == cfg.epochs):
            plot_loss_curves(fold_output_dir, history, fold_idx)
        if not cfg.no_pred_viz and (
            epoch % cfg.pred_viz_every == 0 or epoch == 1
        ):
            save_prediction_visualization(
                fold_output_dir, epoch,
                raw_list, target_list, background_list, label_list,
                max_samples=3,
            )

        is_best = val_metrics["val_dice"] > best_val_dice
        if is_best:
            best_val_dice = val_metrics["val_dice"]
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        args_dict = cfg.to_dict()
        state = {
            "epoch": epoch,
            "fold_idx": fold_idx,
            "model_state_dict": model.module.state_dict() if hasattr(model, "module") else model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": merged["train_loss"],
            "val_loss": merged["val_loss"],
            "train_dice": merged["train_dice"],
            "val_dice": merged["val_dice"],
            "best_val_dice": best_val_dice,
            "args": args_dict,
        }
        if (epoch % cfg.save_every == 0) or epoch == cfg.epochs:
            torch.save(state, os.path.join(fold_output_dir, "checkpoint_last.pt"))
        if is_best:
            torch.save(state, os.path.join(fold_output_dir, "checkpoint_best.pt"))
            log_print(f"  -> best model saved (val_dice={val_metrics['val_dice']:.4f})")

        if (epoch % cfg.resume_save_every == 0) or epoch == cfg.epochs:
            save_resume_checkpoint(
                os.path.join(fold_output_dir, RESUME_KEY),
                model, optimizer, scheduler,
                epoch, fold_idx, best_val_dice, epochs_no_improve, history[-history_cap:], cfg,
            )
        named_every = getattr(cfg, "resume_save_named_every", 0)
        if named_every > 0 and (epoch % named_every == 0 or epoch == cfg.epochs):
            save_resume_checkpoint(
                os.path.join(fold_output_dir, f"checkpoint_resume_{epoch}.pt"),
                model, optimizer, scheduler,
                epoch, fold_idx, best_val_dice, epochs_no_improve, history[-history_cap:], cfg,
            )

        if cfg.early_stop_patience > 0 and epochs_no_improve >= cfg.early_stop_patience:
            log_print(f"Early stopping after {epoch} epochs.")
            break

    if writer is not None:
        writer.close()
    return history


def main():
    # Log filename: Resnet_{Date&time}.txt (no hyphens) in logs/ under resnet
    start_dt = datetime.now()
    log_basename = f"Resnet_{start_dt.strftime('%Y%m%d_%H%M%S')}.txt"
    logs_dir = os.path.join(os.getcwd(), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(logs_dir, log_basename)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_file = None
    try:
        log_file = open(log_path, "w", encoding="utf-8")
    except Exception:
        log_file = None

    if log_file is not None:
        sys.stdout = _StreamTee(original_stdout, log_file)
        sys.stderr = _StreamTee(original_stderr, log_file)
        # Write and display start date/time at the very beginning of the Resnet log
        start_line = f"Resnet run started: {start_dt.strftime('%Y-%m-%d %H:%M:%S')}\n"
        original_stdout.write(start_line)
        original_stdout.flush()
        log_file.write(start_line)
        log_file.flush()

    try:
        args = parse_args()
        if args.config and os.path.isfile(args.config):
            cfg = load_config(args.config)
            cli_cfg = config_from_args(args)
            for k, v in asdict(cli_cfg).items():
                setattr(cfg, k, v)
        else:
            cfg = config_from_args(args)

        global _stop_requested
        _stop_requested = False
        set_seed(cfg.seed)
        set_gpu_and_get_device(cfg)
        signal.signal(signal.SIGINT, _sigint_handler)

        # Use user-writable cache for torch/torchvision downloads (e.g. pretrained ResNet50)
        _cache = os.path.join(os.path.expanduser("~"), ".cache", "torch")
        os.makedirs(_cache, exist_ok=True)
        if "TORCH_HOME" not in os.environ:
            os.environ["TORCH_HOME"] = _cache

        base_output = resolve_output_dir(cfg.output_dir, allow_non_nas=getattr(cfg, "allow_local_output", True))
        os.makedirs(base_output, exist_ok=True)

        clutter_dirs = _discover_clutter_dirs(cfg.data_root, cfg.folder_from, cfg.folder_to)
        if not clutter_dirs:
            print(f"No clutter_*raw folders found under {cfg.data_root}", file=sys.stderr)
            sys.exit(1)
        print(f"Using clutter folders: {', '.join(clutter_dirs)}")
        if getattr(cfg, "use_hyperbola_only_label", False):
            pairs = discover_triplets(data_root=cfg.data_root, clutter_dirs=clutter_dirs)
            n_with_clutter = sum(1 for p in pairs if p[2] is not None)
            if pairs:
                print(f"Using triplets (raw, label, clutter): {len(pairs)} pairs, {n_with_clutter} with clutter for hyperbola-only target.")
        else:
            pairs = discover_pairs(data_root=cfg.data_root, clutter_dirs=clutter_dirs)
        if not pairs:
            print("No (raw, label) pairs found.", file=sys.stderr)
            sys.exit(1)
        background_samples = discover_background_samples(cfg.data_root)
        if background_samples:
            if getattr(cfg, "use_hyperbola_only_label", False):
                for path, _ in background_samples:
                    pairs.append((path, None, None))
            else:
                pairs = pairs + background_samples
            print(f"Added {len(background_samples)} background-only samples (no target) from {cfg.data_root}/background/")

        if cfg.quick_run:
            cfg.epochs = min(cfg.epochs, 10)
            cfg.k_folds = 1
            if cfg.batch_size <= 8:
                cfg.batch_size = 32  # fewer batches per epoch = much faster
            if cfg.num_workers < 4:
                cfg.num_workers = 4  # reduce dataloader bottleneck
            cfg.preload_ram = True  # load data into RAM once so epochs 2+ avoid slow NAS reads
            print("Quick run: epochs=%s, k_folds=1, batch_size=%s, num_workers=%s, preload_ram=True" % (cfg.epochs, cfg.batch_size, cfg.num_workers))

        if cfg.k_folds < 1:
            cfg.k_folds = 1
        if cfg.k_folds == 1:
            train_pairs, val_pairs = train_val_split_by_folder(
                pairs, data_root=cfg.data_root, val_ratio=cfg.val_ratio, val_folders=cfg.val_folders, seed=cfg.seed
            )
            splits = [(train_pairs, val_pairs)]
        else:
            try:
                splits = k_fold_splits_by_folder(pairs, data_root=cfg.data_root, k=cfg.k_folds, seed=cfg.seed)
            except ValueError as e:
                print(e, file=sys.stderr)
                sys.exit(1)

        start_fold = 0
        start_epoch = 1
        resume_optimizer = None
        resume_scheduler = None
        initial_best = -1.0
        initial_no_improve = 0
        resume_history = None
        exp_dir = base_output
        exp_id = None

        if cfg.resume and os.path.isfile(cfg.resume):
            import torch

            state = torch.load(cfg.resume, map_location="cpu")
            start_fold = state.get("fold_idx", 0)
            start_epoch = state.get("epoch", 0) + 1  # next epoch to run
            initial_best = state.get("best_val_dice", -1.0)
            initial_no_improve = state.get("epochs_no_improve", 0)
            resume_history = state.get("metric_history", [])
            resume_optimizer = state.get("optimizer_state_dict")
            resume_scheduler = state.get("scheduler_state_dict")
            exp_dir = os.path.dirname(os.path.abspath(cfg.resume))
            while "fold" in exp_dir and os.path.basename(exp_dir).startswith("fold_"):
                exp_dir = os.path.dirname(exp_dir)
            if start_epoch > cfg.epochs:
                start_fold += 1
                start_epoch = 1
                initial_best = -1.0
                initial_no_improve = 0
                resume_history = None
                resume_optimizer = None
                resume_scheduler = None
        else:
            exp_dir, exp_id = ensure_experiment_dir(base_output)
            save_config(cfg, exp_dir)

        fold_indices = [args.fold] if 0 <= args.fold < cfg.k_folds else list(range(cfg.k_folds))
        all_fold_histories = []

        for fi in fold_indices:
            if fi < start_fold:
                continue
            train_pairs, val_pairs = splits[fi]
            if cfg.max_train_samples is not None:
                train_pairs = train_pairs[: cfg.max_train_samples]
            if cfg.max_val_samples is not None:
                val_pairs = val_pairs[: cfg.max_val_samples]
            if not train_pairs or not val_pairs:
                print(f"Fold {fi}: empty train or val. Skipping.", file=sys.stderr)
                continue
            fold_output_dir = os.path.join(exp_dir, f"fold_{fi}")
            os.makedirs(fold_output_dir, exist_ok=True)
            log_path = os.path.join(fold_output_dir, "training_log.txt")
            with TeeLog(log_path) as tee:
                tee.print(f"K-fold fold {fi}/{cfg.k_folds}  Train: {len(train_pairs)}  Val: {len(val_pairs)}")
                history = run_one_fold(
                    cfg,
                    train_pairs,
                    val_pairs,
                    fold_output_dir,
                    fi,
                    tee,
                    start_epoch=start_epoch if fi == start_fold else 1,
                    initial_best_val_dice=initial_best if fi == start_fold else -1.0,
                    initial_epochs_no_improve=initial_no_improve if fi == start_fold else 0,
                    metric_history=resume_history if fi == start_fold else None,
                    resume_path=cfg.resume if (fi == start_fold and start_epoch > 1) else None,
                    resume_optimizer_state=resume_optimizer if fi == start_fold else None,
                    resume_scheduler_state=resume_scheduler if fi == start_fold else None,
                )
                all_fold_histories.append((fi, history))
                start_epoch = 1
                initial_best = -1.0
                initial_no_improve = 0
                resume_history = None
                resume_optimizer = None
                resume_scheduler = None
            # End-of-fold resume save
            model = None
            optimizer = None
            scheduler = None
            # We don't have model/optimizer here; run_one_fold already saves resume at last epoch. Optionally save once more at end of fold.
            tee.print("Fold done.")

        # Keep a copy of the best model(s) in bestmodel/
        bestmodel_dir = os.path.join(exp_dir, "bestmodel")
        os.makedirs(bestmodel_dir, exist_ok=True)
        for fi in fold_indices:
            fold_dir = os.path.join(exp_dir, f"fold_{fi}")
            src = os.path.join(fold_dir, "checkpoint_best.pt")
            if os.path.isfile(src):
                dst = os.path.join(bestmodel_dir, f"checkpoint_best_fold_{fi}.pt")
                shutil.copy2(src, dst)
                print(f"Best model fold {fi} copied to {dst}")
        print("Training done.")
    finally:
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass
        sys.stdout = original_stdout
        sys.stderr = original_stderr


if __name__ == "__main__":
    main()
