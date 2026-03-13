"""
Unified configuration and experiment versioning for ResNet split-DL training.
- Config dataclass with all experiment parameters.
- Load from YAML/JSON, override from CLI.
- Experiment ID and output path resolution (no GPU disk).
- Centralized device selection (GPU 0-4).
"""

import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

# Paths that are forbidden for checkpoints/logs (GPU local storage).
FORBIDDEN_OUTPUT_PREFIXES = ("/tmp", "/dev/shm", "/run/user")


@dataclass
class TrainConfig:
    """All experiment parameters. CLI overrides config file values."""

    # Data (defaults: env or current directory; no NAS dependency)
    data_root: str = os.environ.get("GPR_DATA_ROOT", os.path.expanduser("~/data"))
    output_dir: str = os.environ.get("GPR_OUTPUT_DIR", os.path.join(os.path.expanduser("."), "checkpoints"))

    # Training
    batch_size: int = 8
    epochs: int = 200
    lr: float = 1e-4
    k_folds: int = 2
    seed: int = 42
    num_workers: int = 2  # Lower default to reduce RAM (was 4)
    max_ram_gb: float = 60.0  # Stop run if system RAM used exceeds this (avoids freeze)
    ram_pause_resume: bool = False  # If True, when over max_ram_gb pause and wait until available >= ram_resume_available_gb then resume
    ram_resume_available_gb: float = 3.0  # Resume after pause when available RAM (GB) is at least this (Linux only)
    ram_poll_interval_sec: float = 300.0  # Poll interval (seconds) when waiting for RAM; 300 = 5 min

    # Model (smaller than 256 for faster training; must be multiple of 32, e.g. 64, 96, 128, 160, 192, 224, 256)
    image_size: tuple[int, int] = (128, 128)
    latent_dim: int = 512
    beta: float = 0.001
    no_pretrained: bool = False

    # Split architecture (target vs background)
    weight_target_loss: float = 1.0
    weight_background_loss: float = 0.5
    weight_kld: float = 0.001

    # Preprocessing
    apply_log: bool = False
    apply_robust_norm: bool = False
    apply_tvg: bool = False
    contrast_enhance: str = "none"  # "none" | "percentile" | "clahe"
    contrast_percentiles: tuple[float, float] = (2.0, 98.0)
    # GPR background removal: subtract mean/median trace per B-scan to suppress direct wave and horizontal noise
    apply_background_removal: bool = False
    background_removal_method: str = "mean"  # "mean" | "median"
    # Label = hyperbola + direct wave; percentile scale so hyperbola isn't squashed by strong direct wave
    label_percentile_scale: tuple[float, float] | None = (2.0, 98.0)
    # Weighted Dice: upweight lower part of B-scan (hyperbola region) so model learns it
    hyperbola_region_weight: float = 2.0
    hyperbola_region_fraction: float = 0.6
    # Downweight top rows (direct wave) in Dice so model is less focused on direct arrival
    direct_wave_region_fraction: float = 0.2  # top fraction of rows (e.g. 0.2 = top 20%)
    direct_wave_region_weight: float = 0.3   # weight for that region (e.g. 0.3 = less important)
    # When True, use background/ to derive hyperbola-only target (label - direct); output = hyperbola vs clutter
    use_hyperbola_only_label: bool = True

    # Schedule and early stopping
    cosine_scheduler: bool = False
    early_stop_patience: int = 20

    # Checkpoints
    save_every: int = 1
    resume_save_every: int = 5
    resume_save_named_every: int = 0  # when > 0, also save checkpoint_resume_{epoch}.pt every N epochs (e.g. 50)
    resume: str | None = None
    pred_viz_every: int = 20
    no_pred_viz: bool = False  # skip prediction visualizations (including epoch 1)
    plot_loss_every: int = 1  # plot loss curves every N epochs; 0 = skip
    no_metrics_csv: bool = False  # skip appending to metrics_epoch.csv

    # Device
    gpu: int | None = None  # 0, 1, 2, 3, or 4; None = use default (all visible)
    no_cuda: bool = False

    # Legacy / compatibility (val_ratio and val_folders used only when k_folds not used in some code paths)
    val_ratio: float = 0.2
    val_folders: list[str] | None = None
    # Optional folder range selection (by numeric index in folder name, e.g. clutter_0001raw..clutter_0100raw)
    folder_from: int | None = None
    folder_to: int | None = None
    # Quick run and sample caps (for lightweight sanity checks)
    quick_run: bool = False
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    preload_ram: bool = False  # load full train/val into RAM once (avoids slow NAS reads each batch)
    allow_local_output: bool = True  # allow any output_dir path (no redirect)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["image_size"] = list(self.image_size)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainConfig":
        d = d.copy()
        if "image_size" in d and isinstance(d["image_size"], list):
            d["image_size"] = tuple(d["image_size"])
        if "contrast_percentiles" in d and isinstance(d["contrast_percentiles"], list):
            d["contrast_percentiles"] = tuple(d["contrast_percentiles"])
        if "label_percentile_scale" in d and d["label_percentile_scale"] is not None and isinstance(d["label_percentile_scale"], list):
            d["label_percentile_scale"] = tuple(d["label_percentile_scale"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def get_experiment_id() -> str:
    """Unique run id: timestamp + short hash of time and pid."""
    t = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    try:
        import hashlib
        h = hashlib.sha256(f"{t}_{os.getpid()}".encode()).hexdigest()[:8]
    except Exception:
        h = "0"
    return f"exp_{t}_{h}"


def resolve_output_dir(output_dir: str, allow_non_nas: bool = True) -> str:
    """
    Resolve output directory to absolute path. No NAS redirect; use path as given.
    """
    output_dir = os.path.abspath(output_dir)
    return output_dir


def ensure_experiment_dir(base_output_dir: str) -> tuple[str, str]:
    """
    Create output_dir/exp_<id>/ and return (experiment_dir, experiment_id).
    base_output_dir should already be resolved (e.g. via resolve_output_dir).
    """
    exp_id = get_experiment_id()
    exp_dir = os.path.join(base_output_dir, exp_id)
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir, exp_id


def set_gpu_and_get_device(cfg: TrainConfig):
    """
    Set CUDA_VISIBLE_DEVICES if cfg.gpu is set (0-4), then return torch device.
    Call this at process start before any torch/cuda imports if you need to restrict GPU.
    """
    if cfg.gpu is not None and not cfg.no_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)
    import torch
    if cfg.no_cuda or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda", 0)


def get_device(cfg: TrainConfig):
    """Get torch device from config. Call after set_gpu_and_get_device or when GPU already set."""
    import torch
    if cfg.no_cuda or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda", 0)


def load_config(path: str) -> TrainConfig:
    """Load config from JSON or YAML file."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    if path.endswith(".json"):
        d = json.loads(raw)
    elif path.endswith(".yaml") or path.endswith(".yml"):
        try:
            import yaml
            d = yaml.safe_load(raw)
        except ImportError:
            raise ImportError("PyYAML required for YAML config. Install with: pip install pyyaml")
    else:
        raise ValueError("Config file must be .json or .yaml")
    return TrainConfig.from_dict(d)


def save_config(cfg: TrainConfig, dir_path: str, filename: str = "run_config.json") -> str:
    """Save effective config to dir_path/filename. Returns path. No GPU disk."""
    dir_path = resolve_output_dir(dir_path, allow_non_nas=True)
    os.makedirs(dir_path, exist_ok=True)
    out_path = os.path.join(dir_path, filename)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    return out_path


def _parse_contrast_percentiles(value: str | tuple[float, float]) -> tuple[float, float]:
    """Parse contrast_percentiles from CLI string '2,98' or return tuple as-is."""
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return (float(value[0]), float(value[1]))
    if isinstance(value, str):
        a, b = value.split(",", 1)
        return (float(a.strip()), float(b.strip()))
    return (2.0, 98.0)


def config_from_args(args) -> TrainConfig:
    """Build TrainConfig from argparse namespace (e.g. from train.py)."""
    defaults = TrainConfig()
    image_size = getattr(args, "image_size", defaults.image_size)
    if isinstance(image_size, list):
        image_size = tuple(image_size)
    return TrainConfig(
        data_root=getattr(args, "data_root", defaults.data_root),
        output_dir=getattr(args, "output_dir", defaults.output_dir),
        batch_size=getattr(args, "batch_size", 8),
        epochs=getattr(args, "epochs", 200),
        lr=getattr(args, "lr", 1e-4),
        k_folds=getattr(args, "k_folds", 2),
        seed=getattr(args, "seed", 42),
        num_workers=getattr(args, "num_workers", 2),
        max_ram_gb=getattr(args, "max_ram_gb", 60.0),
        ram_pause_resume=getattr(args, "ram_pause_resume", False),
        ram_resume_available_gb=getattr(args, "ram_resume_available_gb", 3.0),
        ram_poll_interval_sec=getattr(args, "ram_poll_interval_sec", 300.0),
        image_size=image_size,
        latent_dim=getattr(args, "latent_dim", 512),
        beta=getattr(args, "beta", 0.001),
        no_pretrained=getattr(args, "no_pretrained", False),
        weight_target_loss=getattr(args, "weight_target_loss", 1.0),
        weight_background_loss=getattr(args, "weight_background_loss", 0.5),
        weight_kld=getattr(args, "weight_kld", 0.001),
        apply_log=getattr(args, "log", False),
        apply_robust_norm=getattr(args, "robust", False),
        apply_tvg=getattr(args, "tvg", False),
        contrast_enhance=getattr(args, "contrast_enhance", "none"),
        contrast_percentiles=_parse_contrast_percentiles(getattr(args, "contrast_percentiles", "2,98")),
        apply_background_removal=getattr(args, "apply_background_removal", False),
        background_removal_method=getattr(args, "background_removal_method", "mean"),
        cosine_scheduler=getattr(args, "cosine_scheduler", False),
        early_stop_patience=getattr(args, "early_stop_patience", 20),
        save_every=getattr(args, "save_every", 1),
        resume_save_every=getattr(args, "resume_save_every", 5),
        resume_save_named_every=getattr(args, "resume_save_named_every", 0),
        resume=getattr(args, "resume", None),
        pred_viz_every=getattr(args, "pred_viz_every", 20),
        no_pred_viz=getattr(args, "no_pred_viz", False),
        plot_loss_every=getattr(args, "plot_loss_every", 1),
        no_metrics_csv=getattr(args, "no_metrics_csv", False),
        gpu=getattr(args, "gpu", None),
        no_cuda=getattr(args, "no_cuda", False),
        val_ratio=getattr(args, "val_ratio", 0.2),
        val_folders=getattr(args, "val_folders", None),
        folder_from=getattr(args, "folder_from", None),
        folder_to=getattr(args, "folder_to", None),
        quick_run=getattr(args, "quick_run", False),
        max_train_samples=getattr(args, "max_train_samples", None),
        max_val_samples=getattr(args, "max_val_samples", None),
        preload_ram=getattr(args, "preload_ram", False),
        allow_local_output=getattr(args, "allow_local_output", False),
        label_percentile_scale=None
        if getattr(args, "no_label_percentile_scale", False)
        else _parse_contrast_percentiles(getattr(args, "label_percentile_scale", "2,98")),
        hyperbola_region_weight=getattr(args, "hyperbola_region_weight", 2.0),
        hyperbola_region_fraction=getattr(args, "hyperbola_region_fraction", 0.6),
        direct_wave_region_fraction=getattr(args, "direct_wave_region_fraction", 0.2),
        direct_wave_region_weight=getattr(args, "direct_wave_region_weight", 0.3),
        use_hyperbola_only_label=not getattr(args, "no_hyperbola_only_label", False),
    )
