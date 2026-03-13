"""
Dataset and data loading for GPR B-scan (raw + label) from gprMax .out (HDF5) files.
Supports log amplitude scaling, robust normalization, optional time-varying gain,
and train/validation split by folder to avoid data leakage.
"""

import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# Defaults (can be overridden by config or CLI)
DATA_ROOT = os.environ.get("GPR_DATA_ROOT", "/nas/mklgpr/SIMULATEDGPRDATA/InputDataNewMKL")
CLUTTER_DIRS = ["clutter_0001raw", "clutter_0002raw", "clutter_0003raw", "clutter_0004raw", "clutter_0005raw"]
LABELED_SUBDIR = "labeled"
CLUTTER_SUBDIR = "clutter"  # clutter folder: direct_wave + clutter (no cavity hyperbola)
RAW_PREFIX = "RAW_"
LABEL_PREFIX = "label_"
OUT_SUFFIX = ".out"

# Preprocessing (smaller than 256 for faster training; must be multiple of 32)
IMAGE_SIZE = (128, 128)  # (H, W)
DICE_EPS = 1e-6  # for numerical stability in loss (re-exported if needed)
BACKGROUND_SUBDIR = "background"


def get_raw_to_label_id(raw_filename: str) -> str | None:
    """Extract base id from raw filename. RAW_1500MHz_6_0001.out -> 1500MHz_6_0001."""
    if not raw_filename.startswith(RAW_PREFIX) or not raw_filename.endswith(OUT_SUFFIX):
        return None
    return raw_filename[len(RAW_PREFIX) : -len(OUT_SUFFIX)]


def discover_pairs(
    data_root: str | None = None,
    clutter_dirs: list[str] | None = None,
) -> list[tuple[str, str]]:
    """
    Scan clutter_*raw folders and build (raw_path, label_path) pairs.

    Supports both layouts:
      - Legacy: data_root/clutter_XXraw/RAW_*.out
      - New:    data_root/clutter_XXraw/raw/RAW_*.out
    Labels are always expected under: data_root/clutter_XXraw/labeled/label_*.out
    """
    data_root = data_root or DATA_ROOT
    clutter_dirs = clutter_dirs or CLUTTER_DIRS
    pairs: list[tuple[str, str]] = []
    for cd in clutter_dirs:
        base_dir = os.path.join(data_root, cd)
        # Prefer nested "raw" subfolder if present; otherwise use base_dir directly
        raw_dir = os.path.join(base_dir, "raw") if os.path.isdir(os.path.join(base_dir, "raw")) else base_dir
        label_dir = os.path.join(base_dir, LABELED_SUBDIR)
        if not os.path.isdir(raw_dir) or not os.path.isdir(label_dir):
            continue
        for name in os.listdir(raw_dir):
            if name == LABELED_SUBDIR:
                continue
            if not name.startswith(RAW_PREFIX) or not name.endswith(OUT_SUFFIX):
                continue
            base_id = get_raw_to_label_id(name)
            if not base_id:
                continue
            label_name = LABEL_PREFIX + base_id + OUT_SUFFIX
            raw_path = os.path.join(raw_dir, name)
            label_path = os.path.join(label_dir, label_name)
            if os.path.isfile(raw_path) and os.path.isfile(label_path):
                pairs.append((raw_path, label_path))
    return pairs


def discover_triplets(
    data_root: str | None = None,
    clutter_dirs: list[str] | None = None,
) -> list[tuple[str, str, str | None]]:
    """
    Like discover_pairs but also finds clutter file when available.
    Returns list of (raw_path, label_path, clutter_path | None).
    Label = hyperbola-only target; clutter = clutter-only (no cavity). Background branch learns clutter when present.
    Clutter file is looked up as clutter/<base_id>.out or clutter/clutter_<base_id>.out.
    """
    data_root = data_root or DATA_ROOT
    clutter_dirs = clutter_dirs or CLUTTER_DIRS
    triplets: list[tuple[str, str, str | None]] = []
    for cd in clutter_dirs:
        base_dir = os.path.join(data_root, cd)
        raw_dir = os.path.join(base_dir, "raw") if os.path.isdir(os.path.join(base_dir, "raw")) else base_dir
        label_dir = os.path.join(base_dir, LABELED_SUBDIR)
        clutter_dir = os.path.join(base_dir, CLUTTER_SUBDIR)
        has_clutter_dir = os.path.isdir(clutter_dir)
        if not os.path.isdir(raw_dir) or not os.path.isdir(label_dir):
            continue
        for name in os.listdir(raw_dir):
            if name == LABELED_SUBDIR:
                continue
            if not name.startswith(RAW_PREFIX) or not name.endswith(OUT_SUFFIX):
                continue
            base_id = get_raw_to_label_id(name)
            if not base_id:
                continue
            label_name = LABEL_PREFIX + base_id + OUT_SUFFIX
            raw_path = os.path.join(raw_dir, name)
            label_path = os.path.join(label_dir, label_name)
            if not os.path.isfile(raw_path) or not os.path.isfile(label_path):
                continue
            clutter_path = None
            if has_clutter_dir:
                for candidate in (base_id + OUT_SUFFIX, "clutter_" + base_id + OUT_SUFFIX, label_name):
                    p = os.path.join(clutter_dir, candidate)
                    if os.path.isfile(p):
                        clutter_path = p
                        break
            triplets.append((raw_path, label_path, clutter_path))
    return triplets


def discover_background_samples(
    data_root: str | None = None,
) -> list[tuple[str, str | None]]:
    """
    Scan data_root/background/*.out and return list of (filepath, None).
    These are background-only B-scans (no target); label is treated as all zeros in the dataset.
    Each file is expected to be gprMax HDF5 with rxs/rx1/Ez (same as clutter raw).
    """
    data_root = data_root or DATA_ROOT
    bg_dir = os.path.join(data_root, BACKGROUND_SUBDIR)
    if not os.path.isdir(bg_dir):
        return []
    result: list[tuple[str, str | None]] = []
    for name in sorted(os.listdir(bg_dir)):
        if name.startswith(".") or not name.endswith(OUT_SUFFIX):
            continue
        path = os.path.join(bg_dir, name)
        if os.path.isfile(path):
            result.append((path, None))
    return result


def read_bscan_ez_rx1(filepath: str) -> np.ndarray:
    """
    Read one gprMax .out (HDF5) and return 2D B-scan from Ez field of rx1.
    Returns array of shape (time_steps, num_receivers) as float32.
    Uses f['rxs']['rx1']['Ez'][:].
    """
    with h5py.File(filepath, "r") as f:
        ez = np.asarray(f["rxs"]["rx1"]["Ez"][:], dtype=np.float32)
    ez = np.squeeze(ez)
    if ez.ndim == 1:
        ez = ez[:, np.newaxis]  # (time,) -> (time, 1)
    return ez


def log_amplitude(x: np.ndarray) -> np.ndarray:
    """Compress dynamic range: sign(x) * log(1 + |x|)."""
    return np.sign(x) * np.log1p(np.abs(x))


def robust_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize using median and interquartile range. Applied per image."""
    med = np.median(x)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    if iqr < eps:
        iqr = 1.0
    return (x - med) / iqr


def background_removal_trace(bscan: np.ndarray, method: str = "mean") -> np.ndarray:
    """
    GPR background removal: subtract the average (or median) trace from each trace.
    Removes horizontally invariant signals (direct wave, antenna ringing, etc.) and
    enhances localized reflections (e.g. hyperbolas). Not related to the background/ folder.
    S_corrected(t, x) = S(t, x) - S_bar(t), where S_bar(t) is mean or median over traces.
    bscan: (time_steps, num_traces). method: 'mean' or 'median'.
    """
    if bscan.size == 0:
        return bscan
    if method == "median":
        ref = np.median(bscan, axis=1, keepdims=True).astype(np.float32)
    else:
        ref = np.mean(bscan, axis=1, keepdims=True).astype(np.float32)
    return (bscan.astype(np.float32) - ref).astype(np.float32)


def time_varying_gain(bscan: np.ndarray, gain_type: str = "linear") -> np.ndarray:
    """
    Optional time-varying gain (boost later time samples).
    gain_type: 'linear', 'sqrt', or 'none'.
    """
    if gain_type == "none" or gain_type is None:
        return bscan
    H = bscan.shape[0]
    if H == 0:
        return bscan
    t = np.linspace(1.0, 2.0, H, dtype=np.float32)  # 1..2 along time
    if gain_type == "sqrt":
        t = np.sqrt(t)
    elif gain_type != "linear":
        t = np.ones(H, dtype=np.float32)
    return bscan * t[:, np.newaxis]


def contrast_enhance_percentile(x: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    """Clip to percentile range and scale to [0, 1]. Applied to raw input only."""
    lo, hi = np.percentile(x, [p_low, p_high])
    if hi - lo > 1e-8:
        x = np.clip(x, lo, hi)
        x = (x - lo) / (hi - lo)
    else:
        x = np.zeros_like(x)
    return x.astype(np.float32)


def contrast_enhance_clahe(x: np.ndarray, clip_limit: float = 2.0, tile_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """CLAHE on normalized 8-bit image; return float32 in [0, 1]. Applied to raw input only."""
    try:
        import cv2
    except ImportError:
        return contrast_enhance_percentile(x, 2.0, 98.0)
    xmin, xmax = x.min(), x.max()
    if xmax - xmin > 1e-8:
        x_norm = (x - xmin) / (xmax - xmin)
    else:
        x_norm = np.zeros_like(x)
    x_uint8 = (np.clip(x_norm, 0, 1) * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    out = clahe.apply(x_uint8)
    return (out.astype(np.float32) / 255.0)


def preprocess_bscan(
    bscan: np.ndarray,
    apply_log: bool = False,
    apply_tvg: bool = False,
    tvg_type: str = "linear",
    apply_robust_norm: bool = False,
    target_size: tuple[int, int] = (128, 128),
    scale_labels_0_1: bool = False,
    contrast_enhance: str = "none",
    contrast_percentiles: tuple[float, float] = (2.0, 98.0),
    apply_background_removal: bool = False,
    background_removal_method: str = "mean",
) -> np.ndarray:
    """
    Preprocessing: optional background removal (trace mean/median) -> TVG -> log -> robust norm -> [contrast] -> resize.
    Background removal: subtract mean/median trace per B-scan to suppress direct wave and horizontal noise (GPR convention).
    contrast_enhance: "none" | "percentile" | "clahe" (applied to raw only; use "none" for labels).
    """
    x = bscan.astype(np.float32)
    if apply_background_removal:
        x = background_removal_trace(x, method=background_removal_method)
    if apply_tvg:
        x = time_varying_gain(x, gain_type=tvg_type)
    if apply_log:
        x = log_amplitude(x)
    if apply_robust_norm:
        x = robust_normalize(x)
    if contrast_enhance == "percentile":
        x = contrast_enhance_percentile(x, contrast_percentiles[0], contrast_percentiles[1])
    elif contrast_enhance == "clahe":
        x = contrast_enhance_clahe(x)
    if scale_labels_0_1:
        # Scale to [0, 1] for sigmoid target (e.g. labels)
        xmin, xmax = x.min(), x.max()
        if xmax - xmin > 1e-8:
            x = (x - xmin) / (xmax - xmin)
        else:
            x = np.zeros_like(x)
        x = np.clip(x, 0.0, 1.0)
    # Resize using bilinear
    if x.shape != target_size:
        t = torch.from_numpy(x).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        t = F.interpolate(t, size=target_size, mode="bilinear", align_corners=False)
        x = t.squeeze(0).squeeze(0).numpy()
    return x.astype(np.float32)


def get_folder_for_pair(raw_path: str, data_root: str) -> str:
    """Return folder name (e.g. clutter_0002raw or background) for a (raw_path, label_path) pair."""
    raw_dir = os.path.normpath(os.path.dirname(raw_path))
    folder = os.path.basename(raw_dir)
    # If raw files are under a nested "raw" directory, go one level up
    if folder == "raw":
        parent = os.path.dirname(raw_dir)
        folder = os.path.basename(parent)
    return folder


def k_fold_splits_by_folder(
    pairs: list[tuple[str, str | None]],
    data_root: str,
    k: int,
    seed: int = 42,
) -> list[tuple[list[tuple[str, str | None]], list[tuple[str, str | None]]]]:
    """
    K-fold split by group (folder). Each folder is a group; no folder appears in both train and val for a fold.
    Returns list of K (train_pairs, val_pairs). Requires at least K folders with data.
    Pairs may be (raw_path, label_path) or (raw_path, label_path, clutter_path|None); background (raw_path, None).
    """
    rng = np.random.default_rng(seed)
    # Group pairs by folder (preserve 2- or 3-tuple)
    folder_to_pairs: dict[str, list] = {}
    for item in pairs:
        raw_path, label_path = item[0], item[1]
        folder = get_folder_for_pair(raw_path, data_root)
        folder_to_pairs.setdefault(folder, []).append(item)
    folders = sorted(folder_to_pairs.keys())
    if len(folders) < k:
        raise ValueError(
            f"K-fold by group requires at least K folders. Got {len(folders)} folders but k={k}. "
            "Use k_folds <= number of clutter dirs with data."
        )
    # Shuffle folder order for fold assignment
    rng.shuffle(folders)
    # Assign each folder to a fold index 0..k-1
    fold_indices = np.arange(len(folders)) % k
    result: list[tuple[list, list]] = []
    for val_fold_idx in range(k):
        val_folders_set = set(folders[i] for i in range(len(folders)) if fold_indices[i] == val_fold_idx)
        train_pairs = []
        val_pairs = []
        for folder, pair_list in folder_to_pairs.items():
            if folder in val_folders_set:
                val_pairs.extend(pair_list)
            else:
                train_pairs.extend(pair_list)
        result.append((train_pairs, val_pairs))
    return result


def train_val_split_by_folder(
    pairs: list[tuple[str, str | None]],
    data_root: str,
    val_folders: list[str] | None = None,
    val_ratio: float | None = None,
    seed: int = 42,
) -> tuple[list[tuple[str, str | None]], list[tuple[str, str | None]]]:
    """
    Split pairs by folder to avoid data leakage.
    If val_folders is given, use those folder names (e.g. ['clutter_04raw','clutter_05raw']) for validation.
    Else use val_ratio of folders. When only a single folder is available, fall back
    to a random split of pairs within that folder so that both train and val are non-empty.
    """
    if not pairs:
        return [], []

    # Determine folders actually present in these pairs
    folder_names = sorted({get_folder_for_pair(item[0], data_root) for item in pairs})

    # Special-case: only one folder available and no explicit val_folders -> split by samples
    if len(folder_names) == 1 and val_folders is None:
        rng = np.random.default_rng(seed)
        indices = np.arange(len(pairs))
        rng.shuffle(indices)
        ratio = val_ratio if val_ratio is not None else 0.2
        n_val = max(1, int(len(pairs) * ratio))
        val_idx = set(indices[-n_val:])
        train_pairs = [p for i, p in enumerate(pairs) if i not in val_idx]
        val_pairs = [p for i, p in enumerate(pairs) if i in val_idx]
        # Ensure both splits are non-empty; if not, fall back to all train or all val as needed
        if not train_pairs:
            train_pairs, val_pairs = val_pairs, train_pairs
        return train_pairs, val_pairs

    if val_folders is not None:
        val_set = set(os.path.normpath(os.path.join(data_root, d)) for d in val_folders)
        train_pairs = []
        val_pairs = []
        for item in pairs:
            raw_path = item[0]
            raw_dir = os.path.normpath(os.path.dirname(raw_path))
            if raw_dir in val_set:
                val_pairs.append(item)
            else:
                train_pairs.append(item)
        return train_pairs, val_pairs

    # By ratio: use last val_ratio of *present* folders as val
    n_dirs = len(folder_names)
    n_val_dirs = max(1, int(n_dirs * (val_ratio or 0.2)))
    val_dirs = set(folder_names[-n_val_dirs:])
    train_pairs = []
    val_pairs = []
    for item in pairs:
        folder = get_folder_for_pair(item[0], data_root)
        if folder in val_dirs:
            val_pairs.append(item)
        else:
            train_pairs.append(item)
    return train_pairs, val_pairs


def _normalize_pairs(
    pairs: list[tuple[str, str | None] | tuple[str, str | None, str | None]],
) -> list[tuple[str, str | None, str | None]]:
    """Ensure each element is (raw_path, label_path, clutter_path | None)."""
    out: list[tuple[str, str | None, str | None]] = []
    for p in pairs:
        if len(p) == 2:
            out.append((p[0], p[1], None))
        else:
            out.append((p[0], p[1], p[2]))
    return out


def _load_direct_wave_reference(
    data_root: str,
    image_size: tuple[int, int],
    apply_log: bool,
    apply_tvg: bool,
    tvg_type: str,
    apply_robust_norm: bool,
    apply_background_removal: bool = False,
    background_removal_method: str = "mean",
) -> np.ndarray | None:
    """Load mean of background/*.out as direct-wave reference (same preprocessing as label, no contrast)."""
    bg_dir = os.path.join(data_root, BACKGROUND_SUBDIR)
    if not os.path.isdir(bg_dir):
        return None
    paths = []
    for name in sorted(os.listdir(bg_dir)):
        if name.startswith(".") or not name.endswith(OUT_SUFFIX):
            continue
        paths.append(os.path.join(bg_dir, name))
    if not paths:
        return None
    with h5py.File(paths[0], "r") as f:
        if "rxs" not in f or "rx1" not in f["rxs"]:
            return None
    arrays = []
    for p in paths:
        try:
            x = read_bscan_ez_rx1(p)
            x = preprocess_bscan(
                x,
                apply_log=apply_log,
                apply_tvg=apply_tvg,
                tvg_type=tvg_type,
                apply_robust_norm=apply_robust_norm,
                target_size=image_size,
                scale_labels_0_1=False,
                contrast_enhance="none",
                contrast_percentiles=(2.0, 98.0),
                apply_background_removal=apply_background_removal,
                background_removal_method=background_removal_method,
            )
            arrays.append(x)
        except Exception:
            continue
    if not arrays:
        return None
    return np.mean(arrays, axis=0).astype(np.float32)


class GPRBscanDataset(Dataset):
    """
    PyTorch Dataset: each item is (raw_tensor, label_tensor, clutter_tensor) all (1, H, W).
    Pairs may be (raw_path, label_path) or (raw_path, label_path, clutter_path|None).
    Background-only: (raw_path, None, None) -> label = zeros, clutter_t = raw (direct wave).
    When use_hyperbola_only_label and data_root given: target = (label - direct_wave_ref).clip(0,1) so direct wave from background/ is removed from label.
    When clutter_path is set, clutter_t is preprocessed clutter for background branch.
    """

    def __init__(
        self,
        pairs: list[tuple[str, str | None] | tuple[str, str | None, str | None]],
        image_size: tuple[int, int] = (128, 128),
        apply_log: bool = False,
        apply_tvg: bool = False,
        tvg_type: str = "linear",
        apply_robust_norm: bool = False,
        scale_labels_0_1: bool = True,
        read_field: str = "Ez",
        contrast_enhance: str = "none",
        contrast_percentiles: tuple[float, float] = (2.0, 98.0),
        label_percentile_scale: tuple[float, float] | None = (2.0, 98.0),
        use_hyperbola_only_label: bool = False,
        data_root: str | None = None,
        apply_background_removal: bool = False,
        background_removal_method: str = "mean",
    ):
        self.pairs = _normalize_pairs(pairs)
        self.image_size = image_size
        self.apply_log = apply_log
        self.apply_tvg = apply_tvg
        self.tvg_type = tvg_type
        self.apply_robust_norm = apply_robust_norm
        self.scale_labels_0_1 = scale_labels_0_1
        self.read_field = read_field
        self.contrast_enhance = contrast_enhance
        self.contrast_percentiles = contrast_percentiles
        self.label_percentile_scale = label_percentile_scale
        self.use_hyperbola_only_label = use_hyperbola_only_label
        self.apply_background_removal = apply_background_removal
        self.background_removal_method = background_removal_method
        self._direct_ref: np.ndarray | None = None
        if use_hyperbola_only_label and data_root:
            self._direct_ref = _load_direct_wave_reference(
                data_root, image_size, apply_log, apply_tvg, tvg_type, apply_robust_norm,
                apply_background_removal=apply_background_removal,
                background_removal_method=background_removal_method,
            )

    def __len__(self) -> int:
        return len(self.pairs)

    def _read_bscan(self, filepath: str) -> np.ndarray:
        """Read B-scan; support both rx1-only and multi-rx for compatibility."""
        with h5py.File(filepath, "r") as f:
            if "rxs" not in f or "rx1" not in f["rxs"]:
                raise ValueError(f"No rxs/rx1 in {filepath}")
            ez = np.asarray(f["rxs"]["rx1"]["Ez"][:], dtype=np.float32)
        ez = np.squeeze(ez)
        if ez.ndim == 1:
            ez = ez[:, np.newaxis]
        return ez

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (raw_t, label_t, clutter_t). clutter_t is zeros when no clutter file (for batching)."""
        raw_path, label_path, clutter_path = self.pairs[idx]
        raw = self._read_bscan(raw_path)
        if label_path is None:
            # Background-only (e.g. background/): label=zeros, background target = raw
            raw = preprocess_bscan(
                raw,
                apply_log=self.apply_log,
                apply_tvg=self.apply_tvg,
                tvg_type=self.tvg_type,
                apply_robust_norm=self.apply_robust_norm,
                target_size=self.image_size,
                scale_labels_0_1=False,
                contrast_enhance=self.contrast_enhance,
                contrast_percentiles=self.contrast_percentiles,
                apply_background_removal=self.apply_background_removal,
                background_removal_method=self.background_removal_method,
            )
            raw_t = torch.from_numpy(raw).unsqueeze(0)  # (1, H, W)
            label_t = torch.zeros(raw_t.shape, dtype=raw_t.dtype)
            clutter_t = raw_t.clone()  # background branch learns "raw" (direct wave only)
            return raw_t, label_t, clutter_t
        label = self._read_bscan(label_path)
        clutter = self._read_bscan(clutter_path) if clutter_path else None
        min_t = min(raw.shape[0], label.shape[0], clutter.shape[0] if clutter is not None else raw.shape[0])
        min_r = min(raw.shape[1], label.shape[1], clutter.shape[1] if clutter is not None else raw.shape[1])
        raw = raw[:min_t, :min_r]
        label = label[:min_t, :min_r]
        if clutter is not None:
            clutter = clutter[:min_t, :min_r]
        raw = preprocess_bscan(
            raw,
            apply_log=self.apply_log,
            apply_tvg=self.apply_tvg,
            tvg_type=self.tvg_type,
            apply_robust_norm=self.apply_robust_norm,
            target_size=self.image_size,
            scale_labels_0_1=False,
            contrast_enhance=self.contrast_enhance,
            contrast_percentiles=self.contrast_percentiles,
            apply_background_removal=self.apply_background_removal,
            background_removal_method=self.background_removal_method,
        )
        # Label = direct wave + hyperbola; target = label - direct (hyperbola only) when reference available
        label = preprocess_bscan(
            label,
            apply_log=self.apply_log,
            apply_tvg=self.apply_tvg,
            tvg_type=self.tvg_type,
            apply_robust_norm=self.apply_robust_norm,
            target_size=self.image_size,
            scale_labels_0_1=False if self.label_percentile_scale is not None else self.scale_labels_0_1,
            contrast_enhance="none",
            contrast_percentiles=self.contrast_percentiles,
            apply_background_removal=self.apply_background_removal,
            background_removal_method=self.background_removal_method,
        )
        if self._direct_ref is not None and self._direct_ref.shape == label.shape:
            label = np.clip(label.astype(np.float32) - self._direct_ref.astype(np.float32), 0.0, 1.0)
        if self.label_percentile_scale is not None:
            p_lo, p_hi = self.label_percentile_scale[0], self.label_percentile_scale[1]
            lo, hi = np.percentile(label, [p_lo, p_hi])
            if hi - lo > 1e-8:
                label = np.clip(label, lo, hi).astype(np.float32)
                label = (label - lo) / (hi - lo)
            else:
                label = np.zeros_like(label, dtype=np.float32)
            label = np.clip(label, 0.0, 1.0).astype(np.float32)
        raw_t = torch.from_numpy(raw).unsqueeze(0)
        label_t = torch.from_numpy(label).unsqueeze(0)
        if clutter is not None:
            clutter = preprocess_bscan(
                clutter,
                apply_log=self.apply_log,
                apply_tvg=self.apply_tvg,
                tvg_type=self.tvg_type,
                apply_robust_norm=self.apply_robust_norm,
                target_size=self.image_size,
                scale_labels_0_1=False,
                contrast_enhance=self.contrast_enhance,
                contrast_percentiles=self.contrast_percentiles,
                apply_background_removal=self.apply_background_removal,
                background_removal_method=self.background_removal_method,
            )
            if self.label_percentile_scale is not None:
                cp_lo, cp_hi = self.label_percentile_scale[0], self.label_percentile_scale[1]
                lo, hi = np.percentile(clutter, [cp_lo, cp_hi])
                if hi - lo > 1e-8:
                    clutter = np.clip(clutter, lo, hi).astype(np.float32)
                    clutter = (clutter - lo) / (hi - lo)
                else:
                    clutter = np.zeros_like(clutter, dtype=np.float32)
                clutter = np.clip(clutter, 0.0, 1.0).astype(np.float32)
            clutter_t = torch.from_numpy(clutter).unsqueeze(0)
        else:
            clutter_t = torch.zeros_like(raw_t)
        return raw_t, label_t, clutter_t
