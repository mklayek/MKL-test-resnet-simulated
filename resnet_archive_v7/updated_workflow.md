# ResNet50 Split Deep Learning — Updated Workflow

This document describes the **split deep learning** pipeline for GPR target/background extraction: architecture, GPU selection, K-fold, resume checkpoints, config, visualization, and inference. The pre-split (single-head VAE) version is preserved in the archive.

---

## 1. Archive (pre-split version _v1)

- **Location:** `resnet/resnet_archive_v1/`
- **Contents:** Pre-split ResNet50-VAE codebase with `_v1` suffix in filenames:
  - `dataset_v1.py`, `loss_v1.py`, `model_v1.py`, `train_v1.py`, `evaluate_v1.py`
- **Usage:** Run from `resnet/` as `python -m resnet_archive_v1.train_v1 ...` or from inside the archive as `python train_v1.py ...`. See `resnet_archive_v1/README.md`.

---

## 2. Data source and layout

- **Source:** Data live under **nas/mklgpr/** (path configurable; see e.g. `build_raw_label_dataset` or existing docs for the exact subfolder).
- **Default DATA_ROOT:** `/nas/mklgpr/SIMULATEDGPRDATA/InputData` (overridable via `--data_root` or `GPR_DATA_ROOT`).
- **Layout:** Under `DATA_ROOT`, folders `clutter_01raw`, `clutter_02raw`, ... `clutter_05raw`. In each folder:
  - Raw B-scans: `RAW_<id>.out` (HDF5, `rxs/rx1/Ez`).
  - Labels: `labeled/label_<id>.out` (target-only B-scan).
- **Pairing:** For each raw file, a pair is used only if the matching label file exists. See `WORKFLOW_PROCESSES.txt` and `dataset.py` (`discover_pairs`, `get_raw_to_label_id`).

---

## 3. Split architecture (target vs background)

- **Encoder:** Shared ResNet50 backbone (1-channel input, no classification head); outputs bottleneck feature map and skip maps (s1–s4).
- **Target branch:** VAE bottleneck (mu, log_var, reparameterization) + UNet-style decoder → **target map** (sigmoid), supervised against labels (Dice + KLD).
- **Background branch:** Deterministic projection (linear) from encoder bottleneck + UNet-style decoder → **background/residual map** (sigmoid).
- **Loss:** `GPRSplitLoss`: target loss = Dice + weight_kld×KLD; background loss = L1(background_out, (input - target_out).clamp(0,1)); total = weight_target×target_loss + weight_background×background_loss.
- **Saving:** In training and inference, **target** and **background** outputs are written separately (e.g. `target/`, `background/` under the experiment or inference output dir). See inference section below.

---

## 4. GPU selection

- **Option:** `--gpu 0|1|2|3|4` to use a single GPU. If not set, the default CUDA device is used.
- **Mechanism:** `CUDA_VISIBLE_DEVICES` is set at process start so that only the chosen GPU is visible. Used in `train.py`, `inference.py`, and optionally `evaluate.py`.
- **Config:** The chosen GPU id is stored in the run config and in checkpoints for reproducibility.

---

## 5. K-fold (default 2-fold, optional 5-fold)

- **Default:** K-fold is always used with **default k=2** (`--k_folds 2`).
- **Optional:** `--k_folds 5` or `--k_folds 10` for 5- or 10-fold. `--k_folds 1` runs a single split (one fold).
- **Splitting:** By **folder** (no folder appears in both train and val for a given fold). Implemented in `dataset.k_fold_splits_by_folder`; requires at least k folders with data.
- **Outputs:** Each fold writes to `output_dir/<exp_id>/fold_0/`, `fold_1/`, ... (checkpoints, logs, metrics, plots).
- **Run one fold:** `--fold 0` (or 1, …) runs only that fold; `--fold -1` (default) runs all folds.

---

## 6. Checkpoints (best / last and resume)

- **Best and last (unchanged semantics):**
  - `checkpoint_best.pt`: saved when validation Dice improves (model, optimizer, epoch, fold_idx, metrics, args).
  - `checkpoint_last.pt`: saved every `--save_every` epochs and at the end (same structure).
- **Resume checkpoint (new, separate):**
  - **File:** `checkpoint_resume.pt` in each fold directory.
  - **Contents:** model_state_dict, optimizer_state_dict, scheduler_state_dict, epoch, fold_idx, best_val_dice, epochs_no_improve, metric_history, config.
  - **When written:** Every `--resume_save_every` epochs and at end of each fold.
  - **Optional named snapshots:** If `--resume_save_named_every N` is set (e.g. 50), also writes `checkpoint_resume_<epoch>.pt` every N epochs (and at final epoch).
  - **Resume:** `--resume /path/to/fold_i/checkpoint_resume.pt`. Training continues from that **exact** fold and **next** epoch (e.g. if saved at fold 2 epoch 110, training resumes at fold 2 epoch 111). No change to best/last files; resume is independent.

---

## 7. Configuration

- **Unified config:** `config.py` defines `TrainConfig` (dataclass) with all experiment parameters (data paths, batch size, epochs, lr, k_folds, GPU, resume path, loss weights, preprocessing flags, etc.).
- **Config file:** Optional `--config run_config.json` (or `.yaml`) to load defaults; CLI arguments override.
- **Per-run copy:** The effective config is saved as `run_config.json` in the experiment directory for each run so that runs are reproducible.
- **Experiment ID:** Each new run (when not resuming) gets a unique experiment dir: `output_dir/exp_<timestamp>_<hash>/` so that fold dirs, checkpoints, and logs are grouped and not overwritten.

---

## 8. Training pipeline (high-level)

1. **Config:** Load from file (if `--config`) and override with CLI → `TrainConfig`.
2. **Device:** Set GPU via `--gpu` (and `CUDA_VISIBLE_DEVICES`), then resolve device.
3. **Output:** Resolve `output_dir` (no GPU disk; redirect to NAS if needed). Create experiment dir and save config.
4. **Data:** Discover (raw, label) pairs; build K-fold splits by folder.
5. **Resume (optional):** If `--resume` is set, load resume checkpoint to get start fold and start epoch; then continue from that fold/epoch.
6. **Per fold:** For each fold index, build train/val loaders, create split model and `GPRSplitLoss`, train with `engine.train_one_epoch` and `engine.validate`, save best/last/resume, append metrics CSV, plot loss curves and (optionally) prediction viz.
7. **Engine:** `engine.py` provides `train_one_epoch`, `validate`, and resume save/load; no CLI.

---

## 9. Visualization and metrics

- **Loss curves:** Updated every epoch in each fold dir: `loss_curves.png` (train/val loss, dice, target loss, background loss). History is kept in memory (and in resume checkpoint) so that on resume the curve continues.
- **Prediction visualization:** Every `--pred_viz_every` epochs, sample validation batches and save panels (raw | target | background | label) under `fold_i/pred_viz/`.
- **Metrics archive:** After each epoch, metrics are appended to `fold_i/metrics_epoch.csv` (epoch, fold, train_loss, val_loss, train_dice, val_dice, target/background losses, lr). No writes to GPU local disk; all under the experiment dir on NAS or configured path.

---

## 10. Inference-only mode

- **Script:** `inference.py`
- **Usage:**  
  `python inference.py --checkpoint /path/to/checkpoint_best.pt --data_root /nas/mklgpr/... --output_dir /nas/mklgpr/.../inference_out [--save_plots] [--gpu 0]`
- **Behavior:** Loads the **split model** from the given checkpoint, runs forward pass on validation (or specified) pairs, and writes:
  - **target/** and **background/** subdirs: one `.npy` per sample (e.g. `sample_00000.npy`).
  - **compare/** (if `--save_plots`): PNGs with raw | target | background | label.
- **Output path:** Resolved with the same no-GPU-disk policy (e.g. to NAS if a local path is given).

---

## 11. Storage policy (no GPU disk)

- **Rule:** All saving (checkpoints, logs, config copies, plots, CSV/JSON metrics, inference outputs) must go to **NAS or another allowed backend**. Do **not** write to typical GPU node local storage (e.g. `/tmp` on GPU nodes).
- **Implementation:** `config.resolve_output_dir()` redirects non-NAS paths to `/nas/mklgpr/target_extract/...` so that by default outputs never land on GPU disk. Users must set `--output_dir` (and inference/output paths) to a path on NAS or an explicitly allowed location.

---

## 12. Module overview

| Module        | Role |
|---------------|------|
| `config.py`   | TrainConfig, experiment ID, output resolution, device selection, load/save config. |
| `dataset.py`  | Pair discovery, K-fold and train/val split by folder, GPRBscanDataset. |
| `model.py`    | ResNet50Encoder, GPRResNetVAE (legacy), GPRResNetSplit (target + background branches). |
| `loss.py`     | GPRVAELoss (legacy), GPRSplitLoss (target + background terms). |
| `engine.py`   | train_one_epoch, validate, resume checkpoint save/load. |
| `viz.py`      | Loss curves, prediction panels, metrics CSV append. |
| `train.py`    | CLI, config, K-fold loop, resume, engine and viz integration. |
| `inference.py`| Load split model, run on data, save target/background and optional compare plots. |
| `evaluate.py` | Legacy: load VAE checkpoint, Dice/SSIM and compare images (single-head). |
