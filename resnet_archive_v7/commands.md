# ResNet50 Split-DL — Command Reference

Paths used in examples (use NAS; do not write to GPU local disk):

- `DATA_ROOT=/nas/mklgpr/SIMULATEDGPRDATA/InputData` (or `InputDatanew` / your dataset)
- `OUTPUT_DIR=/nas/mklgpr/target_extract/checkpoints`

See **updated_workflow.md** for pipeline details and **WORKFLOW_PROCESSES.txt** for data layout.

---

## 1. Training (split model: target + background)

Default: **2-fold** (all data divided into two parts; one part validation per fold). Experiment dir: `output_dir/exp_<id>/fold_0/`, `fold_1/`, …

### Basic run (2-fold, default GPU)

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR
```

### Choose one GPU (0–4)

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --gpu 0
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --gpu 2
```

### Choose 3 GPUs out of 4 (e.g. use 0, 1, 2 only)

Set `CUDA_VISIBLE_DEVICES` so only those devices are visible; do **not** pass `--gpu` (that would force a single GPU). The script will use all visible GPUs (e.g. DataParallel over 0, 1, 2).

```bash
CUDA_VISIBLE_DEVICES=0,1,2 python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR
```

### 2-fold (explicit; same as default)

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --k_folds 2
```

### 5-fold (all folds)

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --k_folds 5 --fold -1
```

### Single fold (e.g. fold 0 or fold 2)

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --k_folds 5 --fold 0
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --k_folds 5 --fold 2
```

### Resume from checkpoint (e.g. fold 2, epoch 110)

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --k_folds 5 --resume $OUTPUT_DIR/exp_20250101_123456_abc/fold_2/checkpoint_resume.pt
```

### Config file + CLI overrides

```bash
python train.py --config run_config.json --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --epochs 300
```

### Input size (default 128×128; must be multiple of 32)

Smaller than 256×256 for faster training. Valid: 64, 96, 128, 160, 192, 224, 256.

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --image_size 128 128
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --image_size 64 64
```

### Quick run (lightweight sanity check: 10 epochs, 1 fold)

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --quick_run
```

Optional: cap train/val size for even faster runs:

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --quick_run --max_train_samples 500 --max_val_samples 200
```

### Background-only data (no target)

If `data_root/background/` exists and contains `.out` files (e.g. `background_600MHz_merged.out`), they are loaded automatically and used with all-zero labels so the model learns air-cavity vs background. No extra flags needed.

### Contrast enhancement (raw input only)

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --contrast_enhance percentile --contrast_percentiles 2,98
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --contrast_enhance clahe
```

### Preprocessing (log, robust norm, TVG)

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --log --robust --tvg
```

### More epochs, cosine LR, early stopping

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --epochs 300 --cosine_scheduler --early_stop_patience 20
```

### Split loss weights, batch size, resume save interval

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --weight_target_loss 1.0 --weight_background_loss 0.5 --batch_size 16 --resume_save_every 10 --resume_save_named_every 50 --pred_viz_every 10
```

### CPU only

```bash
python train.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR --no_cuda
```

---

## 2. Inference (split model → target + background outputs)

Writes `output_dir/target/`, `output_dir/background/` (and optionally `compare/`).

### Basic (target + background .npy only)

```bash
python inference.py --checkpoint $OUTPUT_DIR/exp_<id>/fold_0/checkpoint_best.pt --data_root $DATA_ROOT --output_dir $OUTPUT_DIR/inference_out
```

### With comparison plots (raw | target | background | label)

```bash
python inference.py --checkpoint $OUTPUT_DIR/exp_<id>/fold_0/checkpoint_best.pt --data_root $DATA_ROOT --output_dir $OUTPUT_DIR/inference_out --save_plots
```

### Limit samples, choose GPU

```bash
python inference.py --checkpoint $OUTPUT_DIR/.../checkpoint_best.pt --data_root $DATA_ROOT --output_dir $OUTPUT_DIR/inference_out --num_samples 50 --gpu 1
```

### Match training preprocessing

```bash
python inference.py --checkpoint $OUTPUT_DIR/.../checkpoint_best.pt --data_root $DATA_ROOT --output_dir $OUTPUT_DIR/inference_out --log --tvg --robust
```

---

## 3. Evaluation (legacy VAE or single-head checkpoints)

For **pre-split** checkpoints (e.g. from archive or old runs): Raw | Predicted | Label + Dice/SSIM.

```bash
python evaluate.py --checkpoint checkpoint_best.pt --data_root $DATA_ROOT --output_dir compare
python evaluate.py --checkpoint $OUTPUT_DIR/fold_0/checkpoint_best.pt --data_root $DATA_ROOT --output_dir compare_fold0 --num_samples 50 --tvg
```

---

## 4. Archive (pre-split _v1, and v2)

**v2** = current snapshot before small-input/background/quick_run/contrast changes (see `resnet_archive_v2/`).

Run the archived single-head VAE trainer/evaluator from the project root:

```bash
cd resnet
python -m resnet_archive_v1.train_v1 --data_root $DATA_ROOT --output_dir $OUTPUT_DIR/archive_v1
python -m resnet_archive_v1.evaluate_v1 --checkpoint $OUTPUT_DIR/archive_v1/fold_0/checkpoint_best.pt --data_root $DATA_ROOT --output_dir compare_v1
```

Or from inside the archive:

```bash
cd resnet/resnet_archive_v1
python train_v1.py --data_root $DATA_ROOT --output_dir $OUTPUT_DIR/archive_v1
```

---

## 5. Output layout (split-DL training)

```
output_dir/
  exp_<timestamp>_<hash>/
    run_config.json
    fold_0/
      checkpoint_best.pt
      checkpoint_last.pt
      checkpoint_resume.pt
      training_log.txt
      metrics_epoch.csv
      loss_curves.png
      pred_viz/
        pred_epoch0001_sample0.png
        ...
      logs/          (TensorBoard)
    fold_1/
      ...
```

Inference:

```
output_dir/inference_out/
  target/
    sample_00000.npy
    ...
  background/
    sample_00000.npy
    ...
  compare/           (if --save_plots)
    sample_00000.png
    ...
```

---

## 6. Data and output location (NAS vs local disk)

Use this section when you run with data and/or checkpoints on NAS only, or with data and checkpoints on local disk (e.g. `/data1`) for faster I/O.

### Everything on NAS

Data and checkpoints both on NAS. Use NAS paths for `--data_root` and `--output_dir`. No extra flags. By default non-NAS output paths are redirected to NAS.

**5-fold, folders 1–5, 150 epochs, 128×128, preload (one-time load into RAM for faster epochs):**

```bash
python train.py \
  --data_root /nas/mklgpr/SIMULATEDGPRDATA/InputDataNewMKL \
  --output_dir /nas/mklgpr/target_extract/checkpoints \
  --image_size 128 128 \
  --k_folds 5 \
  --folder_from 1 \
  --folder_to 5 \
  --epochs 150 \
  --max_ram_gb 60 \
  --preload_ram
```

**Quick run (10 epochs, 1 fold) on NAS:**

```bash
python train.py --data_root /nas/mklgpr/SIMULATEDGPRDATA/InputDataNewMKL --output_dir /nas/mklgpr/target_extract/checkpoints --quick_run --image_size 128 128 --folder_from 1 --folder_to 10
```

### Data on local disk (/data1), output on NAS

Copy clutter (and optionally background) from NAS to e.g. `/data1/mkl/` for faster reads. Checkpoints still go to NAS (omit `--allow_local_output`; if you pass a local path as `--output_dir` it is redirected to NAS).

```bash
# Example: data in /data1/mkl (clutter_0001raw..clutter_0010raw, background), checkpoints on NAS
python train.py \
  --data_root /data1/mkl \
  --output_dir /nas/mklgpr/target_extract/checkpoints \
  --image_size 128 128 \
  --k_folds 5 \
  --folder_from 1 \
  --folder_to 5 \
  --epochs 150 \
  --preload_ram
```

### Data and output on local disk (/data1)

Data in `/data1/mkl/` (e.g. `clutter_0001raw` … `clutter_0005raw`, `background/`). Checkpoints in `/data1/mklresnetchecks/`. Use **`--allow_local_output`** so the script does not redirect the output path to NAS.

**5-fold, folders 1–5, 150 epochs, 128×128, preload, checkpoints on /data1:**

```bash
python train.py \
  --data_root /data1/mkl \
  --output_dir /data1/mklresnetchecks \
  --image_size 128 128 \
  --k_folds 5 \
  --folder_from 1 \
  --folder_to 5 \
  --epochs 150 \
  --preload_ram \
  --allow_local_output
```

**Recommended faster variant (batch_size 64, fewer prediction viz):**  
Larger batches mean fewer steps per epoch and faster training. Saving prediction plots every 50 epochs reduces I/O. Data and checkpoints stay on `/data1`.

```bash
python train.py --data_root /data1/mkl --output_dir /data1/mklresnetchecks --image_size 128 128 --k_folds 5 --folder_from 1 --folder_to 5 --epochs 150 --preload_ram --allow_local_output --batch_size 64 --pred_viz_every 50
```

**Details:**

- **Preparing /data1/mkl:** Copy clutter folders and (optionally) `background/` from NAS to `/data1/mkl/` so that `ls /data1/mkl` shows e.g. `background`, `clutter_0001raw`, `clutter_0002raw`, …
- **Preload:** `--preload_ram` loads the train/val set into CPU RAM once (no GPU storage); epochs then run from RAM. Use with local data for a faster one-time load.
- **Allow local output:** Without `--allow_local_output`, a non-NAS `--output_dir` (e.g. `/data1/mklresnetchecks`) is redirected to `/nas/mklgpr/target_extract/<basename>`. With `--allow_local_output`, checkpoints are written to the given path on the local disk.

---

## 7. Environment variables

- `GPR_DATA_ROOT` — default `--data_root`
- `GPR_OUTPUT_DIR` — default `--output_dir`

Example:

```bash
export GPR_DATA_ROOT=/nas/mklgpr/SIMULATEDGPRDATA/InputData
export GPR_OUTPUT_DIR=/nas/mklgpr/target_extract/checkpoints
python train.py
```
