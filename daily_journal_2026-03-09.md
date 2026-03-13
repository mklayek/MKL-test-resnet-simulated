# Training daily journal

*New entries are added below; previous entries are kept for reference.*

---

## 2026-03-09 – Training Run (Mute InputData)

- **Date**: 2026-03-09  
- **Description**: Full training run on muted GPR input data with RAM pause–resume enabled to protect an older GPU/host with limited RAM.

### Command

```bash
python train.py \
  --data_root /data1/gprmax_models/InputDataMute \
  --output_dir /data1/mklresnetchecks/trainmute \
  --image_size 128 128 \
  --folder_from 1 \
  --folder_to 10 \
  --epochs 300 \
  --batch_size 32 \
  --max_ram_gb 40 \
  --ram_pause_resume \
  --ram_resume_available_gb 3 \
  --num_workers 2 \
  --no_pred_viz \
  --plot_loss_every 0 \
  --no_metrics_csv \
  --allow_local_output \
  --resume_save_every 2
```

### Argument notes

- **`--data_root /data1/gprmax_models/InputDataMute`**: Use the muted GPR input dataset.
- **`--output_dir /data1/mklresnetchecks/trainmute`**: Save checkpoints, logs, and artifacts into the `trainmute` folder.
- **`--image_size 128 128`**: Train on 128×128 slices (matches current model/config expectations).
- **`--folder_from 1 --folder_to 10`**: Use clutter folders 1 through 10.
- **`--epochs 300`**: Long training run to fully converge on this dataset.
- **`--batch_size 32`**: Batch size chosen to balance GPU memory and stability.
- **`--max_ram_gb 40`**: If system RAM used reaches ~40 GB, trigger the RAM protection logic.
- **`--ram_pause_resume`**: Instead of exiting when over `max_ram_gb`, pause the run, clear RAM, and wait until enough RAM is free, then resume.
- **`--ram_resume_available_gb 3`**: Resume once at least 3 GB of RAM is available again (Linux `/proc/meminfo` based).
- **`--num_workers 2`**: Two DataLoader workers to keep I/O reasonably fast without duplicating too much data in RAM.
- **`--no_pred_viz`**: Disable prediction visualizations to save time and disk.
- **`--plot_loss_every 0`**: Skip loss-curve plotting during training (can be plotted later if needed).
- **`--no_metrics_csv`**: Do not write per-epoch metrics CSV (simpler, fewer small I/O writes).
- **`--allow_local_output`**: Allow writing directly to the given output path without redirecting to NAS.
- **`--resume_save_every 2`**: Save a resume checkpoint every 2 epochs for safer recovery from interruptions.
- **`--resume_save_named_every 50`** (optional): Additionally save unique resume snapshots like `checkpoint_resume_50.pt`, `checkpoint_resume_100.pt`, ... every N epochs (0 = disabled).

---

## 2026-03-10 – Resume from checkpoint (same run, fold_0)

- **Date**: 2026-03-10  
- **Description**: Resume training from `checkpoint_resume.pt` after interruption or pause. Same experiment `exp_20260310_103307_60151caa`, fold 0.

### Command

```bash
python train.py \
  --data_root /data1/gprmax_models/InputDataMute \
  --output_dir /data1/mklresnetchecks/trainmute \
  --image_size 128 128 \
  --folder_from 1 \
  --folder_to 10 \
  --epochs 300 \
  --batch_size 32 \
  --max_ram_gb 40 \
  --ram_pause_resume \
  --ram_resume_available_gb 3 \
  --num_workers 2 \
  --no_pred_viz \
  --plot_loss_every 0 \
  --no_metrics_csv \
  --allow_local_output \
  --resume_save_every 2 \
  --resume /data1/mklresnetchecks/trainmute/exp_20260310_103307_60151caa/fold_0/checkpoint_resume.pt
```

### What changed

- **`--resume .../checkpoint_resume.pt`**: Continue from the saved epoch/state in that checkpoint (same config as the 2026-03-09 run).

---

## 2026-03-11 – Resume with indefinite RAM pause (fold_1)

- **Date**: 2026-03-11  
- **Description**: Resume training from fold 1 checkpoint with **indefinite RAM pause**: when RAM exceeds 40 GB and `--ram_pause_resume` is set, training pauses (no epochs/batches running) and polls RAM every 5 minutes until at least 3 GB is free, then resumes.

### Command

```bash
python train.py \
  --data_root /data1/gprmax_models/InputDataMute \
  --output_dir /data1/mklresnetchecks/trainmute \
  --image_size 128 128 \
  --folder_from 1 \
  --folder_to 10 \
  --epochs 300 \
  --batch_size 32 \
  --max_ram_gb 40 \
  --ram_pause_resume \
  --ram_resume_available_gb 3 \
  --ram_poll_interval_sec 300 \
  --num_workers 2 \
  --no_pred_viz \
  --plot_loss_every 0 \
  --no_metrics_csv \
  --allow_local_output \
  --resume_save_every 2 \
  --resume /data1/mklresnetchecks/trainmute/exp_20260310_103307_60151caa/fold_1/checkpoint_resume.pt
```

### What changed

- **`--ram_poll_interval_sec 300`**: Poll RAM every 5 minutes while paused (indefinite wait until available ≥ 3 GB).
- **`--resume .../fold_1/...`**: Resume from fold 1 checkpoint.

---

## Latest – Resume (no RAM pause–resume)

- **Description**: Resume from fold_0 checkpoint **without** `--ram_pause_resume`. If RAM exceeds 40 GB, run will save and exit (original stop-and-save behavior).

### Command

```bash
python train.py \
  --data_root /data1/gprmax_models/InputDataMute \
  --output_dir /data1/mklresnetchecks/trainmute \
  --image_size 128 128 \
  --folder_from 1 \
  --folder_to 10 \
  --epochs 300 \
  --batch_size 32 \
  --max_ram_gb 40 \
  --num_workers 2 \
  --no_pred_viz \
  --plot_loss_every 0 \
  --no_metrics_csv \
  --allow_local_output \
  --resume_save_every 2 \
  --resume /data1/mklresnetchecks/trainmute/exp_20260310_103307_60151caa/fold_0/checkpoint_resume.pt
```

### What changed

- **No `--ram_pause_resume` / `--ram_resume_available_gb`**: Over-RAM triggers save and exit instead of pause-and-resume.

