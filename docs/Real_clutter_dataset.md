# Real-background clutter and muted-target dataset generation

This document describes how to generate training datasets where **clutter** comes from **real GPR background** (v00 format) and **target** data has the **top muted (blank) region cropped** before compositing. The pipeline keeps the same layout expected by `train.py` and `dataset.py` (D = T + C + N).

## Overview

- **Clutter from real data**: Use `create_real_clutter.py` to read v00 files from a real survey directory, extract 128×128 (or configurable) patches, and save them as gprMax-compatible HDF5 `.out` files under `clutter_0001raw/clutter/`.
- **v00 reader**: If **`v00readerV2.py`** is in the project root (same directory as `create_real_clutter.py`), it is used automatically via `GPR2DLoader`. Otherwise set **`CURSOR_GPR_PATH`** or pass `--v00_reader_path` to the directory containing `v00readerV2.py`.
- **Output base**: Each run writes to **`/nas/DATA1/GPRsimulated_aircavity/test/<run_id>/`** by default. `<run_id>` is either `--run_id` or a timestamp like `real_clutter_YYYYMMDD_HHMMSS`.
- **Target muted crop**: When building full triplets (raw = T + C + N), the target component T can have its top rows zeroed via `scripts.muted_crop.apply_target_muted_crop` or `build_triplets_real_clutter.py --n_mute`.

## 1. v00 reader

With **`v00readerV2.py`** in the project root, the script uses `GPR2DLoader` automatically (no path needed). Otherwise:

- **Environment**: `export CURSOR_GPR_PATH=/path/to/dir/containing/v00readerV2.py`
- **CLI**: `create_real_clutter.py --v00_reader_path /path/to/dir ...`

The wrapper in `scripts/v00_reader.py` uses `GPR2DLoader.load_data(base_path, line_name, data_type="v00")` and returns a 2D float32 array `(time_steps, num_traces)`.

## 2. Creating clutter from real background

Run from the project root (directory containing `create_real_clutter.py` and `v00readerV2.py`):

```bash
cd /home/layek/resnet

# Activate your env (e.g. gpr_resnet) so h5py, numpy are available
# conda activate gpr_resnet

# Real v00 data dir (e.g. GRED_HD folder; use Linux path if on server)
REAL_DIR="/nas/DATA1/GPRDATA/25_gprdata/03.GPR 현장자료/도로부/250514EMpro/Survey_2025.05.14_001/Data/GRED_HD"

python create_real_clutter.py \
  --real_data_dir "$REAL_DIR" \
  --output_base /nas/DATA1/GPRsimulated_aircavity/test \
  --patch_ht 128 --patch_wd 128 \
  --max_files 10 \
  --max_patches_per_file 50 \
  --mute_rows 20
```

Optional: if v00readerV2 is not in the project root, set the reader path first:

```bash
export CURSOR_GPR_PATH=/path/to/dir/containing/v00readerV2.py
# or: python create_real_clutter.py --v00_reader_path /path/to/dir ...
```

- **`--real_data_dir`**: Directory containing `.v00` files (e.g. GRED_HD survey folder).
- **`--output_base`**: Base directory; output is `output_base/<run_id>/clutter_0001raw/clutter/*.out`.
- **`--patch_ht`, `--patch_wd`**: Patch size (default 128×128 to match training).
- **`--run_id`**: Subfolder name; default is `real_clutter_YYYYMMDD_HHMMSS`.
- **`--max_files`**: Limit number of v00 files processed.
- **`--max_patches_per_file`**: Limit patches per file (random sampling).
- **`--mute_rows`**: Skip this many top rows when extracting patches (direct-wave zone).

After running, use the generated clutter with training by pointing `--data_root` to the run folder that contains `clutter_0001raw` (e.g. if you also have `raw/` and `labeled/` from another source).

## 3. Target muted crop utility

In code that builds composite B-scans (D = T + C + N), zero the top muted rows of the target before adding:

```python
from scripts.muted_crop import apply_target_muted_crop, crop_target_muted_region

# In-place: T[:n_mute, :] = 0
apply_target_muted_crop(T, n_mute=20)

# Or with fraction and copy
T_muted = crop_target_muted_region(T, mute_fraction=0.2, copy=True)
```

## 4. Building full triplets (raw + labeled + clutter)

To build a full dataset under the same folder structure (raw = T_muted + C, label = T_muted, clutter = C):

```bash
python build_triplets_real_clutter.py \
  --target_dir /path/to/synthetic_target_out \
  --clutter_dir /nas/DATA1/GPRsimulated_aircavity/test/run_xxx/clutter_0001raw/clutter \
  --output_root /nas/DATA1/GPRsimulated_aircavity/test/run_xxx \
  --n_mute 20
```

- **`--target_dir`**: Directory of target `.out` files (synthetic hyperbola or direct+hyperbola).
- **`--clutter_dir`**: Directory of clutter `.out` files (e.g. output of `create_real_clutter.py`).
- **`--output_root`**: Root under which `clutter_0001raw/raw/`, `labeled/`, `clutter/` are created.
- **`--n_mute`**: Number of top rows to zero in target (muted region).
- **`--mute_fraction`**: Alternatively, fraction of height to zero (e.g. 0.2).
- **`--add_noise`**: Add small Gaussian noise to raw (optional N in D = T + C + N).

Then train with:

```bash
python train.py --data_root /nas/DATA1/GPRsimulated_aircavity/test/run_xxx ...
```

## 5. Summary

| Step | Script / module | Purpose |
|------|-----------------|--------|
| v00 → clutter patches | `create_real_clutter.py` | Real background → `clutter_XXXraw/clutter/*.out` |
| Muted target | `scripts/muted_crop.py` | Zero top rows of T when building D = T + C + N |
| Full triplets | `build_triplets_real_clutter.py` | Combine target + clutter → raw/, labeled/, clutter/ |

Patch size is 128×128 by default to match training `image_size`. Real data is 600 MHz; the same patch dimensions are used as for existing synthetic 600 MHz clutter.

---

## Commands to run (copy-paste)

**1. Create real clutter from v00 (run from project root; v00readerV2.py in same dir):**

```bash
cd /home/layek/resnet
conda activate gpr_resnet

python create_real_clutter.py \
  --real_data_dir "/nas/DATA1/GPRDATA/25_gprdata/03.GPR 현장자료/도로부/250514EMpro/Survey_2025.05.14_001/Data/GRED_HD" \
  --output_base /nas/DATA1/GPRsimulated_aircavity/test \
  --patch_ht 128 --patch_wd 128 \
  --max_files 5 \
  --max_patches_per_file 20 \
  --mute_rows 20
```

Output: `/nas/DATA1/GPRsimulated_aircavity/test/real_clutter_YYYYMMDD_HHMMSS/clutter_0001raw/clutter/*.out`

**2. (Optional) Build full triplets (target + real clutter, muted T):**

```bash
python build_triplets_real_clutter.py \
  --target_dir /path/to/synthetic_target_out \
  --clutter_dir /nas/DATA1/GPRsimulated_aircavity/test/real_clutter_YYYYMMDD_HHMMSS/clutter_0001raw/clutter \
  --output_root /nas/DATA1/GPRsimulated_aircavity/test/real_clutter_YYYYMMDD_HHMMSS \
  --n_mute 20
```

**3. Train using the new data root:**

```bash
python train.py --data_root /nas/DATA1/GPRsimulated_aircavity/test/real_clutter_YYYYMMDD_HHMMSS --image_size 128 128 ...
```

**Note:** If `import v00readerV2` fails (e.g. tkinter on headless), set `export CURSOR_GPR_PATH=/path/to/dir` with a directory that contains a minimal v00 reader, or run on a machine with a display.
