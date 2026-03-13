# Label = hyperbola + direct wave (clutter removed)

Your **target/label** is: **hyperbola + direct wave** (clutter removed). The model should predict that full target, not just the direct wave.

# Why the model was only predicting the direct wave

## What the training is doing

From your **loss** (`loss.py`):

- **Target branch** is trained to match **`label`**: `dice = soft_dice_loss(target_out, label)`.
- **Background branch** is trained to match **residual**: `residual = raw - target_out`, `background_loss = L1(background_out, residual)`.

So whatever is **bright in the label** is what the model learns as **"target"**. Whatever is **dim in the label** ends up in the residual and is learned as **"background"**.

## Root cause: dynamic range

Your label is correct (hyperbola + direct wave). The **direct wave is much brighter** than the hyperbola. With min-max scaling to [0,1], the direct wave dominates and the hyperbola stays faint. The Dice loss is then dominated by the direct wave, so the model learns to predict only that and ignores the hyperbola.

## What was done (two fixes)

### 1. Label percentile scaling (dataset)

Labels are scaled to [0,1] using **percentiles** (e.g. 2nd and 98th) instead of min-max. That clips the strongest direct-wave peaks and gives the hyperbola more range.

- **Default:** `label_percentile_scale=(2, 98)` (on by default).
- To turn off: `--no_label_percentile_scale`.

### 2. Weighted Dice (loss)

The Dice loss is **spatially weighted** so the **lower part** of the B-scan (hyperbola region) counts more.

- **Default:** `hyperbola_region_weight=2.0`, `hyperbola_region_fraction=0.6` (bottom 60% of rows get weight 2).
- To turn off: `--hyperbola_region_weight 1.0`.
- Tune: e.g. `--hyperbola_region_weight 2.5 --hyperbola_region_fraction 0.7`.

### 3. Retrain

**Retrain from scratch** with these defaults so the model learns both direct wave and hyperbola. No need to change your label files.

---

## Script to inspect one raw and one label

Run from the project root (adjust paths to your data):

```bash
python inspect_label_vs_raw.py --data_root /data1/mkl --folder 6 --output_dir inspect_labels
```

This will save a figure and print min/max/mean for raw and label.
