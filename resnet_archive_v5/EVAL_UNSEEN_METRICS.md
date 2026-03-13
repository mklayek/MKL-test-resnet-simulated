# How Evaluation Metrics Are Estimated (Unseen Data)

This document describes how **Mean Dice** and **Mean SSIM** are computed when you run `evaluate_unseen.py` on unseen clutter folders (e.g. `clutter_0006raw`, `clutter_0007raw`).

---

## 1. Evaluation setup

- **Script:** `evaluate_unseen.py`
- **Inputs:** A trained checkpoint (e.g. `checkpoint_best_fold_0.pt`), a data root, and a range of **unseen** clutter folders via `--folder_from` and `--folder_to` (e.g. 6 and 7).
- **Outputs:** Per-sample Dice and SSIM over all evaluated samples, then **mean Dice** and **mean SSIM** across the test set. A short report is written to `eval_report.txt`.

Example run (from your terminal):

```bash
python evaluate_unseen.py \
  --checkpoint /data1/mklresnetchecks/bestmodels/checkpoint_best_fold_0.pt \
  --data_root /data1/mkl \
  --output_dir /data1/mklresnetchecks/eval_unseen \
  --folder_from 6 --folder_to 7 \
  --batch_size 32 --max_ram_gb 55 --num_workers 2 \
  --allow_local_output --save_compare 10
```

Result: **Mean Dice: 0.7153**, **Mean SSIM: 0.8140** over **n = 4800** samples from `clutter_0006raw` and `clutter_0007raw`.

---

## 2. Data and model

- **Unseen folders:** The script discovers all `clutter_*raw` directories under `data_root` and keeps only those whose numeric index lies in `[folder_from, folder_to]` (e.g. 6 and 7 → `clutter_0006raw`, `clutter_0007raw`).
- **Pairs:** For each such folder, it finds (raw .out, label .out) pairs using the same logic as training (`discover_pairs`). Only samples from these unseen folders are used.
- **Preprocessing:** The same pipeline as in training is applied (resize to `image_size`, optional log/robust/tvg/contrast via `--log`, `--robust`, `--tvg`, `--contrast_enhance`) so that inputs match what the model was trained on.
- **Model:** The checkpoint is loaded into `GPRResNetSplit`. Only the **target** output (first output) is used; that is the predicted target map in `[0, 1]`, compared to the ground-truth label.

So for each sample we have:

- **Prediction:** `pred` = model’s target branch output (sigmoid, shape `(1, H, W)`).
- **Target:** `label` = preprocessed ground-truth label (same shape, values in `[0, 1]`).

---

## 3. How Dice is estimated

**Dice** measures overlap between the predicted and ground-truth maps. It is computed in the **continuous** (soft) sense: values are in `[0, 1]`, and we use element-wise products and sums over the whole spatial grid.

- **Per-sample formula (soft Dice):**

  For one sample, flatten prediction and label to vectors \(p\) and \(t\) (length \(N = C \times H \times W\)). Then:

  \[
  \text{Dice} = \frac{2 \sum_i p_i t_i + \varepsilon}{\sum_i p_i + \sum_i t_i + \varepsilon}
  \]

  with \(\varepsilon = 10^{-6}\) for numerical stability.

- **In code:**  
  `pred` and `label` have shape `(N_batch, 1, H, W)`. They are reshaped to `(N_batch, H*W)`. For each sample \(b\):
  - \(\text{inter}_b = \sum_i p_{b,i} t_{b,i}\)
  - \(\text{union}_b = \sum_i p_{b,i} + \sum_i t_{b,i}\)
  - \(\text{Dice}_b = (2 \cdot \text{inter}_b + \varepsilon) / (\text{union}_b + \varepsilon)\)

  So we get **one Dice value per sample** (implemented as `dice_score_batch` returning a tensor of length batch size).

- **Reported metric:**  
  Over all batches, we collect Dice for every sample. **Mean Dice** is the arithmetic mean of these per-sample Dice values over the entire unseen test set (e.g. 4800 samples → one mean).

- **Range:** Dice is in \([0, 1]\). Higher means better overlap (1 = perfect match).

---

## 4. How SSIM is estimated

**SSIM** (Structural Similarity Index) measures perceived similarity between two images (here: predicted map vs. label). It combines local luminance, contrast, and structure using a sliding window.

- **Implementation:**  
  We use **scikit-image**’s `structural_similarity` (if available) on the 2D arrays:
  - **pred** and **label** for that sample: shape `(H, W)`, values in `[0, 1]`.
  - **data_range = 1.0** (min–max of the data).
  - **win_size = 7** (or smaller if \(\min(H,W) - 1 < 7\) to avoid errors).

  So we get **one SSIM value per sample** (function `ssim_simple`).

- **Fallback:** If `skimage` is not installed, a simple correlation-based surrogate is used: normalize both arrays to zero mean, compute correlation, then map to \([0,1]\) via \((\text{corr}+1)/2\).

- **Reported metric:**  
  Over all samples we collect SSIM. **Mean SSIM** is the arithmetic mean of these per-sample SSIM values over the entire unseen test set.

- **Range:** SSIM is typically in \([0, 1]\) (or slightly negative in theory). Higher means more similar structure; 1 = identical.

---

## 5. Summary of reported numbers

| Quantity        | How it is estimated                                                                 |
|----------------|--------------------------------------------------------------------------------------|
| **Mean Dice**  | For each sample: soft Dice between predicted target map and label; then mean over all samples. |
| **Mean SSIM**  | For each sample: SSIM(pred 2D, label 2D) with `data_range=1.0`, `win_size=7`; then mean over all samples. |
| **n**          | Total number of (raw, label) pairs evaluated (e.g. 4800).                          |

So in your run:

- **Unseen data (n=4800)  Mean Dice: 0.7153  Mean SSIM: 0.8140** means: over 4800 samples from the unseen folders, the average per-sample Dice was 0.7153 and the average per-sample SSIM was 0.8140.

---

## 6. Optional: comparison images

With `--save_compare 10`, the script saves up to 10 side-by-side figures (raw | predicted | label) with the **per-sample** Dice and SSIM in the title. Those are the same per-sample values that go into the means above.
