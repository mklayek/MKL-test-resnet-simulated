# Data layout and training modes

## Folder structure (your setup)

- **`/data_root/background/`** — Direct arrivals only (no target, no clutter). Used as background-only samples.
- **`/data_root/clutter_XXXraw/raw/`** — Raw B-scans = target + clutter + noise (real GPR data).
- **`/data_root/clutter_XXXraw/labeled/`** — **Direct wave + target**: labeled = direct wave + hyperbola (air cavity).
- **`/data_root/clutter_XXXraw/clutter/`** — **Direct wave + clutter**: no cavity hyperbola.

Objective: from real GPR data (clutter + target + noise), extract **hyperbola (target)** and **background (clutter)**.

---

## Preprocessing: background removal (optional)

**Background removal** (GPR convention) is **not** the same as the `background/` folder. It is a per–B-scan step: subtract the mean (or median) trace from each trace so that horizontally invariant signals (direct wave, antenna ringing) are suppressed and localized reflections (e.g. hyperbolas) are enhanced. Enable with **`--apply_background_removal`** and choose **`--background_removal_method mean`** or **`median`**. Applied consistently to raw, label, and clutter (and to the direct-wave reference when used).

---

## Training mode: hyperbola + clutter (default)

With **`use_hyperbola_only_label=True`** (default):

1. **Triplets** are used: for each raw file, a matching **label** and **clutter** file are looked up. Clutter filenames tried: `<base_id>.out`, `clutter_<base_id>.out`, `label_<base_id>.out` under `clutter_XXXraw/clutter/`.
2. **Target** = **label − direct wave**: a direct-wave reference is computed as the mean of `data_root/background/*.out` (same preprocessing as label). Then target = (label − direct_ref).clip(0, 1), so the target branch learns **hyperbola only**.
3. **Background branch** is trained to match **clutter** when present (L1 loss). When no clutter file exists, it learns the residual `raw - target_out`.
4. **Background-only** samples from `background/`: label = zeros, background target = raw (direct wave).

So after training:

- **Target output** = hyperbola (cavity).
- **Background output** = clutter (or direct wave on background-only samples).

To use the full label (e.g. direct wave + hyperbola) as target and residual for background, pass **`--no_hyperbola_only_label`**.

---

## Training mode: full label (legacy)

With **`--no_hyperbola_only_label`**:

- **Target** = full label (e.g. direct wave + hyperbola).
- **Background** = residual `raw - target_out`.
- No clutter folder is used; pairs (raw, label) only.

---

## Summary

| Mode                    | Target branch learns | Background branch learns      |
|-------------------------|----------------------|-------------------------------|
| Default (hyperbola+clutter) | Hyperbola only (from labeled/) | Clutter (from clutter/) when present, else residual |
| `--no_hyperbola_only_label` | Full label            | Residual (raw - target)       |
