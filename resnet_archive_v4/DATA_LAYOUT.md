# Data layout and training modes

## Folder structure (your setup)

- **`/data_root/background/`** — Only direct wave (top lines). Used as background-only samples (no target).
- **`/data_root/clutter_XXXraw/raw/`** — Raw B-scans = direct wave + hyperbola + clutter.
- **`/data_root/clutter_XXXraw/clutter/`** — Clutter data = direct wave + clutter (no cavity hyperbola).
- **`/data_root/clutter_XXXraw/labeled/`** — Label = direct wave + hyperbola (clutter removed).

Direct wave is common to all; the model can learn to separate **hyperbola** (cavity) and **clutter (background)**.

---

## Training mode: hyperbola-only target (default)

With **`--use_hyperbola_only_label`** (default):

1. For each (raw, label) pair, a matching **clutter** file is looked up in `clutter_XXXraw/clutter/` (same base id as the raw/label). Names tried: `<base_id>.out`, `clutter_<base_id>.out`, `label_<base_id>.out`.
2. Target is set to **hyperbola only**: `target = (label - clutter).clip(0, 1)` after same preprocessing, so the network is trained to predict the cavity hyperbola only.
3. **Target branch** → learns **hyperbola**.
4. **Background branch** → learns **clutter (direct wave + clutter)** via residual `raw - target`.

So after training you get:

- **Target output** = hyperbola (cavity).
- **Background output** = clutter (direct wave + clutter).

To disable this and use the full label (direct wave + hyperbola) as target, pass **`--no_hyperbola_only_label`**.

---

## Training mode: full label (legacy)

With **`--no_hyperbola_only_label`**:

- **Target** = full label (direct wave + hyperbola).
- **Background** = residual (clutter).
- Same as before; no clutter folder is used.

---

## Summary

| Mode                    | Target branch learns | Background branch learns |
|-------------------------|----------------------|---------------------------|
| Default (hyperbola-only) | Hyperbola only       | Direct wave + clutter     |
| `--no_hyperbola_only_label` | Direct wave + hyperbola | Clutter (residual)    |
