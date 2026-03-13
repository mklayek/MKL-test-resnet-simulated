# ResNet GPR Target Extraction — Archive v2

This directory contains the **pre–small-input / pre–background** version of the ResNet50 split-DL GPR target extraction codebase, preserved before implementing:

- Smaller default input size (128×128 instead of 256×256)
- Background-only simulated data (`background/*.out`) with all-zero labels for air-cavity separation
- `--quick_run` lightweight training mode
- Optional contrast enhancement and `--max_train_samples` / `--max_val_samples`

## Contents

- `train.py`, `dataset.py`, `config.py`, `engine.py`, `loss.py`, `model.py`, `viz.py`, `inference.py`, `evaluate.py` — snapshot of the main pipeline as of archiving.

## Relationship to main codebase

The main `resnet/` codebase has been updated with the above changes. This archive is the unmodified version (256×256, clutter-only pairs, no quick run) for reference and reproducibility.
