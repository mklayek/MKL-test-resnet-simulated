# ResNet GPR Target Extraction — Archive v3

This directory contains the **pre–skip-viz-plot-csv / pre–Ctrl+C-handler** version of the ResNet50 split-DL GPR target extraction codebase, preserved before implementing:

- `--no_pred_viz` to skip prediction visualizations (including epoch 1)
- `--plot_loss_every N` (0 = skip) to reduce or skip loss-curve plot writes
- `--no_metrics_csv` to skip appending to metrics_epoch.csv
- Graceful Ctrl+C (SIGINT) handling: stop at end of current epoch and optionally save resume checkpoint

## Contents

- `train.py`, `dataset.py`, `config.py`, `engine.py`, `loss.py`, `model.py`, `viz.py`, `inference.py`, `evaluate.py` — snapshot of the main pipeline as of archiving.

## Relationship to main codebase

The main `resnet/` codebase has been updated with the above changes. This archive is the unmodified version for reference and reproducibility.
