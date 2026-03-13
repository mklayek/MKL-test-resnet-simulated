# ResNet GPR Target Extraction — Archive v1

This directory contains the **pre-split** version of the ResNet50-VAE GPR target extraction codebase, preserved with `_v1` suffix in filenames.

## Contents

- `dataset_v1.py` — GPR B-scan dataset, pair discovery, K-fold and train/val split by folder
- `loss_v1.py` — GPRVAELoss (Dice + beta*KLD)
- `model_v1.py` — GPRResNetVAE (single-head ResNet50 encoder + VAE bottleneck + UNet decoder)
- `train_v1.py` — Training script (imports from dataset_v1, loss_v1, model_v1)
- `evaluate_v1.py` — Evaluation script (imports from dataset_v1, model_v1)

## Usage

From the **parent** `resnet/` directory (so that `resnet_archive_v1` is on the path), you can run the archived trainer/evaluator by invoking the modules, e.g.:

```bash
cd /path/to/resnet
python -m resnet_archive_v1.train_v1 --data_root /nas/mklgpr/SIMULATEDGPRDATA/InputData --output_dir /nas/mklgpr/target_extract/checkpoints_v1
python -m resnet_archive_v1.evaluate_v1 --checkpoint /path/to/checkpoint_best.pt --data_root /nas/mklgpr/...
```

Or from inside this directory:

```bash
cd resnet_archive_v1
python train_v1.py --data_root /nas/mklgpr/SIMULATEDGPRDATA/InputData --output_dir /nas/mklgpr/target_extract/checkpoints_v1
```

## Relationship to main codebase

The main `resnet/` codebase (dataset.py, model.py, loss.py, train.py, evaluate.py) has been extended with split deep learning (target vs background), GPU selection, K-fold default 2/5, resume checkpoints, config, and related features. This archive is the unmodified pre-split version for reference and reproducibility.
