# GPR ResNet Split-DL

This repository implements a **ResNet50-based split deep learning model** for GPR B-scan target extraction:

- Encoder: ResNet50 backbone (1‑channel input, no classification head).
- Two branches:
  - **Target branch** (VAE bottleneck + UNet-style decoder) → cavity/hyperbola target map.
  - **Background branch** (deterministic bottleneck + UNet-style decoder) → background/residual map.
- Outputs: separate **target** and **background** predictions, plus utilities for training, inference, and evaluation on unseen folders.

Project layout:

- Root Python scripts:
  - `train.py` — main training entrypoint (K-fold, resume, NAS vs `/data1` layouts).
  - `inference.py` — inference-only, saving `target/` and `background/` (and optional `compare/` PNGs).
  - `evaluate_unseen.py` — computes **Mean Dice** and **Mean SSIM** on unseen clutter folders.
  - `run_best_on_folder6.py` — qualitative split visualization on a single clutter folder (e.g. folder 6 or 7).
  - `create_real_clutter.py` — create clutter `.out` files from real GPR v00 background (see [Real_clutter_dataset.md](Real_clutter_dataset.md)).
  - `build_triplets_real_clutter.py` — build full triplets (raw = T + C, label = T_muted, clutter = C) with muted target.
- Documentation under `docs/`:
  - `Readme.md` (this file) — high-level overview.
  - `Manual.md` — script-level usage and CLI options.
  - `Installation.md` — environment setup and dependencies.
  - `commands.txt` — quick command cheatsheet.
- Additional top-level docs:
  - `commands.md` and `COMMANDS.txt` — detailed command reference, including `/nas` vs `/data1` workflows.
  - `updated_workflow.md` — end-to-end description of the current split-DL pipeline.
  - `EVAL_UNSEEN_METRICS.md` — details on Dice/SSIM computation for `evaluate_unseen.py`.
  - `Real_clutter_dataset.md` — real-background clutter and muted-target dataset generation (v00 reader path, patch size, build triplets).

For how to run the main workflows:

- See `docs/Manual.md` for script descriptions and arguments.
- See `docs/commands.txt` and `commands.md` / `COMMANDS.txt` for concrete example commands.

