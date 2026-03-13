# Deep Learning Project Manual

## Overview

This manual describes how to use the deep learning scripts in the `scripts/` directory.

## Scripts

- Training scripts: `scripts/train_*.py`
- Evaluation scripts: `scripts/eval_*.py` or `scripts/predict.py`
- Shared utilities: `scripts/models.py`, `scripts/data_utils.py`, `scripts/config.py` (names may vary)

Each entry script should:

- Define a `main()` function.
- Use `argparse` (or similar) for configuration.
- Be runnable via `python scripts/<script_name>.py [ARGS]`.

See `commands.txt` for concrete example commands.

