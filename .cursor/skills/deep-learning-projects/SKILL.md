---
name: deep-learning-projects
description: Help write PyTorch-based deep learning code and keep a consistent project structure with scripts/ for code and docs/ for documentation (Readme.md, Manual.md, Installation.md, commands.txt). Use when creating or modifying deep learning models, training loops, or experiments in this repository.
---

# Deep Learning Projects

## Purpose

This skill guides the agent when:

- The user is working on **deep learning code** (models, training loops, evaluation, utilities).
- The project should follow a **standard layout** with:
  - `scripts/` for Python code and entrypoints.
  - `docs/` for documentation:
    - `Readme.md`
    - `Manual.md`
    - `Installation.md`
    - `commands.txt`

Assume **Python + PyTorch** unless the user explicitly requests something else.

## Project Structure Conventions

Always reason about the **project root** as the directory that contains `scripts/` and `docs/`.

Required layout:

- `scripts/`
  - Training scripts (e.g. `train_classifier.py`, `train_segmentation.py`).
  - Evaluation/inference scripts (e.g. `eval_classifier.py`, `predict.py`).
  - Shared utilities (e.g. `data_utils.py`, `models.py`, `config.py`).
- `docs/`
  - `Readme.md`: High-level overview and quickstart.
  - `Manual.md`: Detailed usage and options.
  - `Installation.md`: Environment setup and dependency installation.
  - `commands.txt`: Common CLI commands to run training/evaluation.

When the user asks to add new deep learning functionality:

1. **Create or update** files under `scripts/`.
2. **Update documentation** under `docs/` to match the new behavior.
3. **Add or update** relevant commands in `docs/commands.txt`.

If `scripts/` or `docs/` do not exist yet, suggest creating them and provide the initial contents.

## Coding Conventions (PyTorch)

When writing or modifying deep learning code, follow these rules by default:

- **Entry scripts** in `scripts/`:
  - Use a `main()` function and the standard Python entrypoint:
    - `if __name__ == "__main__": main()`
  - Use `argparse` (or similar) for CLI arguments instead of hardcoding paths or hyperparameters.
  - Separate configuration (hyperparameters, paths) from core model logic when it improves clarity.

- **Models**:
  - Use `torch.nn.Module` subclasses and define `forward()` clearly.
  - Prefer composition (small modules) over very large monolithic models when reasonable.
  - Keep model definitions in a shared module such as `scripts/models.py` if reused.

- **Data loading**:
  - Use `torch.utils.data.Dataset` and `DataLoader` when appropriate.
  - Isolate dataset-specific logic in separate modules, e.g. `scripts/data_utils.py`.

- **Training loops**:
  - Keep the training loop readable and structured (setup, train step, val step, logging, checkpointing).
  - Make important hyperparameters configurable via CLI arguments.
  - Handle device placement (`cpu`/`cuda`) cleanly and consistently.

- **Evaluation/inference**:
  - Provide separate evaluation or inference scripts if the workflow benefits from it.
  - Avoid duplicating model definitions; import and reuse from shared modules.

## Documentation Rules

Whenever deep learning code is added or changed in `scripts/`, keep `docs/` in sync:

- **`Readme.md`**:
  - Briefly describe the project and its main deep learning tasks (e.g. image classification, segmentation).
  - Include a minimal example command that points to `docs/commands.txt` for more details.

- **`Manual.md`**:
  - Explain important scripts in `scripts/` and their CLI arguments.
  - Document expected data formats, directory structures, and typical workflows.

- **`Installation.md`**:
  - Describe environment setup (e.g. Python version, PyTorch installation, CUDA notes).
  - List core dependencies but avoid copying long automatically generated requirements.

- **`commands.txt`**:
  - Maintain a list of commonly used or recommended CLI commands.
  - For each significant training/evaluation script, include at least one example command.
  - When adding a new script or workflow, also add a corresponding example command.

Keep documentation **concise but practical**: focus on what a user needs to run and extend the code.

## When Generating New Deep Learning Code

When the user asks for deep learning code or modifications:

1. **Identify the intent**:
   - New model or architecture?
   - New training script or training procedure?
   - New evaluation/inference logic?
   - Changes to data loading or preprocessing?

2. **Choose the correct location** under `scripts/`:
   - Training and evaluation entrypoints as separate scripts when useful.
   - Shared utilities in reusable modules.

3. **Design the CLI**:
   - Use `argparse` to expose important hyperparameters and paths.
   - Use clear, descriptive argument names.

4. **Integrate with existing code**:
   - Reuse existing utilities and models where possible.
   - Follow existing naming patterns and import styles in `scripts/`.

5. **Update documentation** under `docs/`:
   - Summarize new capabilities in `Readme.md` or `Manual.md`.
   - Add or adjust example commands in `commands.txt`.

6. **Explain assumptions** in your response:
   - If you assume a specific data layout or environment, state it briefly.
   - Point out any places where the user should adjust paths or hyperparameters.

## Example Workflow

When the user says:

> “Add a training script for a CNN classifier on CIFAR-10 and show me how to run it.”

Do the following:

1. **Plan the changes**:
   - Decide on a new script name under `scripts/` (e.g. `train_cifar10.py`).
   - Decide which utilities should be shared vs. local to the script.

2. **Generate code**:
   - Create or update the script in `scripts/` with:
     - `main()` + `if __name__ == "__main__": main()`
     - `argparse` for data path, batch size, learning rate, epochs, etc.
     - A simple but correct PyTorch model and training loop.

3. **Update docs**:
   - In `docs/Manual.md`, describe `train_cifar10.py` and its arguments.
   - In `docs/commands.txt`, add a ready-to-run example such as:
     - `python scripts/train_cifar10.py --data ./data/cifar10 --batch-size 128 --epochs 50`

4. **Respond to the user**:
   - Explain what files were changed or created.
   - Show key code snippets as needed.
   - Show the example command(s) you added to `docs/commands.txt`.

## Scope and Flexibility

- Prefer **PyTorch** by default. If the user explicitly asks for TensorFlow, JAX, or another framework, adapt to that request but keep the same `scripts/` and `docs/` structure.
- If the project already has a different but reasonable layout, adapt to it while still using these conventions where possible.
- Avoid overcomplicating examples; favor clear, readable, and idiomatic deep learning code that can be easily extended.

