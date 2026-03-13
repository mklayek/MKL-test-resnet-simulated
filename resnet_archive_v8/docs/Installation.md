# Installation

## Prerequisites

- Python 3.9+ (recommended)
- A working C++ toolchain (for some deep learning dependencies)
- (Optional) CUDA-capable GPU and NVIDIA drivers, if you plan to use GPU acceleration

## Create Environment

```bash
python -m venv .venv
source .venv/bin/activate
```

## Install PyTorch

Follow the official PyTorch installation instructions for your platform and CUDA version:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Adjust the CUDA/CPU index URL as needed.

## Install Additional Dependencies

If this project provides a `requirements.txt` or similar file, install with:

```bash
pip install -r requirements.txt
```

