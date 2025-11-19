# GAN (MNIST DCGAN) - Run instructions

This repository contains `model.py`, an example DCGAN training script for the MNIST dataset.

Prerequisites
- Python 3.10 or 3.11 is recommended (TensorFlow prebuilt wheels are commonly available for these versions).

Recommended setup (PowerShell)

1) Install Python 3.11 from python.org (if not already installed).

2) Create and activate a virtual environment (from the repo root):

```powershell
C:/path/to/python3.11.exe -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

3) Install dependencies:

```powershell
pip install -r requirements.txt
```

4) Run the training script:

```powershell
python model.py
```

Notes
- If `tensorflow` fails to import, check your Python version and install a supported Python release (3.10/3.11).
- On Windows, GPU-enabled TensorFlow requires extra setup (CUDA/cuDNN). For a first run, CPU-only is simpler.
# GAN--GENERATIVE-ADVERSARIAL-NETWORK
