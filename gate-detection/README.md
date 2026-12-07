![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)

# Underwater Object (Gate) Detection using Pytorch

## Overview

This repository created to train a model (Pre-trained Faster R-CNN ResNet-50 FPN Model)and detect an underwater object using pytorch API with the help of [Detecto](https://github.com/alankbi/detecto/).

See works with other frameworks: [tensorflow](https://github.com/enesdemirag/gate-detection/tree/tensorflow), [openCV](https://github.com/enesdemirag/gate-detection/tree/openCV). 

Our team works on an Autonomous Underwater Vehicle to prepare for [Singapore AUV Challange](https://sauvc.org/) and the [RoboSub'20](https://robonation.org/programs/robosub/).

Check out our [website](http://auv.itu.edu.tr/) and [repo](https://gitlab.com/itu-auv).

> Tested on Ubuntu 18.04

## Getting Ready

#### 1. Install [Detecto](https://detecto.readthedocs.io/en/latest/usage/quickstart.html#installation)

```
pip3 install detecto
```

#### 2. Get your images for dataset.

#### 3. Use [labelimg](https://github.com/tzutalin/labelImg) to label images.

```
pip3 install labelImg
```

#### 4. Run below codes to convert xml files.

```
from detecto.utils import xml_to_csv
xml_to_csv('path_to_xml_folder/', 'labels.csv')
```

## Training

#### Local

- Train on your PC, run [this](training.py) script.

#### Server

- Train on a powerful machine, run [colab notebook](training.ipynb) on Google Colab.

## Testing

- Test using openCV, run [this](testing.py) script.

---

## Local Setup (Windows + VS Code)

### 1. Create and activate virtual environment

```powershell
# From the project root (gate-detection/)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

> Note: `onnxruntime` requires Python 3.11 or 3.12 (no wheels for Python 3.13+ yet).  
> If your `python` resolves to 3.13+, install Python 3.12 separately to run  
> `verify_onnx.py` and `compare_models.py` with full ORT checks.

### 3. Verify the trained checkpoint

The official trained checkpoint is already present:

```
models/checkpoints/trained_model.pth  (165 MB, Detecto/Faster R-CNN ResNet-50 FPN, class: gate)
```

Source: original repository training output (Detecto `model.save('trained_model.pth')`).

### 4. Run gate detection (PyTorch)

```powershell
python src\run_inference.py --weights models\checkpoints\trained_model.pth --source images\<your_image.jpg> --confidence 0.5 --output outputs\predictions
```

### 5. Export to ONNX

```powershell
python src\export_onnx.py --checkpoint models\checkpoints\trained_model.pth --imgsz 800 --opset 13 --output models\onnx\gate_detection.onnx
```

### 6. Verify the ONNX model

```powershell
python src\verify_onnx.py --onnx models\onnx\gate_detection.onnx --source images\<your_image.jpg> --report outputs\reports\onnx_verification.json
```

### 7. Compare PyTorch vs ONNX

```powershell
python src\compare_models.py --weights models\checkpoints\trained_model.pth --onnx models\onnx\gate_detection.onnx --source images\<your_image.jpg> --confidence 0.5 --report outputs\reports\comparison_report.json
```

---

## Project Structure

```
gate-detection/
├── models/
│   ├── checkpoints/
│   │   └── trained_model.pth        # Trained Detecto checkpoint (165 MB)
│   └── onnx/
│       └── gate_detection.onnx       # Exported ONNX model
├── src/
│   ├── run_inference.py              # PyTorch inference
│   ├── export_onnx.py                # ONNX export
│   ├── verify_onnx.py                # ONNX verification
│   └── compare_models.py             # PyTorch vs ONNX comparison
├── outputs/
│   ├── predictions/                  # Inference output images
│   └── reports/                      # Verification & comparison JSON reports
├── images/                           # Input images
├── detecto/                          # Detecto submodule
├── training.py                       # Original training script
├── testing.py                        # Original video testing script
├── train-labels.csv                  # Training annotations
├── test-labels.csv                   # Test annotations
├── requirements.txt                  # Pinned dependencies
└── README.md
```

## Architecture

- Framework: Detecto (wraps torchvision Faster R-CNN ResNet-50 FPN)
- Classes: `gate` (1 class)
- Input preprocessing: Resize(min side 800) → ToTensor → ImageNet normalize
- Checkpoint: Detecto `core.Model.load('trained_model.pth', ['gate'])`

