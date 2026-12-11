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
│       ├── gate_detection.onnx       # Exported ONNX model
│       └── gate_detection_export_config.json
├── src/
│   ├── run_inference.py              # PyTorch inference
│   ├── run_inference_onnx.py         # ONNX Runtime inference (live camera)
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

---

## ONNX Runtime Inference (Live Camera)

### Overview

The `run_inference_onnx.py` script runs the exported ONNX model using ONNX Runtime with support for:
- **Live camera feed** (webcam index, e.g., `--source 0`)
- **Video files** (e.g., `--source video.mp4`)
- **Single images** (e.g., `--source image.jpg`)
- **Hardware acceleration** via CUDA/TensorRT execution providers (auto-detected)

### Installation

```powershell
# Python 3.11 or 3.12 required for onnxruntime
pip install -r requirements.txt
```

### Single Image Inference

```powershell
python src\run_inference_onnx.py --model models\onnx\gate_detection.onnx --source images\0001.png --confidence 0.5 --output outputs\predictions\0001_onnx.jpg
```

### Live Camera Inference

```powershell
# Use default webcam (index 0)
python src\run_inference_onnx.py --model models\onnx\gate_detection.onnx --source 0 --confidence 0.5

# Use specific camera index
python src\run_inference_onnx.py --model models\onnx\gate_detection.onnx --source 1 --confidence 0.5
```

**Controls:**
- Press `q` to quit
- FPS and inference time displayed on frame

### Video File Inference

```powershell
python src\run_inference_onnx.py --model models\onnx\gate_detection.onnx --source video.mp4 --confidence 0.5 --output outputs\predictions\video_output.mp4
```

### Output Saving

- **Image**: `--output path/to/output.jpg`
- **Video**: `--output path/to/output.mp4`

### Execution Providers

The script auto-detects available ONNX Runtime execution providers in priority order:
1. `CUDAExecutionProvider` (NVIDIA GPU)
2. `TensorrtExecutionProvider` (NVIDIA TensorRT)
3. `CPUExecutionProvider` (fallback)

To specify providers manually:
```powershell
python src\run_inference_onnx.py --model models\onnx\gate_detection.onnx --source 0 --providers CUDAExecutionProvider CPUExecutionProvider
```

### Hardware Deployment Notes

| Platform | Recommended ONNX Runtime Build |
|----------|--------------------------------|
| NVIDIA Jetson (Orin/Xavier) | `onnxruntime-gpu` with CUDA/TensorRT EP |
| x86_64 Linux with NVIDIA GPU | `onnxruntime-gpu` with CUDA EP |
| x86_64 Linux (CPU only) | `onnxruntime` with CPU EP |
| Windows with NVIDIA GPU | `onnxruntime-gpu` with CUDA EP |
| Windows (CPU only) | `onnxruntime` with CPU EP |

**Important:** The correct ONNX Runtime package depends on your onboard computer's OS, architecture, and hardware. Install the appropriate variant for your deployment target.

### Preprocessing Pipeline

The ONNX model expects the following preprocessing (matching the export configuration):

1. **Resize** to exactly 800×800 (fixed input shape from TorchScript trace)
2. **Color conversion** BGR → RGB
3. **Normalize** to float32 [0, 1] range
4. **Transpose** HWC → CHW, add batch dimension → `[1, 3, 800, 800]`

Postprocessing:
- Model outputs boxes in 800×800 coordinate space
- Boxes scaled back to original resolution using separate x/y factors
- Confidence threshold filtering applied
- `num` output is constant (traced) - use `boxes.shape[0]`

### Troubleshooting

| Issue | Solution |
|-------|----------|
| `onnxruntime` not found | Install Python 3.11/3.12 and `pip install onnxruntime` |
| Camera not opening | Check camera index with `python -c "import cv2; print([i for i in range(5) if cv2.VideoCapture(i).isOpened()])"` |
| Slow inference on CPU | Use GPU execution provider if available (`onnxruntime-gpu`) |
| `cv2.imshow` error (headless) | Script auto-detects and runs in headless mode; use `--output` to save results |
| Model file not found | Verify `--model` path; default is `models/onnx/gate_detection.onnx` |

---

## Difference Between Inference Scripts

| Script | Model Format | Use Case |
|--------|--------------|----------|
| `run_inference.py` | PyTorch `.pth` (Detecto checkpoint) | Development, training verification, highest accuracy |
| `run_inference_onnx.py` | ONNX `.onnx` | Deployment, live camera, hardware acceleration, edge devices |
| `export_onnx.py` | Converts `.pth` → `.onnx` | One-time export after training |

The ONNX model is exported with TorchScript tracer (fixed 800×800 input). PyTorch uses dynamic resize (min side 800). This causes minor box differences (IoU ~0.89) due to aspect ratio handling.


