# AUV - Autonomous Underwater Vehicle Gate Detection

Underwater object (gate) detection using PyTorch + Detecto (Faster R-CNN ResNet-50 FPN) for AUV navigation (SAUVC / RoboSub).

## Repository structure

```
AUV/
├── gate-detection/                 # Core gate-detection project
│   ├── images/                     # Dataset images (PNG)
│   ├── train-labels.csv            # Training annotations
│   ├── test-labels.csv             # Test annotations
│   ├── training.py                 # Original training script
│   ├── testing.py                  # Original video testing script
│   ├── requirements.txt            # Pinned Python dependencies
│   ├── README.md                   # gate-detection usage guide
│   ├── .gitignore                  # Git ignore rules
│   ├── models/                     # Trained models
│   │   ├── checkpoints/
│   │   │   └── trained_model.pth   # Detecto checkpoint (PyTorch .pth)
│   │   └── onnx/
│   │       ├── gate_detection.onnx # Exported ONNX model
│   │       └── gate_detection_export_config.json
│   ├── src/                        # Export / verify / compare / inference scripts
│   │   ├── export_onnx.py
│   │   ├── verify_onnx.py
│   │   ├── compare_models.py
│   │   └── run_inference.py
│   └── outputs/                    # Inference outputs + metrics
├── src/export_onnx.py              # Root-level ONNX export script
├── gate-detection-outputs/         # Run outputs (predictions, metrics)
├── gate-detection-sauvc-outputs/   # SAUVC outputs (onnx_verification.json)
├── generate_notebook.py            # Colab notebook generator
├── gate-detection-colab.ipynb      # Generated Colab notebook
├── gate_detection_colab.ipynb
├── gate_detection_onnx_export.ipynb
├── environment.yml                 # Conda environment
└── *.ps1                           # PowerShell build / validate scripts
```

## Quick start

```powershell
# From gate-detection/
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\run_inference.py --weights models\checkpoints\trained_model.pth --source images\0001.png --confidence 0.5 --output outputs\predictions
```

## Notes

- `detecto` is installed via pip (`pip install detecto`), not vendored in the repo.
- ONNX export/verification requires Python 3.11 or 3.12 (no onnxruntime wheels for 3.13+).
- `git` must be installed to initialize and push this repository to GitHub.
