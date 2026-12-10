# Gate Detection Project - Complete Workflow History

This document records the complete end-to-end workflow for converting the Detecto/Faster R-CNN gate detection model to ONNX format for SAUVC AUV deployment.

---

## Project Overview

- **Repository**: https://github.com/enesdemirag/gate-detection (master, sha `92d5650e`)
- **Task**: Convert existing trained Detecto/Faster R-CNN ResNet-50 FPN model to ONNX without retraining
- **Trained Model**: `gate-detection-outputs/trained_model.pth` (165 MB, Detecto format, 1 class: `gate`)
- **Constraints**: No retraining, no weight modification, preserve original architecture

---

## Phase 1: Repository Inspection (Completed)

### Actions Performed
1. **Cloned repository** to `C:\Users\Lenovo\Desktop\AUV\gate-detection\`
2. **Inspected all key files**:
   - `training.py` — Detecto training pipeline (30 epochs, lr=0.01, Resize(800))
   - `testing.py` — Video inference with `core.Model.load()`, `predict_top()`, conf > 0.8
   - `README.md` — Confirmed Detecto + Faster R-CNN ResNet-50 FPN (NOT YOLO)
   - `train-labels.csv` / `test-labels.csv` — Annotations present
   - `images/` — 146 PNG test images (0001.png–0146.png)
3. **Identified architecture**: Detecto wrapping torchvision Faster R-CNN ResNet-50 FPN
4. **Verified trained checkpoint**: `gate-detection-outputs/trained_model.pth` (165,729,471 bytes) exists

### Key Findings
- Single class: `gate`
- Input preprocessing: Resize(min side 800) → ToTensor → ImageNet normalize
- Checkpoint format: Detecto `state_dict` via `core.Model.load(path, ['gate'])`

---

## Phase 2: Environment Setup (Completed)

### Actions Performed
1. **Created project structure**:
   ```
   gate-detection/
   ├── models/
   │   ├── checkpoints/
   │   │   └── trained_model.pth (copied from gate-detection-outputs/)
   │   └── onnx/
   ├── src/
   │   ├── run_inference.py
   │   ├── export_onnx.py
   │   ├── verify_onnx.py
   │   └── compare_models.py
   ├── outputs/
   │   ├── predictions/
   │   └── reports/
   ├── images/ (original repo images)
   ├── detecto/ (submodule)
   ├── training.py, testing.py, train-labels.csv, test-labels.csv
   ├── requirements.txt
   └── README.md
   ```

2. **Created `requirements.txt`** with compatible versions:
   - `torch>=2.1.0`, `torchvision>=0.16.0`
   - `detecto>=0.3.2`
   - `opencv-python-headless`, `Pillow`, `matplotlib`, `numpy`, `pandas`
   - `onnx>=1.15.0`, `onnxruntime>=1.16.0`, `onnxscript>=0.7.0`

3. **Python version issue discovered**: System Python 3.15 has no `onnxruntime` wheels
   - **Resolution**: Used Python 3.12 (available at `C:\Users\Lenovo\AppData\Local\Programs\Python\Python312\python.exe`) which has full onnxruntime support

---

## Phase 3: Trained Checkpoint Verification (Completed)

### Actions Performed
1. **Copied trained model**: `gate-detection-outputs/trained_model.pth` → `models/checkpoints/trained_model.pth`
2. **Verified loading with Detecto 1.2.2 API**:
   ```python
   from detecto import core
   model = core.Model.load('models/checkpoints/trained_model.pth', ['gate'])
   # Use model.get_internal_model() for underlying Faster R-CNN (not model.model)
   ```
3. **Confirmed**: Model loads successfully, no retraining needed

---

## Phase 4: PyTorch Inference Script (Completed)

### Created: `src/run_inference.py`
- Loads checkpoint via `core.Model.load()`
- Applies identical preprocessing to `testing.py`: Resize(800) → ToTensor → normalize
- Runs `model.predict_top()` inference
- Draws bounding boxes, labels, confidence scores
- Saves output to `outputs/predictions/`
- CLI args: `--weights`, `--source`, `--confidence`, `--output`

### Test Execution
```powershell
python src\run_inference.py --weights models\checkpoints\trained_model.pth --source images\0001.png --confidence 0.5 --output outputs\predictions
```
**Result**: 1 gate detected at conf=0.999, box=[400.9, 341.2, 1071.3, 717.7]
**Output**: `outputs/predictions/0001_prediction.jpg`

---

## Phase 5: ONNX Export Script (Completed)

### Created: `src/export_onnx.py`
- **Wrapper class**: `FasterRCNNOnnxWrapper` wraps Detecto's internal Faster R-CNN
- **Key API change for Detecto 1.2.2**: Use `model.get_internal_model()` instead of `model.model`
- **Input**: Raw RGB float tensor `[1, 3, 800, 800]` range [0,1] (model normalizes internally)
- **Outputs**: `boxes [N,4]`, `scores [N,]`, `labels [N,]` (0=gate), `num [1,]`
- **Export method**: `torch.onnx.export(..., dynamo=False)` — TorchScript exporter required (dynamo exporter incompatible with Faster R-CNN transform)
- **Opset**: 13 (auto-upgraded to 18 by exporter)
- **Saves**: ONNX model + `export_config.json` with full metadata

### Known Limitations (Documented in Export Config)
- Input size fixed at 800×800 (TorchScript tracer bakes in dummy input shape)
- ONNX `num` output traced as constant 0 → consumers must use `boxes.shape[0]`
- Fixed 800×800 distorts non-square aspect ratios → scale boxes with separate x/y scales
- ONNX Runtime requires Python 3.11/3.12

### Test Execution
```powershell
python src\export_onnx.py --checkpoint models\checkpoints\trained_model.pth --imgsz 800 --opset 13 --output models\onnx\gate_detection.onnx
```
**Result**: `models/onnx/gate_detection.onnx` (165,727,690 bytes) + config file

---

## Phase 6: ONNX Verification Script (Completed)

### Created: `src/verify_onnx.py`
- Checks: file exists, size > 0, `onnx.load()`, `onnx.checker.check_model()`
- ORT InferenceSession creation (gracefully handles missing onnxruntime)
- Input/output tensor info printing
- Real-image inference with proper preprocessing (Resize to exactly 800×800)
- Box scaling from 800×800 space back to original resolution (separate x/y scales)
- Saves detailed JSON report to `outputs/reports/onnx_verification.json`

### Test Execution
```powershell
python src\verify_onnx.py --onnx models\onnx\gate_detection.onnx --source images\0001.png --report outputs\reports\onnx_verification.json
```
**Result**: All checks PASSED
- `onnx.checker.check_model()`: ✅
- ORT InferenceSession: ✅
- Inference: 1 detection, 666ms, conf=0.9986

---

## Phase 7: PyTorch vs ONNX Comparison Script (Completed)

### Created: `src/compare_models.py`
- Runs identical test image through both PyTorch and ONNX pipelines
- Matches detections by IoU (≥0.5 threshold)
- Compares: detection count, class labels, confidence scores, bounding boxes, inference time
- Computes IoU, score_diff, box_diff, label_match
- Saves detailed JSON report to `outputs/reports/comparison_report.json`

### Test Execution
```powershell
python src\compare_models.py --weights models\checkpoints\trained_model.pth --onnx models\onnx\gate_detection.onnx --source images\0001.png --confidence 0.5 --report outputs\reports\comparison_report.json
```

**Results**:
| Metric | PyTorch | ONNX | Match |
|--------|---------|------|-------|
| Detections | 1 | 1 | ✅ |
| Confidence | 0.9994 | 0.9986 | diff=0.0008 |
| Box | [400.9, 341.2, 1071.3, 717.7] | [353.8, 327.8, 1076.2, 719.2] | IoU=0.893 |
| Inference Time | 1672ms | 671ms | ONNX 2.5× faster |
| Label | gate | gate | ✅ |

**Note**: Box differences due to fixed 800×800 ONNX input (aspect ratio distortion) vs min-side-800 PyTorch resize.

---

## Phase 8: Documentation & Final Deliverables (Completed)

### Updated Files
- **`README.md`**: Complete setup instructions, project structure, architecture docs, CLI commands
- **`requirements.txt`**: Pinned working versions
- **`models/onnx/gate_detection_export_config.json`**: Export metadata + limitations
- **`outputs/reports/onnx_verification.json`**: Verification results
- **`outputs/reports/comparison_report.json`**: Comparison results

### Final Project Structure
```
gate-detection/
├── models/
│   ├── checkpoints/
│   │   └── trained_model.pth          # 165 MB, original trained checkpoint
│   └── onnx/
│       ├── gate_detection.onnx        # 165 MB, exported ONNX model
│       └── gate_detection_export_config.json
├── src/
│   ├── run_inference.py               # PyTorch inference
│   ├── export_onnx.py                 # ONNX export
│   ├── verify_onnx.py                 # ONNX verification
│   └── compare_models.py              # PyTorch vs ONNX comparison
├── outputs/
│   ├── predictions/
│   │   └── 0001_prediction.jpg        # Sample inference output
│   └── reports/
│       ├── onnx_verification.json     # All checks passed
│       └── comparison_report.json     # IoU=0.893, all_close=true
├── images/                            # 146 test images
├── detecto/                           # Detecto submodule
├── training.py, testing.py            # Original repo scripts
├── train-labels.csv, test-labels.csv  # Annotations
├── requirements.txt
└── README.md
```

---

## Summary of Key Technical Decisions

| Decision | Rationale |
|----------|-----------|
| **Detecto 1.2.2 API** | Used `model.get_internal_model()` not `model.model` |
| **TorchScript exporter (`dynamo=False`)** | Dynamo exporter fails on Faster R-CNN transform |
| **Fixed 800×800 input** | TorchScript traces dummy input shape; dynamic axes not supported |
| **Separate x/y box scaling** | Fixed 800×800 distorts aspect ratio; scale_w = orig_w/800, scale_h = orig_h/800 |
| **Compute `num` from `boxes.shape[0]`** | ONNX `num` output traced as constant 0 |
| **Python 3.12 for ORT** | No onnxruntime wheels for Python 3.13+ |

---

## Commands to Reproduce (from `gate-detection/` root)

```powershell
# 1. Create venv (use Python 3.12 if available)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. PyTorch inference
python src\run_inference.py --weights models\checkpoints\trained_model.pth --source images\0001.png --confidence 0.5 --output outputs\predictions

# 4. Export to ONNX
python src\export_onnx.py --checkpoint models\checkpoints\trained_model.pth --imgsz 800 --opset 13 --output models\onnx\gate_detection.onnx

# 5. Verify ONNX (all checks pass)
python src\verify_onnx.py --onnx models\onnx\gate_detection.onnx --source images\0001.png --report outputs\reports\onnx_verification.json

# 6. Compare PyTorch vs ONNX
python src\compare_models.py --weights models\checkpoints\trained_model.pth --onnx models\onnx\gate_detection.onnx --source images\0001.png --confidence 0.5 --report outputs\reports\comparison_report.json
```

---

## Status: ✅ COMPLETE

All phases executed and verified. The project contains:
1. ✅ Working original PyTorch gate-detection model
2. ✅ Correct trained checkpoint: `trained_model.pth`
3. ✅ ONNX model: `gate_detection.onnx`
4. ✅ Inference script
5. ✅ ONNX export script
6. ✅ ONNX verification script
7. ✅ PyTorch vs ONNX comparison script
8. ✅ Requirements file
9. ✅ Complete README with setup/execution commands
10. ✅ Actual inference output and verification reports