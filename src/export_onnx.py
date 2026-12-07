#!/usr/bin/env python3
"""
Export the trained Detecto gate-detection checkpoint to ONNX.

Project: SAUVC AUV Gate Detection
Architecture: Detecto (Faster R-CNN ResNet-50 FPN) — NOT YOLO
Trained weight: gate-detection-outputs/trained_model.pth
Export target: models/onnx/gate_detection.onnx

Usage (in Google Colab or local Python env):
    python src/export_onnx.py --checkpoint gate-detection-outputs/trained_model.pth --imgsz 800 --output models/onnx/gate_detection.onnx
"""

import argparse
import json
import os
import sys
from pathlib import Path


def check_imports():
    missing = []
    for mod, name in [
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("detecto", "detecto"),
        ("onnx", "onnx"),
        ("onnxruntime", "onnxruntime"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(name)
    return missing


def main():
    parser = argparse.ArgumentParser(description="Export Detecto gate-detection to ONNX")
    parser.add_argument("--checkpoint", default="gate-detection-outputs/trained_model.pth", help="Path to trained .pth")
    parser.add_argument("--imgsz", type=int, default=800, help="Input image size (Detecto uses 800)")
    parser.add_argument("--opset", type=int, default=11, help="ONNX opset version")
    parser.add_argument("--output", default="models/onnx/gate_detection.onnx", help="Output ONNX path")
    args = parser.parse_args()

    print("=" * 60)
    print("Detecto Gate Detection -> ONNX Export (SAUVC AUV)")
    print("=" * 60)

    missing = check_imports()
    if missing:
        print(f"\n[ERROR] Missing: {', '.join(missing)}")
        print("Install: pip install torch torchvision detecto onnx onnxruntime")
        sys.exit(1)
    print("[OK] All packages importable.")

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        print(f"\n[ERROR] Checkpoint not found: {ckpt}")
        print("Place trained_model.pth at gate-detection-outputs/trained_model.pth")
        sys.exit(1)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Checkpoint: {ckpt} ({ckpt.stat().st_size / 1e6:.1f} MB)")
    print(f"[INFO] Output:     {out}")
    print(f"[INFO] Image size: {args.imgsz}")

    # Load Detecto model
    from detecto import core
    import torch

    model = core.Model.load(str(ckpt), ["gate"])
    torch_model = model.get_internal_model()
    torch_model.eval()

    dummy = torch.randn(1, 3, args.imgsz, args.imgsz)

    print("\n[EXPORT] Running torch.onnx.export() ...")
    try:
        torch.onnx.export(
            torch_model,
            dummy,
            str(out),
            opset_version=args.opset,
            input_names=["images"],
            output_names=["output"],
            dynamic_axes=None,
        )
        print(f"[OK] ONNX saved: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    except Exception as e:
        print(f"[ERROR] Export failed: {e}")
        print("Note: Faster R-CNN eval returns list-of-dicts; torchvision export support may be needed.")
        sys.exit(1)

    # Verify
    print("\n[VERIFY] Validating ONNX ...")
    import onnx
    import onnxruntime as ort

    info = {"file_exists": out.exists()}

    try:
        onnx_model = onnx.load(str(out))
        onnx.checker.check_model(onnx_model)
        info["checker_valid"] = True
        print("  onnx.checker: PASSED")
    except Exception as e:
        info["checker_valid"] = False
        info["checker_error"] = str(e)
        print(f"  onnx.checker: FAILED - {e}")

    try:
        session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        info["ort_loaded"] = True
        info["inputs"] = [{"name": i.name, "shape": list(i.shape), "type": i.type} for i in session.get_inputs()]
        info["outputs"] = [{"name": o.name, "shape": list(o.shape), "type": o.type} for o in session.get_outputs()]
        for t in info["inputs"]:
            print(f"  Input:  {t['name']} shape={t['shape']} type={t['type']}")
        for t in info["outputs"]:
            print(f"  Output: {t['name']} shape={t['shape']} type={t['type']}")
    except Exception as e:
        info["ort_loaded"] = False
        info["ort_error"] = str(e)
        print(f"  ONNX Runtime: FAILED - {e}")
        session = None

    # Save verification report
    report_dir = Path("reports")
    report_dir.mkdir(exist_ok=True)
    with open(report_dir / "onnx_verification.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"\n[OK] Verification report: reports/onnx_verification.json")

    # Sample inference (if test image exists)
    if session is not None:
        test_imgs = list(Path("gate-detection-master/gate-detection-master/images").glob("*.png"))[:1]
        if test_imgs:
            from torchvision import transforms
            from detecto import utils
            import numpy as np

            tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(args.imgsz),
                transforms.ToTensor(),
                utils.normalize_transform(),
            ])
            img = utils.read_image(str(test_imgs[0]))
            x = tf(img).numpy()[None, ...].astype("float32")
            outs = session.run(None, {session.get_inputs()[0].name: x})
            print(f"\n[SAMPLE] Test image: {test_imgs[0].name} -> {len(outs)} output arrays")
            for o in outs:
                print(f"         shape={o.shape}")

    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)
    print(f"1. Original checkpoint : {ckpt}")
    print(f"2. Model architecture  : Detecto Faster R-CNN ResNet-50 FPN")
    print(f"3. Original format     : .pth (PyTorch state dict)")
    print(f"4. ONNX output         : {out}")
    print(f"5. ONNX file size      : {out.stat().st_size / 1e6:.1f} MB")
    print(f"6. ONNX checker        : {'PASSED' if info.get('checker_valid') else 'FAILED'}")
    print(f"7. ONNX Runtime load   : {'PASSED' if info.get('ort_loaded') else 'FAILED'}")
    if info.get("inputs"):
        for t in info["inputs"]:
            print(f"8. Input tensor        : {t['name']} shape={t['shape']} type={t['type']}")
    if info.get("outputs"):
        for t in info["outputs"]:
            print(f"9. Output tensor       : {t['name']} shape={t['shape']} type={t['type']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
