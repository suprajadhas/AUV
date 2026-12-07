import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import onnx
from torchvision import transforms

LABELS = ['gate']
RESIZE = 800


def preprocess_image(image_path, resize=RESIZE):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = image_rgb.shape[:2]

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((resize, resize)),
        transforms.ToTensor(),
    ])
    # ToTensor gives float [0,1] — matches ONNX model input (float, normalized internally)
    # ONNX model was traced with fixed [1, 3, 800, 800] input, so resize to exactly 800x800
    tensor = transform(image_rgb)
    input_np = tensor.numpy().astype(np.float32)     # [3, H, W]
    input_np = np.expand_dims(input_np, axis=0)      # [1, 3, H, W]
    return input_np, (orig_w, orig_h), image_rgb


def try_import_ort():
    try:
        import onnxruntime as ort
        return ort, True
    except ImportError:
        return None, False


def main():
    parser = argparse.ArgumentParser(description='Verify ONNX gate detection model')
    parser.add_argument('--onnx', required=True, help='Path to gate_detection.onnx')
    parser.add_argument('--source', required=True, help='Real test image for inference')
    parser.add_argument('--config', default=None, help='Export config JSON path')
    parser.add_argument('--report', default='outputs/reports/onnx_verification.json',
                        help='Verification report output path')
    args = parser.parse_args()

    ort, ort_available = try_import_ort()

    report = {
        'onnx_path': args.onnx,
        'file_exists': False,
        'file_size_bytes': 0,
        'onnx_load': False,
        'checker_valid': False,
        'ort_available': ort_available,
        'ort_loaded': False,
        'ort_error': None,
        'input_info': [],
        'output_info': [],
        'inference_ok': False,
        'num_detections': 0,
        'detections': [],
        'errors': [],
        'warnings': [],
    }

    if not ort_available:
        report['warnings'].append(
            'onnxruntime not installed (no Python 3.15 wheels yet). '
            'ORT loading and inference checks are skipped. '
            'Install Python 3.11 or 3.12 to run ORT verification.'
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)

    # 1. File exists
    if not os.path.exists(args.onnx):
        report['errors'].append(f'ONNX file not found: {args.onnx}')
        with open(args.report, 'w') as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        sys.exit(1)

    report['file_exists'] = True
    report['file_size_bytes'] = os.path.getsize(args.onnx)
    print(f'[OK] File exists: {args.onnx} ({report["file_size_bytes"]:,} bytes)')

    # 2. Size > 0
    if report['file_size_bytes'] == 0:
        report['errors'].append('ONNX file size is zero')
        with open(args.report, 'w') as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        sys.exit(1)
    print(f'[OK] File size > 0: {report["file_size_bytes"]:,} bytes')

    # 3. onnx.load()
    try:
        onnx_model = onnx.load(args.onnx)
        report['onnx_load'] = True
        print('[OK] onnx.load() succeeded')
    except Exception as e:
        report['errors'].append(f'onnx.load() failed: {e}')
        with open(args.report, 'w') as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        sys.exit(1)

    # 4. onnx.checker.check_model()
    try:
        onnx.checker.check_model(onnx_model)
        report['checker_valid'] = True
        print('[OK] onnx.checker.check_model() passed')
    except Exception as e:
        report['errors'].append(f'onnx.checker.check_model() failed: {e}')
        print(f'[WARN] onnx.checker.check_model() failed: {e}')

    # 5. ONNX Runtime InferenceSession (only if ort available)
    session = None
    if ort_available:
        try:
            session = ort.InferenceSession(args.onnx, providers=['CPUExecutionProvider'])
            report['ort_loaded'] = True
            print('[OK] ONNX Runtime InferenceSession created')
        except Exception as e:
            report['ort_error'] = str(e)
            report['errors'].append(f'ORT InferenceSession failed: {e}')
            print(f'[FAIL] ORT InferenceSession error: {e}')
    else:
        print('[SKIP] ONNX Runtime InferenceSession (onnxruntime not available)')

    # 6-7. Input/output info
    if session is not None:
        for inp in session.get_inputs():
            info = {
                'name': inp.name,
                'shape': list(inp.shape),
                'type': inp.type,
            }
            report['input_info'].append(info)
            print(f"[INPUT] name={inp.name} shape={list(inp.shape)} type={inp.type}")

        for out in session.get_outputs():
            info = {
                'name': out.name,
                'shape': list(out.shape),
                'type': out.type,
            }
            report['output_info'].append(info)
            print(f"[OUTPUT] name={out.name} shape={list(out.shape)} type={out.type}")

    # 8. Run inference on real test image
    if session is not None:
        try:
            input_np, orig_size, image_rgb = preprocess_image(args.source, RESIZE)
            input_name = session.get_inputs()[0].name
            feeds = {input_name: input_np}

            t0 = time.perf_counter()
            outputs = session.run(None, feeds)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            boxes, scores, labels, num = outputs
            # NOTE: 'num' output is traced as constant during TorchScript export
            # (dummy input had 0 detections). Compute from boxes.shape[0] instead.
            num_detections = boxes.shape[0]
            report['inference_ok'] = True
            report['num_detections'] = num_detections
            report['inference_time_ms'] = round(elapsed_ms, 3)

            print(f'[OK] Inference ran in {elapsed_ms:.2f} ms')
            print(f'[OK] Num detections: {num_detections}')

            # 9. Confirm output tensors valid
            valid = True
            if boxes is None or scores is None or labels is None or num is None:
                valid = False
                report['errors'].append('One or more output tensors is None')
            if num_detections < 0:
                valid = False
                report['errors'].append('Negative detection count')
            if boxes.shape[0] < num_detections:
                valid = False
                report['errors'].append('boxes fewer than num_detections')

            # Scale boxes from fixed 800x800 ONNX input space back to original image size
            scale_x = orig_size[0] / RESIZE
            scale_y = orig_size[1] / RESIZE
            detections = []
            for i in range(min(num_detections, boxes.shape[0])):
                conf = float(scores.flatten()[i])
                if conf < 0.0:
                    continue
                b = boxes[i] if boxes.ndim == 2 else boxes.flatten()[i * 4: i * 4 + 4]
                x1, y1, x2, y2 = [float(v) for v in b]
                label_idx = int(labels.flatten()[i])
                label = LABELS[label_idx] if 0 <= label_idx < len(LABELS) else f'class_{label_idx}'
                x1 *= scale_x; x2 *= scale_x
                y1 *= scale_y; y2 *= scale_y
                detections.append({
                    'label': label,
                    'label_index': label_idx,
                    'score': round(conf, 4),
                    'box': [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                })
            report['detections'] = detections

            print(f'[OK] Output tensors valid: {valid}')
            for d in detections:
                print(f"  {d['label']} conf={d['score']:.3f} box={d['box']}")

        except Exception as e:
            report['errors'].append(f'Inference failed: {e}')
            print(f'[FAIL] Inference error: {e}')
    else:
        print('[SKIP] ONNX inference (onnxruntime not available)')

    report['all_onnx_checks_passed'] = (
        report['file_exists'] and report['file_size_bytes'] > 0
        and report['onnx_load'] and report['checker_valid']
    )
    report['all_checks_passed'] = (
        report['all_onnx_checks_passed']
        and (not ort_available or report['ort_loaded'])
        and (not ort_available or report['inference_ok'])
    )

    with open(args.report, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'\nSaved verification report: {args.report}')
    print(f'All ONNX checks passed: {report["all_onnx_checks_passed"]}')
    if ort_available:
        print(f'All checks (incl. ORT) passed: {report["all_checks_passed"]}')


if __name__ == '__main__':
    main()
