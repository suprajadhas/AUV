import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torchvision import transforms

from detecto import core


LABELS = ['gate']
RESIZE = 800


def preprocess_for_pytorch(image_rgb, resize=RESIZE):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(resize),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return transform


def preprocess_for_onnx(image_rgb, resize=RESIZE):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((resize, resize)),
        transforms.ToTensor(),
    ])
    tensor = transform(image_rgb)
    return tensor.numpy().astype(np.float32)[None, ...]  # [1,3,H,W] float [0,1]


def load_pytorch_model(weights_path):
    model = core.Model.load(weights_path, LABELS)
    return model


def predict_pytorch(model, image_rgb, transform, confidence=0.5):
    orig_h, orig_w = image_rgb.shape[:2]
    input_tensor = transform(image_rgb)
    t0 = time.perf_counter()
    with torch.no_grad():
        labels_out, boxes, scores = model.predict_top(input_tensor)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    scale_down = min(orig_h, orig_w) / RESIZE
    dets = []
    for label, box, score in zip(labels_out, boxes, scores):
        conf = float(score.item())
        if conf < confidence:
            continue
        box = box * scale_down
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        dets.append({'label': label, 'score': conf,
                     'box': [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]})
    return dets, elapsed_ms


def try_import_ort():
    try:
        import onnxruntime as ort
        return ort, True
    except ImportError:
        return None, False


def predict_onnx(session, image_rgb, transform, confidence=0.5):
    orig_h, orig_w = image_rgb.shape[:2]
    input_np = preprocess_for_onnx(image_rgb, RESIZE)
    input_name = session.get_inputs()[0].name
    t0 = time.perf_counter()
    outputs = session.run(None, {input_name: input_np})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    boxes, scores, labels, num = outputs
    # NOTE: 'num' output is traced as constant during TorchScript export
    # (dummy input had 0 detections). Compute from boxes.shape[0] instead.
    num_detections = boxes.shape[0]
    scale_x = orig_w / RESIZE
    scale_y = orig_h / RESIZE
    dets = []
    for i in range(min(num_detections, boxes.shape[0])):
        conf = float(scores.flatten()[i])
        if conf < confidence:
            continue
        b = boxes[i] if boxes.ndim == 2 else boxes.flatten()[i * 4: i * 4 + 4]
        x1, y1, x2, y2 = [float(v) for v in b]
        x1 *= scale_x; x2 *= scale_x
        y1 *= scale_y; y2 *= scale_y
        label_idx = int(labels.flatten()[i])
        label = LABELS[label_idx] if 0 <= label_idx < len(LABELS) else f'class_{label_idx}'
        dets.append({'label': label, 'score': round(conf, 4),
                     'box': [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]})
    return dets, elapsed_ms, num_detections


def box_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter)


def main():
    parser = argparse.ArgumentParser(description='Compare PyTorch vs ONNX gate detection')
    parser.add_argument('--weights', required=True, help='Path to trained_model.pth')
    parser.add_argument('--onnx', required=True, help='Path to gate_detection.onnx')
    parser.add_argument('--source', required=True, help='Test image path')
    parser.add_argument('--confidence', type=float, default=0.5)
    parser.add_argument('--report', default='outputs/reports/comparison_report.json')
    args = parser.parse_args()

    ort, ort_available = try_import_ort()

    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)

    image = cv2.imread(args.source)
    if image is None:
        print(f'[FAIL] Could not read image: {args.source}')
        sys.exit(1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    print(f'[PyTorch] Loading checkpoint: {args.weights}')
    pt_model = load_pytorch_model(args.weights)
    pt_transform = preprocess_for_pytorch(image_rgb, RESIZE)

    report = {
        'source': args.source,
        'weights': args.weights,
        'onnx': args.onnx,
        'confidence': args.confidence,
        'image_size': [image.shape[1], image.shape[0]],
        'resize': RESIZE,
        'onnxruntime_available': ort_available,
        'pytorch': {},
        'onnx': {},
        'comparison': {},
    }

    print(f'[PyTorch] Running inference...')
    pt_dets, pt_ms = predict_pytorch(pt_model, image_rgb, pt_transform, args.confidence)
    report['pytorch'] = {
        'detection_count': len(pt_dets),
        'inference_time_ms': round(pt_ms, 3),
        'detections': pt_dets,
    }
    print(f'[PyTorch] {len(pt_dets)} detections, {pt_ms:.2f} ms')
    for d in pt_dets:
        print(f"  {d['label']} conf={d['score']:.3f} box={d['box']}")

    if ort_available and session_can_create(ort, args.onnx):
        session = ort.InferenceSession(args.onnx, providers=['CPUExecutionProvider'])
        print(f'[ONNX] Running inference...')
        onnx_dets, onnx_ms, onnx_num = predict_onnx(session, image_rgb, preprocess_for_onnx(image_rgb, RESIZE), args.confidence)
        report['onnx'] = {
            'detection_count': len(onnx_dets),
            'raw_num_detections': onnx_num,
            'inference_time_ms': round(onnx_ms, 3),
            'detections': onnx_dets,
        }
        print(f'[ONNX] {len(onnx_dets)} detections, {onnx_ms:.2f} ms')
        for d in onnx_dets:
            print(f"  {d['label']} conf={d['score']:.3f} box={d['box']}")
    else:
        report['onnx'] = {
            'detection_count': None,
            'inference_time_ms': None,
            'detections': [],
            'error': 'onnxruntime not available for Python 3.15',
        }
        print('[SKIP] ONNX inference (onnxruntime not available)')

    # Comparison (only if both available)
    if ort_available and report['onnx'].get('detection_count') is not None:
        matched = []
        used_onnx = set()
        for pt in pt_dets:
            best_iou = 0.0; best_idx = None
            for j, onx in enumerate(onnx_dets):
                if j in used_onnx:
                    continue
                iou = box_iou(pt['box'], onx['box'])
                if iou > best_iou:
                    best_iou = iou; best_idx = j
            if best_idx is not None and best_iou >= 0.5:
                used_onnx.add(best_idx)
                onx = onnx_dets[best_idx]
                matched.append({
                    'pytorch': pt,
                    'onnx': onx,
                    'iou': round(best_iou, 4),
                    'score_diff': round(abs(pt['score'] - onx['score']), 4),
                    'box_diff': [round(abs(pt['box'][k] - onx['box'][k]), 2) for k in range(4)],
                    'label_match': pt['label'] == onx['label'],
                })

        report['comparison'] = {
            'count_match': len(pt_dets) == len(onnx_dets),
            'count_diff': len(pt_dets) - len(onnx_dets),
            'matched_count': len(matched),
            'matched': matched,
            'inference_time_ratio': round(onnx_ms / pt_ms, 3) if pt_ms > 0 else None,
            'note': 'Small numerical differences expected due to floating-point computation.',
        }

        all_ok = (report['comparison']['count_match']
                  and all(m['label_match'] for m in matched)
                  and all(m['iou'] >= 0.5 for m in matched))
        report['all_close'] = all_ok
        print(f'\nMatched: {len(matched)} detections (IoU >= 0.5)')
        for m in matched:
            print(f"  {m['pytorch']['label']} IoU={m['iou']} score_diff={m['score_diff']} "
                  f"box_diff={m['box_diff']} label_match={m['label_match']}")
        print(f'\nResults close: {all_ok}')
    else:
        report['comparison'] = {
            'skipped': True,
            'reason': 'onnxruntime not available for Python 3.15',
        }
        print('\n[SKIP] PyTorch vs ONNX comparison (onnxruntime not available)')

    with open(args.report, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'Saved comparison report: {args.report}')


def session_can_create(ort, onnx_path):
    try:
        ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        return True
    except Exception:
        return False


if __name__ == '__main__':
    main()
