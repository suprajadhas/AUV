import argparse
import os
import sys
import time

import cv2
import torch
from torchvision import transforms

from detecto import core
from detecto import utils


LABELS = ['gate']
RESIZE = 800


def build_transform(resize=RESIZE):
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(resize),
        transforms.ToTensor(),
        utils.normalize_transform(),
    ])


def load_model(weights_path, labels):
    model = core.Model.load(weights_path, labels)
    return model


def predict_image(model, image_path, transform, confidence=0.5):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = image_rgb.shape[:2]

    transformed = transform(image_rgb)
    with torch.no_grad():
        labels_out, boxes, scores = model.predict_top(transformed)

    results = []
    scale_down = min(orig_h, orig_w) / RESIZE
    for label, box, score in zip(labels_out, boxes, scores):
        conf = float(score.item())
        if conf < confidence:
            continue
        box = box * scale_down
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        results.append({
            'label': label,
            'score': conf,
            'box': [x1, y1, x2, y2],
        })
    return results, (orig_w, orig_h)


def draw_predictions(image_bgr, results):
    for det in results:
        x1, y1, x2, y2 = [int(v) for v in det['box']]
        label = det['label']
        score = det['score']
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (255, 0, 0), 3)
        text = f'{label}: {score:.2f}'
        cv2.putText(image_bgr, text, (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    return image_bgr


def main():
    parser = argparse.ArgumentParser(description='Gate detection inference (Detecto/Faster R-CNN)')
    parser.add_argument('--weights', required=True, help='Path to trained_model.pth checkpoint')
    parser.add_argument('--source', required=True, help='Input image path')
    parser.add_argument('--confidence', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--output', default='outputs/predictions', help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    model = load_model(args.weights, LABELS)
    transform = build_transform(RESIZE)

    results, (orig_w, orig_h) = predict_image(model, args.source, transform, args.confidence)

    image_bgr = cv2.imread(args.source)
    image_bgr = draw_predictions(image_bgr, results)

    base = os.path.splitext(os.path.basename(args.source))[0]
    out_path = os.path.join(args.output, f'{base}_prediction.jpg')
    cv2.imwrite(out_path, image_bgr)

    print(f'Source: {args.source}')
    print(f'Image size: {orig_w}x{orig_h}')
    print(f'Detections above {args.confidence}: {len(results)}')
    for det in results:
        print(f"  {det['label']} conf={det['score']:.3f} box={[round(v,1) for v in det['box']]}")
    print(f'Saved: {out_path}')


if __name__ == '__main__':
    main()
