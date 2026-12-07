import argparse
import json
import os

import torch
import torch.onnx

from detecto import core


LABELS = ['gate']
RESIZE = 800
MAX_DETECTIONS = 100
OPSET = 13


class FasterRCNNOnnxWrapper(torch.nn.Module):
    """Wraps Detecto's underlying torchvision Faster R-CNN for ONNX export.

    Input : raw RGB tensor [1, 3, H, W] in 0..255 range.
    The model's internal GeneralizedRCNNTransform resizes (min side 800) and
    normalizes (ImageNet stats), so raw input is expected.
    Output: boxes   [N, 4]   (x1, y1, x2, y2) in input-image coordinates
            scores  [N,]
            labels  [N,]     Detecto label index (0 = 'gate')
            num     [1,]     number of valid detections
    N is dynamic; consumers should slice outputs[:num].
    """

    def __init__(self, model, resize=RESIZE, max_detections=MAX_DETECTIONS):
        super().__init__()
        self.model = model
        self.model.eval()
        # Pin transform sizes so resize is deterministic for ONNX tracing.
        self.model.transform.min_size = [resize]
        self.model.transform.max_size = resize
        self.max_detections = max_detections

    def forward(self, x):
        # x: [1, 3, H, W] raw RGB 0..255
        images = [x[i] for i in range(x.shape[0])]
        with torch.no_grad():
            outputs = self.model(images)
        out = outputs[0]
        boxes = out['boxes']      # [N, 4]
        scores = out['scores']    # [N,]
        labels = out['labels']    # [N,]  (1 = 'gate', 0 = background)

        # Sort detections by score descending.
        order = torch.argsort(scores, descending=True)
        boxes = boxes[order]
        scores = scores[order]
        labels = labels[order]

        # Cap at max_detections.
        if boxes.shape[0] > self.max_detections:
            boxes = boxes[: self.max_detections]
            scores = scores[: self.max_detections]
            labels = labels[: self.max_detections]

        # Map model class ids (1 = gate) to Detecto label indices (0 = gate).
        labels = labels - 1

        num = torch.tensor([boxes.shape[0]], dtype=torch.int64)
        return boxes, scores, labels, num


def load_model(weights_path, labels):
    model = core.Model.load(weights_path, labels)
    return model.get_internal_model()  # underlying torchvision Faster R-CNN


def main():
    parser = argparse.ArgumentParser(description='Export Detecto gate detector to ONNX')
    parser.add_argument('--checkpoint', required=True, help='Path to trained_model.pth')
    parser.add_argument('--imgsz', type=int, default=RESIZE, help='Input resize (square)')
    parser.add_argument('--opset', type=int, default=OPSET, help='ONNX opset version')
    parser.add_argument('--output', required=True, help='Output ONNX path')
    parser.add_argument('--max-detections', type=int, default=MAX_DETECTIONS,
                        help='Max detections to return')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    faster_rcnn = load_model(args.checkpoint, LABELS)
    wrapper = FasterRCNNOnnxWrapper(faster_rcnn, resize=args.imgsz,
                                    max_detections=args.max_detections)
    wrapper.eval()

    dummy_input = torch.rand(1, 3, args.imgsz, args.imgsz)  # float [0,1], model normalizes internally

    torch.onnx.export(
        wrapper,
        dummy_input,
        args.output,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['boxes', 'scores', 'labels', 'num'],
        dynamo=False,
    )

    print(f'Exported ONNX: {args.output}')
    print(f'Opset: {args.opset}')
    print(f'Input size: [1, 3, {args.imgsz}, {args.imgsz}] (raw RGB 0..255)')
    print(f'Max detections: {args.max_detections}')
    print(f'Labels: {LABELS}')

    # Save export configuration + labels.
    config = {
        'checkpoint': os.path.abspath(args.checkpoint),
        'output': os.path.abspath(args.output),
        'opset': args.opset,
        'imgsz': args.imgsz,
        'max_detections': args.max_detections,
        'labels': LABELS,
        'architecture': 'Detecto / Faster R-CNN ResNet-50 FPN',
        'input': {'name': 'input', 'shape': [1, 3, args.imgsz, args.imgsz],
                  'dtype': 'float32', 'note': 'raw RGB 0..255 float, model normalizes internally. Fixed 800x800 input (TorchScript trace bakes in shape).'},
        'outputs': {
            'boxes': {'shape': '[N, 4]', 'note': '(x1, y1, x2, y2) input-image coords'},
            'scores': {'shape': '[N,]'},
            'labels': {'shape': '[N,]', 'note': 'Detecto label index (0 = gate)'},
            'num': {'shape': '[1,]', 'note': 'number of valid detections'},
        },
        'dynamic_axes': False,
        'limitations': [
            'Input size is fixed at 800x800 (TorchScript tracer bakes in dummy input shape)',
            'ONNX "num" output is traced as constant (use boxes.shape[0] in consumer code instead)',
            'Fixed 800x800 input distorts non-square aspect ratios; scale boxes from 800x800 back to original',
            'ONNX Runtime requires Python 3.11 or 3.12 (no wheels for Python 3.13+)',
        ],
        'postprocessing_outside_onnx': [
            'Resize input image to exactly 800x800 and convert to RGB float [0,1]',
            'Scale output boxes from 800x800 space back to original image resolution (separate x and y scales)',
            'Filter detections by confidence threshold',
            'Compute num_detections from boxes.shape[0] (not from ONNX "num" output)',
        ],
    }
    config_path = args.output.replace('.onnx', '_export_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f'Saved export config: {config_path}')


if __name__ == '__main__':
    main()
