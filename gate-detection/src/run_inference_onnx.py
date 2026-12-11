import argparse
import os
import sys
import time

import cv2
import numpy as np

LABELS = ['gate']
RESIZE = 800


def get_available_providers():
    """Get available ONNX Runtime execution providers in priority order."""
    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
        # Preferred order: CUDA -> TensorRT -> CPU
        preferred = [
            'CUDAExecutionProvider',
            'TensorrtExecutionProvider',
            'CPUExecutionProvider',
        ]
        for p in preferred:
            if p in available:
                return [p]
        return ['CPUExecutionProvider']
    except ImportError:
        return ['CPUExecutionProvider']


def has_gui_support():
    """Check if OpenCV GUI functions are available."""
    try:
        cv2.imshow('test', np.zeros((10, 10, 3), dtype=np.uint8))
        cv2.destroyWindow('test')
        return True
    except cv2.error:
        return False


def preprocess_frame(frame_bgr, resize=RESIZE):
    """Preprocess a BGR frame for ONNX inference.
    
    Returns:
        input_np: [1, 3, 800, 800] float32 RGB [0,1]
        orig_shape: (orig_w, orig_h)
    """
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = frame_rgb.shape[:2]
    
    # Resize to exactly 800x800 (ONNX model was traced with fixed shape)
    resized = cv2.resize(frame_rgb, (resize, resize), interpolation=cv2.INTER_LINEAR)
    
    # Convert to float32 [0,1] and CHW format
    input_np = resized.astype(np.float32) / 255.0
    input_np = np.transpose(input_np, (2, 0, 1))  # HWC -> CHW
    input_np = np.expand_dims(input_np, axis=0)   # [1, 3, 800, 800]
    
    return input_np, (orig_w, orig_h)


def postprocess_detections(boxes, scores, labels, orig_shape, confidence=0.5):
    """Postprocess ONNX outputs to original image coordinates."""
    orig_w, orig_h = orig_shape
    num_detections = boxes.shape[0]
    
    # Scale boxes from 800x800 space back to original image
    scale_x = orig_w / RESIZE
    scale_y = orig_h / RESIZE
    
    detections = []
    for i in range(num_detections):
        conf = float(scores.flatten()[i])
        if conf < confidence:
            continue
        
        b = boxes[i] if boxes.ndim == 2 else boxes.flatten()[i * 4: i * 4 + 4]
        x1, y1, x2, y2 = [float(v) for v in b]
        
        # Scale to original image coordinates
        x1 *= scale_x; x2 *= scale_x
        y1 *= scale_y; y2 *= scale_y
        
        label_idx = int(labels.flatten()[i])
        label = LABELS[label_idx] if 0 <= label_idx < len(LABELS) else f'class_{label_idx}'
        
        detections.append({
            'label': label,
            'score': conf,
            'box': [x1, y1, x2, y2],
        })
    return detections


def draw_detections(frame, detections, fps=None, inference_ms=None):
    """Draw bounding boxes, labels, confidence and performance info."""
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det['box']]
        label = det['label']
        score = det['score']
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f'{label}: {score:.2f}'
        cv2.putText(frame, text, (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Draw performance info
    info_y = 30
    if fps is not None:
        cv2.putText(frame, f'FPS: {fps:.1f}', (10, info_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        info_y += 30
    if inference_ms is not None:
        cv2.putText(frame, f'Inference: {inference_ms:.1f} ms', (10, info_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    return frame


def open_source(source):
    """Open video source (camera index, video file, or image)."""
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f'Failed to open video source: {source}')
    return cap


def get_video_writer(output_path, cap, fps=30):
    """Create VideoWriter for saving output."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cv2.VideoWriter(output_path, fourcc, fps, (width, height))


def main():
    parser = argparse.ArgumentParser(description='ONNX Runtime gate detection with live camera support')
    parser.add_argument('--model', default='models/onnx/gate_detection.onnx',
                        help='Path to ONNX model')
    parser.add_argument('--source', default='0',
                        help='Video source: camera index (0), video file, or image file')
    parser.add_argument('--confidence', type=float, default=0.5,
                        help='Confidence threshold')
    parser.add_argument('--output', default=None,
                        help='Output path for saving results (image or video)')
    parser.add_argument('--providers', nargs='+', default=None,
                        help='ONNX Runtime execution providers (e.g., CUDAExecutionProvider CPUExecutionProvider)')
    args = parser.parse_args()
    
    # Check model file
    if not os.path.exists(args.model):
        print(f'[ERROR] Model not found: {args.model}')
        sys.exit(1)
    
    # Load ONNX model
    try:
        import onnxruntime as ort
    except ImportError:
        print('[ERROR] onnxruntime not installed. Install with: pip install onnxruntime')
        sys.exit(1)
    
    # Determine execution providers
    if args.providers:
        providers = args.providers
    else:
        providers = get_available_providers()
    
    print(f'[INFO] Loading model: {args.model}')
    print(f'[INFO] Execution providers: {providers}')
    
    try:
        session = ort.InferenceSession(args.model, providers=providers)
    except Exception as e:
        print(f'[ERROR] Failed to create InferenceSession: {e}')
        sys.exit(1)
    
    # Print model info
    print(f'[INFO] Model loaded successfully')
    for inp in session.get_inputs():
        print(f'[INFO] Input: {inp.name} shape={inp.shape} type={inp.type}')
    for out in session.get_outputs():
        print(f'[INFO] Output: {out.name} shape={out.shape} type={out.type}')
    
    input_name = session.get_inputs()[0].name
    
    # Check GUI support
    gui_available = has_gui_support()
    if not gui_available:
        print('[WARN] OpenCV GUI not available (headless environment). Display disabled.')
    
    # Determine source type
    is_image = False
    if isinstance(args.source, str):
        ext = os.path.splitext(args.source)[1].lower()
        if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            is_image = True
    
    # Open video source
    cap = open_source(args.source)
    
    # Setup output writer if needed
    writer = None
    if args.output and not is_image:
        writer = get_video_writer(args.output, cap)
        print(f'[INFO] Saving output video to: {args.output}')
    
    if gui_available:
        print('[INFO] Starting inference. Press "q" to quit.')
    else:
        print('[INFO] Starting inference (headless mode).')
    
    frame_count = 0
    total_inference_time = 0.0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if is_image:
                    # For single image, process once and exit
                    break
                print('[INFO] End of video stream')
                break
            
            frame_count += 1
            
            # Preprocess
            input_np, orig_shape = preprocess_frame(frame, RESIZE)
            
            # Inference
            t0 = time.perf_counter()
            outputs = session.run(None, {input_name: input_np})
            inference_ms = (time.perf_counter() - t0) * 1000.0
            total_inference_time += inference_ms
            
            # Postprocess
            boxes, scores, labels, num = outputs
            # num is traced as constant - use boxes.shape[0]
            detections = postprocess_detections(boxes, scores, labels, orig_shape, args.confidence)
            
            # Calculate FPS
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            
            # Draw
            frame = draw_detections(frame, detections, fps=fps, inference_ms=inference_ms)
            
            # Save output
            if is_image and args.output:
                cv2.imwrite(args.output, frame)
                print(f'[INFO] Saved output image: {args.output}')
            elif writer:
                writer.write(frame)
            
            # Display (only if GUI available)
            if gui_available:
                cv2.imshow('ONNX Gate Detection', frame)
                
                # Exit on 'q' key
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                
                # For single image, process once and wait for key
                if is_image:
                    cv2.waitKey(0)
                    break
            else:
                # Headless mode: for single image, process once
                if is_image:
                    break
    
    finally:
        cap.release()
        if writer:
            writer.release()
        if gui_available:
            cv2.destroyAllWindows()
    
    # Print summary
    if frame_count > 0:
        avg_inference = total_inference_time / frame_count
        avg_fps = frame_count / (time.time() - start_time)
        print(f'\n[INFO] Processed {frame_count} frames')
        print(f'[INFO] Average inference time: {avg_inference:.1f} ms')
        print(f'[INFO] Average FPS: {avg_fps:.1f}')



if __name__ == '__main__':
    main()
