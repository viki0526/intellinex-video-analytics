"""CPU inference for Ultralytics YOLO ONNX exports with raw detection outputs."""

import ast
import hashlib
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def canonical_label(label):
    name = label.strip().lower().replace('_', '-').replace(' ', '-')
    aliases = {
        'hardhat': 'helmet',
        'no-hardhat': 'no-helmet',
        'safety-vest': 'vest',
        'no-safety-vest': 'no-vest',
        'boots': 'shoes',
        'safety-shoes': 'shoes',
        'no-boots': 'no-shoes',
        'no-safety-shoes': 'no-shoes',
    }
    return aliases.get(name, name)


class YoloDetector:
    """Read class names from metadata and return all classes after per-class NMS.

    ``input_size`` is (width, height). Boxes use normalized xyxy coordinates and
    source-image pixel coordinates with exclusive right and bottom boundaries.
    """

    def __init__(self, path, confidence=.25):
        if not 0 < confidence <= 1:
            raise ValueError('Confidence must be greater than zero and at most one.')
        self.path = Path(path).expanduser().resolve()
        self.confidence = confidence
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(self.path), sess_options=options, providers=['CPUExecutionProvider'],
        )
        metadata = self.session.get_modelmeta().custom_metadata_map
        try:
            names = ast.literal_eval(metadata['names'])
            if isinstance(names, dict):
                names = [names[index] for index in range(len(names))]
            if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
                raise ValueError('Invalid class names')
        except (KeyError, ValueError, SyntaxError, TypeError) as error:
            raise ValueError('Model must contain contiguous class names in its ONNX metadata.') from error
        self.model_labels = names
        self.labels = [canonical_label(name) for name in names]
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].type != 'tensor(float)':
            raise ValueError('Expected one float32 image input.')
        self.input_name = inputs[0].name
        shape = inputs[0].shape
        if len(shape) != 4 or shape[:2] != [1, 3] or not all(isinstance(value, int) and value > 0 for value in shape[2:]):
            raise ValueError('Expected a fixed [1, 3, height, width] image input.')
        self.input_size = (shape[3], shape[2])
        if metadata.get('end2end', 'false').lower() == 'true':
            raise ValueError('Use a raw one-to-many YOLO ONNX export with external NMS.')

    @cached_property
    def sha256(self):
        with self.path.open('rb') as weights:
            return hashlib.file_digest(weights, 'sha256').hexdigest()

    def detect(self, frame):
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise ValueError('Expected a nonempty BGR image with three channels.')
        height, width = frame.shape[:2]
        input_width, input_height = self.input_size
        scale = min(input_width / width, input_height / height)
        resized_width = max(1, min(input_width, round(width * scale)))
        resized_height = max(1, min(input_height, round(height * scale)))
        resized = cv2.resize(frame, (resized_width, resized_height))
        left = (input_width - resized_width) // 2
        top = (input_height - resized_height) // 2
        padded = np.full((input_height, input_width, 3), 114, dtype=np.uint8)
        padded[top:top + resized_height, left:left + resized_width] = resized
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        output = self.session.run(None, {self.input_name: tensor})[0]
        columns = 4 + len(self.labels)
        if output.ndim != 3 or output.shape[0] != 1:
            raise ValueError('Expected YOLO output [1, 4 + classes, predictions].')
        rows = output[0].T if output.shape[1] == columns else output[0]
        if rows.shape[1] != columns:
            raise ValueError('Model output dimensions do not match the class metadata.')
        rows = rows[np.isfinite(rows).all(axis=1)]
        classes = rows[:, 4:].argmax(axis=1)
        scores = rows[:, 4:].max(axis=1)
        detections = []
        for class_id, label in enumerate(self.labels):
            selected = np.flatnonzero((classes == class_id) & (scores >= self.confidence)
                                      & (rows[:, 2] > 0) & (rows[:, 3] > 0))
            boxes = rows[selected, :4].copy()
            boxes[:, :2] -= boxes[:, 2:] / 2
            kept = cv2.dnn.NMSBoxes(boxes.tolist(), scores[selected].tolist(), self.confidence, .45)
            for position in np.asarray(kept).reshape(-1):
                x, y, w, h = boxes[position]
                pixels = np.array([
                    (x - left) * width / resized_width,
                    (y - top) * height / resized_height,
                    (x + w - left) * width / resized_width,
                    (y + h - top) * height / resized_height,
                ], dtype=np.float64)
                dimensions = np.array([width, height, width, height])
                pixels = np.clip(pixels, 0, dimensions)
                if pixels[2] <= pixels[0] or pixels[3] <= pixels[1]:
                    continue
                detections.append({
                    'id': len(detections),
                    'class_id': class_id,
                    'label': label,
                    'model_label': self.model_labels[class_id],
                    'confidence': float(scores[selected[position]]),
                    'box': (pixels / dimensions).tolist(),
                    'bbox_xyxy': pixels.tolist(),
                })
        return detections
