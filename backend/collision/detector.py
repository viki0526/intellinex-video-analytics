"""YOLO segmentation + ByteTrack/BoT-SORT. PPE weights are never modified."""
import hashlib
from pathlib import Path
import time

import numpy as np


class Detector:
    def __init__(self, config):
        import torch
        from ultralytics import YOLO
        self.config = config
        self.device = config['device']
        if self.device == 'auto':
            self.device = 'mps' if torch.backends.mps.is_available() else ('0' if torch.cuda.is_available() else 'cpu')
        path = Path(config['model'])
        if not path.is_file():
            raise ValueError('Collision model is missing. Run scripts/collision.py setup-model')
        self.model = YOLO(str(path))
        if self.model.task != 'segment':
            raise ValueError('The collision pilot requires a segmentation checkpoint')
        self.labels = {int(k): v.lower().replace('_', '-') for k, v in self.model.names.items()}
        supported = set(config['risk']['vehicle_dimensions_m']) | {'person'}
        self.class_ids = [key for key, value in self.labels.items() if value in supported]
        if 'person' not in self.labels.values() or not any(v in supported - {'person'} for v in self.labels.values()):
            raise ValueError('Model must include people and vehicles. The PPE-only checkpoint is unsuitable')
        self.metadata = {'file': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                         'device': self.device, 'classes': self.labels, 'imgsz': config['imgsz'],
                         'tracker': config['tracker'], 'unsupported_vehicle_classes': sorted(supported - set(self.labels.values()) - {'person'}),
                         'body_orientation_estimator': None, 'activity_classifier': None}
        blank = np.zeros((config['analysis_size'][1], config['analysis_size'][0], 3), np.uint8)
        for _ in range(3):
            self.model.predict(blank, device=self.device, imgsz=config['imgsz'], verbose=False)
        # Ultralytics sets a broad CPU thread count during predictor setup.
        # Small tracker/postprocess jobs should not contend with RTSP decoding
        # and the existing PPE workers for every CPU core.
        torch.set_num_threads(2)

    def detect(self, frame, seconds=None):
        started = time.perf_counter()
        result = self.model.track(frame, persist=True, device=self.device, imgsz=self.config['imgsz'],
                                  conf=self.config['confidence'], classes=self.class_ids,
                                  tracker=self.config['tracker'], verbose=False)[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return [], (time.perf_counter() - started)
        height, width = frame.shape[:2]
        masks = result.masks.xyn if result.masks is not None else []
        items = []
        rows = boxes.data.cpu().numpy()
        for index, row in enumerate(rows):
            box = (row[:4] / [width, height, width, height]).tolist()
            identity, score, cls = row[4:7]
            x1, y1, x2, y2 = box
            anchor = [(x1 + x2) / 2, y2]
            mask = np.asarray(masks[index], dtype=float) if index < len(masks) else np.empty((0, 2))
            if len(mask):
                bottom = mask[mask[:, 1] >= mask[:, 1].max() - max(.005, (y2 - y1) * .04)]
                anchor = [float(np.median(bottom[:, 0])), float(bottom[:, 1].max())]
                if len(mask) > 120:
                    mask = mask[::int(np.ceil(len(mask) / 120))]
            items.append({'track_id': int(identity), 'label': self.labels[int(cls)], 'confidence': float(score),
                          'box': box, 'mask': mask.tolist(), 'ground_anchor': anchor,
                          'ground_anchor_kind': 'approximate_visible_contact',
                          'body_heading_rad': None, 'activity': 'unknown',
                          'anchor_method': 'segmentation_bottom' if len(mask) else 'box_bottom'})
        return items, time.perf_counter() - started
