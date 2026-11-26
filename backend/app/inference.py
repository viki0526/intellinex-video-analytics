import os

import cv2
import numpy as np
import onnxruntime as ort

from .db import DATA

LABELS = ['person', 'hardhat', 'no-hardhat', 'safety vest', 'no-safety vest',
          'no-mask', 'gloves', 'safety shoes', 'excavator', 'wheel loader',
          'dump truck', 'goggles', 'no-goggles', 'no-gloves']


def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / max(union, 1e-9)


class PPEDetector:
    """YOLOv8 ONNX PPE predictions, restricted to labels used by the rules."""
    def __init__(self):
        path = os.getenv('PPE_MODEL', str(DATA / 'ppe.onnx'))
        if not os.path.isfile(path):
            raise RuntimeError('Missing PPE weights. Run python scripts/download_assets.py first.')
        self.model = ort.InferenceSession(path, providers=['CPUExecutionProvider'])

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(640 / width, 640 / height)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
        left, top = (640 - resized.shape[1]) // 2, (640 - resized.shape[0]) // 2
        padded = np.full((640, 640, 3), 114, dtype=np.uint8)
        padded[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        output = self.model.run(None, {self.model.get_inputs()[0].name: tensor})[0]
        if output.ndim != 3 or output.shape[1] != 4 + len(LABELS):
            raise ValueError('Expected selected 14-class YOLOv8 model output [1,18,N]')
        rows = output[0].T
        classes = rows[:, 4:].argmax(axis=1)
        scores = rows[:, 4:].max(axis=1)
        detections = []
        for class_id, label in enumerate(LABELS):
            if label not in {'person', 'hardhat', 'no-hardhat', 'safety vest', 'no-safety vest'}:
                continue
            indices = np.where((classes == class_id) & (scores >= .25))[0]
            boxes = []
            for index in indices:
                cx, cy, w, h = rows[index, :4]
                boxes.append([float(cx - w / 2), float(cy - h / 2), float(w), float(h)])
            keep = cv2.dnn.NMSBoxes(boxes, scores[indices].tolist(), .25, .45)
            for position in np.asarray(keep).reshape(-1):
                x, y, w, h = boxes[position]
                box = [np.clip((x - left) / scale / width, 0, 1),
                       np.clip((y - top) / scale / height, 0, 1),
                       np.clip((x + w - left) / scale / width, 0, 1),
                       np.clip((y + h - top) / scale / height, 0, 1)]
                detections.append({'label': label, 'confidence': float(scores[indices[position]]),
                                   'track_id': None, 'box': [float(v) for v in box]})
        return detections


class PropertyDetector:
    """Intel person-vehicle-bike-detection-crossroad-0078 surveillance SSD."""
    def __init__(self):
        from openvino import Core

        path = os.getenv('PROPERTY_MODEL', str(DATA / 'property.xml'))
        if not os.path.isfile(path):
            raise RuntimeError('Missing property detector. Run python scripts/download_assets.py first.')
        self.model = Core().compile_model(path, 'CPU', {'INFERENCE_NUM_THREADS': 2})

    def detect(self, frame):
        tensor = cv2.dnn.blobFromImage(frame, size=(1024, 1024))
        predictions = self.model([tensor])[0].reshape(-1, 7)
        labels = {1: 'person', 2: 'vehicle'}
        detections = []
        for image_id, class_id, confidence, *coordinates in predictions:
            if image_id < 0:
                break
            if confidence >= .5 and int(class_id) in labels:
                detections.append({
                    'label': labels[int(class_id)],
                    'confidence': float(confidence),
                    'box': np.clip(coordinates, 0, 1).tolist(),
                    'track_id': None,
                })
        return detections


class ObjectTracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.tick = 0

    def update(self, detections):
        self.tick += 1
        self.tracks = {
            key: track for key, track in self.tracks.items() if self.tick - track[2] <= 5
        }
        objects = [item for item in detections if item['label'] in ('person', 'vehicle')]
        matches = []
        for index, item in enumerate(objects):
            for track_id, (label, box, _) in self.tracks.items():
                if label == item['label']:
                    score = overlap(item['box'], box)
                    if score >= .25:
                        matches.append((score, track_id, index))
        assigned = set()
        for _, track_id, index in sorted(matches, reverse=True):
            if track_id not in assigned and objects[index]['track_id'] is None:
                objects[index]['track_id'] = track_id
                assigned.add(track_id)
        for item in objects:
            if item['track_id'] is None:
                item['track_id'] = self.next_id
                self.next_id += 1
            self.tracks[item['track_id']] = (item['label'], item['box'], self.tick)


class Detector:
    def __init__(self, detection_types):
        self.detection_types = set(detection_types)
        self.people_types = {'intrusion', 'overcrowding', 'loitering', 'away_from_post', 'tripwire_person'}
        self.vehicle_types = {'parking', 'tripwire_vehicle'}
        self.property = PropertyDetector() if self.detection_types & (self.people_types | self.vehicle_types) else None
        self.ppe = PPEDetector() if self.detection_types & {'hardhat', 'safety_vest'} else None
        self.reset_tracks()

    def reset_tracks(self):
        self.tracker = ObjectTracker()

    def detect(self, frame):
        detections = []
        if self.property:
            labels = set()
            if self.detection_types & self.people_types:
                labels.add('person')
            if self.detection_types & self.vehicle_types:
                labels.add('vehicle')
            detections = [item for item in self.property.detect(frame) if item['label'] in labels]
        if self.ppe:
            property_people = [item for item in detections if item['label'] == 'person']
            for item in self.ppe.detect(frame):
                if item['label'] == 'person' and any(
                    overlap(item['box'], person['box']) >= .4 for person in property_people
                ):
                    continue
                detections.append(item)
        self.tracker.update(detections)
        return detections
