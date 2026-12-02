import os
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .db import DATA
from .yolo import YoloDetector

PPE_LABELS = {'person': 'person', 'helmet': 'hardhat', 'no-helmet': 'no-hardhat',
              'vest': 'safety vest', 'no-vest': 'no-safety vest'}
RULE_LABELS = {**PPE_LABELS, 'vehicle': 'vehicle'}


def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / max(union, 1e-9)


class PPEDetector:
    """Translate the reviewed YOLO predictions into the app's rule and overlay labels."""
    def __init__(self, labels=PPE_LABELS):
        path = Path(os.environ.get('PPE_MODEL', DATA / 'yolo26m-ppe-960.onnx')).expanduser()
        if not path.is_file():
            raise RuntimeError(f'Missing PPE model at {path}. Run python scripts/prepare_ppe_model.py.')
        self.model = YoloDetector(path)
        self.rule_thresholds = None
        metadata_path = path.with_suffix('.json')
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            if 'rule_thresholds' in metadata:
                if metadata.get('sha256') != self.model.sha256:
                    raise ValueError('PPE threshold calibration does not match the selected model checksum')
                # Validate before monitoring starts, even for cameras without PPE rules.
                from .rules import PPERule
                self.rule_thresholds = PPERule(metadata['rule_thresholds']).thresholds
        logging.getLogger('uvicorn.error').info('Loaded PPE model %s sha256=%s rule_thresholds=%s',
                                         path, self.model.sha256, self.rule_thresholds or 'defaults')
        # A PPE-only fine-tune can delegate vehicles to the property detector.
        missing = set(labels).difference(self.model.labels).difference({'vehicle'})
        if missing:
            raise ValueError(f'The selected model is missing required classes: {", ".join(sorted(missing))}')
        self.labels = {name: RULE_LABELS[name] for name in labels if name in self.model.labels}

    def detect(self, frame):
        return [
            {'label': self.labels[item['label']], 'box': item['box'],
             'confidence': item['confidence'], 'track_id': None}
            for item in self.model.detect(frame) if item['label'] in self.labels
        ]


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
    def __init__(self, detection_types, *, live=False):
        enabled = set(detection_types)
        subjects = set()
        if enabled & {'intrusion', 'overcrowding', 'loitering', 'away_from_post', 'tripwire_person'}:
            subjects.add('person')
        if enabled & {'parking', 'tripwire_vehicle'}:
            subjects.add('vehicle')
        yolo_labels = set(PPE_LABELS) if enabled & {'hardhat', 'safety_vest'} else set()
        if live:
            yolo_labels.update(subjects)
        self.ppe = PPEDetector(yolo_labels) if yolo_labels else None
        self.ppe_thresholds = getattr(self.ppe, 'rule_thresholds', None)
        self.property_labels = subjects.difference(self.ppe.labels if self.ppe else ()) if live else subjects
        if self.ppe and not self.ppe.labels:
            self.ppe = None
        self.property = PropertyDetector() if self.property_labels else None
        self.reset_tracks()

    def reset_tracks(self):
        self.tracker = ObjectTracker()

    def detect(self, frame):
        detections = []
        if self.property:
            detections = [item for item in self.property.detect(frame) if item['label'] in self.property_labels]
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
