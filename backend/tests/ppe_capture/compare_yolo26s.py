"""Run a PPE-trained YOLO26s ONNX model on the existing review dataset."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from evaluate import atomic_json, utc_now
from model import Detector

HERE = Path(__file__).resolve().parent


def predict_dataset(directory, model_path, confidence=.25):
    directory = Path(directory).resolve()
    # Review sessions can keep saving human corrections while this writes its
    # own comparison file. The lock only prevents duplicate comparison jobs.
    with (directory / '.yolo26s.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('A YOLO26s comparison is already running for this dataset') from error
        dataset = json.loads((directory / 'dataset.json').read_text())
        detector = Detector(model_path, confidence=confidence)
        provenance_path = detector.path.with_suffix('.json')
        provenance = json.loads(provenance_path.read_text())
        if provenance.get('architecture') != 'YOLO26s' or provenance.get('sha256') != detector.sha256:
            raise ValueError('YOLO26s weights must match their verified model provenance JSON')
        if 'person' not in detector.labels or not {'helmet', 'vest'}.intersection(detector.labels):
            raise ValueError('Use a PPE-trained YOLO26s checkpoint for this comparison')
        warmup_calls = 3
        width, height = detector.input_size
        for _ in range(warmup_calls):
            detector.detect(np.zeros((height, width, 3), dtype=np.uint8))
        result = {
            'schema_version': 1, 'state': 'running', 'started_at_utc': utc_now(), 'images': {},
            'model': {
                'name': 'YOLO26s', 'path': str(detector.path), 'sha256': detector.sha256,
                'classes': detector.labels, 'model_labels': detector.model_labels,
                'input_size': detector.input_size, 'device': 'CPUExecutionProvider',
                'cpu_intra_op_threads': 2, 'confidence': confidence, 'nms_iou': .45,
                'warmup_calls': warmup_calls, 'provenance': provenance,
                'unsupported_review_classes': sorted(set(dataset['classes']) - set(detector.labels)),
                'latency_definition': 'Warmed wall-clock Detector.detect call in milliseconds, including resize, '
                                      'letterbox, tensor preparation, ONNX inference, NMS and box conversion. '
                                      'Excludes model loading, warmup, JPEG disk reading and JSON writing.',
            },
            'total_images': len(dataset['images']),
        }
        destination = directory / 'yolo26s_predictions.json'
        atomic_json(destination, result)
        try:
            for index, image in enumerate(dataset['images'], 1):
                path = directory / image['path']
                image_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
                if image_sha256 != image['sha256']:
                    raise ValueError(f'Source image has changed since preparation: {path}')
                frame = cv2.imread(str(path))
                if frame is None:
                    raise ValueError(f'Could not read {path}')
                start = time.perf_counter()
                predictions = detector.detect(frame)
                latency_ms = (time.perf_counter() - start) * 1000
                result['images'][image['id']] = {
                    'detections': predictions, 'latency_ms': latency_ms,
                    'image_sha256': image_sha256, 'predicted_at_utc': utc_now(),
                }
                if index % 10 == 0 or index == len(dataset['images']):
                    atomic_json(destination, result)
                    print(f'YOLO26s {index}/{len(dataset["images"])} images; last call {latency_ms:.1f} ms', flush=True)
        except BaseException as error:
            result['state'] = 'error'
            result['error'] = str(error)
            atomic_json(destination, result)
            raise
        result['state'] = 'complete'
        result['completed_at_utc'] = utc_now()
        values = [item['latency_ms'] for item in result['images'].values()]
        if values:
            result['latency_summary_ms'] = {
                'mean': float(np.mean(values)), 'median': float(np.median(values)),
                'p95': float(np.percentile(values, 95)), 'min': min(values), 'max': max(values),
            }
        atomic_json(destination, result)
        print(f'Comparison saved to {destination}', flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'evaluation')
    parser.add_argument('--model', type=Path, default=HERE / 'models/yolo26s-ppe.onnx')
    parser.add_argument('--confidence', type=float, default=.25)
    args = parser.parse_args()
    try:
        predict_dataset(args.output, args.model, args.confidence)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
