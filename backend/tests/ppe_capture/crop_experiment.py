"""Compare full-frame, person-crop and overlapping-tile inference offline."""
import argparse
from datetime import datetime, timezone
import hashlib
from html import escape
import json
from pathlib import Path
import time

import cv2
import numpy as np

from evaluate import atomic_json, utc_now, validate_truth, write_report
from metrics import evaluate_dataset, plot_report
from model import Detector

HERE = Path(__file__).resolve().parent
CLASSES = ['person', 'helmet', 'no-helmet', 'vest', 'no-vest']


def select_images(images, truth, limit):
    if not limit or len(images) <= limit:
        return images
    # A small pilot should still include the rare missing-PPE cases.
    selected = set()
    for label in ('no-helmet', 'no-vest'):
        index = max(range(len(images)), key=lambda i: sum(a['label'] == label for a in truth[images[i]['id']]['annotations']))
        if any(a['label'] == label for a in truth[images[index]['id']]['annotations']) and len(selected) < limit:
            selected.add(index)
    remaining = [i for i in range(len(images)) if i not in selected]
    slots = limit - len(selected)
    if slots:
        selected.update(remaining[i] for i in np.linspace(0, len(remaining) - 1, slots, dtype=int))
    return [images[i] for i in sorted(selected)]


def merge_boxes(detections):
    """Merge duplicate predictions after restoring full-image coordinates."""
    merged = []
    for label in sorted({d['label'] for d in detections}):
        items = [d for d in detections if d['label'] == label]
        boxes = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in (d['box'] for d in items)]
        kept = cv2.dnn.NMSBoxes(boxes, [d['confidence'] for d in items], 0., .45)
        merged.extend(items[index] for index in np.asarray(kept).reshape(-1))
    return [{**d, 'id': index} for index, d in enumerate(merged)]


def crop_detections(detector, frame, bounds):
    left, top, right, bottom = bounds
    height, width = frame.shape[:2]
    results = []
    for item in detector.detect(frame[top:bottom, left:right]):
        if item['label'] not in CLASSES:
            continue
        x1, y1, x2, y2 = item['box']
        pixels = [left + x1 * (right - left), top + y1 * (bottom - top),
                  left + x2 * (right - left), top + y2 * (bottom - top)]
        box = (np.array(pixels) / [width, height, width, height]).tolist()
        results.append({**item, 'box': box, 'bbox_xyxy': pixels})
    return results


def tile_origins(length, size):
    last = max(0, length - size)
    origins = list(range(0, last + 1, max(1, round(size * .8))))
    if origins[-1] != last:
        origins.append(last)
    return origins


def predict(detector, frame, mode, tile_size=960, max_person_crops=4):
    predictions = [d for d in detector.detect(frame) if d['label'] in CLASSES]
    if mode == 'full':
        return predictions
    height, width = frame.shape[:2]
    bounds = []
    if mode == 'person':
        people = [d for d in predictions if d['label'] == 'person' and d['confidence'] >= .5]
        # Spend the limited extra passes on the smallest workers first.
        people.sort(key=lambda d: (d['box'][2] - d['box'][0]) * (d['box'][3] - d['box'][1]))
        for item in people[:max_person_crops]:
            x1, y1, x2, y2 = item['box']
            dx, dy = (x2 - x1) * .2, (y2 - y1) * .2
            bounds.append((max(0, int((x1 - dx) * width)), max(0, int((y1 - dy) * height)),
                           min(width, int(np.ceil((x2 + dx) * width))),
                           min(height, int(np.ceil((y2 + dy) * height)))))
    elif mode == 'tiles':
        bounds = [(x, y, min(width, x + tile_size), min(height, y + tile_size))
                  for y in tile_origins(height, tile_size) for x in tile_origins(width, tile_size)]
        bounds = [b for b in bounds if b != (0, 0, width, height)]
    else:
        raise ValueError('Choose full, person or tiles inference')
    for window in bounds:
        predictions.extend(crop_detections(detector, frame, window))
    return merge_boxes(predictions)


def run(args):
    dataset = json.loads((args.dataset / 'dataset.json').read_text())
    truth = json.loads((args.dataset / 'ground_truth.json').read_text())['images']
    images = [i for i in dataset['images'] if truth[i['id']]['status'] == 'reviewed']
    images = select_images(images, truth, args.limit)
    if not images:
        raise ValueError('The reviewer has no reviewed images')
    frozen_truth = {}
    for image in images:
        clean = validate_truth(truth[image['id']], dataset['classes'])
        frozen_truth[image['id']] = {**clean, 'annotations': [a for a in clean['annotations'] if a['label'] in CLASSES]}
        if truth[image['id']]['image_sha256'] != image['sha256']:
            raise ValueError(f"Labels refer to another image version: {image['id']}")
    output = args.output or HERE / 'evaluation/experiments' / datetime.now(timezone.utc).strftime('crops_%Y%m%dT%H%M%S_%fZ')
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'ground_truth_used.json', frozen_truth)
    atomic_json(output / 'dataset_used.json', {**dataset, 'images': images})
    detector = Detector(args.model)
    for _ in range(3):
        detector.detect(np.zeros((detector.input_size[1], detector.input_size[0], 3), np.uint8))
    results = {mode: {} for mode in args.modes}
    for index, image in enumerate(images, 1):
        path = args.dataset / image['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != image['sha256']:
            raise ValueError(f'Source image changed: {path}')
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f'Cannot decode {path}')
        for mode in args.modes:
            started = time.perf_counter()
            detections = predict(detector, frame, mode, args.tile_size, args.max_person_crops)
            results[mode][image['id']] = {'detections': detections, 'latency_ms': (time.perf_counter() - started) * 1000}
        atomic_json(output / 'predictions.json', results)
        print(f'Compared {index}/{len(images)} images', flush=True)
    summary = {'evaluated_at_utc': utc_now(), 'images': len(images),
               'model_sha256': detector.sha256, 'tile_size': args.tile_size,
               'selection': 'Prioritize rare missing-PPE examples and spread remaining pilot samples across the dataset.' if args.limit else 'All reviewed images.',
               'max_person_crops': args.max_person_crops, 'configurations': {}}
    rows = []
    for mode, samples in results.items():
        report = evaluate_dataset({key: value['detections'] for key, value in samples.items()}, frozen_truth, CLASSES)
        latency = float(np.median([value['latency_ms'] for value in samples.values()]))
        summary['configurations'][mode] = {'per_class': report['per_class'], 'micro': report['micro'],
                                           'median_latency_ms': latency}
        folder = output / mode
        folder.mkdir()
        atomic_json(folder / 'metrics.json', report)
        write_report(report, dataset, plot_report(report, folder), folder)
        scores = ['N/A' if report['per_class'][label]['recall'] is None else f"{report['per_class'][label]['recall']:.1%}"
                  for label in CLASSES]
        rows.append(f'<tr><td><a href="{mode}/report.html">{escape(mode)}</a></td>' +
                    ''.join(f'<td>{score}</td>' for score in scores) + f'<td>{latency:.0f}</td></tr>')
    atomic_json(output / 'summary.json', summary)
    html = ('<!doctype html><meta charset="utf-8"><title>PPE crop comparison</title>'
            '<style>body{font:16px system-ui;max-width:1100px;margin:40px auto}td,th{padding:12px;text-align:left}'
            'table{border-collapse:collapse}tr{border-bottom:1px solid #ddd}</style>'
            f'<h1>PPE crop comparison</h1><p>{len(images)} human-reviewed images. Each method uses the same images.</p>'
            '<p>Limited pilots prioritize missing-PPE examples and spread the remaining samples across the dataset. '
            'Pilot scores describe this selected sample.</p>'
            '<p>Recall = correctly matched boxes / human-labelled boxes. A match requires the same class and IoU ≥ 0.5. '
            'Confidence ≥ 0.25. Open each method for precision, false positives and explained charts. '
            'Latency includes every model pass, crop conversion and duplicate suppression.</p>'
            '<p>Person crops add up to four padded workers by default. Tiles overlap by 20%. '
            'This experiment measures detection boxes. Live alert association and temporal confirmation add further conditions.</p>'
            '<table><tr><th>Method</th>' + ''.join(f'<th>{escape(c)} recall</th>' for c in CLASSES) +
            '<th>Median ms</th></tr>' + ''.join(rows) + '</table>')
    (output / 'report.html').write_text(html)
    print(output / 'report.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=HERE / 'evaluation')
    parser.add_argument('--model', type=Path, default=HERE / 'models/yolo26m-ppe-960.onnx')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--modes', nargs='+', choices=['full', 'person', 'tiles'], default=['full', 'person', 'tiles'])
    parser.add_argument('--limit', type=int)
    parser.add_argument('--tile-size', type=int, default=960)
    parser.add_argument('--max-person-crops', type=int, default=4)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0 or args.tile_size <= 0 or args.max_person_crops <= 0:
        parser.error('Image limit, tile size and person crop count must be positive')
    run(args)


if __name__ == '__main__':
    main()
