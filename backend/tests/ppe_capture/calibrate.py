"""Calibrate PPE confidence on validation data and audit single-frame app rules.

Confidence is a ranking score, not measured accuracy. Thresholds are selected
on validation images only. A separate assessment must report the frozen policy
on later images without selecting thresholds again.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

from evaluate import atomic_json, utc_now
from finetune import CLASSES, sha256, verify_dataset
from metrics import box_iou, evaluate_dataset
from model import Detector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.inference import PPE_LABELS
from app.rules import PPERule

GRID = [round(value / 100, 2) for value in range(25, 81, 5)]


def infer(dataset, model, split, output):
    manifest = verify_dataset(dataset)
    images = [i for i in manifest['images'] if i['split'] == split]
    if not images:
        raise ValueError(f'No images in split {split}')
    if output.exists():
        raise ValueError(f'Prediction file already exists: {output}')
    detector = Detector(model)
    for _ in range(3):
        detector.detect(np.zeros((960, 960, 3), np.uint8))
    predictions, latency = {}, {}
    for index, image in enumerate(images, 1):
        frame = cv2.imread(str(dataset / image['path']))
        if frame is None:
            raise ValueError(f"Cannot read {image['path']}")
        started = time.perf_counter()
        predictions[image['id']] = [d for d in detector.detect(frame) if d['label'] in CLASSES]
        latency[image['id']] = (time.perf_counter() - started) * 1000
        print(f'{model.name} {split}: {index}/{len(images)}', flush=True)
    result = {'created_at_utc': utc_now(), 'split': split,
              'dataset_sha256': sha256(dataset / 'manifest.json'), 'model_sha256': detector.sha256,
              'model_path': str(model.resolve()), 'confidence_floor': .25,
              'predictions': predictions, 'latency_ms': latency,
              'median_latency_ms': float(np.median(list(latency.values())))}
    atomic_json(output, result)
    return result


def checked_inputs(dataset, prediction_file):
    manifest = verify_dataset(dataset)
    result = json.loads(prediction_file.read_text())
    if result['dataset_sha256'] != sha256(dataset / 'manifest.json'):
        raise ValueError('Predictions belong to a different frozen dataset')
    truth = {i['id']: i['ground_truth'] for i in manifest['images'] if i['split'] == result['split']}
    if not truth or set(truth) != set(result['predictions']):
        raise ValueError('Predictions must cover exactly the requested split')
    if any(t.get('source_review_status', t['status']) != 'reviewed' for t in truth.values()):
        raise ValueError('Calibration and assessment require human-reviewed ground truth')
    return result, truth


def box_metrics(predictions, truth, thresholds):
    filtered = {key: [d for d in boxes if d['confidence'] >= thresholds[d['label']]]
                for key, boxes in predictions.items()}
    return evaluate_dataset(filtered, truth, CLASSES, confidence=0)


def select_thresholds(predictions, truth):
    curves = {label: [] for label in CLASSES}
    for threshold in GRID:
        report = evaluate_dataset(predictions, truth, CLASSES, confidence=threshold)
        for label in CLASSES:
            row = report['per_class'][label]
            # F2 gives recall twice the weight of precision for person gating.
            # Other classes use F1. Precision >= .75 is preferred for person
            # and explicit violations when validation contains such a point.
            f2 = 5 * row['tp'] / max(1, 5 * row['tp'] + 4 * row['fn'] + row['fp'])
            curves[label].append({'threshold': threshold, **row, 'f2': f2})
    thresholds = dict(PPERule.default_thresholds)
    for label, rows in curves.items():
        if rows[0]['support'] < 5 or not any(row['tp'] for row in rows):
            continue
        usable = rows
        if label in ('person', 'no-helmet', 'no-vest'):
            precise = [r for r in rows if r['tp'] and (r['precision'] or 0) >= .75]
            if precise:
                usable = precise
        metric = 'f2' if label == 'person' else 'f1'
        thresholds[label] = max(usable, key=lambda r: (r[metric] or 0, r['threshold']))['threshold']
    return thresholds, curves


def rule_metrics(predictions, truth, thresholds):
    """Score associated PPE findings before temporal confirmation and ROI filtering.

    Human boxes have no explicit person-equipment links. The app association
    rule creates those links for this diagnostic. Human people with ambiguous
    or absent PPE evidence remain unknown and are reported separately.
    """
    zone = SimpleNamespace(id=1, name='Full image', points=[[0, 0], [1, 0], [1, 1], [0, 1]])
    counts = {kind: {'tp': 0, 'fp': 0, 'fn': 0, 'unverified': 0, 'unknown_truth_people': 0}
              for kind in ('hardhat', 'safety_vest')}

    def translate(boxes, human=False):
        return [{**d, 'label': PPE_LABELS[d['label']], 'confidence': 1.0 if human else d['confidence'],
                 'track_id': index + 1 if d['label'] == 'person' else None}
                for index, d in enumerate(boxes)]

    for image_id, value in truth.items():
        gold = translate(value['annotations'], human=True)
        actual = translate(predictions[image_id])
        gold_findings = PPERule().evaluate(gold, [zone], counts)
        actual_findings = PPERule(thresholds).evaluate(actual, [zone], counts)
        gold_people = [d for d in gold if d['label'] == 'person']
        gold_by_id = {p['track_id']: p for p in gold_people}
        available, mapping = set(gold_by_id), {}
        for person in sorted((d for d in actual if d['label'] == 'person'
                              and d['confidence'] >= thresholds['person']),
                             key=lambda d: d['confidence'], reverse=True):
            iou, identity = max(((box_iou(person['box'], gold_by_id[g]['box']), g) for g in available),
                                default=(0, None))
            if iou >= .5:
                mapping[person['track_id']] = identity
                available.remove(identity)
        expected = {(f.kind, f.track_id) for f in gold_findings}
        matched = set()
        for kind in counts:
            status = 'helmet_status' if kind == 'hardhat' else 'vest_status'
            counts[kind]['unknown_truth_people'] += sum(p[status] == 'uncertain' for p in gold_people)
        for finding in actual_findings:
            gold_id = mapping.get(finding.track_id)
            key = (finding.kind, gold_id)
            row = counts[finding.kind]
            if key in expected and key not in matched:
                row['tp'] += 1
                matched.add(key)
            elif gold_id is not None and gold_by_id[gold_id][
                    'helmet_status' if finding.kind == 'hardhat' else 'vest_status'] == 'uncertain':
                row['unverified'] += 1
            else:
                row['fp'] += 1
        for kind, identity in expected - matched:
            counts[kind]['fn'] += 1
    for row in counts.values():
        tp, fp, fn = (row[k] for k in ('tp', 'fp', 'fn'))
        row.update(precision=tp / (tp + fp) if tp + fp else None,
                   recall=tp / (tp + fn) if tp + fn else None,
                   f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)
    return counts


def calibrate(dataset, predictions, output):
    result, truth = checked_inputs(dataset, predictions)
    if result['split'] != 'val':
        raise ValueError('Select thresholds on validation data only')
    thresholds, curves = select_thresholds(result['predictions'], truth)
    policy = {'created_at_utc': utc_now(), 'sha256': result['model_sha256'],
              'dataset_sha256': result['dataset_sha256'], 'split': 'val', 'images': len(truth),
              'rule_thresholds': thresholds, 'curves': curves,
              'method': 'Person F2, equipment F1. Prefer precision >= 0.75 for person and missing PPE when achievable. Ties prefer the higher threshold. Classes with fewer than five labels or no true positives keep defaults.',
              'box_metrics': box_metrics(result['predictions'], truth, thresholds)['per_class'],
              'single_frame_rule_metrics': rule_metrics(result['predictions'], truth, thresholds),
              'scope': 'Single-frame full-image diagnostic. Human person/PPE links use app association. Unknown links are unverified. Does not measure temporal alert precision or recall.'}
    atomic_json(output, policy)
    plot_curves(policy, output.with_suffix('.png'))
    return policy


def plot_curves(policy, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(18, 5), sharey=True)
    for axis, label in zip(axes, CLASSES):
        rows = policy['curves'][label]
        x = [r['threshold'] for r in rows]
        for metric in ('precision', 'recall', 'f1'):
            axis.plot(x, [r[metric] if r[metric] is not None else np.nan for r in rows], label=metric)
        axis.axvline(policy['rule_thresholds'][label], color='black', linestyle='--', label='selected')
        axis.set(title=label, xlabel='Confidence threshold', ylim=(0, 1.03))
        axis.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Validation confidence calibration · {policy['images']} human-reviewed images")
    # Metric definitions travel with this chart when copied into a notebook.
    fig.text(.03, .03, 'Precision = correct predictions / all predictions. Recall = found objects / reviewed objects. F1 balances both.\n'
             'A box is correct at same-class IoU ≥ 0.5. Dashed lines are selected on validation only. Confidence is not measured accuracy.', fontsize=10)
    fig.tight_layout(rect=(0, .13, 1, .94))
    fig.savefig(output, dpi=150)
    plt.close(fig)


def assess(dataset, prediction_file, thresholds):
    result, truth = checked_inputs(dataset, prediction_file)
    validated = PPERule(thresholds).thresholds
    boxes = box_metrics(result['predictions'], truth, validated)
    rules = rule_metrics(result['predictions'], truth, validated)
    raw = evaluate_dataset(result['predictions'], truth, CLASSES)
    return {'model_sha256': result['model_sha256'], 'model_path': result['model_path'],
            'split': result['split'], 'images': len(truth), 'rule_thresholds': validated,
            'box_metrics': boxes['per_class'], 'macro': boxes['macro'], 'micro': boxes['micro'],
            'raw_confidence_025_box_metrics': raw['per_class'],
            'single_frame_rule_metrics': rules,
            'missing_ppe_mean_f1': float(np.mean([r['f1'] or 0 for r in rules.values()])),
            'median_latency_ms': result['median_latency_ms']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    inference = commands.add_parser('infer')
    inference.add_argument('--dataset', type=Path, required=True)
    inference.add_argument('--model', type=Path, required=True)
    inference.add_argument('--split', choices=['val', 'test'], required=True)
    inference.add_argument('--output', type=Path, required=True)
    calibration = commands.add_parser('calibrate')
    calibration.add_argument('--dataset', type=Path, required=True)
    calibration.add_argument('--predictions', type=Path, required=True)
    calibration.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path to preserve earlier experiment results')
    if args.command == 'infer':
        infer(args.dataset, args.model, args.split, args.output)
    else:
        calibrate(args.dataset, args.predictions, args.output)


if __name__ == '__main__':
    main()
