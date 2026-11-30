"""Compare PPE YOLO26 checkpoints and resolutions on a frozen reviewed dataset."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
from html import escape
import json
from pathlib import Path
import time

import cv2
import numpy as np

from evaluate import atomic_json, utc_now, write_report
from metrics import evaluate_dataset, plot_report
from model import Detector

HERE = Path(__file__).resolve().parent
SHARED_CLASSES = ['person', 'helmet', 'no-helmet', 'vest', 'no-vest']
PPE_CLASSES = SHARED_CLASSES[1:]


def pooled_ppe(report):
    totals = {key: sum(report['per_class'][label][key] for label in PPE_CLASSES)
              for key in ('tp', 'fp', 'fn')}
    tp, fp, fn = (totals[key] for key in ('tp', 'fp', 'fn'))
    return {**totals, 'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def infer_images(model_path, images, directory, destination, name):
    detector = Detector(model_path, confidence=.25)
    provenance = json.loads(detector.path.with_suffix('.json').read_text())
    if provenance.get('sha256') != detector.sha256:
        raise ValueError(f'Model checksum does not match provenance for {model_path}')
    if not set(SHARED_CLASSES).issubset(detector.labels):
        raise ValueError(f'Model lacks a shared PPE class: {detector.labels}')
    width, height = detector.input_size
    for _ in range(3):
        detector.detect(np.zeros((height, width, 3), dtype=np.uint8))
    results = {
        'state': 'running', 'started_at_utc': utc_now(), 'images': {},
        'model': {'name': name, 'path': str(detector.path), 'sha256': detector.sha256,
                  'classes': detector.labels, 'model_labels': detector.model_labels,
                  'input_size': detector.input_size, 'confidence': .25, 'nms_iou': .45,
                  'device': 'CPUExecutionProvider', 'cpu_intra_op_threads': 2, 'warmup_calls': 3,
                  'latency_definition': 'Warmed wall-clock detect call including preprocessing, ONNX inference, '
                                        'NMS and box conversion. Excludes image reading, model loading and result writing.',
                  'provenance': provenance},
    }
    for index, image in enumerate(images, 1):
        path = directory / image['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != image['sha256']:
            raise ValueError(f'Source image changed: {path}')
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f'Cannot decode {path}')
        started = time.perf_counter()
        predictions = detector.detect(frame)
        latency = (time.perf_counter() - started) * 1000
        results['images'][image['id']] = {
            'detections': predictions, 'latency_ms': latency,
            'image_sha256': image['sha256'], 'predicted_at_utc': utc_now(),
        }
        if index % 10 == 0 or index == len(images):
            atomic_json(destination, results)
            print(f'{name} {width}px — {index}/{len(images)} images, last call {latency:.1f} ms', flush=True)
    latencies = [value['latency_ms'] for value in results['images'].values()]
    results['latency_summary_ms'] = {
        'median': float(np.median(latencies)), 'mean': float(np.mean(latencies)),
        'p95': float(np.percentile(latencies, 95)),
    }
    results['state'] = 'complete'
    results['completed_at_utc'] = utc_now()
    atomic_json(destination, results)
    return results


def summarize(name, results, truth, destination, dataset):
    predictions = {key: [p for p in value['detections'] if p['label'] in SHARED_CLASSES]
                   for key, value in results['images'].items()}
    report = evaluate_dataset(predictions, truth, SHARED_CLASSES, .25, .5)
    report['model'] = results['model']
    report['evaluated_at_utc'] = utc_now()
    report['dataset_scope'] = 'Frozen reviewed capture images. Scores cover the five classes shared by all checkpoints.'
    destination.mkdir(exist_ok=True)
    atomic_json(destination / 'metrics.json', report)
    charts = plot_report(report, destination)
    write_report(report, dataset, charts, destination)
    return {'configuration': name, 'model': results['model'], 'coverage': report['coverage'],
            'per_class': report['per_class'], 'ppe': pooled_ppe(report),
            'latency_summary_ms': results['latency_summary_ms']}


def write_comparison(directory, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = summary['configurations']
    names = [row['configuration'].replace('_', ' ') for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    positions = np.arange(len(rows))
    for offset, label, color in [(-.18, 'helmet', '#2563eb'), (.18, 'vest', '#00896b')]:
        values = [row['per_class'][label]['recall'] for row in rows]
        axes[0].barh(positions + offset, [v or 0 for v in values], height=.32, label=label, color=color)
        for y, value in zip(positions + offset, values):
            axes[0].text((value or 0) + .015, y, 'N/A' if value is None else f'{value:.1%}', va='center', fontsize=9)
    axes[0].set_yticks(positions, names)
    axes[0].set_xlim(0, 1.15)
    axes[0].invert_yaxis()
    axes[0].set_title('Recall of reviewed objects')
    axes[0].legend(frameon=False)
    values = [row['ppe']['f1'] for row in rows]
    axes[1].barh(positions, [v or 0 for v in values], color='#6e54a3')
    for y, value in zip(positions, values):
        axes[1].text((value or 0) + .015, y, 'N/A' if value is None else f'{value:.3f}', va='center', fontsize=9)
    axes[1].set_yticks(positions, names)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.15)
    axes[1].set_title('Pooled PPE F1, excluding person')
    for axis in axes:
        axis.grid(axis='x', alpha=.2)
        axis.set_axisbelow(True)
    # The explanation travels with the exported chart and states matching and
    # selection rules so resolution sweeps are interpreted as validation.
    fig.suptitle(f"YOLO26 resolution experiment · {summary['reviewed_images']} reviewed images", fontsize=14)
    fig.text(.03, .04, 'Recall = TP / (TP + FN). F1 = 2TP / (2TP + FP + FN). Match the same class with IoU ≥ 0.5.\n'
             'Confidence ≥ 0.25; NMS IoU 0.45. PPE F1 pools helmet, no-helmet, vest and no-vest.\n'
             'This resolution sweep selects on these reviewed images. A separate camera-session holdout is needed for final accuracy.', fontsize=10)
    fig.subplots_adjust(left=.16, right=.97, bottom=.23, top=.88, wspace=.6)
    fig.savefig(directory / 'comparison.png', dpi=160)
    plt.close(fig)

    def number(value):
        return 'N/A' if value is None else f'{value:.3f}'

    def percent(value):
        return 'N/A' if value is None else f'{value:.1%}'

    table = ''
    for row in rows:
        table += ('<tr><th>' + escape(row['configuration']) + '</th><td>' +
                  percent(row['per_class']['helmet']['recall']) + '</td><td>' +
                  percent(row['per_class']['vest']['recall']) + '</td><td>' +
                  number(row['ppe']['precision']) + '</td><td>' + number(row['ppe']['recall']) + '</td><td>' +
                  number(row['ppe']['f1']) + '</td><td>' + f"{row['latency_summary_ms']['median']:.1f}" + '</td></tr>')
    links = ''.join('<li><a href="' + escape(row['configuration']) + '/report.html">' + escape(row['configuration']) +
                    ' detailed metrics</a></li>' for row in rows)
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>YOLO26m experiment</title>
<style>body{{font:16px system-ui;max-width:1250px;margin:40px auto;padding:0 24px;color:#17253b}}p{{line-height:1.6}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #ddd}}img{{width:100%}}</style>
<h1>YOLO26m resolution experiment</h1><p>{summary['reviewed_images']} reviewed images. Confidence 0.25, matching IoU 0.5,
class-aware NMS IoU 0.45. Every inference uses square letterboxing and FP32 ONNX Runtime CPU with two intra-op threads.</p>
<p>The original YOLO26s checkpoint and the new publisher checkpoints use different training data. The publisher YOLO26s
provides an additional comparison from the YOLO26m source. These results compare checkpoints and resolutions.</p>
<table><thead><tr><th>Configuration</th><th>Helmet recall</th><th>Vest recall</th><th>PPE precision</th><th>PPE recall</th>
<th>PPE F1</th><th>Median call ms</th></tr></thead><tbody>{table}</tbody></table>
<img src="comparison.png" alt="Recall and PPE F1 comparison"><p>The best YOLO26m resolution by pooled PPE F1 is
<strong>{escape(summary['selected_medium'])}</strong>. This selection uses the reviewed images and needs validation
on a separate camera-session holdout. Missing-footwear classes are unsupported by these YOLO26 checkpoints.</p>
<p>Latency covers a warmed model call including preprocessing, inference and postprocessing. Disk image reads, model
initialization and three warmup calls are excluded. All checkpoints are timed again during this experiment.</p>
<p>False positives and misses are counted per object box. Draft and excluded images do not contribute. Frozen labels,
model provenance, per-image results and summaries are saved alongside this report.</p><ul>{links}</ul></html>'''
    (directory / 'report.html').write_text(html)


def experiment(args):
    directory = args.output.resolve()
    with (directory / '.yolo26m-experiment.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('A YOLO26m experiment is already running') from error
        dataset = json.loads((directory / 'dataset.json').read_text())
        raw_truth = json.loads((directory / 'ground_truth.json').read_text())
        images = [image for image in dataset['images'] if raw_truth['images'][image['id']]['status'] == 'reviewed']
        if not images:
            raise ValueError('Mark some images reviewed first')
        truth = {image['id']: {**raw_truth['images'][image['id']], 'annotations': [
            a for a in raw_truth['images'][image['id']]['annotations'] if a['label'] in SHARED_CLASSES
        ]} for image in images}
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        destination = directory / 'experiments' / ('yolo26m_' + stamp)
        destination.mkdir(parents=True)
        atomic_json(destination / 'ground_truth_snapshot.json', raw_truth)
        atomic_json(destination / 'dataset_snapshot.json', dataset)
        summary = {'started_at_utc': utc_now(), 'reviewed_images': len(images), 'classes': SHARED_CLASSES,
                   'configurations': [], 'state': 'running'}
        baseline_dir = destination / 'original_yolo26s_640'
        baseline_dir.mkdir()
        baseline = infer_images(HERE / 'models/yolo26s-ppe.onnx', images, directory,
                                baseline_dir / 'predictions.json', 'Original YOLO26s')
        row = summarize('original_yolo26s_640', baseline, truth, baseline_dir, dataset)
        summary['configurations'].append(row)
        atomic_json(baseline_dir / 'predictions.json', baseline)
        configurations = [('publisher_yolo26s_640', args.control, 'Publisher YOLO26s')]
        configurations += [(f'yolo26m_{size}', HERE / f'models/yolo26m-ppe-{size}.onnx', 'YOLO26m')
                           for size in (640, 960, 1280)]
        for name, model_path, model_name in configurations:
            subdirectory = destination / name
            subdirectory.mkdir()
            results = infer_images(model_path, images, directory, subdirectory / 'predictions.json', model_name)
            summary['configurations'].append(summarize(name, results, truth, subdirectory, dataset))
            atomic_json(destination / 'summary.json', summary)
        medium_rows = [row for row in summary['configurations'] if row['configuration'].startswith('yolo26m_')]
        winner = max(medium_rows, key=lambda row: (row['ppe']['f1'] or 0, -row['latency_summary_ms']['median']))
        summary['selected_medium'] = winner['configuration']
        summary['selection_rule'] = 'Highest pooled PPE F1 on these reviewed images, then lower median call latency.'
        write_comparison(destination, summary)
        print(f'Best medium resolution {summary["selected_medium"]}. Running it on all {len(dataset["images"])} review images.', flush=True)
        compared = infer_images(Path(winner['model']['path']), dataset['images'], directory,
                                destination / 'selected_medium_predictions.json', 'YOLO26m')
        compared['selection_report'] = str(destination / 'report.html')
        # Publish only complete results. Human corrections remain managed by the reviewer.
        atomic_json(directory / 'yolo26m_predictions.json', compared)
        summary['state'] = 'complete'
        summary['completed_at_utc'] = utc_now()
        summary['comparison_images'] = len(compared['images'])
        atomic_json(destination / 'summary.json', summary)
        print(f'Experiment report {destination / "report.html"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'evaluation')
    parser.add_argument('--control', type=Path, default=HERE / 'models/yolo26s-yihong.onnx')
    args = parser.parse_args()
    try:
        experiment(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
