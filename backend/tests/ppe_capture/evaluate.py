"""Prepare, review and evaluate captured PPE images using human-corrected boxes."""
import argparse
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import threading
from urllib.parse import urlparse
import uuid

import cv2

from model import Detector

HERE = Path(__file__).resolve().parent


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def dataset_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.dataset.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('This dataset is already being prepared or reviewed. Stop that process first.') from error
        yield


def validate_truth(value, classes):
    if not isinstance(value, dict) or value.get('status') not in ('draft', 'reviewed', 'excluded'):
        raise ValueError('Choose draft, reviewed or excluded status')
    annotations = value.get('annotations')
    if not isinstance(annotations, list):
        raise ValueError('Annotations must be a list')
    clean = []
    for item in annotations:
        if not isinstance(item, dict) or item.get('label') not in classes:
            raise ValueError('Each box needs a known class')
        box = item.get('box')
        if not isinstance(box, list) or len(box) != 4 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1
            for v in box
        ) or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError('Boxes need normalized [left, top, right, bottom] coordinates with positive area')
        clean.append({'label': item['label'], 'box': box})
    notes = value.get('notes', '')
    if not isinstance(notes, str):
        raise ValueError('Notes must be text')
    return {'status': value['status'], 'annotations': clean, 'notes': notes}


def prepare(args):
    output = args.output.resolve()
    with dataset_lock(output):
        existing = {}
        truth_path = output / 'ground_truth.json'
        if truth_path.exists():
            existing = json.loads(truth_path.read_text())['images']
        sources = sorted({p.resolve() for root in args.runs for p in root.rglob('labels.json')
                          if not any(part.startswith('.') for part in p.relative_to(root).parts)})
        if not sources:
            raise ValueError('No captured labels.json files found in the selected run folders')
        detector = Detector(args.model, confidence=args.confidence)
        images, predictions = [], {}
        truth = dict(existing)
        for index, path in enumerate(sources, 1):
            record = json.loads(path.read_text())
            plain = (path.parent / record['image']['plain']).resolve()
            frame = cv2.imread(str(plain))
            if frame is None:
                raise ValueError(f'Could not read source image {plain}')
            # Identity includes the capture path, so duplicate-looking frames from
            # distinct times remain distinct examples for review.
            image_id = hashlib.sha256(str(path).encode()).hexdigest()[:24]
            sha256 = hashlib.sha256(plain.read_bytes()).hexdigest()
            predicted = detector.detect(frame)
            predictions[image_id] = predicted
            height, width = frame.shape[:2]
            images.append({
                'id': image_id, 'path': os.path.relpath(plain, output), 'sha256': sha256,
                'capture_metadata': os.path.relpath(path, output),
                'run_id': path.parents[2].name, 'camera_id': record['camera_id'],
                'captured_at_utc': record.get('captured_at_utc'),
                'captured_at_singapore': record.get('captured_at_singapore'),
                'width': width, 'height': height,
            })
            if image_id in truth:
                if truth[image_id].get('image_sha256') != sha256:
                    raise ValueError(f'Image changed since annotation. Use a new output folder for {plain}')
                validate_truth(truth[image_id], detector.labels)
            else:
                saved_truth = record.get('ground_truth', {})
                if saved_truth.get('status') in ('labelled', 'reviewed'):
                    seed = {'status': 'reviewed', 'annotations': saved_truth['annotations'],
                            'notes': saved_truth.get('notes', '')}
                    seed = validate_truth(seed, detector.labels)
                    origin = 'existing human labels'
                else:
                    seed = {'status': 'draft', 'annotations': [
                        {'label': d['label'], 'box': d['box']} for d in predicted
                    ], 'notes': saved_truth.get('notes', '')}
                    origin = 'model predictions requiring human review'
                truth[image_id] = {**seed, 'revision': 0, 'updated_at_utc': utc_now(),
                                   'image_sha256': sha256, 'seed_origin': origin}
            if index % 20 == 0 or index == len(sources):
                print(f'Processed {index}/{len(sources)} images', flush=True)
        prepared_at = utc_now()
        generation = uuid.uuid4().hex
        # Each manifest names immutable predictions from this prepare operation.
        prediction_name = f'predictions_{generation}.json'
        atomic_json(output / prediction_name, {'prepared_at_utc': prepared_at, 'images': predictions})
        atomic_json(truth_path, {'schema_version': 1, 'images': truth})
        atomic_json(output / 'dataset.json', {
            'schema_version': 1, 'prepared_at_utc': prepared_at, 'classes': detector.labels,
            'prediction_file': prediction_name, 'images': images,
            'model': {'path': str(detector.path), 'sha256': detector.sha256,
                      'confidence': args.confidence, 'model_labels': detector.model_labels,
                      'input_size': detector.input_size},
        })
        reviewed = sum(truth[image['id']]['status'] == 'reviewed' for image in images)
        print(f'Prepared {len(images)} images. Human-reviewed images {reviewed}. Dataset {output}')


class ReviewStore:
    def __init__(self, directory):
        self.directory = directory
        self.dataset = json.loads((directory / 'dataset.json').read_text())
        self.images = {item['id']: item for item in self.dataset['images']}
        self.predictions = json.loads((directory / self.dataset['prediction_file']).read_text())['images']
        self.truth_path = directory / 'ground_truth.json'
        self.truth = json.loads(self.truth_path.read_text())
        self.lock = threading.Lock()

    def snapshot(self):
        comparisons = {}
        for name in ('yolo26s', 'yolo26m'):
            path = self.directory / f'{name}_predictions.json'
            comparisons[name] = json.loads(path.read_text()) if path.exists() else {}

        def comparison_for(image, name):
            result = comparisons[name].get('images', {}).get(image['id'])
            if result and result.get('image_sha256') == image['sha256']:
                return result
            return None

        with self.lock:
            return {'classes': self.dataset['classes'],
                    'yolo26s_model': comparisons['yolo26s'].get('model'),
                    'yolo26m_model': comparisons['yolo26m'].get('model'), 'images': [
                {**image, 'image_url': '/images/' + image['id'],
                 'predictions': self.predictions[image['id']],
                 'yolo26s': comparison_for(image, 'yolo26s'),
                 'yolo26m': comparison_for(image, 'yolo26m'),
                 'ground_truth': self.truth['images'][image['id']]}
                for image in self.dataset['images']
            ]}

    def save(self, image_id, value):
        if image_id not in self.images:
            raise KeyError(image_id)
        clean = validate_truth(value, self.dataset['classes'])
        with self.lock:
            previous = self.truth['images'][image_id]
            if value.get('revision') != previous['revision']:
                raise FileExistsError('Labels were changed in another tab. Reload before editing.')
            current = {**previous, **clean, 'revision': previous['revision'] + 1, 'updated_at_utc': utc_now()}
            updated = {**self.truth, 'images': {**self.truth['images'], image_id: current}}
            atomic_json(self.truth_path, updated)
            self.truth = updated
            return current


def review(args):
    directory = args.output.resolve()
    with dataset_lock(directory):
        store = ReviewStore(directory)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send(self, status, data, content_type='application/json'):
                body = json.dumps(data).encode() if content_type == 'application/json' else data
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = urlparse(self.path).path
                try:
                    if path == '/':
                        self.send(200, (HERE / 'review.html').read_bytes(), 'text/html; charset=utf-8')
                    elif path == '/api/dataset':
                        self.send(200, store.snapshot())
                    elif path.startswith('/images/'):
                        item = store.images[path.removeprefix('/images/')]
                        self.send(200, (directory / item['path']).read_bytes(), 'image/jpeg')
                    elif path.startswith('/experiments/'):
                        report_root = (directory / 'experiments').resolve()
                        file = (report_root / path.removeprefix('/experiments/')).resolve()
                        if not file.is_relative_to(report_root) or file.suffix not in ('.html', '.png'):
                            self.send(404, {'error': 'Report not found'})
                            return
                        content_type = 'image/png' if file.suffix == '.png' else 'text/html; charset=utf-8'
                        self.send(200, file.read_bytes(), content_type)
                    else:
                        self.send(404, {'error': 'Not found'})
                except (KeyError, FileNotFoundError):
                    self.send(404, {'error': 'Image not found'})

            def do_POST(self):
                origin = self.headers.get('Origin')
                if origin and origin not in (f'http://127.0.0.1:{args.port}', f'http://localhost:{args.port}'):
                    self.send(403, {'error': 'Open the reviewer on localhost'})
                    return
                path = urlparse(self.path).path
                if not path.startswith('/api/labels/'):
                    self.send(404, {'error': 'Not found'})
                    return
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 2_000_000:
                        raise ValueError('Invalid annotation payload size')
                    value = json.loads(self.rfile.read(length))
                    self.send(200, store.save(path.removeprefix('/api/labels/'), value))
                except FileExistsError as error:
                    self.send(409, {'error': str(error)})
                except (ValueError, TypeError) as error:
                    self.send(400, {'error': str(error)})
                except KeyError:
                    self.send(404, {'error': 'Unknown image'})
                except OSError:
                    self.send(500, {'error': 'Could not save labels to disk. Your edits remain in this tab.'})

        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
        server.daemon_threads = True
        print(f'Reviewer http://127.0.0.1:{args.port} — {len(store.images)} images', flush=True)
        print(f'Corrections save to {store.truth_path}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


def evaluate(args):
    from metrics import evaluate_dataset, plot_report

    directory = args.output.resolve()
    dataset = json.loads((directory / 'dataset.json').read_text())
    if args.confidence < dataset['model']['confidence']:
        raise ValueError('Evaluation confidence must be at least the prepare confidence. Prepare again at a lower threshold.')
    predictions = json.loads((directory / dataset['prediction_file']).read_text())['images']
    truth = json.loads((directory / 'ground_truth.json').read_text())
    current_truth = {}
    for image in dataset['images']:
        image_id = image['id']
        value = truth['images'][image_id]
        current_truth[image_id] = validate_truth(value, dataset['classes'])
        if value['status'] == 'reviewed':
            path = directory / image['path']
            if hashlib.sha256(path.read_bytes()).hexdigest() != image['sha256']:
                raise ValueError(f'Image changed after predictions were made: {path}')
    report = evaluate_dataset(predictions, current_truth, dataset['classes'], args.confidence, args.iou)
    destination = directory / 'reports' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    destination.mkdir(parents=True)
    report['model'] = dataset['model']
    report['prepared_at_utc'] = dataset['prepared_at_utc']
    report['evaluated_at_utc'] = utc_now()
    report['dataset_scope'] = 'Captured person-in-ROI frames; full-image object detection on human-reviewed examples.'
    atomic_json(destination / 'metrics.json', report)
    # Freeze the exact reviewed labels and image IDs used for this report.
    atomic_json(destination / 'ground_truth_used.json', current_truth)
    charts = plot_report(report, destination)
    write_report(report, dataset, charts, destination)
    print(f'Evaluation saved to {destination / "report.html"}')


def write_report(report, dataset, charts, destination):
    columns = ['tp', 'fp', 'fn', 'support', 'predicted_boxes', 'precision', 'recall', 'f1', 'mean_matched_iou']
    with (destination / 'per_class.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['class'] + columns)
        writer.writeheader()
        for label, row in report['per_class'].items():
            writer.writerow({'class': label, **row})
    image_lookup = {item['id']: item for item in dataset['images']}
    with (destination / 'per_image.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            'image_id', 'run_id', 'camera_id', 'captured_at_singapore', 'tp', 'fp', 'fn', 'support', 'predicted_boxes'])
        writer.writeheader()
        for image_id, row in report['per_image'].items():
            item = image_lookup[image_id]
            writer.writerow({'image_id': image_id, **{k: item[k] for k in (
                'run_id', 'camera_id', 'captured_at_singapore')}, **row})

    def display(value):
        return 'N/A' if value is None else f'{value:.3f}' if isinstance(value, float) else str(value)

    coverage = report['coverage']
    rows = ''.join('<tr><th>' + escape(label) + '</th>' + ''.join(
        '<td>' + display(row[column]) + '</td>' for column in columns) + '</tr>'
        for label, row in report['per_class'].items())
    definitions = ''.join('<p><strong>' + escape(key.replace('_', ' ')) + '</strong> — ' + escape(value) + '</p>'
                          for key, value in report['definitions'].items())
    figures = ''.join('<figure><img src="' + escape(name) + '" alt="' + escape(name.replace('_', ' ')) + '"></figure>'
                      for name in charts)
    summary = report['micro']
    scope = escape(report.get('dataset_scope', 'Reviewed captures. Review every relevant object in each included image, '
                              'including model misses. Nearby snapshots can show the same people and scene repeatedly.'))
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>PPE evaluation</title>
<style>body{{font:16px system-ui,sans-serif;color:#162338;background:#f5f7fa;max-width:1250px;margin:40px auto;padding:0 24px}}
table{{border-collapse:collapse;width:100%;background:white}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #d9e0e8}}
figure{{margin:28px 0}}img{{max-width:100%;background:white}}p{{line-height:1.6}}.scroll{{overflow:auto}}</style>
<h1>PPE evaluation</h1><p>{coverage['reviewed_images']} reviewed images of {coverage['total_images']} total.
{coverage['draft_images']} drafts and {coverage['excluded_images']} excluded images.</p>
<p>Confidence threshold {report['thresholds']['confidence']:g}. Matching IoU threshold {report['thresholds']['iou']:g}.
Micro precision {display(summary['precision'])}, recall {display(summary['recall'])}, F1 {display(summary['f1'])}.</p>
<p>{scope}</p>
<div class="scroll"><table><thead><tr><th>Class</th>{''.join('<th>'+escape(c.replace('_',' '))+'</th>' for c in columns)}</tr></thead>
<tbody>{rows}</tbody></table></div>{figures}<h2>Metric definitions</h2>{definitions}
<p>Machine-readable results are saved beside this report in metrics.json, per_class.csv and per_image.csv.</p></html>'''
    (destination / 'report.html').write_text(html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    for name, function in [('prepare', prepare), ('review', review), ('evaluate', evaluate)]:
        command = subparsers.add_parser(name)
        command.add_argument('--output', type=Path, default=HERE / 'evaluation')
        command.set_defaults(function=function)
        if name == 'prepare':
            command.add_argument('--runs', type=Path, nargs='+', default=[HERE / 'runs'])
            command.add_argument('--model', type=Path, default=HERE / 'models/ppe.onnx')
            command.add_argument('--confidence', type=float, default=.25)
        if name == 'review':
            command.add_argument('--port', type=int, default=8765)
        if name == 'evaluate':
            command.add_argument('--confidence', type=float, default=.25)
            command.add_argument('--iou', type=float, default=.5)
    args = parser.parse_args()
    try:
        args.function(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
