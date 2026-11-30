import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import experiment_yolo26m as experiment
from evaluate import ReviewStore


def test_ppe_selection_excludes_person_and_counts_missing_ppe():
    counts = {
        'person': {'tp': 100, 'fp': 0, 'fn': 0},
        'helmet': {'tp': 2, 'fp': 1, 'fn': 3},
        'vest': {'tp': 1, 'fp': 2, 'fn': 0},
        'no-helmet': {'tp': 0, 'fp': 0, 'fn': 1},
        'no-vest': {'tp': 0, 'fp': 1, 'fn': 0},
    }
    result = experiment.pooled_ppe({'per_class': counts})
    assert result['tp'] == 3 and result['fp'] == result['fn'] == 4
    assert result['f1'] == 6 / 14


def test_experiment_freezes_reviews_selects_resolution_and_populates_all_images(tmp_path, monkeypatch):
    source = tmp_path / 'plain.jpg'
    cv2.imwrite(str(source), np.zeros((50, 80, 3), dtype=np.uint8))
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    annotation = {'label': 'helmet', 'box': [.1, .1, .3, .3]}
    images = [{'id': name, 'path': 'plain.jpg', 'sha256': sha} for name in ('reviewed', 'draft', 'excluded')]
    truth = {'images': {name: {'status': status, 'annotations': [annotation], 'revision': 9}
                        for name, status in [('reviewed', 'reviewed'), ('draft', 'draft'), ('excluded', 'excluded')]}}
    dataset = {'classes': experiment.SHARED_CLASSES, 'images': images, 'prediction_file': 'original.json'}
    for name, value in [('dataset.json', dataset), ('ground_truth.json', truth),
                        ('original.json', {'images': {i['id']: [] for i in images}})]:
        (tmp_path / name).write_text(json.dumps(value))
    before = (tmp_path / 'ground_truth.json').read_bytes()
    calls = []

    def fake_infer(path, chosen, directory, destination, name):
        calls.append((Path(path).name, [i['id'] for i in chosen]))
        # 960 is the only medium variant that finds the reviewed helmet.
        predictions = [{**annotation, 'confidence': .9}] if '960' in str(path) else []
        result = {'model': {'name': name, 'path': str(path), 'classes': experiment.SHARED_CLASSES},
                  'images': {i['id']: {'detections': predictions, 'latency_ms': 1, 'image_sha256': sha}
                             for i in chosen}, 'latency_summary_ms': {'median': 1, 'p95': 1}, 'state': 'complete'}
        experiment.atomic_json(destination, result)
        return result

    monkeypatch.setattr(experiment, 'infer_images', fake_infer)
    monkeypatch.setattr(experiment, 'plot_report', lambda *args: [])
    monkeypatch.setattr(experiment, 'write_report', lambda *args: None)
    monkeypatch.setattr(experiment, 'write_comparison', lambda *args: None)
    experiment.experiment(SimpleNamespace(output=tmp_path, control=Path('control.onnx')))
    assert len(calls) == 6
    assert all(ids == ['reviewed'] for _, ids in calls[:5])
    assert calls[-1][1] == ['reviewed', 'draft', 'excluded']
    assert '960' in calls[-1][0]
    assert (tmp_path / 'ground_truth.json').read_bytes() == before
    folder = next((tmp_path / 'experiments').iterdir())
    summary = json.loads((folder / 'summary.json').read_text())
    assert summary['selected_medium'] == 'yolo26m_960'
    assert summary['reviewed_images'] == 1
    assert summary['state'] == 'complete'
    snapshot = ReviewStore(tmp_path).snapshot()
    assert all(i['yolo26m'] is not None for i in snapshot['images'])
    assert snapshot['images'][0]['ground_truth']['revision'] == 9
    assert snapshot['yolo26m_model']['name'] == 'YOLO26m'
