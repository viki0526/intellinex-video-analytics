import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import compare_yolo26s
from evaluate import ReviewStore


@pytest.fixture
def comparison_dataset(tmp_path, monkeypatch):
    image_path = tmp_path / 'plain.jpg'
    cv2.imwrite(str(image_path), np.zeros((30, 50, 3), dtype=np.uint8))
    sha256 = hashlib.sha256(image_path.read_bytes()).hexdigest()
    original = [{'label': 'person', 'box': [.1, .1, .9, .9], 'confidence': .5}]
    truth = {'images': {'image1': {'status': 'reviewed', 'revision': 7,
                                  'annotations': [{'label': 'helmet', 'box': [.1, .1, .3, .3]}],
                                  'notes': 'Manual corrections', 'image_sha256': sha256}}}
    for name, value in {
        'dataset.json': {'classes': ['person', 'helmet', 'shoes'], 'prediction_file': 'original.json',
                         'images': [{'id': 'image1', 'path': 'plain.jpg', 'sha256': sha256}]},
        'ground_truth.json': truth, 'original.json': {'images': {'image1': original}},
        'model.json': {'architecture': 'YOLO26s', 'sha256': 'verified-model'},
    }.items():
        (tmp_path / name).write_text(json.dumps(value))
    calls = []

    class FakeDetector:
        input_size = (32, 32)
        path = tmp_path / 'model.onnx'
        sha256 = 'verified-model'
        labels = ['person', 'helmet']
        model_labels = labels

        def __init__(self, *args, **kwargs):
            pass

        def detect(self, frame):
            calls.append(frame.shape)
            return [{'label': 'helmet', 'box': [.1, .1, .3, .3], 'confidence': .8}]

    monkeypatch.setattr(compare_yolo26s, 'Detector', FakeDetector)
    return tmp_path, calls, image_path


def test_comparison_preserves_human_labels_and_original_predictions(comparison_dataset):
    directory, calls, _ = comparison_dataset
    originals = {name: (directory / name).read_bytes() for name in (
        'ground_truth.json', 'dataset.json', 'original.json')}
    report = compare_yolo26s.predict_dataset(directory, Path('unused'))
    assert calls == [(32, 32, 3)] * 3 + [(30, 50, 3)]
    assert report['state'] == 'complete'
    assert report['images']['image1']['latency_ms'] >= 0
    assert report['model']['unsupported_review_classes'] == ['shoes']
    for name, value in originals.items():
        assert (directory / name).read_bytes() == value
    snapshot = ReviewStore(directory).snapshot()
    assert snapshot['images'][0]['ground_truth']['revision'] == 7
    assert snapshot['images'][0]['predictions'][0]['label'] == 'person'
    assert snapshot['images'][0]['yolo26s']['detections'][0]['label'] == 'helmet'


def test_reviewer_reads_new_results_and_rejects_mismatched_image_results(comparison_dataset):
    directory, _, _ = comparison_dataset
    store = ReviewStore(directory)
    assert store.snapshot()['images'][0]['yolo26s'] is None
    report = compare_yolo26s.predict_dataset(directory, Path('unused'))
    assert store.snapshot()['images'][0]['yolo26s'] is not None
    report['images']['image1']['image_sha256'] = 'a-different-image'
    (directory / 'yolo26s_predictions.json').write_text(json.dumps(report))
    assert store.snapshot()['images'][0]['yolo26s'] is None


def test_changed_source_is_rejected_before_inference(comparison_dataset):
    directory, calls, image_path = comparison_dataset
    cv2.imwrite(str(image_path), np.ones((30, 50, 3), dtype=np.uint8) * 220)
    with pytest.raises(ValueError, match='Source image has changed'):
        compare_yolo26s.predict_dataset(directory, Path('unused'))
    assert len(calls) == 3
    report = json.loads((directory / 'yolo26s_predictions.json').read_text())
    assert report['state'] == 'error'
    assert report['images'] == {}
