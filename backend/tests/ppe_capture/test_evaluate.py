import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import evaluate


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    sample = tmp_path / 'runs' / 'run_a' / 'camera_1' / 'sample'
    sample.mkdir(parents=True)
    cv2.imwrite(str(sample / 'plain.jpg'), np.zeros((40, 60, 3), dtype=np.uint8))
    (sample / 'labels.json').write_text(json.dumps({
        'image': {'plain': 'plain.jpg'}, 'camera_id': 'camera_1',
        'captured_at_utc': '2026-11-26T00:00:00+00:00',
        'captured_at_singapore': '2026-11-26T08:00:00+08:00',
    }))

    class FakeDetector:
        labels = ['person', 'helmet']
        model_labels = labels
        path = Path('fake.onnx')
        sha256 = 'fixture'
        input_size = (40, 60)

        def __init__(self, *args, **kwargs):
            pass

        def detect(self, frame):
            return [{'label': 'person', 'box': [.1, .1, .8, .9], 'confidence': .8}]

    monkeypatch.setattr(evaluate, 'Detector', FakeDetector)
    args = SimpleNamespace(output=tmp_path / 'evaluation', runs=[tmp_path / 'runs'],
                           model=Path('fake.onnx'), confidence=.25)
    evaluate.prepare(args)
    return args


def test_prepare_preserves_corrected_boxes_and_review_status(prepared):
    store = evaluate.ReviewStore(prepared.output)
    image_id = next(iter(store.images))
    value = store.truth['images'][image_id]
    corrected = {'status': 'reviewed', 'annotations': [{'label': 'helmet', 'box': [.2, .2, .3, .3]}],
                 'notes': 'Corrected class and box', 'revision': value['revision']}
    saved = store.save(image_id, corrected)
    evaluate.prepare(prepared)
    reloaded = evaluate.ReviewStore(prepared.output)
    assert reloaded.truth['images'][image_id] == saved
    assert reloaded.predictions[image_id][0]['label'] == 'person'


def test_stale_and_invalid_edits_do_not_overwrite_saved_labels(prepared):
    store = evaluate.ReviewStore(prepared.output)
    image_id = next(iter(store.images))
    value = store.truth['images'][image_id]
    saved = store.save(image_id, {**value, 'status': 'reviewed'})
    with pytest.raises(FileExistsError):
        store.save(image_id, {**value, 'annotations': []})
    with pytest.raises(ValueError):
        store.save(image_id, {**saved, 'annotations': [{'label': 'person', 'box': [0, 0, 2, 1]}]})
    assert json.loads(store.truth_path.read_text())['images'][image_id] == saved


def test_preparation_refuses_changed_image_after_review(prepared):
    store = evaluate.ReviewStore(prepared.output)
    item = next(iter(store.images.values()))
    cv2.imwrite(str(prepared.output / item['path']), np.ones((40, 60, 3), dtype=np.uint8) * 200)
    previous = (prepared.output / 'ground_truth.json').read_bytes()
    with pytest.raises(ValueError, match='Image changed'):
        evaluate.prepare(prepared)
    assert (prepared.output / 'ground_truth.json').read_bytes() == previous


def test_drafts_cannot_produce_metrics(prepared):
    with pytest.raises(ValueError, match='No reviewed images'):
        evaluate.evaluate(SimpleNamespace(output=prepared.output, confidence=.25, iou=.5))
    assert not (prepared.output / 'reports').exists()


def test_reviewed_fixture_generates_explained_report(prepared):
    store = evaluate.ReviewStore(prepared.output)
    image_id = next(iter(store.images))
    store.save(image_id, {**store.truth['images'][image_id], 'status': 'reviewed'})
    evaluate.evaluate(SimpleNamespace(output=prepared.output, confidence=.25, iou=.5))
    report_dir = next((prepared.output / 'reports').iterdir())
    report = json.loads((report_dir / 'metrics.json').read_text())
    assert report['micro']['tp'] == 1
    assert report['micro']['fp'] == report['micro']['fn'] == 0
    assert 'Precision' in (report_dir / 'report.html').read_text() or 'precision' in (report_dir / 'report.html').read_text()
    for name in ['per_class.csv', 'per_image.csv', 'per_class_metrics.png', 'object_counts.png',
                 'confidence_distribution.png', 'ground_truth_used.json']:
        assert (report_dir / name).stat().st_size > 0
