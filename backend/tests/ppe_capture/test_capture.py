from datetime import datetime, timezone
import json
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import capture


ROI = {'id': 'left_half', 'points': [[0, 0], [.5, 0], [.5, 1], [0, 1]]}
CAMERA = {'id': 'test_camera', 'rtsp_url': 'rtsp://localhost/example', 'rois': [ROI]}
CONFIG = {'interval_seconds': .001, 'person_confidence': .35}
FRAME = np.full((120, 200, 3), (20, 40, 60), dtype=np.uint8)


def detection(label, index=0, center=.25, confidence=.9):
    box = [center - .1, .1, center + .1, .8]
    return {
        'id': index, 'class_id': index, 'label': label, 'model_label': label,
        'confidence': confidence, 'box': box,
        'bbox_xyxy': [box[0] * 200, box[1] * 120, box[2] * 200, box[3] * 120],
    }


def install_reader(monkeypatch, responses):
    opened = []

    class Reader:
        frame_index = 5

        def __init__(self, source, stop):
            self.response = responses[len(opened)]
            self.closed = False
            opened.append(self)

        def read(self):
            return self.response

        def close(self):
            self.closed = True

    monkeypatch.setattr(capture, 'VideoSource', lambda source: source)
    monkeypatch.setattr(capture, 'LiveFrameReader', Reader)
    return opened


@pytest.mark.parametrize('detections', [
    [], [detection('helmet')], [detection('person', center=.8)],
    [detection('person', confidence=.34)],
])
def test_worker_saves_nothing_without_qualifying_person(tmp_path, monkeypatch, detections):
    stop = threading.Event()
    opened = install_reader(monkeypatch, [(True, FRAME, 1)])

    def detect(frame):
        stop.set()
        return detections

    capture.camera_loop(CAMERA, CONFIG, tmp_path, SimpleNamespace(detect=detect), threading.Lock(), stop)

    assert opened[0].closed
    assert list((tmp_path / CAMERA['id']).glob('*/labels.json')) == []
    status = json.loads((tmp_path / CAMERA['id'] / 'status.json').read_text())
    assert status['saved_pairs'] == 0
    assert status['sampled_frames'] == 1


def test_roi_boundary_and_each_person_membership():
    detections = [detection('person', 0, center=.5), detection('person', 1, center=.9)]
    assert capture.roi_people(detections, [ROI], .35) == [
        {'detection_id': 0, 'roi_ids': ['left_half']},
    ]


def test_unconditional_capture_keeps_frames_when_person_detection_misses(tmp_path, monkeypatch):
    stop = threading.Event()
    install_reader(monkeypatch, [(True, FRAME, 1)])

    def detect(frame):
        stop.set()
        return []

    capture.camera_loop(CAMERA, {**CONFIG, 'capture_without_person': True}, tmp_path,
                        SimpleNamespace(detect=detect), threading.Lock(), stop)
    path = next((tmp_path / CAMERA['id']).glob('*/labels.json'))
    record = json.loads(path.read_text())
    assert record['detections'] == record['roi_people'] == []
    assert (path.parent / 'plain.jpg').is_file()
    assert (path.parent / 'annotated.jpg').is_file()

def test_pair_preserves_source_all_predictions_and_timestamps(tmp_path):
    labels = ['person', 'helmet', 'no-helmet', 'vest', 'no-vest', 'shoes', 'no-shoes']
    detections = [detection(label, index) for index, label in enumerate(labels)]
    people = capture.roi_people(detections, [ROI], .35)
    received_at = datetime(2026, 11, 25, 8, 9, 10, 123456, tzinfo=timezone.utc)
    frame = FRAME.copy()

    output = capture.save_sample(tmp_path, frame, detections, people, CAMERA, received_at, 55, 'connection2')

    assert np.array_equal(frame, FRAME)
    plain_encoding = cv2.imencode('.jpg', FRAME, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    assert (output / 'plain.jpg').read_bytes() == plain_encoding
    assert (output / 'annotated.jpg').read_bytes() != plain_encoding
    assert cv2.imread(str(output / 'annotated.jpg')).shape == FRAME.shape
    assert output.name.startswith('20261125T080910_123456Z_')
    metadata = json.loads((output / 'labels.json').read_text())
    assert metadata['captured_at_utc'] == '2026-11-25T08:09:10.123456+00:00'
    assert metadata['captured_at_singapore'] == '2026-11-25T16:09:10.123456+08:00'
    assert metadata['classes_detected'] == sorted(labels)
    assert metadata['detections'] == detections
    assert metadata['roi_people'] == people
    assert metadata['connection_id'] == 'connection2'
    assert metadata['frame_index'] == 55
    assert metadata['ground_truth'] == {'status': 'unlabelled', 'annotations': [], 'notes': ''}
    assert {path.name for path in output.iterdir()} == {'plain.jpg', 'annotated.jpg', 'labels.json'}


def test_partial_image_pair_is_removed_on_write_failure(tmp_path, monkeypatch):
    original_write = cv2.imwrite

    def fail_second_image(filename, image, options):
        if filename.endswith('annotated.jpg'):
            return False
        return original_write(filename, image, options)

    monkeypatch.setattr(capture.cv2, 'imwrite', fail_second_image)
    detections = [detection('person')]
    with pytest.raises(OSError, match='annotated.jpg'):
        capture.save_sample(tmp_path, FRAME, detections, [], CAMERA,
                            datetime.now(timezone.utc), 1, 'connection')
    assert list(tmp_path.iterdir()) == []


def test_disk_failure_sets_stop_even_when_error_status_cannot_be_written(tmp_path, monkeypatch):
    stop = threading.Event()

    def full_disk(*args):
        raise OSError('No space left on device')

    monkeypatch.setattr(capture, 'write_json', full_disk)
    capture.camera_loop(CAMERA, CONFIG, tmp_path, None, threading.Lock(), stop)
    assert stop.is_set()


def test_directory_creation_failure_sets_stop(tmp_path):
    (tmp_path / CAMERA['id']).write_text('existing file')
    stop = threading.Event()
    capture.camera_loop(CAMERA, CONFIG, tmp_path, None, threading.Lock(), stop)
    assert stop.is_set()


def test_inference_failure_stops_and_closes_without_reconnecting(tmp_path, monkeypatch):
    stop = threading.Event()
    opened = install_reader(monkeypatch, [(True, FRAME, 1)])

    def fail_inference(frame):
        raise RuntimeError('Model execution failed')

    capture.camera_loop(CAMERA, CONFIG, tmp_path, SimpleNamespace(detect=fail_inference), threading.Lock(), stop)

    assert stop.is_set()
    assert len(opened) == 1
    assert opened[0].closed
    status = json.loads((tmp_path / CAMERA['id'] / 'status.json').read_text())
    assert status['state'] == 'error'
    assert status['error_type'] == 'RuntimeError'


class ImmediateStop:
    """Record requested backoff without waiting on wall-clock time in tests."""

    def __init__(self, stop_on_backoff=False):
        self.stopped = False
        self.waits = []
        self.stop_on_backoff = stop_on_backoff

    def set(self):
        self.stopped = True

    def is_set(self):
        return self.stopped

    def wait(self, seconds):
        self.waits.append(seconds)
        if self.stop_on_backoff and seconds >= 2:
            self.set()
        return self.stopped


def test_read_failure_reconnects_and_saves_from_fresh_connection(tmp_path, monkeypatch):
    stop = ImmediateStop()
    opened = install_reader(monkeypatch, [(False, None, 0), (True, FRAME, 1)])

    def detect(frame):
        stop.set()
        return [detection('person'), detection('no-shoes', 1)]

    capture.camera_loop(CAMERA, CONFIG, tmp_path, SimpleNamespace(detect=detect), threading.Lock(), stop)

    assert len(opened) == 2
    assert all(reader.closed for reader in opened)
    assert 2 in stop.waits
    samples = list((tmp_path / CAMERA['id']).glob('*/labels.json'))
    assert len(samples) == 1
    metadata = json.loads(samples[0].read_text())
    assert metadata['classes_detected'] == ['no-shoes', 'person']
    assert metadata['connection_id']


def test_stop_during_backoff_prevents_another_connection(tmp_path, monkeypatch):
    stop = ImmediateStop(stop_on_backoff=True)
    opened = install_reader(monkeypatch, [(False, None, 0)])
    capture.camera_loop(CAMERA, CONFIG, tmp_path, None, threading.Lock(), stop)
    assert stop.is_set()
    assert len(opened) == 1
    assert opened[0].closed
    status = json.loads((tmp_path / CAMERA['id'] / 'status.json').read_text())
    assert status['state'] == 'stopped'
