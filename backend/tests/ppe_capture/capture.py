"""Collect person-gated PPE image pairs independently of the application server."""
import argparse
from contextlib import suppress
from datetime import datetime, timezone
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid
from zoneinfo import ZoneInfo

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from app.ingestion import LiveFrameReader, VideoSource
from app.rules import contains, ground_point

from model import Detector

LOG = logging.getLogger('ppe_capture')


class StreamFailure(RuntimeError):
    pass


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_config(path):
    config = json.loads(path.read_text())
    for key, default in [('interval_seconds', 5), ('confidence', .25), ('person_confidence', .35)]:
        value = config.setdefault(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be a positive finite number')
    if not config['confidence'] <= config['person_confidence'] <= 1:
        raise ValueError('Use confidence <= person_confidence <= 1')
    if not isinstance(config.setdefault('capture_without_person', False), bool):
        raise ValueError('capture_without_person must be true or false')
    cameras = config.get('cameras', [])
    if not cameras:
        raise ValueError('Add at least one camera to config.json')
    ids = set()
    for camera in cameras:
        camera_id = camera.get('id', '')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', camera_id) or camera_id in ids:
            raise ValueError('Camera ids must be unique and contain letters, numbers, underscores or hyphens')
        ids.add(camera_id)
        source = camera.get('rtsp_url', '')
        if source.startswith('env:'):
            source = os.getenv(source[4:], '')
        parsed = urlsplit(source)
        if parsed.scheme not in ('rtsp', 'rtsps') or not parsed.hostname:
            raise ValueError(f'Fill in the RTSP URL for {camera_id} in {path.name}')
        camera['rtsp_url'] = source
        if not camera.get('rois'):
            raise ValueError(f'{camera_id} needs at least one ROI polygon')
        roi_ids = set()
        for roi in camera['rois']:
            roi_id = roi.get('id')
            if not isinstance(roi_id, str) or not roi_id or roi_id in roi_ids:
                raise ValueError(f'{camera_id} ROI ids must be unique nonempty strings')
            roi_ids.add(roi_id)
            points = roi.get('points', [])
            if len(points) < 3 or any(len(p) != 2 or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in p
            ) for p in points):
                raise ValueError(f'{camera_id} ROI points need at least three normalized [x, y] vertices')
            area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))
            if abs(area) < 1e-9:
                raise ValueError(f'{camera_id} ROI must enclose an area')
    config['model'] = str((path.parent / config.get('model', 'models/ppe.onnx')).resolve())
    config['output_dir'] = str((path.parent / config.get('output_dir', 'runs')).resolve())
    return config


def roi_people(detections, rois, threshold):
    qualifying = []
    for item in detections:
        if item['label'] == 'person' and item['confidence'] >= threshold:
            memberships = [roi['id'] for roi in rois if contains(ground_point(item['box']), roi['points'])]
            if memberships:
                qualifying.append({'detection_id': item['id'], 'roi_ids': memberships})
    return qualifying


def annotated_image(frame, detections):
    image = frame.copy()
    height, width = frame.shape[:2]
    thickness = max(2, round(width / 800))
    scale = max(.5, width / 2200)
    for item in detections:
        x1, y1, x2, y2 = item['box']
        left, top, right, bottom = round(x1 * (width - 1)), round(y1 * (height - 1)), round(x2 * (width - 1)), round(y2 * (height - 1))
        color = (45, 65, 240) if item['label'].startswith('no-') else (60, 200, 60)
        cv2.rectangle(image, (left, top), (right, bottom), color, thickness)
        text = f"{item['label']} {item['confidence']:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        origin = (min(left, max(0, width - text_width - 2)), max(text_height + 2, top - 5))
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return image


def save_sample(directory, frame, detections, people, camera, received_at, frame_index, connection_id):
    stamp = received_at.strftime('%Y%m%dT%H%M%S_%fZ')
    sample_id = f'{stamp}_{uuid.uuid4().hex[:8]}'
    target = directory / sample_id
    temporary = directory / ('.' + sample_id + '.partial')
    temporary.mkdir()
    height, width = frame.shape[:2]
    metadata = {
        'schema_version': 1, 'sample_id': sample_id, 'camera_id': camera['id'],
        'captured_at_utc': received_at.isoformat(),
        'captured_at_singapore': received_at.astimezone(ZoneInfo('Asia/Singapore')).isoformat(),
        'timestamp_basis': 'host receipt of sampled frame; camera exposure time unavailable',
        'connection_id': connection_id, 'frame_index': frame_index,
        'image': {'width': width, 'height': height, 'plain': 'plain.jpg', 'annotated': 'annotated.jpg'},
        'classes_detected': sorted({item['label'] for item in detections}),
        'detections': detections, 'roi_people': people, 'rois': camera['rois'],
        'model_metadata': '../../run.json',
        'ground_truth': {'status': 'unlabelled', 'annotations': [], 'notes': ''},
    }
    try:
        for name, image in [('plain.jpg', frame), ('annotated.jpg', annotated_image(frame, detections))]:
            if not cv2.imwrite(str(temporary / name), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f'Could not write {name}')
        write_json(temporary / 'labels.json', metadata)
        temporary.rename(target)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return target


def camera_loop(camera, config, run_dir, detector, inference_lock, stop, fatal=None):
    directory = run_dir / camera['id']
    captured = sampled = 0
    retry_seconds = 2
    last_heartbeat = 0
    connection_id = None

    def status(state, **details):
        write_json(directory / 'status.json', {
            'camera_id': camera['id'], 'state': state, 'updated_at_utc': datetime.now(timezone.utc).isoformat(),
            'sampled_frames': sampled, 'saved_pairs': captured, 'connection_id': connection_id, **details,
        })

    try:
        directory.mkdir()
        while not stop.is_set():
            source = None
            status('connecting')
            LOG.info('camera=%s connecting', camera['id'])
            try:
                try:
                    source = LiveFrameReader(VideoSource(camera['rtsp_url']), stop)
                except (RuntimeError, cv2.error) as error:
                    raise StreamFailure(str(error)) from error
                connection_id = uuid.uuid4().hex
                LOG.info('camera=%s connected session=%s', camera['id'], connection_id)
                next_sample = time.monotonic()
                while not stop.wait(max(0, next_sample - time.monotonic())):
                    # A stalled stream must not hold up other cameras' inference.
                    try:
                        ok, frame, _ = source.read()
                    except (RuntimeError, cv2.error) as error:
                        raise StreamFailure(str(error)) from error
                    received_at = datetime.now(timezone.utc)
                    if not ok or stop.is_set():
                        break
                    with inference_lock:
                        if stop.is_set():
                            break
                        next_sample = time.monotonic() + config['interval_seconds']
                        detections = detector.detect(frame)
                    sampled += 1
                    retry_seconds = 2
                    people = roi_people(detections, camera['rois'], config['person_confidence'])
                    if people or config.get('capture_without_person', False):
                        target = save_sample(directory, frame, detections, people, camera,
                                             received_at, source.frame_index, connection_id)
                        captured += 1
                        LOG.info('camera=%s saved=%s people_in_roi=%d classes=%s',
                                 camera['id'], target.name, len(people),
                                 ','.join(sorted({item['label'] for item in detections})))
                    status('running', people_in_roi=len(people))
                    if time.monotonic() - last_heartbeat >= 60:
                        LOG.info('camera=%s sampled=%d saved_pairs=%d', camera['id'], sampled, captured)
                        last_heartbeat = time.monotonic()
            except StreamFailure as error:
                # Source errors can contain credentials. Log only a sanitized message.
                message = str(error).replace(camera['rtsp_url'], '[RTSP URL]')
                message = re.sub(r'rtsps?://\S+', '[RTSP URL]', message)
                LOG.warning('camera=%s stream failure=%s', camera['id'], message)
            finally:
                if source is not None:
                    source.close()
            if stop.is_set():
                break
            LOG.warning('camera=%s disconnected; retry_in_seconds=%s', camera['id'], retry_seconds)
            status('reconnecting', retry_in_seconds=retry_seconds)
            if stop.wait(retry_seconds):
                break
            retry_seconds = min(30, retry_seconds * 2)
    except Exception as error:
        # Inference/storage/configuration failures require intervention.
        if fatal is not None:
            fatal.set()
        stop.set()
        message = str(error).replace(camera['rtsp_url'], '[RTSP URL]')
        message = re.sub(r'rtsps?://\S+', '[RTSP URL]', message)
        LOG.error('camera=%s collector stopped error_type=%s detail=%s', camera['id'], type(error).__name__, message)
        with suppress(OSError):
            status('error', error_type=type(error).__name__)
        return
    status('stopped')


def run(config, run_dir, duration):
    stop = threading.Event()
    fatal = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    detector = Detector(Path(config['model']), confidence=config['confidence'])
    required = {'person', 'helmet', 'no-helmet', 'vest', 'no-vest'}
    if not required.issubset(detector.labels):
        raise ValueError(f'Model lacks required classes: {sorted(required - set(detector.labels))}')
    metadata = {
        'schema_version': 1, 'pid': os.getpid(), 'state': 'running',
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'interval_seconds': config['interval_seconds'],
        'confidence': config['confidence'], 'person_confidence': config['person_confidence'],
        'capture_without_person': config.get('capture_without_person', False),
        'roi_membership': 'person bounding-box bottom-center inside or on ROI boundary',
        'box_format': 'box is normalized xyxy; bbox_xyxy is pixel xyxy',
        'footwear_definition': ('shoes/no-shoes are the model boots/no_boots safety-footwear classes'
                                if {'shoes', 'no-shoes'}.issubset(detector.labels)
                                else 'Footwear classes are unsupported by the selected model.'),
        'model': {'path': str(detector.path), 'sha256': detector.sha256, 'labels': detector.labels,
                  'model_labels': detector.model_labels, 'input_size': detector.input_size},
        'cameras': [{'id': camera['id'], 'rois': camera['rois']} for camera in config['cameras']],
    }
    provenance = detector.path.with_suffix('.json')
    if not provenance.is_file():
        provenance = detector.path.parent / 'model.json'
    if provenance.is_file():
        details = json.loads(provenance.read_text())
        if details.get('sha256') == detector.sha256:
            metadata['model']['provenance'] = details
    write_json(run_dir / 'run.json', metadata)
    LOG.info('collector started pid=%d cameras=%s interval=%ss', os.getpid(),
             ','.join(c['id'] for c in config['cameras']), config['interval_seconds'])
    inference_lock = threading.Lock()
    threads = [threading.Thread(target=camera_loop, args=(camera, config, run_dir, detector, inference_lock, stop, fatal))
               for camera in config['cameras']]
    for thread in threads:
        thread.start()
    try:
        stop.wait(duration or None)
    finally:
        stop.set()
        for thread in threads:
            thread.join()
        metadata['state'] = 'error' if fatal.is_set() else 'stopped'
        metadata['stopped_at_utc'] = datetime.now(timezone.utc).isoformat()
        try:
            write_json(run_dir / 'run.json', metadata)
        except OSError:
            fatal.set()
            LOG.error('Could not save final run status')
        LOG.info('collector finished state=%s', 'error' if fatal.is_set() else 'stopped')
    return int(fatal.is_set())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / 'config.json')
    parser.add_argument('--background', action='store_true', help='Detach and write logs into the run folder')
    parser.add_argument('--duration', type=float, default=0, help='Seconds to run; zero runs until stopped')
    parser.add_argument('--run-dir', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logging.Formatter.converter = time.gmtime
    if not math.isfinite(args.duration) or args.duration < 0:
        parser.error('--duration must be zero or positive')
    config_path = args.config.resolve()
    try:
        config = load_config(config_path)
        if not Path(config['model']).is_file():
            raise ValueError('Missing model file. See the README in this folder.')
    except (ValueError, OSError) as error:
        parser.error(str(error))
    run_dir = args.run_dir or Path(config['output_dir']) / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.background:
        command = [sys.executable, str(Path(__file__).resolve()), '--config', str(config_path),
                   '--run-dir', str(run_dir), '--duration', str(args.duration)]
        with (run_dir / 'capture.log').open('ab') as log:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        for _ in range(100):
            if child.poll() is not None:
                parser.error(f'Collector exited. Read {run_dir / "capture.log"}')
            if (run_dir / 'run.json').exists():
                print(f'Collector PID {child.pid}\nRun folder {run_dir}\nLog {run_dir / "capture.log"}')
                return
            time.sleep(.1)
        print(f'Collector PID {child.pid} is initializing. Log {run_dir / "capture.log"}')
        return
    with config_path.with_suffix('.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('A collector for this configuration is already running')
        return run(config, run_dir, args.duration)


if __name__ == '__main__':
    sys.exit(main())
