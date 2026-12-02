from collections import deque
import base64
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import threading
import time
import uuid
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from .detector import Detector
from .geometry import Calibration
from .image_risk import GroundArea, ImageRiskEngine, IMAGE_DEFAULTS, footprint
from .risk import CandidateGate, RiskEngine
from .storage import atomic_json, utc_now
from .video import Clips, Ingest
from .config import public_config


def write_jpeg(path, image):
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError('Unable to encode preview')
    temporary = path.with_suffix('.jpg.tmp')
    temporary.write_bytes(data.tobytes())
    temporary.replace(path)


def annotate(frame, detections, state, candidates, area=None, tracks=None):
    image = frame.copy()
    height, width = image.shape[:2]
    active = {i for candidate in candidates for i in candidate['pair']}
    if area is not None:
        overlay = image.copy()
        contours = [np.rint(p * [width, height]).astype(np.int32) for p in area.polygons]
        cv2.fillPoly(overlay, contours, (55, 145, 70))
        image = cv2.addWeighted(image, .88, overlay, .12, 0)
        cv2.polylines(image, contours, True, (70, 235, 160), 2, cv2.LINE_AA)
    for item in detections:
        box = np.rint(np.array(item['box']) * [width, height, width, height]).astype(int)
        color = (40, 60, 240) if item['track_id'] in active else ((100, 210, 80) if item.get('inside_ground_area', True) else (140, 140, 140))
        cv2.rectangle(image, tuple(box[:2]), tuple(box[2:]), color, 2)
        cv2.putText(image, f"{item['label']} #{item['track_id']} {item['confidence']:.0%}",
                    (box[0], max(44, box[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
        if area is not None:
            anchor, offset, axes, _ = footprint(item, (width, height))
            cv2.circle(image, tuple(np.rint(anchor).astype(int)), 4, color, -1, cv2.LINE_AA)
            cv2.ellipse(image, tuple(np.rint(anchor + offset).astype(int)), tuple(np.rint(axes).astype(int)), 0, 0, 360, color, 1, cv2.LINE_AA)
    for candidate in candidates[:3]:
        actors = candidate['actors']
        if all('image_position_px' in actor for actor in actors):
            a, b = [tuple(np.rint(actor['image_position_px']).astype(int)) for actor in actors]
            cv2.line(image, a, b, (40, 60, 240), 2, cv2.LINE_AA)
            cv2.putText(image, f"Projected conflict ~{candidate['estimated_image_overlap_s']:.1f}s", a,
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 60, 240), 1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (width, 32), (35, 32, 26), -1)
    cv2.putText(image, 'REVIEW ONLY | ' + state.replace('_', ' '), (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (240, 220, 170), 1, cv2.LINE_AA)
    return image


class ViewGuard:
    """Detect major camera displacement against a saved reference, not full 3D calibration."""
    def __init__(self, reference):
        self.reference = reference
        self.orb = cv2.ORB_create(nfeatures=1000)
        self.points, self.descriptors = self.orb.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None)

    def check(self, image):
        if image.shape[:2] != self.reference.shape[:2]:
            image = cv2.resize(image, (self.reference.shape[1], self.reference.shape[0]))
        points, descriptors = self.orb.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        if self.descriptors is None or descriptors is None:
            return 'view_unverified'
        matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(self.descriptors, descriptors, k=2)
        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < .7 * pair[1].distance]
        if len(good) < 20:
            return 'view_unverified'
        a = np.float32([self.points[m.queryIdx].pt for m in good])
        b = np.float32([points[m.trainIdx].pt for m in good])
        matrix, inliers = cv2.findHomography(a, b, cv2.RANSAC, 3)
        if matrix is None or inliers.sum() < 15:
            return 'view_unverified'
        h, w = image.shape[:2]
        corners = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
        projected = cv2.perspectiveTransform(corners, matrix)
        drift = np.linalg.norm((projected - corners) / [w, h], axis=2).max()
        return 'view_changed' if drift > .015 else 'view_matched'


def run(config, duration=None, detector=None):
    cv2.setNumThreads(1)
    output = Path(config['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.collector.lock').open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('This collision camera already has a collector')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    directory = output / 'runs' / stamp
    directory.mkdir(parents=True)
    status = {'state': 'warming_model', 'run_id': stamp, 'pid': os.getpid(), 'camera_id': config['camera_id'],
              'camera_name': config.get('camera_name', str(config['camera_id'])), 'started_at_utc': utc_now(),
              'process_created_at_epoch': __import__('psutil').Process().create_time(),
              'operational_warnings_enabled': False, 'analysis_size': config['analysis_size'],
              'processed_frames': 0, 'dropped_analysis_frames': 0, 'recorded_events': 0,
              'calibration_state': 'needs_calibration', 'body_orientation_estimator': None,
              'activity_classifier': None, 'timestamp_basis': 'video PTS with host receipt UTC; camera exposure time unavailable'}
    image_mode = config.get('geometry_mode', 'metric') == 'image_plane'
    settings = config.get('image_risk', IMAGE_DEFAULTS) if image_mode else config['risk']
    status.update(geometry_mode='image_plane' if image_mode else 'metric',
                  coordinate_units='image_pixels' if image_mode else 'metres',
                  ground_area_state='needs_ground_area' if image_mode else 'not_used')
    atomic_json(output / 'status.json', status)
    atomic_json(output / 'current.json', {'run_id': stamp})
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    engine = ImageRiskEngine(settings, config['analysis_size']) if image_mode else RiskEngine(settings)
    gate = CandidateGate(settings)
    traces = deque(maxlen=int(config['buffer_seconds'] * config['analysis_fps'] * 2))
    trace_lock = threading.Lock()
    def trace_window(start, end):
        with trace_lock:
            return [row for row in traces if start - .1 <= row['video_pts_s'] <= end + .1]
    ingest = clips = None
    started = time.monotonic()
    last_index = processed = last_preview = last_status = last_calibration = 0
    calibration = guard = None
    calibration_signature = None
    calibration_error = None
    binding = hashlib.sha256(config['source'].encode()).hexdigest()
    latency = deque(maxlen=300)
    failed = None
    try:
        detector = detector or Detector(config)
        atomic_json(directory / 'run.json', {'created_at_utc': utc_now(), 'config': public_config(config),
                                            'model': detector.metadata, 'mode': 'review_only',
                                            'geometry_scope': ('Ground-polygon image motion; no metric distances, physical speed or verified 3D depth.' if image_mode
                                                               else 'Calibrated flat-ground motion. Generic vehicles have approximate contact anchors and unknown body yaw.')})
        ingest = Ingest(config, directory)
        clips = Clips(directory, config, trace_window)
        while not stop.is_set() and (duration is None or time.monotonic() - started < duration):
            now = time.monotonic()
            if now - last_calibration > 1:
                last_calibration = now
                path = Path(config['ground_area'] if image_mode else config['calibration'])
                reference_path = output / 'reference.jpg'
                signature = (path.stat().st_mtime_ns if path.exists() else None,
                             reference_path.stat().st_mtime_ns if reference_path.exists() else None,
                             ingest.source_size)
                if signature != calibration_signature:
                    engine.reset()
                    gate = CandidateGate(settings)
                    calibration = guard = None
                    calibration_error = None
                    try:
                        calibration = GroundArea.load(path, ingest.source_size, config['analysis_size']) if image_mode else Calibration.load(path)
                        if calibration is not None:
                            reference = cv2.imread(str(output / 'reference.jpg'))
                            if reference is None or (not config.get('app_managed') and calibration.value.get('reference_sha256') != hashlib.sha256((output / 'reference.jpg').read_bytes()).hexdigest()):
                                raise ValueError('Reference changed. Save the ground area again' if image_mode else 'Calibration reference image is missing or changed')
                            if calibration.value.get('source_binding') != binding:
                                raise ValueError('Ground area belongs to another camera/source' if image_mode else 'Calibration belongs to another camera/source')
                            guard = ViewGuard(reference)
                    except (ValueError, KeyError, OSError) as error:
                        calibration = None
                        calibration_error = str(error)
                    calibration_signature = signature
            try:
                frame = ingest.read(last_index, timeout=.5)
            except TimeoutError:
                engine.reset()
                gate = CandidateGate(settings)
                status.update(state='waiting_for_source', updated_at_utc=utc_now())
                atomic_json(output / 'status.json', status)
                if now - started > 15 and (ingest.latest is None or now - ingest.latest.received_monotonic > 10):
                    raise RuntimeError('Source stopped supplying fresh frames')
                continue
            if frame is None:
                code = ingest.process.poll()
                if config['live'] or code not in (0, None):
                    raise RuntimeError('Video source disconnected or FFmpeg failed')
                break
            status['dropped_analysis_frames'] += max(0, frame.index - last_index - 1)
            last_index = frame.index
            if not (output / 'reference.jpg').exists() or config.get('app_managed') and processed == 0:
                write_jpeg(output / 'reference.jpg', frame.image)
                atomic_json(output / 'reference.json', {'source_binding': binding, 'camera_id': config['camera_id'],
                                                        'reference_size': config['analysis_size'], 'captured_at_utc': frame.received_utc})
            detections, inference_s = detector.detect(frame.image, seconds=frame.pts)
            age = time.monotonic() - frame.received_monotonic
            latency.append(age * 1000)
            state = 'review_only'
            view = guard.check(frame.image) if guard and processed % max(1, int(config['analysis_fps'])) == 0 else status.get('view_check', 'view_unverified')
            observations, tracks, candidates = [], [], []
            qualified = calibration.qualify(detections, config['analysis_size']) if image_mode and calibration else []
            if calibration is None:
                state = ('ground_area_invalid' if calibration_error else 'needs_ground_area') if image_mode else ('calibration_invalid' if calibration_error else 'needs_calibration')
            elif view == 'view_changed' or not image_mode and view != 'view_matched':
                state = view
            elif age + frame.drift_seconds > config['max_frame_age_seconds']:
                state = 'stale_input_scoring_disabled'
            else:
                if image_mode:
                    observations = qualified
                else:
                    for item in detections:
                        position = calibration.project(item['ground_anchor'], config['analysis_size'])
                        if position is not None:
                            observations.append({**item, 'position_m': position.tolist()})
                tracks, candidates = engine.update(observations, frame.pts)
            if state != 'review_only':
                engine.reset()
                gate = CandidateGate(settings)
            emitted = gate.update(candidates, frame.pts)
            row = {'video_pts_s': frame.pts, 'received_at_utc': frame.received_utc, 'frame_index': frame.index,
                   'state': state, 'detections': detections, 'tracks': tracks,
                   'candidates': candidates, 'host_frame_age_ms': age * 1000}
            with trace_lock:
                traces.append(row)
            if emitted:
                event_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_' + uuid.uuid4().hex[:8]
                event_dir = directory / 'events' / event_id
                event_dir.mkdir(parents=True)
                received = datetime.fromisoformat(frame.received_utc)
                event = {'schema_version': 1, 'id': event_id, 'run_id': stamp, 'camera_id': config['camera_id'],
                         'created_at_utc': frame.received_utc, 'created_at_singapore': received.astimezone(ZoneInfo('Asia/Singapore')).isoformat(),
                         'video_pts_s': frame.pts, 'model': detector.metadata,
                         'calibration_id': None if image_mode else calibration.id,
                         'ground_area_id': calibration.id if image_mode else None,
                         'ground_area': calibration.value if image_mode else None,
                         'geometry_mode': 'image_plane' if image_mode else 'metric',
                         'coordinate_units': 'image_pixels' if image_mode else 'metres',
                         'risk_settings': settings, 'candidates': emitted,
                         'analysis_size': config['analysis_size'],
                         'analysis_coordinates': 'Normalized coordinates on the letterboxed analysis image, not the full-resolution source clip',
                         'operational_warning_sent': False, 'clip': {'state': 'waiting_for_post_event_video'},
                         'latency_basis': 'host receipt to model completion; initial camera/network delay not measured'}
                write_jpeg(event_dir / 'plain.jpg', frame.image)
                write_jpeg(event_dir / 'annotated.jpg', annotate(frame.image, detections, state, emitted))
                atomic_json(event_dir / 'event.json', event)
                clips.submit(event_dir, event)
                status['recorded_events'] += 1
            processed += 1
            now = time.monotonic()
            if now - last_preview > 1:
                write_jpeg(output / 'preview.jpg', frame.image)
                write_jpeg(output / 'annotated.jpg', annotate(frame.image, detections, state, candidates,
                                                           area=calibration if image_mode else None, tracks=tracks))
                atomic_json(output / 'preview.json', {'source_binding': binding, 'camera_id': config['camera_id'],
                                                      'reference_size': config['analysis_size'], 'captured_at_utc': frame.received_utc})
                if config.get('app_managed'):
                    ok, jpeg = cv2.imencode('.jpg', frame.image, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok:
                        atomic_json(output / 'live.json', {'frame': base64.b64encode(jpeg).decode(), 'detections': detections,
                                                          'source_size': ingest.source_size, 'analysis_size': config['analysis_size'],
                                                          'video_seconds': frame.pts, 'state': state, 'captured_at_utc': frame.received_utc,
                                                          'source_binding': binding})
                last_preview = now
            status.update(state=state, calibration_state='not_required' if image_mode else ('calibrated_flat_ground' if calibration else 'needs_calibration'),
                          ground_area_state=('saved' if calibration else 'needs_ground_area') if image_mode else 'not_used',
                          ground_area_id=calibration.id if calibration and image_mode else None,
                          calibration_error=calibration_error, view_check=view, video_pts_s=frame.pts,
                          calibration_id=calibration.id if calibration and not image_mode else None,
                          processed_frames=processed, detections=len(detections), tracks=tracks,
                          active_candidates=candidates, inference_ms=inference_s * 1000,
                          p95_host_frame_age_ms=float(np.percentile(latency, 95)),
                          input_drift_seconds=frame.drift_seconds,
                          model=detector.metadata, updated_at_utc=utc_now(),
                          source_size=ingest.source_size,
                          processed_fps=processed / max(.001, now - started))
            if now - last_status > 1:
                atomic_json(output / 'status.json', status)
                last_status = now
    except BaseException as error:
        failed = error
        status.update(state='error', error=str(error))
    finally:
        if ingest:
            ingest.close()
        if clips:
            status['clip_errors'] = clips.errors
            status['state'] = 'finalizing_clips' if failed is None else 'error'
            atomic_json(output / 'status.json', status)
            clips.close()
        if failed is None:
            status['state'] = 'stopped'
        status.update(updated_at_utc=utc_now(), ended_at_utc=utc_now(), source_errors=list(ingest.errors) if ingest else [])
        atomic_json(output / 'status.json', status)
        atomic_json(directory / 'summary.json', status)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    if failed:
        raise failed
    return directory
