"""Run the fast collision collector under the app's camera lifecycle.

The PPE worker retains its five-second cadence. Collision tracking runs in its
own process and consumes latest frames, with app zones as the source of truth.
"""
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
from sqlalchemy import select

from collision.config import DEFAULTS, ROOT
from collision.layout import FrameLayout
from collision.manager import collector_process
from collision.storage import atomic_json

from .db import Session, Zone
from .worker import CameraWorker


def profile_path(camera_id):
    default = ROOT / 'backend/collision/config.json'
    if default.exists() and json.loads(default.read_text()).get('camera_id') == camera_id:
        return default
    return ROOT / f'data/collision/camera_configs/camera_{camera_id}.json'


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def collision_status(camera_id):
    path = profile_path(camera_id)
    profile = read_json(path)
    output = (path.parent / profile.get('output_dir', str(ROOT / f'data/collision/s{camera_id}'))).resolve()
    status = read_json(output / 'status.json')
    running = collector_process(output) is not None
    return {key: status.get(key) for key in (
        'state', 'error', 'calibration_error', 'ground_area_state', 'processed_fps',
        'inference_ms', 'p95_host_frame_age_ms', 'recorded_events', 'updated_at_utc',
    )} | {'running': running, 'review_only': True,
         'state': status.get('state', 'not_started') if running else status.get('state', 'stopped')}


class CollisionRuntime:
    def __init__(self, camera):
        self.camera = camera
        self.path = profile_path(camera.id)
        saved = read_json(self.path)
        self.output = (self.path.parent / saved.get('output_dir', str(ROOT / f'data/collision/s{camera.id}'))).resolve()
        self.profile = {**copy.deepcopy(DEFAULTS), **saved}
        # Resolve existing relative paths before saving the shared profile.
        for key in ('model', 'calibration'):
            self.profile[key] = str((self.path.parent / saved[key]).resolve()) if key in saved else str(
                ROOT / ('data/collision/models/yolo26s-seg.pt' if key == 'model' else f'data/collision/s{camera.id}/calibration.json'))
        self.profile.update(camera_id=camera.id, source=f'app_camera:{camera.id}',
                            output_dir=str(self.output), geometry_mode='image_plane', app_managed=True,
                            ground_area=str(self.output / 'app_ground_areas.json'))
        self.binding = hashlib.sha256(camera.source.encode()).hexdigest()
        self.process = None
        self.cached_stamp = None
        self.cached_snapshot = {}

    def update_zones(self):
        with Session() as db:
            zones = list(db.scalars(select(Zone).where(Zone.camera_id == self.camera.id)))
        regions = [{'id': zone.id, 'name': zone.name, 'points': zone.points} for zone in zones
                   if zone.kind == 'ground_roi' and 'collision' in zone.detection_types]
        atomic_json(Path(self.profile['ground_area']), {
            'camera_id': self.camera.id, 'coordinate_space': 'source_normalized',
            'source_binding': self.binding, 'regions': regions,
            'qualification': 'ground_contact_anchor_inside_polygon',
        })

    def start(self, stop_event):
        if not Path(self.profile['model']).is_file():
            raise RuntimeError('Collision model missing. Run python scripts/collision.py setup-model')
        self.output.mkdir(parents=True, exist_ok=True)
        previous = collector_process(self.output)
        if previous:
            previous.terminate()
            # MPS cleanup can take several seconds. Observe the collector lock
            # indirectly through its final state; do not wait on non-child zombies.
            deadline = time.monotonic() + 30
            while collector_process(self.output):
                if stop_event.wait(.2):
                    return
                if time.monotonic() > deadline:
                    raise RuntimeError('Previous collision collector is still stopping. Retry shortly.')
        if stop_event.is_set():
            return
        self.update_zones()
        atomic_json(self.path, self.profile)
        (self.output / 'live.json').unlink(missing_ok=True)
        command = [sys.executable, str(ROOT / 'scripts/collision.py'), '--config', str(self.path), 'run']
        with (self.output / 'collector.log').open('ab') as log:
            self.process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                            env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        threading.Thread(target=self.process.wait, daemon=True).start()
        atomic_json(self.output / 'process.json', {'pid': self.process.pid, 'command': command,
                                                  'log': str(self.output / 'collector.log')})

    def stop(self):
        if self.process and self.process.poll() is None:
            try:
                self.process.terminate()
            except ProcessLookupError:
                pass

    def read(self):
        status = collision_status(self.camera.id)
        path = self.output / 'live.json'
        try:
            stamp = path.stat().st_mtime_ns
            if stamp != self.cached_stamp:
                packet = read_json(path)
                if packet.get('source_binding') != self.binding or not packet.get('source_size'):
                    return {'collision': status}
                layout = FrameLayout(packet['source_size'], packet['analysis_size'])
                image = cv2.imdecode(np.frombuffer(base64.b64decode(packet['frame']), np.uint8), cv2.IMREAD_COLOR)
                ok, jpeg = cv2.imencode('.jpg', layout.crop(image))
                if not ok:
                    raise ValueError('Unable to encode collision frame')
                detections = []
                for item in packet['detections']:
                    corners = layout.to_source(np.array(item['box']).reshape(2, 2))
                    detections.append({**item, 'box': np.array(corners).ravel().tolist()})
                self.cached_snapshot = {'frame': base64.b64encode(jpeg).decode(), 'detections': detections,
                                        'video_seconds': packet['video_seconds']}
                self.cached_stamp = stamp
        except (OSError, KeyError, ValueError, cv2.error):
            pass
        return {**self.cached_snapshot, 'collision': status}


class CollisionCameraWorker:
    def __init__(self, camera):
        self.camera = camera
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.snapshot = {'status': 'starting', 'frame': None, 'detections': [], 'video_seconds': 0}
        other_rules = [rule for rule in camera.detection_types if rule != 'collision']
        self.primary = CameraWorker(SimpleNamespace(id=camera.id, source=camera.source,
                                    detection_types=other_rules, event_settings=camera.event_settings)) if other_rules else None
        self.runtime = CollisionRuntime(camera)
        self.thread = threading.Thread(target=self.run, daemon=True)

    def read(self):
        with self.lock:
            return dict(self.snapshot)

    def publish(self, **values):
        with self.lock:
            self.snapshot.update(values)

    def update_zones(self):
        self.runtime.update_zones()

    def stop(self):
        self.stop_event.set()
        self.publish(status='stopping' if self.thread.is_alive() else 'stopped')
        if self.primary:
            self.primary.stop()
        self.runtime.stop()

    def run(self):
        error = None
        try:
            if self.stop_event.is_set():
                return
            if self.primary:
                self.primary.thread.start()
            try:
                self.runtime.start(self.stop_event)
            except Exception as exc:
                error = str(exc)
            while not self.stop_event.is_set():
                packet = self.runtime.read() if not error else {'collision': {'state': 'error', 'error': error, 'running': False}}
                child_alive = bool(self.runtime.process and self.runtime.process.poll() is None)
                collision_frame = bool(packet.get('frame'))
                if self.primary:
                    primary = self.primary.read()
                    # Keep images and boxes from the same pipeline together.
                    # A disconnected PPE reader must not hide a working collision feed.
                    if primary['status'] == 'running' or not packet.get('frame'):
                        packet = {**primary, 'collision': packet['collision']}
                state = packet['collision'].get('state')
                if packet.get('status') != 'running':
                    packet['status'] = 'running' if child_alive and collision_frame else 'starting' if child_alive else 'error'
                if not child_alive and state == 'error':
                    packet['error'] = packet['collision'].get('error', 'Collision collector stopped')
                packet.setdefault('error', None)
                self.publish(**packet)
                if not child_alive and (not self.primary or not self.primary.thread.is_alive()):
                    break
                self.stop_event.wait(.2)
        except Exception as exc:
            self.publish(status='error', error=str(exc))
        finally:
            self.runtime.stop()
            if self.primary:
                self.primary.stop()
                self.primary.thread.join(10)
            if self.stop_event.is_set():
                self.publish(status='stopped')
