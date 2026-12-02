"""Synthetic pipeline exercise, not evidence of model or field accuracy."""
import copy
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULTS, load_config
from .runner import run, write_jpeg
from .storage import atomic_json


class FixtureDetector:
    def __init__(self, value):
        if value.get('synthetic') is not True:
            raise ValueError('Observation fixtures must explicitly declare synthetic=true')
        self.value = value
        self.metadata = {'synthetic': True, 'name': 'Known synthetic ground-centre trajectories',
                         'body_orientation_estimator': 'synthetic ground truth', 'activity_classifier': None,
                         'scope': 'Pipeline exercise only; does not measure computer vision accuracy'}

    def detect(self, frame, seconds=None):
        items = []
        for actor in self.value['actors']:
            p = np.array(actor['start_m']) + np.array(actor['velocity_mps']) * seconds
            width, height = self.value['world_size_m']
            anchor = [float(p[0] / width), float(p[1] / height)]
            bw = actor.get('dimensions_m', [1.2,.64])[0] / width
            bh = actor.get('dimensions_m', [1.2,.64])[1] / height
            box = [max(0, anchor[0] - bw/2), max(0, anchor[1] - bh), min(1, anchor[0] + bw/2), min(1, anchor[1])]
            items.append({'track_id': actor['id'], 'label': actor['label'], 'confidence': 1.0,
                          'box': box, 'ground_anchor': anchor, 'ground_anchor_kind': 'ground_center',
                          'body_heading_rad': actor.get('body_heading_rad'),
                          'dimensions_m': actor.get('dimensions_m'), 'activity': actor.get('activity', 'unknown')})
        return items, .0001


def make_demo(output, duration=22):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    actors = [
        {'id': 1, 'label': 'car', 'start_m': [4, 6], 'velocity_mps': [.8, 0], 'dimensions_m': [3, 1.4], 'body_heading_rad': 0},
        {'id': 2, 'label': 'person', 'start_m': [20, 6], 'velocity_mps': [0, 0]},
        {'id': 3, 'label': 'person', 'start_m': [15, 9], 'velocity_mps': [0, 0], 'activity': 'banksman'},
        {'id': 4, 'label': 'car', 'start_m': [4, 1], 'velocity_mps': [0, 0], 'dimensions_m': [3, 1.4], 'body_heading_rad': 0},
        {'id': 5, 'label': 'person', 'start_m': [5, 1], 'velocity_mps': [0, 0], 'activity': 'maintenance'},
        {'id': 6, 'label': 'car', 'start_m': [4, 13], 'velocity_mps': [.5, 0], 'dimensions_m': [3, 1.4], 'body_heading_rad': 0},
        {'id': 7, 'label': 'car', 'start_m': [26, 13], 'velocity_mps': [-.5, 0], 'dimensions_m': [3, 1.4], 'body_heading_rad': math.pi},
    ]
    fixture = {'synthetic': True, 'world_size_m': [30, 16], 'actors': actors}
    atomic_json(output / 'observations.json', fixture)
    width, height, fps = 960, 540, 10
    rng = np.random.default_rng(42)
    background = np.full((height, width, 3), (42, 48, 53), np.uint8)
    for x, y in rng.integers([0, 0], [width, height], (400, 2)):
        cv2.circle(background, (int(x), int(y)), 2, (85, 92, 98), -1)
    for x in range(0, width, 64):cv2.line(background, (x, 0), (x, height), (65, 70, 75), 1)
    for y in range(0, height, 54):cv2.line(background, (0, y), (width, y), (65, 70, 75), 1)
    writer = cv2.VideoWriter(str(output / 'source.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():raise RuntimeError('Cannot create synthetic video')
    for index in range(duration * fps):
        image = background.copy()
        t = index / fps
        for actor in actors:
            p = np.array(actor['start_m']) + np.array(actor['velocity_mps']) * t
            x, y = np.rint(p / [30, 16] * [width, height]).astype(int)
            color = (80, 195, 245) if actor['label'] == 'car' else (155, 215, 110)
            if actor['label'] == 'car':
                dx, dy = 48, 23
                cv2.rectangle(image, (x - dx, y - dy), (x + dx, y + dy), color, -1)
            else:
                cv2.circle(image, (x, y), 10, color, -1)
            cv2.putText(image, f"#{actor['id']} {actor.get('activity',actor['label'])}", (x - 32, y - 28), cv2.FONT_HERSHEY_SIMPLEX, .45, (240,240,240), 1, cv2.LINE_AA)
        cv2.putText(image, f'SYNTHETIC PIPELINE EXERCISE | {t:.1f}s | NOT MODEL ACCURACY', (12, height - 15), cv2.FONT_HERSHEY_SIMPLEX, .55, (235,235,235), 1, cv2.LINE_AA)
        writer.write(image)
    writer.release()
    capture = cv2.VideoCapture(str(output / 'source.mp4'))
    ok, frame = capture.read();capture.release()
    if not ok:raise RuntimeError('Cannot read synthetic source')
    pilot = output / 'pilot';pilot.mkdir()
    write_jpeg(pilot / 'reference.jpg', frame)
    binding = hashlib.sha256(str(output / 'source.mp4').encode()).hexdigest()
    atomic_json(pilot / 'reference.json', {'source_binding': binding, 'reference_size': [width,height], 'camera_id': 'synthetic_demo'})
    calibration = {'image_points': [[0,0],[1,0],[1,1],[0,1]], 'world_points_m': [[0,0],[30,0],[30,16],[0,16]],
                   'reference_size': [width,height], 'source_binding': binding,
                   'reference_sha256': hashlib.sha256((pilot / 'reference.jpg').read_bytes()).hexdigest()}
    atomic_json(pilot / 'calibration.json', calibration)
    config = copy.deepcopy(DEFAULTS)
    config.update(camera_id='synthetic_demo', geometry_mode='metric', source=str(output / 'source.mp4'), output_dir=str(pilot),
                  calibration=str(pilot / 'calibration.json'), model=str(output / 'unused_synthetic_model.pt'), device='cpu')
    atomic_json(output / 'config.json', config)
    return config, fixture


def demo(output, polygon=False):
    config, fixture = make_demo(output, duration=26 if polygon else 22)
    if polygon:
        pilot = output / 'pilot'
        calibration = json.loads((pilot / 'calibration.json').read_text())
        area = {key: calibration[key] for key in ('reference_size','source_binding','reference_sha256')}
        area['points'] = [[.001,.001],[.999,.001],[.999,.999],[.001,.999]]
        atomic_json(pilot / 'ground_area.json', area)
        config.update(geometry_mode='image_plane',ground_area=str(pilot / 'ground_area.json'))
        atomic_json(output / 'config.json', config)
    config = load_config(output / 'config.json')
    directory = run(config, detector=FixtureDetector(fixture))
    events = [json.loads(p.read_text()) for p in directory.glob('events/*/event.json')]
    pairs = {tuple(c['pair']) for e in events for c in e['candidates']}
    result = {'synthetic': True, 'does_not_measure_model_accuracy': True, 'events': len(events),
              'geometry_mode': config['geometry_mode'],
              'vehicle_person_pair_recorded': (1,2) in pairs, 'vehicle_vehicle_pair_recorded': (6,7) in pairs,
              'safe_banksman_pair_not_recorded': (1,3) not in pairs,
              'stationary_maintenance_pair_not_recorded': (4,5) not in pairs,
              'clip_states': [e['clip'] for e in events]}
    atomic_json(output / 'verification.json', result)
    print(json.dumps(result, indent=2))
    return result
