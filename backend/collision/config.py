import copy
import json
import math
import os
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit

from .image_risk import IMAGE_DEFAULTS

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = json.loads(Path(__file__).with_name('config.example.json').read_text())


def load_config(path):
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    config = {**copy.deepcopy(DEFAULTS), **value}
    config['risk'] = {**DEFAULTS['risk'], **value.get('risk', {})}
    config['geometry_mode'] = value.get('geometry_mode', 'image_plane')
    if config['geometry_mode'] not in ('image_plane', 'metric'):
        raise ValueError('geometry_mode must be image_plane or metric')
    config['image_risk'] = {**IMAGE_DEFAULTS, **value.get('image_risk', {})}
    for key, number in config['image_risk'].items():
        if key not in IMAGE_DEFAULTS or isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number <= 0:
            raise ValueError(f'Invalid image risk parameter {key}')
    for key in ('analysis_fps', 'confidence', 'max_frame_age_seconds', 'buffer_seconds'):
        number = config[key]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number <= 0:
            raise ValueError(f'{key} must be a positive finite number')
    if config['confidence'] > 1 or not 1 <= config['analysis_fps'] <= 30:
        raise ValueError('Use confidence <= 1 and analysis_fps between 1 and 30')
    if config['device'] not in ('auto', 'cpu', 'mps', 'cuda', '0'):
        raise ValueError('device must be auto, cpu, mps, cuda or 0')
    if config['tracker'] not in ('bytetrack.yaml', 'botsort.yaml'):
        raise ValueError('Use bytetrack.yaml or botsort.yaml')
    width, height = config['analysis_size']
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 64 or x % 2 for x in (width, height)):
        raise ValueError('analysis_size must contain two even integer dimensions >= 64')
    if not isinstance(config['imgsz'], int) or isinstance(config['imgsz'], bool) or config['imgsz'] < 320 or config['imgsz'] % 32:
        raise ValueError('imgsz must be a multiple of 32 and at least 320')
    for key in ('pre_seconds', 'post_seconds'):
        if isinstance(config[key], bool) or not isinstance(config[key], (int, float)) or not 0 <= config[key] <= 10:
            raise ValueError(f'{key} must be between 0 and 10')
    if not 5 <= config['pre_seconds'] + config['post_seconds'] <= 10:
        raise ValueError('Event clips must total 5–10 seconds')
    if config['buffer_seconds'] < config['pre_seconds'] + config['post_seconds'] + 5:
        raise ValueError('buffer_seconds needs at least pre + post + 5 seconds')
    for key, number in config['risk'].items():
        if key == 'vehicle_dimensions_m':
            if not isinstance(number, dict) or not number:
                raise ValueError('vehicle_dimensions_m must be a nonempty object')
            for label, dimensions in number.items():
                if len(dimensions) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float))
                                               or not math.isfinite(x) or x <= 0 for x in dimensions):
                    raise ValueError(f'Invalid vehicle dimensions for {label}')
        elif isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number <= 0:
            raise ValueError(f'Invalid risk parameter {key}')
    for key in ('output_dir', 'model', 'calibration'):
        config[key] = str((path.parent / config[key]).resolve())
    config['ground_area'] = str((path.parent / value['ground_area']).resolve()) if 'ground_area' in value else str(Path(config['output_dir']) / 'ground_area.json')
    config['source_ref'] = config['source']
    source = config['source']
    if source.startswith('app_camera:'):
        camera_id = int(source.partition(':')[2])
        with sqlite3.connect(f'file:{ROOT / "data/intellinex.db"}?mode=ro', uri=True) as db:
            row = db.execute('SELECT name, source FROM cameras WHERE id=?', (camera_id,)).fetchone()
        if row is None:
            raise ValueError(f'Camera {camera_id} does not exist')
        config['camera_name'], source = row
        config['camera_id'] = camera_id
    elif source.startswith('env:'):
        source = os.environ.get(source[4:], '')
        if not source:
            raise ValueError('The configured source environment variable is empty')
    if source.lower().startswith(('rtsp://', 'rtsps://')):
        if not urlsplit(source).hostname:
            raise ValueError('RTSP source needs a hostname')
        config['live'] = True
    else:
        source = str((path.parent / source).resolve())
        if not Path(source).is_file():
            raise ValueError('Source must be an existing video or an RTSP URL')
        config['live'] = False
    config['source'] = source
    config['config_path'] = str(path)
    return config


def public_config(config):
    result = copy.deepcopy(config)
    result.pop('source', None)
    if result['source_ref'].lower().startswith(('rtsp://', 'rtsps://')):
        result['source_ref'] = 'configured RTSP source (redacted)'
    return result
