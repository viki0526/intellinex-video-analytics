"""Camera selection and process controls for standalone collision pilots."""
import copy
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import urllib.request

import psutil

from .config import DEFAULTS, ROOT, load_config
from .storage import atomic_json


def collector_process(output):
    path = Path(output) / 'status.json'
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text())
        process = psutil.Process(value['pid'])
        if (abs(process.create_time() - value['process_created_at_epoch']) < .01
                and any('collision.py' in arg for arg in process.cmdline()) and 'run' in process.cmdline()
                and process.status() != psutil.STATUS_ZOMBIE):
            return process
    except (psutil.Error, KeyError, ValueError):
        pass
    return None


class PilotManager:
    def __init__(self, default_config):
        self.default_config = default_config
        self.profile_dir = ROOT / 'data/collision/camera_configs'
        self.profile_dir.mkdir(parents=True, exist_ok=True)

    def config_for(self, camera_id):
        camera_id = int(camera_id)
        if camera_id == self.default_config['camera_id']:
            return load_config(self.default_config['config_path'])
        with sqlite3.connect(f'file:{ROOT / "data/intellinex.db"}?mode=ro', uri=True) as db:
            row = db.execute('SELECT id FROM cameras WHERE id=?', (camera_id,)).fetchone()
        if row is None:
            raise ValueError('Unknown app camera')
        path = self.profile_dir / f'camera_{camera_id}.json'
        if not path.exists():
            value = copy.deepcopy(DEFAULTS)
            output = ROOT / f'data/collision/s{camera_id}'
            value.update(camera_id=camera_id, source=f'app_camera:{camera_id}', geometry_mode='image_plane',
                         output_dir=str(output), model=self.default_config['model'],
                         calibration=str(output / 'calibration.json'), ground_area=str(output / 'ground_area.json'))
            atomic_json(path, value)
        return load_config(path)

    def cameras(self):
        with sqlite3.connect(f'file:{ROOT / "data/intellinex.db"}?mode=ro', uri=True) as db:
            rows = db.execute('SELECT id,name FROM cameras ORDER BY id').fetchall()
        try:
            with urllib.request.urlopen('http://127.0.0.1:8000/api/cameras', timeout=1) as response:
                app_states = {c['id']: c['status'] for c in json.load(response)}
        except (OSError, ValueError):
            app_states = {}
        result = []
        for identity, name in rows:
            config = self.config_for(identity)
            output = Path(config['output_dir'])
            status = json.loads((output / 'status.json').read_text()) if (output / 'status.json').exists() else {}
            result.append({'id': identity, 'name': name, 'app_status': app_states.get(identity, 'unknown'),
                           'pilot_state': status.get('state', 'not_started'),
                           'pilot_running': collector_process(output) is not None,
                           'ground_area_saved': Path(config['ground_area']).exists()})
        return result

    def start(self, camera_id):
        config = self.config_for(camera_id)
        output = Path(config['output_dir'])
        process = collector_process(output)
        if process:
            return {'state': 'already_running', 'pid': process.pid}
        output.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(ROOT / 'scripts/collision.py'), '--config', config['config_path'], 'run']
        with (output / 'collector.log').open('ab') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, 'PYTHONUNBUFFERED': '1'}, start_new_session=True)
        # The long-lived review server owns these children. Reap exits even
        # when no further start request arrives, so stopped pilots cannot
        # remain zombies and make process-based restart checks hang.
        threading.Thread(target=process.wait, daemon=True).start()
        atomic_json(output / 'process.json', {'pid': process.pid, 'command': command, 'log': str(output / 'collector.log')})
        return {'state': 'starting', 'pid': process.pid}

    def stop(self, camera_id):
        config = self.config_for(camera_id)
        process = collector_process(config['output_dir'])
        if process:
            process.terminate()
        return {'state': 'stopping' if process else 'stopped'}
