"""Local calibration and candidate review. No operational alert endpoints."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import shutil
import threading
from urllib.parse import unquote, urlsplit

from .config import public_config
from .geometry import Calibration
from .image_risk import GroundArea
from .storage import atomic_json, utc_now

HERE = Path(__file__).resolve().parent
TAGS = {'banksman', 'maintenance', 'safe_pass', 'near_miss', 'occlusion', 'wrong_geometry', 'collision'}


def create_server(config, port=8767, manager=None):
    output = Path(config['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def event_path(output, run_id, event_id):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', run_id) or not re.fullmatch(r'[A-Za-z0-9_-]+', event_id):
            raise ValueError('Invalid event identifier')
        path = output / 'runs' / run_id / 'events' / event_id
        if not (path / 'event.json').is_file():
            raise FileNotFoundError('Event not found')
        return path

    class Handler(BaseHTTPRequestHandler):
        def context(self):
            from urllib.parse import parse_qs
            camera_id = parse_qs(urlsplit(self.path).query).get('camera_id', [str(config['camera_id'])])[0]
            selected = manager.config_for(int(camera_id)) if manager else config
            return selected, Path(selected['output_dir'])

        def log_message(self, *_):
            pass

        def send_json(self, code, value):
            data = json.dumps(value, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def file(self, path):
            size = path.stat().st_size
            start, end = 0, size - 1
            partial = self.headers.get('Range')
            if partial:
                match = re.fullmatch(r'bytes=(\d+)-(\d*)', partial)
                if not match:
                    return self.send_json(416, {'error': 'Unsupported range'})
                start = int(match[1]);end = min(end, int(match[2])) if match[2] else end
                if start >= size or start > end:
                    return self.send_json(416, {'error': 'Range outside file'})
            self.send_response(206 if partial else 200)
            self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(end - start + 1))
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Cache-Control', 'no-store')
            if partial:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            with path.open('rb') as source:
                source.seek(start)
                remaining = end - start + 1
                while remaining:
                    block = source.read(min(65536, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)

        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            try:
                config, output = self.context()
                if path == '/':
                    return self.file(HERE / 'review.html')
                if path == '/api/cameras':
                    return self.send_json(200, manager.cameras() if manager else [{'id': config['camera_id'], 'name': config.get('camera_name', str(config['camera_id']))}])
                if path == '/api/status':
                    status = json.loads((output / 'status.json').read_text()) if (output / 'status.json').exists() else {'state': 'not_started'}
                    status['config'] = public_config(config)
                    status['benchmark'] = json.loads((output / 'benchmark.json').read_text()) if (output / 'benchmark.json').exists() else None
                    status['calibration_available'] = Path(config['calibration']).exists()
                    status['ground_area_available'] = Path(config.get('ground_area', output / 'ground_area.json')).exists()
                    status['geometry_mode'] = config.get('geometry_mode', 'metric')
                    status['controls_available'] = manager is not None and not config.get('app_managed')
                    if manager:
                        from .manager import collector_process
                        status['collector_running'] = collector_process(output) is not None
                    return self.send_json(200, status)
                if path == '/api/ground-area':
                    target = Path(config.get('ground_area', output / 'ground_area.json'))
                    area = json.loads(target.read_text()) if target.exists() else None
                    reference = json.loads((output / 'reference.json').read_text()) if (output / 'reference.json').exists() else None
                    return self.send_json(200, {'ground_area': None if config.get('app_managed') else area,
                                                'managed_in_app': bool(config.get('app_managed')), 'reference': reference})
                if path == '/api/calibration':
                    value = json.loads(Path(config['calibration']).read_text()) if Path(config['calibration']).exists() else None
                    reference = json.loads((output / 'reference.json').read_text()) if (output / 'reference.json').exists() else None
                    return self.send_json(200, {'calibration': value, 'reference': reference})
                if path == '/api/events':
                    values = []
                    for file in sorted((output / 'runs').glob('*/events/*/event.json'), reverse=True)[:200]:
                        value = json.loads(file.read_text())
                        value['review'] = json.loads(file.with_name('review.json').read_text()) if file.with_name('review.json').exists() else {'status': 'unreviewed', 'tags': [], 'notes': '', 'revision': 0}
                        values.append(value)
                    return self.send_json(200, values)
                if path in ('/preview.jpg', '/annotated.jpg', '/reference.jpg'):
                    return self.file(output / path[1:])
                match = re.fullmatch(r'/events/([^/]+)/([^/]+)/(clip\.mp4|source\.mkv|plain\.jpg|annotated\.jpg|tracks\.json|event\.json)', path)
                if match:
                    return self.file(event_path(output, match[1], match[2]) / match[3])
                return self.send_json(404, {'error': 'Not found'})
            except (FileNotFoundError, KeyError):
                self.send_json(404, {'error': 'No image/event available yet. Start the collector first'})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except ValueError as error:
                self.send_json(400, {'error': str(error)})

        def do_POST(self):
            try:
                origin = self.headers.get('Origin')
                if origin and origin != f'http://{self.headers.get("Host")}':
                    return self.send_json(403, {'error': 'Cross-origin writes are disabled'})
                if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                    return self.send_json(415, {'error': 'Send JSON'})
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length < 1024 * 1024:
                    return self.send_json(413, {'error': 'Invalid request size'})
                body = json.loads(self.rfile.read(length))
                path = urlsplit(self.path).path
                with lock:
                    config, output = self.context()
                    control = re.fullmatch(r'/api/cameras/(\d+)/(start|stop)', path)
                    if control and manager:
                        if manager.config_for(int(control[1])).get('app_managed'):
                            return self.send_json(409, {'error': 'Use Start/Stop monitoring in the main app for this camera'})
                        result = manager.start(int(control[1])) if control[2] == 'start' else manager.stop(int(control[1]))
                        return self.send_json(200, result)
                    if path == '/api/ground-area':
                        if config.get('app_managed'):
                            return self.send_json(409, {'error': 'Edit ground ROIs in Camera settings → Event detection → Collision risk detection'})
                        reference = json.loads((output / 'reference.json').read_text())
                        value = {'points': body['points'], 'reference_size': reference['reference_size'],
                                 'source_binding': reference['source_binding'], 'camera_id': reference['camera_id'],
                                 'reference_sha256': hashlib.sha256((output / 'reference.jpg').read_bytes()).hexdigest(),
                                 'created_at_utc': utc_now(), 'mode': 'image_plane',
                                 'qualification': 'ground_contact_anchor_inside_polygon'}
                        area = GroundArea(value)
                        target = Path(config.get('ground_area', output / 'ground_area.json'))
                        if target.exists():
                            shutil.copy2(target, target.with_name('ground_area_' + utc_now().replace(':', '') + '.json'))
                        atomic_json(target, value)
                        return self.send_json(200, {**value, 'id': area.id})
                    if path == '/api/calibration':
                        reference = json.loads((output / 'reference.json').read_text())
                        value = {**body, 'reference_size': reference['reference_size'],
                                 'source_binding': reference['source_binding'], 'camera_id': reference['camera_id'],
                                 'reference_sha256': hashlib.sha256((output / 'reference.jpg').read_bytes()).hexdigest(),
                                 'created_at_utc': utc_now()}
                        calibration = Calibration(value)
                        value['fit_error_m'] = calibration.fit_error_m
                        value['validation_note'] = calibration.validation_note
                        target = Path(config['calibration'])
                        if target.exists():
                            backup = target.with_name('calibration_' + utc_now().replace(':', '') + '.json')
                            shutil.copy2(target, backup)
                        atomic_json(target, value)
                        return self.send_json(200, value)
                    if path == '/api/capture-reference':
                        if not (output / 'preview.jpg').exists():
                            raise FileNotFoundError('No clean collector preview is available')
                        shutil.copy2(output / 'preview.jpg', output / 'reference.jpg')
                        shutil.copy2(output / 'preview.json', output / 'reference.json')
                        target = Path(config['calibration'])
                        if target.exists():
                            target.replace(target.with_name('calibration_before_reference_' + utc_now().replace(':', '') + '.json'))
                        return self.send_json(200, {'state': 'reference_captured', 'calibration_reset': True})
                    match = re.fullmatch(r'/api/events/([^/]+)/([^/]+)/review', path)
                    if match:
                        directory = event_path(output, *match.groups())
                        previous = json.loads((directory / 'review.json').read_text()) if (directory / 'review.json').exists() else {'revision': 0}
                        if body.get('revision') != previous['revision']:
                            return self.send_json(409, {'error': 'Review changed. Reload before saving'})
                        if body.get('status') not in ('valid', 'invalid', 'unsure') or not isinstance(body.get('tags', []), list) or not set(body.get('tags', [])).issubset(TAGS):
                            raise ValueError('Invalid review status or context tag')
                        notes = body.get('notes', '')
                        if not isinstance(notes, str) or len(notes) > 4000:
                            raise ValueError('Notes must contain at most 4000 characters')
                        value = {'status': body['status'], 'tags': body.get('tags', []), 'notes': notes,
                                 'revision': previous['revision'] + 1, 'updated_at_utc': utc_now()}
                        atomic_json(directory / 'review.json', value)
                        return self.send_json(200, value)
                self.send_json(404, {'error': 'Not found'})
            except FileNotFoundError as error:
                self.send_json(404, {'error': str(error)})
            except (ValueError, KeyError, TypeError) as error:
                self.send_json(400, {'error': str(error)})

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    return server


def serve(config, port=8767):
    from .manager import PilotManager
    manager = PilotManager(config) if config.get('source_ref', '').startswith('app_camera:') else None
    server = create_server(config, port, manager=manager)
    print(f'Collision calibration/review http://127.0.0.1:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
