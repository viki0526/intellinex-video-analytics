"""Entry point for the separate collision pilot. Run --help for commands."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))


def setup_model():
    from collision.storage import atomic_json, utc_now
    import shutil
    path = ROOT / 'data/collision/models/yolo26s-seg.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen('https://api.github.com/repos/ultralytics/assets/releases/tags/v8.4.0', timeout=45) as response:
        release = json.load(response)
    asset = next(a for a in release['assets'] if a['name'] == path.name)
    expected = asset.get('digest', '').removeprefix('sha256:')
    if path.exists() and expected and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        print(path)
        return
    temporary = path.with_suffix('.download')
    request = urllib.request.Request(asset['browser_download_url'] + '?download=1&collision=' + str(time.time_ns()), headers={'Cache-Control': 'no-cache'})
    try:
        with urllib.request.urlopen(request, timeout=90) as source, temporary.open('wb') as output:
            shutil.copyfileobj(source, output)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if temporary.stat().st_size != asset['size'] or not expected or digest != expected:
            raise ValueError('Official model download failed its release size/checksum check')
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError('Checkpoint archive is corrupt')
        temporary.replace(path)
        atomic_json(path.with_suffix('.json'), {'source': asset['browser_download_url'], 'sha256': digest,
                                                'downloaded_at_utc': utc_now(), 'task': 'segment'})
    finally:
        temporary.unlink(missing_ok=True)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'backend/collision/config.json')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('setup-model')
    run = commands.add_parser('run')
    run.add_argument('--duration', type=float)
    run.add_argument('--background', action='store_true')
    run.add_argument('--fixture', type=Path, help='Explicit synthetic observations for pipeline tests, not model evaluation')
    serve = commands.add_parser('serve')
    serve.add_argument('--port', type=int, default=8767)
    commands.add_parser('status')
    commands.add_parser('stop')
    demo = commands.add_parser('demo')
    demo.add_argument('--output', type=Path, default=ROOT / 'data/collision/demo')
    demo.add_argument('--polygon', action='store_true', help='Exercise coordinate-free polygon/image-path prediction')
    args = parser.parse_args()
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'data/collision/runtime/yolo'))
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'data/collision/runtime/mpl'))
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = '2'
    if args.command == 'setup-model':
        return setup_model()
    if args.command == 'demo':
        from collision.demo import demo
        return demo(args.output.resolve(), polygon=args.polygon)
    from collision.config import load_config
    from collision.storage import atomic_json
    config = load_config(args.config)
    output = Path(config['output_dir'])
    if args.command == 'serve':
        from collision.server import serve
        return serve(config, args.port)
    if args.command == 'status':
        print((output / 'status.json').read_text() if (output / 'status.json').exists() else '{"state":"not_started"}')
        return
    if args.command == 'stop':
        import psutil
        value = json.loads((output / 'status.json').read_text())
        try:
            process = psutil.Process(value['pid'])
            if abs(process.create_time() - value['process_created_at_epoch']) > .01 or not any('collision' in arg for arg in process.cmdline()):
                raise ValueError('PID no longer belongs to this collector')
            if value['state'] in ('stopped', 'error'):
                print('Collector is already stopped')
                return
            process.terminate()
            print('Stopping collector and finalizing pending clips. Use status to follow completion.')
        except psutil.NoSuchProcess:
            print('Collector is not running')
        return
    if args.duration is not None and args.duration <= 0:
        parser.error('--duration must be positive')
    if args.background:
        output.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()), '--config', str(args.config.resolve()), 'run']
        if args.duration is not None:
            command += ['--duration', str(args.duration)]
        if args.fixture:
            command += ['--fixture', str(args.fixture.resolve())]
        logpath = output / 'collector.log'
        with logpath.open('ab') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, 'PYTHONUNBUFFERED': '1'}, start_new_session=True)
        atomic_json(output / 'process.json', {'pid': process.pid, 'command': command, 'log': str(logpath)})
        time.sleep(.3)
        if process.poll() is not None:
            raise RuntimeError(f'Collector exited. Inspect {logpath}')
        print(f'Collector PID {process.pid}\nLog {logpath}')
        return
    detector = None
    if args.fixture:
        from collision.demo import FixtureDetector
        detector = FixtureDetector(json.loads(args.fixture.read_text()))
    from collision.runner import run
    print(run(config, args.duration, detector), flush=True)


if __name__ == '__main__':
    main()
