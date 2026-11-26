"""Prepare fixed-camera demos and checksum-verified property/PPE models."""
import hashlib
from pathlib import Path
import sys
import urllib.request

import cv2

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
sys.path.insert(0, str(ROOT / 'backend'))
from app.db import Session, initialize_database
from app.samples import register_samples

MODEL = 'person-vehicle-bike-detection-crossroad-0078'
INTEL = f'https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/{MODEL}/FP16/{MODEL}'
ASSETS = [
    ('property.xml', INTEL + '.xml', 'a0042c37df10e66ea56b9c5119b6afd64b755a30cf9272b5798b0d4cf9f4f218'),
    ('property.bin', INTEL + '.bin', '44b941d3ce4ca18fed6521d4a4597be129beedd78c6da38b4a7e756efa643329'),
    ('ppe.onnx', 'https://huggingface.co/constructelligence/construction-site-safety-hazards/resolve/main/buildvision-hazards-v0.3.onnx',
     '55f4dd2f53158eac4ff093d938b9fbda80c99454a03672145bbc36f539988249'),
    ('entrance.mp4', 'https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/57978890822836f2b4743852f04f62fc511757e4/one-by-one-person-detection.mp4',
     'a5964aa259099a482a8b360ffc2c57b5a30f84d5919236a4dad01f8e929ac07c'),
    ('courtyard.avi', 'https://raw.githubusercontent.com/opencv/opencv/c47c93f0c585864cc0cdde165e9b74f9ab190688/samples/data/vtest.avi',
     '45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf'),
]


def download():
    DATA.mkdir(exist_ok=True)
    for name, url, expected in ASSETS:
        target = DATA / name
        if target.exists() and (not expected or hashlib.sha256(target.read_bytes()).hexdigest() == expected):
            print(f'Already available: {target}')
            continue
        temporary = target.with_suffix('.download')
        print(f'Downloading {name}…')
        try:
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
            if expected and hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f'Checksum mismatch for {name}')
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        print(target)


def prepare_courtyard():
    source = cv2.VideoCapture(str(DATA / 'courtyard.avi'))
    target = DATA / 'courtyard.mp4'
    existing = cv2.VideoCapture(str(target)) if target.exists() else None
    temporary = DATA / 'courtyard.converting.mp4'
    writer = None
    try:
        count = int(source.get(cv2.CAP_PROP_FRAME_COUNT))
        if not source.isOpened() or count <= 0:
            raise RuntimeError('Could not decode courtyard CCTV')
        if existing and existing.isOpened() and int(existing.get(cv2.CAP_PROP_FRAME_COUNT)) == count:
            return
        size = tuple(int(source.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), source.get(cv2.CAP_PROP_FPS), size)
        if not writer.isOpened():
            raise RuntimeError('OpenCV needs an MP4 encoder to prepare the courtyard demo')
        for index in range(count):
            success, frame = source.read()
            if not success:
                raise RuntimeError(f'Could not read courtyard frame {index}')
            writer.write(frame)
        writer.release()
        temporary.replace(target)
    finally:
        if writer:
            writer.release()
        if existing:
            existing.release()
        source.release()
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    download()
    prepare_courtyard()
    initialize_database()
    with Session.begin() as session:
        register_samples(session)
    print('CCTV demos ready: Interior entry and Courtyard drive.')
