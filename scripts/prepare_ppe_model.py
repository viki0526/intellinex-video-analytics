"""Install the reviewed YOLO26m export or build it from its pinned construction checkpoint."""
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'data/yolo26m-ppe-960.onnx'
REVIEWED = ROOT / 'backend/tests/ppe_capture/models' / TARGET.name
REVIEWED_SHA256 = 'feaf8e5d0388e3fde4150e5fd10e3af77e636fa1e9361b11da1fbf1870c1bfe1'
CHECKPOINT_SHA256 = '87e801a92275b30fe9527b8fd66a49d74324ee4f7850e74ffbdb5ed922f921d5'
CHECKPOINT_URL = ('https://huggingface.co/yihong1120/Construction-Hazard-Detection/'
                  'resolve/212ee245136b4e330f84b409f67f3d35eff59f42/models/yolo26/pt/yolo26m.pt')


def sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def export_checkpoint(directory):
    try:
        import onnx
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("For the one-time export, run: python -m pip install 'ultralytics==8.4.216' onnx") from error

    checkpoint = directory / 'yolo26m-ppe.pt'
    with urlopen(CHECKPOINT_URL, timeout=90) as source, checkpoint.open('wb') as output:
        shutil.copyfileobj(source, output)
    if sha256(checkpoint) != CHECKPOINT_SHA256:
        raise RuntimeError('Checksum mismatch for the YOLO26m construction checkpoint.')
    exported = YOLO(str(checkpoint)).export(format='onnx', imgsz=960, batch=1, device='cpu',
                                            nms=None, simplify=False, dynamic=False, opset=18)
    onnx.checker.check_model(str(exported))
    return Path(exported)


def prepare_ppe_model():
    TARGET.parent.mkdir(exist_ok=True)
    # A new export of the same weights has its own timestamp and file checksum.
    checksum_file = TARGET.with_suffix('.onnx.sha256')
    if TARGET.is_file():
        digest = sha256(TARGET)
        if digest == REVIEWED_SHA256 or (checksum_file.is_file() and digest == checksum_file.read_text().strip()):
            return TARGET

    with TemporaryDirectory(dir=TARGET.parent) as temporary:
        directory = Path(temporary)
        if REVIEWED.is_file():
            candidate = directory / TARGET.name
            shutil.copyfile(REVIEWED, candidate)
            digest = sha256(candidate)
            if digest != REVIEWED_SHA256:
                raise RuntimeError(f'Checksum mismatch for the reviewed YOLO26m export at {REVIEWED}')
        else:
            candidate = export_checkpoint(directory)
            digest = sha256(candidate)
        checksum = directory / checksum_file.name
        checksum.write_text(digest + '\n')
        candidate.replace(TARGET)
        checksum.replace(checksum_file)
    return TARGET


if __name__ == '__main__':
    print(prepare_ppe_model())
