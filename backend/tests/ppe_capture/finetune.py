"""Export reviewed PPE labels, fine-tune a local checkpoint and compare ONNX candidates."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np

from evaluate import atomic_json, utc_now, validate_truth, write_report
from metrics import evaluate_dataset, plot_report
from model import Detector, canonical_label

HERE = Path(__file__).resolve().parent
CLASSES = ['helmet', 'no-helmet', 'no-vest', 'person', 'vest']
SPLITS = ('train', 'val', 'test')


def sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def reviewed_images(directory, include_assistant=False):
    dataset = json.loads((directory / 'dataset.json').read_text())
    truth = json.loads((directory / 'ground_truth.json').read_text())['images']
    records = []
    seen = {}
    for image in dataset['images']:
        value = truth[image['id']]
        assistant_draft = (include_assistant and value['status'] == 'draft'
                           and value.get('annotation_origin') == 'assistant_visual_review')
        if value['status'] != 'reviewed' and not assistant_draft:
            continue
        clean = validate_truth(value, dataset['classes'])
        annotations = [a for a in clean['annotations'] if a['label'] in CLASSES]
        path = (directory / image['path']).resolve()
        digest = sha256(path)
        if digest != image['sha256'] or digest != value['image_sha256']:
            raise ValueError(f"Image changed since human review: {image['id']}")
        signature = sorted(json.dumps(a, sort_keys=True) for a in annotations)
        if digest in seen:
            if seen[digest] != signature:
                raise ValueError('Identical images have conflicting human labels. Resolve them before export.')
            continue
        seen[digest] = signature
        day = (image.get('captured_at_utc') or image['run_id'])[:10]
        records.append({**image, 'source_path': str(path), 'group': f"{image['camera_id']}/{day}",
                        'ground_truth': {**clean, 'annotations': annotations, 'image_sha256': digest,
                                         'annotation_origin': value.get('annotation_origin', 'human_review'),
                                         'source_review_status': value['status'],
                                         'source_revision': value.get('revision')}})
    if not records:
        raise ValueError('There are no human-reviewed images to export')
    return records


def assign_splits(records, split_file, seed):
    groups = sorted({r['group'] for r in records})
    if split_file:
        assignment = json.loads(split_file.read_text())
        if set(assignment) != set(groups) or any(v not in SPLITS for v in assignment.values()):
            raise ValueError('Split file must map every camera/day group to train, val or test')
    else:
        if len(groups) < 2:
            raise ValueError('Supply reviewed images from another camera/day for a separate validation group')
        random.Random(seed).shuffle(groups)
        count = max(1, round(len(groups) * .2))
        assignment = {group: ('val' if index < count else 'train') for index, group in enumerate(groups)}
    if not {'train', 'val'}.issubset(assignment.values()):
        raise ValueError('The exported dataset needs train and val groups')
    return assignment


def prepare(args):
    records = reviewed_images(args.review.resolve(), getattr(args, 'include_assistant', False))
    assignment = assign_splits(records, args.split_file, args.seed)
    target = args.output.resolve()
    if target.exists():
        raise ValueError(f'Choose a new dataset version. Output already exists: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    exported = []
    with TemporaryDirectory(dir=target.parent, prefix='.ppe-dataset-') as temporary:
        staging = Path(temporary) / 'dataset'
        staging.mkdir()
        for split in SPLITS:
            (staging / 'images' / split).mkdir(parents=True)
            (staging / 'labels' / split).mkdir(parents=True)
            class_counts = Counter()
            for record in records:
                if assignment[record['group']] != split:
                    continue
                image_id = record['id']
                image_path = Path('images') / split / f'{image_id}.jpg'
                shutil.copyfile(record['source_path'], staging / image_path)
                if sha256(staging / image_path) != record['sha256']:
                    raise ValueError(f'Source image changed during export: {image_id}')
                lines = []
                for annotation in record['ground_truth']['annotations']:
                    x1, y1, x2, y2 = annotation['box']
                    lines.append(f"{CLASSES.index(annotation['label'])} {(x1+x2)/2:.9f} {(y1+y2)/2:.9f} "
                                 f"{x2-x1:.9f} {y2-y1:.9f}")
                    class_counts[annotation['label']] += 1
                (staging / 'labels' / split / f'{image_id}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
                exported.append({**record, 'path': image_path.as_posix(), 'split': split})
            counts[split] = {'images': sum(r['split'] == split for r in exported),
                             'boxes': {label: class_counts[label] for label in CLASSES}}
        # Omitting an absolute root keeps the dataset portable to a GPU machine.
        yaml = 'train: images/train\nval: images/val\n'
        if counts['test']['images']:
            yaml += 'test: images/test\n'
        yaml += 'names:\n' + ''.join(f'  {index}: {label}\n' for index, label in enumerate(CLASSES))
        (staging / 'data.yaml').write_text(yaml)
        manifest = {'schema_version': 1, 'created_at_utc': utc_now(), 'classes': CLASSES,
                    'source_review_directory': str(args.review.resolve()), 'groups': assignment,
                    'seed': args.seed, 'counts': counts, 'images': exported,
                    'yaml_sha256': sha256(staging / 'data.yaml'),
                    'assistant_annotations_included': getattr(args, 'include_assistant', False),
                    'scope': 'Five PPE classes. Annotations must cover all visible target objects in each reviewed image.'}
        atomic_json(staging / 'manifest.json', manifest)
        staging.rename(target)
    print(json.dumps({'dataset': str(target), 'counts': counts, 'groups': assignment}, indent=2))
    if not counts['test']['images']:
        print('A final test split can be supplied with --split-file using another recording group.')


def verify_dataset(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['classes'] != CLASSES:
        raise ValueError('The dataset class order differs from this PPE training pipeline')
    if sha256(directory / 'data.yaml') != manifest['yaml_sha256']:
        raise ValueError('Dataset configuration changed. Export a new dataset version.')
    for image in manifest['images']:
        if sha256(directory / image['path']) != image['sha256']:
            raise ValueError(f"Exported training image changed: {image['id']}")
        label_path = directory / 'labels' / image['split'] / (image['id'] + '.txt')
        expected_lines = []
        for annotation in image['ground_truth']['annotations']:
            x1, y1, x2, y2 = annotation['box']
            expected_lines.append(f"{CLASSES.index(annotation['label'])} {(x1+x2)/2:.9f} {(y1+y2)/2:.9f} "
                                  f"{x2-x1:.9f} {y2-y1:.9f}")
        if label_path.read_text().splitlines() != expected_lines:
            raise ValueError(f"Exported labels changed: {image['id']}. Export a new reviewed dataset version.")
    return manifest


def train(args):
    from ultralytics import YOLO
    directory = args.dataset.resolve()
    manifest = verify_dataset(directory)
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file() or checkpoint.suffix != '.pt':
        raise ValueError('Training requires an existing local .pt checkpoint')
    target = args.output.resolve()
    if target.exists():
        raise ValueError(f'Choose a new training run directory: {target}')
    config = {'data': str(directory / 'data.yaml'), 'epochs': args.epochs, 'imgsz': getattr(args, 'imgsz', 960),
              'batch': args.batch, 'device': args.device, 'workers': 0, 'patience': 10,
              'optimizer': 'AdamW', 'lr0': .0001, 'cls_remap': True, 'seed': manifest['seed'],
              'freeze': getattr(args, 'freeze', 0),
              'project': str(target.parent), 'name': target.name, 'exist_ok': False}
    print(json.dumps({'checkpoint': str(checkpoint), 'training': config, 'counts': manifest['counts']}, indent=2))
    if args.dry_run:
        return
    model = YOLO(str(checkpoint))
    parent_labels = dict(model.names)
    # Ultralytics transfers classification rows by name when class counts change.
    # Align publisher aliases with the reviewed labels before transferring them.
    model.model.names = {index: canonical_label(name) for index, name in parent_labels.items()}
    model.train(**config)
    atomic_json(target / 'provenance.json', {
        'created_at_utc': utc_now(), 'parent_checkpoint_sha256': sha256(checkpoint),
        'dataset_manifest_sha256': sha256(directory / 'manifest.json'), 'classes': CLASSES,
        'parent_class_names': parent_labels, 'training': config,
    })
    print(f'Candidate checkpoint: {target / "weights/best.pt"}')


def export(args):
    from ultralytics import YOLO
    checkpoint = args.checkpoint.resolve()
    target = args.output.resolve()
    if not checkpoint.is_file() or checkpoint.suffix != '.pt':
        raise ValueError('Export requires an existing local .pt checkpoint')
    if target.suffix != '.onnx' or target.exists() or target.with_suffix('.json').exists():
        raise ValueError('Choose a new .onnx output path')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix='.ppe-export-') as temporary:
        local = Path(temporary) / 'candidate.pt'
        shutil.copyfile(checkpoint, local)
        model = YOLO(str(local))
        if list(model.names.values()) != CLASSES:
            raise ValueError('Checkpoint classes do not match the five-class PPE training dataset')
        path = Path(model.export(format='onnx', imgsz=960, batch=1, device='cpu', nms=None,
                                 dynamic=False, simplify=False, opset=18))
        detector = Detector(path)
        detector.detect(np.zeros((960, 960, 3), np.uint8))
        metadata = {'architecture': model.model.yaml.get('yaml_file'), 'scale': model.model.yaml.get('scale'),
                    'created_at_utc': utc_now(),
                    'sha256': detector.sha256, 'checkpoint_sha256': sha256(checkpoint),
                    'classes': detector.labels, 'input_size': detector.input_size, 'nms_iou': .45,
                    'confidence': .25, 'file': target.name}
        path.replace(target)
    atomic_json(target.with_suffix('.json'), metadata)
    print(f'Exported candidate: {target}')


def compare(args):
    directory = args.dataset.resolve()
    manifest = verify_dataset(directory)
    images = [i for i in manifest['images'] if i['split'] == args.split]
    if not images:
        raise ValueError(f'The dataset has no {args.split} images')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    truth = {i['id']: {**i['ground_truth'], 'status': 'reviewed'} for i in images}
    origins = Counter(i['ground_truth'].get('annotation_origin', 'human_review') for i in images)
    atomic_json(output / 'ground_truth_used.json', truth)
    pending = sum(i['ground_truth'].get('source_review_status', 'reviewed') != 'reviewed' for i in images)
    summary = {'split': args.split, 'dataset_sha256': sha256(directory / 'manifest.json'),
               'annotation_origins': dict(origins), 'pending_human_review': pending,
               'prediction_confidence_floor': .25, 'models': {}}
    for name, path in [('baseline', args.baseline), ('candidate', args.model)]:
        detector = Detector(path)
        if not set(CLASSES).issubset(detector.labels):
            raise ValueError(f'{name} lacks required PPE classes')
        for _ in range(3):
            detector.detect(np.zeros((detector.input_size[1], detector.input_size[0], 3), np.uint8))
        predictions, latency, per_image_latency = {}, [], {}
        for index, image in enumerate(images, 1):
            frame = cv2.imread(str(directory / image['path']))
            if frame is None:
                raise ValueError(f"Cannot decode {image['path']}")
            started = time.perf_counter()
            detections = detector.detect(frame)
            latency.append((time.perf_counter() - started) * 1000)
            per_image_latency[image['id']] = latency[-1]
            predictions[image['id']] = [d for d in detections if d['label'] in CLASSES]
            print(f'{name}: {index}/{len(images)}', flush=True)
        report = evaluate_dataset(predictions, truth, CLASSES)
        report['dataset_scope'] = (f"Split {args.split}. Initial annotation sources by image: {dict(origins)}. "
                                   f"Human-reviewed images: {len(images) - pending}/{len(images)}.")
        if pending:
            report['annotation_source'] = 'Assistant visual annotations, pending human verification'
            report['definitions']['scope'] = report['annotation_source']
        folder = output / name
        folder.mkdir()
        atomic_json(folder / 'predictions.json', predictions)
        atomic_json(folder / 'latency_ms.json', per_image_latency)
        atomic_json(folder / 'metrics.json', report)
        write_report(report, manifest, plot_report(report, folder), folder)
        summary['models'][name] = {'sha256': detector.sha256, 'per_class': report['per_class'],
                                   'micro': report['micro'], 'median_latency_ms': float(np.median(latency))}
    atomic_json(output / 'summary.json', summary)
    print(output / 'summary.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--review', type=Path, default=HERE / 'evaluation')
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--split-file', type=Path, help='JSON mapping camera_id/UTC-day groups to train, val or test')
    prep.add_argument('--seed', type=int, default=42)
    prep.add_argument('--include-assistant', action='store_true',
                      help='Include visually annotated assistant drafts, preserving their provenance')
    prep.set_defaults(function=prepare)
    training = commands.add_parser('train')
    training.add_argument('--dataset', type=Path, required=True)
    training.add_argument('--checkpoint', type=Path, default=HERE / 'models/yolo26m-ppe.pt')
    training.add_argument('--output', type=Path, required=True)
    training.add_argument('--device', default='cpu', help='cpu, mps, or a CUDA device such as 0')
    training.add_argument('--epochs', type=int, default=50)
    training.add_argument('--batch', type=int, default=2)
    training.add_argument('--imgsz', type=int, default=960)
    training.add_argument('--freeze', type=int, default=0, help='Number of initial layers to freeze')
    training.add_argument('--dry-run', action='store_true')
    training.set_defaults(function=train)
    exporting = commands.add_parser('export')
    exporting.add_argument('--checkpoint', type=Path, required=True)
    exporting.add_argument('--output', type=Path, required=True)
    exporting.set_defaults(function=export)
    comparison = commands.add_parser('compare')
    comparison.add_argument('--dataset', type=Path, required=True)
    comparison.add_argument('--model', type=Path, required=True)
    comparison.add_argument('--baseline', type=Path, default=HERE / 'models/yolo26m-ppe-960.onnx')
    comparison.add_argument('--split', choices=['val', 'test'], default='test')
    comparison.add_argument('--output', type=Path, required=True)
    comparison.set_defaults(function=compare)
    args = parser.parse_args()
    if args.command == 'train' and (args.epochs <= 0 or args.batch <= 0):
        parser.error('Epoch and batch counts must be positive')
    if args.command == 'train' and (args.imgsz <= 0 or args.imgsz % 32 or args.freeze < 0):
        parser.error('Image size must be a positive multiple of 32 and freeze must be nonnegative')
    try:
        args.function(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
