import hashlib
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import finetune
import calibrate
from crop_experiment import crop_detections, merge_boxes, tile_origins


@pytest.fixture
def reviewed(tmp_path):
    images, truth = [], {}
    for index in range(7):
        image_id = f'image_{index}'
        path = tmp_path / (image_id + '.jpg')
        cv2.imwrite(str(path), np.full((20, 40, 3), index * 20, np.uint8))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        images.append({'id': image_id, 'path': path.name, 'sha256': digest, 'run_id': 'run_a',
                       'camera_id': f'camera_{index // 2}', 'captured_at_utc': '2026-11-25T08:00:00+00:00',
                       'captured_at_singapore': '2026-11-25T16:00:00+08:00', 'width': 40, 'height': 20})
        truth[image_id] = {'status': 'reviewed' if index < 6 else 'draft', 'revision': 4,
                          'image_sha256': digest, 'notes': '',
                          'annotations': [{'label': c, 'box': [.1, .2, .5, .8]} for c in finetune.CLASSES]
                          if index % 2 == 0 else []}
    (tmp_path / 'dataset.json').write_text(json.dumps({'images': images, 'classes': finetune.CLASSES}))
    (tmp_path / 'ground_truth.json').write_text(json.dumps({'images': truth}))
    splits = tmp_path / 'splits.json'
    splits.write_text(json.dumps({'camera_0/2026-11-25': 'train', 'camera_1/2026-11-25': 'val',
                                 'camera_2/2026-11-25': 'test'}))
    return SimpleNamespace(review=tmp_path, output=tmp_path / 'export', split_file=splits, seed=42)


def test_export_freezes_reviewed_plain_images_and_groups_with_correct_class_boxes(reviewed):
    before = (reviewed.review / 'ground_truth.json').read_bytes()
    finetune.prepare(reviewed)
    manifest = finetune.verify_dataset(reviewed.output)
    assert [manifest['counts'][split]['images'] for split in finetune.SPLITS] == [2, 2, 2]
    assert len(manifest['images']) == 6
    assert (reviewed.review / 'ground_truth.json').read_bytes() == before
    assert (reviewed.output / 'labels/train/image_0.txt').read_text().splitlines()[0] == (
        '0 0.300000000 0.500000000 0.400000000 0.600000000')
    assert (reviewed.output / 'labels/train/image_1.txt').read_text() == ''
    assert all(r['ground_truth']['source_revision'] == 4 for r in manifest['images'])
    assert {r['split'] for r in manifest['images'] if r['camera_id'] == 'camera_0'} == {'train'}
    with pytest.raises(ValueError, match='already exists'):
        finetune.prepare(reviewed)


def test_export_deduplicates_identical_frames_and_detects_conflicting_reviews(reviewed):
    dataset = json.loads((reviewed.review / 'dataset.json').read_text())
    truth = json.loads((reviewed.review / 'ground_truth.json').read_text())
    duplicate = {**dataset['images'][0], 'id': 'duplicate'}
    dataset['images'].append(duplicate)
    truth['images']['duplicate'] = truth['images']['image_0'].copy()
    (reviewed.review / 'dataset.json').write_text(json.dumps(dataset))
    (reviewed.review / 'ground_truth.json').write_text(json.dumps(truth))
    assert len(finetune.reviewed_images(reviewed.review)) == 6
    truth['images']['duplicate']['annotations'] = []
    (reviewed.review / 'ground_truth.json').write_text(json.dumps(truth))
    with pytest.raises(ValueError, match='conflicting'):
        finetune.prepare(reviewed)
    assert not reviewed.output.exists()


def test_assistant_drafts_require_explicit_inclusion_and_keep_their_origin(reviewed):
    path = reviewed.review / 'ground_truth.json'
    truth = json.loads(path.read_text())
    truth['images']['image_6']['annotation_origin'] = 'assistant_visual_review'
    path.write_text(json.dumps(truth))
    assert len(finetune.reviewed_images(reviewed.review)) == 6
    included = finetune.reviewed_images(reviewed.review, include_assistant=True)
    assert len(included) == 7
    annotation = next(r for r in included if r['id'] == 'image_6')['ground_truth']
    assert annotation['source_review_status'] == 'draft'
    assert annotation['annotation_origin'] == 'assistant_visual_review'
    assert json.loads(path.read_text())['images']['image_6']['status'] == 'draft'

@pytest.mark.parametrize('changed', ['image', 'labels', 'configuration'])
def test_changed_training_artifacts_require_a_new_dataset_version(reviewed, changed):
    finetune.prepare(reviewed)
    paths = {'image': 'images/train/image_0.jpg', 'labels': 'labels/train/image_0.txt',
             'configuration': 'data.yaml'}
    (reviewed.output / paths[changed]).write_text('changed')
    with pytest.raises(ValueError, match='changed'):
        finetune.verify_dataset(reviewed.output)


def test_crop_coordinates_return_to_original_frame_and_keep_multiple_workers():
    detector = SimpleNamespace(detect=lambda frame: [
        {'label': 'helmet', 'box': [.25, .1, .75, .9], 'confidence': .9}])
    result = crop_detections(detector, np.zeros((200, 400, 3), np.uint8), (100, 50, 300, 150))[0]
    assert result['box'] == pytest.approx([.375, .3, .625, .7])
    assert result['bbox_xyxy'] == pytest.approx([150, 60, 250, 140])
    other = {**result, 'box': [.05, .05, .1, .1], 'confidence': .8}
    merged = merge_boxes([result, result.copy(), other])
    assert len(merged) == 2
    assert tile_origins(400, 960) == [0]
    assert tile_origins(2560, 960) == [0, 768, 1536, 1600]


def test_calibration_recovers_low_scoring_true_detections_and_keeps_absent_class_defaults():
    person = {'label': 'person', 'box': [.2, .1, .7, .9]}
    head = {'label': 'no-helmet', 'box': [.3, .12, .5, .22]}
    truth = {str(i): {'status': 'reviewed', 'annotations': [person, head]} for i in range(6)}
    predictions = {key: [{**person, 'confidence': .36}, {**head, 'confidence': .42},
                         {'label': 'person', 'box': [.8, .1, .9, .9], 'confidence': .27}]
                   for key in truth}
    thresholds, curves = calibrate.select_thresholds(predictions, truth)
    assert thresholds['person'] == .35
    assert thresholds['no-helmet'] == .4
    assert thresholds['no-vest'] == .65
    assert len(curves['person']) == len(calibrate.GRID)
    before = calibrate.rule_metrics(predictions, truth, calibrate.PPERule.default_thresholds)
    after = calibrate.rule_metrics(predictions, truth, thresholds)
    assert before['hardhat']['tp'] == 0
    assert after['hardhat']['tp'] == 6
    assert after['hardhat']['fp'] == 0


def test_threshold_selection_refuses_test_data(reviewed):
    finetune.prepare(reviewed)
    manifest = finetune.verify_dataset(reviewed.output)
    path = reviewed.output / 'test_predictions.json'
    values = {'split': 'test', 'dataset_sha256': finetune.sha256(reviewed.output / 'manifest.json'),
              'predictions': {i['id']: [] for i in manifest['images'] if i['split'] == 'test'}}
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match='validation data only'):
        calibrate.calibrate(reviewed.output, path, reviewed.output / 'policy.json')
