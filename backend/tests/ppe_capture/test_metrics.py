import json

import pytest

from metrics import box_iou, evaluate_dataset


def prediction(label='person', confidence=.9, box=None):
    return {'label': label, 'confidence': confidence, 'box': box or [0, 0, 1, 1]}


def truth(annotations=None, status='reviewed'):
    return {'status': status, 'annotations': annotations if annotations is not None else [
        {'label': 'person', 'box': [0, 0, 1, 1]}]}


def test_duplicate_predictions_match_truth_once():
    report = evaluate_dataset({'a': [prediction(confidence=.8), prediction(confidence=.9)]}, {'a': truth()}, ['person'])
    row = report['per_class']['person']
    assert (row['tp'], row['fp'], row['fn']) == (1, 1, 0)
    assert row['precision'] == .5
    assert row['recall'] == 1
    assert row['f1'] == pytest.approx(2 / 3)
    assert report['detection_results'][0]['confidence'] == .9
    assert report['detection_results'][0]['outcome'] == 'tp'
    json.dumps(report, allow_nan=False)


def test_wrong_class_counts_as_false_positive_and_false_negative():
    report = evaluate_dataset({'a': [prediction('helmet')]}, {'a': truth()}, ['person', 'helmet'])
    assert report['per_class']['person']['fn'] == 1
    assert report['per_class']['helmet']['fp'] == 1
    assert report['micro']['f1'] == 0


def test_reviewed_empty_truth_scores_predictions_as_false_positives():
    report = evaluate_dataset({'a': [prediction()]}, {'a': truth([])}, ['person'])
    row = report['per_class']['person']
    assert row['fp'] == 1
    assert row['precision'] == 0
    assert row['recall'] is None
    assert row['f1'] == 0


def test_drafts_and_excluded_images_never_affect_metrics():
    predictions = {image_id: [prediction()] for image_id in ('a', 'b', 'c')}
    truths = {'a': truth(), 'b': truth([], 'draft'), 'c': truth([], 'excluded')}
    report = evaluate_dataset(predictions, truths, ['person'])
    assert report['micro']['precision'] == 1
    assert report['coverage'] == {'total_images': 3, 'reviewed_images': 1, 'excluded_images': 1, 'draft_images': 1}
    assert set(report['per_image']) == {'a'}


def test_no_reviewed_images_rejects_evaluation():
    with pytest.raises(ValueError, match='No reviewed images'):
        evaluate_dataset({'a': [prediction()]}, {'a': truth(status='draft')}, ['person'])


def test_iou_threshold_includes_boundary_and_confidence_filters_before_matching():
    report = evaluate_dataset({'a': [prediction(confidence=.25, box=[0, 0, .5, 1]),
                                    prediction(confidence=.24)]}, {'a': truth()}, ['person'])
    assert box_iou([0, 0, 1, 1], [0, 0, .5, 1]) == .5
    assert report['micro']['tp'] == 1
    assert report['micro']['fp'] == 0
    assert report['micro']['mean_matched_iou'] == .5


def test_undefined_metrics_and_macro_counts():
    report = evaluate_dataset({'a': []}, {'a': truth()}, ['person', 'helmet'])
    assert report['per_class']['person']['f1'] == 0
    assert report['per_class']['person']['precision'] is None
    assert report['per_class']['helmet']['f1'] is None
    assert report['macro']['precision'] is None
    assert report['macro']['recall'] == 0
    assert report['macro']['recall_classes'] == 1
    assert report['macro']['f1_classes'] == 1


def test_missing_predictions_must_not_silently_score_as_misses():
    with pytest.raises(ValueError, match='Predictions are missing'):
        evaluate_dataset({}, {'a': truth()}, ['person'])


def test_invalid_ground_truth_box_is_rejected():
    with pytest.raises(ValueError, match='positive width'):
        evaluate_dataset({'a': []}, {'a': truth([{'label': 'person', 'box': [.5, 0, .2, 1]}])}, ['person'])


def test_unmatched_prediction_can_match_next_unused_ground_truth():
    truths = truth([{'label': 'person', 'box': [0, 0, .6, 1]},
                    {'label': 'person', 'box': [.4, 0, 1, 1]}])
    detections = [prediction(box=[0, 0, .6, 1]), prediction(confidence=.8, box=[.4, 0, 1, 1])]
    report = evaluate_dataset({'a': detections}, {'a': truths}, ['person'])
    assert report['micro']['tp'] == 2
    assert report['micro']['fp'] == report['micro']['fn'] == 0
