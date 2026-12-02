"""Object-detection metrics against explicitly reviewed bounding-box labels."""
import math
from pathlib import Path
import textwrap

import numpy as np


def box_iou(a, b):
    """Intersection over union measures box overlap, from zero to one."""
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def validate_box(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError('Each box must contain four normalized xyxy coordinates')
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or not 0 <= value <= 1 for value in box):
        raise ValueError('Box coordinates must be finite numbers between zero and one')
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError('Boxes must have positive width and height')


def _scores(tp, fp, fn, matched_ious):
    # Precision answers how many reported objects are correct. Recall answers
    # how many human-labelled objects were found. F1 balances both quantities.
    # F1 is zero when there are errors but no true positives, even when either
    # precision or recall is undefined. With no labels and no predictions it
    # is undefined, since there is nothing to measure for that class.
    return {
        'tp': tp, 'fp': fp, 'fn': fn,
        'support': tp + fn, 'predicted_boxes': tp + fp,
        'precision': tp / (tp + fp) if tp + fp else None,
        'recall': tp / (tp + fn) if tp + fn else None,
        'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        'mean_matched_iou': sum(matched_ious) / len(matched_ious) if matched_ious else None,
    }


def evaluate_dataset(predictions, ground_truth, classes, confidence=.25, iou_threshold=.5):
    """Match confidence-ranked predictions to reviewed truth, once per object.

    Each match requires the same class and IoU >= the chosen threshold. A
    wrong class creates a false positive for the predicted class and a false
    negative for the labelled class. Draft and excluded images do not score.
    """
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError('Confidence threshold must be between zero and one')
    if not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError('IoU threshold must be greater than zero and at most one')
    if not classes or len(classes) != len(set(classes)):
        raise ValueError('Supply a nonempty list of unique class names')
    reviewed = sorted(image_id for image_id, truth in ground_truth.items() if truth.get('status') == 'reviewed')
    if not reviewed:
        raise ValueError('No reviewed images. Correct the draft labels and mark images reviewed before evaluating.')
    missing = set(reviewed) - predictions.keys()
    if missing:
        raise ValueError(f'Predictions are missing for {len(missing)} reviewed images. Run preparation first.')
    counts = {label: {'tp': 0, 'fp': 0, 'fn': 0, 'ious': []} for label in classes}
    per_image = {}
    detection_results = []
    for image_id in reviewed:
        annotations = ground_truth[image_id].get('annotations', [])
        candidates = predictions[image_id]
        for item in annotations + candidates:
            if item.get('label') not in counts:
                raise ValueError(f'Unknown class {item.get("label")!r} in image {image_id}')
            validate_box(item.get('box'))
        for item in candidates:
            score = item.get('confidence')
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f'Invalid prediction confidence in image {image_id}')
        candidates = sorted((item for item in candidates if item['confidence'] >= confidence),
                            key=lambda item: item['confidence'], reverse=True)
        used = set()
        image_tp = image_fp = 0
        for item in candidates:
            possible = [(box_iou(item['box'], truth['box']), index) for index, truth in enumerate(annotations)
                        if index not in used and truth['label'] == item['label']]
            overlap, index = max(possible, default=(0.0, -1))
            matched = index >= 0 and overlap >= iou_threshold
            count = counts[item['label']]
            if matched:
                used.add(index)
                count['tp'] += 1
                count['ious'].append(overlap)
                image_tp += 1
            else:
                count['fp'] += 1
                image_fp += 1
            detection_results.append({
                'image_id': image_id, 'label': item['label'], 'confidence': item['confidence'],
                'box': item['box'], 'outcome': 'tp' if matched else 'fp',
                'matched_truth_index': index if matched else None,
                'matched_iou': overlap if matched else None,
            })
        for index, truth in enumerate(annotations):
            if index not in used:
                counts[truth['label']]['fn'] += 1
        per_image[image_id] = {
            'tp': image_tp, 'fp': image_fp, 'fn': len(annotations) - len(used),
            'support': len(annotations), 'predicted_boxes': len(candidates),
        }
    per_class = {label: _scores(row['tp'], row['fp'], row['fn'], row['ious']) for label, row in counts.items()}
    totals = {key: sum(row[key] for row in counts.values()) for key in ('tp', 'fp', 'fn')}
    all_ious = [iou for row in counts.values() for iou in row['ious']]
    macro = {}
    for metric in ('precision', 'recall', 'f1'):
        values = [row[metric] for row in per_class.values() if row[metric] is not None]
        macro[metric] = sum(values) / len(values) if values else None
        macro[metric + '_classes'] = len(values)
    return {
        'schema_version': 1,
        'thresholds': {'confidence': confidence, 'iou': iou_threshold},
        'coverage': {
            'total_images': len(ground_truth), 'reviewed_images': len(reviewed),
            'excluded_images': sum(truth.get('status') == 'excluded' for truth in ground_truth.values()),
            'draft_images': sum(truth.get('status') not in ('reviewed', 'excluded') for truth in ground_truth.values()),
        },
        'classes': list(classes), 'per_class': per_class,
        'micro': _scores(totals['tp'], totals['fp'], totals['fn'], all_ious), 'macro': macro,
        'per_image': per_image, 'detection_results': detection_results,
        'definitions': {
            'tp': 'Correct class with IoU at least the threshold, matched one-to-one with a reviewed box.',
            'fp': 'Prediction without an eligible match, including duplicate detections and wrong classes.',
            'fn': 'Reviewed box without an eligible prediction.',
            'precision': 'TP / (TP + FP). Undefined when there are no predictions.',
            'recall': 'TP / (TP + FN). Undefined when there are no reviewed boxes for the class.',
            'f1': '2 TP / (2 TP + FP + FN). Undefined when there are no reviewed boxes or predictions.',
            'mean_matched_iou': 'Average intersection-over-union of true-positive box matches only.',
            'micro': 'Sum TP, FP and FN across classes, then calculate scores.',
            'macro': 'Unweighted mean over classes where each individual metric is defined. Class counts are included.',
            'scope': 'Full-image object detection on reviewed captures. Frames were selected by person-in-ROI detection, so results describe this selected dataset.',
            'confidence': 'The model score used to filter predictions. It is not measured accuracy.',
            'matching': 'Within each image, highest-confidence predictions claim the highest-IoU unused truth of the same class.',
        },
    }


def plot_report(report, output_dir):
    """Save explained metric charts and return their filenames."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    classes = report['classes']
    count = len(classes)
    rows = [report['per_class'][label] for label in classes]
    positions = np.arange(count)
    reviewed_count = report['coverage']['reviewed_images']
    image_word = 'image' if reviewed_count == 1 else 'images'
    title = (f"{reviewed_count} reviewed {image_word} · "
             f"confidence ≥ {report['thresholds']['confidence']:g} · IoU ≥ {report['thresholds']['iou']:g}")
    if report.get('annotation_source'):
        title += '\n' + report['annotation_source']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.facecolor': 'white'})

    def finish(fig, name, explanation):
        # Keep the metric definitions inside each exported image so it remains
        # interpretable when copied into a notebook or shared independently.
        fig.suptitle(title, fontsize=12, y=.97)
        fig.text(.03, .035, textwrap.fill(explanation, width=135), ha='left', va='bottom', fontsize=10)
        fig.subplots_adjust(left=.16, right=.97, top=.88, bottom=.19, wspace=.24)
        fig.savefig(output_dir / name, dpi=160)
        plt.close(fig)
        return name

    fig, axes = plt.subplots(1, 4, figsize=(15, max(7, count * .38 + 2)), sharey=True)
    for axis, metric, name, color in zip(axes,
            ('precision', 'recall', 'f1', 'mean_matched_iou'),
            ('Precision', 'Recall', 'F1 score', 'Mean matched IoU'),
            ('#2563eb', '#08916c', '#7c3aed', '#c27614')):
        values = [row[metric] for row in rows]
        axis.barh(positions, [value or 0 for value in values], color=color, height=.6)
        axis.set_title(name)
        axis.set_xlim(0, 1.2)
        axis.set_xticks([0, .5, 1])
        axis.grid(axis='x', alpha=.2)
        axis.set_axisbelow(True)
        for y, value in zip(positions, values):
            axis.text((value or 0) + .025, y, 'N/A' if value is None else f'{value:.2f}', va='center', fontsize=9)
    axes[0].set_yticks(positions, classes)
    axes[0].invert_yaxis()
    names = [finish(fig, 'per_class_metrics.png',
        'Precision is the fraction of predictions that are correct. Recall is the fraction of reviewed objects found. '
        'F1 balances precision and recall. Mean matched IoU measures box overlap for correct matches. '
        'All scores range from 0 to 1. N/A means the required denominator is zero. Review object counts alongside these scores.')]

    fig, axis = plt.subplots(figsize=(12, max(7, count * .48 + 2)))
    largest = max((row[key] for row in rows for key in ('tp', 'fp', 'fn')), default=0)
    for offset, key, label, color in [(-.24, 'tp', 'Correct predictions (TP)', '#08916c'),
                                     (0, 'fp', 'Extra or wrong predictions (FP)', '#d34646'),
                                     (.24, 'fn', 'Missed objects (FN)', '#d78b18')]:
        values = [row[key] for row in rows]
        axis.barh(positions + offset, values, height=.22, label=label, color=color)
        for y, value in zip(positions + offset, values):
            axis.text(value + max(1, largest) * .012, y, str(value), va='center', fontsize=8)
    axis.set_yticks(positions, classes)
    axis.invert_yaxis()
    axis.set_xlim(0, max(1, largest) * 1.15)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set_xlabel('Number of object boxes')
    axis.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=3, frameon=False, fontsize=9)
    axis.grid(axis='x', alpha=.2)
    axis.set_axisbelow(True)
    names.append(finish(fig, 'object_counts.png',
        'TP is a prediction with the correct class and sufficient overlap with one reviewed box. FP is an unmatched prediction. '
        'FN is an unmatched reviewed box. A wrong class contributes an FP and an FN. Duplicates count as FP. '
        'Reviewed support equals TP + FN. Predicted count equals TP + FP.'))

    fig, axis = plt.subplots(figsize=(12, 7))
    for outcome, name, color in [('tp', 'Correct predictions', '#08916c'), ('fp', 'Unmatched predictions', '#d34646')]:
        values = [item['confidence'] for item in report['detection_results'] if item['outcome'] == outcome]
        axis.hist(values, bins=np.linspace(0, 1, 21), alpha=.6, label=name, color=color)
    axis.set_xlim(0, 1)
    axis.set_xlabel('Model confidence score')
    axis.set_ylabel('Number of predicted boxes')
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set_title('Confidence of correct and unmatched predictions')
    axis.legend(frameon=False)
    axis.grid(axis='y', alpha=.2)
    axis.set_axisbelow(True)
    names.append(finish(fig, 'confidence_distribution.png',
        'Confidence is the model score, while correctness is determined by reviewed labels and the IoU matching rule. '
        'High-confidence false positives indicate confident mistakes. Only predictions above the selected confidence threshold '
        'are shown. Missed objects have no matched prediction score and are counted in the object-count chart.'))
    return names
