# Standalone PPE dataset capture

Fill in `config.json`, then run from the repository root. The existing `.venv` has the dependencies. The supplied model is downloaded in `models/ppe.onnx`.

```bash
.venv/bin/python backend/tests/ppe_capture/capture.py --background
```

The command prints the process ID, run folder and log path. Run without `--background` for a visible terminal. Add `--duration 3600` to stop after one hour. The default runs until stopped. Each camera reconnects after stream failures with delays of 2, 4, 8, 16 and at most 30 seconds. A successful frame resets the delay. Logs use UTC and include camera IDs.

Each entry in `cameras` needs a unique `id`, its `rtsp_url`, and one or more `rois`. Duplicate the provided camera entry to add streams. An RTSP URL can also use an environment variable, for example `"rtsp_url": "env:CAMERA_1_RTSP"`. Local configuration, recordings and model binaries are gitignored. `config.example.json` is a clean configuration template.

ROI vertices are normalized `[x, y]` coordinates between 0 and 1. The supplied polygon covers the whole image. A person qualifies when the bottom-center of their bounding box lies inside or on the polygon boundary. Replace the polygon with the ROI coordinates you want for that camera.

The defaults evaluate one fresh frame per camera every 5 seconds, retain predictions with confidence at least 0.25, and require at least one person with confidence at least 0.35 inside an ROI to save a pair. The interval and thresholds are configurable. Sampling slows if inference takes longer than the interval. Capture keeps draining streams between samples. One shared model runs with two ONNX CPU threads. The collector accesses cameras directly and uses local image files and JSON.

Every qualifying frame is eligible regardless of helmet, vest or footwear predictions. Saved predictions include all detected classes across the full image, positive and negative, with their confidence and boxes. `roi_people` identifies the people that caused the image to be saved. No ROI polygon is drawn on either image.

Each capture creates this directory structure.

```text
runs/<run timestamp in UTC>/
  capture.log
  run.json
  camera_1/
    status.json
    20261125T030405_123456Z_<unique suffix>/
      plain.jpg
      annotated.jpg
      labels.json
```

`plain.jpg` and `annotated.jpg` come from the same full-resolution frame. The plain file is a JPEG at quality 95. The annotated file adds all predicted boxes, class names and confidence scores to that frame. The folder timestamp includes microseconds. `labels.json` also stores `captured_at_utc`, `captured_at_singapore`, the connection session and frame index. Timestamps record receipt at the collector. The camera's original exposure timestamp is unavailable through this capture interface.

`run.json` records model checksum, original classes, normalized classes, provenance, ROI settings and thresholds. `labels.json` stores each prediction's `class_id`, `model_label`, normalized `label`, `confidence`, normalized `box` in `[left, top, right, bottom]` order, and pixel `bbox_xyxy`. The full triplet is published by renaming its temporary folder after all three files are written. Ignore dot-prefixed `.partial` folders if the process was forcibly killed during a write.

The model predicts `person`, `helmet`, `no-helmet`, `vest`, `no-vest`, `shoes`, `no-shoes`, `gloves`, `no-gloves`, `goggles`, `no-goggle`, and `forklift`. The `shoes` and `no-shoes` names map to the trained `boots` and `no_boots` classes. They refer to protective work footwear. Ordinary footwear can receive `no-shoes`. A missing prediction stays unknown. All saved labels are predictions for manual review.

This experiment uses a separate 12-class YOLOv8n model because the app's current model has no explicit missing-footwear class. The publisher reports limited training and modest missing-PPE accuracy. Its performance on your cameras needs evaluation. The pinned download, SHA-256 and license information are in `models/model.json`. [Model publisher](https://github.com/Hoseiur/yolo-ppe-compliance/tree/ce38de9cdd47170881b79ecedbee0f7c2d3191de)

For manual ground truth, edit `ground_truth.annotations` in each `labels.json` and mark its status `labelled` when review is complete. Each annotation can use this structure, with normalized coordinates referring to `plain.jpg`.

```json
{
  "label": "no-helmet",
  "box": [0.20, 0.10, 0.26, 0.18]
}
```

Label all relevant visible objects in the image, including missed predictions, and use `ground_truth.notes` for ambiguity. The original `detections` array preserves the model output for comparison. Notebook evaluation can load the saved samples using the example below.

```python
import json
from pathlib import Path

run = Path("backend/tests/ppe_capture/runs/<run timestamp in UTC>")
samples = [json.loads(path.read_text()) for path in run.glob("*/*/labels.json")]
```

Use the printed log path to follow progress and the printed process ID to stop gracefully.

```bash
tail -f <run-folder>/capture.log
kill -TERM <process-id>
```

The collector writes a per-camera `status.json` with sampled and saved counts. Frames without a qualifying person only update these counts. Filesystem or model failures stop the collector and report an error. Only one collector can run for a given configuration file at a time. Streams begin after you supply their URLs and run the command.

## Review captured images and evaluate the model

The evaluation workflow uses the plain JPEGs in your run folders. Preparation reruns the model on every saved image and creates draft boxes for manual correction. The dataset is a snapshot of files present when preparation starts. Run these commands from the repository root.

```bash
.venv/bin/python backend/tests/ppe_capture/evaluate.py prepare
.venv/bin/python backend/tests/ppe_capture/evaluate.py review
```

Open [the local reviewer](http://127.0.0.1:8765). Correct classes in the right-hand list, delete false boxes, draw missing objects and drag box corners to resize. Use zoom for small heads and footwear. Toggle the original predictions to compare with your edits. After checking every relevant object in a full image, click **Mark reviewed & next**. **Save draft** keeps unfinished work. **Exclude image from evaluation** skips frames you cannot annotate confidently. Navigation saves edited drafts, and the reviewer resumes at the first draft on reload. The labelling guide and keyboard shortcuts are on the page.

The workflow stores your corrections in `evaluation/ground_truth.json`. Original model predictions are preserved in a separate prediction file. Draft boxes originate from model predictions and require human verification. Only images marked reviewed contribute to metrics, including reviewed images with zero boxes. Add all missed target objects and remove false predictions before confirming an image. Marking model-generated boxes reviewed without checking them would overstate performance.

Once you have reviewed the desired images, run the evaluation. You may keep the reviewer open.

```bash
.venv/bin/python backend/tests/ppe_capture/evaluate.py evaluate
```

The printed report folder contains `report.html`, three PNG charts, `metrics.json`, `per_class.csv`, `per_image.csv`, and the exact ground truth used. Charts include metric explanations inside the image, and `metrics.py` includes matching and formula comments.

The report measures object detection by class. A prediction is correct when it has the same class as a reviewed box and intersection-over-union (IoU) at least 0.5. Matching runs from highest to lowest prediction confidence and uses each reviewed object at most once. Extra boxes and wrong classes count as false positives. Missed reviewed objects count as false negatives. The default prediction confidence threshold is 0.25.

- Precision measures how many predictions are correct, `TP / (TP + FP)`.
- Recall measures how many reviewed objects were found, `TP / (TP + FN)`.
- F1 balances precision and recall, `2 TP / (2 TP + FP + FN)`.
- Mean matched IoU measures box overlap for correct matches.
- Micro scores pool object counts across classes. Macro scores average the classes with defined scores, with the number of included classes reported.

Undefined scores appear as N/A. Read class support counts alongside scores, particularly for rare missing-PPE classes. Results apply to reviewed frames selected by the collector's person-in-ROI trigger. Nearby snapshots can contain repeated people and scenes. Use separate camera sessions or days for a future held-out fine-tuning test set.

To change the evaluation threshold or matching overlap, use `evaluate --confidence 0.4 --iou 0.5`. To evaluate below the confidence used during preparation, prepare predictions again at that lower threshold first. To compare a compatible ONNX model, pass `prepare --model /path/to/model.onnx`. Preparation preserves every existing draft and human correction when the source image is unchanged. Stop the reviewer with Ctrl+C before preparing again, because it holds the dataset lock. Use `--output /path/to/dataset` on each command to keep a separate experiment, and `prepare --runs /path/to/run1 /path/to/run2` to choose runs explicitly.

Plotting uses Matplotlib, already available in this workspace. For a fresh environment, install `backend/tests/ppe_capture/evaluation-requirements.txt` along with the normal backend requirements.

## Compare YOLO26s predictions

The reviewer includes an independent **YOLO26s predictions** checkbox. Its blue boxes show class names and confidence. The per-image **YOLO26s call** value measures a warmed CPU call including preprocessing, ONNX inference, NMS and box conversion. It excludes model initialization, three warmup calls, JPEG reading and result writing. Raw latency values and the median/p95 summary are in `evaluation/yolo26s_predictions.json`.

The downloaded checkpoint is a PPE-trained YOLO26s from `mpa-17/yolo26s-construction-ppe`, using FP32 ONNX at 640×640. It predicts person, helmet/no-helmet and vest/no-vest. Footwear classes are unsupported. Its classes, checksum, source revision and license are recorded in `models/yolo26s-ppe.json`. The original YOLOv8n uses 416×416 and different training data, so the displayed comparison includes those differences as well as architecture. Both adapters use confidence 0.25 and class-aware NMS IoU 0.45 by default.

To recompute YOLO26s on the images currently listed in `evaluation/dataset.json`, run this command. It can run while you annotate in the reviewer. Refresh the page after computation to load the results.

```bash
.venv/bin/python backend/tests/ppe_capture/compare_yolo26s.py
```

The comparison writes its own prediction file. Image checksums link each result to its original image. Existing human labels and original model predictions are used independently by the reviewer.

## YOLO26m resolution experiment

Run the experiment using the downloaded, verified PPE checkpoints and their ONNX exports.

```bash
.venv/bin/python backend/tests/ppe_capture/experiment_yolo26m.py
```

The experiment freezes the current human labels and evaluates only images marked reviewed. It compares the original YOLO26s at 640, a YOLO26s checkpoint from the new publisher at 640, and YOLO26m at 640, 960 and 1280. All runs use confidence 0.25, matching IoU 0.5, class-aware NMS IoU 0.45, square letterboxing, FP32 ONNX Runtime CPU and two inference threads. Every model is warmed up three times, and each image records its model call latency.

The new weights come from `yihong1120/Construction-Hazard-Detection`. Source revision, weight checksums, architecture verification, exports and publisher training details are recorded beside each model file. The new publisher's YOLO26s provides a comparison from the same source as YOLO26m. The original YOLO26s uses different training data, so checkpoint comparisons include training differences. These models cover person, helmet/no-helmet and vest/no-vest. Footwear is unsupported.

Results are written to `evaluation/experiments/yolo26m_<timestamp>/`. Open `report.html` for the comparison table and explained chart. Each configuration has its own detailed report, per-class and per-image CSVs, metrics JSON and predictions. Ground-truth and dataset snapshots preserve the exact experiment inputs. Scores use the five classes shared by all checkpoints. Pooled PPE F1 combines helmet/no-helmet and vest/no-vest, excluding person.

The script selects the YOLO26m resolution with the highest pooled PPE F1 on the reviewed images, using lower median latency to break ties. It then runs that configuration on all images in the review dataset and publishes `evaluation/yolo26m_predictions.json`. The reviewer displays these as an independent **YOLO26m predictions** overlay in orange, with the input resolution and per-image call latency. Refresh after the experiment finishes.

Selecting a resolution using the reviewed images is a validation experiment. Final performance should be measured on a separate camera-session holdout. Human labels, original predictions and the existing YOLO26s comparison remain independently stored.

## Local fine-tuning

Fine-tuning uses the local PyTorch checkpoint at `models/yolo26m-ppe.pt`. The app runs its ONNX export. A training run produces a new checkpoint and a new export that can run locally through the same app adapter. A separate GPU machine can run the training commands and return the resulting files.

Install training dependencies once.

```bash
.venv/bin/python -m pip install -r backend/tests/ppe_capture/training-requirements.txt
```

Capture examples of strap vests, seated workers, occluded workers and crowds. Include full vests, visible bare heads and torsos, and scenes with correctly worn equipment. Correct the boxes in the reviewer and mark complete images reviewed. A missing-PPE class describes a visibly bare body region. When a body region is hidden, leave its PPE status uncertain and annotate the visible person. Define which strap garments count as a vest before labelling. The app's event-level valid/invalid decisions require box review before becoming detection-training annotations.

For a training collection, set `"model": "models/yolo26m-ppe-960.onnx"` and `"capture_without_person": true` in the collector configuration. This saves each sampled frame even when the model misses every person, making those failures available for review. Choose a suitable `interval_seconds` for storage use. The default person-in-ROI capture mode is selected with `capture_without_person` set to false. The YOLO26m checkpoint supports the five PPE classes above.

Export a versioned training dataset from the reviewer.

```bash
.venv/bin/python backend/tests/ppe_capture/finetune.py prepare \
  --output backend/tests/ppe_capture/training/dataset_v1
```

The exporter copies plain images and freezes reviewed annotations, checksums, source revisions and timestamps. The five exported classes are helmet, no-helmet, no-vest, person and vest, in that order. Earlier footwear annotations are outside this training task. Every visible target object needs a reviewed box, since omitted targets can be learned as background.

By default, whole camera/UTC-day groups are assigned to training or validation using seed 42. Exact duplicate images are kept once, and conflicting labels for identical images require correction. The command prints per-class counts for every split. To reserve an independent test set, pass `--split-file /path/to/splits.json`, a JSON object mapping every printed group to `train`, `val` or `test`. For example, a group key is `camera_1/2026-11-25`. Keep similar frames from the same scene together. Review the proposed split for cameras viewing the same scene, and collect another recording day for a final test set.

Inspect the training configuration, then run the same command with `--dry-run` removed.

```bash
.venv/bin/python backend/tests/ppe_capture/finetune.py train \
  --dataset backend/tests/ppe_capture/training/dataset_v1 \
  --output backend/tests/ppe_capture/training/run_v1 \
  --device cpu --dry-run
```

Training defaults to 50 epochs, early stopping after ten validation checks without improvement, image size 960, batch size two and AdamW with an initial learning rate of 0.0001. A CUDA GPU can use `--device 0` and a suitable `--batch`. Use `--device mps` when the installed PyTorch build reports Apple GPU support. The script checks exported image, label and class-configuration integrity before training.

`--imgsz` can select another positive multiple of 32. `--freeze` freezes that many initial layers for an adaptation run. Publisher class aliases are normalized before Ultralytics transfers class-specific weights.

Assistant visual annotations can be retained as drafts with `annotation_origin` set to `assistant_visual_review`. Include these explicitly with `prepare --include-assistant` for a provisional experiment. Their origin and draft status are retained in the frozen manifest, and evaluation reports identify assistant-labelled test images. Model-generated draft boxes have their own origin and require review before inclusion.

Export the best candidate and compare it with the original on the frozen test set.

```bash
.venv/bin/python backend/tests/ppe_capture/finetune.py export \
  --checkpoint backend/tests/ppe_capture/training/run_v1/weights/best.pt \
  --output backend/tests/ppe_capture/training/run_v1/candidate.onnx
.venv/bin/python backend/tests/ppe_capture/finetune.py compare \
  --dataset backend/tests/ppe_capture/training/dataset_v1 \
  --model backend/tests/ppe_capture/training/run_v1/candidate.onnx \
  --split test \
  --output backend/tests/ppe_capture/training/run_v1/test_report
```

If the dataset currently has only training and validation groups, `--split val` provides a development comparison. Its scores were involved in model selection. The comparison saves precision, recall, F1, explained charts and CPU latency for both models. Review person recall and both missing-PPE classes alongside correct helmet and vest detections.

After evaluating a candidate, set `PPE_MODEL` to its absolute ONNX path when starting the backend. Keep the previous path for rollback. The five-class candidate supplies PPE and person predictions. Vehicle rules use the existing property detector when the selected checkpoint lacks vehicle classes.

### Confidence calibration for a fine-tuned checkpoint

Fine-tuning changes score distributions. Check the app's operating thresholds as well as raw detection metrics before choosing production weights. Run the following on validation images and keep the resulting policy frozen for later-frame assessment.

```bash
.venv/bin/python backend/tests/ppe_capture/calibrate.py infer \
  --dataset backend/tests/ppe_capture/training/dataset_v1 \
  --model backend/tests/ppe_capture/training/run_v1/candidate.onnx \
  --split val --output backend/tests/ppe_capture/training/run_v1/validation_predictions.json
.venv/bin/python backend/tests/ppe_capture/calibrate.py calibrate \
  --dataset backend/tests/ppe_capture/training/dataset_v1 \
  --predictions backend/tests/ppe_capture/training/run_v1/validation_predictions.json \
  --output backend/tests/ppe_capture/training/run_v1/validation_policy.json
```

Calibration requires human-reviewed validation labels and refuses test-split predictions. The policy records model and dataset checksums, per-class threshold curves, box metrics, and a full-image single-frame diagnostic using the app's person/PPE association. Person thresholds optimize F2 to emphasize recall. Equipment thresholds optimize F1. Person and missing-PPE selections prefer precision of at least 0.75 when validation supports it. Classes with fewer than five labels or no correct predictions retain defaults. The chart explains the metrics.

For deployment, merge the selected policy's `rule_thresholds` into the ONNX model's adjacent JSON metadata file, with `sha256` matching those exact weights. For example, `candidate.onnx` reads `candidate.json`. The app rejects a calibration whose checksum differs. Without a calibration, existing thresholds apply. PPE-specific person thresholds do not change intrusion or vehicle rule thresholds. Restart monitoring after switching weights or calibration.

The association diagnostic uses the same geometric links for human and predicted boxes. Ambiguous or unlabelled equipment remains unknown and is counted separately. It does not measure final alerts, which also depend on ROI placement, tracking and three consecutive samples. Human-reviewed annotations retain their initial proposal origin in provenance. A reviewed assistant/model proposal is treated as human-reviewed, while a draft is identified as pending verification.

## Crop and tile comparison

Run an offline comparison on the same reviewed images.

```bash
.venv/bin/python backend/tests/ppe_capture/crop_experiment.py --limit 12
```

Omit `--limit` to evaluate all reviewed images. Limited pilots prioritize rare missing-PPE examples and spread the remaining samples across the dataset. Each method starts with a full-frame pass. The person method adds up to four crops, prioritizing small workers and padding each box by 20%. The tile method adds 960-pixel windows with 20% overlap. Both restore predictions to original-image coordinates and suppress duplicate boxes per class. Reports include false positives as well as recall because extra crops can also introduce incorrect detections.

Results go to `evaluation/experiments/crops_<timestamp>/report.html`. The experiment uses the live model's decoder and leaves the live inference cadence under the worker's existing settings. Extra passes can exceed the five-second CPU budget and should be selected using measured recall, precision and latency.
