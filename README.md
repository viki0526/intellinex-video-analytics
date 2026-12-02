# Intellinex Video Analytics

A local CCTV monitoring prototype for condo and commercial properties. Configure a whole-frame ROI or draw zones on a fixed camera’s preview, then choose the events to monitor. Confirmed events appear with their timestamp, zone and a pair of snapshots while playback continues.

## Run the demo

Use Python 3.11–3.13, Node.js 22+ and two terminals. From the repository root, install the backend and prepare the demos. Run the asset command once when upgrading an existing installation, too.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
# On a fresh checkout without the reviewed ONNX file, install the one-time exporter.
pip install 'ultralytics==8.4.216' onnx
python scripts/download_assets.py
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

In terminal two:

```bash
cd frontend
npm ci
npm run dev
```

Open [the dashboard](http://127.0.0.1:3000). Choose **Camera view**, open **Interior entry** or **Courtyard drive**, then select **Start monitoring**. The entry camera demonstrates intrusion and the courtyard demonstrates a stationary vehicle in a designated no-parking area. Both use prerecorded, fixed-view CCTV and a saved example zone.

The setup command verifies source asset checksums and converts the courtyard video to MP4 locally. Re-running setup preserves edits to registered cameras. On an existing MVP installation, the unmodified, generated “Construction sample” entry is repointed to the courtyard camera. User-defined camera sources stay local. Assets and SQLite data live in the ignored `data/` directory.

## Camera setup and review

1. Expand **Live monitoring → Camera setup**. Search by name, host or location, filter by event type, or select **Add camera**. Choose **Configure** to edit an existing camera.
2. On **Camera & detection**, enter a name and an RTSP URI or local MP4 path. The sample selector works without a physical camera. Choose **Next · Configure zones** to load a preview.
3. On **ROI & tripwire**, name the zone and select **Add whole-frame ROI** to cover the camera image. To draw a custom ROI or tripwire, choose its mode, click at least three vertices and click the first dot to close the shape. Use **Edit polygon** to move a vertex, rename the shape or redraw it. The editor stores normalized coordinates between 0 and 1.
4. On **Event detection**, enable one or more rules. Expand a rule to choose its zones and adjust its count or duration. ROI events and tripwire events use their respective zone types. Choose **Save camera** or **Save changes**, then **Enable** to start monitoring.
5. **Camera view** shows the latest frame per camera and offers manual or one-minute refresh. Open a tile to see each analyzed frame with its matching overlays. Active RTSP detection updates about every five seconds. The theme control switches between dark and light and remembers the choice on this browser.
6. In **Review Detections**, open an event to compare its two snapshots and choose **Valid** or **Invalid**. The label saves immediately and can be changed by reopening the event. **Snapshot Gallery** also shows the pair when you open a captured frame.

## Use reviewed detections in a notebook

New alerts store two JPEGs from the same source-resolution frame. `plain_snapshot` contains the camera image. `snapshot` draws only the detections that triggered the alert, such as a `no-hardhat` or `no-safety vest` box. Events based on an empty ROI have two identical images. Earlier alerts show their original evidence when available.

Query the `alerts` table in `data/intellinex.db` using SQLite. `review_label` applies to the event, and `trigger_boxes` is a JSON array with the model's predicted `label`, `confidence` and normalized `box` coordinates in `[left, top, right, bottom]` order.

```sql
SELECT id, camera_id, kind, video_seconds, review_label, trigger_boxes,
       plain_snapshot, snapshot
FROM alerts
WHERE review_label IN ('valid', 'invalid') AND plain_snapshot IS NOT NULL
ORDER BY id;
```

`GET /api/alerts/{id}` returns the review label, trigger boxes and image URLs. `GET /api/alerts/{id}/snapshot?variant=plain` serves the plain JPEG.

## Models and rules

| Detection | Evidence needed inside the configured zone |
| --- | --- |
| Intrusion | A tracked person’s bottom-center point stays inside a restricted area for three processed frames. This flags presence, including a person already inside when monitoring starts. The system has no access-control or authorization data. |
| Unauthorized parking | A tracked vehicle remains sufficiently still in a no-parking ROI for 10 seconds by default. Movement or loss of detection resets the timer. |
| Overcrowding | The number of tracked people in an ROI meets or exceeds the threshold for the full duration. Defaults to five people for five seconds. |
| Loitering | The same tracked person stays in an ROI for the configured duration, initially 30 seconds. |
| Away from post | An ROI has no detected person for the configured duration, initially 30 seconds. Any detected person occupying the post resets the timer. |
| Tripwire crossing, person or vehicle | A tracked subject moves from outside a closed tripwire polygon into it and stays inside through confirmation. Starting inside and exiting produce no crossing alert. |
| Missing hard hat or safety vest | A tracked person has explicit missing-helmet evidence around the head or missing-vest evidence around the torso. Conflicting or weak evidence stays uncertain. |

RTSP detection uses the construction-trained **YOLO26m** selected in the PPE review experiment. One CPU inference pass supplies the enabled rules with people, vehicles, helmets, vests, and explicit missing-helmet and missing-vest predictions. The model uses 960×960 letterboxing, a confidence threshold of 0.25 and per-class NMS at IoU 0.45. Footwear is outside its class set. Prerecorded cameras use the same YOLO model for PPE and Intel’s OpenVINO detector for property rules. [YOLO26m checkpoint and license](https://huggingface.co/yihong1120/Construction-Hazard-Detection/tree/212ee245136b4e330f84b409f67f3d35eff59f42/models/yolo26) · [Intel property detector](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/intel/person-vehicle-bike-detection-crossroad-0078)

To install only the live model, run `python scripts/prepare_ppe_model.py`. It verifies and installs the reviewed export into `data/yolo26m-ppe-960.onnx`. On a fresh checkout it downloads the pinned construction checkpoint and exports it with the same settings. The running app uses ONNX Runtime. Set `PPE_MODEL` to override the path with a compatible raw YOLO ONNX export.

Local fine-tunes use the same model path after promotion. `data/ppe-production.json` records the selected weights, dataset, evaluation and rollback artifacts. Model-specific PPE confidence thresholds can be stored in the adjacent `yolo26m-ppe-960.json`, bound to the exact model checksum. Without that calibration the original thresholds apply. See the [fine-tuning and calibration workflow](backend/tests/ppe_capture/README.md#local-fine-tuning).

The [collision prediction pilot](backend/collision/README.md) is available in **Camera settings → Event detection → Collision risk detection**. Enable it, choose or draw a **ground ROI**, save, and start monitoring. Ground ROIs describe the road/ground surface; no measured coordinates are needed. The faster collision process starts and stops with the camera, alongside any PPE rules. It records vehicle–person/vehicle–vehicle projected conflicts and ten-second clips for review, with operational warnings disabled. The review page uses port 8767; the CLI remains available through `python scripts/collision.py --help`.

Each rule requires three consecutive qualifying inference frames. On RTSP, the third sample is about ten seconds after the first qualifying sample, plus the time to process it. Repeated frames in an ongoing event produce one alert per rule, track and zone. MP4 playback loops until stopped and suppresses duplicate evidence on repeat passes. Restarting a worker starts a fresh session. Occlusion or a camera angle can interrupt a track, and an undetected person can make a post appear empty. Operators define access and parking restrictions.

Abandoned object, animal, animal tripwire, fire/smoke, footfall and occupancy appear as preview controls. External notifications, AI analysis, patrol and incident management are also previews. The dashboard reports actual local camera, event, CPU, memory and disk data.

## Architecture and checks

- `backend/app/ingestion.py` reads MP4/RTSP and produces camera previews. `inference.py` runs the selected models and assigns track IDs. `rules.py` evaluates polygon entry, ROI occupancy, dwell, confirmation and deduplication.
- `worker.py` samples a fresh source-resolution frame every five seconds per active RTSP detection camera, starting as soon as the model and stream are ready. The interval includes inference time. A capture thread keeps reading during inference and between samples. If an inference overruns the interval, the next call takes a fresh frame. The live view displays the frame and its detections together. MP4s and stream-only previews sample at up to five frames per second. Each alert and its two JPEGs are saved in one transaction. FastAPI serves the configuration, frame WebSocket, evidence images and alert feed. SQLAlchemy stores camera configuration, normalized zone vertices, alerts, snapshots and review labels in SQLite. Existing databases are upgraded at startup.
- `frontend/app/` contains the dashboard, searchable camera setup, tabbed configuration, zone editor, camera grid and evidence views. The individual camera monitor receives processed frames and matching detections together over WebSocket. `NEXT_PUBLIC_API_URL` overrides the default backend at build time.
- Use one backend process because workers live in memory. `DATABASE_URL` configures storage. API documentation is available at `http://127.0.0.1:8000/docs`. Snapshots accumulate locally. The alert feed returns the most recent 100 for review.

```bash
.venv/bin/python -m pytest -q
cd frontend
npm run typecheck
npm run build
```

The property demos use OpenCV's fixed outdoor `vtest.avi` (transcoded to MP4) and Intel's fixed indoor `one-by-one-person-detection.mp4` (CC BY 4.0). The download script pins the footage revisions. The optional PPE model's publisher lists AGPL-3.0 for the weights. Check the applicable terms before redistributing assets. [OpenCV footage](https://github.com/opencv/opencv/blob/c47c93f0c585864cc0cdde165e9b74f9ab190688/samples/data/vtest.avi) · [Intel sample videos and license](https://github.com/intel-iot-devkit/sample-videos/tree/57978890822836f2b4743852f04f62fc511757e4)
