# Ground-area collision tests

The default workflow requires **a ground polygon only**, with no surveyed coordinates or distances. Enable it in the main app at **Camera settings → Event detection → Collision risk detection**. It runs as a separate review-only process alongside any PPE rules and never sends operational warnings. Clips and ground truth can be reviewed at <http://127.0.0.1:8767/?camera_id=12#events>.

## Configure in the app

1. Open a camera's settings, then **Event detection → Collision risk detection → Enable**.
2. Choose a saved ground ROI or click **Draw a ground ROI**. Mark visible ground/road surface, close the polygon and save camera settings.
3. Use the camera's **Enable / Start monitoring** control. Stopping monitoring stops both the collision collector and any PPE worker. The live camera page includes a separate collision preview and status.
4. Use **Review collision clips** to review candidates and label safe banksman, maintenance or hazardous interactions.

Ground ROIs are separate from PPE ROIs and tripwires. Multiple ground ROIs are supported; both actors must share at least one selected ground ROI. Polygon edits reload while monitoring. Coordinates are normalized against the original source view and mapped through analysis letterboxing, so 4:3 and portrait streams keep regions aligned. App-managed polygons are stored in the camera database and mirrored to `app_ground_areas.json`; edit them in camera configuration rather than the standalone ground editor.

Collision tracking uses its own faster latest-frame process, independent of the PPE worker's five-second inference cadence. Enabling both opens an additional RTSP session. The model remains `yolo26s-seg.pt`, separate from production PPE weights. The app requires the collision dependencies/model installation below; the review server must also be running to open the clip reviewer.

## Standalone camera tests

1. Select a camera in the page's top dropdown. The app-monitor state and collision-test state are separate.
2. Click **Start collision test** if it is stopped. This opens one additional RTSP session for that camera and leaves the main app unchanged.
3. Open **Ground area**. Use **Use latest clean frame** if needed.
4. Click at least three ground vertices. An irregular or concave polygon is supported. Keep the boundary on the visible ground and avoid combining raised platforms, roofs or heavily occluded areas.
5. Click **Save ground area**. It reloads in the running test without restarting the model.
6. Watch **Live test**, then inspect **Event review** for recorded candidates and clips.

These standalone controls apply to cameras that are not managed by the app's collision event. For app-managed cameras, use the main app's monitoring controls and ground ROI editor. The S12 road polygon was carried into its camera configuration. Workers outside that road polygon remain outside the test even if their body boxes overlap the region. No numeric ground coordinates are requested.

A polygon declares the area of interest; it does **not** prove every pixel is ground or establish 3D geometry. Region membership uses the detected person's feet or the vehicle's approximate visible ground-contact point, not the image-box centre or any body-box overlap. A vehicle boom entering the image polygon alone does not qualify its chassis. Occluded feet and machinery ground contacts can still be estimated incorrectly by the model.

## What is predicted

The `image_plane` engine tracks image ground-contact motion and approximate lower-body/vehicle contact footprints. It predicts whether a moving vehicle's projected contact footprint and another vehicle/person footprint converge at the same time within the configured horizon. Motion is smoothed with timestamped track histories. Unstable fits, stale input and interrupted tracks reset or disable scoring.

* Vehicle–person and vehicle–vehicle candidates are supported. Two people do not produce vehicle-collision events.
* Stationary maintenance and equal-velocity co-movement are not proximity alarms. Increasing separation and separated contact footprints are filtered.
* Safe side-positioned banksmen do not trigger merely because they are near a vehicle. A human banksman label never exempts a genuine projected conflict.
* Both actors' ground contacts must be inside the selected region. The live overlay draws contacts and projected footprint ellipses; grey boxes are outside the region.
* Time estimates are **projected image-overlap estimates**, not verified physical time to impact. Track values are pixels, pixels/second and motion relative to object width. The image engine never labels them metres or km/h.
* It does not infer true 3D depth, body yaw, articulated booms/forks or learned intentions. Ordinary COCO segmentation weights cover people and common road vehicles; construction machinery needs site-specific training.

Perspective, occlusion, different elevations and approximate contact footprints can still produce misses or false candidates. This mode is intended to collect and review examples, not to certify safe clearance. Operational warnings remain disabled.

## Cameras and configuration

The dashboard reads the main app's camera list and resolves `app_camera:<id>` sources through read-only SQLite access. RTSP URLs and credentials are excluded from the review API and run metadata. Camera profiles for other cameras are stored under `data/collision/camera_configs/`, with separate regions, runs and events under `data/collision/s<id>/`.

Source changes made in the main app are picked up when restarting that camera's collision test. The ground area is bound to its camera/source and saved reference. Camera movement or zoom needs a new frame and an updated polygon. Refreshing the reference requires saving the region again. Existing polygons are versioned on save; previous measured calibration files are preserved and are unused in polygon mode.

A clear view is matched against the reference to detect major camera displacement. A detected view change disables scoring until the region is checked again. If the background cannot be matched, image-based testing continues with an explicit unverified-view status; it does not claim calibrated geometry.

The saved Vehicle Collision Camera (S13) returned RTSP **404 Not Found** during setup. Correct its saved source URL, then start its test from the dropdown. The page reports source errors rather than showing a working test when no frames arrive.

## Run, inspect and stop from a terminal

From the repository root:

```bash
.venv/bin/python scripts/collision.py run --background
.venv/bin/python scripts/collision.py serve --port 8767
.venv/bin/python scripts/collision.py status
.venv/bin/python scripts/collision.py stop
```

The default config is `backend/collision/config.json` for S12. Use the global option **before** the command for a different profile:

```bash
.venv/bin/python scripts/collision.py --config data/collision/camera_configs/camera_13.json run --background
```

The dashboard's **Stop test** stops only its selected collision collector. The main PPE app continues independently. Stop finalizes available clips; missing pre/post context is marked truncated. A bounded trial can use `run --duration 60`.

For a fresh environment:

```bash
.venv/bin/python -m pip install -r backend/requirements-collision.txt
.venv/bin/python scripts/collision.py setup-model
cp backend/collision/config.example.json backend/collision/config.json
```

The official model installer verifies the GitHub release asset's size, SHA-256 and archive integrity. The separate collision model does not replace the production PPE weights. `geometry_mode` defaults to `image_plane`; its thresholds are in `image_risk`. The earlier measured `metric` engine remains available for old configurations but is not required by the polygon workflow.

## Clips, timestamps and review

One FFmpeg input feeds a compressed ring and a latest-frame analysis slot. Analysis begins at a decoded I frame to avoid concealed HEVC startup corruption. Slow inference does not accumulate a frame queue. Original video PTS keep analysis and recording aligned.

Each recorded candidate saves a ten-second plain clip, normally five seconds before and five seconds after the trigger, asynchronously. `source.mkv` retains original compressed packets with keyframe context. `clip.mp4` is trimmed/re-encoded to the exact requested window. At startup/shutdown, unavailable footage is marked truncated. An annotated trigger JPEG and timestamped track JSON accompany the video; no annotated video is rendered yet.

```text
data/collision/s12/
  ground_area.json
  reference.jpg
  status.json
  collector.log
  runs/<UTC run timestamp>/
    run.json
    summary.json
    ring/
    events/<UTC timestamp>_<id>/
      event.json
      plain.jpg
      annotated.jpg
      source.mkv
      clip.mp4
      tracks.json
      review.json
```

Use **Event review** to mark candidates valid, invalid or unsure, and tag banksman, maintenance, safe-pass, near-miss, collision, occlusion or wrong-geometry context. Human labels live independently in `review.json` and survive clip updates. Concurrent writes use revision checks. Tags collect ground truth and do not automatically exempt someone from future predictions.

Event metadata records the polygon, model hash, coordinate units, actor IDs and timestamps in UTC/Singapore time. Coordinates refer to the letterboxed analysis image; original video preserves the source resolution. A future full-resolution video overlay must account for that letterbox transform.

## Timing and validation

The configured target is 10 analysis fps, not a guaranteed measured rate. The page shows processed fps and P95 host frame age. Host age excludes initial camera encoding and network delay. Input drift detects growing delay after the first frame; it does not measure the initial camera-to-host latency. Validate the full system on representative recordings before using it for warnings.

The polygon pipeline has a repeatable synthetic exercise:

```bash
.venv/bin/python scripts/collision.py demo --polygon --output data/collision/my_polygon_check
```

Choose a new directory. It verifies both conflict types and ten-second clips, with safe banksman and stationary-maintenance pairs unflagged. It uses explicitly synthetic observations, not a real detector, and does not establish field accuracy. The completed initial check is `data/collision/polygon_verification_20261202_v2/verification.json`.

Candidate precision can be estimated from reviewed clips. Recall and warning lead time require independent continuous recordings with missed hazards and event onset labelled. Split evaluation by camera/session/day and include safe banksman/maintenance interactions as hard negatives.
