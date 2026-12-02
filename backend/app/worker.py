import base64
import threading
import time

import cv2
import numpy as np
from sqlalchemy import select

from .db import Alert, Session, Zone
from .inference import Detector
from .ingestion import LiveFrameReader, VideoSource, display_frame, jpeg_bytes
from .rules import AlertGate, CameraRules

LIVE_DETECTION_INTERVAL = 5.0  # seconds between RTSP samples sent to the model
PLAYBACK_INTERVAL = .2


def evidence_jpeg(frame, trigger_boxes):
    image = frame.copy()
    height, width = image.shape[:2]
    scale = np.array([width - 1, height - 1, width - 1, height - 1])
    thickness = max(2, round(width / 600))
    font_scale = max(.4, width / 2200)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for item in trigger_boxes:
        left, top, right, bottom = np.rint(item['box'] * scale).astype(int)
        cv2.rectangle(image, (left, top), (right, bottom), (54, 120, 248), thickness, cv2.LINE_AA)
        label = f"{item['label']} {item['confidence']:.0%}"
        (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, 1)
        origin = (min(left, max(0, width - text_width - 2)), max(text_height + 2, top - 4))
        cv2.putText(image, label, origin, font, font_scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, label, origin, font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return jpeg_bytes(image)


class CameraWorker:
    def __init__(self, camera):
        self.camera = camera
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.snapshot = {'status': 'starting', 'frame': None, 'detections': [], 'video_seconds': 0}
        self.thread = threading.Thread(target=self.run, daemon=True)

    def publish(self, **values):
        with self.lock:
            self.snapshot = {**self.snapshot, **values}

    def read(self):
        with self.lock:
            return dict(self.snapshot)

    def run(self):
        source = None
        try:
            if self.stop_event.is_set():
                return
            source = VideoSource(self.camera.source)
            if source.live:
                source = LiveFrameReader(source, self.stop_event)
            detector = Detector(self.camera.detection_types, live=source.live)
            live_detection = source.live and bool(self.camera.detection_types)
            sample_interval = LIVE_DETECTION_INTERVAL if live_detection else PLAYBACK_INTERVAL
            gate = AlertGate()
            settings = getattr(self.camera, 'event_settings', {})
            ppe_thresholds = getattr(detector, 'ppe_thresholds', None)
            rules = CameraRules(self.camera.detection_types, settings, sample_interval=sample_interval,
                                ppe_thresholds=ppe_thresholds)
            zone_signature = None
            recorded_clip_events = set()
            started = time.monotonic()
            next_sample = 0

            while not self.stop_event.is_set():
                if source.live:
                    if self.stop_event.wait(max(0, next_sample - time.monotonic())):
                        break
                    # Time each request from its start, including the wait for a fresh frame and inference.
                    next_sample = time.monotonic() + sample_interval
                ok, frame, seconds = source.read()
                if self.stop_event.is_set():
                    break
                if not ok:
                    if source.live:
                        self.publish(status='disconnected')
                        break
                    source.rewind()
                    detector.reset_tracks()
                    rules = CameraRules(self.camera.detection_types, settings, sample_interval=sample_interval,
                                        ppe_thresholds=ppe_thresholds)
                    zone_signature = None
                    gate = AlertGate()
                    started, next_sample = time.monotonic(), 0
                    continue
                if not source.live:
                    if self.stop_event.wait(max(0, started + seconds - time.monotonic())):
                        break
                    if seconds + 1e-6 < next_sample:
                        continue
                    next_sample = seconds + sample_interval
                preview = display_frame(frame)
                detections = detector.detect(frame if source.live else preview)
                plain_snapshot = None
                with Session() as db:
                    zones = list(db.scalars(select(Zone).where(Zone.camera_id == self.camera.id)))
                    signature = tuple((zone.id, tuple(map(tuple, zone.points)), tuple(zone.detection_types), zone.kind) for zone in zones)
                    if signature != zone_signature:
                        gate = AlertGate()
                        zone_signature = signature
                    findings = rules.evaluate(detections, zones, seconds)
                    for finding in gate.update(findings, seconds):
                        event = (signature, source.frame_index, finding.kind, finding.zone_id, finding.track_id)
                        if not source.live and event in recorded_clip_events:
                            continue
                        if plain_snapshot is None:
                            plain_snapshot = jpeg_bytes(frame)
                        trigger_boxes = [{key: item[key] for key in ('label', 'box', 'confidence')}
                                        for item in finding.evidence]
                        db.add(Alert(camera_id=self.camera.id, zone_name=finding.zone_name,
                                    kind=finding.kind, track_id=finding.track_id,
                                    confidence=finding.confidence, video_seconds=seconds,
                                    snapshot=evidence_jpeg(frame, trigger_boxes) if trigger_boxes else plain_snapshot,
                                    plain_snapshot=plain_snapshot, trigger_boxes=trigger_boxes))
                        if not source.live:
                            recorded_clip_events.add(event)
                    db.commit()
                preview_jpeg = (plain_snapshot if preview is frame else None) or jpeg_bytes(preview)
                self.publish(status='running', frame=base64.b64encode(preview_jpeg).decode(),
                            detections=detections, video_seconds=round(seconds, 2))
        except Exception as exc:
            self.publish(status='error', error=str(exc))
        finally:
            if source:
                source.close()
            if self.stop_event.is_set():
                self.publish(status='stopped')

    def stop(self):
        if self.thread.is_alive():
            self.publish(status='stopping')
        self.stop_event.set()
