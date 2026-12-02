import asyncio
import base64
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated, Literal
from urllib.parse import urlsplit

import psutil
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import delete, func, select, update

from .db import DATA, Alert, Camera, Session, Zone, initialize_database
from .ingestion import preview_jpeg
from .worker import CameraWorker

workers = {}
worker_lock = Lock()


@asynccontextmanager
async def lifespan(app):
    initialize_database()
    app.state.started = monotonic()
    yield
    active = list(workers.values())
    for worker in active:
        worker.stop()
    await asyncio.gather(*(asyncio.to_thread(worker.thread.join, 12) for worker in active))
    workers.clear()


app = FastAPI(title='Intellinex Video Analytics', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:3000', 'http://127.0.0.1:3000'], allow_methods=['*'], allow_headers=['*'])


# Wrapper class for video sources (RTSP streams or local MP4 files) that handles opening, reading, 
# rewinding, and closing the source. It also provides utility functions for displaying frames, encoding 
# frames to JPEG, and generating a preview JPEG from a video source.
class SourceInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    source: str = Field(min_length=1, max_length=2048)

    @field_validator('source')
    @classmethod
    def source_valid(cls, value):
        if value.lower().startswith(('rtsp://', 'rtsps://')):
            parsed = urlsplit(value)
            if not parsed.hostname:
                raise ValueError('Use an RTSP URL with a camera hostname')
            if parsed.username == '***':
                raise ValueError('Enter the full camera URI with credentials when changing a protected source')
            return value
        sample_paths = {'data/sample.mp4', 'data/courtyard.mp4', 'data/entrance.mp4'}
        path = DATA / Path(value).name if value in sample_paths else Path(value).expanduser().resolve()
        if path.suffix.lower() != '.mp4' or not path.is_file():
            raise ValueError('Use an existing local MP4 path or RTSP URL')
        return str(path)


Coordinate = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


def unique_types(values):
    if len(set(values)) != len(values):
        raise ValueError('Choose each detection type once')
    return values


DetectionType = Literal['intrusion', 'parking', 'hardhat', 'safety_vest', 'overcrowding', 'loitering',
                        'away_from_post', 'tripwire_person', 'tripwire_vehicle', 'collision']
DetectionTypes = Annotated[list[DetectionType], Field(max_length=10), AfterValidator(unique_types)]
EventType = Literal['intrusion', 'parking', 'hardhat', 'safety_vest', 'safety_shoes', 'overcrowding', 'loitering',
                    'away_from_post', 'tripwire_person', 'tripwire_vehicle', 'abandoned_object',
                    'animal', 'tripwire_animal', 'fire_smoke', 'footfall', 'occupancy', 'collision']


class EventSetting(BaseModel):
    enabled: bool = False
    notify: bool = False
    popup: bool = False
    ai_analysis: bool = False
    threshold: int = Field(default=5, ge=1, le=1000)
    duration_seconds: float = Field(default=30, ge=0, le=86400, allow_inf_nan=False)


class ZoneInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    id: int | None = Field(default=None, gt=0)
    name: str = Field(min_length=1, max_length=100)
    points: list[tuple[Coordinate, Coordinate]] = Field(min_length=3, max_length=64) # points of polygon roi
    detection_types: DetectionTypes | None = None
    kind: Literal['roi', 'tripwire', 'ground_roi'] = 'roi'

    @model_validator(mode='after')
    def valid_polygon(self):
        pts = self.points
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))
        if len(set(pts)) != len(pts) or abs(area) < 1e-6:
            raise ValueError('Polygon must have distinct vertices and nonzero area')
        def orient(a, b, c):
            return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        edges = list(zip(pts, pts[1:] + pts[:1]))
        for i, (a, b) in enumerate(edges):
            for j in range(i + 1, len(edges)):
                if j == i + 1 or (i == 0 and j == len(edges) - 1):
                    continue
                c, d = edges[j]
                if orient(a, b, c) * orient(a, b, d) <= 0 and orient(c, d, a) * orient(c, d, b) <= 0:
                    if max(min(a[0], b[0]), min(c[0], d[0])) <= min(max(a[0], b[0]), max(c[0], d[0])) and max(min(a[1], b[1]), min(c[1], d[1])) <= min(max(a[1], b[1]), max(c[1], d[1])):
                        raise ValueError('Polygon edges must not intersect')
        return self


class CameraConfiguration(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    detection_types: DetectionTypes
    zones: list[ZoneInput] = Field(max_length=20)
    name: str | None = Field(default=None, min_length=1, max_length=100)
    source: str | None = None
    location: str | None = Field(default=None, max_length=200)
    remark: str | None = Field(default=None, max_length=2000)
    event_settings: dict[EventType, EventSetting] | None = None

    @field_validator('source')
    @classmethod
    def valid_source(cls, value):
        return SourceInput.source_valid(value) if value is not None else None


class CameraInput(SourceInput):
    name: str = Field(min_length=1, max_length=100)
    detection_types: DetectionTypes = Field(default_factory=list)
    zones: list[ZoneInput] = Field(default_factory=list, max_length=20)
    location: str = Field(default='', max_length=200)
    remark: str = Field(default='', max_length=2000)
    event_settings: dict[EventType, EventSetting] = Field(default_factory=dict)


class AlertReviewInput(BaseModel):
    review_label: Literal['valid', 'invalid']


def require_camera(db, camera_id):
    camera = db.get(Camera, camera_id)
    if not camera:
        raise HTTPException(404, 'Camera not found')
    return camera


def redact_source(source):
    parsed = urlsplit(source)
    if parsed.scheme in ('rtsp', 'rtsps') and '@' in parsed.netloc:
        return parsed._replace(netloc='***@' + parsed.netloc.rsplit('@', 1)[1]).geturl()
    return source


def camera_info(camera, count):
    worker = workers.get(camera.id)
    return {'id': camera.id, 'name': camera.name, 'detection_types': camera.detection_types,
            'source_type': 'RTSP' if camera.source.lower().startswith('rtsp') else 'MP4',
            'status': worker.read()['status'] if worker else 'idle', 'zone_count': count,
            'source': redact_source(camera.source), 'source_has_credentials': '@' in urlsplit(camera.source).netloc,
            'location': camera.location, 'remark': camera.remark,
            'event_settings': camera.event_settings,
            'thumbnail_url': f'/api/cameras/{camera.id}/thumbnail'}


def build_worker(camera):
    if 'collision' in camera.detection_types:
        from .collision_runtime import CollisionCameraWorker
        return CollisionCameraWorker(camera)
    return CameraWorker(camera)


@app.get('/api/cameras/{camera_id}/collision')
def camera_collision(camera_id: int):
    from .collision_runtime import collision_status
    with Session() as db:
        camera = require_camera(db, camera_id)
        return {**collision_status(camera_id), 'enabled': 'collision' in camera.detection_types}


@app.get('/api/cameras/{camera_id}/collision/preview')
def collision_preview(camera_id: int):
    from .collision_runtime import profile_path, read_json
    with Session() as db:
        require_camera(db, camera_id)
    profile = profile_path(camera_id)
    config = read_json(profile)
    image = profile.parent / config.get('output_dir', str(DATA / f'collision/s{camera_id}')) / 'annotated.jpg'
    if not image.is_file():
        raise HTTPException(404, 'Start collision monitoring to get a preview')
    return Response(image.read_bytes(), media_type='image/jpeg', headers={'Cache-Control': 'no-store'})


@app.get('/api/cameras')
def cameras():
    with Session() as db:
        counts = dict(db.execute(select(Zone.camera_id, func.count()).group_by(Zone.camera_id)).all())
        return [camera_info(camera, counts.get(camera.id, 0)) for camera in db.scalars(select(Camera).order_by(Camera.id))]


@app.get('/api/monitoring/summary')
def monitoring_summary():
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    with Session() as db:
        detections = db.scalar(select(func.count(Alert.id)).where(Alert.created_at >= since))
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(str(DATA))
    return {
        'detections_24h': detections,
        'uptime_seconds': int(monotonic() - app.state.started),
        'cpu_percent': psutil.cpu_percent(interval=.1),
        'cpu_count': psutil.cpu_count(),
        'memory_percent': memory.percent, 'memory_total': memory.total,
        'disk_percent': disk.percent, 'disk_total': disk.total, 'disk_used': disk.used,
    }


@app.get('/api/cameras/{camera_id}')
def camera_detail(camera_id: int):
    with Session() as db:
        camera = require_camera(db, camera_id)
        count = db.scalar(select(func.count(Zone.id)).where(Zone.camera_id == camera_id))
        return camera_info(camera, count)


def read_preview(source):
    try:
        return preview_jpeg(source)
    except RuntimeError as error:
        raise HTTPException(422, str(error)) from error


@app.post('/api/preview')
def preview(body: SourceInput):
    return {'frame': base64.b64encode(read_preview(body.source)).decode()}


@app.get('/api/cameras/{camera_id}/preview')
def camera_preview(camera_id: int):
    with Session() as db:
        camera = require_camera(db, camera_id)
        worker = workers.get(camera_id)
        current_frame = worker.read()['frame'] if worker else None
        if current_frame:
            return {'frame': current_frame}
        image = read_preview(camera.source)
        camera.thumbnail = image
        db.commit()
        return {'frame': base64.b64encode(image).decode()}


@app.get('/api/cameras/{camera_id}/thumbnail')
def thumbnail(camera_id: int):
    with Session() as db:
        camera = require_camera(db, camera_id)
        image = camera.thumbnail
        if not image:
            if camera.source.lower().startswith('rtsp'):
                raise HTTPException(404, 'Preview this camera to capture a thumbnail')
            image = read_preview(camera.source)
            camera.thumbnail = image
            db.commit()
        return Response(image, media_type='image/jpeg', headers={'Cache-Control': 'private, max-age=60'})


@app.post('/api/cameras', status_code=201)
def add_camera(body: CameraInput):
    with Session() as db:
        camera = Camera(name=body.name, source=body.source, detection_types=body.detection_types,
                        location=body.location, remark=body.remark,
                        event_settings=validated_settings(body.event_settings, body.detection_types))
        if body.zones:
            camera.thumbnail = read_preview(body.source)
        db.add(camera)
        db.flush()
        replace_zones(db, camera, body.zones)
        db.commit()
        return camera_info(camera, len(body.zones))


@app.post('/api/cameras/{camera_id}/start')
def start(camera_id: int):
    with worker_lock, Session() as db:
        camera = require_camera(db, camera_id)
        previous = workers.get(camera_id)
        if previous and previous.thread.is_alive():
            raise HTTPException(409, 'Camera is already running or stopping')
        worker = build_worker(camera)
        workers[camera_id] = worker
        worker.thread.start()
    return {'status': 'starting'}


@app.post('/api/cameras/{camera_id}/stop')
def stop(camera_id: int):
    with Session() as db:
        require_camera(db, camera_id)
    with worker_lock:
        if camera_id in workers:
            workers[camera_id].stop()
    return {'status': 'stopping'}


def stop_worker(camera_id):
    worker = workers.get(camera_id)
    if worker and worker.thread.is_alive():
        worker.stop()
        worker.thread.join(12)
        if worker.thread.is_alive():
            raise HTTPException(409, 'Camera is still stopping. Retry shortly.')


@app.post('/api/cameras/{camera_id}/restart')
def restart(camera_id: int):
    with worker_lock, Session() as db:
        camera = require_camera(db, camera_id)
        stop_worker(camera_id)
        worker = build_worker(camera)
        workers[camera_id] = worker
        worker.thread.start()
    return {'status': 'starting'}


@app.delete('/api/cameras/{camera_id}')
def delete_camera(camera_id: int):
    with worker_lock, Session() as db:
        camera = require_camera(db, camera_id)
        stop_worker(camera_id)
        db.execute(delete(Alert).where(Alert.camera_id == camera_id))
        db.execute(delete(Zone).where(Zone.camera_id == camera_id))
        db.delete(camera)
        db.commit()
        workers.pop(camera_id, None)
    return {'deleted': True}


@app.get('/api/cameras/{camera_id}/zones')
def zones(camera_id: int):
    with Session() as db:
        require_camera(db, camera_id)
        return [{'id': zone.id, 'name': zone.name, 'points': zone.points, 'detection_types': zone.detection_types, 'kind': zone.kind}
                for zone in db.scalars(select(Zone).where(Zone.camera_id == camera_id).order_by(Zone.id))]


def accepts_rule(kind, rule):
    if rule == 'collision' or kind == 'ground_roi':
        return rule == 'collision' and kind == 'ground_roi'
    return rule.startswith('tripwire_') == (kind == 'tripwire')


def replace_zones(db, camera, body):
    if len(body) > 20:
        raise HTTPException(422, 'Maximum 20 zones per camera')
    existing = {zone.id: zone for zone in db.scalars(select(Zone).where(Zone.camera_id == camera.id))}
    supplied_ids = [zone.id for zone in body if zone.id is not None]
    if len(set(supplied_ids)) != len(supplied_ids) or any(key not in existing for key in supplied_ids):
        raise HTTPException(422, 'Zone IDs must be unique and belong to this camera')
    collision_regions = 0
    for key, zone in existing.items():
        if key not in supplied_ids:
            db.delete(zone)
    for zone in body:
        entry = existing[zone.id] if zone.id is not None else Zone(camera_id=camera.id)
        detection_types = zone.detection_types
        if detection_types is None:
            detection_types = entry.detection_types if zone.id is not None else [
                rule for rule in camera.detection_types if accepts_rule(zone.kind, rule)]
        if not set(detection_types).issubset(camera.detection_types):
            raise HTTPException(422, 'Zone detection types must be enabled for this camera')
        if any(not accepts_rule(zone.kind, rule) for rule in detection_types):
            raise HTTPException(422, 'Assign collision detection to ground ROIs, crossing events to tripwires and other events to ROIs')
        if 'collision' in detection_types:
            from collision.image_risk import GroundArea
            try:
                GroundArea({'points': zone.points, 'reference_size': [960, 540]})
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            collision_regions += 1
        entry.name, entry.points, entry.detection_types = zone.name, zone.points, detection_types
        entry.kind = zone.kind
        db.add(entry)
    if 'collision' in camera.detection_types and not collision_regions:
        raise HTTPException(422, 'Select at least one ground ROI for collision detection')


def refresh_collision_zones(camera_id):
    worker = workers.get(camera_id)
    if worker and hasattr(worker, 'update_zones'):
        worker.update_zones()


@app.put('/api/cameras/{camera_id}/zones')
def save_zones(camera_id: int, body: list[ZoneInput]):
    with worker_lock, Session() as db:
        replace_zones(db, require_camera(db, camera_id), body)
        db.commit()
        refresh_collision_zones(camera_id)
    return zones(camera_id)


@app.put('/api/cameras/{camera_id}/configuration')
def configure(camera_id: int, body: CameraConfiguration):
    with worker_lock, Session() as db, db.no_autoflush:
        camera = require_camera(db, camera_id)
        worker = workers.get(camera.id)
        running = bool(worker and worker.thread.is_alive() and not worker.stop_event.is_set())
        source_changed = body.source is not None and body.source != camera.source
        types_changed = set(camera.detection_types) != set(body.detection_types)
        if source_changed:
            camera.thumbnail = read_preview(body.source)
            camera.source = body.source
        camera.detection_types = body.detection_types
        for field in ('name', 'location', 'remark'):
            value = getattr(body, field)
            if value is not None:
                setattr(camera, field, value)
        settings = body.event_settings
        if settings is None:
            settings = {kind: EventSetting.model_validate(value) for kind, value in camera.event_settings.items()}
        updated_settings = validated_settings(settings, body.detection_types)
        reload_worker = source_changed or types_changed or updated_settings != camera.event_settings
        camera.event_settings = updated_settings
        replace_zones(db, camera, body.zones)
        if reload_worker:
            stop_worker(camera.id)
        db.commit()
        if running and reload_worker:
            workers[camera.id] = build_worker(camera)
            workers[camera.id].thread.start()
        elif source_changed:
            workers.pop(camera.id, None)
        elif not reload_worker:
            refresh_collision_zones(camera_id)
        return camera_info(camera, len(body.zones))


def validated_settings(settings, enabled):
    stored = {kind: value.model_dump() for kind, value in settings.items()}
    for kind, value in stored.items():
        value['enabled'] = kind in enabled
        if kind == 'collision':
            value.update(notify=False, popup=False, ai_analysis=False)
        if 'duration_seconds' not in settings[kind].model_fields_set:
            value['duration_seconds'] = {'parking': 10, 'overcrowding': 5}.get(kind, 30)
    return stored


def alert_query():
    return select(Alert, Alert.snapshot.is_not(None), Alert.plain_snapshot.is_not(None))


def alert_info(alert, has_snapshot, has_plain_snapshot):
    created_at = alert.created_at
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    image_url = f'/api/alerts/{alert.id}/snapshot'
    return {'id': alert.id, 'camera_id': alert.camera_id, 'zone_name': alert.zone_name, 'kind': alert.kind,
            'track_id': alert.track_id, 'confidence': alert.confidence, 'video_seconds': alert.video_seconds,
            'created_at': created_at.isoformat(), 'review_label': alert.review_label,
            'snapshot_url': image_url if has_snapshot else None,
            'plain_snapshot_url': f'{image_url}?variant=plain' if has_plain_snapshot else None}


@app.get('/api/alerts')
def alerts(camera_id: int | None = None):
    with Session() as db:
        query = alert_query().order_by(Alert.id.desc()).limit(100)
        if camera_id is not None:
            query = query.where(Alert.camera_id == camera_id)
        return [alert_info(*row) for row in db.execute(query)]


@app.get('/api/alerts/{alert_id}')
def alert_detail(alert_id: int):
    with Session() as db:
        query = (alert_query().add_columns(Camera.name)
                 .outerjoin(Camera, Camera.id == Alert.camera_id).where(Alert.id == alert_id))
        row = db.execute(query).one_or_none()
        if row is None:
            raise HTTPException(404, 'Detection not found')
        alert, has_snapshot, has_plain_snapshot, camera_name = row
        return {**alert_info(alert, has_snapshot, has_plain_snapshot),
                'camera_name': camera_name, 'trigger_boxes': alert.trigger_boxes}


@app.put('/api/alerts/{alert_id}/review')
def review_alert(alert_id: int, body: AlertReviewInput):
    with Session() as db:
        result = db.execute(update(Alert).where(Alert.id == alert_id).values(review_label=body.review_label))
        if not result.rowcount:
            raise HTTPException(404, 'Detection not found')
        db.commit()
        return {'review_label': body.review_label}


@app.get('/api/alerts/{alert_id}/snapshot')
def alert_snapshot(alert_id: int, variant: Literal['annotated', 'plain'] = 'annotated'):
    with Session() as db:
        column = Alert.plain_snapshot if variant == 'plain' else Alert.snapshot
        image = db.scalar(select(column).where(Alert.id == alert_id))
        if image is None:
            raise HTTPException(404, 'Snapshot unavailable for this alert')
        return Response(image, media_type='image/jpeg', headers={'Cache-Control': 'private, max-age=86400'})


@app.websocket('/api/cameras/{camera_id}/stream')
async def stream(websocket: WebSocket, camera_id: int):
    with Session() as db:
        if not db.get(Camera, camera_id):
            await websocket.close(code=1008)
            return
    await websocket.accept()
    last = None
    try:
        while True:
            worker = workers.get(camera_id)
            snapshot = worker.read() if worker else {'status': 'idle', 'frame': None, 'detections': [], 'video_seconds': 0}
            if snapshot != last:
                await websocket.send_json(snapshot)
                last = snapshot
            try:
                event = await asyncio.wait_for(websocket.receive(), timeout=.2)
                if event['type'] == 'websocket.disconnect':
                    break
            except asyncio.TimeoutError:
                pass
    except (WebSocketDisconnect, RuntimeError):
        pass
