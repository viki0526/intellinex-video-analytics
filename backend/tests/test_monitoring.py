import base64
import time
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import main, worker
from app.db import Alert, Camera, Zone, initialize_database
from app.ingestion import jpeg_bytes


def test_existing_camera_schema_is_upgraded_in_place(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path / "previous.db"}')
    with engine.begin() as connection:
        statements = [
            'CREATE TABLE cameras (id INTEGER PRIMARY KEY, name TEXT, source TEXT)',
            'CREATE TABLE zones (id INTEGER PRIMARY KEY, camera_id INTEGER, name TEXT, points JSON)',
            'CREATE TABLE alerts (id INTEGER PRIMARY KEY, camera_id INTEGER, zone_name TEXT, kind TEXT, track_id INTEGER, confidence FLOAT, video_seconds FLOAT, created_at DATETIME, snapshot BLOB)',
            """INSERT INTO cameras VALUES (7, 'Existing camera', '/media/work.mp4')""",
            """INSERT INTO zones VALUES (3, 7, 'Work area', '[[0,0],[1,0],[0,1]]')""",
        ]
        for statement in statements:
            connection.exec_driver_sql(statement)
        legacy_snapshot = jpeg_bytes(np.zeros((80, 120, 3), np.uint8))
        connection.exec_driver_sql(
            "INSERT INTO alerts VALUES (4, 7, 'Work area', 'hardhat', 1, .92, 2, '2025-01-01 00:00:00', ?)",
            (legacy_snapshot,),
        )
    initialize_database(engine)
    initialize_database(engine)
    with sessionmaker(engine)() as session:
        assert session.get(Camera, 7).detection_types == []
        assert session.get(Zone, 3).detection_types == []
        assert session.get(Camera, 7).thumbnail is None
        assert session.get(Camera, 7).event_settings == {}
        assert session.get(Camera, 7).location == ''
        assert session.get(Zone, 3).kind == 'roi'
    monkeypatch.setattr(main, 'initialize_database', lambda: initialize_database(engine))
    monkeypatch.setattr(main, 'Session', sessionmaker(engine))
    monkeypatch.setattr(main, 'workers', {})
    with TestClient(main.app) as client:
        detail = client.get('/api/alerts/4').json()
        assert detail['trigger_boxes'] == []
        assert detail['plain_snapshot_url'] is None
        assert detail['review_label'] is None
        assert client.get(detail['snapshot_url']).content == legacy_snapshot
        assert client.get(detail['snapshot_url'], params={'variant': 'plain'}).status_code == 404
    engine.dispose()


def test_live_worker_disconnects_and_releases_source_after_failed_read(monkeypatch):
    calls = []

    def open_source(_url):
        calls.append('open')

        def grab():
            calls.append('grab')
            return False

        return SimpleNamespace(live=True, capture=SimpleNamespace(grab=grab), close=lambda: calls.append('close'))

    camera = SimpleNamespace(id=1, detection_types=[], source='rtsp://camera/live')
    monkeypatch.setattr(worker, 'Detector', lambda _, *, live: None)
    monkeypatch.setattr(worker, 'VideoSource', open_source)
    camera_worker = worker.CameraWorker(camera)
    camera_worker.thread.start()
    camera_worker.thread.join(2)
    assert not camera_worker.thread.is_alive()
    assert camera_worker.read()['status'] == 'disconnected'
    assert calls == ['open', 'grab', 'close']


def test_live_worker_skips_frames_during_inference_and_keeps_overlays_matched(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path / "live.db"}')
    initialize_database(engine)
    monkeypatch.setattr(worker, 'Session', sessionmaker(engine))
    detecting, advanced, done = Event(), Event(), Event()
    skipped = 0
    inferred = []
    retrieved = []
    published = []

    def grab():
        nonlocal skipped
        if done.wait(.005):
            return False
        if detecting.is_set():
            skipped += 1
            if skipped >= 12:
                advanced.set()
        return True

    def retrieve():
        value = 200 if advanced.is_set() else 20
        retrieved.append(value)
        return True, np.full((20, 30, 3), value, np.uint8)

    def detect(frame):
        value = int(frame[0, 0, 0])
        inferred.append(value)
        if len(inferred) == 1:
            detecting.set()
            assert advanced.wait(2), 'Capture stalled during inference'
        else:
            done.set()
        return [{'label': 'person', 'track_id': value, 'box': [.1, .1, .9, .9], 'confidence': .9}]

    camera = SimpleNamespace(id=1, detection_types=['hardhat'], source='rtsp://camera/live')
    source = SimpleNamespace(live=True, opened_at=time.monotonic(), close=lambda: None,
                             capture=SimpleNamespace(grab=grab, retrieve=retrieve))
    monkeypatch.setattr(worker, 'VideoSource', lambda _: source)
    monkeypatch.setattr(worker, 'Detector', lambda _, *, live: SimpleNamespace(detect=detect))
    monkeypatch.setattr(worker, 'LIVE_DETECTION_INTERVAL', .2)
    camera_worker = worker.CameraWorker(camera)
    publish = camera_worker.publish

    def observe(**values):
        publish(**values)
        if values['status'] == 'running':
            jpeg = np.frombuffer(base64.b64decode(values['frame']), dtype=np.uint8)
            image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            published.append((int(image[0, 0, 0]), values['detections'][0]['track_id']))

    monkeypatch.setattr(camera_worker, 'publish', observe)
    camera_worker.thread.start()
    try:
        camera_worker.thread.join(4)
        assert camera_worker.read()['status'] == 'disconnected'
        assert retrieved == inferred == [20, 200]
        assert published == [(20, 20), (200, 200)]
    finally:
        done.set()
        camera_worker.stop()
        camera_worker.thread.join(2)
        engine.dispose()


def test_rtsp_samples_full_frames_five_seconds_apart_and_skips_backlog(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path / "cadence.db"}')
    initialize_database(engine)
    monkeypatch.setattr(worker, 'Session', sessionmaker(engine))
    now = 0.0
    starts = []
    inference_times = iter([2., 7., 2.])
    frame = np.zeros((720, 1280, 3), np.uint8)

    def wait(seconds):
        nonlocal now
        now += seconds
        return False

    def read():
        if len(starts) == 3:
            return False, None, now
        return True, frame, now

    def detect(image):
        nonlocal now
        assert image is frame
        starts.append(now)
        now += next(inference_times)
        return []

    camera = SimpleNamespace(id=1, detection_types=['hardhat'], source='rtsp://camera/live')
    source = SimpleNamespace(live=True, read=read, close=lambda: None)
    monkeypatch.setattr(worker, 'time', SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(worker, 'VideoSource', lambda _: source)
    monkeypatch.setattr(worker, 'LiveFrameReader', lambda source, stop_event: source)
    monkeypatch.setattr(worker, 'Detector', lambda _, *, live: SimpleNamespace(detect=detect))
    camera_worker = worker.CameraWorker(camera)
    monkeypatch.setattr(camera_worker.stop_event, 'wait', wait)
    try:
        camera_worker.run()
        assert camera_worker.read()['status'] == 'disconnected'
        assert starts == [0., 5., 12.]
        assert now == 17.  # The first deadline after the overrun is five seconds from the fresh sample.
    finally:
        engine.dispose()


def test_continuous_recording_saves_snapshot_pairs_and_reviews(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path / "test.db"}', connect_args={'check_same_thread': False})
    sessions = sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(main, 'initialize_database', lambda: initialize_database(engine))
    monkeypatch.setattr(main, 'Session', sessions)
    monkeypatch.setattr(worker, 'Session', sessions)
    monkeypatch.setattr(main, 'workers', {})
    clip = str(tmp_path / 'camera.mp4')
    width, height = 1040, 640
    writer = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*'mp4v'), 10, (width, height))
    assert writer.isOpened()
    for index in range(18):
        writer.write(np.full((height, width, 3), 40 if index < 6 else 110 + 4 * index, np.uint8))
    writer.release()
    observed = []
    loops = []
    kinds = ['hardhat', 'safety_vest']
    helmet = {'label': 'no-hardhat', 'box': [.4, .12, .65, .25], 'confidence': .46}
    vest = {'label': 'no-safety vest', 'box': [.36, .41, .57, .54], 'confidence': .44}
    stray = {**helmet, 'box': [.84, .12, .95, .25]}

    class EvidenceDetector:
        ppe_thresholds = {'person': .3, 'no-helmet': .4, 'no-vest': .4}

        def __init__(self, detection_types, *, live):
            assert detection_types == kinds
            assert not live

        def detect(self, frame):
            assert frame.shape[1] == 960
            missing = frame.mean() > 100
            observed.append(missing)
            return [
                {'label': 'person', 'track_id': 1, 'box': [.25, .1, .75, .9], 'confidence': .35},
                {**helmet, 'label': helmet['label'] if missing else 'hardhat', 'track_id': None},
                {**vest, 'label': vest['label'] if missing else 'safety vest', 'track_id': None},
                {**stray, 'track_id': None},
            ]

        def reset_tracks(self):
            loops.append(True)

    monkeypatch.setattr(worker, 'Detector', EvidenceDetector)
    full_zone = {'name': 'Loading bay', 'points': [[0, 0], [1, 0], [1, 1], [0, 1]],
                 'detection_types': kinds}
    payload = {'source': clip, 'name': 'Bay camera', 'detection_types': kinds, 'zones': [full_zone]}
    with TestClient(main.app) as client:
        preview = client.post('/api/preview', json={'source': clip})
        assert base64.b64decode(preview.json()['frame']).startswith(b'\xff\xd8')
        invalid = client.post('/api/cameras', json={**payload, 'detection_types': ['parking']})
        assert invalid.status_code == 422
        assert client.get('/api/cameras').json() == []
        created = client.post('/api/cameras', json=payload)
        assert created.status_code == 201
        camera = created.json()
        route = f'/api/cameras/{camera["id"]}'
        assert client.get(camera['thumbnail_url']).headers['content-type'] == 'image/jpeg'
        zone = client.get(route + '/zones').json()[0]
        assert zone['detection_types'] == kinds
        assert zone['points'] == full_zone['points']
        assert client.post(route + '/start').status_code == 200
        deadline = time.monotonic() + 8
        while len(loops) < 2 and time.monotonic() < deadline:
            time.sleep(.05)
        assert len(loops) >= 2
        assert False in observed and True in observed
        assert client.get(route).json()['status'] == 'running'
        rows = client.get('/api/alerts', params={'camera_id': camera['id']}).json()
        assert len(rows) == 2
        alerts = {alert['kind']: alert for alert in rows}
        assert alerts['hardhat']['video_seconds'] == alerts['safety_vest']['video_seconds']
        assert .9 <= alerts['hardhat']['video_seconds'] < 1.8
        source = cv2.VideoCapture(clip)
        try:
            source.set(cv2.CAP_PROP_POS_FRAMES, round(alerts['hardhat']['video_seconds'] * 10))
            ok, source_frame = source.read()
            assert ok
        finally:
            source.release()
        source_jpeg = jpeg_bytes(source_frame)
        plain = cv2.imdecode(np.frombuffer(source_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)

        for kind, expected, other in [('hardhat', helmet, vest), ('safety_vest', vest, helmet)]:
            alert = alerts[kind]
            assert alert['zone_name'] == 'Loading bay'
            assert alert['review_label'] is None
            detail = client.get(f'/api/alerts/{alert["id"]}').json()
            assert detail['camera_name'] == 'Bay camera'
            assert detail['trigger_boxes'] == [expected]
            clean = client.get(alert['plain_snapshot_url'])
            assert clean.headers['content-type'] == 'image/jpeg'
            assert clean.content == source_jpeg
            annotated = client.get(alert['snapshot_url'])
            assert annotated.headers['content-type'] == 'image/jpeg'
            image = cv2.imdecode(np.frombuffer(annotated.content, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert image.shape == plain.shape == (height, width, 3)
            for actual, original in [(image[:32], plain[:32]), (image[-32:], plain[-32:]),
                                     (image[:, :32], plain[:, :32]), (image[:, -32:], plain[:, -32:])]:
                np.testing.assert_array_equal(actual, original)
            for box in [expected, other, stray]:
                left, top, _, bottom = box['box']
                x, y = round(left * (width - 1)), round((top + bottom) / 2 * (height - 1))
                if box is expected:
                    blue, _, red = image[y, x]
                    assert int(red) - int(blue) > 60
                else:
                    np.testing.assert_array_equal(image[y, x], plain[y, x])

        alert_path = f'/api/alerts/{alerts["hardhat"]["id"]}'
        assert client.get('/api/alerts/999999').status_code == 404
        assert client.put('/api/alerts/999999/review', json={'review_label': 'valid'}).status_code == 404
        assert client.put(alert_path + '/review', json={'review_label': 'maybe'}).status_code == 422
        for label in ['valid', 'invalid']:
            saved = client.put(alert_path + '/review', json={'review_label': label})
            assert saved.json() == {'review_label': label}
            assert client.get(alert_path).json()['review_label'] == label
        assert {item['kind']: item['review_label'] for item in client.get('/api/alerts').json()} == {
            'hardhat': 'invalid', 'safety_vest': None,
        }
        configuration = {'name': 'Updated bay', 'location': 'Basement', 'remark': 'Staff entrance',
                         'detection_types': kinds, 'zones': client.get(route + '/zones').json(),
                         'event_settings': {'hardhat': {'enabled': True}}}
        changed = client.put(route + '/configuration', json=configuration)
        assert changed.status_code == 200, changed.text
        assert changed.json()['name'] == 'Updated bay'
        assert changed.json()['location'] == 'Basement'
        assert changed.json()['status'] in ('starting', 'running')
        assert client.post(route + '/stop').status_code == 200
    with sessions() as session:
        saved = session.get(Alert, alerts['hardhat']['id'])
        assert saved.review_label == 'invalid'
        assert saved.plain_snapshot == source_jpeg
        assert saved.trigger_boxes == [helmet]
    engine.dispose()


def test_camera_configuration_persists_settings_and_protects_credentials(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path / "settings.db"}', connect_args={'check_same_thread': False})
    sessions = sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(main, 'initialize_database', lambda: initialize_database(engine))
    monkeypatch.setattr(main, 'Session', sessions)
    monkeypatch.setattr(main, 'workers', {})
    with TestClient(main.app) as client:
        camera = client.post('/api/cameras', json={'name': 'Private source',
                 'source': 'rtsp://operator:secret@localhost/live'}).json()
        assert camera['detection_types'] == []
        assert camera['source'] == 'rtsp://***@localhost/live'
        route = f"/api/cameras/{camera['id']}"
        settings = {'overcrowding': {'enabled': True, 'threshold': 4, 'duration_seconds': 8}}
        zone = {'name': 'Lobby', 'points': [[0, 0], [1, 0], [1, 1], [0, 1]],
                'kind': 'roi', 'detection_types': ['overcrowding']}
        body = {'location': 'Lobby', 'detection_types': ['overcrowding'], 'zones': [zone], 'event_settings': settings}
        response = client.put(route + '/configuration', json=body)
        assert response.status_code == 200, response.text
        assert client.get(route).json()['event_settings']['overcrowding']['threshold'] == 4
        invalid = {**body, 'event_settings': {'overcrowding': {'duration_seconds': -1}}, 'name': 'Invalid'}
        assert client.put(route + '/configuration', json=invalid).status_code == 422
        assert client.get(route).json()['name'] == 'Private source'
        with sessions() as session:
            assert session.get(Camera, camera['id']).source == 'rtsp://operator:secret@localhost/live'
        tripwire = {**zone, 'kind': 'tripwire', 'name': 'Door', 'detection_types': ['tripwire_person']}
        unused = {**zone, 'name': 'Spare ROI', 'detection_types': []}
        configured = {**body, 'detection_types': ['overcrowding', 'tripwire_person'], 'zones': [zone, unused, tripwire]}
        assert client.put(route + '/configuration', json=configured).status_code == 200
        saved = client.get(route + '/zones').json()
        assert [z['detection_types'] for z in saved] == [['overcrowding'], [], ['tripwire_person']]
        for entry in saved:
            del entry['detection_types']
        assert client.put(route + '/zones', json=saved).json()[1]['detection_types'] == []
        invalid = [dict(zone, detection_types=['tripwire_person'])]
        assert client.put(route + '/zones', json=invalid).status_code == 422
        assert len(client.get(route + '/zones').json()) == 3
        assert client.put(route + '/configuration', json={'detection_types': [], 'zones': []}).status_code == 200
        assert client.get(route).json()['event_settings']['overcrowding']['enabled'] is False
        assert client.delete(route).status_code == 200
        assert client.get(route).status_code == 404
    engine.dispose()
