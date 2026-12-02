import base64
import json
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import main, collision_runtime as runtime
from app.db import Camera, initialize_database
from collision.image_risk import GroundArea
from collision.layout import FrameLayout


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine(f'sqlite:///{tmp_path / "app.db"}', connect_args={'check_same_thread': False})
    sessions = sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(main, 'initialize_database', lambda: initialize_database(engine))
    monkeypatch.setattr(main, 'Session', sessions)
    monkeypatch.setattr(runtime, 'Session', sessions)
    monkeypatch.setattr(runtime, 'ROOT', tmp_path)
    monkeypatch.setattr(main, 'workers', {})
    with TestClient(main.app) as test_client:
        yield test_client
    engine.dispose()


GROUND = {'name': 'Driveway', 'kind': 'ground_roi', 'points': [[.1,.1],[.9,.1],[.9,.9],[.1,.9]],
          'detection_types': ['collision']}


def test_event_configuration_keeps_collision_and_ppe_rois_separate(client):
    camera = client.post('/api/cameras', json={'name': 'Site', 'source': 'rtsp://site/live'}).json()
    route = f"/api/cameras/{camera['id']}"
    body = {'detection_types': ['hardhat', 'collision'], 'zones': [GROUND,
            {**GROUND, 'kind': 'roi', 'name': 'PPE', 'detection_types': ['hardhat']}],
            'event_settings': {'collision': {'enabled': True, 'notify': True, 'popup': True}}}
    response = client.put(route + '/configuration', json=body)
    assert response.status_code == 200, response.text
    assert response.json()['event_settings']['collision']['notify'] is False
    zones = client.get(route + '/zones').json()
    assert [zone['kind'] for zone in zones] == ['ground_roi', 'roi']
    for kind, rules in [('roi', ['collision']), ('tripwire', ['collision']), ('ground_roi', ['hardhat'])]:
        rejected = client.put(route + '/configuration', json={**body, 'zones': [{**GROUND, 'kind': kind, 'detection_types': rules}]})
        assert rejected.status_code == 422
        assert client.get(route + '/zones').json() == zones  # Invalid edits roll back.
    assert client.put(route + '/zones', json=[]).status_code == 422
    assert client.get(route + '/collision').json()['enabled'] is True
    # Disabling the event preserves a ground polygon for later reuse.
    assert client.put(route + '/configuration', json={'detection_types': [], 'zones': [{**GROUND, 'detection_types': []}]}).status_code == 200


def test_monitoring_lifecycle_and_zone_only_save_update_the_running_collector(client, monkeypatch):
    calls = []
    class Worker:
        def __init__(self, camera):
            calls.append(('build', camera.id, camera.detection_types))
            self.stop_event = threading.Event()
            self.thread = threading.Thread(target=self.stop_event.wait)
        def stop(self): self.stop_event.set(); calls.append('stop')
        def read(self): return {'status': 'running' if self.thread.is_alive() else 'stopped', 'frame': None}
        def update_zones(self): calls.append('reload_zones')
    monkeypatch.setattr(runtime, 'CollisionCameraWorker', Worker)
    camera = client.post('/api/cameras', json={'name': 'Site', 'source': 'rtsp://site/live'}).json()
    route = f"/api/cameras/{camera['id']}"
    body = {'detection_types': ['collision'], 'zones': [GROUND]}
    assert client.put(route + '/configuration', json=body).status_code == 200
    assert client.post(route + '/start').status_code == 200
    assert client.put(route + '/zones', json=[{**GROUND, 'name': 'New ground area'}]).status_code == 200
    assert 'reload_zones' in calls
    assert client.post(route + '/stop').status_code == 200
    main.workers[camera['id']].thread.join(1)
    assert not main.workers[camera['id']].thread.is_alive()


@pytest.mark.parametrize('source_size', [(1920,1080), (1600,1200), (720,1280)])
def test_app_polygon_and_live_boxes_roundtrip_through_letterboxing(tmp_path, source_size):
    layout = FrameLayout(source_size, (960,540))
    points = [[.1,.1],[.9,.1],[.9,.9],[.1,.9]]
    assert np.allclose(layout.to_source(layout.to_analysis(points)), points)
    path = tmp_path / 'area.json'
    path.write_text(json.dumps({'coordinate_space': 'source_normalized', 'regions': [{'id': 41, 'points': points}]}))
    area = GroundArea.load(path, source_size, (960,540))
    feet = layout.to_analysis([[.5,.6], [.95,.6]])
    people = [{'ground_anchor': feet[0]}, {'ground_anchor': feet[1]}]
    assert area.qualify(people, (960,540)) == [people[0]]
    assert people[0]['ground_region_ids'] == [41]
    assert people[1]['inside_ground_area'] is False


def test_live_packet_matches_source_image_and_boxes_after_padding_is_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'ROOT', tmp_path)
    monkeypatch.setattr(runtime, 'collision_status', lambda _: {'state': 'review_only', 'running': True})
    camera = SimpleNamespace(id=4, source='rtsp://site/live')
    collector = runtime.CollisionRuntime(camera)
    collector.output.mkdir(parents=True)
    layout = FrameLayout((1600,1200), (960,540))
    image = np.zeros((540,960,3), np.uint8)
    image[:,120:840] = 200
    _, jpeg = cv2.imencode('.jpg', image)
    (collector.output / 'live.json').write_text(json.dumps({
        'source_binding': collector.binding, 'frame': base64.b64encode(jpeg).decode(),
        'source_size': [1600,1200], 'analysis_size': [960,540], 'video_seconds': 12.5,
        'detections': [{'label': 'person', 'box': np.array(layout.to_analysis([[.1,.2],[.6,.8]])).ravel().tolist()}]}))
    packet = collector.read()
    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(packet['frame']), np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (540,720,3)
    assert decoded.mean() > 198
    assert packet['detections'][0]['box'] == pytest.approx([.1,.2,.6,.8])
    assert packet['video_seconds'] == 12.5


@pytest.mark.parametrize('ppe', [False, True])
def test_composite_starts_and_stops_both_pipelines_without_mixing_boxes(monkeypatch, ppe):
    calls = []
    class Runtime:
        process = SimpleNamespace(poll=lambda: None)
        def __init__(self, camera): pass
        def start(self, stop): calls.append('collision_start')
        def stop(self): calls.append('collision_stop')
        def read(self): return {'frame': 'collision-frame', 'detections': ['collision-box'], 'collision': {'state': 'review_only'}}
        def update_zones(self): calls.append('zones')
    class Primary:
        def __init__(self, camera):
            assert camera.detection_types == ['hardhat']
            self.done = threading.Event()
            self.thread = threading.Thread(target=self.done.wait)
        def read(self): return {'status': 'running', 'frame': 'ppe-frame', 'detections': ['ppe-box']}
        def stop(self): self.done.set(); calls.append('ppe_stop')
    monkeypatch.setattr(runtime, 'CollisionRuntime', Runtime)
    monkeypatch.setattr(runtime, 'CameraWorker', Primary)
    worker = runtime.CollisionCameraWorker(SimpleNamespace(id=4, source='rtsp://site/live', event_settings={},
                                                         detection_types=['collision', 'hardhat'] if ppe else ['collision']))
    worker.thread.start()
    try:
        deadline = time.monotonic() + 2
        while not worker.read()['frame'] and time.monotonic() < deadline: time.sleep(.01)
        snapshot = worker.read()
        assert snapshot['frame'] == ('ppe-frame' if ppe else 'collision-frame')
        assert snapshot['detections'] == (['ppe-box'] if ppe else ['collision-box'])
        worker.update_zones()
    finally:
        worker.stop(); worker.thread.join(2)
    assert not worker.thread.is_alive()
    assert worker.read()['status'] == 'stopped'
    assert 'collision_start' in calls and 'collision_stop' in calls and 'zones' in calls
    assert ('ppe_stop' in calls) == ppe
