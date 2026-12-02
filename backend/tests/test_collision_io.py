import copy
import hashlib
import json
from pathlib import Path
import subprocess
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from collision.config import DEFAULTS, public_config
from collision.runner import ViewGuard
from collision.server import create_server
from collision.storage import atomic_json
from collision.video import Clips, Ingest


@pytest.fixture
def review_server(tmp_path):
    config = copy.deepcopy(DEFAULTS)
    config.update(output_dir=str(tmp_path), calibration=str(tmp_path / 'calibration.json'), ground_area=str(tmp_path / 'ground_area.json'),
                  source='rtsp://private:secret@example.invalid/live', source_ref='rtsp://private:secret@example.invalid/live')
    image = np.full((180,320,3),100,np.uint8)
    cv2.imwrite(str(tmp_path/'reference.jpg'),image)
    atomic_json(tmp_path/'reference.json',{'source_binding':'camera_hash','reference_size':[320,180],'camera_id':12})
    event = tmp_path/'runs/run_a/events/event_a'
    event.mkdir(parents=True)
    atomic_json(event/'event.json',{'id':'event_a','run_id':'run_a','candidates':[],'clip':{'state':'waiting'}})
    (event/'clip.mp4').write_bytes(b'0123456789')
    server = create_server(config,0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    yield f'http://127.0.0.1:{server.server_port}', tmp_path
    server.shutdown();server.server_close();thread.join()


def request(root,path,body=None,headers=None):
    h=headers or {}
    if body is not None:h={'Content-Type':'application/json',**h}
    req=urllib.request.Request(root+path,data=json.dumps(body).encode() if body is not None else None,headers=h)
    return urllib.request.urlopen(req,timeout=5)


def test_review_api_never_exposes_rtsp_credentials(review_server):
    root,_=review_server
    with request(root,'/api/status') as response:body=response.read()
    assert b'private:secret@' not in body and b'secret' not in body
    assert 'source' not in json.loads(body)['config']
    assert json.loads(body)['config']['source_ref']=='configured RTSP source (redacted)'


def test_calibration_requires_measured_nondegenerate_coordinates(review_server):
    root,directory=review_server
    body={'image_points':[[0,0],[1,0],[1,1],[0,1]],'world_points_m':[[0,0],[20,0],[20,10],[0,10]]}
    with request(root,'/api/calibration',body) as response:value=json.load(response)
    assert value['source_binding']=='camera_hash'
    assert value['reference_sha256']==hashlib.sha256((directory/'reference.jpg').read_bytes()).hexdigest()
    before=(directory/'calibration.json').read_bytes()
    body['image_points']=[[0,0],[.2,.2],[.5,.5],[1,1]]
    with pytest.raises(urllib.error.HTTPError) as error:request(root,'/api/calibration',body)
    assert error.value.code==400 and (directory/'calibration.json').read_bytes()==before


def test_ground_polygon_saves_without_coordinates_and_invalid_edits_preserve_it(review_server):
    root,directory=review_server
    points=[[.1,.1],[.9,.1],[.9,.9],[.5,.9],[.5,.5],[.1,.5]]
    with request(root,'/api/ground-area',{'points':points}) as response:value=json.load(response)
    assert value['points']==points and value['mode']=='image_plane'
    assert 'world_points_m' not in value and 'image_points' not in value
    assert value['qualification']=='ground_contact_anchor_inside_polygon'
    before=(directory/'ground_area.json').read_bytes()
    with pytest.raises(urllib.error.HTTPError) as error:request(root,'/api/ground-area',{'points':[[0,0],[1,1],[1,0],[0,1]]})
    assert error.value.code==400 and (directory/'ground_area.json').read_bytes()==before
    with request(root,'/api/ground-area') as response:assert json.load(response)['ground_area']['points']==points


def test_human_reviews_survive_clip_updates_and_stale_edits_are_rejected(review_server):
    root,directory=review_server
    value={'status':'invalid','tags':['banksman'],'notes':'Outside swept path','revision':0}
    with request(root,'/api/events/run_a/event_a/review',value) as response:assert json.load(response)['revision']==1
    atomic_json(directory/'runs/run_a/events/event_a/event.json',{'id':'event_a','run_id':'run_a','clip':{'state':'complete'}})
    with request(root,'/api/events') as response:events=json.load(response)
    assert events[0]['review']['tags']==['banksman']
    with pytest.raises(urllib.error.HTTPError) as error:request(root,'/api/events/run_a/event_a/review',value)
    assert error.value.code==409
    with pytest.raises(urllib.error.HTTPError) as error:request(root,'/api/events/run_a/event_a/review',{**value,'revision':1},headers={'Origin':'https://unrelated.example'})
    assert error.value.code==403


def test_video_range_requests_and_path_traversal(review_server):
    root,_=review_server
    with request(root,'/events/run_a/event_a/clip.mp4',headers={'Range':'bytes=2-6'}) as response:
        assert response.status==206 and response.read()==b'23456'
        assert response.headers['Content-Range']=='bytes 2-6/10'
    with pytest.raises(urllib.error.HTTPError) as error:request(root,'/events/run_a/../calibration.json')
    assert error.value.code==404


def test_camera_motion_guard_is_conservative():
    rng=np.random.default_rng(42)
    image=rng.integers(0,256,(360,640,3),dtype=np.uint8)
    guard=ViewGuard(image)
    assert guard.check(image)=='view_matched'
    shifted=cv2.warpAffine(image,np.float32([[1,0,50],[0,1,0]]),(640,360))
    assert guard.check(shifted)=='view_changed'
    assert guard.check(np.zeros_like(image))=='view_unverified'


def test_single_ingest_records_exact_pre_post_clip_without_blocking_analysis(tmp_path):
    source=tmp_path/'source.mp4'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10,(160,96))
    assert writer.isOpened()
    for index in range(75):writer.write(np.full((96,160,3),20+index*2,np.uint8))
    writer.release()
    config=copy.deepcopy(DEFAULTS)
    config.update(source=str(source),live=False,analysis_size=[160,96],pre_seconds=2,post_seconds=3,buffer_seconds=15)
    run=tmp_path/'run';run.mkdir()
    ingest=Ingest(config,run)
    clips=Clips(run,config,lambda a,b:[])
    directory=run/'event';directory.mkdir()
    last=0;triggered=False;seen=[]
    try:
        while True:
            frame=ingest.read(last)
            if frame is None:break
            assert frame.index>last
            last=frame.index;seen.append(frame.pts)
            if not triggered and frame.pts>=3:
                clips.submit(directory,{'video_pts_s':3.0,'clip':{'state':'waiting'}})
                triggered=True
    finally:
        ingest.close();clips.close()
    event=json.loads((directory/'event.json').read_text())
    assert event['clip']['state']=='complete'
    assert event['clip']['event_offset_s']==pytest.approx(2)
    probe=subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','json',str(directory/'clip.mp4')],capture_output=True,text=True,check=True)
    assert float(json.loads(probe.stdout)['format']['duration'])==pytest.approx(5,abs=.15)
    capture=cv2.VideoCapture(str(directory/'clip.mp4'));ok,image=capture.read();capture.release()
    assert ok and image.mean()==pytest.approx(40,abs=6)  # Source time 1s = 2s before trigger, not source time zero.
    assert max(seen)>=7 and len(seen)>20
