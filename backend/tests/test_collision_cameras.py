import copy
import json
import threading
import sys
import time
import psutil
import urllib.request

import cv2
import numpy as np
import pytest

from collision.config import DEFAULTS
from collision.server import create_server
from collision.storage import atomic_json


def test_dashboard_reaps_exited_collectors_without_another_start_request(tmp_path,monkeypatch):
    from collision import manager as module
    real_popen=module.subprocess.Popen
    children=[]
    def short_lived_child(command,**kwargs):
        process=real_popen([sys.executable,'-c','pass'],**kwargs)
        children.append(process)
        return process
    monkeypatch.setattr(module.subprocess,'Popen',short_lived_child)
    manager=module.PilotManager.__new__(module.PilotManager)
    manager.config_for=lambda identity:{'output_dir':str(tmp_path),'config_path':str(tmp_path/'config.json')}
    try:
        result=manager.start(12)
        deadline=time.monotonic()+3
        while psutil.pid_exists(result['pid']) and time.monotonic()<deadline:time.sleep(.02)
        assert not psutil.pid_exists(result['pid'])
    finally:
        for process in children:
            if process.poll() is None:process.terminate()
            process.wait(3)


def test_camera_selection_isolates_polygons_events_and_controls(tmp_path):
    configs={}
    for camera in (12,13):
        output=tmp_path/str(camera);output.mkdir()
        cv2.imwrite(str(output/'reference.jpg'),np.full((180,320,3),80,np.uint8))
        atomic_json(output/'reference.json',{'source_binding':str(camera),'reference_size':[320,180],'camera_id':camera})
        config=copy.deepcopy(DEFAULTS)
        config.update(camera_id=camera,output_dir=str(output),ground_area=str(output/'ground_area.json'),
                      calibration=str(output/'calibration.json'),source_ref=f'app_camera:{camera}',source='private')
        configs[camera]=config
    class Manager:
        calls=[]
        def config_for(self,identity):return configs[int(identity)]
        def cameras(self):return [{'id':i,'name':f'Camera {i}'} for i in configs]
        def start(self,identity):self.calls.append(('start',identity));return {'state':'starting'}
        def stop(self,identity):self.calls.append(('stop',identity));return {'state':'stopping'}
    manager=Manager()
    server=create_server(configs[12],0,manager=manager)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    root=f'http://127.0.0.1:{server.server_port}'
    def request(path,body=None):
        req=urllib.request.Request(root+path,data=json.dumps(body).encode() if body is not None else None,
                                  headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=3) as response:return json.load(response)
    try:
        assert len(request('/api/cameras'))==2
        assert request('/api/status?camera_id=13')['config']['camera_id']==13
        points=[[.1,.1],[.9,.1],[.9,.9],[.1,.9]]
        value=request('/api/ground-area?camera_id=13',{'points':points})
        assert value['camera_id']==13 and value['source_binding']=='13'
        assert not (tmp_path/'12/ground_area.json').exists()
        assert (tmp_path/'13/ground_area.json').exists()
        assert request('/api/ground-area?camera_id=12')['ground_area'] is None
        request('/api/cameras/13/start',{});request('/api/cameras/13/stop',{})
        assert manager.calls==[('start',13),('stop',13)]
        configs[13]['app_managed'] = True
        assert request('/api/status?camera_id=13')['controls_available'] is False
        managed = request('/api/ground-area?camera_id=13')
        assert managed['managed_in_app'] and managed['ground_area'] is None
        for path, body in [('/api/cameras/13/start',{}),('/api/cameras/13/stop',{}),
                           ('/api/ground-area?camera_id=13',{'points':points})]:
            with pytest.raises(urllib.error.HTTPError) as error:
                request(path, body)
            assert error.value.code == 409
        assert manager.calls==[('start',13),('stop',13)]
    finally:
        server.shutdown();server.server_close();thread.join()
