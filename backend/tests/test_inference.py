from types import SimpleNamespace

import numpy as np
import pytest

from app import inference, yolo


@pytest.mark.parametrize(('rules', 'expected'), [
    (['hardhat', 'safety_vest', 'intrusion', 'parking'],
     {'person', 'vehicle', 'hardhat', 'no-hardhat', 'safety vest', 'no-safety vest'}),
    (['parking'], {'vehicle'}),
])
def test_live_rules_use_one_yolo26m_pass_and_the_model_class_order(tmp_path, monkeypatch, rules, expected):
    names = ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person',
             'Safety Cone', 'Safety Vest', 'machinery', 'utility pole', 'vehicle']
    calls = []

    class FakeSession:
        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={'names': str(dict(enumerate(names))), 'end2end': 'False'})

        def get_inputs(self):
            return [SimpleNamespace(name='images', type='tensor(float)', shape=[1, 3, 960, 960])]

        def run(self, _, inputs):
            calls.append(inputs['images'].shape)
            output = np.zeros((1, 4 + len(names), len(names)), dtype=np.float32)
            output[0, :4, :] = [[480], [480], [480], [270]]
            for index in range(len(names)):
                output[0, 4 + index, index] = .9
            return [output]

    path = tmp_path / 'construction.onnx'
    path.touch()
    monkeypatch.setenv('PPE_MODEL', str(path))
    monkeypatch.setattr(yolo.ort, 'InferenceSession', lambda *args, **kwargs: FakeSession())
    monkeypatch.setattr(inference, 'PropertyDetector', lambda: pytest.fail('Loaded a second model for RTSP'))
    detector = inference.Detector(rules, live=True)
    detections = detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))

    assert calls == [(1, 3, 960, 960)]
    assert {item['label'] for item in detections} == expected
    for item in detections:
        assert item['box'] == pytest.approx([.25, .25, .75, .75])
        assert item['confidence'] == pytest.approx(.9)
        assert (item['track_id'] is not None) == (item['label'] in {'person', 'vehicle'})
