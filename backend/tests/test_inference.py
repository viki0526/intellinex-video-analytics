from types import SimpleNamespace
import json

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


def test_ppe_only_finetune_keeps_live_vehicle_rules_working(monkeypatch):
    person = {'label': 'person', 'box': [.1, .1, .3, .8], 'confidence': .9, 'track_id': None}
    vehicle = {'label': 'vehicle', 'box': [.4, .2, .8, .8], 'confidence': .9, 'track_id': None}
    monkeypatch.setattr(inference, 'PPEDetector', lambda labels: SimpleNamespace(
        labels={name: name for name in labels if name != 'vehicle'}, detect=lambda frame: [person.copy()]))
    monkeypatch.setattr(inference, 'PropertyDetector', lambda: SimpleNamespace(detect=lambda frame: [vehicle.copy()]))
    detector = inference.Detector(['hardhat', 'parking'], live=True)
    results = detector.detect(np.zeros((20, 20, 3), np.uint8))
    assert detector.property_labels == {'vehicle'}
    assert {d['label'] for d in results} == {'vehicle', 'person'}
    assert all(d['track_id'] is not None for d in results)


def test_rule_calibration_is_bound_to_the_selected_model(tmp_path, monkeypatch):
    path = tmp_path / 'candidate.onnx'
    path.touch()
    metadata = {'sha256': 'verified-model-hash', 'rule_thresholds': {'person': .3, 'no-helmet': .4}}
    path.with_suffix('.json').write_text(json.dumps(metadata))
    monkeypatch.setenv('PPE_MODEL', str(path))
    monkeypatch.setattr(inference, 'YoloDetector', lambda _: SimpleNamespace(
        labels=list(inference.PPE_LABELS), sha256='verified-model-hash'))
    detector = inference.Detector(['hardhat'], live=True)
    assert detector.ppe_thresholds['person'] == .3
    assert detector.ppe_thresholds['no-helmet'] == .4
    assert detector.ppe_thresholds['no-vest'] == .65
    metadata['sha256'] = 'different-model'
    path.with_suffix('.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='checksum'):
        inference.Detector(['hardhat'], live=True)
