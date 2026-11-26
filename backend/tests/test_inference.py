from types import SimpleNamespace

import numpy as np

from app.inference import LABELS, PPEDetector


def test_ppe_detector_keeps_worker_and_missing_ppe_classes():
    class FakeModel:
        def get_inputs(self):
            return [SimpleNamespace(name='images')]

        def run(self, _, inputs):
            output = np.zeros((1, 4 + len(LABELS), 4), dtype=np.float32)
            output[0, :4, :] = [[320], [320], [100], [200]]
            for index, label in enumerate(('person', 'no-hardhat', 'safety vest', 'no-safety vest')):
                output[0, 4 + LABELS.index(label), index] = .9
            return [output]

    detector = PPEDetector.__new__(PPEDetector)
    detector.model = FakeModel()
    detections = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))

    assert {item['label'] for item in detections} == {
        'person', 'no-hardhat', 'safety vest', 'no-safety vest'
    }
