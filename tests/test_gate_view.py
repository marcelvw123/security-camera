import unittest
from unittest.mock import Mock

import numpy as np

from gate_view import GateView, restore_boxes
from object_detection import PriorityAreaGate, process_detector_sample


def prediction(box, label='person', confidence=.6):
    return dict(box=box, label=label, confidence=confidence)


class GateViewTests(unittest.TestCase):
    def test_mapping_and_duplicate_suppression(self):
        scene = prediction([440, 205, 460, 260])
        close = prediction([420, 620, 480, 785], confidence=.8)
        car = prediction([700, 150, 800, 300], 'car')
        restored = restore_boxes([scene, close, car, prediction([100, 530, 110, 600]),
                                  prediction([0, 620, 40, 770]),
                                  prediction([600, 650, 800, 850], 'car')])
        self.assertEqual(len(restored), 2)
        self.assertEqual(restored[0]['box'], [160, 300, 260, 600])
        np.testing.assert_allclose(restored[1]['box'], [500, 410, 520, 520], atol=.2)
        self.assertEqual(restored[1]['confidence'], .8)

    def test_other_resolutions_pass_through(self):
        model = Mock()
        frame = np.zeros((540, 960, 3), np.uint8)
        GateView(model).predict(frame)
        self.assertIs(model.predict.call_args.args[0], frame)

    def test_two_samples_required_and_exclusions_use_dvr_coordinates(self):
        frame = np.zeros((1080, 960, 3), np.uint8)
        model = Mock()
        model.predict.return_value = [prediction([440, 205, 460, 260]),
                                      prediction([420, 620, 480, 785])]
        gate = PriorityAreaGate()
        areas = [[.434, 495/1080, .137, 585/1080]]
        def sample(exclusions=()):
            return process_detector_sample(GateView(model), frame, 'motion', [(1, 1, 5, 5)],
                                           '2026-12-28T21:56:42+02:00', areas, exclusions)[1]
        first = sample()
        self.assertEqual(model.predict.call_count, 1)
        self.assertEqual(model.predict.call_args.args[0].shape, (960, 960, 3))
        self.assertFalse(frame.any())
        self.assertEqual(gate.update(areas, 4, first), [])
        self.assertEqual(gate.update(areas, 5, sample())[0]['person_count'], 1)
        self.assertEqual(sample([[.5, .4, .1, .1]])['instant_people_by_area'], [[]])
