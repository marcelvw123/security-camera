from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from object_detection import ObjectClipRecorder, SharedObjectDetector, process_detector_sample
from vehicle_memory import VehicleMemory


def vehicle(x=50, label='car'):
    return dict(label=label, box=[x, 40, x+100, 120], confidence=.9)


class SceneTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / 'vehicles.db'
        self.memory = VehicleMemory(self.db, 'front')

    def scan(self, t, *objects, view='front'):
        return self.memory.observe(objects, 640, 360, t, view)

    def test_baseline_and_restart(self):
        self.assertEqual(self.scan(1, vehicle()), {})
        self.assertEqual(self.scan(301, vehicle(53, 'truck')), {})
        self.memory = VehicleMemory(self.db, 'front')
        self.assertTrue(self.memory.positions[0]['stationary'])
        self.assertEqual(self.scan(302, vehicle()), {})
        self.assertEqual(self.scan(303, vehicle(), vehicle(300)), {1: 'arrived'})
        self.assertEqual(self.scan(304, vehicle(300), vehicle()), {})
        self.assertFalse(VehicleMemory(self.db, 'other').positions)

    def test_departure_and_return_same_space(self):
        self.scan(10, vehicle())
        self.scan(11)
        self.scan(12)
        self.scan(13)
        self.assertEqual(len(self.memory.positions), 1)
        self.assertEqual(self.scan(14, vehicle()), {})
        for t in (17, 23, 31):
            self.scan(t)
        self.memory = VehicleMemory(self.db, 'front')
        self.assertEqual(self.memory.positions, [])
        self.assertEqual(self.memory.history[-1]['kind'], 'departed')
        self.assertEqual(self.scan(32, vehicle()), {0: 'arrived'})

    def test_occlusion_and_detector_failure_are_not_departures(self):
        self.scan(1, vehicle())
        for t in (10, 20, 30):
            self.scan(t, vehicle(50, 'person'))
            self.scan(t+1, dict(label='car', box=[20, 60, 10, 20]))
        self.assertEqual(self.scan(32, vehicle()), {})
        self.assertEqual(self.memory.history, [])

    def test_vanwyks_alternating_full_and_partial_bus(self):
        full = dict(label='bus', box=[440, 139, 951, 327])
        part = dict(label='bus', box=[443, 195, 637, 329])
        for first, second in [(full, part), (part, full)]:
            memory = VehicleMemory(self.db, str(first['box']))
            for t in range(0, 361, 10):
                item = first if t % 20 == 0 else second
                self.assertEqual(memory.observe([item], 1280, 720, t, 'front'), {})
            self.assertTrue(memory.positions[0]['stationary'])
            self.assertEqual(memory.history, [])
            moved = dict(label='bus', box=[510, 195, 704, 329])
            self.assertEqual(memory.observe([moved], 1280, 720, 362, 'front'), {0: 'moved'})

    def test_zoom_duplicate_does_not_create_an_arrival(self):
        full = dict(label='bus', box=[436, 136, 952, 337])
        part = dict(label='bus', box=[442, 196, 630, 331])
        other = dict(label='bus', box=[970, 196, 1170, 331])
        for t, items in enumerate(([part, full], [part], [full, part]), start=1):
            self.assertEqual(self.memory.observe(items, 1280, 720, t, 'front'), {})
            self.assertEqual(len(self.memory.positions), 1)
        self.assertEqual(self.memory.observe([part, full, other], 1280, 720, 4, 'front'), {2: 'arrived'})

    def test_parked_vehicle_survives_misses_then_leaves_and_returns(self):
        frame = np.zeros((360, 640, 3), np.uint8)
        frame[45:115, 55:145] = 175
        frame[55:85, 70:130] = 50
        def observe(t, items, pixels):
            return self.memory.observe(items, 640, 360, t, 'front', frame=pixels)
        self.assertEqual(observe(1, [vehicle(label='bus')], frame), {})
        observe(301, [vehicle()], frame)
        self.memory = VehicleMemory(self.db, 'front')
        for t in range(361, 1502, 60):
            observe(t, [], frame + 20)
        self.assertEqual(observe(1502, [vehicle(label='truck')], frame), {})
        self.assertTrue(self.memory.positions[0]['stationary'])
        self.assertEqual(self.memory.history, [])
        empty = 220 - frame
        for t in (1510, 1516, 1522):
            observe(t, [], empty)
        self.assertEqual(self.memory.history[-1]['kind'], 'departed')
        self.assertEqual(observe(1523, [vehicle()], frame), {0: 'arrived'})

    def test_vanwyks_mixed_labels_and_short_crop(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[250:320, 450:580] = 160
        bus = dict(label='bus', box=[437, 141, 947, 334])
        car = dict(label='car', box=[443, 196, 601, 330])
        short = dict(label='car', box=[436, 260, 605, 330])
        def observe(t, *items):
            return self.memory.observe(items, 1280, 720, t, 'front', frame=frame)
        observe(1, car)
        self.assertEqual(observe(2, short), {})
        self.assertEqual(observe(3, car, bus), {})
        self.assertEqual(observe(4, bus, car), {})
        self.assertEqual(len(self.memory.positions), 1)
        self.assertEqual(observe(5, dict(car, box=[510, 196, 668, 330])), {0: 'moved'})

    def test_motorcycle_beside_bus_is_independent(self):
        bus = dict(label='bus', box=[437, 141, 947, 334])
        bike = dict(label='motorcycle', box=[443, 196, 601, 330])
        self.memory.observe([bus], 1280, 720, 1, 'front')
        self.assertEqual(self.memory.observe([bus, bike], 1280, 720, 2, 'front'), {1: 'arrived'})

    def test_rolling_vehicle_releases_old_position(self):
        self.scan(1, vehicle(), vehicle(400))
        for t in range(2, 5):
            self.assertEqual(self.scan(t, vehicle(400), vehicle(50+3*t)), {})
        self.assertEqual(self.scan(5, vehicle(400), vehicle(70)), {1: 'moved'})
        self.assertEqual(self.memory.positions[0]['box'][0], 70/640)
        self.assertEqual(self.scan(6, vehicle(70), vehicle(400)), {})
        self.assertEqual(self.scan(7, vehicle(50), vehicle(400)), {0: 'moved'})

    def test_stale_results_and_changed_view(self):
        self.scan(10, vehicle())
        self.assertEqual(self.scan(9, vehicle(120)), {})
        self.assertEqual(self.scan(11, vehicle(200), view='changed'), {})
        self.assertEqual(self.scan(1000, vehicle(400), view='changed'), {})
        self.assertEqual(len(self.memory.positions), 1)

    def test_normalized_boxes_across_streams(self):
        self.scan(1, vehicle())
        item = vehicle()
        item['box'] = [v*2 for v in item['box']]
        self.assertEqual(self.memory.observe([item], 1280, 720, 2, 'front'), {})

    def test_survey_does_not_block_motion(self):
        with patch('object_detection.threading.Thread'):
            detector = SharedObjectDetector('unused')
        frame = np.zeros((100, 200, 3), np.uint8)
        self.assertTrue(detector.submit_survey('a', frame, 1, 'test', (), None))
        self.assertTrue(detector.submit('a', frame, 1.1, [(0,0,90,90)]))
        self.assertEqual(detector.pending['a'][5], 'motion')
        self.assertFalse(detector.submit_survey('b', frame, 2, 'test', (), None))

    @patch('motion_preroll.AsyncPreRollWriter')
    def test_live_surveys_and_person_alerts(self, writer):
        detector, factory = MagicMock(), MagicMock()
        frame = np.zeros((360, 640, 3), np.uint8)
        writer.return_value.path = self.db.parent / 'clip.mp4'
        recorder = ObjectClipRecorder(detector, 'cam', self.db.parent, factory, MagicMock(),
                                      MagicMock(), 0, send_alerts=False, vehicle_database=self.db)
        recorder.save_evidence = MagicMock(return_value='sample.jpg')
        areas = [[0,0,1,1]]
        def run(t, mode, items):
            stamp = datetime.fromtimestamp(1800000000+t, timezone.utc).isoformat()
            with patch('object_detection.predict_full_frame', return_value=items):
                detections, details = process_detector_sample(None, frame, mode,
                    [(0,0,60,60)], stamp, areas)
            detector.take.return_value = t, 640, detections, frame, details
            return recorder.observe(frame, t, True, instant_areas=areas)
        person = vehicle(55, 'person')
        self.assertEqual(run(1, 'survey', [vehicle(), person]), [])
        self.assertEqual(run(62, 'motion', [vehicle()])[0][1], [])
        factory.assert_not_called()
        recorder.save_evidence.assert_not_called()
        self.assertEqual(run(63, 'motion', [vehicle(), vehicle(250)])[0][1], ['car'])
        factory.assert_called_once()
        self.assertEqual(run(64, 'motion', [vehicle(), person])[0][3], [])
        self.assertEqual(run(65, 'survey', [vehicle(), person]), [])
        self.assertEqual(run(66, 'motion', [vehicle(), person])[0][3][0]['label'], 'person')
