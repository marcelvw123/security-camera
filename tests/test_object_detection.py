import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from object_detection import ObjectGate, ObjectClipRecorder, VehicleDetectionGate


def detection(label, x, y=10, w=80, h=80):
    return (label, [x, y, x+w, y+h], .9)


class ObjectGateTests(unittest.TestCase):
    def test_vehicle_detection_starts_immediately_and_rearms_after_quiet(self):
        gate = VehicleDetectionGate()
        self.assertTrue(gate.update(1, ['car']))
        self.assertFalse(gate.update(2, ['car']))
        self.assertFalse(gate.update(3, []))
        self.assertFalse(gate.update(10, []))
        self.assertTrue(gate.update(11, ['car']))
        self.assertFalse(gate.update(9, []))

    def test_late_positive_still_triggers_after_newer_empty_sample(self):
        gate = VehicleDetectionGate()
        self.assertFalse(gate.update(5, []))
        self.assertTrue(gate.update(4, ['car']))

    def test_person_needs_two_observations_and_does_not_retrigger_until_quiet(self):
        gate = ObjectGate(quiet_seconds=8)
        self.assertEqual(gate.update([detection('person', 100)], 1, 1000), [])
        self.assertEqual(gate.update([detection('person', 105)], 2, 1000), ['person'])
        self.assertEqual(gate.update([detection('person', 110)], 3, 1000), [])
        gate.update([], 12, 1000)
        gate.update([detection('person', 100)], 13, 1000)
        self.assertEqual(gate.update([detection('person', 102)], 14, 1000), ['person'])

class ObjectClipTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict('os.environ', {'WHATSAPP_OBJECT_ALERTS_ENABLED': 'false'})
        env.start()
        self.addCleanup(env.stop)

    def test_priority_area_confirms_each_area_and_rearms(self):
        detector = MagicMock()
        frame = np.zeros((100, 100, 3), np.uint8)
        areas = [[.1, .1, .3, .3], [.6, .6, .3, .3]]
        person = {'label':'person','box':[15,15,25,35],'confidence':.9}
        with tempfile.TemporaryDirectory() as directory:
            recorder = ObjectClipRecorder(detector, 'camera', directory, MagicMock(), MagicMock(),
                                          MagicMock(), min_free_bytes=0, send_alerts=False)
            with patch('motion_preroll.AsyncPreRollWriter') as writer:
                writer.return_value.path = Path(directory) / 'clip.mp4'
                cases = [(1, [[person], []], []),
                         (2, [[person], [person]], [areas[0]]),
                         (3, [[person], [person]], [areas[1]]),
                         (5, [[], [person]], []),
                         (6, [[person], [person]], []),
                         (7, [[person], [person]], [areas[0]])]
                for t, people, expected in cases:
                    detector.take.return_value = (t, 100, [], frame, {
                        'instant_areas': areas, 'instant_people_by_area': people,
                        'captured_at': '2026-11-25T12:00:00+02:00'})
                    checks = recorder.observe(frame, t, True, [(70,70,10,10)], instant_areas=areas)
                    self.assertEqual([event['scenario'] for event in checks[0][3]],
                                     ['instant_human'] if expected else [])
                    if expected:
                        self.assertEqual(checks[0][3][0]['triggered_priority_areas'], expected)
            self.assertEqual(detector.submit.call_args.kwargs['instant_areas'], areas)


    def test_idle_baseline_does_not_write_detection_images_or_start_clips(self):
        detector = MagicMock()
        frame = np.zeros((100,100,3), np.uint8)
        detector.take.return_value = (1,100,[detection('car',10,w=30,h=30)],frame)
        with tempfile.TemporaryDirectory() as directory:
            recorder=ObjectClipRecorder(detector,'camera',directory,MagicMock(),MagicMock(),MagicMock(),min_free_bytes=0)
            with patch.object(recorder,'save_evidence') as save:
                recorder.observe(frame,1,False)
            save.assert_not_called()
            self.assertIsNone(recorder.writer)

    def test_car_result_after_15_seconds_starts_clip_with_original_detection_image(self):
        import cv2
        from motion_clip_metadata import load_metadata

        detector = MagicMock()
        captured = np.zeros((100, 100, 3), np.uint8)
        current = np.full_like(captured, 255)
        detector.take.return_value = (1, 100, [detection('car', 20, y=30, w=40, h=40)],
                                      captured, {'full_frame_ran': True})
        with tempfile.TemporaryDirectory() as directory, patch('motion_preroll.AsyncPreRollWriter') as writer:
            writer.return_value.path = Path(directory) / 'clip.mp4'
            recorder = ObjectClipRecorder(detector, 'camera', directory, MagicMock(),
                                          MagicMock(), MagicMock(), min_free_bytes=0)
            checks = recorder.observe(current, 16, motion_active=False)
            self.assertEqual(len(checks), 1)
            self.assertEqual(checks[0][0], 1)
            writer.assert_called_once()
            metadata = load_metadata(writer.return_value.path)
            self.assertEqual(metadata['objects'], ['car'])
            self.assertNotIn('evidence_unavailable', metadata)
            self.assertEqual(metadata['evidence'], [checks[0][2]])
            saved = cv2.imread(str(Path(directory) / 'detection_frames' / checks[0][2]))
            self.assertLess(int(saved[95, 95, 0]), 10)  # Original sample, not the live frame.
            self.assertGreater(int(saved[30, 20, 1]), 100)  # Annotated box.

    def test_future_result_is_ignored(self):
        detector = MagicMock()
        frame = np.zeros((100, 100, 3), np.uint8)
        detector.take.return_value = (12, 100, [detection('car', 10)], frame, {'full_frame_ran': True})
        with tempfile.TemporaryDirectory() as directory:
            recorder = ObjectClipRecorder(detector, 'camera', directory, MagicMock(), MagicMock(),
                                          MagicMock(), min_free_bytes=0)
            self.assertEqual(recorder.observe(frame, 10, motion_active=False), [])
            self.assertIsNone(recorder.writer)

    def test_evidence_is_saved_as_an_annotated_source_frame(self):
        import cv2
        detector = MagicMock()
        with tempfile.TemporaryDirectory() as directory:
            recorder = ObjectClipRecorder(detector, 'camera:1', directory, MagicMock(), MagicMock(), MagicMock(), min_free_bytes=0)
            frame = np.zeros((100, 120, 3), np.uint8)
            name = recorder.save_evidence(frame, [{'label': 'car', 'box': [20, 25, 60, 70], 'confidence': .8}])
            saved = cv2.imread(str(Path(directory) / 'detection_frames' / name))
            self.assertEqual(saved.shape, frame.shape)
            self.assertGreater(int(saved[25, 20, 1]), 100)

    def test_joggers_outside_priority_area_record_without_alert(self):
        from datetime import datetime, timezone
        from motion_clip_metadata import load_metadata

        detector = MagicMock()
        captured = np.zeros((100, 100, 3), np.uint8)
        current = np.full_like(captured, 255)
        areas = [[.6, .6, .3, .3]]
        people = [detection('person', x, w=15, h=40) for x in (10, 35)]
        details = {
            'instant_areas': areas,
            'instant_people_by_area': [[]],
            'full_frame_ran': True,
            'captured_at': datetime(2026, 11, 23, 12, 33, tzinfo=timezone.utc),
        }

        with tempfile.TemporaryDirectory() as directory:
            recorder = ObjectClipRecorder(detector, 'camera', directory, MagicMock(), MagicMock(), MagicMock(), min_free_bytes=0)
            with patch('motion_preroll.AsyncPreRollWriter') as writer:
                writer.return_value.path = Path(directory) / 'clip.mp4'
                writer.return_value.path = Path(directory) / 'clip.mp4'
                for timestamp in (1, 2):
                    detector.take.return_value = (timestamp, 100, people, captured, details)
                    checks = recorder.observe(current, timestamp, True, [(10, 10, 50, 50)], instant_areas=areas)
                    self.assertEqual(checks[0][3], [])
            metadata = load_metadata(recorder.writer.path)
            self.assertFalse(metadata.get('alert_events'))
            self.assertTrue(metadata['evidence'])


if __name__ == '__main__':
    unittest.main()

class DetectorHealthTests(unittest.TestCase):
    def test_reports_dead_or_stalled_worker(self):
        import threading
        from unittest.mock import MagicMock, patch
        from object_detection import SharedObjectDetector
        detector = SharedObjectDetector.__new__(SharedObjectDetector)
        detector.condition = threading.Condition()
        detector.thread = MagicMock()
        detector.thread.is_alive.return_value = True
        detector.processing_started = 10
        detector.status = 'ready'
        with patch('object_detection.time.monotonic', return_value=71):
            self.assertEqual(detector.health(), 'stalled')
        detector.thread.is_alive.return_value = False
        self.assertEqual(detector.health(), 'error')
