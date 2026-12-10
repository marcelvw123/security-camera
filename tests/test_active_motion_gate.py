import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import numpy as np
from object_detection import ObjectClipRecorder, process_motion_frame


class ActiveMotionGateTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict('os.environ', {'WHATSAPP_OBJECT_ALERTS_ENABLED': 'false'})
        env.start()
        self.addCleanup(env.stop)

    def test_first_scan_accepts_object_outside_motion_region(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        model, gate = MagicMock(), MagicMock()
        gate.observe.return_value = [{'label': 'bus', 'qualified': False}]
        full = [{'label': 'bus', 'confidence': .8, 'box': [10, 10, 30, 30]}]
        regions = [(60, 60, 20, 20)]
        with patch('object_detection.predict_full_frame', return_value=full) as predict:
            detections, result = process_motion_frame(model, frame, regions)
        self.assertEqual(detections, [('bus', full[0]['box'], .8)])
        self.assertTrue(result['full_frame_ran'])
        self.assertEqual(result['full_frame_detections'], full)
        predict.assert_called_once_with(model, frame)
        self.assertNotIn('moving_gate', result)

    def test_priority_areas_share_one_scan_in_live_and_replay(self):
        from object_detection import process_detector_sample
        frame = np.zeros((100, 100, 3), np.uint8)
        person = {'label': 'person', 'box': [10, 10, 20, 30], 'confidence': .8}
        car = {**person, 'label': 'car', 'box': [70, 70, 90, 90]}
        areas = [[0, 0, .5, .5], [.1, .1, .2, .3], [0, 0, .5, .25]]
        for mode, regions in [('scene', []), ('motion', [(10, 10, 20, 20)])]:
            with self.subTest(mode=mode, regions=regions):
                with patch('object_detection.predict_full_frame', return_value=[person, car]) as scan:
                    detections, details = process_detector_sample(
                        MagicMock(), frame, mode, regions,
                        '2026-11-20T14:00:00+02:00', areas)
                scan.assert_called_once()
                self.assertEqual(details['instant_people_by_area'], [[person], [person], []])
                self.assertEqual(sum(label == 'person' for label, _, _ in detections), 1)

    def test_priority_polygon_uses_foot_position_in_concave_shape(self):
        from object_detection import PriorityAreaGate, process_detector_sample

        frame = np.zeros((100, 100, 3), np.uint8)
        areas = [[.1, .1, .8, .1, .8, .8, .5, .4, .1, .8]]
        inside = {'label': 'person', 'box': [14, 40, 26, 60], 'confidence': .9}
        in_notch = {'label': 'person', 'box': [45, 20, 55, 60], 'confidence': .9}
        gate = PriorityAreaGate()
        with patch('object_detection.predict_full_frame', return_value=[inside, in_notch]):
            for timestamp in (1, 2):
                _, details = process_detector_sample(
                    MagicMock(), frame, 'motion', [(10, 10, 80, 80)], '2026-11-20T12:00:00+02:00', areas)
                self.assertEqual(details['instant_people_by_area'], [[inside]])
                events = gate.update(areas, timestamp, details)
        self.assertEqual(events[0]['triggered_priority_areas'], areas)
        self.assertEqual(events[0]['person_count'], 1)

    def test_full_scene_priority_starts_at_23_and_ends_at_05(self):
        from object_detection import PriorityAreaGate, process_detector_sample

        frame = np.zeros((100, 100, 3), np.uint8)
        person = {'label': 'person', 'box': [75, 55, 95, 100], 'confidence': .9}
        for areas in ([], [[0, 0, .5, .5]]):
            with self.subTest(areas=areas), patch('object_detection.predict_full_frame', return_value=[person]):
                gate = PriorityAreaGate()
                for timestamp, captured_at, alert in (
                    (1, '2026-11-20T20:59:59+00:00', False),
                    (2, '2026-11-20T21:00:00+00:00', False),
                    (3, '2026-11-20T21:00:01+00:00', True),
                    (4, '2026-11-20T21:00:02+00:00', False),
                    (5, '2026-11-21T03:00:00+00:00', False),
                    (6, '2026-11-21T03:00:01+00:00', False),
                ):
                    _, details = process_detector_sample(
                        MagicMock(), frame, 'motion', [(75, 55, 20, 45)], captured_at, areas)
                    events = gate.update(areas, timestamp, details)
                    self.assertEqual(bool(events), alert)
                    if alert:
                        self.assertEqual(events[0]['triggered_priority_areas'], [[0, 0, 1, 1]])
                        self.assertIn('overnight', events[0]['reason'])

    def test_static_full_frame_label_cannot_start_clip_or_alert(self):
        detector=MagicMock();detector.take.return_value=(1,100,[('bus',[10,10,50,50],.8)],None,
            {'moving_gate':[{'label':'bus','qualified':False}]})
        with tempfile.TemporaryDirectory() as directory:
            factory=MagicMock();recorder=ObjectClipRecorder(detector,'camera',directory,factory,MagicMock(),MagicMock(),0)
            checks=recorder.observe(np.zeros((100,100,3),np.uint8),1,True,[(10,10,20,20)])
            factory.assert_not_called();self.assertEqual(checks[0][3],[])

    def test_person_and_bus_can_start_recording_without_restricted_area(self):
        frame=np.zeros((100,100,3),np.uint8);detector=MagicMock()
        detector.take.return_value=(1,100,[('person',[10,10,30,70],.9),('bus',[50,10,90,80],.8)],frame,
            {'moving_gate':[{'label':'person','box':[10,10,30,70],'qualified':True,'person_track_moved':True},{'label':'bus','qualified':False}],
             'full_frame_ran':True, 'captured_at':'2026-11-20T22:00:00+02:00'})
        with tempfile.TemporaryDirectory() as directory, patch('shutil.disk_usage',return_value=SimpleNamespace(free=1000)), patch('motion_preroll.AsyncPreRollWriter') as writer:
            writer.return_value.path=Path(directory)/'object.mp4';factory=MagicMock()
            recorder=ObjectClipRecorder(detector,'camera',directory,factory,MagicMock(),MagicMock(),0)
            checks=recorder.observe(frame,1,True,[(10,10,20,60)])
            factory.assert_called_once()
            self.assertEqual(checks[0][3], [])
            recorder.stop()

    def test_no_object_inference_without_motion(self):
        detector=MagicMock();detector.take.return_value=None
        with tempfile.TemporaryDirectory() as directory:
            recorder=ObjectClipRecorder(detector,'camera',directory,MagicMock(),MagicMock(),MagicMock(),0)
            recorder.observe(np.zeros((100,100,3),np.uint8),1,False, instant_areas=[[0,0,1,1]])
            detector.submit.assert_not_called()
