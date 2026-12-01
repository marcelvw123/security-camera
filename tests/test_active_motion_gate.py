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

    def test_full_frame_inference_runs_before_motion_qualification(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        model, gate = MagicMock(), MagicMock()
        gate.observe.return_value = [{'label': 'bus', 'qualified': False}]
        full = [{'label': 'bus', 'confidence': .8, 'box': [10, 10, 30, 30]}]
        regions = [(60, 60, 20, 20)]
        with patch('object_detection.predict_full_frame', return_value=full) as predict:
            detections, result = process_motion_frame(model, frame, regions, None, gate, 1)
        self.assertEqual(detections, [])
        self.assertTrue(result['full_frame_ran'])
        self.assertEqual(result['full_frame_detections'], full)
        predict.assert_called_once_with(model, frame)
        gate.observe.assert_called_once_with(full, regions, 1, 100, 100, None)

    def test_motion_in_smaller_region_can_qualify(self):
        from moving_object_gate import MovingObjectGate
        frame = np.zeros((100, 100, 3), np.uint8)
        gate = MovingObjectGate()
        model = MagicMock()
        regions = [(0, 0, 55, 60), (75, 75, 12, 12)]
        person = {'label': 'person', 'confidence': .9, 'box': [76, 75, 88, 90]}
        later = {**person, 'box': [80, 75, 92, 90]}
        with patch('object_detection.predict_full_frame', side_effect=[[person], [later]]):
            first, _ = process_motion_frame(model, frame, regions, None, gate, 1)
            second, result = process_motion_frame(model, frame, regions, None, gate, 2)
        self.assertEqual(first, [])
        self.assertEqual(second, [('person', later['box'], .9)])
        self.assertTrue(result['moving_gate'][0]['qualified'])

    def test_static_full_frame_label_cannot_start_clip_or_alert(self):
        detector=MagicMock();detector.take.return_value=(1,100,[('bus',[10,10,50,50],.8)],None,
            {'moving_gate':[{'label':'bus','qualified':False}]})
        with tempfile.TemporaryDirectory() as directory:
            factory=MagicMock();recorder=ObjectClipRecorder(detector,'camera',directory,factory,MagicMock(),MagicMock(),0)
            checks=recorder.observe(np.zeros((100,100,3),np.uint8),1,True,[(10,10,20,20)])
            factory.assert_not_called();self.assertEqual(checks[0][3],[])

    def test_moving_person_triggers_but_stationary_bus_is_only_context(self):
        frame=np.zeros((100,100,3),np.uint8);detector=MagicMock()
        detector.take.return_value=(1,100,[('person',[10,10,30,70],.9),('bus',[50,10,90,80],.8)],frame,
            {'moving_gate':[{'label':'person','box':[10,10,30,70],'qualified':True,'person_track_moved':True},{'label':'bus','qualified':False}],
             'full_frame_ran':True, 'captured_at':'2026-11-20T22:00:00+02:00'})
        with tempfile.TemporaryDirectory() as directory, patch('shutil.disk_usage',return_value=SimpleNamespace(free=1000)), patch('motion_preroll.AsyncPreRollWriter') as writer:
            writer.return_value.path=Path(directory)/'object.mp4';factory=MagicMock()
            recorder=ObjectClipRecorder(detector,'camera',directory,factory,MagicMock(),MagicMock(),0)
            checks=recorder.observe(frame,1,True,[(10,10,20,60)])
            factory.assert_called_once()
            self.assertEqual([e['label'] for e in checks[0][3]],['person'])
            recorder.stop()

    def test_no_object_inference_without_motion(self):
        detector=MagicMock();detector.take.return_value=None
        with tempfile.TemporaryDirectory() as directory:
            recorder=ObjectClipRecorder(detector,'camera',directory,MagicMock(),MagicMock(),MagicMock(),0)
            recorder.observe(np.zeros((100,100,3),np.uint8),1,False)
            detector.submit.assert_not_called()
