import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
from cloud_upload import alert_frame_path
from notification_scenarios import count_people, local_capture_time, is_overnight
from object_detection import ObjectClipRecorder


def person(box):
    return {'label':'person','box':box,'confidence':.8}


class NotificationScenarioTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict('os.environ', {'WHATSAPP_OBJECT_ALERTS_ENABLED': 'false'})
        env.start()
        self.addCleanup(env.stop)

    def test_duplicate_crop_does_not_count_as_second_person(self):
        detections=[person([0,0,20,40]),person([1,2,18,38])]
        self.assertEqual(count_people(detections),1)

    def test_partial_scene_records_without_restricted_area_alert(self):
        frame=np.zeros((100,100,3),np.uint8);detector=MagicMock()
        detector.take.return_value=(1,100,[('person',[5,5,20,50],.9),('person',[25,5,40,50],.8)],frame,
          {'moving_gate':[{'label':'person','qualified':True}], 'full_frame_ran':True,
           'captured_at':'2026-11-20T12:00:00+02:00', 'full_frame_detections':[person([5,5,20,50])]})
        with tempfile.TemporaryDirectory() as folder, patch('shutil.disk_usage',return_value=SimpleNamespace(free=1000)), patch('motion_preroll.AsyncPreRollWriter') as writer:
            writer.return_value.path=Path(folder)/'object.mp4'
            recorder=ObjectClipRecorder(detector,'camera',folder,MagicMock(),MagicMock(),MagicMock(),0)
            checks=recorder.observe(frame,1,True,[(5,5,15,45)])
            self.assertEqual(checks[0][3],[])
            recorder.stop()

    def test_group_without_restricted_area_does_not_alert(self):
        frame=np.zeros((100,100,3),np.uint8);detector=MagicMock()
        people=[person([5,5,20,50]),person([25,5,40,50])]
        detector.take.return_value=(1,100,[('person',p['box'],p['confidence']) for p in people],frame,
          {'moving_gate':[{'label':'person','qualified':True}], 'full_frame_ran':True,
           'captured_at':'2026-11-20T12:00:00+02:00', 'full_frame_detections':people})
        with tempfile.TemporaryDirectory() as folder, patch('shutil.disk_usage',return_value=SimpleNamespace(free=1000)), patch('motion_preroll.AsyncPreRollWriter') as writer:
            writer.return_value.path=Path(folder)/'object.mp4'
            recorder=ObjectClipRecorder(detector,'camera',folder,MagicMock(),MagicMock(),MagicMock(),0)
            checks=recorder.observe(frame,1,True,[(5,5,15,45)])
            self.assertEqual(checks[0][3], [])
            recorder.stop()

    def test_missing_or_naive_time_is_not_overnight(self):
        for captured in (None, datetime(2026, 11, 20, 23)):
            self.assertFalse(is_overnight(local_capture_time(captured)))

    def test_vehicle_motion_and_people_outside_restricted_area_do_not_alert(self):
        frame=np.zeros((100,100,3),np.uint8);detector=MagicMock()
        detector.take.return_value=(1,100,[('person',[5,5,20,50],.9),('person',[25,5,40,50],.8),('car',[45,10,90,50],.9)],frame,
          {'moving_gate':[{'label':'car','qualified':True}], 'full_frame_ran':True, 'captured_at':'2026-11-20T12:00:00+02:00',
           'full_frame_detections':[person([5,5,20,50]),person([25,5,40,50])]})
        with tempfile.TemporaryDirectory() as folder, patch('shutil.disk_usage',return_value=SimpleNamespace(free=1000)), patch('motion_preroll.AsyncPreRollWriter') as writer:
            writer.return_value.path=Path(folder)/'object.mp4'
            recorder=ObjectClipRecorder(detector,'camera',folder,MagicMock(),MagicMock(),MagicMock(),0)
            checks=recorder.observe(frame,1,True,[(45,10,30,40)])
            self.assertEqual(checks[0][3], [])
            recorder.stop()

    def test_single_person_day_still_records_without_alert(self):
        frame=np.zeros((100,100,3),np.uint8);detector=MagicMock()
        detector.take.return_value=(1,100,[('person',[5,5,20,50],.9)],frame,
          {'moving_gate':[{'label':'person','qualified':True}], 'full_frame_ran':True, 'captured_at':'2026-11-20T12:00:00+02:00'})
        with tempfile.TemporaryDirectory() as folder, patch('shutil.disk_usage',return_value=SimpleNamespace(free=1000)), patch('motion_preroll.AsyncPreRollWriter') as writer:
            writer.return_value.path=Path(folder)/'object.mp4';factory=MagicMock()
            recorder=ObjectClipRecorder(detector,'camera',folder,factory,MagicMock(),MagicMock(),0)
            checks=recorder.observe(frame,1,True,[(5,5,15,45)])
            factory.assert_called_once();self.assertEqual(checks[0][3],[])
            recorder.stop()

    def test_priority_area_alert_is_independent_of_recording_cooldown(self):
        frame=np.zeros((100,100,3),np.uint8);detector=MagicMock()
        areas = [[0, 0, .25, .75]]
        crop = {'full_frame_ran': True, 'captured_at': '2026-11-20T12:00:00+02:00',
                'instant_areas': areas, 'instant_people_by_area': [[person([5,5,20,50])]]}
        second_crop = {**crop, 'full_frame_detections': [person([5,5,20,50]), person([25,5,40,50])]}
        detector.take.side_effect=[(1,100,[('person',[5,5,20,50],.9)],frame,crop),
                                   (2,100,[('person',[5,5,20,50],.9),('person',[25,5,40,50],.8)],frame,second_crop)]
        with tempfile.TemporaryDirectory() as folder, patch('shutil.disk_usage',return_value=SimpleNamespace(free=1000)), patch('motion_preroll.AsyncPreRollWriter') as writer:
            writer.return_value.path=Path(folder)/'object.mp4'
            recorder=ObjectClipRecorder(detector,'camera',folder,MagicMock(),MagicMock(),MagicMock(),0)
            first=recorder.observe(frame,1,True,[(5,5,15,45)], instant_areas=areas)
            second=recorder.observe(frame,2,True,[(5,5,15,45)], instant_areas=areas)
            self.assertEqual(first[0][3], [])
            self.assertEqual(second[0][3][0]['scenario'], 'instant_human')
            recorder.stop()

    def test_only_matching_scenario_queues_short_object_clip(self):
        frame=np.zeros((100,100,3),np.uint8)
        detection_frame=np.full((480,640,3), 200, np.uint8)
        cases=[('day_single_inside','2026-11-20T12:00:00+02:00',1,True),
               ('night_single','2026-11-20T23:00:00+02:00',1,True),
               ('day_two_outside','2026-11-20T12:00:00+02:00',2,False)]
        for name,time,count,should_send in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder, \
                 patch.dict('os.environ',{'WHATSAPP_OBJECT_ALERTS_ENABLED':'true'}), \
                 patch('shutil.disk_usage',return_value=SimpleNamespace(free=1000)), \
                 patch('motion_preroll.AsyncPreRollWriter') as writer, \
                 patch('object_alerts.queue_object_alert') as queue:
                path=Path(folder)/'object.mp4';writer.return_value.path=path
                detections=[('person',[5,5,20,50],.9)]
                if count==2:detections.append(('person',[25,5,40,50],.8))
                detector=MagicMock()
                from object_detection import priority_areas_for_sample
                configured = [[0, 0, .25, .75]] if name == 'day_single_inside' else []
                areas, _ = priority_areas_for_sample(configured, time)
                full = [person(d[1]) for d in detections]
                details = {'full_frame_ran': True, 'captured_at': time, 'full_frame_detections': full,
                           'instant_areas': areas, 'instant_people_by_area': [full if should_send else []]}
                recorder=ObjectClipRecorder(detector,'camera',folder,MagicMock(),MagicMock(),MagicMock(),0,
                                            alert_camera='Front camera')
                for timestamp in (1, 2):
                    detector.take.return_value = (timestamp, 100, detections, detection_frame, details)
                    recorder.observe(frame, timestamp, True, [(5,5,15,45)], instant_areas=configured)
                self.assertEqual(queue.call_count, int(should_send))
                queue.reset_mock()
                recorder.close()
                snapshot = alert_frame_path(path)
                if should_send:
                    queue.assert_called_once_with(path,'Front camera',['person'])
                    image = cv2.imread(str(snapshot))
                    self.assertIsNotNone(image)
                    self.assertEqual(image.shape, detection_frame.shape)
                    self.assertGreater(image.mean(), 190)
                else:
                    queue.assert_not_called()
                    self.assertFalse(snapshot.exists())

if __name__ == '__main__':unittest.main()
