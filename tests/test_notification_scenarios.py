import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
from cloud_upload import alert_frame_path
from moving_object_gate import MovingObjectGate
from notification_scenarios import count_people, crop_person_supported, evaluate_person_scenario, motion_scenario_people
from object_detection import ObjectClipRecorder


def person(box):
    return {'label':'person','box':box,'confidence':.8}


class NotificationScenarioTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict('os.environ', {'WHATSAPP_OBJECT_ALERTS_ENABLED': 'false'})
        env.start()
        self.addCleanup(env.stop)

    def test_one_person_at_overnight_boundaries(self):
        detections=[person([0,0,10,20])]
        for time,expected in [('2026-11-20T20:59:59+02:00',False),('2026-11-20T21:00:00+02:00',True),
                              ('2026-11-21T04:59:59+02:00',True),('2026-11-21T05:00:00+02:00',False)]:
            self.assertEqual(bool(evaluate_person_scenario(detections,time)),expected,time)
        self.assertTrue(evaluate_person_scenario(detections,'2026-11-20T19:00:00+00:00'))

    def test_two_people_any_time_and_no_vehicle_only_alert(self):
        two=[person([0,0,10,20]),person([20,0,30,20])]
        for time in ('2026-11-20T12:00:00+02:00','2026-11-20T22:00:00+02:00'):
            self.assertEqual(evaluate_person_scenario(two,time)['scenario'],'two_or_more_people')
            self.assertIsNone(evaluate_person_scenario([{'label':'car','box':[0,0,5,5]}],time))

    def test_overnight_single_requires_displacement_on_the_person_track(self):
        gate = MovingObjectGate()
        stationary = person([50, 40, 70, 80])
        regions = [(30, 20, 90, 80)]
        overnight = '2026-11-24T02:52:00+02:00'
        for timestamp in (1, 2):
            qualified = [item for item in gate.observe([stationary], regions, timestamp, 200, 150, [2.0])
                         if item['qualified']]
            self.assertTrue(qualified)
            self.assertIsNone(evaluate_person_scenario(motion_scenario_people(qualified, []), overnight))
        moving = person([60, 40, 80, 80])
        qualified = [item for item in gate.observe([moving], regions, 3, 200, 150) if item['qualified']]
        self.assertEqual(evaluate_person_scenario(motion_scenario_people(qualified, []), overnight)['scenario'],
                         'one_person_overnight')

    def test_moving_vehicle_does_not_trigger_an_overnight_single_person_alert(self):
        vehicle = {'label': 'car', 'box': [5, 5, 30, 30], 'qualified': True}
        stationary_person = person([50, 40, 70, 80])
        self.assertEqual(motion_scenario_people([vehicle], [stationary_person]), [])

    def test_duplicate_crop_does_not_count_as_second_person(self):
        detections=[person([0,0,20,40]),person([1,2,18,38])]
        self.assertEqual(count_people(detections),1)
        self.assertIsNone(evaluate_person_scenario(detections,'2026-11-20T12:00:00+02:00'))

    def test_small_crop_needs_full_frame_corroboration(self):
        bird=person([540,440,548,458]);full=person([539,438,550,460])
        self.assertFalse(crop_person_supported(bird,[],720))
        self.assertTrue(crop_person_supported(bird,[full],720))
        self.assertTrue(crop_person_supported(person([100,100,125,150]),[],720))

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

    def test_missing_or_naive_time_does_not_trigger(self):
        self.assertIsNone(evaluate_person_scenario([person([0,0,10,20])],None))
        self.assertIsNone(evaluate_person_scenario([person([0,0,10,20])],datetime(2026,11,20,23)))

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
               ('night_single','2026-11-20T22:00:00+02:00',1,True),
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
