import time
import unittest
from unittest.mock import patch
import numpy as np
from diagnostic_rules import DiagnosticRuleObserver
from vehicle_arrival import VehicleArrivalTracker


def vehicle(x, y=.5):
    return {'xyxy':[(x-.06)*1000,(y-.12)*1000,(x+.06)*1000,y*1000], 'confidence':.9,'class_name':'car'}


class ArrivalTests(unittest.TestCase):
    def setUp(self):
        self.tracker=VehicleArrivalTracker(baseline_seconds=20,track_timeout=90,motion_threshold=.035)
    def obs(self,t,boxes,key='camera'):
        return self.tracker.observe(key,key,t,boxes,(1000,1000,3))
    def test_parked_vehicle_baseline_and_brief_detection_loss(self):
        for t,x in [(0,.3),(10,.3),(20,.3),(22,.31),(24,.3)]:self.assertEqual(self.obs(t,[vehicle(x)]),0)
        self.assertEqual(self.obs(26,[]),0)
        self.assertEqual(self.obs(30,[vehicle(.3)]),0)
        self.assertEqual(self.obs(34,[vehicle(.32)]),0)
    def test_new_moving_vehicle_alerts_once_even_with_parked_vehicle(self):
        self.assertEqual(self.obs(0,[vehicle(.2)]),0)
        self.assertEqual(self.obs(22,[vehicle(.2),vehicle(.6)]),0)
        self.assertEqual(self.obs(24,[vehicle(.2),vehicle(.65)]),1)
        self.assertEqual(self.obs(26,[vehicle(.2),vehicle(.70)]),0)
        self.assertEqual(self.obs(28,[vehicle(.2)]),0)
        self.assertEqual(self.obs(30,[vehicle(.2),vehicle(.70)]),0)
    def test_new_stationary_detection_does_not_alert(self):
        self.obs(0,[])
        for t in (22,24,26):self.assertEqual(self.obs(t,[vehicle(.6)]),0)
    def test_cameras_have_independent_baselines_and_reset(self):
        self.obs(0,[],'a');self.obs(21,[vehicle(.6)],'b')
        self.assertEqual(self.obs(23,[vehicle(.65)],'b'),0)
        self.assertEqual(self.obs(22,[vehicle(.6)],'a'),0)
        self.assertEqual(self.obs(24,[vehicle(.65)],'a'),1)
        self.tracker.unregister('a')
        self.assertEqual(self.obs(26,[vehicle(.70)],'a'),0)
    def test_rule_event_requires_new_moving_vehicle_in_overnight_period(self):
        events=[]
        observer=DiagnosticRuleObserver(lambda e,f,b:events.append(e),vehicle_entry_tracker=self.tracker,max_age_seconds=40)
        now=time.monotonic(); frame=np.zeros((1000,1000,3),dtype=np.uint8)
        class FixedDatetime:
            @staticmethod
            def now(_zone):
                from datetime import datetime,timezone
                return datetime(2026,11,18,20,0,tzinfo=timezone.utc)
        with patch('diagnostic_rules.datetime',FixedDatetime):
            self.assertFalse(observer.observe('camera','camera',now-30,[vehicle(.2)],frame))
            self.assertFalse(observer.observe('camera','camera',now-6,[vehicle(.2),vehicle(.6)],frame))
            result=observer.observe('camera','camera',now-4,[vehicle(.2),vehicle(.65)],frame)
        self.assertEqual([e['event_type'] for e in result],['vehicle_overnight'])
        self.assertIn('Moving vehicle',result[0]['rule_label'])

    def test_vehicle_present_at_startup_is_ignored_even_if_it_moves(self):
        self.assertEqual(self.obs(0,[vehicle(.3)]),0)
        self.assertEqual(self.obs(20,[vehicle(.3)]),0)
        self.assertEqual(self.obs(22,[vehicle(.35)]),0)
        self.assertEqual(self.obs(24,[vehicle(.4)]),0)

    def test_daytime_moving_vehicle_only_generates_event_with_test_mode(self):
        class Daytime:
            @staticmethod
            def now(_zone):
                from datetime import datetime,timezone
                return datetime(2026,11,19,8,0,tzinfo=timezone.utc)
        now=time.monotonic();frame=np.zeros((1000,1000,3),dtype=np.uint8)
        for enabled in (False, True):
            tracker=VehicleArrivalTracker(baseline_seconds=20)
            observer=DiagnosticRuleObserver(lambda *_:None,vehicle_entry_tracker=tracker,max_age_seconds=40,vehicle_all_hours=enabled)
            with patch('diagnostic_rules.datetime',Daytime):
                observer.observe('camera','camera',now-30,[],frame)
                observer.observe('camera','camera',now-6,[vehicle(.6)],frame)
                result=observer.observe('camera','camera',now-4,[vehicle(.65)],frame)
            self.assertEqual(bool(result),enabled)
            if enabled:self.assertEqual(result[0]['rule_label'],'Moving vehicle (all-hours test)')

if __name__=='__main__':unittest.main()
