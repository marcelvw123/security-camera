import time
import unittest
from datetime import datetime, timezone
from diagnostic_rules import matching_rules, DiagnosticRuleObserver

P = {'xyxy':[0,0,10,20], 'confidence':.9, 'class_name':'person'}
P2 = {'xyxy':[20,0,30,20], 'confidence':.9, 'class_name':'person'}
V = {'xyxy':[35,0,80,30], 'confidence':.9, 'class_name':'car'}

class RuleTests(unittest.TestCase):
    def test_overnight_boundaries_use_johannesburg_timezone(self):
        for utc_hour, expected in [(18,False),(19,True),(3,True),(4,False)]:
            observed = datetime(2026,11,18,utc_hour,0,tzinfo=timezone.utc)
            self.assertEqual('vehicle_overnight' in matching_rules([V], observed), expected)
        with self.assertRaises(ValueError): matching_rules([V], datetime(2026,11,18))

    def test_independent_rules_and_same_frame_condition(self):
        d=datetime(2026,11,18,12,tzinfo=timezone.utc)
        self.assertEqual(matching_rules([P,P2,V],d), ['two_people','vehicle_and_person'])
        self.assertEqual(matching_rules([P],d), [])
        self.assertEqual(matching_rules([V],d), [])
        self.assertEqual(matching_rules([P,P],d), [])

    def test_confirmations_cooldown_and_camera_isolation(self):
        received=[]
        observer=DiagnosticRuleObserver(lambda event,frame,boxes:received.append(event),confirmations=2,cooldown_seconds=60)
        now=time.monotonic()
        self.assertFalse(observer.observe('a','a',now-3,[P,P2],None))
        self.assertFalse(observer.observe('b','b',now-2.9,[P,P2],None))
        result=observer.observe('a','a',now-2,[P,P2],None)
        self.assertEqual([e['event_type'] for e in result],['two_people'])
        self.assertFalse(observer.observe('a','a',now-1,[P,P2],None))
        self.assertEqual(len(received),1)
        self.assertTrue(observer.observe('b','b',now-1,[P,P2],None))
        observer.unregister('a')
        self.assertFalse(observer.observe('a','a',now-.5,[P,P2],None))

if __name__ == '__main__': unittest.main()
