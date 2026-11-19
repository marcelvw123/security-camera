import threading
import time
import unittest

from shadow_monitor import ShadowMonitor
from two_stage_verifier import TwoStageVerifier

ONE = [{'xyxy': [0, 0, 10, 20], 'confidence': .9}]
TWO = ONE + [{'xyxy': [20, 0, 30, 20], 'confidence': .8}]
DUPLICATE = ONE + [{'xyxy': [1, 0, 10, 20], 'confidence': .8}]


class Frame:
    def __init__(self, value):
        self.value = value
    def copy(self):
        return Frame(self.value)


class GateTests(unittest.TestCase):
    def test_routes_two_and_periodic_one_per_instance(self):
        calls = []
        a = TwoStageVerifier(lambda frame, at: calls.append((frame, at)) or True, 10)
        b = TwoStageVerifier(lambda frame, at: calls.append((frame, at)) or True, 10)
        self.assertFalse(a.observe('empty', 1, []))
        self.assertTrue(a.observe('first', 2, ONE))
        self.assertFalse(a.observe('early', 3, DUPLICATE))
        self.assertTrue(a.observe('two', 4, TWO))
        self.assertFalse(a.observe('old', 4, TWO))
        self.assertTrue(b.observe('other-camera', 4, ONE))
        self.assertTrue(a.observe('later', 12, ONE))
        self.assertEqual([c[0] for c in calls], ['first', 'two', 'other-camera', 'later'])

    def test_rejected_or_failed_submission_does_not_consume_interval(self):
        responses = iter([False, RuntimeError('offline'), True])
        def submit(_frame, _at):
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            return response
        gate = TwoStageVerifier(submit, 10)
        with self.assertLogs(level='WARNING'):
            self.assertFalse(gate.observe('a', 1, ONE))
            self.assertFalse(gate.observe('b', 2, ONE))
        self.assertTrue(gate.observe('c', 3, ONE))
        self.assertFalse(gate.observe('d', 4, ONE))

    def test_shadow_passes_the_same_sample_to_routing_callback(self):
        received = []
        ready = threading.Event()
        class Scalar:
            def __init__(self, value): self.value = value
            def __float__(self): return float(self.value)
        class Box:
            conf = [Scalar(.9)]
            xyxy = [[Scalar(0), Scalar(0), Scalar(10), Scalar(20)]]
        class Model:
            def __call__(self, frame, **kwargs):
                return [type('Result', (), {'boxes': [Box()]})()]
        def callback(frame, captured_at, boxes):
            received.append((frame.value, captured_at, boxes))
            ready.set()
        monitor = ShadowMonitor(Model, lambda _m, _c: [0], .25, 640, 2, 5)
        self.addCleanup(monitor.close, 2)
        camera = monitor.register('camera', on_detection=callback)
        captured_at = time.monotonic()
        frame = Frame('original')
        self.assertTrue(monitor.submit(camera, frame, captured_at))
        frame.value = 'changed'
        self.assertTrue(ready.wait(3))
        self.assertEqual(received[0][0], 'original')
        self.assertEqual(received[0][1], captured_at)
        self.assertEqual(received[0][2][0]['xyxy'], [0., 0., 10., 20.])
        monitor.unregister(camera)

    def test_vehicle_threshold_does_not_lower_person_threshold(self):
        received = []
        ready = threading.Event()
        class Box:
            def __init__(self, confidence, cls):
                self.conf = [confidence]
                self.cls = [cls]
                self.xyxy = [[0, 0, 10, 20]]
        class Model:
            names = {0:'person', 2:'car'}
            def __call__(self, _frame, **kwargs):
                received.append(('model_conf', kwargs['conf']))
                return [type('Result', (), {'boxes': [Box(.20,0), Box(.20,2), Box(.10,2), Box(.30,0)]})()]
        class RuleObserver:
            def observe(self, _label, _id, _at, boxes, _frame):
                received.append(('boxes',boxes))
                ready.set()
            def unregister(self, _id): pass
        monitor = ShadowMonitor(Model, lambda _m, _c:[0,2], .25, 640, 2, 5,
                                rule_observer=RuleObserver(), vehicle_confidence=.15)
        self.addCleanup(monitor.close, 2)
        camera=monitor.register('camera')
        self.assertTrue(monitor.submit(camera,Frame('frame')))
        self.assertTrue(ready.wait(3))
        self.assertEqual(received[0],('model_conf',.15))
        self.assertEqual([b['class_name'] for b in received[1][1]],['car','person'])


if __name__ == '__main__':
    unittest.main()
