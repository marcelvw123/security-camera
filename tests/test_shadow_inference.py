import logging
import threading
import time
import unittest
from shadow_inference import ShadowInferenceWorker


class Frame:
    def __init__(self, value):
        self.value = value
    def copy(self):
        return Frame(self.value)


class ShadowWorkerTests(unittest.TestCase):
    def test_latest_frame_and_fairness(self):
        started, release, enough = threading.Event(), threading.Event(), threading.Event()
        results = []
        def infer(frame):
            if frame.value == 'first':
                started.set()
                self.assertTrue(release.wait(2))
            return frame.value
        def on_result(result):
            results.append((result.camera_id, result.detections))
            if len(results) == 3:
                enough.set()
        worker = ShadowInferenceWorker(lambda: infer, on_result, max_cameras=2, max_frame_age=10)
        self.addCleanup(worker.close, 2)
        self.assertTrue(worker.register('a'))
        self.assertTrue(worker.register('b'))
        self.assertFalse(worker.register('c'))
        self.assertTrue(worker.submit('a', Frame('first')))
        self.assertTrue(started.wait(2))
        self.assertTrue(worker.submit('b', Frame('old')))
        self.assertTrue(worker.submit('a', Frame('second')))
        self.assertTrue(worker.submit('b', Frame('latest')))
        release.set()
        self.assertTrue(enough.wait(2))
        self.assertEqual(results, [('a', 'first'), ('b', 'latest'), ('a', 'second')])
        self.assertEqual(worker.metrics()['cameras']['b']['replaced'], 1)

    def test_unregistration_suppresses_inflight_and_allows_reuse(self):
        started, release = threading.Event(), threading.Event()
        results = []
        def infer(frame):
            started.set()
            release.wait(2)
            return frame.value
        worker = ShadowInferenceWorker(lambda: infer, results.append, max_cameras=1, max_frame_age=10)
        self.addCleanup(worker.close, 2)
        self.assertTrue(worker.register('a'))
        self.assertTrue(worker.submit('a', Frame(1)))
        self.assertTrue(started.wait(2))
        worker.unregister('a')
        self.assertTrue(worker.register('a'))
        release.set()
        self.assertTrue(worker.close(2))
        self.assertEqual(results, [])

    def test_expired_frame_and_initialization_failure(self):
        release = threading.Event()
        def fail():
            release.wait(2)
            raise ValueError('model unavailable')
        worker = ShadowInferenceWorker(fail, lambda result: None, max_frame_age=2)
        self.addCleanup(worker.close, 2)
        self.assertTrue(worker.register('a'))
        self.assertFalse(worker.submit('a', Frame(1), time.monotonic() - 5))
        self.assertEqual(worker.metrics()['cameras']['a']['expired'], 1)
        with self.assertLogs(level=logging.ERROR):
            release.set()
            worker._thread.join(2)
        self.assertTrue(worker.metrics()['failed'])
        self.assertFalse(worker.submit('a', Frame(1)))
        self.assertFalse(worker.register('b'))

    def test_copies_frame_and_drops_after_shutdown(self):
        started, release, done = threading.Event(), threading.Event(), threading.Event()
        seen = []
        def infer(frame):
            started.set(); release.wait(2)
            return frame.value
        def callback(result):
            seen.append(result.detections); done.set()
        worker = ShadowInferenceWorker(lambda: infer, callback, max_frame_age=10)
        self.addCleanup(worker.close, 2)
        self.assertTrue(worker.register('a'))
        frame = Frame(1)
        self.assertTrue(worker.submit('a', frame))
        frame.value = 2
        self.assertTrue(started.wait(2)); release.set(); self.assertTrue(done.wait(2))
        self.assertEqual(seen, [1])
        self.assertTrue(worker.close(2))
        self.assertFalse(worker.submit('a', frame))


if __name__ == '__main__':
    unittest.main()
