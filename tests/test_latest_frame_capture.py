import queue
import threading
import time
import unittest

from latest_frame_capture import LatestFrameCapture


class FakeCapture:
    def __init__(self):
        self.items = queue.Queue()
        self.released = False

    def read(self):
        # Real RTSP backends must also have bounded read timeouts.
        try:
            return self.items.get(timeout=0.2)
        except queue.Empty:
            return False, None

    def release(self):
        self.released = True


def wait_until(predicate, timeout=2):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.005)
    return False


class LatestFrameCaptureTests(unittest.TestCase):
    def test_latest_frame_and_callback_continue_while_consumer_is_idle(self):
        cap = FakeCapture()
        callback_ids = []
        reader = LatestFrameCapture(lambda: cap, on_frame=lambda sample: callback_ids.append(sample.id),
                                    get_fps=lambda _: 12, read_failure_limit=100, reconnect_delay=.01)
        try:
            source = [1]
            cap.items.put((True, source))
            self.assertTrue(wait_until(lambda: len(callback_ids) == 1))
            first = reader.read(timeout=.1)
            source[0] = 99
            self.assertEqual(first.frame, [1])
            cap.items.put((True, [2]))
            cap.items.put((True, [3]))
            self.assertTrue(wait_until(lambda: len(callback_ids) == 3))
            latest = reader.read(after_id=first.id, timeout=.1)
            self.assertEqual(latest.frame, [3])
            self.assertEqual(latest.fps, 12)
            self.assertIsNone(reader.read(after_id=latest.id, timeout=.01))
            self.assertEqual(reader.state()['frames'], 3)
        finally:
            self.assertTrue(reader.close(1))
        self.assertTrue(cap.released)
        self.assertIsNone(reader.read(timeout=0))

    def test_disconnect_clears_stale_frame_then_reconnects(self):
        first, second = FakeCapture(), FakeCapture()
        pool = queue.Queue()
        pool.put(first)
        pool.put(second)
        reader = LatestFrameCapture(lambda: pool.get_nowait() if not pool.empty() else None,
                                    read_failure_limit=1, reconnect_delay=.1)
        try:
            first.items.put((True, [1]))
            sample = reader.read(timeout=1)
            self.assertIsNotNone(sample)
            first.items.put((False, None))
            self.assertTrue(wait_until(lambda: not reader.state()['connected']))
            self.assertIsNone(reader.read(after_id=0, timeout=.01))
            self.assertTrue(wait_until(lambda: reader.state()['opens'] == 2))
            second.items.put((True, [2]))
            new = reader.read(after_id=sample.id, timeout=1)
            self.assertEqual(new.frame, [2])
            self.assertGreater(new.id, sample.id)
        finally:
            self.assertTrue(reader.close(1))
        self.assertTrue(first.released)
        self.assertTrue(second.released)

    def test_close_is_bounded_if_native_read_is_blocked(self):
        entered = threading.Event()
        unblock = threading.Event()
        class BlockingCapture:
            def read(self):
                entered.set()
                unblock.wait()
                return True, [1]
            def release(self):
                pass
        reader = LatestFrameCapture(lambda: BlockingCapture(), reconnect_delay=.01)
        self.assertTrue(entered.wait(1))
        self.assertFalse(reader.close(.01))
        unblock.set()
        self.assertTrue(reader.close(1))
        self.assertIsNone(reader.read(timeout=0))

    def test_open_failure_does_not_leak_exception_text(self):
        def open_bad():
            raise RuntimeError('rtsp://user:secret@example.test')
        reader = LatestFrameCapture(open_bad, reconnect_delay=.01)
        try:
            self.assertTrue(wait_until(lambda: reader.state()['open_failures'] > 0))
            self.assertNotIn('secret', str(reader.state()))
            self.assertIsNone(reader.read(timeout=.01))
        finally:
            self.assertTrue(reader.close(1))


if __name__ == '__main__':
    unittest.main()
