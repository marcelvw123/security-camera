import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from motion_preroll import AsyncPreRollWriter, MotionPreRoll, recording_slots
from object_detection import ObjectClipRecorder


def image(level):
    return np.full((64, 64, 3), level, np.uint8)


class ContinuityTests(unittest.TestCase):
    def test_wall_clock_and_gap(self):
        for fps in (10, 20):
            target = 10000.
            slots = []
            for i in range(300):
                count, target = recording_slots(target, 10000 + i/15, fps)
                slots.append(count)
            self.assertEqual(sum(slots), 1 + (299 * fps) // 15)
            self.assertLessEqual(max(slots), 2)
            count, target = recording_slots(target, 10029.2, fps)
            self.assertEqual(count, 1)
            self.assertAlmostEqual(target, 10029.2 + 1/fps)

    def test_real_object_mp4_after_nine_second_and_five_second_stalls(self):
        from security_camera_core import create_video_writer
        detector = MagicMock()
        detector.take.return_value = (100., 64, [('person', [0, 0, 10, 10], .9)],
                                      image(5), {'full_frame_ran': True})
        with tempfile.TemporaryDirectory() as directory:
            recorder = ObjectClipRecorder(detector, 'test', directory, create_video_writer,
                                          MagicMock(), MotionPreRoll(), 0, send_alerts=False)
            for i, offset in enumerate([0, .1, 9.3, 15, 15.1, 15.2, 20]):
                recorder.observe(image(20 + 30*i), 100 + offset, False)
                detector.take.return_value = None
            self.assertIsNone(recorder.writer)
            path = next(Path(directory).glob('object_*.mp4'))
            cap = cv2.VideoCapture(str(path))
            try:
                levels = []
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    levels.append(frame.mean())
                self.assertEqual(len(levels), 7)
                self.assertTrue(all(np.diff(levels) > 20))
            finally:
                cap.release()

    def test_pre_roll_gap_does_not_pad_or_shift_exact_alert(self):
        buffer = MotionPreRoll(seconds=15)
        buffer.add(1, image(20))
        buffer.add(10, image(70))
        exact = image(150)
        target = MagicMock()
        offsets = []
        duration = buffer.write_before(target, 11, 10, exact_trigger=(10.25, exact),
                                       on_trigger=offsets.append)
        self.assertLess(duration, 1)
        self.assertIs(target.write.call_args_list[round(offsets[0]*10)].args[0], exact)

    def test_slow_writer_cannot_block_capture_or_exceed_queue_budget(self):
        started, unblock = threading.Event(), threading.Event()
        target = MagicMock()
        target.path = 'test.mp4'
        def slow(frame):
            started.set()
            unblock.wait(3)
        target.write.side_effect = slow
        jpeg = cv2.imencode('.jpg', image(130))[1].tobytes()
        buffer = MotionPreRoll()
        with patch('motion_preroll.cv2.imencode', side_effect=AssertionError):
            buffer.add(1, image(130), jpeg=jpeg)
        writer = AsyncPreRollWriter(target, buffer, 1.25, 10,
                                    max_queue_bytes=image(10).nbytes + len(jpeg))
        try:
            self.assertTrue(started.wait(2))
            writer.write(image(10))
            writer.write(image(130), jpeg=jpeg)
            writer.write(image(240))
            self.assertEqual(writer.skipped, 1)
            self.assertEqual(writer.queued_bytes, writer.max_queue_bytes)
        finally:
            unblock.set()
            writer.release()
        self.assertAlmostEqual(target.write.call_args.args[0].mean(), 130, delta=1)

    def test_compressed_burst_and_background_close(self):
        from motion_clip_metadata import load_metadata
        detector = MagicMock()
        detector.take.return_value = (1., 64, [('person', [1, 2, 3, 4], .8)],
                                      image(10), {'full_frame_ran': True})
        entered, release = threading.Event(), threading.Event()
        target = MagicMock()
        def stall(frame):
            entered.set()
            release.wait(3)
        target.write.side_effect = stall
        jpeg = cv2.imencode('.jpg', image(50))[1].tobytes()
        with tempfile.TemporaryDirectory() as directory:
            target.path = Path(directory) / 'burst.mp4'
            recorder = ObjectClipRecorder(detector, 'test', directory, lambda *args: target,
                                          MagicMock(), MotionPreRoll(), 0, send_alerts=False)
            try:
                recorder.observe(image(10), 1., False, jpeg=jpeg)
                detector.take.return_value = None
                self.assertTrue(entered.wait(2))
                writer = recorder.writer
                for i in range(1, 201):
                    recorder.observe(image(50), 1 + i/10, False, jpeg=jpeg)
                self.assertIsNone(recorder.writer)
                self.assertTrue(load_metadata(target.path)['recording'])
                self.assertEqual(writer.skipped, 0)
                self.assertLessEqual(writer.queued_bytes, writer.max_queue_bytes)
                target.release.assert_not_called()
            finally:
                release.set()
                recorder.stop()
            target.release.assert_called_once()
            self.assertFalse(load_metadata(target.path)['recording'])
            self.assertEqual(target.write.call_count, 201)
