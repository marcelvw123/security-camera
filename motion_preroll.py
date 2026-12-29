"""Small, compressed per-camera frame buffer for motion-triggered clips."""
from collections import deque
import math
import logging
import threading

import cv2
import numpy as np


def recording_slots(next_time, now, fps):
    """Keep fractional timing across reads, but never backfill a capture outage."""
    if now + 1e-7 < next_time:
        return 0, next_time
    due = 1 + math.floor((now - next_time + 1e-7) * fps)
    # Allow a short cadence mismatch (e.g. 15 fps source, 20 fps clip).
    # Skip the missing interval entirely when the feed or encoder stalls.
    count = due if due <= max(1, int(fps * .2)) else 1
    return count, next_time + due / fps


class MotionPreRoll:
    def __init__(self, seconds=3.0, sample_fps=4.0, max_bytes=5 * 1024 * 1024):
        if seconds < 0 or sample_fps <= 0 or max_bytes < 0:
            raise ValueError('invalid pre-trigger buffer settings')
        self.seconds = seconds
        self.interval = 1.0 / sample_fps
        self.max_bytes = max_bytes
        self.frames = deque()
        self.total_bytes = 0
        self.next_sample = None

    def clear(self):
        self.frames.clear()
        self.total_bytes = 0
        self.next_sample = None

    def add(self, timestamp, frame, jpeg=None):
        if not self.seconds or not self.max_bytes:
            return
        if self.next_sample is not None and timestamp < self.next_sample:
            return
        self.next_sample = timestamp + self.interval
        data = jpeg
        if data is None:
            ok, encoded = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return
            data = encoded.tobytes()
        if len(data) <= self.max_bytes:
            self.frames.append((timestamp, data))
            self.total_bytes += len(data)
        cutoff = timestamp - self.seconds
        while self.frames and (self.frames[0][0] < cutoff or self.total_bytes > self.max_bytes):
            self.total_bytes -= len(self.frames.popleft()[1])

    def write_before(self, writer, trigger_time, fps, *, exact_trigger=None, on_trigger=None):
        """Write buffered frames before trigger at the clip FPS; return seconds written.

        Frames are sampled sparsely and repeated to preserve elapsed time. Omit the
        trigger frame itself because the caller writes it in the normal live path.
        """
        frames = [(t, data) for t, data in self.frames if trigger_time-self.seconds <= t < trigger_time]
        if exact_trigger is not None:
            captured_at, frame = exact_trigger
            frames = [(t, data) for t, data in frames if t != captured_at]
            frames.append((captured_at, frame))
            frames.sort(key=lambda item: item[0])
        if not frames or fps <= 0:
            return 0.0
        count = 0
        timeline = 0.0
        for i, (timestamp, data) in enumerate(frames):
            end = frames[i + 1][0] if i + 1 < len(frames) else trigger_time
            exact = isinstance(data, np.ndarray)
            decoded = data if exact else cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                continue
            # Quantize cumulative time, not each sample independently. A late
            # trigger or a hole in the buffer must not become a long still.
            duration = end - timestamp
            timeline += duration if duration <= self.interval * 1.6 else self.interval
            frame_count = max(0, round(timeline * fps) - count)
            if exact:
                if on_trigger:
                    on_trigger(count / fps)
                frame_count = max(1, frame_count)
            for _ in range(frame_count):
                writer.write(decoded)
            count += frame_count
        return count / fps


class ClipFinalizer:
    """Allow one draining recording per camera and clip type, joined on stop."""

    def __init__(self):
        self.thread = None

    def wait(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None

    def run(self, callback, *args, background=True, **kwargs):
        self.wait()
        if not background:
            return callback(*args, **kwargs)

        def finish():
            try:
                callback(*args, **kwargs)
            except Exception:
                logging.exception('Could not finalize recording')

        self.thread = threading.Thread(target=finish, name='clip-finalizer', daemon=True)
        self.thread.start()


class AsyncPreRollWriter:
    """Write pre-roll off the capture thread; bound queued live-frame memory.

    A full encoder queue must never block the shared RTSP and detection loop.
    The byte limit is per writer; a single oversized frame is allowed when empty.
    """
    def __init__(self, writer, preroll, trigger_time, fps,
                 max_queue_bytes=24 * 1024 * 1024, max_frames=240, *, lead_seconds=None, exact_trigger=None):
        if max_queue_bytes <= 0 or max_frames <= 0:
            raise ValueError('invalid video write queue limits')
        self.writer = writer
        self.path = writer.path
        self.max_queue_bytes = max_queue_bytes
        self.max_frames = max_frames
        self.queue = deque()
        self.queued_bytes = 0
        self.skipped = 0
        self.condition = threading.Condition()
        self.closed = False
        self.error = None
        self.buffered_seconds = 0.0
        self.trigger_offset_seconds = None
        seconds = preroll.seconds if lead_seconds is None else lead_seconds
        snapshot = MotionPreRoll(seconds, 1 / preroll.interval, preroll.max_bytes)
        snapshot.frames = deque(preroll.frames)
        snapshot.total_bytes = preroll.total_bytes
        self.thread = threading.Thread(target=self._run, args=(snapshot, trigger_time, fps, exact_trigger), daemon=True)
        self.thread.start()

    def _set_trigger_offset(self, offset):
        self.trigger_offset_seconds = offset

    def _run(self, preroll, trigger_time, fps, exact_trigger):
        try:
            self.buffered_seconds = preroll.write_before(
                self.writer, trigger_time, fps, exact_trigger=exact_trigger, on_trigger=self._set_trigger_offset)
            while True:
                with self.condition:
                    while not self.queue and not self.closed:
                        self.condition.wait()
                    if not self.queue and self.closed:
                        break
                    frame, size = self.queue.popleft()
                    self.queued_bytes -= size
                    self.condition.notify_all()
                if isinstance(frame, bytes):
                    frame = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        raise ValueError('invalid queued camera JPEG')
                self.writer.write(frame)
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.queue.clear()
                self.queued_bytes = 0
                self.condition.notify_all()
        finally:
            try:
                self.writer.release()
            except Exception as exc:
                with self.condition:
                    self.error = self.error or exc
                    self.condition.notify_all()

    def write(self, frame, jpeg=None):
        with self.condition:
            if self.error:
                raise RuntimeError('motion clip writer failed') from self.error
            if self.closed:
                raise RuntimeError('motion clip writer is closed')
            # Raw frames hit the byte limit first. Compressed bridge frames
            # can absorb a burst of up to 24 seconds at 10 fps within that cap.
            if self.queue and jpeg is not None:
                frame = jpeg
            size = len(frame) if isinstance(frame, bytes) else int(frame.nbytes)
            if self.queue and (len(self.queue) >= self.max_frames or
                               self.queued_bytes + size > self.max_queue_bytes):
                self.skipped += 1
                return
            self.queue.append((frame, size))
            self.queued_bytes += size
            self.condition.notify_all()

    def release(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.thread.join()
        if self.skipped:
            logging.warning('Recording queue full for %s: skipped %d output frames', self.path, self.skipped)
        if self.error:
            raise RuntimeError('motion clip writer failed') from self.error
