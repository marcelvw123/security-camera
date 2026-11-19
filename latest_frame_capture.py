"""Bounded latest-frame capture with explicit reconnect and shutdown semantics.

The worker owns the capture object: all open, read, and release operations run
on its thread. At most one decoded frame is retained. Frames replaced before a
consumer reads them are intentionally dropped. Optional callbacks run on the
capture thread and must only perform quick bounded work such as submitting a
frame to another worker; never run inference or network requests in a callback.

``read_at`` is when ``capture.read()`` returned, not the camera's capture time.
It cannot account for buffering in a camera or backend. Set backend open/read
timeouts before opening a network stream. Python cannot interrupt a native
blocking open/read: ``close(timeout)`` returns False while a worker is stuck,
and callers must not start a replacement until the original thread has stopped.
"""
from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class FrameSample:
    id: int
    frame: Any
    read_at: float
    fps: Optional[float]


class LatestFrameCapture:
    """Continuously read a reconnecting stream into a single latest-frame slot."""

    def __init__(self, open_capture: Callable, *, on_frame: Optional[Callable] = None,
                 get_fps: Optional[Callable] = None, reconnect_delay: float = 2.0,
                 read_failure_limit: int = 10, read_retry_delay: float = 0.05):
        if not callable(open_capture):
            raise TypeError('open_capture must be callable')
        if on_frame is not None and not callable(on_frame):
            raise TypeError('on_frame must be callable')
        if get_fps is not None and not callable(get_fps):
            raise TypeError('get_fps must be callable')
        if reconnect_delay <= 0 or read_failure_limit < 1 or read_retry_delay <= 0:
            raise ValueError('delays and read failure limit must be positive')
        self._open_capture = open_capture
        self._on_frame = on_frame
        self._get_fps = get_fps
        self._reconnect_delay = reconnect_delay
        self._read_failure_limit = read_failure_limit
        self._read_retry_delay = read_retry_delay
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._latest = None
        self._sequence = 0
        self._status = {'connected': False, 'closed': False, 'opens': 0, 'open_failures': 0,
                        'read_failures': 0, 'frames': 0, 'callback_failures': 0,
                        'last_read_at': None, 'last_error': None}
        self._thread = threading.Thread(target=self._run, name='latest-frame-capture', daemon=True)
        self._thread.start()

    def read(self, after_id=0, timeout=1.0):
        """Wait at most timeout seconds for a newer sample; return None otherwise.

        ``after_id`` should be set to the previously consumed sample's id. Do
        not mutate the returned frame: it is shared with the optional callback.
        A disconnected camera never returns an old frame as a fresh sample.
        """
        if timeout < 0:
            raise ValueError('timeout must be non-negative')
        deadline = time.monotonic() + timeout
        with self._condition:
            while not self._stop.is_set():
                if self._status['connected'] and self._latest is not None and self._latest.id > after_id:
                    return self._latest
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
        return None

    def state(self):
        """Return sanitized counters; no stream URL or exception text is stored."""
        with self._condition:
            return dict(self._status)

    def close(self, timeout=2.0):
        """Request stop and return whether the capture thread finished in time."""
        if timeout is not None and timeout < 0:
            raise ValueError('timeout must be non-negative or None')
        self._stop.set()
        with self._condition:
            self._latest = None
            self._status['connected'] = False
            self._status['closed'] = True
            self._condition.notify_all()
        if threading.current_thread() is self._thread:
            return False
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _set_disconnected(self, error):
        with self._condition:
            self._status['connected'] = False
            self._status['last_error'] = error
            self._latest = None
            self._condition.notify_all()

    def _run(self):
        while not self._stop.is_set():
            cap = None
            try:
                try:
                    cap = self._open_capture()
                except Exception:
                    # Exception text can contain an RTSP URL and credentials.
                    cap = None
                if cap is None:
                    with self._condition:
                        self._status['open_failures'] += 1
                    self._set_disconnected('open_failed')
                    self._stop.wait(self._reconnect_delay)
                    continue
                if self._stop.is_set():
                    break
                try:
                    fps = self._get_fps(cap) if self._get_fps else None
                except Exception:
                    fps = None
                with self._condition:
                    self._status['connected'] = True
                    self._status['opens'] += 1
                    self._status['last_error'] = None
                    self._condition.notify_all()
                failures = 0
                while not self._stop.is_set():
                    try:
                        ok, frame = cap.read()
                    except Exception:
                        ok, frame = False, None
                    if self._stop.is_set():
                        break
                    if not ok or frame is None:
                        failures += 1
                        with self._condition:
                            self._status['read_failures'] += 1
                        if failures >= self._read_failure_limit:
                            self._set_disconnected('read_failed')
                            break
                        self._stop.wait(self._read_retry_delay)
                        continue
                    failures = 0
                    read_at = time.monotonic()
                    try:
                        snapshot = frame.copy()
                    except Exception:
                        with self._condition:
                            self._status['read_failures'] += 1
                        self._set_disconnected('frame_copy_failed')
                        break
                    with self._condition:
                        if self._stop.is_set():
                            break
                        self._sequence += 1
                        sample = FrameSample(self._sequence, snapshot, read_at, fps)
                        self._latest = sample
                        self._status['frames'] += 1
                        self._status['last_read_at'] = read_at
                        self._condition.notify_all()
                    if self._on_frame is not None and not self._stop.is_set():
                        try:
                            self._on_frame(sample)
                        except Exception:
                            # Avoid logging untrusted callback exception content.
                            logging.warning('Latest-frame capture callback failed')
                            with self._condition:
                                self._status['callback_failures'] += 1
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        logging.warning('Latest-frame capture release failed')
                error = self.state()['last_error'] or 'disconnected'
                self._set_disconnected('stopped' if self._stop.is_set() else error)
            if not self._stop.is_set():
                self._stop.wait(self._reconnect_delay)
