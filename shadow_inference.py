"""Bounded, opt-in background inference for observing camera detections.

Create one worker per process and register each camera. ``infer_factory`` runs
once on the worker thread and returns a callable accepting a copied frame.
``on_result`` receives a ShadowResult on that same thread; it must return
quickly and must not send alerts. Times use ``time.monotonic()``, including
``submit(captured_at=...)``. One frame per registered camera may wait while one
additional frame is in inference. Pending frames are replaced by newer frames;
registered cameras are scheduled FIFO, so a busy camera cannot enqueue twice.
Call ``unregister`` before a camera is removed and ``close`` at shutdown.
This module does not start threads or load models unless explicitly constructed.
"""
from collections import deque
from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class ShadowResult:
    camera_id: str
    captured_at: float
    completed_at: float
    detections: Any = None
    error: Optional[str] = None
    frame: Any = None


class ShadowInferenceWorker:
    """Single inference thread with one latest waiting frame per camera."""

    def __init__(self, infer_factory: Callable, on_result: Callable, *,
                 max_cameras: int = 4, max_frame_age: float = 3.0):
        if max_cameras < 1 or max_frame_age <= 0:
            raise ValueError('max_cameras and max_frame_age must be positive')
        self._infer_factory = infer_factory
        self._on_result = on_result
        self._max_cameras = max_cameras
        self._max_frame_age = max_frame_age
        self._condition = threading.Condition()
        self._registered = {}
        self._pending = {}
        self._queue = deque()
        self._stats = {}
        self._generation = 0
        self._closed = False
        self._failure = None
        self._thread = threading.Thread(target=self._run, name='shadow-inference', daemon=True)
        self._thread.start()

    def register(self, camera_id: str) -> bool:
        """Register a camera; return False on capacity exhaustion or failure."""
        if not isinstance(camera_id, str) or not camera_id:
            raise ValueError('camera_id must be a non-empty string')
        with self._condition:
            if self._closed or self._failure is not None:
                return False
            if camera_id in self._registered:
                return True
            if len(self._registered) >= self._max_cameras:
                return False
            self._generation += 1
            self._registered[camera_id] = self._generation
            self._stats[camera_id] = {'submitted': 0, 'replaced': 0, 'processed': 0,
                                      'expired': 0, 'errors': 0, 'last_frame_age_seconds': None}
            return True

    def unregister(self, camera_id: str) -> None:
        """Discard pending work and suppress results from an in-flight frame."""
        with self._condition:
            self._registered.pop(camera_id, None)
            self._pending.pop(camera_id, None)
            self._queue = deque(item for item in self._queue if item != camera_id)
            self._stats.pop(camera_id, None)

    def submit(self, camera_id: str, frame: Any, captured_at: Optional[float] = None) -> bool:
        """Queue a copy of the most recent frame; False means it was not accepted."""
        now = time.monotonic()
        if captured_at is None:
            captured_at = now
        # Reject non-monotonic timestamps rather than allow an unbounded age.
        if captured_at > now or now - captured_at > self._max_frame_age:
            with self._condition:
                if camera_id in self._stats:
                    self._stats[camera_id]['expired'] += 1
            return False
        with self._condition:
            if self._closed or self._failure is not None or camera_id not in self._registered:
                return False
            snapshot = frame.copy()
            stats = self._stats[camera_id]
            stats['submitted'] += 1
            if camera_id in self._pending:
                stats['replaced'] += 1
            else:
                self._queue.append(camera_id)
            self._pending[camera_id] = (self._registered[camera_id], captured_at, snapshot)
            self._condition.notify()
            return True

    def metrics(self) -> dict:
        """Return a snapshot of per-camera counters and worker health."""
        with self._condition:
            return {'failed': self._failure is not None, 'failure': self._failure,
                    'closed': self._closed, 'pending': len(self._pending),
                    'cameras': {camera: dict(stats) for camera, stats in self._stats.items()}}

    def close(self, timeout: Optional[float] = None) -> bool:
        """Drop queued frames, request shutdown and return whether thread stopped.

        Python cannot interrupt an in-progress model call. A finite timeout keeps
        caller shutdown bounded, but the thread may continue until inference ends.
        """
        with self._condition:
            self._closed = True
            self._pending.clear()
            self._queue.clear()
            self._condition.notify_all()
        if threading.current_thread() is self._thread:
            return False
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self):
        try:
            infer = self._infer_factory()
            if not callable(infer):
                raise TypeError('infer_factory must return a callable')
        except Exception as exc:
            logging.exception('Shadow inference model initialization failed')
            with self._condition:
                self._failure = f'{type(exc).__name__}: {exc}'
                self._pending.clear()
                self._queue.clear()
                self._condition.notify_all()
            return
        while True:
            with self._condition:
                while not self._closed and not self._queue:
                    self._condition.wait()
                if self._closed:
                    return
                camera_id = self._queue.popleft()
                generation, captured_at, frame = self._pending.pop(camera_id)
                age = max(0.0, time.monotonic() - captured_at)
                if age > self._max_frame_age:
                    self._stats[camera_id]['expired'] += 1
                    continue
            try:
                detections = infer(frame)
                error = None
            except Exception as exc:
                logging.exception('Shadow inference failed for camera %s', camera_id)
                detections = None
                error = f'{type(exc).__name__}: {exc}'
            completed_at = time.monotonic()
            with self._condition:
                if self._closed or self._registered.get(camera_id) != generation:
                    continue
                stats = self._stats[camera_id]
                stats['processed'] += 1
                stats['errors'] += error is not None
                stats['last_frame_age_seconds'] = completed_at - captured_at
                if completed_at - captured_at > self._max_frame_age:
                    stats['expired'] += 1
                    continue
                # Serialize callbacks with unregister, so no callback can begin
                # after unregister has returned. Callbacks must be non-blocking.
                try:
                    self._on_result(ShadowResult(camera_id, captured_at, completed_at, detections, error, frame))
                except Exception:
                    logging.exception('Shadow inference result callback failed for camera %s', camera_id)
