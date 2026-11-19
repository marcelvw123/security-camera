"""Bounded, optional diagnostic JPEG client for the Mac verifier.

The worker sends no alerts and never writes images to disk. Capture threads only
submit copies; JPEG encoding, network I/O and callbacks run in a daemon worker.
One most-recent pending frame is kept per camera and cameras are served fairly.
"""
from collections import deque
from dataclasses import dataclass
import json
import logging
import math
import ipaddress
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _loopback(host):
    if host.lower() == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _valid_response(result):
    if not isinstance(result, dict):
        return False
    detections, size, duration = result.get('detections'), result.get('image_size'), result.get('inference_seconds')
    if not isinstance(detections, list) or len(detections) > 100 or not isinstance(size, list) or len(size) != 2:
        return False
    if any(type(x) is not int or not 1 <= x <= 8192 for x in size) or size[0] * size[1] > 20_000_000:
        return False
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration < 0:
        return False
    for detection in detections:
        if not isinstance(detection, dict):
            return False
        box, confidence = detection.get('xyxy'), detection.get('confidence')
        if (not isinstance(box, list) or len(box) != 4 or
            any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in box)):
            return False
        if (isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or
            not math.isfinite(confidence) or not 0 <= confidence <= 1):
            return False
        if not (0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
            return False
    return True


@dataclass(frozen=True)
class VerificationResult:
    camera_id: str
    captured_at: float
    completed_at: float
    response: Optional[dict] = None
    error: Optional[str] = None
    frame: Any = None


def encode_jpeg(frame, quality):
    import cv2
    ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError('JPEG encoding failed')
    return encoded.tobytes()


class VerifierClient:
    """One network worker and a latest-frame slot for each registered camera."""

    def __init__(self, endpoint: str, token: str, on_result: Callable, *,
                 timeout: float = 3.0, max_cameras: int = 4,
                 max_frame_age: float = 8.0, jpeg_quality: int = 80,
                 max_jpeg_bytes: int = 2 * 1024 * 1024,
                 max_response_bytes: int = 64 * 1024,
                 allow_insecure_http: bool = False,
                 encoder: Callable = encode_jpeg, opener: Optional[Callable] = None):
        url = urlsplit(endpoint)
        if url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError('endpoint must be an HTTP(S) base URL without credentials, query, or fragment')
        if url.scheme == 'http' and not _loopback(url.hostname) and not allow_insecure_http:
            raise ValueError('non-loopback HTTP requires explicit allow_insecure_http for testing')
        if not token or '\r' in token or '\n' in token:
            raise ValueError('a valid bearer token is required')
        if timeout <= 0 or max_cameras < 1 or max_frame_age <= 0 or not 1 <= jpeg_quality <= 100:
            raise ValueError('invalid timeout, camera limit, frame age, or JPEG quality')
        if max_jpeg_bytes < 1 or max_response_bytes < 1:
            raise ValueError('size limits must be positive')
        if not callable(on_result):
            raise TypeError('on_result must be callable')
        self._url = endpoint.rstrip('/') + '/v1/detect'
        self._token = token
        self._on_result = on_result
        self._timeout = timeout
        self._max_cameras = max_cameras
        self._max_frame_age = max_frame_age
        self._quality = jpeg_quality
        self._max_jpeg = max_jpeg_bytes
        self._max_response = max_response_bytes
        self._encoder = encoder
        self._opener = opener or build_opener(_NoRedirect).open
        self._condition = threading.Condition()
        self._callback_lock = threading.RLock()
        self._registered = {}
        self._pending = {}
        self._queue = deque()
        self._stats = {}
        self._generation = 0
        self._closed = False
        self._thread = threading.Thread(target=self._run, name='mac-verifier-client', daemon=True)
        self._thread.start()

    def register(self, camera_id: str) -> bool:
        if not isinstance(camera_id, str) or not camera_id:
            raise ValueError('camera_id must be a non-empty string')
        with self._condition:
            if self._closed:
                return False
            if camera_id in self._registered:
                return True
            if len(self._registered) >= self._max_cameras:
                return False
            self._generation += 1
            self._registered[camera_id] = self._generation
            self._stats[camera_id] = {'submitted': 0, 'replaced': 0, 'completed': 0,
                                      'expired': 0, 'errors': 0, 'last_age_seconds': None}
            return True

    def submit(self, camera_id: str, frame: Any, captured_at: Optional[float] = None) -> bool:
        now = time.monotonic()
        if captured_at is None:
            captured_at = now
        if captured_at > now or now - captured_at > self._max_frame_age:
            with self._condition:
                if camera_id in self._stats:
                    self._stats[camera_id]['expired'] += 1
            return False
        with self._condition:
            if self._closed or camera_id not in self._registered:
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

    def unregister(self, camera_id: str) -> None:
        with self._callback_lock:
            with self._condition:
                self._registered.pop(camera_id, None)
                self._pending.pop(camera_id, None)
                self._queue = deque(item for item in self._queue if item != camera_id)
                self._stats.pop(camera_id, None)

    def metrics(self) -> dict:
        with self._condition:
            return {'closed': self._closed, 'pending': len(self._pending),
                    'cameras': {key: dict(value) for key, value in self._stats.items()}}

    def close(self, timeout: Optional[float] = None) -> bool:
        with self._condition:
            self._closed = True
            self._pending.clear()
            self._queue.clear()
            self._condition.notify_all()
        if threading.current_thread() is self._thread:
            return False
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _request(self, frame):
        jpeg = self._encoder(frame, self._quality)
        if not isinstance(jpeg, bytes) or not jpeg or len(jpeg) > self._max_jpeg:
            raise ValueError('invalid or oversized JPEG')
        request = Request(self._url, data=jpeg, method='POST', headers={
            'Content-Type': 'image/jpeg', 'Authorization': 'Bearer ' + self._token,
            'Accept': 'application/json',
        })
        with self._opener(request, timeout=self._timeout) as response:
            payload = response.read(self._max_response + 1)
        if len(payload) > self._max_response:
            raise ValueError('oversized verifier response')
        result = json.loads(payload)
        if not _valid_response(result):
            raise ValueError('invalid verifier response')
        return result

    def _run(self):
        while True:
            with self._condition:
                while not self._closed and not self._queue:
                    self._condition.wait()
                if self._closed:
                    return
                camera_id = self._queue.popleft()
                generation, captured_at, frame = self._pending.pop(camera_id)
                if time.monotonic() - captured_at > self._max_frame_age:
                    self._stats[camera_id]['expired'] += 1
                    continue
            response = None
            error = None
            try:
                response = self._request(frame)
            except Exception as exc:
                # Exception messages may contain sensitive server URLs or credentials.
                error = type(exc).__name__
            completed = time.monotonic()
            with self._callback_lock:
                with self._condition:
                    if self._closed or self._registered.get(camera_id) != generation:
                        continue
                    stats = self._stats[camera_id]
                    stats['completed'] += 1
                    stats['errors'] += error is not None
                    stats['last_age_seconds'] = completed - captured_at
                    if completed - captured_at > self._max_frame_age:
                        stats['expired'] += 1
                        continue
                try:
                    self._on_result(VerificationResult(camera_id, captured_at, completed, response, error, frame))
                except Exception:
                    logging.exception('Mac verifier callback failed for camera %s', camera_id)
