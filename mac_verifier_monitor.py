"""Diagnostic Mac verifier integration; it never sends or suppresses alerts."""
import logging
import threading
from itertools import count

from verifier_client import VerifierClient


class MacVerifierMonitor:
    def __init__(self, endpoint, token, timeout, max_age, max_cameras=4, candidate_observer=None, candidate_frame_sink=None):
        self._labels = {}
        self._lock = threading.Lock()
        self._counter = count(1)
        self._candidate_observer = candidate_observer
        self._candidate_frame_sink = candidate_frame_sink
        self._client = VerifierClient(endpoint, token, self._on_result, timeout=timeout,
                                      max_frame_age=max_age, max_cameras=max_cameras)

    def register(self, label):
        camera_id = f'mac-verifier-{next(self._counter)}'
        with self._lock:
            self._labels[camera_id] = label
        if not self._client.register(camera_id):
            with self._lock:
                self._labels.pop(camera_id, None)
            logging.warning('Mac verifier registration failed: camera=%s', label)
            return None
        logging.info('Mac verifier registered: camera=%s; diagnostics only', label)
        return camera_id

    def submit(self, camera_id, frame, captured_at):
        return self._client.submit(camera_id, frame, captured_at=captured_at)

    def unregister(self, camera_id):
        metrics = self._client.metrics()['cameras'].get(camera_id)
        self._client.unregister(camera_id)
        with self._lock:
            label = self._labels.pop(camera_id, camera_id)
        if self._candidate_observer:
            self._candidate_observer.unregister(label, 'mac', camera_key=camera_id)
        logging.info('Mac verifier stopped: camera=%s metrics=%s', label, metrics)

    def _on_result(self, result):
        with self._lock:
            label = self._labels.get(result.camera_id)
        if label is None:
            return
        if result.error:
            logging.warning('Mac verifier request failed: camera=%s error=%s', label, result.error)
            return
        data = result.response
        logging.info('MAC_VERIFIER_DETECTION camera=%s captured_monotonic=%.3f age_seconds=%.3f '
                     'persons=%s boxes=%s model=%s model_sha256=%s',
                     label, result.captured_at, result.completed_at-result.captured_at,
                     len(data['detections']), data['detections'], data.get('model'), data.get('model_sha256'))
        if self._candidate_observer:
            candidate = self._candidate_observer.observe(label, 'mac', result.captured_at, data['detections'], camera_key=result.camera_id)
            if candidate and self._candidate_frame_sink:
                self._candidate_frame_sink(candidate, result.frame, data['detections'])

    def close(self, timeout=2):
        return self._client.close(timeout)
