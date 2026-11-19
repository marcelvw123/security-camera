"""Opt-in diagnostic routing; verifier responses are not security alerts."""
import logging
import threading

from diagnostic_scenarios import distinct_boxes


class TwoStageVerifier:
    """Route two-person samples and periodic one-person samples per camera.

    The submit callback must be nonblocking. It owns its bounded queue; this
    gate never retries, blocks on network I/O, or treats failures as negative.
    """

    def __init__(self, submit, periodic_seconds=10.0):
        if not callable(submit) or periodic_seconds <= 0:
            raise ValueError('invalid verifier routing configuration')
        self._submit = submit
        self._period = periodic_seconds
        self._last_periodic = None
        self._last_sample = None
        self._lock = threading.Lock()

    def observe(self, frame, captured_at, boxes):
        with self._lock:
            if self._last_sample is not None and captured_at <= self._last_sample:
                return False
            self._last_sample = captured_at
            people = len(distinct_boxes(boxes))
            periodic = people == 1 and (self._last_periodic is None or
                                        captured_at - self._last_periodic >= self._period)
            if people < 2 and not periodic:
                return False
            try:
                accepted = self._submit(frame, captured_at)
            except Exception:
                logging.exception('Diagnostic verifier submission failed')
                return False
            if accepted and periodic:
                self._last_periodic = captured_at
            if not accepted:
                logging.warning('Diagnostic verifier rejected selected frame')
            return bool(accepted)
