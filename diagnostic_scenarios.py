"""Unverified, diagnostic-only two-person candidate observations.

This is not an alarm or proof of two people. Correlated false boxes can persist;
only tested, independently validated logic should ever drive real notifications.
"""
from datetime import datetime, timedelta, timezone
import logging
import threading
import time
import uuid


def distinct_boxes(boxes, overlap_limit=0.6):
    """Suppress overlapping duplicates using intersection over smaller box area."""
    accepted = []
    for box in sorted(boxes, key=lambda b: -b['confidence']):
        x1, y1, x2, y2 = box['xyxy']
        area = max(0, x2-x1) * max(0, y2-y1)
        if not area:
            continue
        duplicate = False
        for other in accepted:
            a, b, c, d = other['xyxy']
            overlap = max(0, min(x2,c)-max(x1,a)) * max(0, min(y2,d)-max(y1,b))
            other_area = max(0, c-a) * max(0, d-b)
            if other_area and overlap/min(area, other_area) >= overlap_limit:
                duplicate = True
                break
        if not duplicate:
            accepted.append(box)
    return accepted


class CandidateObserver:
    def __init__(self, on_candidate=None, confirmations=2, max_gap_seconds=8,
                 cooldown_seconds=60, max_age_seconds=8):
        if confirmations < 1 or min(max_gap_seconds, cooldown_seconds, max_age_seconds) <= 0:
            raise ValueError('invalid candidate observer settings')
        self._on_candidate = on_candidate
        self._confirmations = confirmations
        self._max_gap = max_gap_seconds
        self._cooldown = cooldown_seconds
        self._max_age = max_age_seconds
        self._states = {}
        self._lock = threading.Lock()

    def observe(self, camera, source, captured_at, boxes, camera_key=None):
        now = time.monotonic()
        age = now - captured_at
        if source not in ('pi', 'mac') or not isinstance(camera, str) or not camera.strip() or age < 0 or age > self._max_age:
            return None
        count = len(distinct_boxes(boxes))
        # Display labels need not be unique; never share state across streams.
        key = (camera_key if camera_key is not None else camera, source)
        with self._lock:
            state = self._states.setdefault(key, {'last': None, 'streak': 0, 'emitted': None})
            if state['last'] is not None and captured_at <= state['last']:
                return None
            if count >= 2:
                if state['last'] is not None and captured_at-state['last'] <= self._max_gap:
                    state['streak'] += 1
                else:
                    state['streak'] = 1
            else:
                state['streak'] = 0
            state['last'] = captured_at
            if (state['streak'] < self._confirmations or
                    (state['emitted'] is not None and captured_at-state['emitted'] < self._cooldown)):
                return None
            state['emitted'] = captured_at
            state['streak'] = 0
            observed = datetime.now(timezone.utc) - timedelta(seconds=age)
            candidate = {'event_id': str(uuid.uuid4()), 'camera': camera.strip()[:255],
                         'event_type': 'two_person_candidate', 'observed_at': observed.isoformat(timespec='milliseconds'),
                         'person_count': min(count, 100), 'source': source}
        logging.info('DIAGNOSTIC_TWO_PERSON_CANDIDATE camera=%s source=%s event_id=%s count=%s; unverified, not an alert',
                     camera, source, candidate['event_id'], count)
        if self._on_candidate:
            try:
                self._on_candidate(candidate)
            except Exception:
                logging.exception('Diagnostic candidate callback failed')
        return candidate

    def unregister(self, camera, source, camera_key=None):
        with self._lock:
            self._states.pop((camera_key if camera_key is not None else camera, source), None)
