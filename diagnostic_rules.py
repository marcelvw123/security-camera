"""Local test observations for three camera rules; never sends messages."""
from datetime import datetime, timedelta, timezone
import logging
import threading
import time
import uuid
from zoneinfo import ZoneInfo
from diagnostic_scenarios import distinct_boxes

VEHICLES = frozenset(('car', 'truck', 'bus', 'motorcycle'))
RULE_LABELS = {'vehicle_overnight': 'Vehicle between 21:00 and 06:00',
               'two_people': 'Two or more people',
               'vehicle_and_person': 'Vehicle and person'}


def matching_rules(boxes, observed_at, timezone_name='Africa/Johannesburg'):
    """Evaluate same-frame detections using an explicit site timezone."""
    if observed_at.tzinfo is None or observed_at.utcoffset() is None:
        raise ValueError('an aware observation time is required')
    people = distinct_boxes([b for b in boxes if b.get('class_name') == 'person'])
    vehicles = distinct_boxes([b for b in boxes if b.get('class_name') in VEHICLES])
    hour = observed_at.astimezone(ZoneInfo(timezone_name)).hour
    rules = []
    if vehicles and (hour >= 21 or hour < 6): rules.append('vehicle_overnight')
    if len(people) >= 2: rules.append('two_people')
    if vehicles and people: rules.append('vehicle_and_person')
    return rules


class DiagnosticRuleObserver:
    """Independent per-camera, per-rule consecutive confirmations and cooldown."""
    def __init__(self, on_event, timezone_name='Africa/Johannesburg', confirmations=2,
                 max_gap_seconds=8, cooldown_seconds=60, max_age_seconds=8, vehicle_entry_tracker=None,
                 vehicle_all_hours=False):
        if not callable(on_event) or confirmations < 1 or min(max_gap_seconds, cooldown_seconds, max_age_seconds) <= 0:
            raise ValueError('invalid diagnostic rule configuration')
        ZoneInfo(timezone_name)
        self._on_event, self._zone = on_event, timezone_name
        self._confirmations, self._gap, self._cooldown, self._age = confirmations, max_gap_seconds, cooldown_seconds, max_age_seconds
        self._states = {}
        self._vehicle_entry_tracker = vehicle_entry_tracker
        self._vehicle_all_hours = vehicle_all_hours
        self._lock = threading.Lock()

    def observe(self, camera, camera_key, captured_at, boxes, frame):
        now = time.monotonic()
        age = now - captured_at
        if age < 0 or age > self._age:
            return []
        observed = datetime.now(timezone.utc) - timedelta(seconds=age)
        matched = set(matching_rules(boxes, observed, self._zone))
        if self._vehicle_entry_tracker is not None:
            matched.discard('vehicle_overnight')
            hour = observed.astimezone(ZoneInfo(self._zone)).hour
            try:
                crossings = self._vehicle_entry_tracker.observe(camera, camera_key, captured_at, boxes, frame.shape)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                logging.exception('Vehicle entry tracking unavailable for camera %s', camera)
                crossings = 0
            if crossings and (self._vehicle_all_hours or hour >= 21 or hour < 6):
                matched.add('vehicle_overnight')
        emitted = []
        with self._lock:
            state = self._states.setdefault(camera_key, {'last': None, 'rules': {}})
            previous = state['last']
            if previous is not None and captured_at <= previous:
                return []
            state['last'] = captured_at
            for rule in RULE_LABELS:
                item = state['rules'].setdefault(rule, {'streak': 0, 'emitted': None})
                item['streak'] = (item['streak'] + 1 if previous is not None and captured_at - previous <= self._gap else 1) if rule in matched else 0
                needed = 1 if rule == 'vehicle_overnight' and self._vehicle_entry_tracker is not None else self._confirmations
                if item['streak'] < needed or (item['emitted'] is not None and captured_at - item['emitted'] < self._cooldown):
                    continue
                item['emitted'], item['streak'] = captured_at, 0
                people_count = len(distinct_boxes([b for b in boxes if b.get('class_name') == 'person']))
                event = {'event_id': str(uuid.uuid4()), 'camera': camera, 'source': 'pi', 'event_type': rule,
                         'rule_label': (('Moving vehicle (all-hours test)' if self._vehicle_all_hours else 'Moving vehicle between 21:00 and 06:00') if rule == 'vehicle_overnight' and self._vehicle_entry_tracker else RULE_LABELS[rule]), 'observed_at': observed.isoformat(timespec='milliseconds'),
                         'person_count': people_count, 'diagnostic': True}
                emitted.append(event)
        for event in emitted:
            logging.info('DIAGNOSTIC_RULE_CANDIDATE camera=%s rule=%s event_id=%s; not an alert', camera, event['event_type'], event['event_id'])
            try: self._on_event(event, frame, boxes)
            except Exception: logging.exception('Diagnostic rule event callback failed')
        return emitted

    def unregister(self, camera_key):
        with self._lock: self._states.pop(camera_key, None)
        if self._vehicle_entry_tracker:
            self._vehicle_entry_tracker.unregister(camera_key)
