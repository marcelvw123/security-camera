"""Per-camera occupancy of vehicle positions. No image or registration data."""
from contextlib import closing
import hashlib
import json
import logging
import math
from pathlib import Path
import sqlite3

from moving_object_gate import VEHICLES

STATIONARY_SECONDS = 300
STALE_SECONDS = 900
CLEAR_SECONDS = 12
SURVEY_SECONDS = 60


def _box(item, width, height):
    try:
        l, t, r, b = map(float, item['box'])
        if 0 <= l < r <= width and 0 <= t < b <= height:
            return [l / width, t / height, r / width, b / height]
    except (KeyError, TypeError, ValueError):
        pass
    return None


def _appearance(frame, box):
    """Compact brightness pattern at a fixed position, independent of stream size."""
    if frame is None:
        return None
    import cv2
    import numpy as np
    height, width = frame.shape[:2]
    l, t, r, b = (round(x*n) for x, n in zip(box, (width, height, width, height)))
    if r-l < 16 or b-t < 12:
        return None
    small = cv2.resize(frame[t:b, l:r], (16, 12), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    if gray.std() < 10:  # Blank or low-contrast views cannot confirm occupancy.
        return None
    return np.packbits(gray > gray.mean()).tobytes().hex()


def _unchanged(reference, sample):
    if not reference or not sample:
        return False
    # Allow up to 12% of the 192 cells to change with noise and exposure.
    return bin(int(reference, 16) ^ int(sample, 16)).count('1') <= 23


def _overlap(a, b):
    area = lambda x: (x[2]-x[0]) * (x[3]-x[1])
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return intersection / (area(a)+area(b)-intersection)


def _partial_view(a, b):
    # Zoom can return just one end of a parked vehicle. Treat nested boxes
    # as the same spot only if their ground contact and one side stay fixed.
    w = min(a[2]-a[0], b[2]-b[0])
    h = min(a[3]-a[1], b[3]-b[1])
    return (abs(a[3]-b[3]) <= .10*h
            and min(abs(a[0]-b[0]), abs(a[2]-b[2])) <= .12*w
            and abs((a[2]-a[0])-(b[2]-b[0])) >= .25*w
            and min(a[3]-a[1], b[3]-b[1]) >= .5 * max(a[3]-a[1], b[3]-b[1]))


def _same_position(a, b):
    if _partial_view(a, b):
        return True
    # Fixed anchors prevent gradual movement being absorbed as detector jitter.
    for k in (0, 1):
        delta = abs(a[k]+a[k+2]-b[k]-b[k+2])/2
        if delta > max(.008, .16 * (a[k+2]-a[k])):
            return False
    return True


class VehicleMemory:
    def __init__(self, database, camera):
        self.database = Path(database)
        self.key = hashlib.sha256(str(camera).encode()).hexdigest()
        self.positions = []
        self.last = None
        self.view = None
        self.saved = 0
        self.history = []
        try:
            self.database.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.database, timeout=.25)) as db, db:
                db.execute('CREATE TABLE IF NOT EXISTS vehicle_scenes(camera TEXT PRIMARY KEY, state TEXT NOT NULL)')
                row = db.execute('SELECT state FROM vehicle_scenes WHERE camera=?', (self.key,)).fetchone()
                if row:
                    state = json.loads(row[0])
                    self.positions, self.last, self.view, self.history = (
                        state['positions'], state['last'], state['view'], state['history'])
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
            logging.warning('Could not restore vehicle positions. Establishing a new baseline.')

    def _save(self):
        state = dict(positions=self.positions, last=self.last, view=self.view, history=self.history)
        try:
            with closing(sqlite3.connect(self.database, timeout=.1)) as db, db:
                db.execute('INSERT OR REPLACE INTO vehicle_scenes VALUES (?,?)',
                           (self.key, json.dumps(state, allow_nan=False)))
            self.saved = self.last
        except (sqlite3.Error, OSError, ValueError):
            logging.warning('Vehicle memory checkpoint failed. Tracking continues in memory.')

    def observe(self, detections, width, height, now, view, *, frame=None):
        """Return detection indices with new or relocated vehicles on valid scans."""
        if not math.isfinite(now) or width <= 0 or height <= 0:
            return {}
        if self.last is not None and now <= self.last:
            return {}
        baseline = self.last is None or now-self.last > STALE_SECONDS or view != self.view
        current, people = {}, []
        for i, item in enumerate(detections):
            box = _box(item, width, height)
            if box is None:
                # An invalid scan is not evidence that the scene cleared.
                return {}
            if item['label'] in VEHICLES:
                current[i] = box
            elif item['label'] == 'person':
                people.append(box)

        if baseline:
            self.positions.clear()
        self.last, self.view = now, view
        # Match unchanged positions first, independently of label/ordering changes.
        pairs = sorted(((_overlap(p['box'], box), i, j) for i, box in current.items()
                        for j, p in enumerate(self.positions)), reverse=True)
        used, matched, changes = set(), set(), {}
        dirty = baseline
        def transition(kind, p):
            self.history.append(dict(at=now, kind=kind, label=p['label'], box=p['box']))
            self.history = self.history[-100:]

        for score, i, j in pairs:
            if i in used or j in matched or score < .12:
                continue
            p, box = self.positions[j], current[i]
            anchor = p['box']
            sample = _appearance(frame, anchor)
            # A crop may lose the roof while both sides and wheels stay put.
            same_base = (max(abs(anchor[k]-box[k]) for k in (0, 2)) <= .08*(anchor[2]-anchor[0])
                         and abs(anchor[3]-box[3]) <= .08*(anchor[3]-anchor[1])
                         and _unchanged(p.get('appearance'), sample))
            if not _same_position(anchor, box) and not same_base:
                # Moving away invalidates the old position in this same scan.
                changes[i] = 'moved'
                transition('moved', p)
                p.update(box=box, since=now, stationary=False, appearance=None)
                sample = _appearance(frame, box)
                dirty = True
            elif not p['stationary'] and now-p['since'] >= STATIONARY_SECONDS:
                p['stationary'] = True
                dirty = True
            if not any(_overlap(p['box'], person) > 0 for person in people):
                p['appearance'] = sample
            dirty |= bool(p['misses'])
            p.update(last=now, misses=0, missing_since=None)
            used.add(i)
            matched.add(j)

        retained = []
        for j, p in enumerate(self.positions):
            if j not in matched:
                if any(_overlap(p['box'], box) > 0 for box in people):
                    p.update(misses=0, missing_since=None)
                elif _unchanged(p.get('appearance'), _appearance(frame, p['box'])):
                    # Refresh occupancy, never the reference, on a detector miss.
                    dirty |= bool(p['misses'])
                    p.update(last=now, misses=0, missing_since=None)
                else:
                    if not p['misses']:
                        p['missing_since'] = now
                    p['misses'] += 1
                    if p['misses'] >= 3 and now-p['missing_since'] >= CLEAR_SECONDS:
                        transition('departed', p)
                        dirty = True
                        continue
                if now-p['last'] > STALE_SECONDS:
                    dirty = True
                    continue
            retained.append(p)
        # A zoom and a full-frame detection can describe the same vehicle.
        # Prefer a matched track, then the wider view for a new position.
        for i in sorted(current, key=lambda k: current[k][2]-current[k][0], reverse=True):
            box = current[i]
            # Cars, trucks and buses can be alternate labels for the same
            # parked van. Keep an overlapping motorcycle independent.
            label = detections[i]['label']
            if i in used or any((label == detections[j]['label'] or
                                 'motorcycle' not in (label, detections[j]['label']))
                                and _partial_view(box, current[j]) for j in used):
                continue
            used.add(i)
            p = dict(box=box, label=label, first=now, since=now, last=now,
                     stationary=False, misses=0, missing_since=None, appearance=None)
            if not any(_overlap(box, person) > 0 for person in people):
                p['appearance'] = _appearance(frame, box)
            retained.append(p)
            if not baseline:
                changes[i] = 'arrived'
                transition('arrived', p)
            dirty = True
        self.positions = retained
        if dirty or now-self.saved >= SURVEY_SECONDS:
            self._save()
        return changes
