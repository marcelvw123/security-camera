"""Best-effort no-configuration vehicle arrival tracking for diagnostics."""
import math
import threading

from diagnostic_scenarios import distinct_boxes
VEHICLES = frozenset(('car', 'truck', 'bus', 'motorcycle'))


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0


class VehicleArrivalTracker:
    """Ignore startup vehicles; emit once when a newly seen vehicle moves.

    Tracks are approximate and expire after a gap, so persistent detector loss
    or camera motion can cause a false new arrival. Disappeared tracks remain
    available for reassociation to reduce flicker-triggered duplicate events.
    """
    def __init__(self, baseline_seconds=20, track_timeout=90, motion_threshold=.035):
        if baseline_seconds <= 0 or track_timeout <= 0 or not 0 < motion_threshold < 1:
            raise ValueError('invalid arrival tracking settings')
        self.baseline, self.timeout, self.threshold = baseline_seconds, track_timeout, motion_threshold
        self._states = {}
        self._lock = threading.Lock()

    def unregister(self, camera_key):
        with self._lock:
            self._states.pop(camera_key, None)

    def observe(self, camera, camera_key, captured_at, boxes, frame_shape):
        del camera
        height, width = frame_shape[:2]
        if height <= 0 or width <= 0:
            return 0
        vehicles = distinct_boxes([b for b in boxes if b.get('class_name') in VEHICLES])
        candidates = []
        for item in vehicles:
            x1, y1, x2, y2 = item['xyxy']
            coords = [max(0, min(1, x1/width)), max(0, min(1, y1/height)),
                      max(0, min(1, x2/width)), max(0, min(1, y2/height))]
            if coords[2] <= coords[0] or coords[3] <= coords[1]:
                continue
            candidates.append((coords, ((coords[0]+coords[2])/2, coords[3])))
        with self._lock:
            state = self._states.setdefault(camera_key, {'start':captured_at, 'last':None, 'tracks':[]})
            if state['last'] is not None and captured_at <= state['last']:
                return 0
            state['last'] = captured_at
            tracks = [t for t in state['tracks'] if captured_at-t['last'] <= self.timeout]
            options = []
            for ci, (coords, point) in enumerate(candidates):
                for ti, track in enumerate(tracks):
                    overlap = iou(coords, track['box'])
                    distance = math.dist(point, track['point'])
                    if overlap >= .10 or distance <= .12:
                        options.append((overlap-distance*.1, ci, ti))
            pairs, used_tracks = {}, set()
            for _score, ci, ti in sorted(options, reverse=True):
                if ci not in pairs and ti not in used_tracks:
                    pairs[ci] = ti
                    used_tracks.add(ti)
            arrivals = 0
            for ci, (coords, point) in enumerate(candidates):
                if ci not in pairs:
                    tracks.append({'box':coords, 'point':point, 'origin':point,
                                   'last':captured_at, 'hits':1,
                                   'baseline':captured_at-state['start'] < self.baseline,
                                   'announced':False})
                    continue
                track = tracks[pairs[ci]]
                if captured_at-track['last'] <= 8:
                    track['hits'] += 1
                else:
                    track['hits'] = 1
                    track['origin'] = point
                if (not track['baseline'] and not track['announced'] and track['hits'] >= 2
                        and math.dist(point, track['origin']) >= self.threshold):
                    arrivals += 1
                    track['announced'] = True
                track.update(box=coords, point=point, last=captured_at)
            state['tracks'] = tracks[-100:]
            return arrivals
