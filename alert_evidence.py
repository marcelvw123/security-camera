"""Per-camera, detector-only evidence available when a priority alert fires."""
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

from cloud_upload import MAX_DETECTION_JPEG_BYTES

_SAST = timezone(timedelta(hours=2))
_renderer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='alert-photo')


def _boxes(people, width, height):
    for person in people:
        if person.get('label') != 'person':
            continue
        x, y, r, b = person['box']
        if not (0 <= x < r <= width and 0 <= y < b <= height):
            continue
        yield (x / width, y / height, r / width, b / height, float(person.get('confidence', 0)))


def _distance(a, b):
    return math.hypot((a[0]+a[2]-b[0]-b[2])/2, a[3]-b[3]) / max(a[2]-a[0], b[2]-b[0])


class EvidenceWindow:
    def __init__(self):
        self.samples = deque(maxlen=3)

    def observe(self, timestamp, frame, details, confirmed):
        """Take a fixed snapshot. No polling, new inference or post-trigger samples."""
        while self.samples and timestamp - self.samples[0][0] > 8:
            self.samples.popleft()
        if frame is None or not details.get('instant_areas') or not details.get('captured_at'):
            return ()
        stamp = datetime.fromisoformat(details['captured_at'].replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            return ()
        size = details.get('motion_frame_size') or frame.shape[1::-1]
        boxes = list(_boxes(confirmed, *size))
        people = [p for group in details.get('instant_people_by_area', ()) for p in group]
        candidates = list(_boxes(people, *size))
        if not candidates:
            return ()
        shape = frame.shape[:2]
        if max(shape) > 768:
            scale = 768 / max(shape)
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        scene = (shape, details['instant_areas'])
        selected = []
        if boxes:
            anchor = max(boxes, key=lambda box: box[4])
            selected.append((stamp, frame, anchor))
            for prev, when, image, prior, view in reversed(self.samples):
                if view != scene or not 0 < timestamp-prev <= 8 or not 0 < (stamp-when).total_seconds() <= 8:
                    continue
                match = min(prior, key=lambda b: _distance(anchor, b))
                if _distance(anchor, match) > 1:
                    continue
                if _distance(anchor, match) >= .15:
                    selected.append((when, image, match))
            self.samples.clear()
        else:
            self.samples.append((timestamp, stamp, frame, candidates, scene))
        return tuple(selected)


def _panel(sample, width):
    when, image, box = sample
    height = round(image.shape[0] * width / image.shape[1])
    panel = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    x, y, r, b, _ = box
    cv2.rectangle(panel, (int(x*width), int(y*height)), (int(r*width), int(b*height)), (130, 246, 79), 2)
    # Keep the time outside the image so it cannot cover evidence.
    panel = cv2.copyMakeBorder(panel, 0, 34, 0, 0, cv2.BORDER_CONSTANT, value=(34, 23, 12))
    label = when.astimezone(_SAST).strftime('%H:%M:%S.%f')[:-3] + ' SAST'
    cv2.putText(panel, label, (10, height+24), cv2.FONT_HERSHEY_SIMPLEX, .58, (221, 251, 233), 1, cv2.LINE_AA)
    return panel


def compose(samples):
    if len(samples) < 2:
        return None
    def quality(sample):
        _, image, box = sample
        h, w = image.shape[:2]
        l, t, r, b, confidence = box
        subject = image[int(t*h):math.ceil(b*h), int(l*w):math.ceil(r*w)]
        sharpness = cv2.Laplacian(cv2.cvtColor(subject, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
        return confidence + min(float(sharpness)/500, 1) * .2

    # Rank optional context off the detection thread, then restore capture order.
    context = []
    for sample in sorted(samples[1:], key=quality, reverse=True):
        if all(_distance(prev[2], sample[2]) >= .15 for prev in context):
            context.append(sample)
            if len(context) == 2:
                break
    top = _panel(samples[0], 768)
    earlier = [_panel(sample, 768 // len(context)) for sample in sorted(context, key=lambda s: s[0])]
    collage = np.vstack((top, np.hstack(earlier)))
    for quality in (90, 78, 65):
        ok, jpeg = cv2.imencode('.jpg', collage, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and jpeg.nbytes <= MAX_DETECTION_JPEG_BYTES:
            return jpeg.tobytes()
    return None


def prepare(samples):
    return _renderer.submit(compose, samples) if len(samples) > 1 else None
