"""Resolve and normalize the display geometry of each live camera stream."""
from fractions import Fraction
import json
import logging
import os
from urllib.parse import urlsplit


def capture_sar(capture):
    """Return the decoder's sample aspect ratio, or None when unavailable."""
    import cv2
    try:
        n = capture.get(cv2.CAP_PROP_SAR_NUM)
        d = capture.get(cv2.CAP_PROP_SAR_DEN)
        if not (0 < n <= 65535 and 0 < d <= 65535 and int(n) == n and int(d) == d):
            return None
        return Fraction(int(n), int(d))
    except (AttributeError, TypeError, ValueError, cv2.error):
        return None


ASPECT_RATIOS = ('auto', 'native', '16:9', '4:3', '16:10', '5:4')


def camera_key(url, camera):
    # Never include RTSP credentials, paths or query parameters in diagnostics.
    try:
        parsed = urlsplit(url)
        if not parsed.hostname or parsed.scheme not in ('rtsp', 'rtsps') or not camera:
            return None
        port = parsed.port or (554 if parsed.scheme == 'rtsp' else 322)
    except (TypeError, ValueError):
        return None
    return f'{parsed.hostname}:{port}/{camera}'


def stream_key(url, camera, role, shape):
    key = camera_key(url, camera)
    return f'{key}/{role}/{shape[1]}x{shape[0]}' if key else None


def load_profiles():
    try:
        profiles = json.loads(os.getenv('DETECTOR_VIEW_PROFILES', '{}'))
        if not isinstance(profiles, dict):
            raise ValueError
        return profiles
    except ValueError:
        logging.warning('Ignoring invalid DETECTOR_VIEW_PROFILES, using automatic geometry')
        return {}


def resolve_view(profiles, url, camera, role, shape, sar):
    """An exact camera profile wins. Otherwise use plausible non-square decoder pixels."""
    key = stream_key(url, camera, role, shape)
    if not key:
        return None
    if key not in profiles:
        if not sar or sar == 1 or not .5 <= sar <= 2.5:
            return None
        cfg = {'display': 'metadata'}
    else:
        cfg = profiles[key]
    try:
        if not isinstance(cfg, dict) or type(cfg.get('mirror', False)) is not bool:
            raise ValueError
        ratio = cfg['display']
        if ratio == 'native':
            return None
        if ratio == 'metadata':
            if not sar:
                raise ValueError
            dar = Fraction(shape[1], shape[0]) * sar
        else:
            w, h = map(int, ratio.split(':'))
            if min(w, h) <= 0:
                raise ValueError
            dar = Fraction(w, h)
        if not 1 <= dar <= 2.5:
            raise ValueError
        # Preserve camera orientation even for profiles saved with the old mirror flag.
        return dict(display_ratio=float(dar), source=ratio, mirror=False,
                    sample_aspect_ratio=str(sar) if sar else None)
    except (KeyError, ValueError, TypeError, AttributeError):
        logging.warning('Missing or unsupported detector geometry for %s, keeping native input', key)
        return None


def project_regions(regions, source_shape, target_shape):
    """Scale xywh motion boxes between two full views of the same field."""
    sx = target_shape[1]/source_shape[1]
    sy = target_shape[0]/source_shape[0]
    return [(x*sx, y*sy, w*sx, h*sy) for x, y, w, h in regions]


def resize_display(frame, size):
    """Rebuild a display frame from decoded pixels, including for archive viewing."""
    import cv2
    width, height = size
    if (width, height) == (frame.shape[1], frame.shape[0]):
        return frame
    if height != frame.shape[0] or width < 2 or width > height * 3:
        raise ValueError('Invalid display dimensions')
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


class StreamGeometry:
    """One resolver per live capture, reset on reconnect. Never guess from resolution."""
    def __init__(self, profiles, url, camera, role):
        self.profiles = profiles
        self.url, self.camera, self.role = url, camera, role
        self.last_key = None
        self.view = None

    def resolve(self, frame, sar=None, choice=None):
        shape = frame.shape[:2]
        if self.last_key != (shape, sar, choice):
            # An explicit Auto must bypass any older fixed environment profile.
            profiles = self.profiles
            if choice is not None:
                key = stream_key(self.url, self.camera, self.role, shape)
                profiles = {} if choice == 'auto' else {key: {'display': choice}}
            self.view = resolve_view(profiles, self.url, self.camera, self.role, shape, sar)
            # Auto can tile a wide unscaled stream without guessing a new display ratio.
            ratio = shape[1] / shape[0]
            if choice == 'auto' and not self.view and sar in (None, 1) and 1.5 <= ratio <= 2.5:
                self.view = dict(display_ratio=ratio, source='decoded', mirror=False,
                                 sample_aspect_ratio=str(sar) if sar else None)
            self.last_key = (shape, sar, choice)
            if self.view:
                target = shape[0] * self.view['display_ratio']
                width = shape[1] if abs(target - shape[1]) < .5 else 2 * round(target / 2)
                if width < 2 or width * shape[0] > max(3840 * 2160, shape[0] * shape[1]):
                    logging.warning('Unsupported display size for %s, retaining source pixels', self.camera)
                    self.view = None
                else:
                    self.view['display_size'] = (width, shape[0])
                    logging.info('Camera %s %s decoded %sx%s, display %sx%s (%s, SAR %s)',
                                 self.camera, self.role, shape[1], shape[0], width, shape[0],
                                 self.view['source'], sar)
        return self.view['display_size'] if self.view else (shape[1], shape[0])

    def normalize(self, frame, sar=None, choice=None):
        return resize_display(frame, self.resolve(frame, sar, choice))


def preview_pixels(frame, size):
    "Resize directly from decoded pixels, without a full display-sized copy."
    import cv2
    w, h = size
    target = (960, max(1, round(h * 960 / w))) if w > 960 else size
    if target == frame.shape[1::-1]:
        return frame
    return cv2.resize(frame, target, interpolation=cv2.INTER_AREA)


def archive_record(record, frame, source):
    """Keep detections and motion aligned with the original lossless PNG."""
    if source is None or frame.shape == source.shape:
        return record
    sx = source.shape[1] / frame.shape[1]
    sy = source.shape[0] / frame.shape[0]
    return dict(record, display_size=(frame.shape[1], frame.shape[0]),
                motion_regions=project_regions(record['motion_regions'], frame.shape, source.shape),
                detections=[dict(d, box=[l*sx, t*sy, r*sx, b*sy])
                            for d in record['detections'] for l, t, r, b in [d['box']]])
