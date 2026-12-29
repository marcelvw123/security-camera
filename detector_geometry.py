"""Select a verified detector view without changing recorded pixels."""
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


def stream_key(url, camera, role, shape):
    # Never include RTSP credentials, paths or query parameters in diagnostics.
    try:
        parsed = urlsplit(url)
        if not parsed.hostname or parsed.scheme not in ('rtsp', 'rtsps') or not camera:
            return None
        port = parsed.port or (554 if parsed.scheme == 'rtsp' else 322)
    except (TypeError, ValueError):
        return None
    return f'{parsed.hostname}:{port}/{camera}/{role}/{shape[1]}x{shape[0]}'


def load_profiles():
    try:
        profiles = json.loads(os.getenv('DETECTOR_VIEW_PROFILES', '{}'))
        if not isinstance(profiles, dict):
            raise ValueError
        return profiles
    except ValueError:
        logging.warning('Ignoring invalid DETECTOR_VIEW_PROFILES, using native frames')
        return {}


def resolve_view(profiles, url, camera, role, shape, sar):
    """Only trust decoder metadata on a stream explicitly configured to use it."""
    key = stream_key(url, camera, role, shape)
    cfg = profiles.get(key)
    if cfg is None:
        return None
    try:
        if not isinstance(cfg, dict) or type(cfg.get('mirror', False)) is not bool:
            raise ValueError
        ratio = cfg['display']
        if ratio == 'metadata':
            if not sar:
                raise ValueError
            dar = Fraction(shape[1], shape[0]) * sar
        else:
            w, h = map(int, ratio.split(':'))
            if min(w, h) <= 0:
                raise ValueError
            dar = Fraction(w, h)
        # The two-panel layout was designed for wide feeds only.
        if not 1.5 <= dar <= 2.5:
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
