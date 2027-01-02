"""Send confirmed previews and completed clips through the existing WhatsApp API."""
import logging
import os
import subprocess
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

from alert_outbox import AlertOutbox
from cloud_upload import PreviewDeferred, alert_frame_path, upload_clip
from motion_clip_metadata import capture_utc, load_metadata
from video_compat import ffmpeg_executable

_lock = threading.Lock()
_wakeup = threading.Event()
_started = False
_outbox = None
_on_accepted = None


def alerts_enabled():
    return os.getenv('WHATSAPP_OBJECT_ALERTS_ENABLED', '').lower() in ('1', 'true', 'yes', 'on')


def get_outbox():
    global _outbox
    with _lock:
        if _outbox is None:
            _outbox = AlertOutbox(Path.home() / '.local/state/securitycamera/alerts.db')
        return _outbox


def start_alert_worker(on_accepted=None):
    global _started, _on_accepted
    outbox = get_outbox()
    with _lock:
        if on_accepted is not None:
            _on_accepted = on_accepted
        if not _started:
            threading.Thread(target=_run, args=(outbox,), name='whatsapp-object-alerts', daemon=True).start()
            _started = True
    _wakeup.set()


# Only the lead-in is ephemeral. The trigger JPEG and alert intent survive restart.
_lead_ins = {}


def queue_preview(path, camera, preroll, timestamp, samples=()):
    data = load_metadata(path) or {}
    events = data.get('alert_events') or []
    if not events or events[0].get('scenario') != 'instant_human' or not alert_frame_path(path).is_file():
        return
    frames = []
    size = 0
    for t, jpeg in reversed(preroll.frames):
        if t >= timestamp:
            continue
        size += len(jpeg)
        if t < timestamp - 2 or size > 2 * 1024 * 1024 or len(frames) == 8:
            break
        frames.append(jpeg)
    key = Path(path).resolve()
    with _lock:
        if len(_lead_ins) >= 4:
            _lead_ins.pop(next(iter(_lead_ins)))
        _lead_ins[key] = frames[::-1], samples
    queue_object_alert(path, camera, data['alert_objects'])


def _preview_input(frame, lead):
    import cv2
    import numpy as np

    trigger = cv2.imread(str(frame))
    if trigger is None:
        raise PreviewDeferred
    h, w = trigger.shape[:2]
    shape = (w - w % 2, h - h % 2)
    # Normalize the camera stream and inference image to one even H.264 size.
    def encode(image):
        ok, jpeg = cv2.imencode('.jpg', cv2.resize(image, shape, interpolation=cv2.INTER_AREA))
        if not ok:
            raise PreviewDeferred
        return jpeg.tobytes()

    samples = []
    for jpeg in lead:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is not None:
            samples.append(encode(image))
    # Two seconds of context at most, ending on the confirmed frame for one second.
    samples.extend([encode(trigger)] * (12 - len(samples)))
    return b''.join(sample * 2 for sample in samples)


def queue_object_alert(clip_path, camera, labels):
    labels = sorted({str(label) for label in labels if label})
    if not labels:
        return False
    try:
        get_outbox().enqueue(clip_path, camera, labels)
        start_alert_worker()
        _wakeup.set()
        logging.info('WhatsApp alert saved to queue: camera=%s clip=%s', camera, clip_path)
        return True
    except Exception as exc:
        logging.error('Could not persist WhatsApp alert (%s)', type(exc).__name__)
        return False


def _run(outbox):
    while True:
        try:
            item = outbox.claim()
            if item is None:
                _wakeup.wait(5)
                _wakeup.clear()
                continue
            path, camera, labels, queued_at = item
            try:
                sent = bool(_send(Path(path), camera, labels, queued_at))
            except PreviewDeferred:
                logging.info('Preview did not notify, deferring to full clip: %s', path)
                outbox.defer_preview(path)
                continue
            except Exception as exc:
                logging.error('WhatsApp alert outcome uncertain (%s)', type(exc).__name__)
                sent = False
            outbox.finish(path, sent)
            if sent and _on_accepted:
                _on_accepted(path)
        except Exception as exc:
            logging.error('WhatsApp queue unavailable (%s)', type(exc).__name__)
            _wakeup.wait(10)
            _wakeup.clear()


def _send(clip_path, camera, labels, queued_at=None):
    started_at = datetime.now(timezone.utc)
    data = load_metadata(clip_path) or {}
    preview = data.get('recording', False)
    with _lock:
        lead, samples = _lead_ins.pop(clip_path.resolve(), ([], ()))
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        if preview:
            raise PreviewDeferred
        logging.error('WhatsApp alert not sent: ffmpeg is unavailable')
        return False
    metadata = {'camera': camera, 'source_name': camera, 'detected': labels,
                'detected_objects': labels, 'clip_type': 'object_detection',
                'scenario': 'object_detected', 'upload_on_motion': False}
    stamp = capture_utc(data)
    if stamp:
        metadata['captured_at'] = stamp
        metadata['created_at'] = stamp
    events = data.get('alert_events', [])
    if events:
        event = events[0]
        if event.get('scenario') == 'instant_human':
            metadata['scenario'] = 'restricted_priority_area'
        if event.get('captured_at'):
            metadata['created_at'] = event['captured_at']
        if 'detection_frame_index' in event:
            metadata['detection_frame_index'] = event['detection_frame_index']
    frame = alert_frame_path(clip_path)
    if frame.is_file():
        metadata['detection_frame_jpeg_path'] = frame
        if len(samples) > 1:
            from alert_evidence import prepare
            metadata['alert_collage'] = prepare(samples)
    with tempfile.TemporaryDirectory(prefix='securitycamera-alert-') as folder:
        video = Path(folder) / clip_path.name
        source = ['-i', str(clip_path)]
        stream = None
        if preview:
            if metadata['scenario'] != 'restricted_priority_area':
                raise PreviewDeferred
            metadata['clip_type'] = 'alert_preview'
            source = ['-threads', '1', '-f', 'mjpeg', '-framerate', '8', '-i', 'pipe:0']
            try:
                stream = _preview_input(frame, lead)
            except Exception as exc:
                raise PreviewDeferred from exc
        command = [ffmpeg, '-y', '-loglevel', 'error', '-filter_threads', '1', *source, '-an',
                   '-c:v', 'libx264', '-threads', '1', '-profile:v', 'baseline',
                   '-pix_fmt', 'yuv420p', '-vsync', '0', '-movflags', '+faststart',
                   '-preset', 'ultrafast', '-crf', '27', str(video)]
        try:
            subprocess.run(command, check=True, capture_output=True, input=stream, timeout=8 if preview else 300)
        except (OSError, subprocess.SubprocessError):
            logging.exception('WhatsApp alert video preparation failed: %s', clip_path)
            if preview:
                raise PreviewDeferred
            return False
        if queued_at is not None:
            metadata['alert_timing'] = {
                'queued_at': datetime.fromtimestamp(queued_at, timezone.utc).isoformat(),
                'started_at': started_at.isoformat(),
                'ready_at': datetime.now(timezone.utc).isoformat(),
            }
        if not upload_clip(str(video), metadata):
            logging.error('WhatsApp object alert upload failed: %s', clip_path)
            return False
    try:
        frame.unlink(missing_ok=True)
    except OSError:
        logging.warning('Could not remove the uploaded alert detection image')
    return True
