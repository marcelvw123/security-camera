"""Best-effort bounded delivery of diagnostic rule snapshots using the video template."""
import json
import logging
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone

from cloud_upload import CloudUploadConfig, build_upload_url_request, post_json, upload_to_blob


def update_status(metadata_path, status):
    path = Path(metadata_path)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        data['whatsapp_status'] = status
        temp = path.with_name(path.name + '.tmp')
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as output:
            json.dump(data, output)
        os.replace(temp, path)
    except (OSError, ValueError, TypeError):
        logging.exception('Could not update rule alert status')


def make_snapshot_video(image_path, output_path):
    """Encode a 2-second still, explicitly labeled as a snapshot."""
    import cv2
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError('candidate image unavailable')
    width = image.shape[1]
    cv2.rectangle(image, (0, 0), (min(width - 1, 520), 45), (0, 0, 0), -1)
    cv2.putText(image, 'STILL IMAGE - NOT LIVE VIDEO', (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                .65, (255, 255, 255), 2, cv2.LINE_AA)
    input_path = Path(output_path).with_name('snapshot.jpg')
    if not cv2.imwrite(str(input_path), image):
        raise ValueError('snapshot encoding failed')
    subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
                    '-loop', '1', '-framerate', '10', '-i', str(input_path), '-t', '2',
                    '-vf', 'scale=960:-2:force_original_aspect_ratio=decrease:out_range=tv',
                    '-an', '-c:v', 'libx264', '-preset', 'ultrafast', '-profile:v', 'baseline',
                    '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-movflags', '+faststart', str(output_path)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)


def upload_rule_video(config, event, clip):
    """Return the API result; never retry an ambiguous completion/send."""
    camera = event['camera']
    rule = event['rule_label']
    metadata = {'camera': camera, 'source_name': (camera + ' - ' + rule)[:255],
                'scenario': event['event_type'], 'clip_type': 'rule_snapshot',
                'detected_objects': [], 'detected': [], 'upload_on_motion': False,
                'created_at': event['observed_at']}
    payload = build_upload_url_request(config, clip, 'video/mp4', metadata)
    details = post_json(config, '/clips/upload-url', payload)
    if not details or not details.get('upload_url') or not details.get('blob_url') or not details.get('clip_id'):
        return 'upload_url_failed'
    if not upload_to_blob(details['upload_url'], clip, 'video/mp4'):
        return 'upload_failed'
    observed = datetime.fromisoformat(event['observed_at'].replace('Z', '+00:00'))
    age = (datetime.now(timezone.utc) - observed).total_seconds()
    if age < -5 or age > 120:
        return 'expired'
    completion = post_json(config, '/clips/' + details['clip_id'] + '/complete', {
        'device_id': config.device_id, 'filename': clip.name, 'size_bytes': clip.stat().st_size,
        'blob_url': details['blob_url'], 'completed_at': datetime.now(timezone.utc).isoformat()})
    if completion is None:
        return 'completion_unknown'
    outcome = completion.get('whatsapp_alert')
    return {'sent': 'provider_accepted', 'partial_failed': 'partial_failure',
            'skipped_throttled': 'provider_throttled'}.get(outcome, 'not_sent')


class RuleAlertDispatcher:
    def __init__(self, config, queue_size=4, cooldown_seconds=300, max_age_seconds=120,
                 video_maker=make_snapshot_video, uploader=upload_rule_video, disabled_rules=()):
        if not isinstance(config, CloudUploadConfig) or not config.api_base_url.startswith('https://'):
            raise ValueError('HTTPS API and device credentials are required')
        if not config.device_id or not config.device_token or queue_size < 1 or cooldown_seconds < 1 or max_age_seconds < 1:
            raise ValueError('invalid alert dispatcher configuration')
        self._config, self._video_maker, self._uploader = config, video_maker, uploader
        self._queue = queue.Queue(maxsize=queue_size)
        self._cooldown, self._max_age = cooldown_seconds, max_age_seconds
        self._disabled_rules = frozenset(disabled_rules)
        self._last = {}
        self._lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name='rule-alert-dispatch', daemon=True)
        self._thread.start()

    def submit(self, event, image_path, metadata_path):
        key = (event['camera'], event['event_type'])
        with self._lock:
            if event['event_type'] in self._disabled_rules:
                return 'muted'
            now = time.monotonic()
            if self._closed:
                return 'not_queued'
            if key in self._last and now-self._last[key] < self._cooldown:
                return 'rate_limited'
            try:
                update_status(metadata_path, 'queued')
                self._queue.put_nowait((dict(event), Path(image_path), Path(metadata_path)))
            except queue.Full:
                return 'queue_full'
            self._last[key] = now
        return 'queued'

    def close(self, timeout=2):
        with self._lock: self._closed = True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self):
        while True:
            try: event, image, metadata = self._queue.get(timeout=.2)
            except queue.Empty:
                with self._lock:
                    if self._closed: return
                continue
            status = 'failed'
            try:
                observed = datetime.fromisoformat(event['observed_at'].replace('Z', '+00:00'))
                age = (datetime.now(timezone.utc)-observed).total_seconds()
                if age < -5 or age > self._max_age:
                    status = 'expired'
                else:
                    update_status(metadata, 'sending')
                    with tempfile.TemporaryDirectory(prefix='rule-alert-') as directory:
                        clip = Path(directory) / (event['event_id'] + '.mp4')
                        self._video_maker(image, clip)
                        status = self._uploader(self._config, event, clip)
            except Exception:
                logging.exception('Rule alert preparation or dispatch failed')
            finally:
                update_status(metadata, status)
                logging.info('RULE_WHATSAPP_DISPATCH event_id=%s status=%s', event['event_id'], status)
                self._queue.task_done()
