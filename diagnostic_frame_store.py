"""Bounded, local-only storage of images for diagnostic candidates."""
import logging
import json
import os
from pathlib import Path
import queue
import re
import threading
from diagnostic_scenarios import distinct_boxes


class DiagnosticFrameStore:
    def __init__(self, folder, queue_size=8, max_images=500, on_rule_saved=None):
        if queue_size < 1 or max_images < 1:
            raise ValueError('invalid diagnostic frame storage limits')
        self._folder = Path(folder)
        self._queue = queue.Queue(maxsize=queue_size)
        self._max_images = max_images
        self._on_rule_saved = on_rule_saved
        self._closed = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name='diagnostic-frame-store', daemon=True)
        self._thread.start()

    def submit(self, candidate, frame, boxes):
        if frame is None:
            return False
        try:
            snapshot = frame.copy()
            value = dict(candidate)
            copied_boxes = [{'xyxy': list(box['xyxy']), 'confidence': float(box['confidence']),
                             'class_name': box.get('class_name', 'person')} for box in boxes]
            with self._lock:
                if self._closed:
                    return False
                self._queue.put_nowait((value, snapshot, copied_boxes))
            return True
        except queue.Full:
            logging.warning('Diagnostic frame queue full; candidate image not saved')
        except Exception:
            logging.exception('Diagnostic candidate frame could not be queued')
        return False

    def close(self, timeout=2):
        with self._lock:
            self._closed = True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self):
        while True:
            try:
                item = self._queue.get(timeout=.2)
            except queue.Empty:
                with self._lock:
                    if self._closed:
                        return
                continue
            try:
                self._save(*item)
            except Exception:
                logging.exception('Diagnostic candidate image could not be saved')
            finally:
                self._queue.task_done()

    def _save(self, candidate, frame, boxes):
        import cv2
        self._folder.mkdir(parents=True, exist_ok=True)
        if sum(1 for _ in self._folder.glob('candidate_*.jpg')) >= self._max_images:
            logging.warning('Diagnostic image limit reached; new candidate image not saved')
            return
        for class_name in {box['class_name'] for box in boxes}:
          for box in distinct_boxes([item for item in boxes if item['class_name'] == class_name]):
            x1, y1, x2, y2 = (int(v) for v in box['xyxy'])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{class_name} {box['confidence']:.2f}", (max(0, x1), max(20, y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
        label = re.sub(r'[^A-Za-z0-9_-]+', '_', candidate['camera']).strip('_')[:40] or 'camera'
        source = candidate['source'] if candidate['source'] in ('pi', 'mac') else 'unknown'
        stamp = re.sub(r'[^0-9]', '', candidate['observed_at'])[:17]
        event_id = re.sub(r'[^0-9a-f-]', '', candidate['event_id'].lower())
        rule = re.sub(r'[^a-z0-9_]+', '', candidate.get('event_type', 'candidate').lower())[:40]
        name = f'candidate_{stamp}_{label}_{source}_{rule}_{event_id}.jpg'
        ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError('JPEG encoding failed')
        fd = os.open(self._folder / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'wb') as output:
            output.write(encoded.tobytes())
        if candidate.get('rule_label'):
            meta_path = self._folder / (name[:-4] + '.json')
            fd = os.open(meta_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as output:
                json.dump({**candidate, 'image_name': name, 'whatsapp_status': 'not_configured'}, output)
            if self._on_rule_saved:
                status = self._on_rule_saved(candidate, self._folder / name, meta_path)
                if status != 'queued':
                    from rule_alert_dispatcher import update_status
                    update_status(meta_path, status)
        logging.info('DIAGNOSTIC_CANDIDATE_FRAME_SAVED event_id=%s filename=%s', candidate['event_id'], name)
