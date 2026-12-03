"""Rolling local archive of lossless detector inputs."""
import fcntl
import json
import logging
import queue
import re
import threading
import time
from pathlib import Path

import cv2


class AnalyzedFrames:
    limit = 500

    def __init__(self, directory):
        self.directory = Path(directory)
        self.pending = queue.Queue(maxsize=1)
        threading.Thread(target=self._run, name='analyzed-frame-writer', daemon=True).start()

    def submit(self, camera, frame_id, frame, result):
        # The detector owns this frame copy. Its pixels are read-only after inference.
        self.pending.put((camera, frame_id, frame, result))

    def _run(self):
        while True:
            sample = self.pending.get()
            try:
                self._save(*sample)
            except Exception:
                logging.exception('Could not archive analyzed frame %s', sample[1])
            finally:
                self.pending.task_done()

    def _save(self, camera, frame_id, frame, result):
        self.directory.mkdir(parents=True, exist_ok=True)
        camera_name = re.sub(r'[^A-Za-z0-9_-]', '_', str(camera))[:64]
        with (self.directory / '.writer.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            temporary = self.directory / '.writing.png'
            metadata = self.directory / '.writing.json'
            try:
                metadata.write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
                if not cv2.imwrite(str(temporary), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError('PNG encoder failed')
                images = sorted(self.directory.glob('frame_*.png'))
                for oldest in images[:max(0, len(images) - self.limit + 1)]:
                    oldest.unlink()
                    oldest.with_suffix('.json').unlink(missing_ok=True)
                target = f'frame_{time.time_ns():020d}_{camera_name}_{frame_id}.png'
                target = self.directory / target
                metadata.replace(target.with_suffix('.json'))
                try:
                    temporary.replace(target)
                except OSError:
                    target.with_suffix('.json').unlink(missing_ok=True)
                    raise
            finally:
                temporary.unlink(missing_ok=True)
                metadata.unlink(missing_ok=True)
