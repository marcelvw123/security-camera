"""Keep a fresh main-stream sample for substream-triggered inference."""
from detector_geometry import capture_sar
from datetime import datetime, timezone
import logging
import re
from threading import Event, Thread
import time
from urllib.parse import urlsplit, urlunsplit


def paired_main_stream(rtsp_url, selected_channels=None):
    parsed = urlsplit(rtsp_url)
    match = re.fullmatch(r'(/Streaming/Channels/)([1-9]\d*02)', parsed.path, re.IGNORECASE)
    if not match or (selected_channels is not None and match[2] not in selected_channels):
        return None
    return urlunsplit(parsed._replace(path=match[1] + match[2][:-2] + '01'))


class MainStreamFrames:
    def __init__(self, open_capture, label):
        self.open_capture = open_capture
        self.label = label
        self.stop_event = Event()
        self.latest = None
        self.last_taken = None
        self.thread = Thread(target=self._run, name='main-stream-sampler', daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            capture = None
            try:
                capture = self.open_capture()
                first_frame = True
                while not self.stop_event.is_set():
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        break
                    self.latest = (time.monotonic(), datetime.now(timezone.utc).isoformat(), frame, capture_sar(capture))
                    if first_frame:
                        logging.info('Main-stream sampler ready camera=%s resolution=%sx%s',
                                     self.label, frame.shape[1], frame.shape[0])
                        first_frame = False
            except (OSError, RuntimeError, ValueError):
                logging.warning('Main-stream sampler failed for %s; retrying', self.label)
            finally:
                self.latest = None
                if capture is not None:
                    capture.release()
            self.stop_event.wait(2)

    def sample_for_motion(self, now):
        """Return a fresh unused sample and whether the main stream is available."""
        sample = self.latest
        if sample is None or not 0 <= now - sample[0] <= 1.25:
            return None, False
        if sample[0] == self.last_taken:
            return None, True
        self.last_taken = sample[0]
        return sample, True

    def stop(self):
        self.stop_event.set()
