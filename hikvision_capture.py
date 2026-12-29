"""Capture decrypted Hikvision H.264 through a local, per-camera helper."""
import json
import os
import select
import shutil
import subprocess
import time
from pathlib import Path
import cv2
import numpy as np

def bridge_sar(image):
    """FFmpeg's MJPEG encoder writes the SAR numerator and denominator into APP0."""
    if (len(image) >= 20 and image[:11] == bytes.fromhex('ffd8ffe000104a46494600')
            and image[13] == 0):
        return int.from_bytes(image[14:16], 'big'), int.from_bytes(image[16:18], 'big')
    return 0, 0


class HikvisionCapture:
    sar = (0, 0)

    def __init__(self, url, verification_code, timeout=10, sample_fps=None):
        node = os.environ.get('HIKVISION_NODE_BINARY') or shutil.which('node') or shutil.which('nodejs') or str(Path.home() / '.local/share/securitycamera/node/bin/node')
        if not node:
            raise RuntimeError('Node.js is required for encrypted Hikvision cameras')
        self.timeout = timeout
        self.buffer = bytearray()
        self.process = subprocess.Popen([node, str(Path(__file__).parent / 'hikvision' / 'bridge.js')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        try:
            self.process.stdin.write((json.dumps({'url':url, 'verification_code':verification_code, 'sample_fps':sample_fps})+'\n').encode())
            self.process.stdin.close()
        except Exception:
            self.release()
            raise

    def get(self, prop):
        if prop == cv2.CAP_PROP_SAR_NUM:
            return self.sar[0]
        if prop == cv2.CAP_PROP_SAR_DEN:
            return self.sar[1]
        return 0.0  # the existing recording path uses its normal fallback FPS

    def read(self):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            start = self.buffer.find(b'\xff\xd8')
            if start >= 0:
                end = self.buffer.find(b'\xff\xd9', start+2)
                if end >= 0:
                    image = bytes(self.buffer[start:end+2]); del self.buffer[:end+2]
                    frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        # Let recorders queue this exact image without re-encoding it.
                        self.last_jpeg = image
                        return True, frame
                    continue
                if start: del self.buffer[:start]
            elif len(self.buffer) > 2:
                del self.buffer[:-2]
            if len(self.buffer) > 16*1024*1024: return False, None
            ready, _, _ = select.select([self.process.stdout], [], [], max(0, deadline-time.monotonic()))
            if not ready: return False, None
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk: return False, None
            self.buffer.extend(chunk)
        return False, None

    def release(self):
        if self.process.poll() is None:
            self.process.terminate()
            try: self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill(); self.process.wait(timeout=2)
        self.process.stdout.close()
