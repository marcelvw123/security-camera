"""Local experimental person detector service; never sends security alerts.

Only load a YOLOv5 checkpoint from a trusted source: .pt checkpoints can run
arbitrary Python code. Requests are unencrypted HTTP; remote use requires
explicit opt-in and an authenticated, encrypted network tunnel.
"""
import argparse
import hashlib
import hmac
import io
import ipaddress
import json
import logging
import math
import os
import shutil
import socket
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_BYTES = 2 * 1024 * 1024
MAX_PIXELS = 3840 * 2160
SOCKET_TIMEOUT_SECONDS = 5


def is_loopback(host):
    if host.lower() == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class LegacyPersonDetector:
    def __init__(self, weights, confidence=0.25, image_size=640, threads=2):
        # Legacy checkpoint output must use the matching vendored YOLOv5
        # letterboxing and NMS, not Ultralytics' modern prediction wrapper.
        import sys
        vendor = Path(__file__).resolve().parent / 'vendor' / 'LLVIP' / 'yolov5'
        if not vendor.is_dir():
            raise FileNotFoundError('Missing vendor/LLVIP/yolov5')
        sys.path.insert(0, str(vendor))
        import torch
        from ultralytics import YOLO
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_coords
        weights = Path(weights).resolve()
        if not weights.is_file():
            raise FileNotFoundError('Model file not found')
        self.model_filename = weights.name
        digest = hashlib.sha256()
        with weights.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
        self.model_sha256 = digest.hexdigest()
        torch.set_num_threads(threads)
        # A neutral local filename prevents automatic model-name rewriting.
        with tempfile.TemporaryDirectory(prefix='camera_verifier_model_') as directory:
            neutral = Path(directory) / 'camera_legacy.pt'
            shutil.copyfile(weights, neutral)
            self.model = YOLO(str(neutral)).model.eval()
        self.torch = torch
        self.letterbox = letterbox
        self.nms = non_max_suppression
        self.scale_coords = scale_coords
        self.confidence = confidence
        self.image_size = image_size

    def detect(self, image):
        import numpy as np
        image_data = self.letterbox(image, self.image_size, stride=32, auto=False)[0]
        image_data = np.ascontiguousarray(image_data[:, :, ::-1].transpose(2, 0, 1))
        tensor = self.torch.from_numpy(image_data).float().unsqueeze(0) / 255
        with self.torch.inference_mode():
            raw = self.model(tensor)[0]
            results = self.nms(raw, self.confidence, 0.45, classes=[0])[0]
            self.scale_coords(tensor.shape[2:], results[:, :4], image.shape)
        return [{'xyxy': [round(float(v), 2) for v in row[:4]],
                 'confidence': round(float(row[4]), 4)} for row in results]


def decode_jpeg(data):
    from PIL import Image, UnidentifiedImageError
    import cv2
    import numpy as np
    try:
        with Image.open(io.BytesIO(data)) as image:
            if (image.format != 'JPEG' or image.width <= 0 or image.height <= 0
                    or max(image.width, image.height) > 3840
                    or image.width * image.height > MAX_PIXELS):
                raise ValueError('Unsupported JPEG dimensions or format')
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Invalid JPEG') from exc
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[0] * frame.shape[1] > MAX_PIXELS:
        raise ValueError('Invalid JPEG')
    return frame


class VerifierServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 4

    def __init__(self, address, detector, token=None):
        self.detector = detector
        self.token = token
        self.inference_lock = threading.Lock()
        self.connections = threading.BoundedSemaphore(2)
        super().__init__(address, VerifierHandler)

    def get_request(self):
        conn, address = super().get_request()
        conn.settimeout(SOCKET_TIMEOUT_SECONDS)
        return conn, address

    def process_request(self, request, client_address):
        if not self.connections.acquire(blocking=False):
            try:
                request.sendall(b'HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()


class VerifierHandler(BaseHTTPRequestHandler):
    server_version = 'CameraVerifier/1.0'
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        # Do not log image data, authorization headers, or request URLs.
        logging.debug('Verifier request completed')

    def respond(self, code, obj):
        data = json.dumps(obj, separators=(',', ':')).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def authorized(self):
        token = self.server.token
        if token is None:
            return True
        header = self.headers.get('Authorization', '')
        return hmac.compare_digest(header.encode('utf-8'), ('Bearer ' + token).encode('utf-8'))

    def do_GET(self):
        if not self.authorized():
            return self.respond(401, {'error': 'unauthorized'})
        if self.path != '/health':
            return self.respond(404, {'error': 'not_found'})
        self.respond(200, {'ready': True})

    def do_POST(self):
        if not self.authorized():
            return self.respond(401, {'error': 'unauthorized'})
        if self.path != '/v1/detect':
            return self.respond(404, {'error': 'not_found'})
        if self.headers.get('Transfer-Encoding'):
            return self.respond(400, {'error': 'transfer_encoding_not_supported'})
        if self.headers.get_content_type() != 'image/jpeg':
            return self.respond(415, {'error': 'expected_jpeg'})
        lengths = self.headers.get_all('Content-Length', [])
        if len(lengths) != 1 or not lengths[0].isdigit():
            return self.respond(411, {'error': 'content_length_required'})
        size = int(lengths[0])
        if not 0 < size <= MAX_BYTES:
            return self.respond(413, {'error': 'image_size_limit'})
        if not self.server.inference_lock.acquire(blocking=False):
            return self.respond(503, {'error': 'busy'})
        try:
            try:
                data = self.rfile.read(size)
            except (socket.timeout, TimeoutError):
                return self.respond(408, {'error': 'request_timeout'})
            if len(data) != size:
                return self.respond(400, {'error': 'incomplete_image'})
            try:
                image = decode_jpeg(data)
            except ValueError:
                return self.respond(400, {'error': 'invalid_image'})
            start = time.monotonic()
            try:
                boxes = self.server.detector.detect(image)
                for box in boxes:
                    xyxy = box['xyxy']
                    confidence = box['confidence']
                    if (len(xyxy) != 4 or not all(math.isfinite(v) for v in xyxy)
                            or not math.isfinite(confidence) or not 0 <= confidence <= 1
                            or not 0 <= xyxy[0] < xyxy[2] <= image.shape[1]
                            or not 0 <= xyxy[1] < xyxy[3] <= image.shape[0]):
                        raise ValueError('Detector returned invalid coordinates or confidence')
            except Exception:
                logging.exception('Verifier inference failed')
                return self.respond(500, {'error': 'inference_failed'})
            self.respond(200, {'detections': boxes, 'image_size': [image.shape[1], image.shape[0]],
                               'inference_seconds': round(time.monotonic() - start, 4),
                               'model': getattr(self.server.detector, 'model_filename', None),
                               'model_sha256': getattr(self.server.detector, 'model_sha256', None)})
        finally:
            self.server.inference_lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True, help='Trusted local legacy YOLOv5 checkpoint')
    parser.add_argument('--bind', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--confidence', type=float, default=0.25)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--allow-insecure-network', action='store_true', help='Explicitly allow non-loopback HTTP; use an encrypted tunnel')
    args = parser.parse_args()
    token = os.getenv('MAC_VERIFIER_TOKEN') or None
    if not is_loopback(args.bind) and (not token or not args.allow_insecure_network):
        parser.error('Non-loopback binding requires MAC_VERIFIER_TOKEN and --allow-insecure-network; use an encrypted tunnel')
    if not 0 <= args.confidence <= 1 or not 1 <= args.threads <= 16 or not 1 <= args.port <= 65535:
        parser.error('Invalid confidence, thread count, or port')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logging.info('Loading trusted local legacy detector; this may take time')
    detector = LegacyPersonDetector(args.weights, confidence=args.confidence, threads=args.threads)
    server = VerifierServer((args.bind, args.port), detector, token)
    logging.info('Diagnostic verifier listening on %s:%s; no alerts will be sent', args.bind, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
