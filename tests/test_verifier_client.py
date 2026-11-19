import importlib.util
import json
from pathlib import Path
import threading
import time
import unittest

spec = importlib.util.spec_from_file_location('verifier_client', Path(__file__).resolve().parents[1] / 'verifier_client.py')
module = importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name] = module
spec.loader.exec_module(module)
VerifierClient = module.VerifierClient


class Frame:
    def __init__(self, value):
        self.value = value
    def copy(self):
        return Frame(self.value)


class Response:
    def __init__(self, payload):
        self.payload = payload
    def __enter__(self):
        return self
    def __exit__(self, *_):
        pass
    def read(self, n):
        return self.payload[:n]


def payload(detections=None):
    return json.dumps({'detections': detections or [], 'image_size': [100, 100],
                       'inference_seconds': 0.1}).encode()


class ClientTests(unittest.TestCase):
    def test_auth_and_secure_defaults(self):
        with self.assertRaises(ValueError):
            VerifierClient('http://192.168.1.2:8000', 'key', lambda _: None)
        with self.assertRaises(ValueError):
            VerifierClient('https://user:pass@example.com', 'key', lambda _: None)
        with self.assertRaises(ValueError):
            VerifierClient('http://localhost:8000', '', lambda _: None)
        seen = []
        event = threading.Event()
        def opener(request, timeout):
            seen.append((request.get_header('Authorization'), request.data, timeout, request.full_url))
            return Response(payload())
        client = VerifierClient('http://127.0.0.1:8000', 'secret', lambda r: event.set(),
                                encoder=lambda f, q: b'jpeg', opener=opener)
        self.addCleanup(client.close, 1)
        self.assertTrue(client.register('camera'))
        self.assertTrue(client.submit('camera', Frame(1)))
        self.assertTrue(event.wait(2))
        self.assertEqual(seen, [('Bearer secret', b'jpeg', 3.0, 'http://127.0.0.1:8000/v1/detect')])

    def test_failure_and_malformed_response_are_reported(self):
        event = threading.Event()
        seen = []
        def callback(result):
            seen.append(result)
            event.set()
        client = VerifierClient('http://localhost', 'secret', callback,
                                encoder=lambda f, q: b'jpeg',
                                opener=lambda req, timeout: Response(b'{"detections": "bad"}'))
        self.addCleanup(client.close, 1)
        client.register('camera')
        client.submit('camera', Frame(1))
        self.assertTrue(event.wait(2))
        self.assertEqual(seen[0].error, 'ValueError')
        self.assertIsNone(seen[0].response)
        self.assertEqual(client.metrics()['cameras']['camera']['errors'], 1)

    def test_latest_queue_and_unregister_suppresses_result(self):
        started = threading.Event()
        release = threading.Event()
        first = threading.Event()
        outcomes = []
        def opener(request, timeout):
            started.set()
            release.wait(2)
            return Response(payload())
        client = VerifierClient('http://localhost', 'secret', lambda r: (outcomes.append(r), first.set()),
                                encoder=lambda f, q: bytes([f.value]), opener=opener)
        self.addCleanup(client.close, 1)
        client.register('a'); client.register('b')
        self.assertTrue(client.submit('a', Frame(1)))
        self.assertTrue(started.wait(2))
        client.submit('b', Frame(2)); client.submit('b', Frame(3))
        self.assertEqual(client.metrics()['cameras']['b']['replaced'], 1)
        client.unregister('a')
        release.set()
        self.assertTrue(first.wait(2))
        self.assertEqual([r.camera_id for r in outcomes], ['b'])

    def test_invalid_response_and_expired_frame(self):
        bad = {'detections': [{'xyxy': [0, 0, 1000, 4], 'confidence': 0.9}],
               'image_size': [100, 100], 'inference_seconds': 1}
        self.assertFalse(module._valid_response(bad))
        self.assertFalse(module._valid_response({'detections': [], 'image_size': [True, 100], 'inference_seconds': 0.1}))
        client = VerifierClient('http://localhost', 'secret', lambda _: None,
                                encoder=lambda f, q: b'jpeg', opener=lambda req, timeout: Response(payload()))
        self.addCleanup(client.close, 1)
        client.register('camera')
        self.assertFalse(client.submit('camera', Frame(1), captured_at=time.monotonic() - 100))
        self.assertEqual(client.metrics()['cameras']['camera']['expired'], 1)


if __name__ == '__main__':
    unittest.main()
