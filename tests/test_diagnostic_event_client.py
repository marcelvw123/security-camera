import json
import threading
import unittest
import uuid
from urllib.error import HTTPError, URLError

from cloud_upload import CloudUploadConfig
from diagnostic_event_client import DiagnosticEventSender, validate_event


def event(**changes):
    base = {'event_id': str(uuid.uuid4()), 'device_id': 'device-a', 'camera': 'front gate',
            'event_type': 'two_person_candidate', 'observed_at': '2026-11-18T13:00:00Z',
            'person_count': 2, 'source': 'pi'}
    base.update(changes)
    return base


class Response:
    def __init__(self, status, event_id): self.status, self.event_id = status, event_id
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self, limit):
        return json.dumps({'event_id': self.event_id, 'status': 'created' if self.status == 201 else 'duplicate', 'diagnostic': True}).encode()[:limit]


class SenderTests(unittest.TestCase):
    def setUp(self):
        self.config = CloudUploadConfig('http://127.0.0.1:8080', 'device-a', 'secret-token')

    def test_validate_device_timestamp_and_count(self):
        self.assertEqual(validate_event(event(), 'device-a')['device_id'], 'device-a')
        for invalid in (event(device_id='different'), event(observed_at='2026-11-18T12:00:00'),
                        event(observed_at='2026-11-18T12:00:00.123456Z'), event(camera=' front '),
                        event(person_count=True), event(person_count=1), event(source='unknown')):
            with self.assertRaises(ValueError): validate_event(invalid, 'device-a')
        with self.assertRaises(ValueError):
            DiagnosticEventSender(CloudUploadConfig('http://example.com', 'a', 'token'))

    def test_retries_same_id_and_body_after_ambiguous_failure(self):
        done = threading.Event()
        requests, results = [], []
        def open_fake(req, timeout):
            requests.append((req.data, dict(req.header_items()), timeout))
            if len(requests) == 1: raise URLError('ambiguous')
            return Response(200, json.loads(req.data)['event_id'])
        def callback(result): results.append(result); done.set()
        sender = DiagnosticEventSender(self.config, callback, opener=open_fake, retry_delay=0.01)
        try:
            sample = event()
            self.assertTrue(sender.submit(sample))
            self.assertTrue(done.wait(2))
            self.assertEqual(len(requests), 2)
            self.assertEqual(requests[0][0], requests[1][0])
            self.assertEqual(json.loads(requests[0][0])['event_id'], sample['event_id'])
            self.assertEqual(requests[0][1]['Authorization'], 'Bearer secret-token')
            self.assertEqual(requests[0][1]['X-device-id'], 'device-a')
            self.assertTrue(results[0].delivered)
            self.assertEqual(results[0].attempts, 2)
            self.assertEqual(sender.metrics()['delivered'], 1)
        finally:
            sender.close()

    def test_conflict_does_not_retry(self):
        done = threading.Event()
        results, calls = [], []
        def open_fake(req, timeout):
            calls.append(1)
            raise HTTPError(req.full_url, 409, 'conflict', {}, None)
        def callback(result): results.append(result); done.set()
        sender = DiagnosticEventSender(self.config, callback, opener=open_fake, retry_delay=0)
        try:
            self.assertTrue(sender.submit(event()))
            self.assertTrue(done.wait(2))
            self.assertEqual(len(calls), 1)
            self.assertFalse(results[0].delivered)
            self.assertEqual(results[0].status, 409)
        finally:
            sender.close()

    def test_invalid_success_response_retries_with_same_event(self):
        done = threading.Event()
        requests, results = [], []
        def open_fake(req, timeout):
            requests.append(req.data)
            return Response(200, str(uuid.uuid4()) if len(requests) == 1 else json.loads(req.data)['event_id'])
        def callback(result): results.append(result); done.set()
        sender = DiagnosticEventSender(self.config, callback, opener=open_fake, retry_delay=0)
        try:
            self.assertTrue(sender.submit(event()))
            self.assertTrue(done.wait(2))
            self.assertEqual(requests[0], requests[1])
            self.assertTrue(results[0].delivered)
            self.assertEqual(results[0].attempts, 2)
        finally:
            sender.close()

    def test_full_queue_and_duplicate_never_block_submit(self):
        entered, release = threading.Event(), threading.Event()
        def open_fake(req, timeout): entered.set(); release.wait(2); return Response(201, json.loads(req.data)['event_id'])
        sender = DiagnosticEventSender(self.config, opener=open_fake, queue_size=1)
        sample = event()
        try:
            self.assertTrue(sender.submit(sample)); self.assertTrue(entered.wait(2))
            self.assertFalse(sender.submit(sample))
            self.assertTrue(sender.submit(event()))
            self.assertFalse(sender.submit(event()))
            self.assertEqual(sender.metrics()['rejected'], 2)
        finally:
            release.set(); sender.close(2)


if __name__ == '__main__':
    unittest.main()
