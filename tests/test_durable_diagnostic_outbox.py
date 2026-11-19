import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from urllib.error import HTTPError, URLError

from cloud_upload import CloudUploadConfig
from durable_diagnostic_outbox import DurableDiagnosticOutbox


def sample():
    return {'event_id': str(uuid.uuid4()), 'device_id': 'device-a', 'camera': 'front',
            'event_type': 'two_person_candidate', 'observed_at': '2026-11-18T13:00:00.000Z',
            'person_count': 2, 'source': 'pi'}


class Response:
    def __init__(self, status, event_id):
        self.status, self.event_id = status, event_id
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self, limit):
        return json.dumps({'event_id': self.event_id, 'status': 'created' if self.status == 201 else 'duplicate',
                           'diagnostic': True}).encode()[:limit]


class OutboxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / 'events.sqlite3'
        self.config = CloudUploadConfig('http://127.0.0.1:9000', 'device-a', 'secret-token')
    def tearDown(self):
        self.tmp.cleanup()

    def test_pending_restarts_with_identical_id_and_body(self):
        attempted = threading.Event()
        requests = []
        def fail(req, timeout):
            requests.append(req.data)
            raise URLError('ambiguous')
        out = DurableDiagnosticOutbox(self.config, self.db, lambda result: attempted.set(),
                                      opener=fail, retry_delay=5, max_retry_delay=5)
        item = sample()
        self.assertTrue(out.submit(item))
        self.assertTrue(attempted.wait(3))
        self.assertEqual(out.metrics()['pending'], 1)
        self.assertTrue(out.close(3))
        # Force next-attempt due to avoid test waiting; retains event UUID/body.
        with sqlite3.connect(self.db) as db:
            db.execute('UPDATE diagnostic_outbox SET next_attempt=0')
        done = threading.Event()
        results = []
        def ok(req, timeout):
            requests.append(req.data)
            return Response(200, json.loads(req.data)['event_id'])
        def callback(result): results.append(result); done.set()
        restarted = DurableDiagnosticOutbox(self.config, self.db, callback, opener=ok)
        try:
            self.assertTrue(done.wait(3))
            self.assertTrue(results[0].delivered)
            self.assertEqual(results[0].attempts, 2)
            self.assertEqual(requests[0], requests[1])
            self.assertEqual(restarted.metrics()['pending'], 0)
        finally:
            self.assertTrue(restarted.close(3))

    def test_permanent_failure_is_retained_and_bounds_capacity(self):
        done = threading.Event()
        def conflict(req, timeout): raise HTTPError(req.full_url, 409, 'conflict', {}, None)
        out = DurableDiagnosticOutbox(self.config, self.db, lambda _: done.set(), opener=conflict, max_events=1)
        try:
            self.assertTrue(out.submit(sample()))
            self.assertTrue(done.wait(3))
            self.assertEqual(out.metrics()['failed'], 1)
            self.assertFalse(out.submit(sample()))
            self.assertEqual(out.metrics()['rejected'], 1)
        finally:
            self.assertTrue(out.close(3))
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute('SELECT state,last_status FROM diagnostic_outbox').fetchall(), [('failed',409)])
        self.assertNotIn(b'secret-token', self.db.read_bytes())
        self.assertEqual(os.stat(self.db).st_mode & 0o777, 0o600)

    def test_single_owner_and_device_separation(self):
        out = DurableDiagnosticOutbox(self.config, self.db, opener=lambda req, timeout: (_ for _ in ()).throw(URLError('offline')))
        try:
            with self.assertRaises(RuntimeError): DurableDiagnosticOutbox(self.config, self.db)
            self.assertTrue(out.submit(sample()))
        finally:
            self.assertTrue(out.close(3))
        with self.assertRaises(ValueError):
            DurableDiagnosticOutbox(CloudUploadConfig('http://127.0.0.1:9000','another-device','secret'), self.db)

    def test_close_during_inflight_retains_ambiguous_record(self):
        entered, release = threading.Event(), threading.Event()
        def block(req, timeout):
            entered.set()
            release.wait(3)
            raise URLError('ambiguous')
        out = DurableDiagnosticOutbox(self.config, self.db, opener=block, retry_delay=1)
        self.assertTrue(out.submit(sample()))
        self.assertTrue(entered.wait(3))
        self.assertFalse(out.close(.01))
        release.set()
        self.assertTrue(out.close(3))
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM diagnostic_outbox').fetchone()[0], 1)

    def test_requires_https_off_loopback_and_rejects_duplicate(self):
        with self.assertRaises(ValueError):
            DurableDiagnosticOutbox(CloudUploadConfig('http://example.com', 'device-a', 'secret'), self.db)
        entered, release = threading.Event(), threading.Event()
        def block(req, timeout): entered.set(); release.wait(3); raise URLError('offline')
        out = DurableDiagnosticOutbox(self.config, self.db, opener=block)
        try:
            item = sample()
            self.assertTrue(out.submit(item))
            self.assertTrue(entered.wait(3))
            self.assertFalse(out.submit(item))
        finally:
            release.set()
            self.assertTrue(out.close(3))

    def test_committed_event_survives_abrupt_process_exit(self):
        item = sample()
        code = '''import json, os, sys
from urllib.error import URLError
from cloud_upload import CloudUploadConfig
from durable_diagnostic_outbox import DurableDiagnosticOutbox
def offline(req, timeout): raise URLError('offline')
sender = DurableDiagnosticOutbox(CloudUploadConfig('http://127.0.0.1:9000','device-a','secret-token'), sys.argv[1], opener=offline, retry_delay=60, max_retry_delay=60)
assert sender.submit(json.loads(sys.argv[2]))
os._exit(0)
'''
        proc = subprocess.run([sys.executable, '-c', code, str(self.db), json.dumps(item)],
                              timeout=10, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with sqlite3.connect(self.db) as db:
            row = db.execute('SELECT event_id,body,state FROM diagnostic_outbox').fetchone()
        self.assertEqual(row[0], item['event_id'])
        self.assertEqual(json.loads(row[1]), item)
        self.assertEqual(row[2], 'pending')


if __name__ == '__main__':
    unittest.main()
