import threading
import time
import sqlite3
import tempfile
import unittest
import uuid
from pathlib import Path
from urllib.error import URLError
from async_diagnostic_outbox_bridge import AsyncDiagnosticOutboxBridge
from cloud_upload import CloudUploadConfig
from durable_diagnostic_outbox import DurableDiagnosticOutbox


def candidate(**changes):
    value = {'event_id': str(uuid.uuid4()), 'camera': 'gate', 'event_type': 'two_person_candidate',
             'observed_at': '2026-11-18T13:00:00.000Z', 'person_count': 2, 'source': 'pi'}
    value.update(changes)
    return value


class BlockedOutbox:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.events = []
    def submit(self, event):
        self.started.set()
        self.release.wait(3)
        self.events.append(event)
        return True


class BridgeTests(unittest.TestCase):
    def test_nonblocking_bounded_ingress_and_drain(self):
        outbox = BlockedOutbox()
        received = []
        bridge = AsyncDiagnosticOutboxBridge(outbox, 'device-a', received.append, queue_size=1)
        first, second = candidate(), candidate()
        try:
            start = time.monotonic()
            self.assertTrue(bridge.submit(first))
            self.assertLess(time.monotonic()-start, .2)
            self.assertTrue(outbox.started.wait(2))
            self.assertFalse(bridge.submit(first))
            self.assertTrue(bridge.submit(second))
            self.assertFalse(bridge.submit(candidate()))
            self.assertFalse(bridge.close(.01))
            self.assertFalse(bridge.submit(candidate()))
            # Value mutation after submission must not change queued metadata.
            second['camera'] = 'changed'
        finally:
            outbox.release.set()
            self.assertTrue(bridge.close(3))
        self.assertEqual([event['camera'] for event in outbox.events], ['gate', 'gate'])
        self.assertTrue(all(event['device_id']=='device-a' for event in outbox.events))
        self.assertEqual(len(received), 2)
        self.assertTrue(all(result.persisted for result in received))
        self.assertEqual(bridge.metrics()['persisted'], 2)
        self.assertEqual(bridge.metrics()['rejected'], 3)

    def test_rejected_persistence_is_reported(self):
        class Rejecting:
            def submit(self, event): return False
        done = threading.Event()
        observed = []
        def callback(result): observed.append(result); done.set()
        bridge = AsyncDiagnosticOutboxBridge(Rejecting(), 'device-a', callback)
        try:
            self.assertTrue(bridge.submit(candidate()))
            self.assertTrue(done.wait(2))
            self.assertFalse(observed[0].persisted)
            self.assertEqual(observed[0].error, 'outbox_rejected')
            self.assertEqual(bridge.metrics()['persistence_failed'], 1)
        finally:
            self.assertTrue(bridge.close(2))

    def test_exception_does_not_kill_worker_or_leak_message(self):
        class Throwing:
            def submit(self, event): raise RuntimeError('secret')
        done = threading.Event()
        observed = []
        def callback(result): observed.append(result); done.set()
        bridge = AsyncDiagnosticOutboxBridge(Throwing(), 'device-a', callback)
        try:
            self.assertTrue(bridge.submit(candidate()))
            self.assertTrue(done.wait(2))
            self.assertEqual(observed[0].error, 'outbox_error')
        finally:
            self.assertTrue(bridge.close(2))

    def test_rejects_wrong_device_and_extra_data(self):
        class Sink:
            def submit(self, event): return True
        bridge = AsyncDiagnosticOutboxBridge(Sink(), 'device-a')
        try:
            with self.assertRaises(ValueError): bridge.submit(candidate(device_id='device-b'))
            with self.assertRaises(ValueError): bridge.submit(candidate(image='not allowed'))
        finally:
            self.assertTrue(bridge.close(2))

    def test_bridge_persists_candidate_in_real_outbox(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / 'diagnostic.sqlite'
            config = CloudUploadConfig('http://127.0.0.1:9000', 'device-a', 'token')
            def offline(req, timeout): raise URLError('offline')
            outbox = DurableDiagnosticOutbox(config, database, opener=offline, retry_delay=60, max_retry_delay=60)
            done, results = threading.Event(), []
            def callback(result): results.append(result); done.set()
            bridge = AsyncDiagnosticOutboxBridge(outbox, 'device-a', callback)
            item = candidate()
            try:
                self.assertTrue(bridge.submit(item))
                self.assertTrue(done.wait(3))
                self.assertTrue(results[0].persisted)
            finally:
                self.assertTrue(bridge.close(3))
                self.assertTrue(outbox.close(3))
            with sqlite3.connect(database) as db:
                self.assertEqual(db.execute('SELECT event_id,state FROM diagnostic_outbox').fetchone(),
                                 (item['event_id'], 'pending'))


if __name__ == '__main__':
    unittest.main()
