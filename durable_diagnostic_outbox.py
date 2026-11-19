"""Opt-in durable metadata-only diagnostic outbox; it never sends alerts.

submit() validates and synchronously commits one small SQLite transaction before
returning True. It performs disk I/O and MUST NOT run on a capture thread. The
background worker transmits the same event UUID and body on retry. Accepted
records survive a normal process restart and, subject to filesystem and storage
hardware guarantees, abrupt shutdown. The SQLite database contains camera and
event metadata but never frames, bearer tokens or camera credentials.

Transient errors are retried with bounded exponential backoff. Permanent
failures remain in the database and count toward its configured capacity until
an operator handles them; no record is silently discarded to make room. This is
a diagnostic queue, not a durable notification delivery guarantee.
"""
import fcntl
import json
import logging
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, build_opener

from cloud_upload import CloudUploadConfig
from diagnostic_event_client import (
    ENDPOINT, DiagnosticDeliveryResult, _NoRedirect, _loopback, validate_event,
)


class DurableDiagnosticOutbox:
    """SQLite-persisted optional sender; one owner process per outbox file."""

    def __init__(self, config: CloudUploadConfig, database_path, on_result: Optional[Callable] = None,
                 *, max_events=1000, timeout=3.0, retry_delay=1.0,
                 max_retry_delay=60.0, opener=None):
        if (not isinstance(config, CloudUploadConfig) or not isinstance(config.device_id, str)
                or not isinstance(config.device_token, str) or not config.device_id or len(config.device_id) > 100
                or config.device_id != config.device_id.strip() or not config.device_token
                or any(c in config.device_id or c in config.device_token for c in ('\r', '\n'))):
            raise ValueError('device authentication is required')
        base = urlsplit(config.api_base_url)
        if base.scheme not in ('https', 'http') or not base.hostname or base.username or base.password or base.query or base.fragment:
            raise ValueError('invalid API base URL')
        if base.scheme != 'https' and not _loopback(base.hostname):
            raise ValueError('non-loopback API requires HTTPS')
        if type(max_events) is not int or max_events < 1 or timeout <= 0 or retry_delay <= 0 or max_retry_delay < retry_delay:
            raise ValueError('invalid capacity or retry settings')
        if on_result is not None and not callable(on_result):
            raise TypeError('on_result must be callable')
        self._path = Path(database_path).expanduser().absolute()
        if not self._path.parent.is_dir():
            raise ValueError('outbox parent directory must exist')
        self._url = urljoin(config.api_base_url.rstrip('/') + '/', ENDPOINT.lstrip('/'))
        self._device_id, self._token = config.device_id, config.device_token
        self._on_result, self._timeout = on_result, timeout
        self._max_events, self._retry_delay, self._max_retry_delay = max_events, retry_delay, max_retry_delay
        self._opener = opener or build_opener(_NoRedirect).open
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._closed = threading.Event()
        self._stats = {'accepted': 0, 'rejected': 0, 'delivered': 0, 'delivery_failures': 0}
        self._db = None
        self._lock_fd = None
        try:
            flags = os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0)
            self._lock_fd = os.open(str(self._path) + '.lock', flags, 0o600)
            os.fchmod(self._lock_fd, 0o600)
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, OSError) as exc:
                raise RuntimeError('outbox already in use') from exc
            # Create with restrictive permissions without truncating existing data.
            fd = os.open(str(self._path), flags, 0o600)
            try:
                os.fchmod(fd, 0o600)
            finally:
                os.close(fd)
            self._db = sqlite3.connect(str(self._path), timeout=.25, check_same_thread=False)
            self._db.execute('PRAGMA busy_timeout=250')
            self._db.execute('PRAGMA journal_mode=WAL')
            self._db.execute('PRAGMA synchronous=FULL')
            self._db.execute('''CREATE TABLE IF NOT EXISTS diagnostic_outbox (
                event_id TEXT PRIMARY KEY, device_id TEXT NOT NULL, body BLOB NOT NULL,
                state TEXT NOT NULL CHECK (state IN ('pending', 'failed')),
                attempts INTEGER NOT NULL DEFAULT 0, next_attempt REAL NOT NULL DEFAULT 0,
                created_at REAL NOT NULL, last_status INTEGER, last_error TEXT
            )''')
            self._db.execute('CREATE INDEX IF NOT EXISTS diagnostic_outbox_due ON diagnostic_outbox(state, next_attempt, created_at)')
            self._db.commit()
            wrong = self._db.execute('SELECT 1 FROM diagnostic_outbox WHERE device_id != ? LIMIT 1', (self._device_id,)).fetchone()
            if wrong:
                raise ValueError('outbox contains events for a different device')
            self._thread = threading.Thread(target=self._run, name='durable-diagnostic-outbox', daemon=True)
            self._thread.start()
        except Exception:
            self._release()
            raise

    @classmethod
    def from_environment(cls, database_path, on_result=None, **kwargs):
        config = CloudUploadConfig.from_environment()
        return None if config is None else cls(config, database_path, on_result, **kwargs)

    def submit(self, event):
        """Commit a metadata event; False indicates no new event was accepted.

        This performs local storage I/O; it is not appropriate on capture or
        latency-sensitive inference threads. A duplicate UUID is not accepted.
        """
        value = validate_event(event, self._device_id)
        body = json.dumps(value, separators=(',', ':'), ensure_ascii=True).encode('utf-8')
        with self._lock:
            if self._closed.is_set():
                self._stats['rejected'] += 1
                return False
            try:
                # Immediate transaction ensures capacity check and insert are atomic.
                self._db.execute('BEGIN IMMEDIATE')
                count = self._db.execute('SELECT count(*) FROM diagnostic_outbox').fetchone()[0]
                if count >= self._max_events:
                    self._db.rollback()
                    self._stats['rejected'] += 1
                    return False
                self._db.execute('INSERT INTO diagnostic_outbox(event_id, device_id, body, state, created_at) VALUES(?,?,?,\'pending\',?)',
                                 (value['event_id'], self._device_id, body, time.time()))
                self._db.commit()
            except sqlite3.IntegrityError:
                self._db.rollback()
                self._stats['rejected'] += 1
                return False
            except sqlite3.Error:
                self._db.rollback()
                self._stats['rejected'] += 1
                logging.exception('Diagnostic outbox persistence failed')
                return False
            self._stats['accepted'] += 1
        self._wake.set()
        return True

    def metrics(self):
        with self._lock:
            if self._db is None:
                return {**self._stats, 'closed': True}
            counts = dict(self._db.execute('SELECT state,count(*) FROM diagnostic_outbox GROUP BY state').fetchall())
            return {**self._stats, 'pending': counts.get('pending', 0), 'failed': counts.get('failed', 0),
                    'capacity': self._max_events, 'closed': self._closed.is_set()}

    def close(self, timeout=1.0):
        """Stop sender, retaining all unsent/failed records. Returns thread status."""
        self._closed.set()
        self._wake.set()
        if threading.current_thread() is self._thread:
            return False
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _release(self):
        with self._lock:
            if self._db is not None:
                try:
                    self._db.close()
                finally:
                    self._db = None
            if self._lock_fd is not None:
                try:
                    fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(self._lock_fd)
                    self._lock_fd = None

    def _send(self, event_id, body):
        try:
            request = Request(self._url, data=body, method='POST', headers={
                'Content-Type': 'application/json', 'Accept': 'application/json',
                'Authorization': 'Bearer ' + self._token, 'X-Device-ID': self._device_id,
            })
            with self._opener(request, timeout=self._timeout) as response:
                status = response.status
                if status in (200, 201):
                    payload = response.read(8193)
                    try:
                        data = json.loads(payload) if len(payload) <= 8192 else None
                    except (ValueError, UnicodeDecodeError):
                        data = None
                    expected = 'created' if status == 201 else 'duplicate'
                    if not isinstance(data, dict) or data.get('event_id') != event_id or data.get('status') != expected or data.get('diagnostic') is not True:
                        return status, 'invalid_response', True
                    return status, None, False
                return status, 'http_error', status == 429 or 500 <= status <= 599
        except HTTPError as exc:
            status = exc.code
            try:
                exc.close()
            except Exception:
                pass
            return status, 'http_error', status == 429 or 500 <= status <= 599
        except (URLError, TimeoutError, OSError):
            return None, 'network_error', True
        except Exception:
            # Exception text may include credentials or the full URL.
            return None, 'request_error', False

    def _run(self):
        try:
            while not self._closed.is_set():
                with self._lock:
                    row = self._db.execute("SELECT event_id,body,attempts FROM diagnostic_outbox WHERE state='pending' AND next_attempt <= ? ORDER BY created_at LIMIT 1", (time.time(),)).fetchone()
                if row is None:
                    self._wake.wait(1.0)
                    self._wake.clear()
                    continue
                event_id, body, prior_attempts = row
                status, error, retry = self._send(event_id, body)
                attempts = prior_attempts + 1
                delivered = error is None and status in (200, 201)
                # One transaction persists outcome. A crash before commit safely
                # causes a resend with the identical UUID/body on restart.
                with self._lock:
                    if delivered:
                        self._db.execute('DELETE FROM diagnostic_outbox WHERE event_id=?', (event_id,))
                    elif retry:
                        delay = min(self._max_retry_delay, self._retry_delay * (2 ** min(attempts-1, 16)))
                        self._db.execute("UPDATE diagnostic_outbox SET attempts=?,next_attempt=?,last_status=?,last_error=? WHERE event_id=?",
                                         (attempts, time.time()+delay, status, error, event_id))
                    else:
                        self._db.execute("UPDATE diagnostic_outbox SET state='failed',attempts=?,last_status=?,last_error=? WHERE event_id=?",
                                         (attempts, status, error, event_id))
                    self._db.commit()
                    self._stats['delivered' if delivered else 'delivery_failures'] += 1
                if self._on_result:
                    try:
                        self._on_result(DiagnosticDeliveryResult(event_id, delivered, attempts, status, error))
                    except Exception:
                        logging.exception('Diagnostic outbox result callback failed')
        except sqlite3.Error:
            # Retain the database for inspection rather than claiming delivery.
            logging.exception('Diagnostic outbox worker stopped after storage failure')
            self._closed.set()
        except Exception:
            logging.exception('Diagnostic outbox worker stopped unexpectedly')
            self._closed.set()
        finally:
            self._closed.set()
            self._release()
