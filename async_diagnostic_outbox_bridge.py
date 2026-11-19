"""Nonblocking, bounded ingress for the optional durable diagnostic outbox.

submit() only accepts an event into memory. It does NOT mean the event has
reached SQLite: a crash, power failure, or forced termination before the writer
commits can lose it. Persistence is reported asynchronously via on_persisted;
only a successful report or the durable outbox's own metrics demonstrates that
a local commit succeeded. This bridge stores no images and sends no alerts.

The caller owns the durable outbox and must close this bridge first, wait for a
successful close, and then close the outbox. A timed-out close cannot guarantee
that the ingress queue has drained.
"""
from dataclasses import dataclass
import logging
import queue
import threading
from typing import Callable, Optional

from diagnostic_event_client import validate_event


@dataclass(frozen=True)
class DiagnosticAdmissionResult:
    event_id: str
    persisted: bool
    error: Optional[str] = None


class AsyncDiagnosticOutboxBridge:
    """Copy and queue candidate metadata; commit off the calling thread."""

    def __init__(self, outbox, device_id: str, on_persisted: Optional[Callable] = None, *, queue_size=32):
        if not callable(getattr(outbox, 'submit', None)):
            raise TypeError('outbox must expose submit(event)')
        if not isinstance(device_id, str) or not device_id or device_id != device_id.strip() or len(device_id) > 100:
            raise ValueError('valid device_id required')
        if type(queue_size) is not int or queue_size < 1:
            raise ValueError('queue_size must be a positive integer')
        if on_persisted is not None and not callable(on_persisted):
            raise TypeError('on_persisted must be callable')
        self._outbox, self._device_id, self._on_persisted = outbox, device_id, on_persisted
        self._queue = queue.Queue(maxsize=queue_size)
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._pending_ids = set()
        self._stats = {'accepted_volatile': 0, 'rejected': 0, 'persisted': 0, 'persistence_failed': 0}
        self._thread = threading.Thread(target=self._run, name='diagnostic-outbox-ingress', daemon=True)
        self._thread.start()

    def submit(self, candidate):
        """Enqueue metadata without disk or network I/O; True is not durability."""
        if not isinstance(candidate, dict):
            raise ValueError('candidate must be an event dictionary')
        if 'device_id' in candidate and candidate['device_id'] != self._device_id:
            raise ValueError('candidate device does not match configured device')
        event = validate_event({**candidate, 'device_id': self._device_id}, self._device_id)
        event_id = event['event_id']
        with self._lock:
            if self._closed.is_set() or event_id in self._pending_ids:
                self._stats['rejected'] += 1
                return False
            try:
                self._queue.put_nowait(event)
            except queue.Full:
                self._stats['rejected'] += 1
                return False
            self._pending_ids.add(event_id)
            self._stats['accepted_volatile'] += 1
        return True

    def metrics(self):
        with self._lock:
            return {**self._stats, 'pending_volatile': len(self._pending_ids), 'closed': self._closed.is_set()}

    def close(self, timeout=1.0):
        """Stop accepting; attempt to persist queued items, returning drain status."""
        with self._lock:
            self._closed.set()
        if threading.current_thread() is self._thread:
            return False
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self):
        while True:
            try:
                event = self._queue.get(timeout=.1)
            except queue.Empty:
                if self._closed.is_set():
                    return
                continue
            persisted = False
            error = None
            try:
                persisted = bool(self._outbox.submit(event))
                if not persisted:
                    error = 'outbox_rejected'
            except Exception:
                # Do not log exception text: a custom outbox may include secrets.
                error = 'outbox_error'
            event_id = event['event_id']
            with self._lock:
                self._pending_ids.discard(event_id)
                self._stats['persisted' if persisted else 'persistence_failed'] += 1
            self._queue.task_done()
            if not persisted:
                logging.warning('Diagnostic candidate was not persisted: event_id=%s reason=%s', event_id, error)
            if self._on_persisted is not None:
                try:
                    self._on_persisted(DiagnosticAdmissionResult(event_id, persisted, error))
                except Exception:
                    logging.exception('Diagnostic outbox admission callback failed')
