"""Bounded, opt-in delivery of diagnostic events; this module sends no alerts.

Events are held only in memory. A crash, shutdown, exhausted retries or a full
queue can lose them. Each event retains its UUID and identical serialized body
on retry, allowing the API to deduplicate an ambiguous network failure.
"""
import ipaddress
import json
import logging
import queue
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from cloud_upload import CloudUploadConfig

ENDPOINT = '/diagnostic-events'
EVENT_FIELDS = frozenset({'event_id', 'device_id', 'camera', 'event_type', 'observed_at', 'person_count', 'source'})
_TIMESTAMP = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?(?:Z|[+-]\d{2}:\d{2})$')


@dataclass(frozen=True)
class DiagnosticDeliveryResult:
    event_id: str
    delivered: bool
    attempts: int
    status: Optional[int] = None
    error: Optional[str] = None


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _loopback(host):
    if host.lower() == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_event(event, device_id):
    """Validate and copy an event without changing its fields on retries."""
    if not isinstance(event, dict) or set(event) != EVENT_FIELDS:
        raise ValueError('invalid diagnostic event fields')
    event = dict(event)
    try:
        parsed_id = uuid.UUID(event['event_id'])
    except (TypeError, AttributeError, ValueError):
        raise ValueError('event_id must be a UUID') from None
    if str(parsed_id) != event['event_id'].lower() or parsed_id.variant != uuid.RFC_4122 or parsed_id.version not in range(1, 9):
        raise ValueError('event_id must be a canonical UUID')
    event['event_id'] = str(parsed_id)
    if event['device_id'] != device_id:
        raise ValueError('event device does not match configured device')
    if not isinstance(event['camera'], str) or not event['camera'].strip() or event['camera'] != event['camera'].strip() or len(event['camera']) > 255:
        raise ValueError('invalid camera')
    if event['event_type'] != 'two_person_candidate' or event['source'] not in ('pi', 'mac'):
        raise ValueError('invalid diagnostic event type or source')
    if type(event['person_count']) is not int or not 2 <= event['person_count'] <= 100:
        raise ValueError('invalid person count')
    try:
        timestamp = event['observed_at']
        if not isinstance(timestamp, str) or not _TIMESTAMP.fullmatch(timestamp):
            raise ValueError
        parsed = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError
    except (ValueError, OverflowError):
        raise ValueError('observed_at must be an ISO 8601 timestamp with timezone') from None
    return event


class DiagnosticEventSender:
    """One background sender, bounded queue and bounded attempts per event.

    submit() performs no network I/O and returns False for a duplicate in-flight
    UUID, a full queue, or a closed sender. The supplied event is validated and
    serialized before enqueueing. on_result runs on the worker and must return
    promptly. This sender is diagnostic only; it does not send notifications.
    """

    def __init__(self, config: CloudUploadConfig, on_result: Optional[Callable] = None,
                 *, queue_size=32, timeout=3.0, max_attempts=3,
                 retry_delay=0.5, opener=None):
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
        if queue_size < 1 or timeout <= 0 or max_attempts < 1 or retry_delay < 0:
            raise ValueError('invalid queue or retry settings')
        if on_result is not None and not callable(on_result):
            raise TypeError('on_result must be callable')
        self._url = urljoin(config.api_base_url.rstrip('/') + '/', ENDPOINT.lstrip('/'))
        self._device_id = config.device_id
        self._token = config.device_token
        self._on_result = on_result
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._retry_delay = retry_delay
        self._opener = opener or build_opener(_NoRedirect).open
        self._queue = queue.Queue(maxsize=queue_size)
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._pending_ids = set()
        self._stats = {'queued': 0, 'delivered': 0, 'failed': 0, 'rejected': 0, 'dropped': 0}
        self._thread = threading.Thread(target=self._run, name='diagnostic-event-sender', daemon=True)
        self._thread.start()

    @classmethod
    def from_environment(cls, on_result=None, **kwargs):
        config = CloudUploadConfig.from_environment()
        return None if config is None else cls(config, on_result, **kwargs)

    def submit(self, event):
        value = validate_event(event, self._device_id)
        body = json.dumps(value, separators=(',', ':'), ensure_ascii=True).encode('utf-8')
        with self._lock:
            if self._closed.is_set() or value['event_id'] in self._pending_ids:
                self._stats['rejected'] += 1
                return False
            try:
                self._queue.put_nowait((value['event_id'], body))
            except queue.Full:
                self._stats['rejected'] += 1
                return False
            self._pending_ids.add(value['event_id'])
            self._stats['queued'] += 1
        return True

    def metrics(self):
        with self._lock:
            return {**self._stats, 'pending': len(self._pending_ids), 'closed': self._closed.is_set()}

    def close(self, timeout=1.0):
        """Stop accepting and sending; queued and in-flight events can be lost."""
        with self._lock:
            self._closed.set()
            while True:
                try:
                    event_id, _body = self._queue.get_nowait()
                except queue.Empty:
                    break
                self._pending_ids.discard(event_id)
                self._stats['dropped'] += 1
                self._queue.task_done()
        if threading.current_thread() is self._thread:
            return False
        self._thread.join(timeout)
        return not self._thread.is_alive()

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
            if status in (200, 201):
                return status, None, False
            return status, 'http_error', status == 429 or 500 <= status <= 599
        except HTTPError as exc:
            status = exc.code
            try:
                exc.close()
            except Exception:
                # A malformed error response must not kill the sender thread.
                pass
            return status, 'http_error', status == 429 or 500 <= status <= 599
        except (URLError, TimeoutError, OSError):
            return None, 'network_error', True
        except Exception:
            # Do not record exception text: it might contain URL or credentials.
            return None, 'request_error', False

    def _run(self):
        while not self._closed.is_set():
            try:
                event_id, body = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            status = error = None
            attempts = 0
            while not self._closed.is_set() and attempts < self._max_attempts:
                attempts += 1
                status, error, retry = self._send(event_id, body)
                if error is None or not retry or attempts >= self._max_attempts:
                    break
                if self._closed.wait(self._retry_delay * 2 ** (attempts - 1)):
                    break
            delivered = error is None and status in (200, 201)
            result = DiagnosticDeliveryResult(event_id, delivered, attempts, status, error if not delivered else None)
            with self._lock:
                self._pending_ids.discard(event_id)
                self._stats['delivered' if delivered else 'failed'] += 1
            self._queue.task_done()
            if not self._closed.is_set() and self._on_result:
                try:
                    self._on_result(result)
                except Exception:
                    logging.exception('Diagnostic event result callback failed')
