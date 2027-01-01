import http.client
import socket
import unittest
from unittest.mock import patch

from replay_scenarios_client import upload_fixture


class ReplayUploadTests(unittest.TestCase):
    def send_body(self, path, *, body, method, headers, **kwargs):
        self.assertEqual(headers['Content-Length'], str(self.size))
        connection = http.client.HTTPConnection('localhost')
        with patch.object(connection, 'send') as send:
            connection.request(method, path, body, headers)
            return b''.join(call.args[0] for call in send.call_args_list[1:])

    def test_upload_finishes_while_browser_connection_stays_open(self):
        data = b'a' * 513
        self.size = len(data)
        browser, server = socket.socketpair()
        with browser, server, server.makefile('rb') as stream:
            browser.settimeout(1)
            server.settimeout(0.5)
            browser.sendall(data)
            with patch('replay_scenarios_client.scenario_request', self.send_body):
                self.assertEqual(upload_fixture({}, stream, self.size), data)

    def test_truncated_upload_is_rejected(self):
        from io import BytesIO
        self.size = 10
        with patch('replay_scenarios_client.scenario_request', self.send_body):
            with self.assertRaisesRegex(ValueError, 'entire file'):
                upload_fixture({}, BytesIO(b'short'), self.size)
