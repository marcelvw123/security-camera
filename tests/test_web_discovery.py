import shutil
import socketserver
import subprocess
import threading
import unittest
from unittest.mock import MagicMock, patch

import webapp
import web_discovery


class DiscoveryTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'Node required for Hikvision')
    def test_connect_lists_advertised_video_without_decoding(self):
        methods = []

        class DVR(socketserver.StreamRequestHandler):
            def handle(self):
                method, path, _ = self.rfile.readline().split()
                methods.append(method)
                headers = {}
                while (line := self.rfile.readline().strip()):
                    key, value = line.split(b':', 1)
                    headers[key.lower()] = value.strip()
                body = b'm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n'
                status = b'200 OK' if path.endswith((b'/102', b'/302')) else b'404 Not Found'
                self.wfile.write(b'RTSP/1.0 ' + status + b'\r\nCSeq: ' + headers[b'cseq'] +
                                 b'\r\nContent-Length: %d\r\n\r\n' % len(body) + body)

        with socketserver.TCPServer(('127.0.0.1', 0), DVR) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                streams, _ = web_discovery.discover(dict(ip_address='127.0.0.1', port=server.server_address[1],
                                                         username='test', password='dummy'))
            finally:
                server.shutdown()
        self.assertEqual([s.stream_id for s in streams], ['manual:102', 'manual:302'])
        self.assertEqual(set(methods), {b'DESCRIBE'})
        self.assertNotIn('dummy', str(streams))

    @patch('web_discovery.run_helper', return_value={'error': 'access'})
    @patch('web_discovery.Path.is_file', return_value=True)
    def test_auth_failure_ends_discovery(self, _, helper):
        with self.assertRaisesRegex(ValueError, 'rejected'):
            web_discovery.discover(dict(ip_address='localhost', port=554, username='test', password='dummy'))
        helper.assert_called_once()

    @patch('web_discovery.discover', side_effect=subprocess.TimeoutExpired('helper', 25))
    def test_timeout_releases_scan_lock(self, _):
        handler = MagicMock()
        handler.read_json.return_value = {'settings': {'ip_address': 'localhost'}}
        webapp.SecurityCameraWebHandler.handle_scan(handler)
        self.assertEqual(handler.send_json.call_args.args[1], 504)
        self.assertFalse(webapp.SCAN_LOCK.locked())
