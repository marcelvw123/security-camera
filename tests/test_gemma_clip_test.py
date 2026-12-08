import io
import unittest
from datetime import datetime
from email.message import Message
from unittest.mock import patch

from cloud_upload import CloudUploadConfig
from gemma_clip_test import assess_test_clip


class GemmaClipTest(unittest.TestCase):
    def test_forwards_only_the_upload_and_passes_through_the_verdict(self):
        config = CloudUploadConfig("https://api.example.test/", "camera-a", "test-token")
        captured_at = datetime.fromisoformat("2026-12-08T22:15:00+02:00")
        source = io.BytesIO(b"clip" + b"next request")
        with patch("gemma_clip_test.http.client.HTTPSConnection") as constructor:
            connection = constructor.return_value

            def request(method, path, body, headers):
                self.assertEqual((method, path), ("POST", "/gemma/clip-test"))
                self.assertEqual(headers["Authorization"], "Bearer test-token")
                self.assertEqual(headers["Content-Length"], "4")
                self.assertEqual(headers["X-Clip-Captured-At"], "2026-12-08T22:15:00+02:00")
                self.assertEqual(b"".join(body), b"clip")

            connection.request.side_effect = request
            response = connection.getresponse.return_value.__enter__.return_value
            response.headers = Message()
            response.headers["Content-Type"] = "application/json; charset=utf-8"
            response.status = 200
            response.read.return_value = b'{"suspicious": true, "frames": []}'
            self.assertEqual(assess_test_clip(source, 4, captured_at, config),
                             (200, {"suspicious": True, "frames": []}))
            self.assertEqual(source.read(), b"next request")
            connection.close.assert_called_once()
