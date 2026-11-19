import http.client
import io
import threading
import unittest
from PIL import Image
from mac_verifier import VerifierServer, is_loopback


class FakeDetector:
    model_filename = 'test.pt'
    model_sha256 = 'test'
    def detect(self, image):
        return [{'xyxy': [1, 2, 8, 9], 'confidence': 0.8}]


class VerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = VerifierServer(('127.0.0.1', 0), FakeDetector(), 'a-secret')
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(2)

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=3)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        body = response.read()
        connection.close()
        return response.status, body

    def test_auth_health_and_jpeg(self):
        import json
        self.assertEqual(self.request('GET', '/health')[0], 401)
        self.assertEqual(self.request('GET', '/health', headers={'Authorization':'Bearer a-secret'})[0], 200)
        img = io.BytesIO()
        Image.new('RGB', (10, 10)).save(img, 'JPEG')
        status, data = self.request('POST', '/v1/detect', img.getvalue(), {'Authorization':'Bearer a-secret','Content-Type':'image/jpeg'})
        self.assertEqual(status, 200)
        obj = json.loads(data)
        self.assertEqual(obj['image_size'], [10, 10])
        self.assertEqual(len(obj['detections']), 1)
        self.assertEqual(obj['model'], 'test.pt')

    def test_invalid_and_large_body(self):
        h = {'Authorization':'Bearer a-secret', 'Content-Type':'image/jpeg'}
        self.assertEqual(self.request('POST','/v1/detect',b'bad',h)[0], 400)
        conn = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=3)
        conn.putrequest('POST', '/v1/detect')
        for key, value in h.items():
            conn.putheader(key, value)
        conn.putheader('Content-Length', str(2*1024*1024+1))
        conn.endheaders()
        self.assertEqual(conn.getresponse().status, 413)
        conn.close()

    def test_loopback_detection(self):
        self.assertTrue(is_loopback('127.0.0.1'))
        self.assertTrue(is_loopback('localhost'))
        self.assertFalse(is_loopback('0.0.0.0'))
        self.assertFalse(is_loopback('192.168.1.10'))


if __name__ == '__main__':
    unittest.main()
