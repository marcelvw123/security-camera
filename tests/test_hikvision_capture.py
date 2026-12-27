import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
import webapp
from hikvision_capture import HikvisionCapture

class EncryptedCaptureTests(unittest.TestCase):
    def test_jpeg_frame_is_read_and_decoded(self):
        ok, encoded = cv2.imencode('.jpg', np.full((12, 15, 3), 80, dtype=np.uint8))
        self.assertTrue(ok)
        read_fd, write_fd = os.pipe()
        os.write(write_fd, b'noise' + encoded.tobytes())
        os.close(write_fd)
        capture = HikvisionCapture.__new__(HikvisionCapture)
        capture.timeout = 1
        capture.buffer = bytearray()
        capture.process = MagicMock(stdout=os.fdopen(read_fd, 'rb', buffering=0))
        try:
            ret, image = capture.read()
            self.assertTrue(ret)
            self.assertEqual(image.shape, (12, 15, 3))
        finally:
            capture.process.stdout.close()

    def test_camera_option_is_private_and_survives_restore(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(webapp, 'APP_STATE', webapp.WebAppState()), patch.object(webapp, 'CAMERA_REGISTRY', webapp.CameraRegistry(Path(directory)/'registry.json')), patch.object(webapp.threading, 'Thread') as thread, patch.object(webapp, 'OBJECT_DETECTOR', None), patch.object(webapp.shutil, 'which', return_value='/usr/bin/node'), patch.object(webapp.Path, 'is_file', return_value=True):
            webapp.start_camera({'stream':{'stream_id':'camera:2', 'rtsp_url':'rtsp://dvr/Streaming/Channels/202'}, 'hikvision_encrypted':True, 'hikvision_verification_code':'PRIVATE'})
            saved = webapp.CAMERA_REGISTRY.read()['camera:2']
            self.assertTrue(saved['hikvision_encrypted'])
            self.assertEqual(saved['hikvision_verification_code'], 'PRIVATE')
            self.assertEqual(thread.call_args.kwargs['kwargs']['verification_code'], 'PRIVATE')
            self.assertEqual(os.stat(webapp.CAMERA_REGISTRY.path).st_mode & 0o777, 0o600)

    def test_encryption_requires_code(self):
        with self.assertRaisesRegex(ValueError, 'verification code'):
            webapp.start_camera({'stream':{'stream_id':'camera:2'},'hikvision_encrypted':True})
