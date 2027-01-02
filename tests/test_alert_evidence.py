import base64
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from alert_evidence import EvidenceWindow, compose
from cloud_upload import (CloudUploadConfig, build_upload_url_request,
                          complete_clip_upload, save_alert_frame, alert_frame_path)
from object_detection import PriorityAreaGate


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.window = EvidenceWindow()
        self.area = [[0, 0, 1, 1]]

    def sample(self, t, x, confirm=False, color=80, gate=None):
        person = dict(label='person', box=[x, 10, x+50, 80], confidence=.93)
        details = dict(instant_areas=self.area, instant_people_by_area=[[person]],
                       captured_at=f'2027-01-02T08:42:{t:02d}+00:00')
        if gate:
            gate.update(self.area, t, details)
        people = gate.confirmed if gate else ([person] if confirm else [])
        return self.window.observe(t, np.full((100, 200, 3), color, np.uint8), details, people)

    def test_confirmation_uses_only_available_matching_samples(self):
        gate = PriorityAreaGate()
        self.assertFalse(self.sample(1, 10, gate=gate))
        result = self.sample(2, 35, color=210, gate=gate)
        self.assertEqual(len(result), 2)
        self.sample(3, 50, color=10, gate=gate)
        photo = cv2.imdecode(np.frombuffer(compose(result), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(photo.shape[:2], (836, 768))
        self.assertGreater(photo[100, 700].mean(), 200)
        self.assertLess(photo[520, 700].mean(), 90)

    def test_three_distinct_samples_show_trigger_above_chronological_context(self):
        self.sample(1, 10, color=20)
        self.sample(2, 30, color=110)
        samples = self.sample(3, 50, True, color=220)
        self.assertEqual(len(samples), 3)
        jpeg = compose(samples)
        self.assertLessEqual(len(jpeg), 512*1024)
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertLess(image[470, 340].mean(), 30)
        self.assertAlmostEqual(image[470, 740].mean(), 110, delta=5)

    def test_near_duplicates_choose_sharper_person_not_latest_sample(self):
        self.sample(1, 10, color=180)
        self.window.samples[-1][2][10:80:2,10:60] = 0
        self.sample(2, 11, color=20)
        selected = self.sample(3, 35, True)
        image = cv2.imdecode(np.frombuffer(compose(selected), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape[:2], (836, 768))
        self.assertGreater(image[550, 700].mean(), 170)

    def test_skip_stale_unrelated_and_repeated_views(self):
        self.sample(1, 40)
        self.sample(10, 130)
        self.sample(11, 41)
        self.assertIsNone(compose(self.sample(12, 40, True)))

    def test_slow_render_never_blocks_and_no_future_or_pixels_in_upload_request(self):
        config = CloudUploadConfig('https://example.test', 'test', 'token')
        with tempfile.TemporaryDirectory() as directory:
            clip = Path(directory)/'preview.mp4'
            clip.write_bytes(b'movie')
            save_alert_frame(clip, np.full((32,32,3),123,np.uint8))
            frame = alert_frame_path(clip)
            future = Future()
            meta = dict(detection_frame_jpeg_path=frame, alert_collage=future)
            upload = build_upload_url_request(config,clip,'video/mp4',meta)
            self.assertNotIn('alert_collage',upload)
            self.assertNotIn('detection_frame_jpeg_path',upload)
            def complete(accept):
                with patch('cloud_upload.post_json') as post:
                    complete_clip_upload(config,'id',clip,{'accept_alert_image':accept},meta)
                    return post.call_args.args[2]
            with patch.object(future,'result',side_effect=AssertionError('waited')):
                self.assertEqual(base64.b64decode(complete(True)['alert_image_jpeg']),frame.read_bytes())
            future.set_result(b'collage')
            self.assertEqual(base64.b64decode(complete(True)['alert_image_jpeg']),b'collage')
            self.assertEqual(base64.b64decode(complete(False)['detection_frame_jpeg']),frame.read_bytes())
