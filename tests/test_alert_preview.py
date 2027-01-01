import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import object_alerts as alerts
from alert_outbox import AlertOutbox
from cloud_upload import CloudUploadConfig, PreviewDeferred, save_alert_frame, upload_file
from motion_clip_metadata import start_metadata, update_metadata, finish_metadata
from motion_preroll import MotionPreRoll


class PreviewTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'object_test.mp4'
        self.q = AlertOutbox(Path(folder.name) / 'outbox.db')
        start_metadata(self.path)
        update_metadata(self.path, ['person'], alerts=[dict(label='person', scenario='instant_human',
                        captured_at='2027-01-01T02:00:00+02:00')])
        save_alert_frame(self.path, np.full((301, 451, 3), 220, np.uint8))

    def enqueue(self):
        self.q.enqueue(self.path, '101', ['person'])

    def test_live_video_before_close_and_no_duplicate(self):
        lead = MotionPreRoll()
        for i in range(9):
            lead.add(i / 4, np.full((180, 320, 3), 10 + i * 10, np.uint8))
        with patch.object(alerts, 'get_outbox', return_value=self.q), patch.object(alerts, 'start_alert_worker'):
            alerts.queue_preview(self.path, '101', lead, 2)
        path, camera, labels, queued = self.q.claim()

        def inspect(video, metadata):
            self.assertFalse(self.path.exists())
            self.assertEqual(Path(video).name, self.path.name)
            self.assertEqual(metadata['clip_type'], 'alert_preview')
            self.assertEqual(metadata['scenario'], 'restricted_priority_area')
            self.assertEqual(metadata['captured_at'], '2027-01-01T00:00:00+00:00')
            cap = cv2.VideoCapture(video)
            means = []
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                means.append(image.mean())
            cap.release()
            self.assertEqual(len(means), 24)
            self.assertLess(means[0], 25)
            self.assertGreater(means[-1], 200)
            return True

        with patch.object(alerts, 'upload_clip', side_effect=inspect):
            self.assertTrue(alerts._send(Path(path), camera, labels, queued))
        self.q.finish(path, True)
        finish_metadata(path)
        self.enqueue()
        self.assertIsNone(self.q.claim())

    def test_fallback_both_orders(self):
        for closed_first in (False, True):
            start_metadata(self.path)
            self.enqueue()
            self.q.claim()
            if closed_first:
                finish_metadata(self.path)
                self.enqueue()
            self.q.defer_preview(self.path)
            if not closed_first:
                self.assertIsNone(self.q.claim())
                finish_metadata(self.path)
                self.enqueue()
            self.assertIsNotNone(self.q.claim())
            self.assertIsNone(self.q.claim())
            self.q = AlertOutbox(self.path.parent / 'second.db')

    def test_completion_outcomes(self):
        self.path.write_bytes(b'fixture')
        config = CloudUploadConfig('https://example.invalid', 'test', 'test')
        for outcome in ('sent', 'skipped_muted', 'skipped_throttled', 'skipped_not_suspicious',
                        'skipped_assessment_unavailable', 'failed', None):
            result = dict(whatsapp_alert=outcome) if outcome else None
            with patch('cloud_upload.post_json', side_effect=[dict(upload_url='url', clip_id='id'), result]), \
                 patch('cloud_upload.upload_to_blob', return_value=True):
                def send():
                    return upload_file(str(self.path), dict(clip_type='alert_preview'), config=config)
                if outcome in ('skipped_not_suspicious', 'skipped_assessment_unavailable'):
                    self.assertRaises(PreviewDeferred, send)
                else:
                    self.assertEqual(send(), outcome in ('sent', 'skipped_muted', 'skipped_throttled'))
