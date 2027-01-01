import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import object_alerts
import security_camera_core as core
from cloud_upload import alert_frame_path
from motion_clip_metadata import finish_metadata, start_metadata, update_metadata


class ObjectAlertTests(unittest.TestCase):
    def test_motion_clip_does_not_queue_a_duplicate_alert(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict('os.environ', {'WHATSAPP_OBJECT_ALERTS_ENABLED': 'true'}), \
             patch('object_alerts.queue_object_alert') as queue_alert:
            empty = Path(directory) / 'empty.mp4'
            start_metadata(empty); update_metadata(empty, [])
            core.finalize_recorded_clip(empty)
            queue_alert.assert_not_called()
            detected = Path(directory) / 'detected.mp4'
            start_metadata(detected); update_metadata(detected, ['car'], 'car.jpg', alerts=[{'label':'car','reason':'vehicle moved'}])
            core.finalize_recorded_clip(detected)
            queue_alert.assert_not_called()

    def test_raw_detection_alone_does_not_send_an_alert(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict('os.environ', {'WHATSAPP_OBJECT_ALERTS_ENABLED': 'true'}), \
             patch('object_alerts.queue_object_alert') as queue_alert:
            clip = Path(directory) / 'stationary.mp4'
            start_metadata(clip); update_metadata(clip, ['bus'], 'bus.jpg', decisions=['stationary vehicle present during baseline'])
            core.finalize_recorded_clip(clip)
            queue_alert.assert_not_called()

    def test_disabled_alerts_never_queue(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict('os.environ', {'WHATSAPP_OBJECT_ALERTS_ENABLED': 'false'}), \
             patch('object_alerts.queue_object_alert') as queue_alert:
            clip = Path(directory) / 'detected.mp4'
            start_metadata(clip); update_metadata(clip, ['person'])
            core.finalize_recorded_clip(clip)
            queue_alert.assert_not_called()

    def test_video_alert_uses_object_scenario(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(object_alerts, 'ffmpeg_executable', return_value='ffmpeg'), \
             patch.object(object_alerts.subprocess, 'run'), \
             patch.object(object_alerts, 'upload_clip', return_value=True) as upload:
            clip = Path(directory) / 'clip.mp4'
            start_metadata(clip)
            update_metadata(clip, ['car'], alerts=[{'label': 'car', 'captured_at': '2026-12-08T22:15:00+02:00'}])
            finish_metadata(clip, trigger_offset_seconds=3.7, trigger_frame_index=37)
            snapshot = alert_frame_path(clip)
            snapshot.write_bytes(b"snapshot")
            self.assertTrue(object_alerts._send(clip, 'Camera 801', ['car'], 1700000000))
            metadata = upload.call_args.args[1]
            timing = metadata['alert_timing']
            self.assertEqual(timing['queued_at'], '2023-11-14T22:13:20+00:00')
            self.assertLessEqual(timing['started_at'], timing['ready_at'])
            self.assertEqual(metadata['scenario'], 'object_detected')
            self.assertEqual(metadata['detected_objects'], ['car'])
            self.assertEqual(metadata['detection_frame_index'], 37)
            self.assertEqual(metadata['detection_frame_jpeg_path'], snapshot)
            self.assertFalse(snapshot.exists())
            self.assertEqual(metadata['captured_at'], '2026-12-08T20:15:00+00:00')
            self.assertEqual(metadata['created_at'], '2026-12-08T22:15:00+02:00')
            self.assertFalse(metadata['upload_on_motion'])
