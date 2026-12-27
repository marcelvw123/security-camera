import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import webapp
from camera_registry import CameraRegistry


class MainStreamSettingsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.registry = CameraRegistry(Path(directory.name) / 'cameras.json')
        self.state = webapp.WebAppState()
        for mock in (patch.object(webapp, 'CAMERA_REGISTRY', self.registry),
                     patch.object(webapp, 'APP_STATE', self.state),
                     patch.object(webapp, 'OBJECT_DETECTOR', None),
                     patch.object(webapp.threading, 'Thread'),
                     patch.object(webapp, 'load_exclusion_map', return_value={}),
                     patch.dict(os.environ, HIKVISION_NODE_BINARY=sys.executable,
                                OBJECT_MAIN_STREAM_CHANNELS='102')):
            mock.start()
            self.addCleanup(mock.stop)

    def camera(self, channel):
        return {'stream': {'stream_id': channel, 'channel': channel},
                'settings': {'username': 'test', 'password': 'test', 'ip_address': 'dvr',
                             'port': '554', 'rtsp_path_template': '/Streaming/Channels/{channel}'},
                'hikvision_encrypted': True, 'hikvision_verification_code': 'example'}

    def update(self, channel, enabled):
        handler = MagicMock()
        handler.read_json.return_value = {'source_id': channel, 'use_main_stream': enabled}
        webapp.SecurityCameraWebHandler.handle_main_stream(handler)
        return handler.send_json.call_args.args

    def test_migration_only_reads_legacy_preference_once(self):
        self.registry.put('102', self.camera('102'))
        first = webapp.start_camera(self.registry.read()['102'], restore=True)
        self.assertTrue(first.use_main_stream)
        self.assertTrue(self.registry.read()['102']['use_main_stream'])
        self.assertEqual(self.update('102', False), ({'use_main_stream': False},))
        self.state.remove_worker('102')
        restored = webapp.start_camera(self.registry.read()['102'], restore=True)
        self.assertFalse(restored.use_main_stream)

    def test_setup_and_live_updates_are_per_camera(self):
        first = webapp.start_camera(self.camera('102'))
        second = webapp.start_camera(dict(self.camera('302'), use_main_stream=True))
        self.assertFalse(first.use_main_stream)
        self.assertTrue(second.use_main_stream)
        self.update('102', True)
        self.update('302', False)
        self.assertEqual([w['use_main_stream'] for w in self.state.worker_summaries()], [True, False])
        self.assertTrue(self.registry.read()['102']['use_main_stream'])
        self.assertFalse(self.registry.read()['302']['use_main_stream'])
        with patch.object(self.registry, 'put', side_effect=OSError):
            self.assertEqual(self.update('102', False)[1], 500)
        self.assertTrue(first.use_main_stream)

    def test_reject_invalid_and_unpaired_streams(self):
        for channel, value in [('101', True), ('102', 'false')]:
            with self.assertRaises(ValueError):
                webapp.start_camera(dict(self.camera(channel), use_main_stream=value))
        webapp.start_camera(self.camera('101'))
        self.assertTrue(self.state.worker_summaries()[0]['direct_main_stream'])
        self.assertIsNone(self.state.worker_summaries()[0]['use_main_stream'])
        self.assertEqual(self.update('101', True)[1], 400)
        self.assertEqual(self.update('101', 'false')[1], 400)

    def test_live_switch_uses_paired_camera_without_restarting_detection(self):
        payload = self.camera('302')
        worker = webapp.start_camera(payload)

        def detect(url, *args, object_main_stream_provider, **kwargs):
            self.assertTrue(url.endswith('/302'))
            self.assertIsNone(object_main_stream_provider())
            self.update('302', True)
            sampler = object_main_stream_provider()
            self.assertIs(sampler, object_main_stream_provider())
            frames.call_args.args[0]()
            capture.assert_called_once_with(url[:-1] + '1', 'example', sample_fps=2)
            self.update('302', False)
            self.assertIsNone(object_main_stream_provider())
            sampler.stop.assert_called_once()

        with patch.object(webapp, 'MainStreamFrames') as frames, \
             patch('hikvision_capture.HikvisionCapture') as capture, \
             patch.object(webapp, 'run_detection', side_effect=detect) as detection:
            webapp.run_camera_worker(worker, webapp.stream_from_payload(payload['stream']),
                                     payload['settings'], 5, verification_code='example')
            detection.assert_called_once()
            frames.assert_called_once()
            self.assertEqual(worker.status, 'running')
