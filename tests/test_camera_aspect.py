import tempfile
import threading
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

import security_camera_core as core
import webapp
from camera_registry import CameraRegistry
from detector_geometry import StreamGeometry, camera_key, stream_key


class CameraAspectTests(unittest.TestCase):
    url = 'rtsp://user:password@dvr:554/Streaming/Channels/101'

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = CameraRegistry(Path(folder.name) / 'aspect_ratios.json', max_entries=None)
        self.state = webapp.WebAppState()
        for name, value in [('ASPECT_SETTINGS', self.store), ('APP_STATE', self.state),
                            ('OBJECT_DETECTOR', None)]:
            override = patch.object(webapp, name, value)
            override.start()
            self.addCleanup(override.stop)

    def add(self, camera):
        worker = webapp.WorkerState(camera, camera, threading.Event(), None, 'camera')
        worker.aspect_key = camera_key(self.url, camera)
        self.state.add_worker(worker)
        return worker

    def save(self, camera, value):
        handler = MagicMock()
        handler.read_json.return_value = dict(source_id=camera, aspect_ratio=value)
        webapp.SecurityCameraWebHandler.handle_aspect_ratio(handler)
        return handler.send_json.call_args.args

    def test_isolation_and_restore(self):
        first, other = self.add('101'), self.add('301')
        self.assertEqual(self.save('101', '16:9')[0]['aspect_ratio'], '16:9')
        self.assertIsNone(other.aspect_ratio)
        self.assertTrue(self.state.worker_summaries()[0]['aspect_pending'])
        self.assertNotIn('password', self.store.path.read_text())
        self.assertNotEqual(first.aspect_key, camera_key('rtsp://other:554', '101'))
        self.state.remove_worker('101')
        self.state.remove_worker('301')
        restored = self.add('101')
        restored.aspect_key = None
        stream = webapp.stream_from_payload(dict(stream_id='101', rtsp_url=self.url))
        with patch.object(webapp, 'run_detection') as run:
            webapp.run_camera_worker(restored, stream, {}, 5)
        self.assertEqual(run.call_args.kwargs['aspect_ratio_provider'](), '16:9')
        self.assertEqual(restored.aspect_key, first.aspect_key)

    def test_bad_choices_and_failed_save_leave_live_state_unchanged(self):
        worker = self.add('101')
        for value in (None, True, '0:0', '400:1', {}, 'metadata'):
            self.assertEqual(self.save('101', value)[1], 400)
        self.assertEqual(self.save('unknown', 'auto')[1], 409)
        with patch.object(self.store, 'put', side_effect=OSError):
            self.assertEqual(self.save('101', '4:3')[1], 500)
        self.assertIsNone(worker.aspect_ratio)
        self.assertEqual(self.store.read(), {})

    def test_auto_and_original_override_legacy_for_both_feeds(self):
        frame = np.zeros((108, 96, 3), np.uint8)
        for role in ['direct', 'paired']:
            key = stream_key(self.url, '101', role, frame.shape)
            geometry = StreamGeometry({key: {'display': '16:9'}}, self.url, '101', role)
            self.assertEqual(geometry.normalize(frame).shape[1], 192)
            self.assertIs(geometry.normalize(frame, None, 'auto'), frame)
            self.assertEqual(geometry.normalize(frame, Fraction(2), 'auto').shape[1], 192)
            self.assertIs(geometry.normalize(frame, Fraction(2), 'native'), frame)
            for ratio, width in [('4:3', 144), ('16:10', 172), ('5:4', 136)]:
                self.assertEqual(geometry.normalize(frame, None, ratio).shape[1], width)

    def test_switch_waits_for_recording_then_rebuilds_pre_roll(self):
        cap, recorder = MagicMock(), MagicMock()
        cap.get.return_value = 10
        recorder.observe.return_value = []
        reads, changes = [], []
        def read():
            reads.append(1)
            recorder.writer = object() if len(reads) < 3 else None
            return True, np.zeros((108, 96, 3), np.uint8)
        cap.read.side_effect = read
        with patch.object(core, 'open_rtsp_capture', return_value=cap), \
             patch.object(core, 'detect_motion', return_value=[]), \
             patch.object(core, 'MotionPreRoll') as buffer, \
             patch('object_detection.ObjectClipRecorder', return_value=recorder):
            core.run_detection(self.url, 'camera', set(), lambda: len(reads) >= 3,
                object_detector=MagicMock(), aspect_ratio_provider=lambda: '4:3' if reads else '16:9',
                geometry_callback=lambda ratio, view, raw, display: changes.append((ratio, display[1])))
        self.assertEqual(changes, [('16:9', 192), ('4:3', 144)])
        self.assertEqual([call.args[1].shape[1] for call in buffer.return_value.add.call_args_list],
                         [192, 192, 144])
        self.assertEqual(buffer.return_value.clear.call_count, 2)
