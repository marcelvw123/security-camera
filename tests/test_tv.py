import tempfile
import threading
import time
import unittest
from http import HTTPStatus
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import tv_kiosk
import webapp
from object_detection import ObjectClipRecorder


class TVTests(unittest.TestCase):
    def setUp(self):
        state = webapp.WebAppState()
        self.worker = webapp.WorkerState("camera:1", "Gate", threading.Event(), MagicMock(), "camera")
        state.add_worker(self.worker)
        self.state = state
        webapp.update_frame(self.worker, b"jpeg")

    def get(self, path):
        handler = MagicMock(path=path)
        with patch.object(webapp, "APP_STATE", self.state):
            webapp.SecurityCameraWebHandler.do_GET(handler)
        return handler

    def test_tv_only_reads_current_preview(self):
        self.get("/tv").send_html.assert_called_once_with(webapp.TV_HTML)
        self.get("/tv/frame/camera%3A1").send_assessment_content.assert_called_once_with(b"jpeg", "image/jpeg")
        self.worker.preview_enabled = False
        self.get("/tv/frame/camera%3A1").send_error.assert_called_once_with(HTTPStatus.NOT_FOUND)
        self.assertEqual(self.get("/api/tv").send_json.call_args.args[0][0]["state"], "Preview off")
        self.assertFalse(self.worker.preview_enabled)
        self.state.remove_worker("camera:1")
        self.get("/api/tv").send_json.assert_called_once_with([])

    def test_detector_uses_inference_dimensions_and_expires_focus(self):
        now = time.monotonic()
        detector = MagicMock()
        sample = np.zeros((100, 200, 3), np.uint8)
        detector.take.return_value = (now, 200, [('person', [20, 20, 100, 80], .9)], sample)
        with tempfile.TemporaryDirectory() as directory:
            recorder = ObjectClipRecorder(detector, "camera", directory, MagicMock(), MagicMock(),
                                          MagicMock(), min_free_bytes=0, send_alerts=False)
            recorder.observe(sample[:50, :50], now, False, overlay_callback=self.worker.tv.update)
            self.assertIsNone(recorder.writer)
        tv = self.worker.tv
        self.assertEqual(tv.summary(self.worker)["boxes"], [('person', .1, .2, .5, .8)])
        tv.update(now + 1, [('car', [10, 10, 40, 40], .8)], sample.shape)
        with patch('time.monotonic', return_value=now + 3):
            self.assertTrue(tv.summary(self.worker)["focus"])
            self.assertFalse(tv.summary(self.worker)["boxes"])
        with patch('time.monotonic', return_value=now + 9):
            webapp.update_frame(self.worker, b"fresh")
            self.assertFalse(tv.summary(self.worker)["focus"])

    def test_stalled_preview_cannot_hold_focus(self):
        self.worker.tv.update(time.monotonic(), [('person', [1, 1, 9, 9], .9)], (10, 10))
        self.worker.tv.preview_at -= 7
        result = self.worker.tv.summary(self.worker)
        self.assertEqual(result["state"], "Preview stalled")
        self.assertFalse(result["focus"])


class KioskTests(unittest.TestCase):
    def test_either_connector_and_reversible_autostart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, status in enumerate(['disconnected', 'connected']):
                connector = root / f'card1-HDMI-A-{index + 1}'
                connector.mkdir()
                (connector / 'status').write_text(status + '\n')
            self.assertTrue(tv_kiosk.connected(root))
            (connector / 'status').write_text('disconnected')
            self.assertFalse(tv_kiosk.connected(root))
            startup = root / 'labwc' / 'autostart'
            startup.parent.mkdir()
            startup.write_text('other-command &\n')
            for _ in range(2):
                tv_kiosk.autostart(startup, True)
            self.assertEqual(startup.read_text().count('tv_kiosk.py'), 1)
            tv_kiosk.autostart(startup, False)
            self.assertEqual(startup.read_text(), 'other-command &\n')

    def test_hotplug_waits_for_web_and_stops_own_browser(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(tv_kiosk, 'connected',
                side_effect=[False, True, True, True, False, True, KeyboardInterrupt]), \
                patch.object(tv_kiosk, 'ready', side_effect=[False, True, True]), \
                patch('tv_kiosk.time.sleep'), patch('tv_kiosk.subprocess.Popen') as launch:
            launch.return_value.poll.return_value = None
            with self.assertRaises(KeyboardInterrupt):
                tv_kiosk.watch('chromium', Path(directory))
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(launch.return_value.terminate.call_count, 2)
            self.assertIn('--kiosk', launch.call_args.args[0])
            self.assertIn(tv_kiosk.URL, launch.call_args.args[0])
