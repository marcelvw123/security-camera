import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import security_camera_core as core


class FakeCapture:
    def __init__(self):
        self.released = False
    def get(self, _key):
        return 12
    def read(self):
        time.sleep(.005)
        return True, np.zeros((32, 32, 3), dtype=np.uint8)
    def release(self):
        self.released = True


class FakeMonitor:
    def __init__(self):
        self.submitted = 0
        self.unregistered = False
    def register(self, _label):
        return 'test-camera'
    def submit(self, camera_id, frame, captured_at=None):
        self.submitted += 1
        return True
    def unregister(self, _camera_id):
        self.unregistered = True
    def failed(self):
        return False


class CoreDiagnosticIntegrationTests(unittest.TestCase):
    def test_two_stage_routes_shadow_result_and_disables_direct_mac_sampling(self):
        class Shadow(FakeMonitor):
            def register(self, _label, on_detection=None):
                self.callback = on_detection
                return 'shadow'
            def submit(self, camera_id, frame, captured_at=None):
                self.submitted += 1
                self.callback(frame, captured_at, [{'xyxy': [0, 0, 10, 20], 'confidence': .9}])
                return True
        shadow, mac = Shadow(), FakeMonitor()
        start = time.monotonic()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(core, 'OUTPUT_DIR', Path(directory)), \
                 patch.object(core, 'SHADOW_DETECTION_ENABLED', True), \
                 patch.object(core, 'MAC_VERIFIER_ENABLED', True), \
                 patch.object(core, 'MAC_VERIFIER_TWO_STAGE_ENABLED', True), \
                 patch.object(core, 'MAC_VERIFIER_PERIODIC_ONE_PERSON_SECONDS', 10), \
                 patch.object(core, 'INDEPENDENT_DIAGNOSTIC_CAPTURE', True), \
                 patch.object(core, 'SHADOW_DETECTION_INTERVAL_SECONDS', .03), \
                 patch.object(core, 'DETECTION_INTERVAL_SECONDS', 0), \
                 patch.object(core, 'PREVIEW_EVERY_N_FRAMES', 10000), \
                 patch.object(core, 'get_shadow_monitor', return_value=shadow), \
                 patch.object(core, 'get_mac_verifier_monitor', return_value=mac), \
                 patch.object(core, 'open_rtsp_capture', side_effect=lambda _url: FakeCapture()), \
                 patch.object(core, 'detect_motion', return_value=[]):
                core.run_detection('rtsp://test', 'camera', {'person'},
                                   lambda: time.monotonic() - start > .25,
                                   frame_callback=None, upload_on_motion=True)
        self.assertGreater(shadow.submitted, 1)
        self.assertEqual(mac.submitted, 1)
        self.assertTrue(shadow.unregistered)
        self.assertTrue(mac.unregistered)

    def test_candidate_observer_uses_configured_diagnostic_policy(self):
        with patch.object(core, '_candidate_observer', None), \
             patch.object(core, 'DIAGNOSTIC_CANDIDATES_ENABLED', True), \
             patch.object(core, 'DIAGNOSTIC_CANDIDATE_UPLOAD_ENABLED', False), \
             patch.object(core, 'DIAGNOSTIC_CANDIDATE_CONFIRMATIONS', 1), \
             patch.object(core, 'DIAGNOSTIC_CANDIDATE_MAX_GAP_SECONDS', 5.0), \
             patch.object(core, 'DIAGNOSTIC_CANDIDATE_COOLDOWN_SECONDS', 10.0), \
             patch.object(core, 'DIAGNOSTIC_CANDIDATE_MAX_AGE_SECONDS', 4.0):
            observer = core.get_candidate_observer()
            self.assertEqual(observer._confirmations, 1)
            self.assertEqual(observer._max_gap, 5.0)
            self.assertEqual(observer._cooldown, 10.0)
            self.assertEqual(observer._max_age, 4.0)

    def test_independent_capture_submits_while_main_processing_blocks(self):
        monitor = FakeMonitor()
        start = time.monotonic()
        def slow_motion(*_args):
            time.sleep(.2)
            return []
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(core, 'OUTPUT_DIR', Path(directory)), \
                 patch.object(core, 'SHADOW_DETECTION_ENABLED', True), \
                 patch.object(core, 'INDEPENDENT_DIAGNOSTIC_CAPTURE', True), \
                 patch.object(core, 'MAC_VERIFIER_ENABLED', False), \
                 patch.object(core, 'SHADOW_DETECTION_INTERVAL_SECONDS', .03), \
                 patch.object(core, 'DETECTION_INTERVAL_SECONDS', 0), \
                 patch.object(core, 'PREVIEW_EVERY_N_FRAMES', 10000), \
                 patch.object(core, 'get_shadow_monitor', return_value=monitor), \
                 patch.object(core, 'open_rtsp_capture', side_effect=lambda _url: FakeCapture()), \
                 patch.object(core, 'detect_motion', side_effect=slow_motion):
                core.run_detection('rtsp://test', 'camera', {'person'},
                                   lambda: time.monotonic() - start > .45,
                                   frame_callback=None, upload_on_motion=True)
        self.assertGreaterEqual(monitor.submitted, 5)
        self.assertTrue(monitor.unregistered)


if __name__ == '__main__':
    unittest.main()
