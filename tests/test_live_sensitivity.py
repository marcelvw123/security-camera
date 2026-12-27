import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import webapp
from camera_registry import CameraRegistry


class LiveSensitivityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.registry = CameraRegistry(Path(tmp.name) / 'registry.json')
        self.state = webapp.WebAppState()
        for mock in (patch.object(webapp, 'APP_STATE', self.state),
                     patch.object(webapp, 'CAMERA_REGISTRY', self.registry),
                     patch.object(webapp.threading, 'Thread'),
                     patch.object(webapp, 'load_exclusion_map', return_value={})):
            mock.start()
            self.addCleanup(mock.stop)
        self.workers = [webapp.start_camera({'stream': {'stream_id': id, 'label': id},
                                            'settings': {}, 'sensitivity': 5})
                        for id in ('101', '301')]

    def update(self, level, camera='301'):
        handler = MagicMock()
        handler.read_json.return_value = {'source_id': camera, 'sensitivity': level}
        webapp.SecurityCameraWebHandler.handle_sensitivity(handler)
        return handler.send_json.call_args.args

    def test_update_and_restore_only_selected_camera(self):
        before = self.registry.read()
        self.assertEqual(self.update(7), ({'source_id': '301', 'sensitivity': 7},))
        self.assertEqual([w.sensitivity for w in self.workers], [5, 7])
        before['301']['sensitivity'] = 7
        self.assertEqual(self.registry.read(), before)
        self.state.remove_worker('301')
        restored = webapp.start_camera(self.registry.read()['301'], restore=True)
        self.assertEqual(restored.sensitivity, 7)

    def test_failed_update_does_not_change_live_value(self):
        for level in (True, 0, 11, None, 1.5, '5'):
            self.assertEqual(self.update(level)[1], 400)
        self.assertEqual(self.update(7, 'missing')[1], 404)
        with patch.object(self.registry, 'put', side_effect=OSError):
            self.assertEqual(self.update(7)[1], 500)
        self.assertEqual(self.workers[1].sensitivity, 5)
        self.assertEqual(self.registry.read()['301']['sensitivity'], 5)
