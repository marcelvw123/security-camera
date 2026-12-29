import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import replay_object_checks as replay


class ArmReplayTests(unittest.TestCase):
    def test_only_offer_complete_960_install_and_preserve_default(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(replay, 'MODEL_ROOT', Path(tmp)), \
                patch.object(replay.sys, 'platform', 'linux'), patch.object(replay, 'find_spec') as spec:
            path = replay.arm_model_path()
            path.mkdir()
            self.assertNotIn(replay.ARM_MODEL, replay.available_replay_models())
            (path / 'model.bin').write_bytes(b'weights')
            for size in (640, 960):
                (path / 'manifest.json').write_text(json.dumps({
                    'model': {'input_shape': [1, 3, size, size]}, 'artifact': {'bytes': 7}}))
                self.assertEqual(replay.ARM_MODEL in replay.available_replay_models(), size == 960)
            spec.return_value = None
            self.assertFalse(replay.arm_available())
            self.assertEqual(replay.default_replay_model([replay.ARM_MODEL, replay.DEFAULT_MODEL]), replay.DEFAULT_MODEL)

    def test_arm_uses_live_adapter_without_fallback_or_extra_contrast(self):
        with patch('arm_detector.Arm960') as adapter:
            model = replay.load_replay_model(replay.ARM_MODEL)
            frame = object()
            self.assertIs(replay.predict_replay(model, frame, replay.ARM_MODEL), model.predict.return_value)
            model.predict.assert_called_once_with(frame)
            adapter.side_effect = RuntimeError('cannot load Arm')
            with self.assertRaises(RuntimeError):
                replay.load_replay_model(replay.ARM_MODEL)
