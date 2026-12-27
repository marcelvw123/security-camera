import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import object_detection as live
import replay_object_checks as replay


class NanoTests(unittest.TestCase):
    def test_default_requires_complete_export_and_respects_override(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, OBJECT_MODEL_PATH='  '):
            root = Path(tmp)
            with patch.object(replay, 'MODEL_ROOT', root / 'models'):
                nano = root / 'models/yolo26n_ncnn_model'
                nano.mkdir(parents=True)
                for name in ('metadata.yaml', 'model.ncnn.bin'):
                    (nano / name).touch()
                self.assertEqual(live.live_model_path(root), root / 'models/yolo11n.pt')
                self.assertNotIn('yolo26n-ncnn', replay.available_replay_models())
                (nano / 'model.ncnn.param').touch()
                self.assertEqual(live.live_model_path(root), nano)
                self.assertEqual(replay.default_replay_model(replay.available_replay_models()), 'yolo26n-ncnn')
                os.environ['OBJECT_MODEL_PATH'] = 'models/yolo26s_ncnn_model'
                self.assertEqual(live.live_model_path(root), root / os.environ['OBJECT_MODEL_PATH'])

    def test_live_uses_correct_replay_profile(self):
        for key, confidence in [('yolo26n-ncnn', .35), ('yolo26s-ncnn', .15)]:
            _, path, size, cutoff, contrast = replay.REPLAY_MODELS[key]
            self.assertEqual((size, cutoff, contrast), (960, confidence, 3))
            model = Mock(live_ncnn_profile=replay.NCNN_PROFILES[path])
            frame = object()
            with patch.object(replay, 'predict_replay', return_value=[]) as predict:
                self.assertEqual(live.predict_full_frame(model, frame), [])
                predict.assert_called_once_with(model, frame, key)

    def test_small_profile_remains_available(self):
        self.assertEqual(replay.default_replay_model(['yolo11n', 'yolo26s-ncnn']), 'yolo26s-ncnn')
        with patch.object(replay, 'predict_replay') as predict:
            replay.predict_yolo26s_replay('model', 'frame')
            predict.assert_called_once_with('model', 'frame', 'yolo26s-ncnn')
