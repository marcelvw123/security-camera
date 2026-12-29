import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

import webapp
from arm_detector import Arm960
from object_detection import PriorityAreaGate, SharedObjectDetector
from scripts.shadow_motion_view import compare


class DetectorInputTests(unittest.TestCase):
    def test_tensor_snapshot_survives_buffer_reuse_and_rotation(self):
        adapter = Arm960.__new__(Arm960)
        tensor = np.zeros((1, 3, 960, 960), dtype=np.float32)
        tensor[0, :, 1, 1] = [1., .5, 0.]
        adapter.detector = SimpleNamespace(_input_tensor=tensor)
        adapter.on_input = Mock()
        adapter._capture_input()
        adapter.on_input.assert_called_once_with(adapter.last_input)
        tensor.fill(0)
        with patch('object_detection.threading.Thread'):
            detector = SharedObjectDetector('unused')
        detector._remember_input('current', adapter.last_input)
        with patch.object(webapp, 'OBJECT_DETECTOR', detector):
            handler = Mock(path='/api/detector/input/current')
            webapp.SecurityCameraWebHandler.do_GET(handler)
            body, mime = handler.send_assessment_content.call_args.args
            self.assertEqual(mime, 'image/png')
            image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(image[1, 1].tolist(), [0, 128, 255])
            for i in range(8):
                detector._remember_input(str(i), image)
            self.assertIsNone(detector.input_preview('current'))
            self.assertEqual(len(detector.recent_input_ids()), 8)
            webapp.SecurityCameraWebHandler.do_GET(handler)
            handler.send_error.assert_called_once()

    def test_shadow_compares_same_samples_without_changing_live_results(self):
        model = Mock()
        model.predict.return_value = [dict(label='person', box=[440, 205, 460, 260], confidence=.8)]
        frame = np.zeros((1080, 960, 3), np.uint8)
        record = dict(motion_regions=[[5, 10, 20, 30]], priority_areas=[[.52, .46, .05, .07]],
                      excluded_areas=[], detections=[])
        gates = (PriorityAreaGate(), PriorityAreaGate())
        for second in [41, 42]:
            record['captured_at'] = f'2026-12-28T21:56:{second}+02:00'
            result = compare(frame, record, model, dict(display_ratio=16/9, mirror=True), gates)
            self.assertFalse(result['live']['confirmed'])
            self.assertEqual(result['candidate']['confirmed'], second == 42)
        self.assertEqual(record['detections'], [])
        self.assertEqual(model.predict.call_count, 2)

    def test_live_view_publishes_only_processed_pixels_before_completion(self):
        with patch('object_detection.threading.Thread'):
            detector = SharedObjectDetector('unused')
        original = np.zeros((1080, 960, 3), np.uint8)
        detector.submit('waiting', original, 1, [(1, 1, 30, 40)])
        self.assertFalse(detector.submit('waiting', original, 100, [(1, 1, 30, 40)]))
        queued_id = detector.queue_snapshot()['waiting'][0]['frame_id']
        self.assertIsNone(detector.input_preview(queued_id))
        detector.processing_sample = ('in-flight', original)
        self.assertFalse(detector.queue_snapshot()['processing_input_ready'])
        pixels = np.full((960, 960, 3), 114, np.uint8)
        detector._capture_processing_input(pixels)
        with patch.object(webapp, 'OBJECT_DETECTOR', detector):
            handler = Mock(path='/api/detector/queue')
            webapp.SecurityCameraWebHandler.do_GET(handler)
            snapshot = handler.send_json.call_args.args[0]
            self.assertEqual(snapshot['dropped'], 1)
            self.assertEqual(len(snapshot['waiting']), 1)
            self.assertTrue(snapshot['processing_input_ready'])
            self.assertIs(detector.input_preview(snapshot['processing_frame_id']), pixels)
            self.assertIsNone(snapshot['last_processed'])
            handler.path = '/api/detector/input/' + queued_id
            webapp.SecurityCameraWebHandler.do_GET(handler)
            handler.send_error.assert_called_once()
            handler.path = '/api/detector/frame/' + queued_id
            webapp.SecurityCameraWebHandler.do_GET(handler)
            handler.send_header.assert_any_call('Content-Type', 'image/jpeg')
        detector.processing_sample = None
        detector.last_processed = ('in-flight', 'camera', original, [], False)
        self.assertTrue(detector.queue_snapshot()['last_processed']['input_ready'])
        self.assertNotIn('sharedDetectorPreviews', webapp.INDEX_HTML)
        self.assertIn('Queued · original frame', webapp.INDEX_HTML)
        self.assertIn('Analyzing · YOLO input', webapp.INDEX_HTML)
