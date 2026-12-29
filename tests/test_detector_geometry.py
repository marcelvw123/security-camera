import unittest
from fractions import Fraction
from unittest.mock import Mock, patch

import numpy as np

from detector_geometry import capture_sar, load_profiles, project_regions, resolve_view, stream_key
from motion_view import MotionView
from object_detection import SharedObjectDetector, process_detector_sample


class DetectorGeometryTests(unittest.TestCase):
    url = 'rtsp://user:secret@dvr-a:554/Streaming/Channels/301?token=private'
    shape = (1080, 960, 3)
    key = 'dvr-a:554/manual:301/direct/960x1080'

    def test_same_channel_different_recorders_and_streams(self):
        self.assertEqual(stream_key(self.url, 'manual:301', 'direct', self.shape), self.key)
        profiles = {self.key: {'display': '16:9', 'mirror': True},
                    self.key.replace('dvr-a', 'dvr-b'): {'display': '3:2'}}
        def resolve(url=self.url, role='direct', shape=self.shape):
            return resolve_view(profiles, url, 'manual:301', role, shape, None)
        self.assertFalse(resolve()['mirror'])
        self.assertEqual(resolve(self.url.replace('dvr-a', 'dvr-b'))['display_ratio'], 1.5)
        self.assertIsNone(resolve(self.url.replace('dvr-a', 'dvr-c')))
        self.assertIsNone(resolve(role='paired'))
        self.assertIsNone(resolve(shape=(544, 480, 3)))

    def test_only_trust_metadata_on_configured_streams(self):
        cap = Mock()
        cap.get.side_effect = [2., 1., 0., 0.]
        sar = capture_sar(cap)
        self.assertEqual(sar, Fraction(2, 1))
        self.assertIsNone(capture_sar(cap))
        def resolve(cfg, sample=sar):
            return resolve_view({self.key: cfg}, self.url, 'manual:301', 'direct', self.shape, sample)
        self.assertEqual(resolve({'display': 'metadata'})['display_ratio'], 16/9)
        self.assertIsNone(resolve({'display': 'metadata'}, None))
        self.assertIsNone(resolve({'display': 'metadata'}, Fraction(1, 1)))
        self.assertIsNone(resolve(None))
        for cfg in [{'display': '4:3'}, {'display': '16:0'}, {'display': '16:9', 'mirror': 'false'}]:
            self.assertIsNone(resolve(cfg))
        with patch.dict('os.environ', DETECTOR_VIEW_PROFILES='broken'):
            self.assertEqual(load_profiles(), {})

    def test_paired_motion_and_native_fallback(self):
        boxes = project_regions([(5, 10, 20, 30)], (540, 480, 3), self.shape)
        self.assertEqual(boxes, [(10, 20, 40, 60)])
        model = Mock()
        frame = np.zeros(self.shape, np.uint8)
        view = MotionView(model, [(0, 0, 960, 1080)], {'display_ratio': 16/9, 'mirror': True})
        view.predict(frame)
        self.assertIs(model.predict.call_args.args[0], frame)
        self.assertEqual(view.metadata['mode'], 'native')

    def test_queued_profile_is_per_frame_and_zones_use_source_coordinates(self):
        with patch('object_detection.threading.Thread'):
            detector = SharedObjectDetector('unused')
        frame = np.zeros(self.shape, np.uint8)
        frame[:, 0:100] = 255
        profile = resolve_view({self.key: {'display': '16:9', 'mirror': True}},
                               self.url, 'manual:301', 'direct', self.shape, None)
        boxes = [(5, 10, 20, 30)]
        detector.submit('a', frame, 1, boxes, detector_view=profile)
        detector.submit('b', frame, 1, boxes)
        self.assertIsNone(detector.pending['b'][-1])
        model = Mock()
        model.predict.return_value = [dict(label='person', box=[500, 205, 520, 260], confidence=.8)]
        view = MotionView(model, boxes, detector.pending['a'][-1])
        _, result = process_detector_sample(view, frame, 'motion', boxes,
                                           '2026-12-28T21:56:42+02:00', [[.52, .46, .05, .07]])
        self.assertEqual(result['instant_people_by_area'][0][0]['box'], [500, 410, 520, 520])
        self.assertEqual(view.metadata['window_xywh'], (0, 0, 320, 267))
        self.assertFalse(view.metadata['mirror'])
        canvas = model.predict.call_args.args[0]
        for row in (0, 600):
            self.assertTrue(canvas[row, 0].all())
            self.assertFalse(canvas[row, -1].any())
        self.assertFalse(frame[0, -1].any())
        self.assertEqual(model.predict.call_count, 1)

    def test_archived_detector_view_matches_inference_pixels(self):
        import cv2
        import json
        from pathlib import Path
        import tempfile
        import webapp

        frame = np.random.default_rng(7).integers(0, 256, size=self.shape, dtype=np.uint8)
        model = Mock()
        model.predict.return_value = []
        view = MotionView(model, [(300, 150, 20, 50)], {'display_ratio': 16/9, 'mirror': True})
        view.predict(frame)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'frame_test.png'
            self.assertTrue(cv2.imwrite(str(path), frame))
            path.with_suffix('.json').write_text(json.dumps({'detector_view': view.metadata}))
            handler = Mock(path='/api/detector/view/frame_test.png')
            with patch.object(webapp, 'media_path_for_name', return_value=path):
                webapp.SecurityCameraWebHandler.do_GET(handler)
            body, mime = handler.send_assessment_content.call_args.args
            self.assertEqual(mime, 'image/png')
            preview = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(preview, model.predict.call_args.args[0])
            np.testing.assert_array_equal(cv2.imread(str(path)), frame)
