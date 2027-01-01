import unittest
from fractions import Fraction
from unittest.mock import Mock, patch

import numpy as np

from detector_geometry import StreamGeometry, archive_record, capture_sar, load_profiles, project_regions, resolve_view, stream_key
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

    def test_explicit_metadata_and_invalid_profiles(self):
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
        for cfg in [{'display': '4:0'}, {'display': '16:0'}, {'display': '16:9', 'mirror': 'false'}]:
            self.assertIsNone(resolve(cfg))
        with patch.dict('os.environ', DETECTOR_VIEW_PROFILES='broken'):
            self.assertEqual(load_profiles(), {})

    def test_auto_wide_stream_uses_zoom_without_stretching(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        geometry = StreamGeometry({}, self.url, 'manual:301', 'direct')
        for sar in (None, Fraction(1)):
            self.assertIs(geometry.normalize(frame, sar, 'auto'), frame)
            view = MotionView(Mock(), [(70, 80, 40, 50)], geometry.view)
            self.assertIsNotNone(view.window(frame))
        geometry.resolve(frame, None, 'native')
        self.assertIsNone(geometry.view)
        geometry.resolve(frame[:, :960], None, 'auto')
        self.assertIsNone(geometry.view)

    def test_decoded_dimensions_alone_do_not_select_a_ratio(self):
        frame = np.zeros(self.shape, np.uint8)
        direct = StreamGeometry({}, self.url, 'manual:301', 'direct')
        for sar in (None, Fraction(1), Fraction(90)):
            self.assertIs(direct.normalize(frame, sar), frame)
        self.assertEqual(direct.normalize(frame, Fraction(2)).shape, (1080, 1920, 3))
        self.assertIs(direct.normalize(frame), frame)
        pal = np.zeros((576, 720, 3), np.uint8)
        self.assertEqual(direct.normalize(pal, Fraction(16, 15)).shape, (576, 768, 3))
        self.assertEqual(direct.normalize(pal, Fraction(64, 45)).shape, (576, 1024, 3))

    def test_camera_override_beats_wrong_metadata_and_does_not_leak(self):
        profiles = {self.key: {'display': '4:3'}}
        frame = np.zeros(self.shape, np.uint8)
        direct = StreamGeometry(profiles, self.url, 'manual:301', 'direct')
        corrected = direct.normalize(frame, Fraction(2))
        self.assertEqual(corrected.shape, (1080, 1440, 3))
        self.assertIs(direct.normalize(corrected), corrected)
        for camera, role in [('manual:301', 'paired'), ('manual:101', 'direct')]:
            other = StreamGeometry(profiles, self.url, camera, role)
            self.assertIs(other.normalize(frame), frame)
        native = StreamGeometry({self.key: {'display': 'native'}}, self.url, 'manual:301', 'direct')
        self.assertIs(native.normalize(frame, Fraction(2)), frame)

    def test_original_coordinates_and_normalized_zoom_reconstruction(self):
        import cv2
        import json
        import tempfile
        from pathlib import Path
        import webapp
        original = np.random.default_rng(5).integers(0, 256, size=self.shape, dtype=np.uint8)
        resolver = StreamGeometry({}, self.url, 'manual:301', 'direct')
        frame = resolver.normalize(original, Fraction(2))
        model = Mock()
        model.predict.return_value = []
        regions = [(500, 468, 152, 40)]
        view = MotionView(model, regions, resolver.view)
        view.predict(frame)
        record = archive_record(dict(detector_view=view.metadata, motion_regions=regions,
                                detections=[dict(label='car', box=[550, 430, 620, 480])]), frame, original)
        self.assertEqual(record['detections'][0]['box'], [275, 430, 310, 480])
        self.assertEqual(record['motion_regions'], [(250, 468, 76, 40)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'frame_test.png'
            self.assertTrue(cv2.imwrite(str(path), original))
            path.with_suffix('.json').write_text(json.dumps(record))
            for endpoint, expected in [('display', frame), ('view', model.predict.call_args.args[0])]:
                handler = Mock(path=f'/api/detector/{endpoint}/frame_test.png')
                with patch.object(webapp, 'media_path_for_name', return_value=path):
                    webapp.SecurityCameraWebHandler.do_GET(handler)
                data, _ = handler.send_assessment_content.call_args.args
                np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(data, np.uint8), 1), expected)
            np.testing.assert_array_equal(cv2.imread(str(path)), original)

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

    def test_native_capture_projects_motion_and_preview_without_expansion(self):
        import cv2
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock
        import security_camera_core as core

        raw = np.zeros(self.shape, np.uint8)
        cap = MagicMock()
        cap.read.return_value = (True, raw)
        cap.get.return_value = 20
        recorder = MagicMock()
        recorder.observe.return_value = []
        output = []
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(core, 'OUTPUT_DIR', Path(folder)), \
             patch.object(core, 'open_rtsp_capture', return_value=cap), \
             patch.object(core, 'load_profiles', return_value={self.key: {'display': '16:9'}}), \
             patch.object(core, 'PREVIEW_EVERY_N_FRAMES', 1), \
             patch.object(core, 'MOTION_WARMUP_SECONDS', 0), \
             patch.object(core, 'MOTION_MAX_CLIPS', 0), \
             patch.object(core, 'MotionPreRoll') as buffer, \
             patch.object(core, 'detect_motion', return_value=[(250, 234, 76, 20)]) as detect, \
             patch('object_detection.ObjectClipRecorder', return_value=recorder):
            core.run_detection(self.url, 'cam', lambda: bool(output), output.append,
                               object_detector=MagicMock(), object_source_id='manual:301',
                               motion_algorithm='background')
        frame = recorder.observe.call_args.args[0]
        self.assertIs(frame, buffer.return_value.add.call_args.args[1])
        self.assertIs(frame, raw)
        self.assertEqual(recorder.observe.call_args.kwargs['detector_view']['display_size'], (1920, 1080))
        self.assertEqual(recorder.observe.call_args.args[3], [(250, 468, 76, 40)])
        self.assertEqual(detect.call_args.args[0].shape, (540, 960, 3))
        self.assertEqual(detect.call_args.args[2].min_motion_area, 500)
        self.assertEqual(cv2.imdecode(np.frombuffer(output[0], np.uint8), 1).shape, (540, 960, 3))
        self.assertFalse(raw.any())
        self.assertFalse(frame.any())

    def test_native_queue_zoom_evidence_and_archive(self):
        import cv2
        import json
        import tempfile
        from pathlib import Path
        import webapp
        from arm_detector import Arm960

        class Done(BaseException):
            pass

        raw = np.random.default_rng(9).integers(0, 256, self.shape, np.uint8)
        geometry = StreamGeometry({}, self.url, 'manual:301', 'direct')
        geometry.resolve(raw, Fraction(2))
        for regions, zoom in [([(250, 468, 76, 40)], True), ([(0, 0, 960, 1080)], False)]:
            model = Mock(spec=Arm960)
            model._can_preview = False
            model.predict.return_value = [dict(label='person', box=[100, 50, 150, 100], confidence=.9)]
            with patch('object_detection.threading.Thread'):
                detector = SharedObjectDetector('unused')
            detector.submit('a', raw, 1, regions, detector_view=geometry.view)
            frame_id = detector.pending['a'][7]
            self.assertEqual(detector.pending['a'][0].shape, raw.shape)
            self.assertEqual(detector.preview_frame(frame_id).shape, (540, 960, 3))
            with patch('object_detection.load_live_model', return_value=model), \
                 patch('analyzed_frames.AnalyzedFrames') as archive, \
                 patch.object(detector.condition, 'wait_for', side_effect=[True, Done]), \
                 self.assertRaises(Done):
                detector._run()
            model.predict.assert_called_once()
            _, _, saved, record = archive.return_value.submit.call_args.args
            np.testing.assert_array_equal(saved, raw)
            self.assertEqual(record['display_size'], (1920, 1080))
            self.assertEqual(record['motion_regions'], regions)
            result = detector.take('a')
            self.assertEqual(result[3].shape, (1080, 1920, 3))
            self.assertEqual(result[2][0][1][0], record['detections'][0]['box'][0]*2)
            self.assertEqual(detector.preview_frame(frame_id).shape, (540, 960, 3))
            if not zoom:
                self.assertEqual(model.predict.call_args.args[0].shape, (1080, 1920, 3))
                continue
            self.assertEqual(record['detector_view']['window_space'], 'decoded')
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'frame_test.png'
                cv2.imwrite(str(path), saved)
                path.with_suffix('.json').write_text(json.dumps(record))
                handler = Mock(path='/api/detector/view/frame_test.png')
                with patch.object(webapp, 'media_path_for_name', return_value=path):
                    webapp.SecurityCameraWebHandler.do_GET(handler)
                data, _ = handler.send_assessment_content.call_args.args
                np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(data, np.uint8), 1),
                                              model.predict.call_args.args[0])
