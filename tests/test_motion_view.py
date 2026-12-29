import unittest
from unittest.mock import Mock

import numpy as np

from object_detection import process_motion_frame
from motion_view import MotionView, MirroredModel, motion_window, predict_motion_view


class MotionViewTests(unittest.TestCase):
    def test_no_guess_for_portrait_or_empty_motion(self):
        for h, w, regions in [(1080, 960, [[40, 50, 40, 60]]), (540, 960, [])]:
            frame = np.zeros((h, w, 3), np.uint8)
            model = Mock()
            predict_motion_view(model, frame, regions)
            self.assertIs(model.predict.call_args.args[0], frame)

    def test_window_follows_motion_and_skips_global_changes(self):
        self.assertIsNone(motion_window([[0, 0, 960, 540]], 960, 540, 540))
        left = motion_window([[0, 0, 50, 60]], 960, 540, 540)
        right = motion_window([[900, 480, 60, 60]], 960, 540, 540)
        self.assertEqual(left[:2], (0, 0))
        self.assertEqual(right[0]+right[2], 960)
        self.assertEqual(right[1]+right[3], 540)

    def test_one_pass_maps_both_views_back_to_source(self):
        frame = np.zeros((1080, 960, 3), np.uint8)
        model = Mock()
        model.predict.return_value = [
            dict(label='person', box=[20, 20, 60, 80], confidence=.8),
            dict(label='person', box=[60, 620, 180, 800], confidence=.6),
            dict(label='person', box=[20, 522, 50, 680], confidence=.7),
            dict(label='car', box=[200, 610, 400, 810], confidence=.9),
            dict(label='person', box=[300, 620, 420, 800], confidence=.7)]
        items = predict_motion_view(model, frame, [[0, 0, 60, 100]], 16/9)
        self.assertEqual(model.predict.call_count, 1)
        self.assertEqual(model.predict.call_args.args[0].shape, (960, 960, 3))
        self.assertFalse(frame.any())
        self.assertEqual(len(items), 3)
        self.assertEqual(items.pop(0)['label'], 'car')
        self.assertEqual(items[0]['box'], [20, 40, 60, 160])
        np.testing.assert_allclose(items[1]['box'], [100, 40, 140, 160], atol=.3)

    def test_zoom_vehicles_obey_source_exclusions_and_borders(self):
        frame = np.zeros((1080, 960, 3), np.uint8)
        regions = [[250, 468, 76, 40]]
        for label in ('car', 'truck', 'bus', 'motorcycle'):
            with self.subTest(label=label):
                model = Mock()
                model.predict.return_value = [
                    dict(label=label, box=[510, 683, 615, 755], confidence=.8),
                    dict(label=label, box=[0, 683, 100, 755], confidence=.9),
                    dict(label=label, box=[150, 530, 300, 690], confidence=.9)]
                view = MotionView(model, regions, dict(display_ratio=16/9, mirror=False))
                results, _ = process_motion_frame(view, frame, regions)
                self.assertEqual(model.predict.call_count, 1)
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0][0], label)
                np.testing.assert_allclose(results[0][1], [275, 433, 310, 481], atol=.3)
                excluded, _ = process_motion_frame(view, frame, regions, [[.26, .35, .1, .15]])
                self.assertEqual(excluded, [])

    def test_vehicle_duplicates_match_once_across_views_only(self):
        model = Mock()
        model.predict.return_value = [
            dict(label='truck', box=[275, 216, 310, 241], confidence=.6),
            dict(label='car', box=[285, 216, 320, 241], confidence=.7),
            dict(label='car', box=[510, 683, 615, 755], confidence=.8),
            dict(label='person', box=[510, 683, 615, 755], confidence=.9)]
        items = predict_motion_view(model, np.zeros((1080, 960, 3), np.uint8),
                                    [[250, 468, 76, 40]], 16/9)
        self.assertCountEqual([(d['label'], d['confidence']) for d in items],
                              [('car', .8), ('car', .7), ('person', .9)])

    def test_mirror_restores_coordinates(self):
        model = Mock()
        model.predict.return_value = [dict(box=[10, 20, 100, 130])]
        self.assertEqual(MirroredModel(model).predict(np.zeros((200, 300, 3), np.uint8))[0]['box'],
                         [200, 20, 290, 130])
