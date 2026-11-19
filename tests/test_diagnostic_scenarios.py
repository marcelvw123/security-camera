import time
import unittest
from diagnostic_scenarios import CandidateObserver, distinct_boxes


def box(x1, y1, x2, y2, confidence=.9):
    return {'xyxy': [x1, y1, x2, y2], 'confidence': confidence}


class CandidateTests(unittest.TestCase):
    def test_duplicate_boxes_are_not_two_people(self):
        first = box(0, 0, 100, 200)
        duplicate = box(5, 5, 95, 195, .8)
        self.assertEqual(len(distinct_boxes([first, duplicate])), 1)
        observer = CandidateObserver(confirmations=1)
        self.assertIsNone(observer.observe('camera', 'pi', time.monotonic(), [first, duplicate]))

    def test_confirm_cooldown_reset_and_separate_sources(self):
        received = []
        observer = CandidateObserver(received.append, confirmations=2, cooldown_seconds=60)
        boxes = [box(0, 0, 100, 200), box(200, 0, 300, 200)]
        now = time.monotonic()
        self.assertIsNone(observer.observe('c', 'pi', now-2, boxes))
        self.assertIsNotNone(observer.observe('c', 'pi', now-1, boxes))
        self.assertIsNone(observer.observe('c', 'pi', now-.5, boxes))
        self.assertIsNone(observer.observe('c', 'pi', now-.4, boxes))
        self.assertIsNone(observer.observe('c', 'mac', now-.3, boxes))
        self.assertIsNotNone(observer.observe('c', 'mac', now-.2, boxes))
        self.assertEqual([x['source'] for x in received], ['pi', 'mac'])

    def test_stale_and_out_of_order_frames_are_ignored(self):
        observer = CandidateObserver(confirmations=2, max_age_seconds=2)
        boxes = [box(0, 0, 100, 100), box(200, 0, 300, 100)]
        now = time.monotonic()
        self.assertIsNone(observer.observe('c', 'pi', now-4, boxes))
        self.assertIsNone(observer.observe('c', 'pi', now-1, boxes))
        self.assertIsNone(observer.observe('c', 'pi', now-1.5, boxes))
        self.assertIsNotNone(observer.observe('c', 'pi', now-.5, boxes))

    def test_streams_with_same_display_label_do_not_share_state(self):
        observer = CandidateObserver(confirmations=2)
        boxes = [box(0, 0, 100, 100), box(200, 0, 300, 100)]
        now = time.monotonic()
        self.assertIsNone(observer.observe('same', 'pi', now-1, boxes, camera_key='stream-a'))
        self.assertIsNone(observer.observe('same', 'pi', now-.9, boxes, camera_key='stream-b'))
        self.assertIsNotNone(observer.observe('same', 'pi', now-.8, boxes, camera_key='stream-a'))
        observer.unregister('same', 'pi', camera_key='stream-a')
        self.assertIsNotNone(observer.observe('same', 'pi', now-.7, boxes, camera_key='stream-b'))


if __name__ == '__main__':
    unittest.main()
