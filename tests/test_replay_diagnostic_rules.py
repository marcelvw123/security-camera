import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from replay_diagnostic_rules import replay


def frame(t, n):
    return {'clip_seconds': t, 'boxes': [{'xyxy': [i*100, 0, i*100+50, 100], 'confidence': .9} for i in range(n)]}


class ReplayTests(unittest.TestCase):
    def test_window_can_bridge_a_missed_sample(self):
        frames = [frame(0, 2), frame(2, 1), frame(4, 2)]
        self.assertEqual(replay(frames, mode='consecutive'), [])
        self.assertEqual([x['clip_seconds'] for x in replay(frames, mode='window')], [4])

    def test_window_expires_evidence_and_cooldown_limits_repeats(self):
        frames = [frame(0, 2), frame(10, 2), frame(12, 2), frame(14, 2), frame(16, 2)]
        self.assertEqual([x['clip_seconds'] for x in replay(frames, mode='window', cooldown_seconds=60)], [12])

    def test_rejects_nonmonotonic_timestamps(self):
        with self.assertRaises(ValueError):
            replay([frame(1, 2), frame(1, 2)])

    def test_persistent_false_boxes_still_trigger_window(self):
        # This documents a known limitation: counts alone cannot distinguish
        # persistent false detections from real people.
        frames = [frame(0, 2), frame(2, 2)]
        self.assertEqual([x['clip_seconds'] for x in replay(frames, mode='window')], [2])


if __name__ == '__main__':
    unittest.main()
