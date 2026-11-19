import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'score_detection_candidates.py'
spec = importlib.util.spec_from_file_location('score_detection_candidates', SCRIPT)
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


class CandidateScoringTests(unittest.TestCase):
    def test_matching_counts_one_to_one_and_ignores_low_confidence(self):
        truth = [[0, 0, 10, 10], [20, 20, 30, 30]]
        boxes = [{'xyxy': [0, 0, 10, 10], 'confidence': 0.9},
                 {'xyxy': [0, 0, 10, 10], 'confidence': 0.8},
                 {'xyxy': [20, 20, 30, 30], 'confidence': 0.2}]
        self.assertEqual(score.score_frame(truth, boxes, 0.25, 0.5), (1, 1, 1))
        self.assertEqual(score.score_frame(truth, boxes, 0.2, 0.5), (2, 1, 0))

    def test_invalid_and_disjoint_boxes_have_zero_overlap(self):
        self.assertEqual(score.intersection_over_union([0, 0, 0, 0], [0, 0, 0, 0]), 0)
        self.assertEqual(score.intersection_over_union([0, 0, 1, 1], [2, 2, 3, 3]), 0)

    def test_cli_excludes_uncertain_frames_and_writes_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = {'frames': [{'file': 'a.jpg', 'status': 'visually_reviewed_approximate',
                                  'boxes': [{'xyxy': [0, 0, 10, 10]}]},
                                 {'file': 'b.jpg', 'status': 'uncertain', 'boxes': []}]}
            predictions = [{'frame': 'a.jpg', 'model': 'test', 'imgsz': 640, 'crop': 'full',
                            'boxes': [{'xyxy': [0, 0, 10, 10], 'confidence': 0.9}]},
                           {'frame': 'b.jpg', 'model': 'test', 'imgsz': 640, 'crop': 'full',
                            'boxes': [{'xyxy': [0, 0, 10, 10], 'confidence': 0.9}]}]
            (root / 'reviewed_boxes.json').write_text(json.dumps(labels))
            (root / 'candidate_predictions.json').write_text(json.dumps(predictions))
            subprocess.run([sys.executable, str(SCRIPT), str(root)], check=True, capture_output=True)
            data = json.loads((root / 'candidate_scores.json').read_text())
            self.assertEqual(len(data['results']), 3)
            self.assertEqual(data['results'][0]['frames'], 1)
            self.assertEqual(data['results'][0]['true_positive_boxes'], 1)
            self.assertEqual(data['results'][0]['false_positive_boxes'], 0)

    def test_duplicate_predictions_fail_instead_of_inflating_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'reviewed_boxes.json').write_text(json.dumps({'frames': [
                {'file': 'a.jpg', 'status': 'visually_reviewed_approximate', 'boxes': []}]}))
            row = {'frame': 'a.jpg', 'model': 'test', 'imgsz': 640, 'crop': 'full', 'boxes': []}
            (root / 'candidate_predictions.json').write_text(json.dumps([row, row]))
            result = subprocess.run([sys.executable, str(SCRIPT), str(root)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Duplicate frame', result.stderr)


if __name__ == '__main__':
    unittest.main()
