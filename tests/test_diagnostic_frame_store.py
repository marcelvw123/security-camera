import tempfile
import unittest
import json
from pathlib import Path
import cv2
import numpy as np
from diagnostic_frame_store import DiagnosticFrameStore
from mac_verifier_monitor import MacVerifierMonitor
from verifier_client import VerificationResult

EVENT = {'event_id': '12345678-1234-4234-8234-123456789abc', 'camera': 'Camera /201',
         'source': 'mac', 'observed_at': '2026-11-18T18:00:00.123Z', 'person_count': 2}
BOXES = [{'xyxy': [2, 3, 20, 35], 'confidence': .85},
         {'xyxy': [25, 3, 45, 35], 'confidence': .77}]


class DiagnosticFrameTests(unittest.TestCase):
    def test_saves_annotated_frame_with_event_and_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiagnosticFrameStore(directory)
            frame = np.zeros((50, 60, 3), dtype=np.uint8)
            self.assertTrue(store.submit(EVENT, frame, BOXES))
            self.assertTrue(store.close(3))
            files = list(Path(directory).glob('candidate_*.jpg'))
            self.assertEqual(len(files), 1)
            self.assertIn('Camera_201_mac_candidate_12345678', files[0].name)
            self.assertGreater(cv2.imread(str(files[0])).sum(), 0)
            self.assertEqual(int(frame.sum()), 0)
            self.assertFalse(store.submit(EVENT, frame, BOXES))

    def test_mac_candidate_uses_verifier_frame(self):
        class Observer:
            def observe(self, *args, **kwargs): return EVENT
        saved = []
        monitor = object.__new__(MacVerifierMonitor)
        import threading
        monitor._lock = threading.Lock()
        monitor._labels = {'id': 'Camera /201'}
        monitor._candidate_observer = Observer()
        monitor._candidate_frame_sink = lambda event, frame, boxes: saved.append((event, frame, boxes))
        frame = np.zeros((50, 60, 3), dtype=np.uint8)
        response = {'detections': BOXES}
        monitor._on_result(VerificationResult('id', 1, 2, response, None, frame))
        self.assertIs(saved[0][1], frame)
        self.assertEqual(saved[0][0], EVENT)
        self.assertEqual(saved[0][2], BOXES)

    def test_rule_event_has_metadata_and_vehicle_class(self):
        with tempfile.TemporaryDirectory() as directory:
            store = DiagnosticFrameStore(directory)
            event = {**EVENT, 'event_type': 'vehicle_and_person', 'rule_label': 'Vehicle and person'}
            boxes = [BOXES[0], {**BOXES[1], 'class_name': 'car'}]
            self.assertTrue(store.submit(event, np.zeros((50, 60, 3), dtype=np.uint8), boxes))
            self.assertTrue(store.close(3))
            files = list(Path(directory).glob('candidate_*.json'))
            self.assertEqual(len(files), 1)
            meta = json.loads(files[0].read_text())
            self.assertEqual(meta['event_type'], 'vehicle_and_person')
            self.assertTrue((Path(directory) / meta['image_name']).is_file())


if __name__ == '__main__': unittest.main()
