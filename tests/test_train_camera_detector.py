import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import train_camera_detector as train


class TrainingDatasetChecks(unittest.TestCase):
    def test_negative_and_person_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            label = Path(tmp) / 'frame.txt'
            label.write_text('')
            train.validate_labels(label)
            label.write_text('0 0.5 0.5 0.2 0.3\n')
            train.validate_labels(label)
            label.write_text('0 0.1 0.5 0.4 0.3\n')
            with self.assertRaises(ValueError):
                train.validate_labels(label)

    def test_reject_identical_train_and_val_frames_and_missing_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ('train', 'val'):
                (root / 'images' / split).mkdir(parents=True)
                (root / 'labels' / split).mkdir(parents=True)
                (root / 'images' / split / 'one.jpg').write_bytes(b'same frame')
                (root / 'labels' / split / 'one.txt').write_text('')
            manifest = root / 'data.yaml'
            manifest.write_text(f'path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n')
            with patch.object(train, 'WORKSPACE', root):
                with self.assertRaisesRegex(ValueError, 'Identical image'):
                    train.inspect_dataset(manifest)
                (root / 'images' / 'val' / 'one.jpg').write_bytes(b'different frame')
                (root / 'labels' / 'val' / 'one.txt').unlink()
                with self.assertRaisesRegex(ValueError, 'Missing reviewed label'):
                    train.inspect_dataset(manifest)

    def test_reject_download_directive(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / 'data.yaml'
            manifest.write_text('download: https://example.test/data.zip\nnames:\n  0: person\n')
            with self.assertRaisesRegex(ValueError, 'download directive'):
                train.inspect_dataset(manifest)


if __name__ == '__main__':
    unittest.main()
