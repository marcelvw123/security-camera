import json
import tempfile
import unittest
from pathlib import Path
from archive_manager import ArchiveManager
from motion_clip_metadata import start_metadata, finish_metadata, update_metadata

class ArchiveManagerTests(unittest.TestCase):
    def test_detection_image_keeps_original_time_until_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'frame.jpg'
            path.write_bytes(b'jpeg')
            start_metadata(path, '2026-12-29T01:46:07+02:00', recording=False)
            manager = ArchiveManager(root/'queue.db', {'image':root})
            manager.scan()
            def verify(_id, _path, _kind, metadata, *_args):
                self.assertEqual(metadata['detections']['captured_at'], '2026-12-28T23:46:07+00:00')
                return True
            self.assertEqual(manager.outbox.process_one(verify), 'verified')
            self.assertFalse(list(root.glob('*.detections.json')))

    def test_active_clips_are_not_archived_and_interrupted_are_recovered(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root / 'motion_one.mp4'
            clip.write_bytes(b'video')
            start_metadata(clip)
            manager = ArchiveManager(root/'queue.db', {'motion':root}, transport=lambda *args: True)
            manager.scan()
            self.assertIsNone(manager.outbox.process_one(manager.transport))
            manager.recover_interrupted()
            manager.scan()
            self.assertEqual(manager.outbox.process_one(manager.transport), 'verified')
            self.assertFalse(clip.exists())
            self.assertFalse(Path(str(clip)+'.detections.json').exists())

    def test_alert_clip_is_retained_until_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root/'object_one.mp4'
            clip.write_bytes(b'video')
            start_metadata(clip)
            update_metadata(clip, ['person'], alerts=[{'label':'person'}])
            finish_metadata(clip)
            status = ['pending']
            manager = ArchiveManager(root/'queue.db', {'object':root}, transport=lambda *args: True,
                                     alert_status=lambda _path: status[0])
            manager.scan()
            self.assertEqual(manager.outbox.process_one(manager.transport), 'verified')
            self.assertTrue(clip.exists())
            status[0] = 'accepted'
            manager.scan()
            self.assertEqual(manager.outbox.process_one(manager.transport), 'verified')
            self.assertFalse(clip.exists())

class NewArchiveTests(unittest.TestCase):
    def test_new_only_uses_explicit_capture_times_and_preserves_old_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, new, unknown = [root/name for name in ('old.mp4', 'new.mp4', 'unknown.mp4')]
            for f in [old, new, unknown]:
                f.write_bytes(b'video')
            start_metadata(old, '2026-12-31T11:59:59+02:00', camera='Gate')
            start_metadata(new, '2026-12-31T12:00:01+02:00', camera='Gate', recording=False)
            manager = ArchiveManager(root/'queue.db', {'motion':root}, capture_from='2026-12-31T10:00:00Z')
            manager.recover_interrupted()
            manager.scan(now=9999999999)
            self.assertTrue(json.loads(Path(str(old)+'.detections.json').read_text())['recording'])
            self.assertEqual(manager.outbox.counts(), {'pending':1, 'failed':0, 'retained':0})
            self.assertEqual(manager.outbox.process_one(lambda _,path,*args: path == new.resolve()),'verified')
            self.assertTrue(old.exists() and unknown.exists())
            self.assertFalse(new.exists())
            self.assertFalse(manager.eligible({'captured_at':'2026-12-31T11:00:00','camera':'Gate'}))
