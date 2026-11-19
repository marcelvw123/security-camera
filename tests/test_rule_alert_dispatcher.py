import json
import tempfile
import threading
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch

from cloud_upload import CloudUploadConfig
from rule_alert_dispatcher import RuleAlertDispatcher, upload_rule_video

CONFIG = CloudUploadConfig('https://example.test', 'device-1', 'private-token')
def event():
    return {'event_id':'12345678-1234-4234-8234-123456789abc', 'camera':'Camera /701',
            'event_type':'vehicle_overnight', 'rule_label':'Vehicle between 21:00 and 06:00',
            'observed_at':datetime.now(timezone.utc).isoformat(timespec='milliseconds')}

class AlertTests(unittest.TestCase):
    def test_existing_template_receives_video_and_rule_metadata(self):
        calls=[]
        def post(_config, endpoint, payload):
            calls.append((endpoint, payload))
            if endpoint == '/clips/upload-url':
                return {'upload_url':'https://blob.test/upload', 'blob_url':'https://blob.test/video', 'clip_id':'clip_test'}
            return {'whatsapp_alert':'sent'}
        with tempfile.TemporaryDirectory() as d:
            clip=Path(d)/'event.mp4';clip.write_bytes(b'video')
            with patch('rule_alert_dispatcher.post_json', side_effect=post), patch('rule_alert_dispatcher.upload_to_blob', return_value=True):
                self.assertEqual(upload_rule_video(CONFIG,event(),clip),'provider_accepted')
            self.assertEqual(calls[0][1]['scenario'],'vehicle_overnight')
            self.assertIn('Camera /701 - Vehicle between',calls[0][1]['source_name'])
            self.assertFalse(calls[0][1]['upload_on_motion'])
            self.assertEqual(calls[1][0],'/clips/clip_test/complete')

    def test_unknown_completion_is_not_retried(self):
        with tempfile.TemporaryDirectory() as d:
            clip=Path(d)/'event.mp4';clip.write_bytes(b'video')
            with patch('rule_alert_dispatcher.post_json',side_effect=[{'upload_url':'https://x','blob_url':'https://y','clip_id':'clip'},None]) as post, patch('rule_alert_dispatcher.upload_to_blob',return_value=True):
                self.assertEqual(upload_rule_video(CONFIG,event(),clip),'completion_unknown')
                self.assertEqual(post.call_count,2)

    def test_dispatcher_sends_once_per_rule_and_camera_cooldown(self):
        sent=threading.Event()
        def maker(_image, path): path.write_bytes(b'video')
        def upload(_config, _event, _path): sent.set();return 'provider_accepted'
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);image=path/'a.jpg';image.write_bytes(b'image');meta=path/'a.json';meta.write_text('{}')
            dispatcher=RuleAlertDispatcher(CONFIG,cooldown_seconds=300,video_maker=maker,uploader=upload)
            self.assertEqual(dispatcher.submit(event(),image,meta),'queued')
            self.assertEqual(dispatcher.submit(event(),image,meta),'rate_limited')
            self.assertTrue(sent.wait(3));self.assertTrue(dispatcher.close(3))
            self.assertEqual(json.loads(meta.read_text())['whatsapp_status'],'provider_accepted')

    def test_expired_events_do_not_send(self):
        calls=[]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);image=path/'a.jpg';image.write_bytes(b'image');meta=path/'a.json';meta.write_text('{}')
            item=event();item['observed_at']=(datetime.now(timezone.utc)-timedelta(minutes=10)).isoformat(timespec='milliseconds')
            dispatcher=RuleAlertDispatcher(CONFIG,video_maker=lambda *_:calls.append('video'),uploader=lambda *_:calls.append('send'))
            self.assertEqual(dispatcher.submit(item,image,meta),'queued');self.assertTrue(dispatcher.close(3))
            self.assertEqual(calls,[]);self.assertEqual(json.loads(meta.read_text())['whatsapp_status'],'expired')

    def test_muted_rule_never_sends_but_other_rules_remain_enabled(self):
        sent=[]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);image=path/'a.jpg';image.write_bytes(b'image');meta=path/'a.json';meta.write_text('{}')
            dispatcher=RuleAlertDispatcher(CONFIG, disabled_rules={'vehicle_overnight'},
                video_maker=lambda _image, clip:clip.write_bytes(b'video'),
                uploader=lambda _config, item, _path:sent.append(item['event_type']) or 'provider_accepted')
            self.assertEqual(dispatcher.submit(event(),image,meta),'muted')
            other={**event(),'event_type':'two_people'}
            self.assertEqual(dispatcher.submit(other,image,meta),'queued')
            self.assertTrue(dispatcher.close(3))
            self.assertEqual(sent,['two_people'])

if __name__ == '__main__': unittest.main()
