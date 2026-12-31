import json
import unittest
from unittest.mock import MagicMock, patch

import webapp


class ActivityPageTests(unittest.TestCase):
    def get(self, path, site='same-origin'):
        handler = MagicMock(path=path, headers={'Sec-Fetch-Site': site})
        webapp.SecurityCameraWebHandler.do_GET(handler)
        return handler

    def test_separate_timeline_page(self):
        self.assertIn('href="/activities"', webapp.INDEX_HTML)
        page = self.get('/activities?date=2026-12-31').send_html.call_args.args[0]
        self.assertIn('Africa/Johannesburg', page)
        self.assertIn('/api/activities?date=', page)
        self.assertNotIn('DEVICE_TOKEN', page)

    @patch('webapp.archive_request')
    def test_reject_invalid_or_cross_site(self, archive):
        for query in ['', 'date=2026-02-30', 'date=2026-01-01&date=2026-02-01']:
            handler = self.get('/api/activities?' + query)
            self.assertEqual(handler.send_json.call_args.args[1], 400)
        self.get('/api/activities?date=2026-12-31', 'cross-site').send_error.assert_called_once_with(403)
        archive.assert_not_called()

    @patch('webapp.CloudUploadConfig.from_environment')
    @patch('webapp.archive_request')
    def test_scope_and_outages(self, archive, config):
        url = '/api/activities?date=2026-12-31&device=other'
        config.return_value = None
        self.assertEqual(self.get(url).send_json.call_args.args[1], 503)
        archive.assert_not_called()
        config.return_value = object()
        archive.return_value = None
        self.assertEqual(self.get(url).send_json.call_args.args[1], 503)
        archive.assert_called_once_with('/activities?date=2026-12-31', config=config.return_value, timeout=25)
        archive.return_value = {'day':'2026-12-31','activities':[],'counts':{'skipped':0}}
        content = self.get(url).send_assessment_content.call_args.args[0]
        self.assertEqual(json.loads(content), archive.return_value)

    @patch('webapp.archive_request')
    def test_read_link_is_scoped_and_not_cached(self, archive):
        clip = 'clip_12345678-1122-3344-5566-123456789012'
        self.get('/api/activity-clip/bad').send_error.assert_called_once_with(404)
        self.get('/api/activity-clip/' + clip, 'cross-site').send_error.assert_called_once_with(403)
        archive.assert_not_called()
        archive.return_value = {'read_url':'https://example.test/clip'}
        h = self.get('/api/activity-clip/' + clip)
        archive.assert_called_once_with('/activities/clips/' + clip + '/read', timeout=12)
        h.send_response.assert_called_once_with(302)
        h.send_header.assert_any_call('Cache-Control','no-store')
        self.assertNotIn('href="/activities" target="_blank"', webapp.INDEX_HTML)

    @patch('webapp.open_activity_video')
    def test_archive_video_route(self, video):
        uid = '12345678-1122-3344-5566-123456789012'
        path = '/api/activity-video/' + uid + '.mp4'
        self.get(path, 'cross-site').send_error.assert_called_once_with(403)
        self.get(path + '/other').send_error.assert_called_once_with(404)
        video.assert_not_called()
        self.get(path).send_stream.assert_called_once_with(video.return_value, 'video/mp4')
        self.assertEqual(video.call_args.args, (uid,))
        video.return_value = None
        self.get(path).send_error.assert_called_once_with(503)

    def test_video_ranges(self):
        from io import BytesIO
        for value, body in [('0-1', b'ab'), ('2-999', b'cde'), ('-2', b'de'), ('4-', b'e')]:
            handler = MagicMock(headers={'Range': 'bytes=' + value})
            webapp.SecurityCameraWebHandler.send_stream(handler, BytesIO(b'abcde'), 'video/mp4')
            handler.send_response.assert_called_once_with(206)
            handler.wfile.write.assert_called_once_with(body)

    @patch('archive_client.urlopen')
    @patch('archive_client.archive_request', return_value={'read_url': 'https://example.test/video'})
    def test_skip_abandoned_conversion(self, grant, download):
        import archive_client
        result = archive_client.open_activity_video(
            '12345678-1122-3344-5566-123456789012', disconnected=lambda: True)
        self.assertIsNone(result)
        download.assert_not_called()

    @patch('webapp.CloudUploadConfig.from_environment')
    @patch('webapp.archive_request')
    def test_timeline_prunes_only_motion_without_detections(self, archive, config):
        def event(at, kind, labels):
            return {'type': 'person_detection' if labels else kind, 'observations': [
                {'at': at, 'labels': labels, 'evidence': [{'kind': kind}]}]}

        archive.return_value = {
            'day': '2026-12-31', 'counts': {'sources': 5, 'skipped': 0},
            'activities': [
                {'events': [event('01', 'motion', [])]},
                {'events': [event('02', 'motion', []), event('05', 'motion', ['person'])]},
                {'events': [event('03', 'image', []), event('04', 'object', [])]}]}
        handler = self.get('/api/activities?date=2026-12-31')
        body = json.loads(handler.send_assessment_content.call_args.args[0])
        self.assertEqual(body['counts'], {'sources': 3, 'observations': 3, 'events': 3,
                                          'activities': 2, 'skipped': 0})
        self.assertEqual([(a['firstObservedAt'], a['lastObservedAt']) for a in body['activities']],
                         [('03', '04'), ('05', '05')])
        self.assertEqual(body['activities'][1]['events'][0]['type'], 'person_detection')
        self.assertNotIn('value="motion"', webapp.ACTIVITY_HTML)
