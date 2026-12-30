import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cloud_upload import upload_file, CloudUploadConfig, build_upload_url_request, complete_clip_upload


class CloudUploadConfigTests(unittest.TestCase):
    def test_muted_alert_does_not_retry_uploaded_clip(self):
        config = CloudUploadConfig(api_base_url='https://example.test', device_id='example', device_token='secret')
        with tempfile.TemporaryDirectory() as directory:
            clip = Path(directory) / 'clip.mp4'
            clip.write_bytes(b'clip')
            with patch('cloud_upload.post_json', return_value={'upload_url': 'https://example.test', 'clip_id': 'clip'}), patch(
                'cloud_upload.upload_to_blob', return_value=True
            ), patch('cloud_upload.complete_clip_upload', return_value={'whatsapp_alert': 'skipped_muted'}):
                self.assertTrue(upload_file(str(clip), {'scenario': 'object_detected'}, config=config))

    def test_empty_inherited_values_do_not_mask_dotenv_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            env = Path(directory) / '.env'
            env.write_text('API_BASE_URL=https://example.test\nDEVICE_ID=example\nDEVICE_TOKEN=secret\n')
            with patch('app_config.dotenv_candidate_paths', return_value=(env,)), \
                 patch.dict('os.environ', {'API_BASE_URL': '', 'DEVICE_ID': '', 'DEVICE_TOKEN': ''}):
                config = CloudUploadConfig.from_environment()
                self.assertEqual(config.api_base_url, 'https://example.test')
                self.assertEqual(config.device_id, 'example')
                self.assertEqual(config.device_token, 'secret')

    def test_nonempty_environment_takes_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            env = Path(directory) / '.env'
            env.write_text('API_BASE_URL=https://file.test\nDEVICE_ID=file\nDEVICE_TOKEN=file\n')
            with patch('app_config.dotenv_candidate_paths', return_value=(env,)), \
                 patch.dict('os.environ', {'API_BASE_URL': 'https://env.test', 'DEVICE_ID': 'env', 'DEVICE_TOKEN': 'env'}):
                config = CloudUploadConfig.from_environment()
                self.assertEqual(config.api_base_url, 'https://env.test')
                self.assertEqual(config.device_id, 'env')
                self.assertEqual(config.device_token, 'env')


    def test_detection_evidence_is_sent_only_at_completion(self):
        config = CloudUploadConfig('https://example.test', 'device', 'token')
        details = {'blob_url': 'https://example.test/clip.mp4'}
        with tempfile.TemporaryDirectory() as directory, patch('cloud_upload.post_json') as post:
            clip = Path(directory) / 'clip.mp4'
            clip.touch()
            for metadata, field, expected in [
                ({'detection_frame_index': 0}, 'detection_frame_index', 0),
                ({'detection_frame_path': Path(directory) / 'trigger.jpg'}, 'detection_frame_jpeg', 'encoded'),
            ]:
                with self.subTest(field=field), patch('cloud_upload.encode_detection_frame', return_value='encoded'):
                    upload = build_upload_url_request(config, clip, 'video/mp4', metadata)
                    self.assertTrue(upload.keys().isdisjoint(metadata))
                    complete_clip_upload(config, 'clip_123', clip, details, metadata)
                    self.assertEqual(post.call_args.args[1], '/clips/clip_123/complete')
                    self.assertEqual(post.call_args.args[2][field], expected)

    def test_original_jpeg_is_preferred_and_invalid_jpeg_falls_back_to_clip_index(self):
        config = CloudUploadConfig('https://example.test', 'device', 'token')
        details = {'blob_url': 'https://example.test/clip.mp4'}
        with tempfile.TemporaryDirectory() as directory, patch('cloud_upload.post_json') as post:
            clip = Path(directory) / 'clip.mp4'
            clip.touch()
            original = clip.with_suffix('.vlm.jpg')
            jpeg = b'\xff\xd8original\xff\xd9'
            original.write_bytes(jpeg)
            metadata = {'detection_frame_jpeg_path': original, 'detection_frame_index': 37}
            self.assertTrue(build_upload_url_request(config, clip, 'video/mp4', metadata).keys().isdisjoint(metadata))
            complete_clip_upload(config, 'clip_123', clip, details, metadata)
            sent = post.call_args.args[2]
            self.assertEqual(base64.b64decode(sent['detection_frame_jpeg']), jpeg)
            self.assertNotIn('detection_frame_index', sent)
            self.assertEqual(post.call_args.kwargs['timeout'], 180)

            original.write_bytes(b'corrupt image')
            complete_clip_upload(config, 'clip_123', clip, details, metadata)
            sent = post.call_args.args[2]
            self.assertEqual(sent['detection_frame_index'], 37)
            self.assertNotIn('detection_frame_jpeg', sent)
