"""Authenticated access to this device's diagnostic archive."""
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from uuid import UUID
from video_compat import ffmpeg_executable

import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen
from cloud_upload import CloudUploadConfig


def archive_request(path, payload=None, config=None, *, jpeg=False, timeout=5):
    config = config or CloudUploadConfig.from_environment()
    if config is None:
        return None
    request = Request(urljoin(config.api_base_url + '/', path.lstrip('/')),
        data=None if payload is None else json.dumps(payload).encode('utf-8'),
        headers={'Authorization': f'Bearer {config.device_token}', 'X-Device-ID': config.device_id,
                 'Content-Type': 'application/json'}, method='GET' if payload is None else 'POST')
    try:
        with urlopen(request, timeout=timeout) as response:
            if jpeg:
                if response.headers.get_content_type() != "image/jpeg":
                    return None
                frame = response.read(1024 * 1024 + 1)
                return frame if 0 < len(frame) <= 1024 * 1024 else None
            return json.load(response)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError):
        return None


def list_archive(kind, offset=0):
    return archive_request('/archive?' + urlencode({'kind': kind, 'offset': offset}))


# A range probe and subsequent seeks must read the same file. Open each
# reader under the lock so eviction cannot interrupt playback on the Pi.
_video_lock = threading.Lock()
_video_cache = {}
_MAX_VIDEO_BYTES = 80 * 1024 * 1024


def open_activity_video(media_id, *, disconnected=lambda: False):
    media_id = str(UUID(media_id))
    grant = archive_request(f'/archive/{media_id}/read', timeout=12)
    url = (grant or {}).get('read_url')
    if not url or not url.startswith('https://'):
        return None
    with _video_lock:
        # A new selection can close this request while another clip converts.
        if disconnected():
            return None
        if media_id in _video_cache:
            return (Path(_video_cache[media_id].name) / 'play.mp4').open('rb')
        ffmpeg = ffmpeg_executable()
        if not ffmpeg:
            return None
        while len(_video_cache) >= 2:
            _video_cache.pop(next(iter(_video_cache))).cleanup()
        folder = tempfile.TemporaryDirectory(prefix='iris-play-')
        source = Path(folder.name) / 'source.mp4'
        output = source.with_name('play.mp4')
        try:
            deadline = time.monotonic() + 45
            with urlopen(url, timeout=15) as response, source.open('wb') as dest:
                if response.headers.get_content_type() not in ('video/mp4', 'application/octet-stream'):
                    return None
                while chunk := response.read(256 * 1024):
                    if disconnected() or dest.tell() + len(chunk) > _MAX_VIDEO_BYTES or time.monotonic() > deadline:
                        return None
                    dest.write(chunk)
                if dest.tell() != int(response.headers.get('Content-Length', dest.tell())):
                    return None
            if disconnected():
                return None
            subprocess.run([
                ffmpeg, '-nostdin', '-loglevel', 'error', '-protocol_whitelist', 'file,pipe',
                '-threads', '1', '-f', 'mov', '-i', str(source), '-map', '0:v:0', '-an',
                '-vf', "scale=trunc(min(960\\,iw)/2)*2:-2", '-pix_fmt', 'yuv420p',
                '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '25', '-threads', '1',
                '-fs', str(_MAX_VIDEO_BYTES), '-movflags', '+faststart', str(output)
            ], timeout=120, check=True, stderr=subprocess.DEVNULL)
            source.unlink()
            if not 0 < output.stat().st_size < _MAX_VIDEO_BYTES:
                return None
            reader = output.open('rb')
            _video_cache[media_id] = folder
            return reader
        except (OSError, ValueError, URLError, subprocess.SubprocessError):
            return None
        finally:
            if media_id not in _video_cache:
                folder.cleanup()
