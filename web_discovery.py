"""Time-limited browser discovery. Camera credentials travel on stdin only."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from camera_discovery import DiscoveredStream, build_probe_rtsp_url, iter_probe_channels

HIK_PATH = '/Streaming/Channels/{channel}'
SCAN_SECONDS = 25


def discover(settings):
    deadline = time.monotonic() + SCAN_SECONDS
    node = (os.getenv('HIKVISION_NODE_BINARY') or shutil.which('node') or shutil.which('nodejs')
            or str(Path.home() / '.local/share/securitycamera/node/bin/node'))
    if settings.get('rtsp_path_template', HIK_PATH) == HIK_PATH and Path(node).is_file():
        # Substreams first, since the recorder uses them for motion detection.
        channels = sorted(iter_probe_channels(HIK_PATH), key=lambda item: item[2].endswith('01'))
        urls = [(ch, build_probe_rtsp_url(dict(settings, rtsp_path_template=HIK_PATH), ch))
                for _, _, ch in channels]
        helper = Path(__file__).parent / 'hikvision' / 'discover.js'
        result = run_helper([node, str(helper)], urls, 15)
        if result.get('error') == 'access':
            raise ValueError('DVR rejected access. Check the username, password and RTSP permissions.')
        if result.get('error') == 'unreachable':
            raise ValueError('Cannot reach the DVR. Check the IP address and RTSP port.')
        tracks = dict(result['tracks'])
        if tracks:
            streams = [DiscoveredStream(
                label=f'Camera {number} {name} ({ch}, {tracks[ch]})',
                stream_id=f'manual:{ch}', rtsp_path_template=HIK_PATH, channel=ch, source='rtsp_probe')
                for number, name, ch in channels if ch in tracks]
            message = f'DVR advertised {len(streams)} video streams. Start a stream to check playback.'
            if result.get('partial'):
                message += ' Discovery timed out before checking all channels.'
            return streams, [message]

    # Keep legacy discovery for other devices. A hung native decoder must be
    # terminated, not left holding a connection after the browser times out.
    result = run_helper([sys.executable, str(Path(__file__).resolve())], settings,
                        max(0.1, deadline - time.monotonic()))
    return [DiscoveredStream(**s) for s in result['streams']], result['messages']


def run_helper(command, data, timeout):
    result = subprocess.run(command, input=json.dumps(data), text=True, timeout=timeout,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    return json.loads(result.stdout)


if __name__ == '__main__':
    from camera_discovery import discover_nvr_streams
    from security_camera_core import can_open_rtsp_channel
    messages = []
    streams = discover_nvr_streams(json.load(sys.stdin), can_open_rtsp_channel, messages.append)
    print(json.dumps(dict(streams=[vars(s) for s in streams], messages=messages)))
