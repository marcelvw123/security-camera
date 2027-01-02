"""One independent viewer per allowed camera. No listening HTTP port or recorder controls."""
import asyncio
import io
import logging
import os
from fractions import Fraction
from time import monotonic, time
from urllib.parse import quote

import aiohttp
import av
from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, VideoStreamTrack
from aiortc.mediastreams import MediaStreamError

API = 'https://securitycamerasapi-d3cdb4b4fvhqbpdh.southafricanorth-01.azurewebsites.net/live'
LOCAL = 'http://127.0.0.1:8080'
STUN = 'stun:stun.cloudflare.com:3478'
log = logging.getLogger('iris.live')


class Preview(VideoStreamTrack):
    """Sample the existing preview. Never replay a stalled camera as live video."""
    def __init__(self, session, camera, origin=LOCAL, primary=True):
        super().__init__()
        self.http, self.camera, self.origin = session, camera, origin
        self.started = self.last = monotonic()
        self.width, self.interval = (768, 0.125) if primary else (384, 0.25)
        self.version = None
        self.next_read = self.started

    async def recv(self):
        while self.readyState == 'live':
            await asyncio.sleep(max(0, self.next_read - monotonic()))
            self.next_read = monotonic() + self.interval
            if monotonic() - self.last > 4:
                break
            async with self.http.get(self.origin + '/api/tv', timeout=2, allow_redirects=False) as r:
                r.raise_for_status()
                cameras = await r.json(content_type=None)
            version = next((c['version'] for c in cameras if c['id'] == self.camera and not c.get('state')), None)
            previous, self.version = self.version, version
            if previous is None or version is None or version == previous:
                continue
            url = self.origin + '/tv/frame/' + quote(self.camera, safe='')
            async with self.http.get(url, timeout=2, allow_redirects=False) as r:
                r.raise_for_status()
                data = await r.read()
            with av.open(io.BytesIO(data), format='mjpeg') as image:
                frame = next(image.decode(video=0))
                w = min(self.width, frame.width) // 2 * 2
                h = int(frame.height * w / frame.width) // 2 * 2
                frame = frame.reformat(width=w, height=h, format='yuv420p')
            self.last = monotonic()
            frame.pts = int((self.last - self.started) * 90000)
            frame.time_base = Fraction(1, 90000)
            return frame
        raise MediaStreamError


async def post(http, path, token, data):
    async with http.post(API + path, json=data, headers={'Authorization': 'Bearer ' + token},
                         allow_redirects=False, timeout=55 if path == '/poll' else 8) as r:
        if path in ('/pulse','/stop') and r.status in (401,403):
            return {'active': False}
        if r.status != 200:
            raise RuntimeError('HTTP ' + str(r.status))
        return await r.json()


async def serve(http, job, camera, request=post, origin=LOCAL, stun=STUN):
    from aiortc import RTCSessionDescription
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[RTCIceServer(stun)] if stun else []))
    track = Preview(http, camera, origin, job.get('primary', True))
    key = job['peer']
    started = monotonic()
    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=job['offer'], type='offer'))
        pc.addTrack(track)
        await pc.setLocalDescription(await pc.createAnswer())
        await request(http, '/answer', key, {'answer': pc.localDescription.sdp})
        log.info('Answer ready in %.2fs', monotonic() - started)
        connected = False
        while monotonic() - started < min(180, job.get("seconds", 180)):
            if pc.connectionState in ('closed', 'failed'):
                break
            if pc.connectionState == 'connected':
                if not connected:
                    log.info('WebRTC connected in %.2fs', monotonic() - started)
                    connected = True
                elif monotonic() - track.last > 5:
                    break
            elif monotonic() - started > 20:
                break
            await asyncio.sleep(3)
            if not (await request(http, '/pulse', key, {})).get('active'):
                break
    finally:
        track.stop()
        await pc.close()
        log.info('Session closed')
        try:
            await request(http, '/stop', key, {})
        except Exception:
            pass


async def camera_worker(http, device, recipient, camera, label):
    delay = 2
    while True:
        try:
            job = await post(http, '/poll', device, {'recipient': recipient, 'camera': label})
            if job.get('offer') and job.get('camera') == label:
                remaining = min(180, job['seconds'], job['expires'] / 1000 - time())
                if remaining > 0:
                    await asyncio.wait_for(serve(http, job, camera), remaining)
            delay = 2
        except Exception as error:
            log.warning('Live camera retry (%s)', type(error).__name__)
            await asyncio.sleep(delay)
            delay = min(60, delay * 2)


async def main():
    logging.basicConfig(level=logging.WARNING)
    log.setLevel(logging.INFO)
    device = os.environ['DEVICE_TOKEN']
    recipient = os.environ['IRIS_LIVE_RECIPIENT']
    allowed = {x.strip() for x in os.environ['IRIS_LIVE_CAMERA'].split(',') if x.strip()}
    workers = {}
    async with aiohttp.ClientSession() as http:
        try:
            while True:
                available = set()
                try:
                    async with http.get(LOCAL + '/api/tv', timeout=3, allow_redirects=False) as response:
                        response.raise_for_status()
                        cameras = await response.json(content_type=None)
                    labels = set()
                    for c in cameras:
                        if ('*' in allowed or c['id'] in allowed) and not c.get('state') and c.get('label'):
                            label = c['label'].strip()
                            if not label or label in labels:
                                raise ValueError('Live cameras require unique names')
                            labels.add(label)
                            available.add((c['id'], label))
                except Exception as error:
                    available.clear()
                    log.warning('Camera list unavailable (%s)', type(error).__name__)
                for identity in workers.keys() - available:
                    workers.pop(identity).cancel()
                for identity in available - workers.keys():
                    workers[identity] = asyncio.create_task(camera_worker(http, device, recipient, *identity))
                await asyncio.sleep(5)
        finally:
            for task in workers.values():
                task.cancel()
            await asyncio.gather(*workers.values(), return_exceptions=True)


if __name__ == '__main__':
    asyncio.run(main())
