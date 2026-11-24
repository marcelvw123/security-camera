"""Replay Blob clips and images through the camera app and compare alert decisions."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]


def download_fixture(container_url, sas, fixture, destination):
    blob_url = container_url.rstrip('/') + '/' + quote(fixture['blob'], safe='/')
    request = Request(f'{blob_url}?{sas}', headers={'If-Match': fixture['etag']})
    digest = hashlib.sha256()
    with urlopen(request, timeout=30) as response, destination.open('wb') as output:
        while chunk := response.read(1024 * 1024):
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != fixture['sha256']:
        raise ValueError('Fixture checksum did not match the manifest')


def replay_image(path, recorded_at, detector, source_id):
    import cv2

    frame = cv2.imread(str(path))
    if frame is None or frame.shape[0] * frame.shape[1] > 24000000:
        raise ValueError('Could not decode a supported replay image')
    try:
        if not detector.submit_scene(source_id, frame, time.monotonic(), recorded_at.isoformat()):
            raise RuntimeError('Object detector is unavailable')
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            result = detector.take(source_id)
            if result is not None:
                details = result[4]
                if details.get('error') or details.get('person_verification_error') or detector.health() != 'ready':
                    raise RuntimeError('Detector or person verifier failed during image replay')
                return details['scenarios']
            time.sleep(.05)
        raise RuntimeError('Image replay timed out')
    finally:
        detector.remove(source_id)


def replay_case(case, path, detector):
    recorded_at = datetime.fromisoformat(case['recorded_at'])
    if recorded_at.utcoffset() is None:
        raise ValueError('Recording time needs a timezone offset')
    source_id = 'alert-regression:' + case['id']
    if 'image' in case:
        return replay_image(path, recorded_at, detector, source_id)

    from security_camera_core import run_detection
    settings = case['replay_settings']
    alerts = []
    inference_failed = False
    frames_read = False

    def checks(entries):
        nonlocal inference_failed
        for entry in entries:
            if isinstance(entry, dict):
                continue
            _, _, evidence, events, _, _, _, details = entry
            inference_failed |= bool(details and (details.get('error') or details.get('person_verification_error')))
            alerts.extend({**event, 'evidence_saved': bool(evidence)} for event in events)

    def progress(_position, _duration):
        nonlocal frames_read
        frames_read = True

    run_detection(str(path), case['id'], set(), lambda: False,
                  motion_sensitivity=settings['sensitivity'], excluded_areas=settings['exclusions'],
                  motion_algorithm=settings['motion_algorithm'], object_detector=detector,
                  object_source_id=source_id,
                  replay={'path': path, 'recorded_at': recorded_at,
                          'motion_dir': path.parent / 'motion', 'object_dir': path.parent / 'object'},
                  replay_check_callback=checks, replay_progress_callback=progress)
    if not frames_read:
        raise RuntimeError('Replay decoded no frames')
    if inference_failed or detector.health() != 'ready':
        raise RuntimeError('Detector or person verifier failed during replay')
    return alerts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'tests/fixtures/replay_manifest.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    container = os.environ.get('REPLAY_BLOB_CONTAINER_URL', '')
    sas = os.environ.get('REPLAY_BLOB_SAS', '').strip().lstrip('?')
    url = urlsplit(container)
    if not sas or url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
        parser.error('Set REPLAY_BLOB_CONTAINER_URL to a private HTTPS container URL and REPLAY_BLOB_SAS to a read-only SAS')
    manifest = json.loads(args.manifest.read_text())
    if manifest.get('schema_version') != 1 or not manifest.get('cases'):
        parser.error('Expected a non-empty version 1 replay manifest')
    image_sas = os.environ.get('REPLAY_BLOB_IMAGE_SAS', '').strip().lstrip('?')
    if any('image' in case for case in manifest['cases']) and not image_sas:
        parser.error('Set REPLAY_BLOB_IMAGE_SAS to a read-only SAS for the private camera-replay-fixtures container')
    image_container = f'{url.scheme}://{url.netloc}/camera-replay-fixtures'

    from object_detection import SharedObjectDetector
    logging.getLogger().setLevel(logging.ERROR)
    detector = SharedObjectDetector(ROOT / 'models/yolo11n.pt', interval=.5)
    deadline = time.monotonic() + 60
    while detector.health() == 'starting' and time.monotonic() < deadline:
        time.sleep(.1)
    if detector.health() != 'ready':
        parser.exit(2, 'ERROR: Detector and person verifier must both be ready before replay\n')

    results = []
    print('Camera alert replay. WhatsApp delivery disabled.', flush=True)
    for case in manifest['cases']:
        expected = case['expected_alerts']
        result = {'id': case['id'], 'expected_alerts': expected}
        try:
            with tempfile.TemporaryDirectory(prefix='camera-alert-replay-') as directory:
                if 'image' in case:
                    fixture, fixture_container, fixture_sas = case['image'], image_container, image_sas
                else:
                    fixture, fixture_container, fixture_sas = case['clip'], container, sas
                path = Path(directory) / ('fixture' + Path(fixture['blob']).suffix)
                download_fixture(fixture_container, fixture_sas, fixture, path)
                alerts = replay_case(case, path, detector)
            actual = Counter(alert['scenario'] for alert in alerts)
            wanted = Counter(expected)
            result.update(status='PASS' if actual == wanted else 'FAIL', actual_alerts=alerts,
                          unexpected_alerts=list((actual - wanted).elements()),
                          missed_alerts=list((wanted - actual).elements()))
            summary = f'expected {", ".join(expected) or "no alerts"}, replay {", ".join(actual.elements()) or "no alerts"}'
        except HTTPError as error:
            result.update(status='ERROR', error=f'Blob download returned HTTP {error.code}')
            summary = result['error']
        except URLError:
            result.update(status='ERROR', error='Could not reach Blob Storage')
            summary = result['error']
        except (OSError, ValueError, RuntimeError) as error:
            result.update(status='ERROR', error=f'Replay or fixture verification failed ({type(error).__name__})')
            summary = result['error']
        print(f'{result["status"]}  {case["id"]}  {summary}', flush=True)
        results.append(result)
    totals = Counter(result['status'] for result in results)
    print(f'{totals["PASS"]} passed, {totals["FAIL"]} failed, {totals["ERROR"]} errors')
    if args.output:
        args.output.write_text(json.dumps({'cases': results, 'totals': dict(totals)}, indent=2) + '\n')
    return int(any(result['status'] != 'PASS' for result in results))


if __name__ == '__main__':
    raise SystemExit(main())
