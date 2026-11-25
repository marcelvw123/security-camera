"""Replay Blob clips and images through the camera app and compare alert decisions."""

import argparse
from collections import Counter
from datetime import datetime, timedelta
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


def live_trigger_coverage(case, duration, warmup):
    """Bound what a saved video can establish about a recorded live alert."""
    if 'image' in case:
        return 'Image replay does not exercise the live motion pipeline.'
    trigger = case.get('alert_capture_time')
    uploaded_alert = (case.get('archive_source') or {}).get('source') == 'alert'
    if not (trigger or case.get('observed_alert') or uploaded_alert):
        return None
    offset = case.get('live_trigger_offset_seconds')
    estimated = offset is None
    if offset is None:
        if not trigger:
            return 'The original trigger position is unavailable for this alert video.'
        offset = (datetime.fromisoformat(trigger) - datetime.fromisoformat(case['recorded_at'])).total_seconds()
    if offset < warmup:
        qualifier = 'estimated at' if estimated else 'at'
        return f'The original trigger is {qualifier} {offset:.1f}s relative to clip start. Motion replay begins after {warmup:g}s.'
    if estimated or duration is None or offset >= duration:
        return 'The saved clip does not establish coverage of the original trigger.'
    return None


def replay_case(case, path, detector):
    recorded_at = datetime.fromisoformat(case['recorded_at'])
    if recorded_at.utcoffset() is None:
        raise ValueError('Recording time needs a timezone offset')
    offset = case.get('live_trigger_offset_seconds')
    if offset is not None and case.get('alert_capture_time'):
        captured_at = datetime.fromisoformat(case['alert_capture_time'])
        if captured_at.utcoffset() is None:
            raise ValueError('Trigger time needs a timezone offset')
        recorded_at = captured_at - timedelta(seconds=offset)
    source_id = 'alert-regression:' + case['id']
    if 'image' in case:
        return replay_image(path, recorded_at, detector, source_id), None, None

    from security_camera_core import MOTION_WARMUP_SECONDS, run_detection
    settings = case['replay_settings']
    instant_areas = settings.get('instant_human_areas')
    if instant_areas is None:
        legacy = settings.get('instant_human_area')
        instant_areas = [legacy] if legacy else []
    if instant_areas:
        from motion_difference import FrameDifferenceMotion
        FrameDifferenceMotion.validate_exclusions(instant_areas)
    alerts = []
    inference_failed = False
    frames_read = False
    duration = None

    def checks(entries):
        nonlocal inference_failed
        for entry in entries:
            if isinstance(entry, dict):
                continue
            _, _, evidence, events, _, _, _, details = entry
            inference_failed |= bool(details and (details.get('error') or details.get('person_verification_error')))
            alerts.extend({**event, 'evidence_saved': bool(evidence)} for event in events)

    def progress(_position, video_duration):
        nonlocal frames_read, duration
        frames_read = True
        duration = video_duration

    run_detection(str(path), case['id'], set(), lambda: False,
                  motion_sensitivity=settings['sensitivity'], excluded_areas=settings['exclusions'],
                  motion_algorithm=settings['motion_algorithm'], object_detector=detector,
                  instant_human_areas_provider=(lambda: instant_areas) if instant_areas else None,
                  object_source_id=source_id,
                  replay={'path': path, 'recorded_at': recorded_at,
                          'motion_dir': path.parent / 'motion', 'object_dir': path.parent / 'object'},
                  replay_check_callback=checks, replay_progress_callback=progress)
    if not frames_read:
        raise RuntimeError('Replay decoded no frames')
    if inference_failed or detector.health() != 'ready':
        raise RuntimeError('Detector or person verifier failed during replay')
    return alerts, duration, MOTION_WARMUP_SECONDS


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
    fixtures_sas = (os.environ.get('REPLAY_BLOB_FIXTURES_SAS') or os.environ.get('REPLAY_BLOB_IMAGE_SAS', '')).strip().lstrip('?')
    if any(not case.get('replay_excluded_reason') and (
        'image' in case or case.get('clip', {}).get('container') == 'camera-replay-fixtures'
    ) for case in manifest['cases']) and not fixtures_sas:
        parser.error('Set REPLAY_BLOB_FIXTURES_SAS to a read-only SAS for the private camera-replay-fixtures container')
    fixtures_container = f'{url.scheme}://{url.netloc}/camera-replay-fixtures'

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
        alternatives = case.get('expected_alert_alternatives', [])
        acceptable = [expected, *alternatives]
        result = {'id': case['id'], 'expected_alerts': expected}
        if alternatives:
            result['expected_alert_alternatives'] = alternatives
        if reason := case.get('replay_excluded_reason'):
            result.update(status='SKIPPED', reason=reason)
            print(f'SKIPPED  {case["id"]}  {reason}', flush=True)
            results.append(result)
            continue
        try:
            with tempfile.TemporaryDirectory(prefix='camera-alert-replay-') as directory:
                if 'image' in case:
                    fixture, fixture_container, fixture_sas = case['image'], fixtures_container, fixtures_sas
                else:
                    fixture, fixture_container, fixture_sas = case['clip'], container, sas
                    if fixture.get('container') == 'camera-replay-fixtures':
                        fixture_container, fixture_sas = fixtures_container, fixtures_sas
                    elif fixture.get('container'):
                        raise ValueError('Unknown replay fixture container')
                path = Path(directory) / ('fixture' + Path(fixture['blob']).suffix)
                download_fixture(fixture_container, fixture_sas, fixture, path)
                alerts, duration, warmup = replay_case(case, path, detector)
                coverage_issue = live_trigger_coverage(case, duration, warmup)
            actual = Counter(alert['scenario'] for alert in alerts)
            wanted = min((Counter(option) for option in acceptable),
                         key=lambda option: sum((actual - option).values()) + sum((option - actual).values()))
            # Image cases have explicit stage-specific expectations, so they can pass
            # that stage even though they cannot reproduce a live motion decision.
            status = 'PASS' if actual == wanted else 'FAIL'
            if coverage_issue and 'image' not in case:
                status = 'INCONCLUSIVE'
            result.update(status=status, actual_alerts=alerts, live_coverage_issue=coverage_issue,
                          evaluated_input='image' if 'image' in case else 'clip',
                          replay_settings=case.get('replay_settings'), motion_warmup_seconds=warmup,
                          unexpected_alerts=list((actual - wanted).elements()),
                          missed_alerts=list((wanted - actual).elements()))
            expectation = ' or '.join(', '.join(option) or 'no alerts' for option in acceptable)
            summary = f'expected {expectation}, replay {", ".join(actual.elements()) or "no alerts"}'
            if coverage_issue:
                summary += f'. {coverage_issue}'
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
    print(f'{totals["PASS"]} passed, {totals["FAIL"]} failed, '
          f'{totals["INCONCLUSIVE"]} inconclusive, {totals["SKIPPED"]} skipped, {totals["ERROR"]} errors')
    if args.output:
        args.output.write_text(json.dumps({'cases': results, 'totals': dict(totals)}, indent=2) + '\n')
    return int(not totals['PASS'] or any(totals[status] for status in ('FAIL', 'INCONCLUSIVE', 'ERROR')))


if __name__ == '__main__':
    raise SystemExit(main())
