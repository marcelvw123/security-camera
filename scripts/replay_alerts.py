"""Replay labeled images and clip frames through the camera detector."""

import argparse
from collections import Counter
import hashlib
import json
import subprocess
import sys
import os
from pathlib import Path
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, urlsplit
from urllib.request import Request, urlopen


def download_fixture(container_url, sas, fixture, destination):
    blob_url = container_url.rstrip('/') + '/' + quote(fixture['blob'], safe='/')
    request = Request(f'{blob_url}?{sas}', headers={'If-Match': fixture['etag']} if fixture.get('etag') else {})
    digest = hashlib.sha256()
    with urlopen(request, timeout=30) as response, destination.open('wb') as output:
        while chunk := response.read(1024 * 1024):
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != fixture['sha256']:
        raise ValueError('Fixture checksum did not match the manifest')


def replay_storage(cases):
    url = urlsplit(os.environ.get('REPLAY_BLOB_CONTAINER_URL', ''))
    fixtures_sas = (os.environ.get('REPLAY_BLOB_FIXTURES_SAS') or os.environ.get('REPLAY_BLOB_IMAGE_SAS', '')).strip().lstrip('?')
    remote_cases = [case for case in cases if not case.get('replay_excluded_reason')
                    and 'local_file' not in case.get('image', case.get('clip', {}))]
    if remote_cases and (url.scheme != 'https' or not url.hostname or url.username
                         or url.password or url.query or url.fragment):
        raise ValueError('Set REPLAY_BLOB_CONTAINER_URL to the HTTPS URL for camera-replay-fixtures')
    if remote_cases and 'sig' not in parse_qs(fixtures_sas):
        raise ValueError('Set REPLAY_BLOB_FIXTURES_SAS to a read-only SAS for camera-replay-fixtures')
    return f'{url.scheme}://{url.netloc}/camera-replay-fixtures', fixtures_sas


def main():
    from functools import partial
    from replay_object_checks import (ARM_MODEL, ARM_ENV, ARM_PYTHON, available_replay_models, default_replay_model, load_replay_model,
                                      predict_replay, replay_labeled_frame)

    models = available_replay_models()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, help='Replay an explicit local migration or troubleshooting manifest')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--local-only', action='store_true', help='Replay locally uploaded fixtures only')
    parser.add_argument('--model', choices=models, default=default_replay_model(models))
    parser.add_argument('--case', help='Run only the replay case with this ID')
    args = parser.parse_args()
    if args.model not in models:
        parser.error('The selected model is not installed')
    if args.model == ARM_MODEL and sys.platform == 'darwin' and Path(sys.prefix).resolve() != ARM_ENV.resolve():
        # Arm's Python bindings need Python 3.12+, separate from the Mac NCNN environment.
        os.execv(str(ARM_PYTHON), [str(ARM_PYTHON), '-m', 'scripts.replay_alerts', *sys.argv[1:]])
    from app_config import load_dotenv
    from replay_scenarios_client import load_scenarios
    load_dotenv()
    try:
        manifest = json.loads(args.manifest.read_text()) if args.manifest else load_scenarios()
    except (OSError, ValueError):
        parser.error('Could not load replay scenarios. Check API credentials and deployment.')
    if manifest.get('schema_version') != 1 or not manifest.get('cases'):
        parser.error('Expected a non-empty version 1 replay manifest')
    if args.case is not None:
        manifest['cases'] = [case for case in manifest['cases'] if case['id'] == args.case]
        if not manifest['cases']:
            parser.error('Replay case not found')
    if args.local_only:
        manifest['cases'] = [case for case in manifest['cases']
                             if 'local_file' in case.get('image', case.get('clip', {}))]
        if not manifest['cases']:
            parser.error('The manifest has no local fixtures')
    try:
        fixtures_container, fixtures_sas = replay_storage(manifest['cases'])
    except ValueError as error:
        parser.error(str(error))

    if args.model != ARM_MODEL:
        import torch
        torch.set_num_threads(2)
    predict = partial(predict_replay, key=args.model)
    model = None
    results = []
    print('Camera object-label replay.', flush=True)
    for case in manifest['cases']:
        result = {'id': case['id']}
        fixture = case.get('image', case.get('clip'))
        annotations = [case.get('training_annotation')] if 'image' in case else case.get('training_frames', [])
        annotations = [label for label in annotations if label and label.get('sha256') == fixture.get('sha256')]
        reason = case.get('replay_excluded_reason') or (None if annotations else 'No reviewed object labels')
        if reason:
            result.update(status='SKIPPED', reason=reason)
            print(f'SKIPPED  {case["id"]}  {reason}', flush=True)
            results.append(result)
            continue
        try:
            with tempfile.TemporaryDirectory(prefix='camera-alert-replay-') as directory:
                fixture = case.get('image', case.get('clip'))
                if 'local_file' in fixture:
                    root = (args.manifest.parent / 'replay_media').resolve()
                    path = (root / fixture['local_file']).resolve()
                    if root != path.parent:
                        raise ValueError('Invalid local fixture path')
                    with path.open('rb') as media:
                        digest = hashlib.sha256()
                        while chunk := media.read(1024 * 1024):
                            digest.update(chunk)
                    if digest.hexdigest() != fixture['sha256']:
                        raise ValueError('Fixture checksum did not match the manifest')
                else:
                    if fixture.get('container', 'camera-replay-fixtures') != 'camera-replay-fixtures':
                        raise ValueError('Unknown replay fixture container')
                    path = Path(directory) / ('fixture' + Path(fixture['blob']).suffix)
                    download_fixture(fixtures_container, fixtures_sas, fixture, path)
                if model is None:
                    model = load_replay_model(args.model)
                frames = [replay_labeled_frame(path, label, model, predict) for label in annotations]
            counts = {key: sum(frame[key] for frame in frames)
                      for key in ('expected', 'detected', 'matched', 'missed', 'extra')}
            result.update(status='FAIL' if counts['missed'] else 'PASS',
                          frames=frames, **counts)
            summary = f"{counts['matched']} matched, {counts['missed']} missed, {counts['extra']} extra"
        except HTTPError as error:
            result.update(status='ERROR', error=f'Blob download returned HTTP {error.code}')
            summary = result['error']
        except URLError:
            result.update(status='ERROR', error='Could not reach Blob Storage')
            summary = result['error']
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            result.update(status='ERROR', error=f'Replay or fixture verification failed ({type(error).__name__})')
            summary = result['error']
        print(f'{result["status"]}  {case["id"]}  {summary}', flush=True)
        results.append(result)
    totals = Counter(result['status'] for result in results)
    print(f'{totals["PASS"]} passed, {totals["FAIL"]} failed, '
          f'{totals["INCONCLUSIVE"]} inconclusive, {totals["SKIPPED"]} skipped, {totals["ERROR"]} errors')
    if args.output:
        args.output.write_text(json.dumps({'model': args.model, 'cases': results, 'totals': dict(totals)}, indent=2) + '\n')
    return int(not totals['PASS'] or any(totals[status] for status in ('FAIL', 'INCONCLUSIVE', 'ERROR')))


if __name__ == '__main__':
    raise SystemExit(main())
