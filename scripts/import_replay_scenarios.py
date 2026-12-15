"""Import an existing version 1 replay manifest without overwriting cloud cases."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote

from app_config import load_dotenv
from replay_scenarios_client import scenario_request, upload_fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    load_dotenv()
    manifest = json.loads(args.manifest.read_text())
    if manifest.get('schema_version') != 1 or not isinstance(manifest.get('cases'), list):
        parser.error('Expected a version 1 replay manifest.')
    for case in manifest['cases']:
        fixture = case.get('image', case.get('clip'))
        try:
            if 'local_file' in fixture:
                media = (args.manifest.parent / 'replay_media').resolve()
                path = (media / fixture['local_file']).resolve()
                if media != path.parent:
                    raise ValueError('Invalid local fixture path')
                with path.open('rb') as source:
                    digest = hashlib.sha256()
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                    if digest.hexdigest() != fixture['sha256']:
                        raise ValueError('Local fixture checksum does not match the manifest')
                    source.seek(0)
                    upload_fixture({'id': case['id'], 'filename': path.name,
                                    'recorded_at': case['recorded_at']}, source, path.stat().st_size,
                                   scenario=case)
            else:
                scenario_request('/replay/scenarios/' + quote(case['id'], safe=''), method='PUT',
                                 body=json.dumps(case).encode(),
                                 headers={'Content-Type': 'application/json', 'If-None-Match': '*'})
            print(f"Imported {case['id']}")
        except HTTPError as error:
            if error.code != 409:
                parser.exit(1, f"Could not import {case['id']} (HTTP {error.code}).\n")
            print(f"Already exists {case['id']}")


if __name__ == '__main__':
    main()
