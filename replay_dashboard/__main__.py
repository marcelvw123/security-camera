"""Run the local manifest replay dashboard with python -m replay_dashboard."""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

from app_config import load_dotenv
from scripts.replay_alerts import replay_storage
from replay_object_checks import available_replay_models, default_replay_model
from replay_scenarios_client import load_scenarios, upload_fixture

ROOT = Path(__file__).resolve().parents[1]
STATUSES = {'PASS', 'FAIL', 'INCONCLUSIVE', 'SKIPPED', 'ERROR'}


class DuplicateCase(ValueError):
    pass


class Replay:
    def __init__(self, manifest):
        self.manifest = manifest
        self.lock = Lock()
        self.state = {'phase': 'idle', 'results': {}, 'message': ''}
        self.cases = []

    def read_cases(self):
        manifest = json.loads(self.manifest.read_text()) if self.manifest else load_scenarios()
        if manifest.get('schema_version') != 1 or not isinstance(manifest.get('cases'), list):
            raise ValueError('Expected a version 1 replay suite.')
        return manifest['cases']

    def start(self, model=None, case_id=None):
        with self.lock:
            if self.state['phase'] == 'running':
                return False
            models = available_replay_models()
            if model is None:
                model = default_replay_model(models)
            if model not in models:
                raise ValueError('The selected model is not installed.')
            self.cases = self.read_cases()
            selected = self.cases if case_id is None else [case for case in self.cases if case['id'] == case_id]
            if case_id is not None and not selected:
                raise ValueError('Replay case not found.')
            if not selected:
                raise ValueError('Add a fixture or import the manifest before running the suite.')
            replay_storage(selected)
            self.state = {'phase': 'running', 'results': {}, 'message': '',
                          'run_count': len(selected), 'run_model': model}
            Thread(target=self.run, args=(model, case_id), daemon=True).start()
            return True

    def add_case(self, fields, stream, size):
        if self.manifest:
            raise ValueError('Launch the dashboard without --manifest to save to the shared suite.')
        recorded = datetime.fromisoformat(fields['recorded_at'][0])
        if recorded.tzinfo is None:
            recorded = recorded.replace(tzinfo=ZoneInfo('Africa/Johannesburg'))
        filename = fields['filename'][0]
        image = Path(filename).suffix.lower() in {'.jpg', '.jpeg', '.png'}
        if not 0 < size <= (25 if image else 250) * 1024 * 1024:
            raise ValueError('The file is empty or exceeds the upload limit.')
        params = {key: values[0] for key, values in fields.items()}
        params['recorded_at'] = recorded.isoformat()
        upload_fixture(params, stream, size)
        self.refresh_cases()

    def refresh_cases(self):
        if self.state['phase'] == 'running':
            return
        cases = self.read_cases()
        with self.lock:
            if self.state['phase'] != 'running':
                self.cases = cases

    def run(self, model, case_id):
        phase, message = 'error', 'The runner stopped before writing a report. Check the terminal for details.'
        try:
            with TemporaryDirectory() as folder:
                output = Path(folder) / 'report.json'
                command = [sys.executable, '-m', 'scripts.replay_alerts', '--output', str(output)]
                manifest = self.manifest
                if manifest is None:
                    manifest = Path(folder) / 'suite.json'
                    manifest.write_text(json.dumps({'schema_version': 1, 'cases': self.cases}))
                command.extend(['--manifest', str(manifest), '--model', model])
                if case_id is not None:
                    command.extend(['--case', case_id])
                with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True) as process:
                    for line in process.stdout:
                        parts = line.strip().split(maxsplit=2)
                        if len(parts) >= 2 and parts[0] in STATUSES:
                            with self.lock:
                                self.state['results'][parts[1]] = {'status': parts[0]}
                    code = process.wait()
                if output.is_file():
                    report = json.loads(output.read_text())
                    with self.lock:
                        self.state['results'] = {case['id']: case for case in report['cases']}
                    phase = 'complete'
                    message = 'Suite passed.' if code == 0 else 'Suite completed with cases requiring review.'
        except (OSError, ValueError, KeyError) as error:
            print(f'Replay dashboard: {type(error).__name__}', file=sys.stderr)
        finally:
            with self.lock:
                self.state.update(phase=phase, message=message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, help='Open an explicit local manifest without cloud writes')
    parser.add_argument('--port', type=int, default=8091)
    args = parser.parse_args()
    load_dotenv()
    replay = Replay(args.manifest.resolve() if args.manifest else None)
    page = Path(__file__).with_name('index.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def local_host(self):
            return self.headers.get('Host') in {
                f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'
            }

        def send(self, content, kind='application/json', status=200):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if not self.local_host():
                return self.send_error(404)
            path = urlsplit(self.path).path
            if path == '/':
                return self.send(page, 'text/html; charset=utf-8')
            if path == '/api/replay':
                load_error = ''
                if not replay.cases or parse_qs(urlsplit(self.path).query).get('refresh') == ['1']:
                    try:
                        replay.refresh_cases()
                    except (OSError, ValueError):
                        load_error = 'Could not load the shared replay suite. Check cloud API settings and deployment.'
                models = available_replay_models()
                with replay.lock:
                    payload = json.dumps({**replay.state, 'cases': replay.cases,
                                          'manifest': replay.manifest.name if replay.manifest else 'Shared cloud replay suite',
                                          'load_error': load_error, 'default_model': default_replay_model(models),
                                          'models': {key: profile[0] for key, profile in models.items()}}).encode()
                return self.send(payload)
            self.send_error(404)

        def do_POST(self):
            request = urlsplit(self.path)
            if not self.local_host() or request.path not in {'/api/replay', '/api/cases'}:
                return self.send_error(404)
            if self.headers.get('X-Replay-Action') != 'run':
                return self.send_error(403)
            if request.path == '/api/cases':
                return self.save_case(parse_qs(request.query))
            try:
                query = parse_qs(request.query)
                started = replay.start(query.get('model', [None])[0], query.get('case', [None])[0])
            except (ValueError, OSError) as error:
                message = str(error) if isinstance(error, ValueError) else 'Could not read the manifest.'
                return self.send(json.dumps({'error': message}).encode(), status=400)
            return self.send(b'{}' if started else b'{"error":"A replay is already running."}',
                             status=202 if started else 409)

        def save_case(self, fields):
            try:
                self.connection.settimeout(30)
                replay.add_case(fields, self.rfile, int(self.headers.get('Content-Length', 0)))
            except HTTPError as error:
                if error.code == 409:
                    return self.send(b'{"error":"This case ID already exists."}', status=409)
                return self.send(b'{"error":"The cloud API rejected the fixture."}', status=502)
            except (KeyError, ValueError, OSError) as error:
                message = str(error) if isinstance(error, ValueError) else 'Could not save the fixture or manifest.'
                return self.send(json.dumps({'error': message}).encode(), status=400)
            return self.send(b'{}', status=201)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        print(f'Replay dashboard at http://127.0.0.1:{server.server_port}', flush=True)
        server.serve_forever()

if __name__ == '__main__':
    main()
