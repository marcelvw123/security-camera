"""Server-side access to the shared replay suite."""
import base64
import json
import os
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def scenario_request(path, *, body=None, method='GET', headers=None, device=None, timeout=120):
    base = device.api_base_url if device else os.getenv('REPLAY_SCENARIOS_API_URL', '')
    token = device.device_token if device else os.getenv('REPLAY_SCENARIOS_TOKEN', '')
    parsed = urlsplit(base)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment or not token):
        raise ValueError('Configure the HTTPS replay scenarios API URL and token.')
    request = Request(base.rstrip('/') + path, data=body, method=method,
                      headers={'Authorization': f'Bearer {token}', **(headers or {})})
    with build_opener(NoRedirect()).open(request, timeout=timeout) as response:
        return json.load(response)


def load_scenarios():
    return scenario_request('/replay/scenarios')


def _fixture_chunks(stream, remaining):
    # A browser waits for our response before closing its request socket.
    # Stop at Content-Length instead of waiting for EOF.
    while remaining > 0:
        chunk = stream.read(min(remaining, 64 * 1024))
        if not chunk:
            raise ValueError('The upload ended before the entire file was received.')
        remaining -= len(chunk)
        yield chunk


def upload_fixture(fields, stream, size, *, device=None, scenario=None, timeout=120):
    headers = {'Content-Type': 'application/octet-stream', 'Content-Length': str(size)}
    if scenario is not None:
        headers['X-Replay-Scenario'] = base64.b64encode(json.dumps(scenario).encode()).decode()
    return scenario_request('/replay/fixtures?' + urlencode(fields),
                            body=_fixture_chunks(stream, size), method='POST',
                            headers=headers, device=device, timeout=timeout)
