"""Forward a manual VLM test to the authenticated camera API."""
import http.client
import json
from urllib.parse import urlsplit

from cloud_upload import CloudUploadConfig

MAX_TEST_BYTES = 25 * 1024 * 1024
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
TEST_RESPONSE_TIMEOUT_SECONDS = 150


def assess_test_clip(source, length, captured_at, config=None):
    config = config or CloudUploadConfig.from_environment()
    if config is None:
        return 503, {"error": "Configure this device's cloud API to use VLM clip testing."}

    url = urlsplit(config.api_base_url)
    if url.scheme == "https" and url.hostname and not url.username and not url.password:
        connection = http.client.HTTPSConnection(url.hostname, url.port or 443, timeout=TEST_RESPONSE_TIMEOUT_SECONDS)
    elif url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1") and not url.username and not url.password:
        connection = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=TEST_RESPONSE_TIMEOUT_SECONDS)
    else:
        return 503, {"error": "Configure an HTTPS cloud API URL for VLM clip testing."}

    def chunks():
        remaining = length
        while remaining:
            chunk = source.read(min(64 * 1024, remaining))
            if not chunk:
                raise OSError("Upload ended early")
            remaining -= len(chunk)
            yield chunk

    headers = {
        "Authorization": f"Bearer {config.device_token}",
        "X-Device-ID": config.device_id,
        "Content-Type": "application/octet-stream",
        "Content-Length": str(length),
    }
    if captured_at is not None:
        headers["X-Clip-Captured-At"] = captured_at.isoformat()
    try:
        connection.request("POST", url.path.rstrip("/") + "/gemma/clip-test", body=chunks(), headers=headers)
        with connection.getresponse() as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES or response.headers.get_content_type() != "application/json":
                return 502, {"error": "The cloud API returned an unexpected response."}
            result = json.loads(body)
            if not isinstance(result, dict):
                return 502, {"error": "The cloud API returned an unexpected response."}
            if isinstance(result.get("error"), str):
                # Older API deployments use the previous model name in errors.
                result["error"] = result["error"].replace("Gemma", "VLM")
            return response.status, result
    except TimeoutError:
        return 504, {"error": "The clip test timed out. Try again shortly."}
    except (OSError, ValueError, http.client.HTTPException):
        return 502, {"error": "Could not complete the VLM clip test through the cloud API."}
    finally:
        connection.close()
