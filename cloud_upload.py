import base64
import json
import http.client
import logging
import mimetypes
import os
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

from app_config import load_dotenv


DEFAULT_TIMEOUT_SECONDS = 120
CLIP_COMPLETION_TIMEOUT_SECONDS = 180
UPLOAD_URL_ENDPOINT = "/clips/upload-url"
MAX_DETECTION_JPEG_BYTES = 512 * 1024


@dataclass(frozen=True)
class CloudUploadConfig:
    api_base_url: str
    device_id: str
    device_token: str

    @classmethod
    def from_environment(cls) -> Optional["CloudUploadConfig"]:
        load_dotenv(override_empty_keys=('API_BASE_URL', 'DEVICE_ID', 'DEVICE_TOKEN'))
        api_base_url = os.getenv("API_BASE_URL", "").strip().rstrip("/")
        device_id = os.getenv("DEVICE_ID", "").strip()
        device_token = os.getenv("DEVICE_TOKEN", "").strip()

        if not api_base_url or not device_id or not device_token:
            return None

        return cls(
            api_base_url=api_base_url,
            device_id=device_id,
            device_token=device_token,
        )


class PreviewDeferred(Exception):
    """No notification was attempted. The full clip can safely be assessed."""


def upload_file(
    file_path: str,
    metadata: Dict[str, Any],
    container: Optional[str] = None,
    config: Optional[CloudUploadConfig] = None,
) -> bool:
    preview = metadata.get('clip_type') == 'alert_preview'

    def before_completion_failure():
        if preview:
            raise PreviewDeferred
        return False

    logging.info("Cloud upload started for file: %s", file_path)
    config = config or CloudUploadConfig.from_environment()
    if config is None:
        logging.info("Cloud upload skipped because API environment config is missing")
        return before_completion_failure()

    upload_file_path = Path(file_path)
    if not upload_file_path.is_file():
        logging.warning("Cloud upload skipped because file does not exist: %s", upload_file_path)
        return before_completion_failure()

    content_type = mimetypes.guess_type(upload_file_path.name)[0] or "application/octet-stream"
    upload_request = build_upload_url_request(config, upload_file_path, content_type, metadata, container=container)
    logging.info(
        "Requesting cloud upload URL for file %s from %s%s",
        upload_file_path.name,
        config.api_base_url,
        f" container={container}" if container else "",
    )
    upload_details = post_json(config, UPLOAD_URL_ENDPOINT, upload_request)
    if not upload_details:
        logging.warning("Cloud upload aborted because upload URL request failed for file: %s", upload_file_path)
        return before_completion_failure()

    upload_url = upload_details.get("upload_url") or upload_details.get("uploadUrl")
    if not upload_url:
        logging.warning("Cloud upload failed because /clips/upload-url did not return upload_url")
        return before_completion_failure()

    if not upload_to_blob(upload_url, upload_file_path, content_type):
        logging.warning("Cloud upload aborted because blob upload failed for file: %s", upload_file_path)
        return before_completion_failure()

    clip_id = upload_details.get("clip_id") or upload_details.get("clipId")
    if preview and not clip_id:
        raise PreviewDeferred
    if clip_id:
        logging.info("Reporting cloud upload completion for clip_id=%s", clip_id)
        result = complete_clip_upload(config, str(clip_id), upload_file_path, upload_details, metadata)
        if result is None:
            logging.warning('Cloud upload completion failed for clip_id=%s', clip_id)
            return False
        if 'whatsapp_alert' in result:
            logging.info('WhatsApp alert result for clip_id=%s: %s', clip_id, result['whatsapp_alert'])
        if preview:
            outcome = result.get('whatsapp_alert')
            if outcome in ('skipped_not_suspicious', 'skipped_assessment_unavailable'):
                raise PreviewDeferred
            return outcome in ('sent', 'skipped_muted', 'skipped_throttled')
        if metadata.get('scenario') == 'object_detected' and result.get('whatsapp_alert') not in (
                'sent', 'skipped_muted', 'skipped_not_suspicious', 'skipped_assessment_unavailable'):
            logging.error('WhatsApp object alert not confirmed for clip_id=%s: %s', clip_id, result.get('whatsapp_alert', 'missing result'))
            return False

    logging.info("Cloud upload completed for file: %s", upload_file_path)
    return True


def upload_clip(clip_path: str, metadata: Dict[str, Any], config: Optional[CloudUploadConfig] = None) -> bool:
    return upload_file(clip_path, metadata, config=config)


def build_upload_url_request(
    config: CloudUploadConfig,
    upload_file_path: Path,
    content_type: str,
    metadata: Dict[str, Any],
    container: Optional[str] = None,
) -> Dict[str, Any]:
    payload = {
        "device_id": config.device_id,
        "filename": upload_file_path.name,
        "content_type": content_type,
        "size_bytes": upload_file_path.stat().st_size,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **{key: value for key, value in metadata.items()
           if key not in ("alert_collage", "detection_frame_index", "detection_frame_path", "detection_frame_jpeg_path")},
    }
    if container:
        payload["container"] = container
    return payload


def post_json(config: CloudUploadConfig, endpoint: str, payload: Dict[str, Any], *, timeout=DEFAULT_TIMEOUT_SECONDS) -> Optional[Dict[str, Any]]:
    url = urljoin(f"{config.api_base_url}/", endpoint.lstrip("/"))
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config.device_token}",
            "X-Device-ID": config.device_id,
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            response_body = response.read().decode("utf-8")
            if not response_body:
                logging.info("Cloud API response for %s: HTTP %s with empty body", endpoint, response.status)
                return {}
            parsed_response = json.loads(response_body)
            logging.info(
                "Cloud API response for %s: HTTP %s with fields: %s",
                endpoint,
                response.status,
                sorted(parsed_response.keys()),
            )
            return parsed_response
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        logging.warning("Cloud API error %s for %s: %s", exc.code, endpoint, error_body)
    except URLError as exc:
        logging.warning("Cloud API request failed for %s: %s", endpoint, exc.reason)
    except TimeoutError:
        logging.warning("Cloud API request timed out for %s", endpoint)
    except json.JSONDecodeError as exc:
        logging.warning("Cloud API returned invalid JSON for %s: %s", endpoint, exc)

    return None


def upload_to_blob(upload_url: str, clip_file: Path, content_type: str) -> bool:
    # Stream the video: reading a whole recording into memory can exhaust a Pi.
    parsed = urlsplit(upload_url)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
        logging.warning('Blob upload URL was invalid')
        return False
    connection = http.client.HTTPSConnection(parsed.hostname, parsed.port or 443, timeout=DEFAULT_TIMEOUT_SECONDS)
    try:
        target = parsed.path + ('?' + parsed.query if parsed.query else '')
        connection.putrequest('PUT', target)
        connection.putheader('Content-Length', str(clip_file.stat().st_size))
        connection.putheader('Content-Type', content_type)
        connection.putheader('x-ms-blob-type', 'BlockBlob')
        connection.endheaders()
        with clip_file.open('rb') as source:
            while chunk := source.read(1024 * 1024):
                connection.send(chunk)
        response = connection.getresponse()
        response.read()
        logging.info('Azure Blob upload response: HTTP %s', response.status)
        return 200 <= response.status < 300
    except (OSError, http.client.HTTPException):
        # Provider exceptions may contain the signed URL; do not log them.
        logging.warning('Azure Blob upload failed')
        return False
    finally:
        connection.close()


def complete_clip_upload(
    config: CloudUploadConfig,
    clip_id: str,
    clip_file: Path,
    upload_details: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    payload = {
        "device_id": config.device_id,
        "filename": clip_file.name,
        "size_bytes": clip_file.stat().st_size,
        "blob_url": upload_details.get("blob_url") or upload_details.get("blobUrl"),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata = metadata or {}
    image = None
    if metadata.get("detection_frame_jpeg_path") is not None:
        try:
            with Path(metadata["detection_frame_jpeg_path"]).open("rb") as source:
                jpeg = source.read(MAX_DETECTION_JPEG_BYTES + 1)
            if (4 <= len(jpeg) <= MAX_DETECTION_JPEG_BYTES
                    and jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")):
                image = base64.b64encode(jpeg).decode("ascii")
        except OSError:
            logging.warning("Unable to read the original detection image")
    if image is None and metadata.get("detection_frame_path") is not None:
        image = encode_detection_frame(metadata["detection_frame_path"])
    if image and upload_details.get("accept_alert_image") is True:
        # A slow or failed optional render must never hold up clip assessment.
        collage = metadata.get("alert_collage")
        if collage is not None and collage.done():
            try:
                jpeg = collage.result(timeout=0)
                if jpeg:
                    image = base64.b64encode(jpeg).decode("ascii")
            except Exception:
                logging.warning("Using the confirmed image without optional context")
        payload["alert_image_jpeg"] = image
    elif image:
        payload["detection_frame_jpeg"] = image
    elif metadata.get("detection_frame_index") is not None:
        payload["detection_frame_index"] = metadata["detection_frame_index"]
    return post_json(config, f"/clips/{clip_id}/complete", payload, timeout=CLIP_COMPLETION_TIMEOUT_SECONDS)


def encode_detection_jpeg(frame):
    import cv2

    height, width = frame.shape[:2]
    scale = 768 / max(height, width)
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    for quality in (90, 80):
        ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok and jpeg.nbytes <= MAX_DETECTION_JPEG_BYTES:
            return jpeg.tobytes()
    return None


def encode_detection_frame(path):
    import cv2

    try:
        frame = cv2.imread(str(path))
        if frame is not None:
            jpeg = encode_detection_jpeg(frame)
            if jpeg:
                return base64.b64encode(jpeg).decode("ascii")
    except cv2.error:
        pass
    logging.warning("Unable to encode the alert detection frame")
    return None


def alert_frame_path(clip_path):
    return Path(str(clip_path) + ".vlm.jpg")


def save_alert_frame(clip_path, frame):
    """Keep the detector's original pixels for the queued clip upload."""
    import cv2

    target = alert_frame_path(clip_path)
    temporary = None
    try:
        jpeg = encode_detection_jpeg(frame)
        if jpeg is None:
            raise OSError("JPEG encoder failed")
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".vlm-frame-", delete=False) as output:
            temporary = Path(output.name)
            output.write(jpeg)
        temporary.replace(target)
    except (OSError, cv2.error):
        logging.warning("Could not save the original alert detection image")
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
