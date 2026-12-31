from __future__ import annotations

from runtime_warnings import configure_runtime_warnings

configure_runtime_warnings()

import argparse
import io
import re
import zipfile
import json
import logging
import mimetypes
import os
import signal
import select
import socket
import subprocess
import shutil
import sys
import threading
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse
from zoneinfo import ZoneInfo

from app_config import load_dotenv
from camera_discovery import DiscoveredStream
import web_discovery
from camera_registry import CameraRegistry
from tv_view import TV_HTML, TVOverlay
from activity_view import ACTIVITY_HTML, timeline_date, filter_timeline
from detector_geometry import ASPECT_RATIOS, camera_key
from main_stream_frames import MainStreamFrames, paired_main_stream
from archive_client import archive_request, list_archive, open_activity_video
from cloud_upload import CloudUploadConfig
from gemma_clip_test import MAX_TEST_BYTES, assess_test_clip
from network_guess import likely_dvr_ip
from motion_difference import FrameDifferenceMotion
from motion_crop import validate_priority_areas
from motion_clip_metadata import load_metadata, title_for_metadata
from security_camera_core import (
    DEFAULT_RTSP_PATH_TEMPLATE,
    DEFAULT_RTSP_PORT,
    DEFAULT_MOTION_RECORD_INTERVAL_SECONDS,
    OUTPUT_DIR,
    OBJECT_OUTPUT_DIR,
    build_rtsp_url,
    run_detection,
)


SCAN_LOCK = threading.Lock()
LOG_FILE = "security_camera_web.log"
DEFAULT_MOTION_SENSITIVITY = 5
EXCLUSIONS_FILE = Path(__file__).resolve().parent / "motion_exclusions.json"
EXCLUSIONS_LOCK = threading.RLock()
MAX_PRIORITY_AREAS = 4
GEMMA_TEST_SLOT = threading.BoundedSemaphore(1)
GEMMA_CAPTURE_ZONE = ZoneInfo("Africa/Johannesburg")
INSTANT_HUMAN_FILE = EXCLUSIONS_FILE.with_name("instant_human_areas.json")
MOTION_INTERVALS_FILE = Path(__file__).resolve().parent / 'motion_record_intervals.json'
MOTION_INTERVALS_LOCK = threading.RLock()


def load_motion_record_intervals():
    with MOTION_INTERVALS_LOCK:
        if not MOTION_INTERVALS_FILE.exists():
            return {}
        data = json.loads(MOTION_INTERVALS_FILE.read_text())
        if not isinstance(data, dict):
            raise ValueError('Invalid motion clip interval settings')
        return {source: parse_motion_record_interval(value) for source, value in data.items()}


def save_motion_record_interval(source_id, interval):
    with MOTION_INTERVALS_LOCK:
        data = load_motion_record_intervals()
        data[source_id] = parse_motion_record_interval(interval)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', dir=MOTION_INTERVALS_FILE.parent, prefix='.motion_intervals_', delete=False) as out:
                temporary = out.name
                json.dump(data, out)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary, MOTION_INTERVALS_FILE)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)


def load_exclusion_map(settings_file=None):
    settings_file = settings_file or EXCLUSIONS_FILE
    with EXCLUSIONS_LOCK:
        if not settings_file.exists():
            return {}
        data = json.loads(settings_file.read_text())
        if not isinstance(data, dict):
            raise ValueError("Invalid saved exclusion settings")
        for areas in data.values():
            if settings_file == INSTANT_HUMAN_FILE:
                validate_priority_areas(areas, MAX_PRIORITY_AREAS)
            else:
                FrameDifferenceMotion.validate_exclusions(areas)
        return data


def save_camera_exclusions(source_id, areas, settings_file=None):
    settings_file = settings_file or EXCLUSIONS_FILE
    if settings_file == INSTANT_HUMAN_FILE:
        validate_priority_areas(areas, MAX_PRIORITY_AREAS)
    else:
        FrameDifferenceMotion.validate_exclusions(areas)
    with EXCLUSIONS_LOCK:
        data = load_exclusion_map(settings_file)
        data[source_id] = areas
        settings_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=settings_file.parent, prefix=".motion_exclusions_", delete=False) as out:
                temporary = out.name
                json.dump(data, out)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary, settings_file)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MEDIA_FOLDERS = {
    "clips": {
        "label": "Motion clips",
        "path": OUTPUT_DIR,
        "extensions": VIDEO_EXTENSIONS,
        "type": "video",
    },
    "object_clips": {
        "label": "Object clips",
        "path": OBJECT_OUTPUT_DIR,
        "extensions": VIDEO_EXTENSIONS,
        "type": "video",
    },
    "analyzed_frames": {
        "label": "Analyzed frames",
        "path": Path.home() / "SecurityCamera" / "analyzed_frames",
        "extensions": {".png"},
        "type": "image",
    },
    "detection_frames": {
        "label": "Detection images",
        "path": OBJECT_OUTPUT_DIR / 'detection_frames',
        "extensions": IMAGE_EXTENSIONS,
        "type": "image",
    },
}

load_dotenv()
OBJECT_DETECTOR = None
if os.getenv("OBJECT_DETECTION_ENABLED", "false").lower() in ("1", "true", "yes", "on"):
    from object_detection import SharedObjectDetector, live_model_path
    OBJECT_DETECTOR = SharedObjectDetector(live_model_path(Path(__file__).resolve().parent), interval=.5)


@dataclass
class WorkerState:
    source_id: str
    label: str
    stop_event: threading.Event
    thread: threading.Thread
    kind: str
    sensitivity: int = 5
    motion_algorithm: str = "difference"
    motion_record_interval_seconds: int | str = DEFAULT_MOTION_RECORD_INTERVAL_SECONDS
    aspect_key: str | None = None
    aspect_ratio: str | None = None
    geometry: dict = field(default_factory=dict)
    direct_main_stream: bool = False
    main_stream_supported: bool = False
    use_main_stream: bool = False
    last_motion_record_start: float | None = None
    status: str = "starting"
    object_recording: bool = False
    object_error: bool = False
    detected_objects: tuple = ()
    detected_at: float = 0.0
    tv: TVOverlay = field(default_factory=TVOverlay)
    preview_enabled: bool = True
    frame: bytes | None = None
    frame_version: int = 0
    last_frame_at: float = field(default_factory=time.monotonic)
    condition: threading.Condition = field(default_factory=threading.Condition)
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    excluded_areas: list = field(default_factory=list)
    instant_human_areas: list = field(default_factory=list)
    exclusions_lock: threading.Lock = field(default_factory=threading.Lock)

    def note_motion_recording(self, started_at):
        with self.condition:
            self.last_motion_record_start = started_at

    def motion_cooldown_remaining(self):
        with self.condition:
            interval = self.motion_record_interval_seconds
            if self.last_motion_record_start is None or interval == "off":
                return 0
            return max(0, self.last_motion_record_start + interval - time.monotonic())

    def current_exclusions(self):
        with self.exclusions_lock:
            return [list(area) for area in self.excluded_areas]

    def recent_objects(self):
        with self.condition:
            return list(self.detected_objects) if time.monotonic() - self.detected_at < 8 else []

    def record_objects(self, labels):
        with self.condition:
            self.detected_objects = tuple(sorted({label for label in labels if isinstance(label, str) and label}))
            self.detected_at = time.monotonic()

    def set_exclusions(self, areas):
        with self.exclusions_lock:
            self.excluded_areas = [list(area) for area in areas]

    def current_instant_human_areas(self):
        with self.exclusions_lock:
            return [list(area) for area in self.instant_human_areas]

    def set_instant_human_areas(self, areas):
        with self.exclusions_lock:
            self.instant_human_areas = [list(area) for area in areas]

class WebAppState:
    def __init__(self):
        self.lock = threading.RLock()
        self.workers = {}
        self.scan_messages = []

    def add_worker(self, worker):
        with self.lock:
            if worker.source_id in self.workers:
                raise ValueError(f"{worker.label} is already running")
            self.workers[worker.source_id] = worker

    def get_worker(self, source_id):
        with self.lock:
            return self.workers.get(source_id)

    def remove_worker(self, source_id):
        with self.lock:
            return self.workers.pop(source_id, None)

    def worker_summaries(self):
        with self.lock:
            return [
                {
                    "source_id": worker.source_id,
                    "label": worker.label,
                    "kind": worker.kind,
                    "sensitivity": worker.sensitivity,
                    "motion_algorithm": worker.motion_algorithm,
                    "direct_main_stream": worker.direct_main_stream,
                    "aspect_ratio": worker.aspect_ratio or worker.geometry.get("legacy", "auto"),
                    "geometry": worker.geometry,
                    "aspect_pending": worker.aspect_ratio != worker.geometry.get("applied"),
                    "use_main_stream": worker.use_main_stream if worker.main_stream_supported else None,
                    "motion_record_interval_seconds": worker.motion_record_interval_seconds,
                    "motion_cooldown_remaining_seconds": worker.motion_cooldown_remaining(),
                    "status": worker.status,
                    "frame_age_seconds": round(max(0, time.monotonic() - worker.last_frame_at), 1),
                    "recording": worker.status.startswith("Recording clip:"),
                    "object_recording": worker.object_recording,
                    "object_processing": bool(OBJECT_DETECTOR and OBJECT_DETECTOR.is_processing(worker.source_id)),
                    "detected_objects": worker.recent_objects(),
                    "object_detection_status": 'error' if worker.object_error else (OBJECT_DETECTOR.health() if OBJECT_DETECTOR else 'disabled'),
                    "preview_enabled": worker.preview_enabled,
                    "started_at": worker.started_at,
                    "excluded_areas": worker.current_exclusions(),
                    "instant_human_areas": worker.current_instant_human_areas(),
                }
                for worker in self.workers.values()
            ]


APP_STATE = WebAppState()
CAMERA_REGISTRY = CameraRegistry()
# Unlike the active camera list, preferences survive Stop and are scoped to the recorder.
ASPECT_SETTINGS = CameraRegistry(CAMERA_REGISTRY.path.with_name("aspect_ratios.json"), max_entries=None)
SUPERVISOR_STOP = threading.Event()
from clip_replay import ClipReplay
CLIP_REPLAY = ClipReplay(Path.home() / 'SecurityCamera' / 'clip_tests')
ARCHIVE_MANAGER = None
ARCHIVE_MODE = os.getenv("MEDIA_ARCHIVE_ENABLED", "false").lower()
ARCHIVE_ENABLED = ARCHIVE_MODE in ("1", "true", "yes", "on", "new_only")


def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def env_value(*names, default=""):
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


def default_settings():
    load_dotenv()
    return {
        "username": env_value("CAMERA_USERNAME", "NVR_USERNAME"),
        "password": env_value("CAMERA_PASSWORD", "NVR_PASSWORD"),
        "ip_address": env_value("CAMERA_IP", "NVR_IP", default=likely_dvr_ip() or ""),
        "port": env_value("CAMERA_RTSP_PORT", "NVR_RTSP_PORT", default=DEFAULT_RTSP_PORT),
        "rtsp_path_template": env_value(
            "CAMERA_RTSP_PATH_TEMPLATE",
            "NVR_RTSP_PATH_TEMPLATE",
            default=DEFAULT_RTSP_PATH_TEMPLATE,
        ),
    }


def optional_text(value):
    if value is None:
        return None

    text = str(value).strip()
    if not text or text.lower() in {"none", "null"}:
        return None

    return text


def stream_from_payload(payload):
    return DiscoveredStream(
        label=str(payload.get("label", "Camera Stream")).strip() or "Camera Stream",
        stream_id=str(payload.get("stream_id", "")).strip(),
        rtsp_url=optional_text(payload.get("rtsp_url")),
        rtsp_path_template=optional_text(payload.get("rtsp_path_template")),
        channel=optional_text(payload.get("channel")),
        source=str(payload.get("source", "browser")).strip() or "browser",
    )


def stream_to_json(stream):
    return {
        "label": stream.label,
        "stream_id": stream.stream_id,
        "rtsp_url": stream.rtsp_url,
        "rtsp_path_template": stream.rtsp_path_template,
        "channel": stream.channel,
        "source": stream.source,
    }


def parse_sensitivity(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = DEFAULT_MOTION_SENSITIVITY
    return max(1, min(parsed, 10))


def parse_motion_record_interval(value):
    if value == "off":
        return value
    if value is None:
        return DEFAULT_MOTION_RECORD_INTERVAL_SECONDS
    if isinstance(value, bool) or not isinstance(value, int) or (value != 0 and not 20 <= value <= 3600):
        raise ValueError('Motion clip interval must be off, 0 (unlimited) or 20–3600 seconds.')
    return value


def update_frame(worker, frame_bytes):
    with worker.condition:
        worker.frame = frame_bytes
        worker.tv.preview_at = time.monotonic()
        worker.frame_version += 1
        worker.condition.notify_all()


def update_status(worker, message):
    worker.status = message


def update_object_status(worker, value):
    worker.object_recording = value is True
    if value == 'error':
        worker.object_error = True


def preview_frame_callback(worker):
    def callback(frame_bytes):
        update_frame(worker, frame_bytes)

    callback.should_emit = lambda: worker.preview_enabled
    return callback


def camera_stream_url(stream, settings):
    if stream.rtsp_url:
        return stream.rtsp_url
    if stream.rtsp_path_template:
        settings = dict(settings, rtsp_path_template=stream.rtsp_path_template)
    return build_rtsp_url(settings, channel=stream.channel)


def run_camera_worker(worker, stream, settings, sensitivity, excluded_areas=None, motion_algorithm="difference", verification_code=None):
    sampler = None
    try:
        stream_url = camera_stream_url(stream, settings)
        key = camera_key(stream_url, worker.source_id)
        if key:
            with APP_STATE.lock:
                try:
                    saved = ASPECT_SETTINGS.read().get(key, {}).get('ratio')
                    worker.aspect_ratio = saved if saved in ASPECT_RATIOS else None
                except (OSError, ValueError):
                    logging.warning('Cannot read camera aspect ratios, using stream defaults')
                worker.aspect_key = key

        def report_geometry(applied, view, raw, frame):
            source = (view or {}).get("source")
            worker.geometry = dict(applied=applied, legacy=source if source in ASPECT_RATIOS else 'auto',
                                   decoded=[raw[1], raw[0]], display=[frame[1], frame[0]])

        main_url = paired_main_stream(stream_url) if worker.main_stream_supported else None

        def current_main_stream():
            # Only the capture thread owns the sampler. Web requests change the preference.
            nonlocal sampler
            if worker.use_main_stream and main_url:
                if sampler is None:
                    from hikvision_capture import HikvisionCapture
                    sampler = MainStreamFrames(
                        lambda: HikvisionCapture(main_url, verification_code, sample_fps=2), worker.label)
            elif sampler is not None:
                sampler.stop()
                sampler = None
            return sampler

        worker.status = "running"
        run_detection(
            stream_url,
            worker.label,
            worker.stop_event.is_set,
            preview_frame_callback(worker),
            sensitivity,
            lambda message: update_status(worker, message),
            excluded_areas=excluded_areas,
            motion_algorithm=motion_algorithm,
            exclusions_provider=worker.current_exclusions,
            instant_human_areas_provider=worker.current_instant_human_areas,
            object_detector=OBJECT_DETECTOR,
            object_status_callback=lambda value: update_object_status(worker, value),
            object_source_id=worker.source_id,
            object_result_callback=worker.record_objects,
            overlay_callback=worker.tv.update,
            heartbeat_callback=lambda now: setattr(worker, 'last_frame_at', now),
            motion_sensitivity_provider=lambda: worker.sensitivity,
            aspect_ratio_provider=lambda: worker.aspect_ratio,
            geometry_callback=report_geometry,
            motion_record_interval_provider=lambda: worker.motion_record_interval_seconds,
            motion_recording_started=worker.note_motion_recording,
            object_main_stream_provider=current_main_stream if main_url else None,
            capture_factory=(lambda url: __import__("hikvision_capture").HikvisionCapture(url, verification_code)) if verification_code else None,
        )
    except Exception as exc:
        logging.exception("Browser stream failed: %s", worker.label)
        worker.status = f"error: {exc}"
    finally:
        if sampler is not None:
            sampler.stop()
        worker.stop_event.set()
        with worker.condition:
            worker.condition.notify_all()
        APP_STATE.remove_worker(worker.source_id)


def start_camera(payload, restore=False):
    settings = payload.get("settings", {})
    if not isinstance(settings, dict) or not isinstance(payload.get("stream", {}), dict):
        raise ValueError("Invalid camera settings")
    stream = stream_from_payload(payload.get("stream", {}))
    if not stream.stream_id:
        raise ValueError("stream_id is required")
    encrypted = payload.get("hikvision_encrypted", False)
    if not isinstance(encrypted, bool):
        raise ValueError("Invalid encryption option")
    verification_code = payload.get("hikvision_verification_code") if encrypted else None
    if encrypted:
        if not isinstance(verification_code, str) or not verification_code or len(verification_code.encode('utf8')) > 16 or any(ord(c) < 32 for c in verification_code):
            raise ValueError("Enter the Hikvision verification code (up to 16 bytes).")
        node = os.environ.get('HIKVISION_NODE_BINARY') or shutil.which('node') or shutil.which('nodejs') or str(Path.home() / '.local/share/securitycamera/node/bin/node')
        if not Path(node).is_file():
            raise ValueError("Encrypted Hikvision cameras require Node.js on the Pi.")
    use_main_stream = payload.get("use_main_stream", False)
    if not isinstance(use_main_stream, bool):
        raise ValueError("Invalid main stream option.")
    migrate = restore and "use_main_stream" not in payload
    supported = direct_main = False
    if encrypted:
        try:
            url = camera_stream_url(stream, settings)
            supported = paired_main_stream(url) is not None
            direct_main = bool(re.fullmatch(r"/Streaming/Channels/[1-9]\d*01", urlparse(url).path, re.I))
            if migrate:
                legacy = {v.strip() for v in os.getenv("OBJECT_MAIN_STREAM_CHANNELS", "").split(",")}
                use_main_stream = paired_main_stream(url, legacy) is not None
        except (KeyError, ValueError):
            raise ValueError("Invalid Hikvision stream settings.") from None
    if use_main_stream and not supported:
        raise ValueError("Choose an encrypted Hikvision substream ending in 02 for main stream detection.")
    sensitivity = parse_sensitivity(payload.get("sensitivity"))
    saved_interval = load_motion_record_intervals().get(stream.stream_id)
    record_interval = parse_motion_record_interval(saved_interval if saved_interval is not None else payload.get("motion_record_interval_seconds"))
    algorithm = payload.get("motion_algorithm", "difference")
    if algorithm not in ("difference", "background"):
        raise ValueError("Invalid motion detection method.")
    exclusions = payload.get("excluded_areas")
    if exclusions is None or restore:
        exclusions = load_exclusion_map().get(stream.stream_id, [])
    FrameDifferenceMotion.validate_exclusions(exclusions)
    instant_areas = load_exclusion_map(INSTANT_HUMAN_FILE).get(stream.stream_id, [])
    worker = WorkerState(source_id=stream.stream_id, label=stream.label, stop_event=threading.Event(),
                         thread=None, kind="camera", sensitivity=sensitivity, motion_algorithm=algorithm,
                         direct_main_stream=direct_main, main_stream_supported=supported, use_main_stream=use_main_stream,
                         motion_record_interval_seconds=record_interval, excluded_areas=exclusions,
                         instant_human_areas=instant_areas)
    worker.thread = threading.Thread(target=run_camera_worker,
        args=(worker, stream, settings, sensitivity, exclusions, algorithm),
        kwargs={"verification_code": verification_code}, daemon=True)
    # Hold the state lock while checking intent, so a stop cannot race a restore.
    with APP_STATE.lock:
        if restore and stream.stream_id not in CAMERA_REGISTRY.read():
            raise ValueError("Camera no longer selected")
        if APP_STATE.get_worker(stream.stream_id):
            raise ValueError("Camera is already running")
        if migrate:
            CAMERA_REGISTRY.put(stream.stream_id, dict(payload, use_main_stream=use_main_stream))
        elif not restore:
            CAMERA_REGISTRY.put(stream.stream_id, {"stream": stream_to_json(stream), "settings": settings,
                "sensitivity": sensitivity, "motion_algorithm": algorithm,
                "motion_record_interval_seconds": record_interval, "hikvision_encrypted": encrypted,
                "use_main_stream": use_main_stream, "hikvision_verification_code": verification_code})
        APP_STATE.add_worker(worker)
        try:
            worker.thread.start()
        except Exception:
            APP_STATE.remove_worker(worker.source_id)
            raise
    return worker


def supervise_cameras():
    while not SUPERVISOR_STOP.is_set():
        try:
            selected = CAMERA_REGISTRY.read()
            for source_id, payload in selected.items():
                if SUPERVISOR_STOP.is_set():
                    break
                if APP_STATE.get_worker(source_id) is None:
                    try:
                        start_camera(payload, restore=True)
                    except Exception as exc:
                        # Camera settings can contain passwords; never log the payload or exception.
                        logging.warning("Could not restore selected camera (%s)", type(exc).__name__)
        except (OSError, ValueError) as exc:
            logging.warning("Could not read camera registry (%s)", type(exc).__name__)
        SUPERVISOR_STOP.wait(10)


def read_log_tail(max_bytes=60000):
    log_path = Path(LOG_FILE)
    if not log_path.is_file():
        return ""

    with log_path.open("rb") as file:
        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(max(0, size - max_bytes))
        data = file.read()

    return data.decode("utf-8", errors="replace")


def media_folder_config(folder_key):
    return MEDIA_FOLDERS.get(folder_key)


def summarize_detection_decisions(metadata):
    """Display each distinct check once while retaining the full saved history."""
    return sorted({reason.strip() for reason in (metadata or {}).get('alert_decisions', [])
                   if isinstance(reason, str) and reason.strip()})


def list_saved_media(folder_key, limit=80):
    folder = media_folder_config(folder_key)
    if folder is None:
        return []

    folder_path = folder["path"]
    if not folder_path.is_dir():
        return []

    items = []
    paths = folder_path.glob("frame_*.png") if folder_key == "analyzed_frames" else folder_path.iterdir()
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in folder["extensions"]:
            continue

        try:
            stat = path.stat()
        except OSError:
            continue

        metadata = load_metadata(path) if folder_key in ('clips', 'object_clips') else None
        delivery_status = None
        if folder_key == 'object_clips':
            import object_alerts
            delivery_status = object_alerts.get_outbox().status(path)
        evidence = []
        for name in (metadata or {}).get('evidence', []):
            if isinstance(name, str) and Path(name).name == name and (OBJECT_OUTPUT_DIR / 'detection_frames' / name).is_file():
                evidence.append({'name': name, 'url': f'/media/detection_frames/{name}'})
        frame_result = None
        if folder_key == "analyzed_frames":
            try:
                frame_result = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        items.append(
            {
                "name": path.name,
                "frame_result": frame_result,
                "detection_title": title_for_metadata(metadata) if folder_key == 'clips' else None,
                "delivery_status": delivery_status,
                "alert_reasons": sorted({str(event.get('reason')) for event in (metadata or {}).get('alert_events', []) if isinstance(event, dict) and event.get('reason')}),
                "alert_decisions": summarize_detection_decisions(metadata),
                "motion_associations": (metadata or {}).get('motion_associations', []),
                "crop_comparisons": (metadata or {}).get('crop_comparisons', []),
                "evidence": evidence,
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                "url": f"/media/{folder_key}/{path.name}",
                "type": folder["type"],
            }
        )

    items.sort(key=lambda item: item["modified"], reverse=True)
    return items[:limit]


def list_archived_media(folder_key, offset=0):
    if folder_key == "analyzed_frames":
        return []
    kind = {"clips": "motion", "object_clips": "object", "detection_frames": "image"}[folder_key]
    result = list_archive(kind, offset)
    if result is None:
        return None
    items = []
    for row in result.get("items", []):
        try:
            wrapper = json.loads(row.get("MetadataJson") or "{}")
            metadata = wrapper.get("detections") or {}
            media_id = str(row["MediaId"])
            delivery_status = None
            if folder_key == 'object_clips':
                import object_alerts
                delivery_status = object_alerts.get_outbox().status(OBJECT_OUTPUT_DIR / row["Filename"])
            items.append({"name": row["Filename"], "delivery_status": delivery_status, "archive_id": media_id,
                "review": row.get("Review"), "review_note": row.get("ReviewNote"),
                "detection_title": title_for_metadata(metadata) if metadata else None,
                "alert_reasons": sorted({str(e.get("reason")) for e in metadata.get("alert_events", []) if isinstance(e, dict) and e.get("reason")}),
                "alert_decisions": summarize_detection_decisions(metadata),
                "motion_associations": metadata.get("motion_associations", []),
                "crop_comparisons": metadata.get("crop_comparisons", []),
                "evidence": [{"name": name, "url": "/archive-image/" + quote(name, safe="")} for name in metadata.get("evidence", []) if isinstance(name, str) and Path(name).name == name],
                "size": row.get("SizeBytes", 0), "modified": row.get("CapturedAt") or wrapper.get("captured_at") or row.get("CreatedAt", ""),
                "url": "/archive-media/" + media_id, "type": MEDIA_FOLDERS[folder_key]["type"]})
        except (KeyError, TypeError, ValueError):
            logging.warning("Invalid archive record was skipped")
    return items


def sanitize_diagnostic(value):
    if isinstance(value, dict):
        return {key: sanitize_diagnostic(item) for key, item in value.items()
                if not any(word in str(key).lower() for word in ('password', 'token', 'secret', 'url', 'credential', 'settings', 'verification'))}
    if isinstance(value, list):
        return [sanitize_diagnostic(item) for item in value]
    if isinstance(value, str):
        value = re.sub(r'(?i)rtsp[s]?://[^\s]+', '[redacted stream]', value)
        value = re.sub(r'(?i)https?://[^\s]+', '[redacted link]', value)
        value = re.sub(r'(?i)(password|token|secret|sig|key)\s*[:=]\s*[^\s,;]+', r'\1=[redacted]', value)
        return value
    return value


def diagnostic_bundle():
    import object_alerts
    data = {'generated_at': datetime.now().astimezone().isoformat(), 'cameras': APP_STATE.worker_summaries(),
            'alerts': object_alerts.get_outbox().counts(),
            'archive': ARCHIVE_MANAGER.outbox.counts() if ARCHIVE_MANAGER else None, 'media': {}}
    for key in MEDIA_FOLDERS:
        local = list_saved_media(key, limit=30)
        remote = list_archived_media(key) if ARCHIVE_ENABLED else []
        data['media'][key] = {'local': local, 'archive': remote}
    payload = json.dumps(sanitize_diagnostic(data), indent=2, default=str).encode('utf-8')
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('diagnostics.json', payload)
    return output.getvalue()


def media_path_for_name(folder_key, filename):
    folder = media_folder_config(folder_key)
    if folder is None:
        return None

    filename = Path(filename).name
    if folder_key == "analyzed_frames" and not filename.startswith("frame_"):
        return None
    media_path = (folder["path"] / filename).resolve()
    media_root = folder["path"].resolve()
    if media_root not in media_path.parents or not media_path.is_file():
        return None
    if media_path.suffix.lower() not in folder["extensions"]:
        return None
    return media_path


class SecurityCameraWebHandler(BaseHTTPRequestHandler):
    server_version = "SecurityCameraWeb/1.0"

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            return self.send_html(INDEX_HTML)
        if parsed.path == "/activities":
            return self.send_html(ACTIVITY_HTML)
        if parsed.path.startswith("/api/activity-video/"):
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                return self.send_error(HTTPStatus.FORBIDDEN)
            match = re.fullmatch(r"/api/activity-video/([0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})[.]mp4", parsed.path)
            if not match:
                return self.send_error(HTTPStatus.NOT_FOUND)
            def disconnected():
                try:
                    ready, _, _ = select.select([self.connection], [], [], 0)
                    return bool(ready) and not self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                except BlockingIOError:
                    return False
                except OSError:
                    return True

            stream = open_activity_video(match[1], disconnected=disconnected)
            if stream is None:
                return self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
            with stream:
                return self.send_stream(stream, "video/mp4")
        if parsed.path.startswith("/api/activity-clip/"):
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                return self.send_error(HTTPStatus.FORBIDDEN)
            match = re.fullmatch(r"/api/activity-clip/(clip_[0-9a-fA-F-]{36})", parsed.path)
            if not match:
                return self.send_error(HTTPStatus.NOT_FOUND)
            result = archive_request(f"/activities/clips/{match[1]}/read", timeout=12)
            url = result.get("read_url") if result else None
            if not url or not url.startswith("https://"):
                return self.send_error(HTTPStatus.NOT_FOUND)
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", url)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if parsed.path == "/api/activities":
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                return self.send_error(HTTPStatus.FORBIDDEN)
            day = timeline_date(parsed.query)
            if not day:
                return self.send_json({"error": "Invalid activity date"}, HTTPStatus.BAD_REQUEST)
            config = CloudUploadConfig.from_environment()
            if not config:
                return self.send_json({"error": "Device not linked"}, HTTPStatus.SERVICE_UNAVAILABLE)
            result = archive_request(f"/activities?date={day}", config=config, timeout=25)
            if not isinstance(result, dict) or result.get("day") != day or not isinstance(result.get("activities"), list):
                return self.send_json({"error": "Timeline unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
            return self.send_assessment_content(json.dumps(filter_timeline(result)).encode("utf-8"), "application/json")
        if parsed.path == "/tv":
            return self.send_html(TV_HTML)
        if parsed.path == "/api/tv":
            with APP_STATE.lock:
                workers = list(APP_STATE.workers.values())
            return self.send_json([worker.tv.summary(worker) for worker in workers])
        if parsed.path.startswith("/tv/frame/"):
            worker = APP_STATE.get_worker(unquote(parsed.path[len("/tv/frame/"):]))
            if worker is not None:
                with worker.condition:
                    frame = worker.frame if worker.preview_enabled else None
                if frame:
                    return self.send_assessment_content(frame, "image/jpeg")
            return self.send_error(HTTPStatus.NOT_FOUND)
        if parsed.path == "/assessment-view.js":
            script = Path(__file__).with_name("assessment-view.js").read_bytes()
            return self.send_assessment_content(script, "application/javascript; charset=utf-8")
        if parsed.path == "/api/clip-assessments" or parsed.path.startswith("/api/clip-assessments/"):
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                return self.send_error(HTTPStatus.FORBIDDEN)
            if parsed.path == "/api/clip-assessments":
                offset = parse_qs(parsed.query).get("offset", ["0"])[0]
                if not re.fullmatch(r"[0-9]{1,9}", offset):
                    return self.send_json({"error": "Invalid assessment page"}, HTTPStatus.BAD_REQUEST)
                result = archive_request(f"/clip-assessments?offset={offset}")
                return self.send_assessment_content(
                    json.dumps(result if result is not None else {}).encode("utf-8"),
                    "application/json", HTTPStatus.OK if result is not None else HTTPStatus.SERVICE_UNAVAILABLE,
                )
            frame = re.fullmatch(r"/api/clip-assessments/(clip_[0-9a-fA-F-]{36})/frames/([1-9]|1[0-9]|20)", parsed.path)
            if not frame:
                return self.send_error(HTTPStatus.NOT_FOUND)
            image = archive_request(f"/clip-assessments/{frame[1]}/frames/{frame[2]}", jpeg=True)
            if image is None:
                return self.send_error(HTTPStatus.NOT_FOUND)
            return self.send_assessment_content(image, "image/jpeg")
        if parsed.path == "/api/defaults":
            return self.send_json(
                {
                    "settings": default_settings(),
                    "default_motion_sensitivity": DEFAULT_MOTION_SENSITIVITY,
                }
            )
        if parsed.path == "/api/workers":
            return self.send_json({
                "workers": APP_STATE.worker_summaries(),
                "detector_queue": OBJECT_DETECTOR.queue_snapshot() if OBJECT_DETECTOR else None,
            })
        if parsed.path == "/api/detector/queue":
            return self.send_json(OBJECT_DETECTOR.queue_snapshot() if OBJECT_DETECTOR else None)
        if parsed.path.startswith("/api/detector/frame/"):
            frame_id = parsed.path.rsplit("/", 1)[-1]
            frame = OBJECT_DETECTOR.preview_frame(frame_id) if OBJECT_DETECTOR else None
            if frame is None:
                return self.send_error(HTTPStatus.NOT_FOUND)
            import cv2
            height, width = frame.shape[:2]
            scale = min(1, 384 / max(width, height))
            if scale < 1:
                frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                                   interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if not ok:
                return self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(jpeg.nbytes))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(jpeg)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        if parsed.path.startswith("/api/detector/input/"):
            import cv2
            frame_id = parsed.path.rsplit("/", 1)[-1]
            image = OBJECT_DETECTOR.input_preview(frame_id) if OBJECT_DETECTOR else None
            if image is None:
                return self.send_error(HTTPStatus.NOT_FOUND, "YOLO input has rotated out of memory")
            ok, png = cv2.imencode(".png", image)
            if not ok:
                return self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
            return self.send_assessment_content(png.tobytes(), "image/png")
        if parsed.path.startswith(("/api/detector/view/", "/api/detector/display/")):
            from detector_geometry import resize_display
            import cv2
            from motion_view import build_canvas
            name = parsed.path.rsplit("/", 1)[-1]
            path = media_path_for_name("analyzed_frames", name)
            if path is None:
                return self.send_error(HTTPStatus.NOT_FOUND)
            try:
                record = json.loads(path.with_suffix(".json").read_text())
                frame = cv2.imread(str(path))
                if frame is None:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                zoom = parsed.path.startswith("/api/detector/view/")
                view = record["detector_view"] if zoom else {}
                if "display_size" in record and view.get("window_space") != "decoded":
                    frame = resize_display(frame, record["display_size"])
                canvas = frame
                if zoom:
                    if view["mode"] != "motion_zoom":
                        return self.send_error(HTTPStatus.NOT_FOUND)
                    canvas = build_canvas(frame, view["scene_height"], view["window_xywh"])
                    if view["mirror"]:
                        canvas = cv2.flip(canvas, 1)
                ok, png = cv2.imencode(".png", canvas)
            except (OSError, KeyError, ValueError, TypeError, cv2.error):
                return self.send_error(HTTPStatus.NOT_FOUND)
            if not ok:
                return self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
            return self.send_assessment_content(png.tobytes(), "image/png")
        if parsed.path == "/api/diagnostics/export":
            try:
                data = diagnostic_bundle()
            except (OSError, ValueError):
                return self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="security-camera-diagnostics.zip"')
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path == "/api/health":
            import shutil
            try:
                disk_free = shutil.disk_usage(OUTPUT_DIR if OUTPUT_DIR.exists() else Path.home()).free
                archive = ARCHIVE_MANAGER.outbox.counts() if ARCHIVE_MANAGER else None
                import object_alerts
                alerts = object_alerts.get_outbox().counts()
                selected = CAMERA_REGISTRY.read()
                cameras = APP_STATE.worker_summaries()
                active = {camera['source_id'] for camera in cameras}
                return self.send_json({"disk_free_bytes": disk_free, "cameras": cameras,
                    "selected_not_running": len(set(selected) - active), "archive_enabled": ARCHIVE_ENABLED, "archive": archive, "alerts": alerts})
            except (OSError, ValueError):
                return self.send_json({"error": "Health status unavailable"}, HTTPStatus.SERVICE_UNAVAILABLE)
        if parsed.path == "/api/clip-test":
            return self.send_json({"job": CLIP_REPLAY.snapshot()})
        if parsed.path.startswith('/replay-media/'):
            parts = unquote(parsed.path[len('/replay-media/'):]).split('/')
            if not parts or len(parts[0]) != 32 or not all(c in '0123456789abcdef' for c in parts[0]):
                return self.send_error(HTTPStatus.BAD_REQUEST)
            root = (CLIP_REPLAY.root / parts[0]).resolve()
            path = root.joinpath(*parts[1:]).resolve()
            if root not in path.parents or not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS | IMAGE_EXTENSIONS:
                return self.send_error(HTTPStatus.NOT_FOUND)
            return self.send_file_path(path)
        if parsed.path == "/api/logs":
            return self.send_json({"text": read_log_tail()})
        if parsed.path == "/api/media":
            query = parse_qs(parsed.query)
            folder_key = query.get("folder", ["clips"])[0]
            folder = media_folder_config(folder_key)
            if folder is None:
                return self.send_json({"error": "Unknown media folder"}, HTTPStatus.BAD_REQUEST)
            try:
                page = max(0, int(query.get("page", ["0"])[0]))
                if page > 10000:
                    raise ValueError("page out of range")
            except ValueError:
                return self.send_json({"error": "Invalid archive page"}, HTTPStatus.BAD_REQUEST)
            archived = list_archived_media(folder_key, page * 100) if ARCHIVE_ENABLED else []
            if folder_key == "analyzed_frames":
                frames = list_saved_media(folder_key, limit=500)
                start = page * 25
                local_items = frames[start:start + 25]
                has_more = start + 25 < len(frames)
                if OBJECT_DETECTOR:
                    available = OBJECT_DETECTOR.recent_input_ids()
                    for item in local_items:
                        frame_id = Path(item['name']).stem.rsplit('_', 1)[-1]
                        if frame_id in available:
                            item['input_url'] = '/api/detector/input/' + frame_id
            else:
                local_items = list_saved_media(folder_key) if page == 0 else []
                has_more = bool(archived and len(archived) == 100)
            archived_names = {item['name'] for item in (archived or [])}
            combined = [item for item in local_items if item['name'] not in archived_names] + (archived or [])
            combined.sort(key=lambda item: item.get("modified", ""), reverse=True)
            return self.send_json(
                {
                    "folder": folder_key,
                    "label": folder["label"],
                    "archive_unavailable": ARCHIVE_ENABLED and archived is None,
                    "page": page, "has_more": has_more,
                    "items": combined,
                    "folders": [
                        {"key": key, "label": config["label"], "type": config["type"]}
                        for key, config in MEDIA_FOLDERS.items()
                    ],
                }
            )
        if parsed.path == "/api/clips":
            return self.send_json({"clips": list_saved_media("clips")})
        if parsed.path.startswith("/archive-image/"):
            name = unquote(parsed.path[len("/archive-image/"):])
            if not name or Path(name).name != name:
                return self.send_error(HTTPStatus.BAD_REQUEST)
            local = media_path_for_name("detection_frames", name)
            if local:
                return self.send_media_file("detection_frames", name)
            result = archive_request("/archive/image-by-name/" + quote(name, safe="") + "/read")
            url = result.get("read_url") if result else None
            if not url or not url.startswith("https://"):
                return self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", url)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if parsed.path.startswith("/archive-media/"):
            import uuid
            try:
                media_id = str(uuid.UUID(parsed.path[len("/archive-media/"):]))
            except ValueError:
                return self.send_error(HTTPStatus.BAD_REQUEST)
            result = archive_request(f"/archive/{media_id}/read")
            url = result.get("read_url") if result else None
            if not url or not url.startswith("https://"):
                return self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", url)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if parsed.path.startswith("/media/"):
            media_path = parsed.path[len("/media/"):]
            folder_key, _separator, filename = media_path.partition("/")
            return self.send_media_file(folder_key, unquote(filename))
        if parsed.path.startswith("/clips/"):
            filename = unquote(parsed.path[len("/clips/"):])
            return self.send_media_file("clips", filename)
        if parsed.path.startswith("/preview/"):
            source_id = unquote(parsed.path[len("/preview/"):])
            return self.send_preview(source_id)
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == '/api/gemma-clip-test':
            return self.handle_gemma_clip_test(parsed)
        if parsed.path == '/api/clip-test':
            return self.handle_clip_test(parsed)
        if parsed.path == "/api/analyzed-frame/replay":
            from replay_frame_transfer import FRAME_NAME, transfer_frame
            from urllib.error import HTTPError, URLError
            payload = self.read_json()
            if not isinstance(payload, dict):
                return self.send_json({"error": "Invalid replay request"}, HTTPStatus.BAD_REQUEST)
            name = payload.get("filename")
            recorded_at = payload.get("recorded_at")
            if (not isinstance(name, str) or not FRAME_NAME.fullmatch(name)
                    or not isinstance(recorded_at, str)):
                return self.send_json({"error": "Invalid frame or recording time"}, HTTPStatus.BAD_REQUEST)
            path = media_path_for_name("analyzed_frames", name)
            if path is None:
                return self.send_json({"error": "The frame has rotated out of the local archive"}, HTTPStatus.NOT_FOUND)
            try:
                status = transfer_frame(path, recorded_at)
            except ValueError as error:
                return self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except FileNotFoundError:
                return self.send_json({"error": "The frame is no longer available"}, HTTPStatus.NOT_FOUND)
            except HTTPError as error:
                reason = ("The cloud API rejected the device credentials" if error.code == 403
                          else f"The cloud API could not save the case (HTTP {error.code}).")
                return self.send_json({"error": reason}, HTTPStatus.BAD_GATEWAY)
            except (TimeoutError, URLError) as error:
                if isinstance(getattr(error, "reason", error), TimeoutError):
                    return self.send_json({"error": "The cloud save timed out. Try saving this frame again."},
                                          HTTPStatus.GATEWAY_TIMEOUT)
                return self.send_json({"error": "Could not reach the cloud replay API"}, HTTPStatus.BAD_GATEWAY)
            except OSError:
                return self.send_json({"error": "Could not reach the cloud replay API"}, HTTPStatus.BAD_GATEWAY)
            return self.send_json({"status": status})
        if parsed.path == "/api/scan":
            return self.handle_scan()
        if parsed.path == "/api/stream/start":
            return self.handle_stream_start()
        if parsed.path == "/api/stream/stop":
            return self.handle_stream_stop()
        if parsed.path == "/api/stream/aspect-ratio":
            return self.handle_aspect_ratio()
        if parsed.path == "/api/stream/main-stream":
            return self.handle_main_stream()
        if parsed.path == "/api/stream/sensitivity":
            return self.handle_sensitivity()
        if parsed.path == "/api/stream/recording-interval":
            return self.handle_recording_interval()
        if parsed.path == "/api/stream/instant-human-area":
            return self.handle_stream_instant_human_area()
        if parsed.path == "/api/stream/exclusions":
            return self.handle_stream_exclusions()
        if parsed.path == "/api/preview/set":
            return self.handle_preview_set()
        self.send_error(HTTPStatus.NOT_FOUND)

    def handle_gemma_clip_test(self, parsed):
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            return self.send_error(HTTPStatus.FORBIDDEN)
        if self.headers.get_content_type() != "application/octet-stream":
            return self.send_json({"error": "Choose a video to test."}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_time = parse_qs(parsed.query).get("recorded_at", [""])[0]
            captured_at = None
            if raw_time:
                local_time = datetime.fromisoformat(raw_time)
                if local_time.tzinfo is not None:
                    raise ValueError("Expected local capture time")
                captured_at = local_time.replace(tzinfo=GEMMA_CAPTURE_ZONE)
        except ValueError:
            return self.send_json({"error": "Invalid upload size or capture time."}, HTTPStatus.BAD_REQUEST)
        if not 0 < length <= MAX_TEST_BYTES:
            return self.send_json({"error": "Choose a video no larger than 25 MiB."}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        if not GEMMA_TEST_SLOT.acquire(blocking=False):
            return self.send_json({"error": "A VLM clip test is already running."}, HTTPStatus.TOO_MANY_REQUESTS)
        try:
            self.connection.settimeout(30)
            status, result = assess_test_clip(self.rfile, length, captured_at)
            return self.send_assessment_content(json.dumps(result).encode("utf-8"), "application/json", status)
        finally:
            GEMMA_TEST_SLOT.release()

    def handle_clip_test(self, parsed):
        import shutil
        from replay_url import download_replay_url, replay_url_suffix, validate_downloaded_media
        params = parse_qs(parsed.query)
        from_url = params.get('source') == ['url']
        source_id = params.get('camera', [''])[0]
        if source_id:
            worker = APP_STATE.get_worker(source_id)
            if worker is None:
                return self.send_json({'error': 'Camera is not running.'}, HTTPStatus.BAD_REQUEST)
        else:
            # Uploaded tests use neutral defaults, not another camera's private zones.
            worker = WorkerState(source_id='test-default', label='Default test settings',
                                 stop_event=threading.Event(), thread=None, kind='test',
                                 sensitivity=DEFAULT_MOTION_SENSITIVITY, motion_algorithm='difference',
                                 excluded_areas=[])
        if OBJECT_DETECTOR is None or OBJECT_DETECTOR.health() not in ('ready', 'degraded'):
            return self.send_json({'error': 'Object detection is not ready.'}, HTTPStatus.SERVICE_UNAVAILABLE)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            url = None
            if from_url:
                if not 0 < length <= 8192:
                    raise ValueError('Enter a direct HTTPS link to a supported image or video.')
                self.connection.settimeout(30)
                url = self.rfile.read(length).decode('utf-8').strip()
                suffix = replay_url_suffix(url)
            else:
                suffix = Path(params.get('filename', [''])[0]).suffix.lower()
            media_limit = (25 if suffix in IMAGE_EXTENSIONS else 250) * 1024 * 1024
            if not from_url and not 0 < length <= media_limit:
                if suffix in IMAGE_EXTENSIONS:
                    raise ValueError('Choose an image no larger than 25 MB.')
                raise ValueError('Choose a video no larger than 250 MB.')
            stage = params.get('stage', ['motion'])[0]
            CLIP_REPLAY.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            available = shutil.disk_usage(CLIP_REPLAY.root).free - 2048 * 1024 * 1024
            if available < (1 if from_url else length):
                raise ValueError('Not enough free disk space for this test.')
            path, recorded_at = CLIP_REPLAY.reserve(worker, params.get('recorded_at', [''])[0], suffix, stage)
        except (ValueError, OSError) as exc:
            return self.send_json({'error': str(exc)}, HTTPStatus.BAD_REQUEST)
        try:
            remaining = length
            self.connection.settimeout(30)
            with path.open('xb') as output:
                os.chmod(path, 0o600)
                if from_url:
                    download_replay_url(url, output, min(media_limit, available))
                while not from_url and remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise OSError('Upload ended early')
                    output.write(chunk)
                    remaining -= len(chunk)
            if from_url:
                validate_downloaded_media(path)
            CLIP_REPLAY.start(path, recorded_at, worker, OBJECT_DETECTOR, worker.motion_algorithm)
            return self.send_json({'job': CLIP_REPLAY.snapshot()}, HTTPStatus.ACCEPTED)
        except (OSError, ValueError) as exc:
            path.unlink(missing_ok=True)
            if from_url:
                message = 'Download failed. Check that the HTTPS link opens the media directly and is still valid.'
                CLIP_REPLAY.fail(message)
                logging.warning('Clip test download failed (%s)', type(exc).__name__)
                return self.send_json({'error': message}, HTTPStatus.BAD_REQUEST)
            CLIP_REPLAY.fail('Upload failed. Please try again.')
            logging.warning('Clip test upload failed (%s)', type(exc).__name__)
            return self.send_json({'error': 'Upload failed.'}, HTTPStatus.BAD_REQUEST)

    def handle_scan(self):
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            return self.send_error(HTTPStatus.FORBIDDEN)
        settings = self.read_json().get("settings", {})
        if not isinstance(settings, dict) or not settings.get("ip_address"):
            return self.send_json({"error": "Enter the DVR address."}, HTTPStatus.BAD_REQUEST)
        if not SCAN_LOCK.acquire(blocking=False):
            return self.send_json({"error": "A camera scan is already running. Please wait a moment."},
                                  HTTPStatus.CONFLICT)
        try:
            streams, messages = web_discovery.discover(settings)
        except subprocess.TimeoutExpired:
            return self.send_json({"error": "Discovery timed out. Check the DVR address and RTSP port."},
                                  HTTPStatus.GATEWAY_TIMEOUT)
        except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, KeyError, TypeError):
            return self.send_json({"error": "Could not read the DVR stream list."}, HTTPStatus.BAD_GATEWAY)
        except ValueError as error:
            return self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        finally:
            SCAN_LOCK.release()
        APP_STATE.scan_messages = messages
        self.send_json({"streams": [stream_to_json(stream) for stream in streams], "messages": messages})

    def handle_stream_start(self):
        try:
            worker = start_camera(self.read_json())
        except ValueError as exc:
            return self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except OSError:
            logging.exception("Could not persist camera selection")
            return self.send_json({"error": "Could not save camera selection."}, HTTPStatus.INTERNAL_SERVER_ERROR)
        self.send_json({"worker": {"source_id": worker.source_id, "label": worker.label}})

    def handle_aspect_ratio(self):
        payload = self.read_json()
        source_id = str(payload.get("source_id", "")).strip()
        ratio = payload.get("aspect_ratio")
        if ratio not in ASPECT_RATIOS:
            return self.send_json({"error": "Invalid camera aspect ratio."}, HTTPStatus.BAD_REQUEST)
        try:
            with APP_STATE.lock:
                worker = APP_STATE.get_worker(source_id)
                if not worker or not worker.aspect_key or worker.stop_event.is_set():
                    return self.send_json({"error": "Camera is not ready."}, HTTPStatus.CONFLICT)
                ASPECT_SETTINGS.put(worker.aspect_key, {"ratio": ratio})
                worker.aspect_ratio = ratio
        except (OSError, ValueError):
            return self.send_json({"error": "Could not save aspect ratio."}, HTTPStatus.INTERNAL_SERVER_ERROR)
        return self.send_json({"source_id": source_id, "aspect_ratio": ratio})

    def handle_main_stream(self):
        payload = self.read_json()
        source_id = str(payload.get("source_id", "")).strip()
        enabled = payload.get("use_main_stream")
        if not isinstance(enabled, bool):
            return self.send_json({"error": "Invalid main stream option."}, HTTPStatus.BAD_REQUEST)
        try:
            with APP_STATE.lock:
                worker = APP_STATE.get_worker(source_id)
                selected = CAMERA_REGISTRY.read().get(source_id)
                if worker is None or selected is None:
                    return self.send_json({"error": "Camera is not running."}, HTTPStatus.NOT_FOUND)
                if not worker.main_stream_supported:
                    return self.send_json({"error": "No paired main stream."}, HTTPStatus.BAD_REQUEST)
                CAMERA_REGISTRY.put(source_id, dict(selected, use_main_stream=enabled))
                worker.use_main_stream = enabled
        except (OSError, ValueError):
            return self.send_json({"error": "Could not save camera settings."}, HTTPStatus.INTERNAL_SERVER_ERROR)
        return self.send_json({"use_main_stream": enabled})

    def handle_sensitivity(self):
        payload = self.read_json()
        source_id = str(payload.get('source_id', '')).strip()
        level = payload.get('sensitivity')
        if type(level) is not int or not 1 <= level <= 10:
            return self.send_json({'error': 'Choose a level from 1 to 10.'}, HTTPStatus.BAD_REQUEST)
        try:
            with APP_STATE.lock:
                worker = APP_STATE.get_worker(source_id)
                selected = CAMERA_REGISTRY.read().get(source_id)
                if worker is None or selected is None:
                    return self.send_json({'error': 'Camera is not running.'}, HTTPStatus.NOT_FOUND)
                CAMERA_REGISTRY.put(source_id, dict(selected, sensitivity=level))
                worker.sensitivity = level
        except (OSError, ValueError):
            return self.send_json({'error': 'Could not save motion sensitivity.'}, HTTPStatus.INTERNAL_SERVER_ERROR)
        return self.send_json({'source_id': source_id, 'sensitivity': level})

    def handle_recording_interval(self):
        payload = self.read_json()
        source_id = str(payload.get('source_id', '')).strip()
        try:
            interval = parse_motion_record_interval(payload.get('interval_seconds'))
            if payload.get('interval_seconds') is None:
                raise ValueError('An interval is required.')
            with APP_STATE.lock:
                worker = APP_STATE.get_worker(source_id)
                if worker is None:
                    return self.send_json({'error': 'Camera is not running.'}, HTTPStatus.NOT_FOUND)
                selected = CAMERA_REGISTRY.read().get(source_id)
                if selected is None:
                    raise ValueError('Camera settings are not available.')
                save_motion_record_interval(source_id, interval)
                selected['motion_record_interval_seconds'] = interval
                CAMERA_REGISTRY.put(source_id, selected)
                worker.motion_record_interval_seconds = interval
            return self.send_json({'source_id': source_id, 'interval_seconds': interval})
        except ValueError as exc:
            return self.send_json({'error': str(exc)}, HTTPStatus.BAD_REQUEST)
        except OSError:
            logging.exception('Could not save motion clip interval')
            return self.send_json({'error': 'Could not save motion clip interval.'}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def handle_stream_exclusions(self):
        payload = self.read_json()
        source_id = str(payload.get("source_id", "")).strip()
        areas = payload.get("excluded_areas")
        worker = APP_STATE.get_worker(source_id)
        if worker is None:
            return self.send_json({"error": "Camera is not running."}, HTTPStatus.NOT_FOUND)
        try:
            FrameDifferenceMotion.validate_exclusions(areas)
            save_camera_exclusions(source_id, areas)
            worker.set_exclusions(areas)
        except (ValueError, OSError) as exc:
            logging.warning("Could not save motion exclusions: %s", type(exc).__name__)
            return self.send_json({"error": "Could not save exclusion areas; check the rectangles and storage."}, HTTPStatus.BAD_REQUEST)
        self.send_json({"source_id": source_id, "excluded_areas": worker.current_exclusions()})

    def handle_stream_instant_human_area(self):
        payload = self.read_json()
        source_id = str(payload.get("source_id", "")).strip()
        areas = payload.get("instant_human_areas")
        if areas is None and isinstance(payload.get("instant_human_area"), list):
            area = payload["instant_human_area"]
            areas = [area] if area else []
        worker = APP_STATE.get_worker(source_id)
        if worker is None:
            return self.send_json({"error": "Camera is not running."}, HTTPStatus.NOT_FOUND)
        if not isinstance(areas, list) or len(areas) > MAX_PRIORITY_AREAS:
            return self.send_json({"error": f"Draw up to {MAX_PRIORITY_AREAS} person priority areas."}, HTTPStatus.BAD_REQUEST)
        try:
            save_camera_exclusions(source_id, areas, INSTANT_HUMAN_FILE)
            worker.set_instant_human_areas(areas)
        except ValueError as exc:
            return self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except OSError:
            logging.exception("Could not save the priority areas")
            return self.send_json({"error": "Could not save the person priority areas."}, HTTPStatus.BAD_REQUEST)
        self.send_json({"source_id": source_id, "instant_human_areas": worker.current_instant_human_areas()})

    def handle_stream_stop(self):
        payload = self.read_json()
        source_id = str(payload.get("source_id", "")).strip()
        with APP_STATE.lock:
            try:
                CAMERA_REGISTRY.remove(source_id)
            except (OSError, ValueError):
                logging.exception("Could not update camera selection")
                return self.send_json({"error": "Could not save camera selection."}, HTTPStatus.INTERNAL_SERVER_ERROR)
            worker = APP_STATE.get_worker(source_id)
            if worker is None:
                return self.send_json({"stopped": False})
            worker.status = "stopping"
            worker.stop_event.set()

        worker.status = "stopping"
        worker.stop_event.set()
        with worker.condition:
            worker.condition.notify_all()
        self.send_json({"stopped": True})

    def handle_preview_set(self):
        payload = self.read_json()
        source_id = str(payload.get("source_id", "")).strip()
        enabled = bool(payload.get("enabled"))
        worker = APP_STATE.get_worker(source_id)
        if worker is None:
            return self.send_json({"error": "Worker is not running"}, HTTPStatus.NOT_FOUND)

        worker.preview_enabled = enabled
        if not enabled:
            with worker.condition:
                worker.frame = None
                worker.frame_version += 1
                worker.condition.notify_all()
        logging.info("Preview %s for %s", "enabled" if enabled else "disabled", worker.label)
        self.send_json({"source_id": source_id, "preview_enabled": worker.preview_enabled})

    def send_preview(self, source_id):
        worker = APP_STATE.get_worker(source_id)
        if worker is None:
            self.send_error(HTTPStatus.NOT_FOUND, "Preview source is not running")
            return

        boundary = "frame"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        last_version = -1
        try:
            while not worker.stop_event.is_set():
                with worker.condition:
                    worker.condition.wait_for(
                        lambda: worker.frame_version != last_version or worker.stop_event.is_set(),
                        timeout=5,
                    )
                    frame = worker.frame
                    last_version = worker.frame_version

                if frame is None:
                    continue

                self.wfile.write(f"--{boundary}\r\n".encode("ascii"))
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            return

    def send_media_file(self, folder_key, filename):
        media_path = media_path_for_name(folder_key, filename)
        if media_path is None:
            self.send_error(HTTPStatus.NOT_FOUND, "Media file not found")
            return

        return self.send_file_path(media_path)

    def send_file_path(self, media_path):
        content_type = mimetypes.guess_type(media_path.name)[0] or "application/octet-stream"
        with media_path.open("rb") as file:
            return self.send_stream(file, content_type)

    def send_stream(self, file, content_type):
        file_size = file.seek(0, 2)
        range_header = self.headers.get("Range", "")
        start = 0
        end = file_size - 1
        status = HTTPStatus.OK

        if range_header.startswith("bytes="):
            range_value = range_header.split("=", 1)[1].split(",", 1)[0]
            match = re.fullmatch(r"([0-9]{0,18})-([0-9]{0,18})", range_value)
            if not match or not any(match.groups()):
                return self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            if match[1]:
                start = int(match[1])
                if match[2]:
                    end = min(end, int(match[2]))
            else:
                start = max(0, file_size - int(match[2]))
            if start < 0 or end >= file_size or start > end:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            status = HTTPStatus.PARTIAL_CONTENT

        content_length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(content_length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()

        file.seek(start)
        remaining = content_length
        while remaining > 0:
            chunk = file.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            self.wfile.write(chunk)
            remaining -= len(chunk)

    def read_json(self):
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            return {}
        return json.loads(self.rfile.read(content_length).decode("utf-8"))

    def send_html(self, html):
        body = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_assessment_content(self, body, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Security Camera Browser Console</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #eef1f4;
      --panel: #ffffff;
      --line: #c8d0d8;
      --text: #18212b;
      --muted: #5c6875;
      --accent: #126a6f;
      --accent-dark: #0d5155;
      --danger: #a33434;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font: 14px/1.4 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px 16px;
      padding: 14px 18px;
      border-bottom: 1px solid var(--line);
      background: #fbfcfd;
    }
    h1 {
      margin: 0;
      font-size: 18px;
      font-weight: 650;
      letter-spacing: 0;
    }
    main {
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 14px;
      padding: 14px;
    }
    section {
      min-width: 0;
      max-width: 100%;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
    }
    h2 {
      margin: 0 0 12px;
      font-size: 15px;
      font-weight: 650;
    }
    label {
      display: block;
      margin: 10px 0 5px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 600;
    }
    input, select {
      width: 100%;
      min-height: 34px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 7px 9px;
      background: #fff;
      color: var(--text);
      font: inherit;
    }
    input[type="checkbox"] {
      width: auto;
      min-height: 0;
    }
    button {
      min-height: 34px;
      border: 1px solid var(--accent);
      border-radius: 6px;
      padding: 7px 10px;
      background: var(--accent);
      color: white;
      font: inherit;
      font-weight: 650;
      cursor: pointer;
    }
    button.secondary {
      background: #fff;
      color: var(--accent-dark);
    }
    button.danger {
      border-color: var(--danger);
      background: var(--danger);
    }
    button:disabled {
      opacity: 0.55;
      cursor: wait;
    }
    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }
    .checks {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 7px 10px;
      margin-top: 6px;
    }
    .checks label {
      display: flex;
      align-items: center;
      gap: 7px;
      margin: 0;
      color: var(--text);
      font-size: 13px;
      font-weight: 500;
    }
    .stack {
      display: grid;
      min-width: 0;
      gap: 14px;
    }
    .status {
      min-height: 38px;
      color: var(--muted);
      white-space: pre-wrap;
    }
    .stream-list {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 230px), 1fr));
      gap: 8px;
    }
    .preview-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr));
      gap: 10px;
    }
    .preview-statuses { display: flex; flex-wrap: wrap; gap: 5px; margin: 0 0 8px; }
    .detector-queue progress:not([hidden]) { display: block; width: min(100%, 360px); margin: 6px 0; }
    .detector-frames { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr)); gap: 12px; padding: 0; list-style: none; }
    .detector-frames li { overflow-wrap: anywhere; max-width: 560px; }
    .detector-frames li div { padding: 6px 0; font-size: 13px; font-weight: 600; }
    .detector-frames img { display: block; width: 100%; height: auto; object-fit: contain; background: #111923; }
    .preview-badge { display: inline-flex; align-items: center; gap: 5px; min-height: 22px; padding: 2px 7px; border: 1px solid #dce4e9; border-radius: 5px; background: #f2f6f8; color: #52606d; font-size: 11px; line-height: 1.25; font-weight: 600; }
    .recording-indicator.active { border-color: #f3b9b3; background: #fff1ef; color: #b42318; }
    .recording-indicator.active::before { content: ""; width: 7px; height: 7px; flex: none; border-radius: 50%; background: #d92d20; }
    .detection-indicator.active { border-color: #a6ddc2; background: #eaf8f0; color: #17643b; }
    @media (min-width: 1320px) {
      .preview-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }
    .stream-item, .preview-item {
      min-width: 0;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 9px;
      background: #fbfcfd;
    }
    .stream-top {
      display: grid;
      grid-template-columns: 1fr;
      gap: 8px;
    }
    .stream-controls {
      display: grid;
      grid-template-columns: 76px minmax(74px, auto);
      gap: 8px;
      align-items: end;
    }
    .stream-controls input,
    .stream-controls button {
      min-height: 30px;
      padding-top: 5px;
      padding-bottom: 5px;
    }
    .stream-controls .encryption-option { grid-column: 1 / -1; display:flex; align-items:center; gap:6px; margin:0; font-size:12px; }
    .stream-controls .encryption-option input { min-height:0; width:auto; }
    .stream-controls input[type="password"] { grid-column:1 / -1; min-width:0; }
    .stream-controls label[hidden], .stream-controls input[hidden], .preview-badge[hidden] { display:none; }
    .stream-title {
      font-weight: 650;
      font-size: 13px;
      overflow-wrap: anywhere;
    }
    .stream-meta {
      margin-top: 3px;
      color: var(--muted);
      font-size: 11px;
      overflow-wrap: anywhere;
    }
    .preview-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 6px 10px;
      margin-bottom: 6px;
    }
    .preview-title {
      min-width: 0;
      font-weight: 650;
      font-size: 13px;
      overflow-wrap: anywhere;
    }
    .preview-actions { display: flex; flex-wrap: wrap; gap: 4px; margin: 0; }
    .preview-actions button { min-height: 27px; padding: 4px 7px; font-size: 11px; line-height: 1.2; }
    .ratio-control { display: flex; align-items: center; gap: 6px; margin: 0 0 8px; flex-wrap: wrap; }
    .ratio-control label { margin: 0; font-size: 12px; }
    .ratio-control select { width: auto; min-height: 30px; padding: 3px 8px; font-size: 13px; }
    .ratio-control span { font-size: 12px; color: var(--muted); }
    .preview-item img {
      display: block;
      width: 100%;
      height: auto;
      object-fit: contain;
      background: #101820;
      border-radius: 6px;
    }
    dialog.connection-dialog { width: min(calc(100vw - 24px), 500px); max-height: 90vh; overflow: auto; border: 1px solid var(--line); border-radius: 10px; padding: 16px; }
    dialog.connection-dialog::backdrop { background: rgba(0,0,0,.65); }
    dialog.connection-dialog .status { min-height: 0; margin-top: 8px; }
    dialog.interval-dialog { width: min(calc(100vw - 24px), 460px); border: 1px solid var(--line); border-radius: 10px; padding: 16px; }
    dialog.interval-dialog::backdrop { background: rgba(0,0,0,.65); }
    dialog.zone-dialog { width: min(calc(100vw - 24px), 1000px); max-width: calc(100vw - 24px); max-height: 94vh; border: 1px solid var(--line); border-radius: 10px; padding: 16px; }
    dialog.zone-dialog::backdrop { background: rgba(0,0,0,.65); }
    .zone-stage { position: relative; width: fit-content; max-width: 100%; margin: auto; line-height: 0; background: #101820; }
    .zone-stage img { width: auto; height: auto; max-width: 100%; max-height: calc(100vh - 240px); display: block; }
    .zone-stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; cursor: crosshair; touch-action: none; }
    .zone-help { color: var(--muted); margin: 8px 0; }
    .preview-placeholder {
      display: grid;
      place-items: center;
      width: 100%;
      aspect-ratio: 4 / 3;
      border: 1px solid #1f2933;
      border-radius: 6px;
      background: #101820;
      color: #d9e2ec;
      font-size: 12px;
      font-weight: 650;
      text-align: center;
      padding: 12px;
    }
    .video-controls {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 82px;
      gap: 10px;
      align-items: end;
    }
    .section-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 12px;
    }
    .section-head h2 {
      margin: 0;
    }
    .section-head button {
      min-height: 30px;
      padding: 5px 9px;
    }
    .clip-list {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr));
      gap: 10px;
      max-height: 420px;
      overflow: auto;
      padding-right: 4px;
    }
    .clip-item {
      min-width: 0;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 9px;
      background: #fbfcfd;
    }
    .frame-thumbnail { position: relative; display: block; }
    .frame-result {
      position: absolute; left: 6px; bottom: 6px; max-width: calc(100% - 12px);
      background: #16232a; color: #fff; border-radius: 4px;
      padding: 4px 7px; font-size: .78rem; overflow-wrap: anywhere;
    }
    .clip-title {
      font-weight: 650;
      font-size: 13px;
      overflow-wrap: anywhere;
    }
    .clip-meta {
      margin: 4px 0 8px;
      color: var(--muted);
      font-size: 11px;
      overflow-wrap: anywhere;
    }
    .clip-item video {
      display: block;
      width: 100%;
      aspect-ratio: 16 / 9;
      background: #101820;
      border-radius: 6px;
    }
    .clip-item img {
      display: block;
      width: 100%;
      aspect-ratio: 16 / 9;
      object-fit: contain;
      background: #101820;
      border-radius: 6px;
    }
    .video-placeholder {
      display: grid;
      place-items: center;
      width: 100%;
      aspect-ratio: 16 / 9;
      border: 1px solid #1f2933;
      border-radius: 6px;
      background: #101820;
      color: #d9e2ec;
      font-size: 12px;
      font-weight: 650;
    }
    .clip-actions {
      display: flex;
      flex-wrap: wrap;
      min-width: 0;
      gap: 8px;
      margin-top: 8px;
    }
    .clip-actions a {
      max-width: 100%;
      overflow-wrap: anywhere;
      color: var(--accent-dark);
      font-size: 12px;
      font-weight: 650;
      text-decoration: none;
    }
    .evidence-details { margin-top: 8px; min-width: 0; }
    .evidence-details summary { color: var(--accent-dark); cursor: pointer; font-size: 12px; font-weight: 650; }
    .media-more { display: flex; justify-content: center; align-items: center; gap: 12px; margin-top: 12px; }
    .media-more button { min-height: 30px; padding: 5px 14px; }
    .media-more[hidden] { display: none; }
    .media-tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin: 0 0 10px;
    }
    .media-tab {
      min-height: 30px;
      border-color: var(--line);
      background: #fff;
      color: var(--text);
      padding: 5px 9px;
    }
    .media-tab.active {
      border-color: var(--accent);
      background: var(--accent);
      color: #fff;
    }
    .logs-section {
      margin: 0 14px 14px;
    }
    .logs-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 10px;
    }
    .logs-head h2 {
      margin: 0;
    }
    .logs-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    .logs-actions label {
      display: flex;
      align-items: center;
      gap: 6px;
      margin: 0;
      color: var(--text);
      font-size: 13px;
      font-weight: 500;
    }
    .logs-actions button {
      min-height: 30px;
      padding: 5px 9px;
    }
    .log-pane {
      width: 100%;
      height: 230px;
      margin: 0;
      overflow: auto;
      border: 1px solid #1f2933;
      border-radius: 6px;
      padding: 10px;
      background: #101820;
      color: #d9e2ec;
      font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
    }
    @media (max-width: 860px) {
      main { grid-template-columns: 1fr; }
      .stream-top { grid-template-columns: 1fr; }
      .row, .video-controls { grid-template-columns: 1fr; }
    }

.assessment-panel { margin-block: 1.5rem; }
.assessment-panel summary { cursor: pointer; overflow-wrap: anywhere; }
.assessment-panel > summary { font-size: 1.25rem; font-weight: 700; margin-bottom: .75rem; }
.assessment-entry { padding: .75rem 0; border-bottom: 1px solid currentColor; overflow-wrap: anywhere; }
.assessment-entry p { white-space: pre-wrap; }
.assessment-frames { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 12rem), 1fr)); gap: .75rem; margin-block: .75rem; }
.assessment-frames figure { margin: 0; }
.assessment-frames img { display: block; max-width: 100%; height: auto; border-radius: .375rem; }
.assessment-frames figcaption { margin-top: .35rem; }
  </style>
<script defer src="/assessment-view.js"></script>
</head>
<body>
  <header>
    <h1>Motion Detection Console</h1>
    <div id="connectionStatus">Idle</div>
    <div id="healthStatus" role="status"></div>
    <a href="/activities">Activity timeline</a>
    <a href="/tv" target="_blank" rel="noopener">TV mode</a>
    <a href="/api/diagnostics/export">Download diagnostics</a>
    <button id="connectionOpen" class="secondary" type="button">Connection settings</button>
  </header>

  <main>
    <div class="stack">
      <section>
        <h2>Streams</h2>
        <div id="scanStatus" class="status">Enter NVR details, then connect to discover streams.</div>
        <div id="streamList" class="stream-list"></div>
      </section>

      <section>
        <h2>Previews</h2>
        <div id="previewGrid" class="preview-grid"></div>
      </section>

      <section class="detector-queue">
        <h2>Shared detector</h2>
        <div id="sharedDetectorStatus" class="status" role="status">Loading…</div>
        <progress id="sharedDetectorFill" aria-label="Detector queue fill" hidden></progress>
        <div id="sharedDetectorCounts" class="status"></div>
        <h3>Detector frames</h3>
        <ul id="sharedDetectorFrames" class="detector-frames"></ul>
      </section>

      <section>
        <h2>Test an image or clip</h2>
        <p class="status">Tests use default motion settings (sensitivity 5, no excluded areas). Choose where to start. Motion needs video; object and scenario tests skip motion. Scenario testing first identifies objects in the image. No WhatsApp is sent. Videos run at recording speed and may slow live detection. Local tests stay on this Pi, separate from the live archive. The optional VLM test sends the selected video to the cloud API.</p>
        <label for="clipTestCamera">Camera settings</label>
        <select id="clipTestCamera"><option value="">None (default settings)</option></select>
        <label for="clipTestStage">Start at</label>
        <select id="clipTestStage"><option value="motion">Motion → Object → Scenario (video only)</option><option value="object">Object → Scenario</option><option value="scenario">Scenario (with object detection)</option></select>
        <label for="clipTestTime">When was the image or clip recorded? (South Africa time)</label>
        <input id="clipTestTime" type="datetime-local" step="1">
        <label for="clipTestFile">Video (up to 250 MB) or JPG/PNG image (up to 25 MB)</label>
        <input id="clipTestFile" type="file" accept=".mp4,.mov,.avi,.mkv,.m4v,.jpg,.jpeg,.png,video/*,image/jpeg,image/png">
        <label for="clipTestUrl">Or paste a direct HTTPS media URL</label>
        <input id="clipTestUrl" type="url" placeholder="https://…" maxlength="8192" autocomplete="off" spellcheck="false">
        <label><input id="clipTestWithVlm" type="checkbox" aria-describedby="clipTestVlmHelp" disabled> Also analyze with the VLM</label>
        <p id="clipTestVlmHelp" class="status">VLM analysis samples up to 10 evenly spaced frames from an uploaded video up to 25 MiB.</p>
        <div class="actions">
          <button id="clipTestStart" type="button">Run test</button>
          <button id="vlmTestSubmit" class="secondary" type="button" disabled>Run VLM only</button>
        </div>
        <div id="clipTestStatus" class="status" role="status">No test running.</div>
        <div id="clipTestResults"></div>
        <div id="vlmTestStatus" class="status" role="status"></div>
        <div id="vlmTestResult"></div>
      </section>

      <section>
        <div class="section-head">
          <h2>Saved Media</h2>
          <button id="refreshClipsButton" class="secondary">Refresh</button>
        </div>
        <div id="mediaTabs" class="media-tabs"></div>
        <p id="frameReplayNotice" role="status" hidden></p>
        <dialog id="frameReplayDialog">
          <form id="frameReplayForm">
            <h2>Save to replay manifest</h2>
            <p id="frameReplayName"></p>
            <label>Recording time (South Africa)
              <input id="frameReplayTime" type="datetime-local" step="1" required>
            </label>
            <p id="frameReplayStatus" role="status"></p>
            <button type="button" id="frameReplayClose">Close</button>
            <button type="submit" id="frameReplaySave">Save</button>
          </form>
        </dialog>
        <div id="clipList" class="clip-list"></div>
        <nav id="motionClipPagination" class="media-more" aria-label="Motion clips pagination" hidden>
          <button id="previousMotionClips" class="secondary" type="button">Previous</button>
          <span id="motionClipPage" role="status"></span>
          <button id="nextMotionClips" class="secondary" type="button">Next</button>
        </nav>
        <div id="mediaMore" class="media-more" hidden><button id="loadMoreMedia" class="secondary" type="button">Show more</button></div>
      </section>
    </div>
<details id="clip-assessments" class="assessment-panel">
  <summary>VLM assessments</summary>
  <button type="button" id="assessment-refresh">Refresh assessments</button>
  <p id="assessment-status" role="status"></p>
  <div id="assessment-list"></div>
  <button type="button" id="assessment-more" hidden>Show more</button>
</details>
  </main>
  <dialog id="connectionDialog" class="connection-dialog" aria-labelledby="connectionTitle">
    <div class="section-head"><h2 id="connectionTitle">Connection settings</h2><button id="connectionClose" class="secondary" type="button">Close</button></div>
        <label for="username">Username</label>
        <input id="username" autocomplete="username">
        <label for="password">Password</label>
        <input id="password" type="password" autocomplete="current-password">
        <div class="row">
          <div>
            <label for="ipAddress">DVR/NVR IP</label>
            <input id="ipAddress">
          </div>
          <div>
            <label for="port">RTSP Port</label>
            <input id="port">
          </div>
        </div>
        <label for="rtspTemplate">RTSP Path Template</label>
        <input id="rtspTemplate">
        <div class="actions">
          <button id="scanButton">Connect</button>
          <button id="manualButton" class="secondary">Add Manual Channel</button>
        </div>
        <label for="manualChannel">Manual Channel</label>
        <input id="manualChannel" placeholder="101">
    <div id="connectionMessage" class="status" role="status"></div>
  </dialog>
  <dialog id="levelDialog" class="interval-dialog" aria-labelledby="levelTitle">
    <h2 id="levelTitle">Motion sensitivity</h2>
    <p class="status">Higher levels pick up smaller movements, including distant pedestrians. They can also cause more recordings. Default is 5.</p>
    <label for="levelValue">Sensitivity (1–10)</label>
    <select id="levelValue"><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option><option>6</option><option>7</option><option>8</option><option>9</option><option>10</option></select>
    <div id="levelStatus" class="status" role="status"></div>
    <div class="actions"><button id="levelCancel" class="secondary">Cancel</button><button id="levelSave">Save</button></div>
  </dialog>
  <dialog id="motionIntervalDialog" class="interval-dialog" aria-labelledby="motionIntervalTitle">
    <h2 id="motionIntervalTitle">Motion clip interval</h2>
    <p class="status">Time between motion clip starts. Motion and object detection continue throughout. Enter 0 to record continuously while motion persists.</p>
    <label><input id="motionOff" type="checkbox"> Turn off motion-only clips</label>
    <label for="motionIntervalInput">Seconds (0, or 20–3600)</label>
    <input id="motionIntervalInput" type="number" min="0" max="3600" step="1">
    <div id="motionIntervalStatus" class="status" role="status"></div>
    <div class="actions"><button id="motionIntervalCancel" type="button" class="secondary">Cancel</button><button id="motionIntervalSave" type="button">Save</button></div>
  </dialog>
  <dialog id="zoneDialog" class="zone-dialog" aria-labelledby="zoneTitle">
    <h2 id="zoneTitle">Draw excluded areas</h2>
    <p id="zoneHelp" class="zone-help">Drag on the image to add rectangles. All motion inside a shaded area is ignored, including people and vehicles.</p>
    <div class="zone-stage"><img id="zoneImage" alt="Live camera view"><canvas id="zoneCanvas" width="1000" height="1000" aria-label="Draw a detection or exclusion area on the live camera image"></canvas></div>
    <div id="zoneStatus" class="status" role="status"></div>
    <div class="actions"><button id="zoneUndo" type="button" class="secondary">Undo</button><button id="zoneRemove" type="button" class="secondary">Remove selected</button><button id="zoneClear" type="button" class="secondary">Clear all</button><button id="zoneCancel" type="button" class="secondary">Cancel</button><button id="zoneSave" type="button">Save areas</button></div>
  </dialog>

  <section class="logs-section">
    <div class="logs-head">
      <h2>App Logs</h2>
      <div class="logs-actions">
        <label><input id="autoScrollLogs" type="checkbox" checked> Auto-scroll</label>
        <button id="refreshLogsButton" class="secondary">Refresh</button>
      </div>
    </div>
    <pre id="appLogs" class="log-pane">Loading logs...</pre>
  </section>

  <script>
    const STORAGE_KEY = "securityCameraWebState";

    const state = {
      streams: [],
      sensitivities: {},
      algorithms: {},
      encryption: {},
      mainStreams: {},
      previews: new Map(),
      mediaItems: [],
      mediaPage: 0,
      mediaHasMore: false,
      motionClipPage: 0,
      archiveUnavailable: false,
      mediaFolders: [
        { key: "clips", label: "Motion clips", type: "video" }
      ],
      activeMediaFolder: "clips",
      defaults: null
    };

    const $ = (id) => document.getElementById(id);

    function setStatus(message) {
      $("connectionStatus").textContent = message;
    }

    function readSavedState() {
      try {
        return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
      } catch (_error) {
        return {};
      }
    }

    function saveState() {
      const saved = {
        settings: settings(),
        streams: state.streams,
        sensitivities: state.sensitivities,
        algorithms: state.algorithms,
        encryption: state.encryption,
        mainStreams: state.mainStreams
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(saved));
    }

    function applySettings(savedSettings) {
      if (!savedSettings) return;
      $("username").value = savedSettings.username || "";
      $("password").value = savedSettings.password || "";
      $("ipAddress").value = savedSettings.ip_address || "";
      $("port").value = savedSettings.port || "554";
      $("rtspTemplate").value = savedSettings.rtsp_path_template || "/Streaming/Channels/{channel}";
    }

    function settings() {
      return {
        username: $("username").value.trim(),
        password: $("password").value,
        ip_address: $("ipAddress").value.trim(),
        port: $("port").value.trim(),
        rtsp_path_template: $("rtspTemplate").value.trim()
      };
    }

    function renderStreams() {
      const list = $("streamList");
      if (!state.streams.length) {
        list.innerHTML = "";
        return;
      }

      list.innerHTML = state.streams.map((stream, index) => `
        <div class="stream-item">
          <div class="stream-top">
            <div>
              <div class="stream-title">${escapeHtml(compactStreamLabel(stream.label))}</div>
              <div class="stream-meta">${escapeHtml(stream.stream_id)}</div>
            </div>
            <div class="stream-controls">
              <input id="sensitivity-${index}" data-sensitivity-id="${escapeAttribute(stream.stream_id)}" type="number" min="1" max="10" value="${state.sensitivities[stream.stream_id] || 5}" title="Sensitivity">
              <select id="algorithm-${index}" data-algorithm-id="${escapeAttribute(stream.stream_id)}" title="Motion detection method">
                <option value="difference" ${(state.algorithms[stream.stream_id] || "difference") === "difference" ? "selected" : ""}>Frame difference (test)</option>
                <option value="background" ${state.algorithms[stream.stream_id] === "background" ? "selected" : ""}>Original background</option>
              </select>
              <label class="encryption-option"><input id="encrypted-${index}" type="checkbox" data-encryption-id="${escapeAttribute(stream.stream_id)}" ${state.encryption[stream.stream_id] ? 'checked' : ''}> Hikvision encrypted (H.264)</label>
              <input id="verification-${index}" type="password" autocomplete="off" placeholder="Verification code" aria-label="Hikvision verification code" ${state.encryption[stream.stream_id] ? '' : 'hidden'}>
              ${/^[1-9]\d*01$/.test(stream.channel) ? '<span class="stream-meta">Already using the main stream</span>' : `<label class="encryption-option" data-main-option ${state.encryption[stream.stream_id] ? '' : 'hidden'}>
                <input id="main-${index}" type="checkbox" data-main-id="${escapeAttribute(stream.stream_id)}" ${state.mainStreams[stream.stream_id] ? 'checked' : ''}>
                Use main stream for object detection and images (substreams ending in 02)
              </label>`}
              <button data-start-index="${index}">Start</button>
            </div>
          </div>
        </div>
      `).join("");
    }

    function addPreview(sourceId, label, previewEnabled = true, excludedAreas = [], recording = false, status = "", objectRecording = false, objectStatus = "disabled", sensitivity = null, objectProcessing = false, detectedObjects = [], motionRecordInterval = 120, instantHumanAreas = [], motionCooldownRemaining = 0, useMainStream = null, directMainStream = false) {
      const motionCooldownUntil = performance.now() + motionCooldownRemaining * 1000;
      const existing = state.previews.get(sourceId);
      if (existing) {
        existing.label = label;
        existing.previewEnabled = previewEnabled;
        existing.excludedAreas = excludedAreas;
        existing.recording = recording;
        existing.status = status;
        existing.objectRecording = objectRecording;
        existing.objectStatus = objectStatus;
        existing.sensitivity = sensitivity;
        existing.instantHumanAreas = instantHumanAreas;
        existing.objectProcessing = objectProcessing;
        existing.detectedObjects = detectedObjects;
        existing.motionRecordInterval = motionRecordInterval;
        existing.motionCooldownUntil = motionCooldownUntil;
        existing.useMainStream = useMainStream;
        existing.directMainStream = directMainStream;
      } else {
        state.previews.set(sourceId, { sourceId, label, previewEnabled, excludedAreas, recording, status, objectRecording, objectStatus, sensitivity, objectProcessing, detectedObjects, motionRecordInterval, instantHumanAreas, motionCooldownUntil, useMainStream, directMainStream });
      }
      renderPreviews();
    }

    function removePreview(sourceId) {
      state.previews.delete(sourceId);
      renderPreviews();
    }

    function updateMotionCooldowns() {
      const now = performance.now();
      for (const badge of document.querySelectorAll("[data-motion-cooldown-id]")) {
        const preview = state.previews.get(decodeURIComponent(badge.dataset.motionCooldownId));
        const seconds = Math.max(0, Math.ceil(((preview?.motionCooldownUntil ?? now) - now) / 1000));
        badge.hidden = seconds === 0;
        if (seconds) {
          const minutes = Math.floor(seconds / 60);
          badge.textContent = `Motion cooldown ${minutes}:${String(seconds % 60).padStart(2, "0")}`;
        }
      }
    }

    const ratioSaving = new Set();
    function ratioControl(preview) {
      const id = encodeURIComponent(preview.sourceId);
      const geometry = preview.geometry;
      if (!geometry?.display) return "";
      const options = [["auto", "Auto"], ["native", "Original"], ["16:9", "16:9"],
                       ["4:3", "4:3"], ["16:10", "16:10"], ["5:4", "5:4"]];
      const resolution = geometry.display.join(" × ");
      const status = ratioSaving.has(preview.sourceId) ? "Saving…" : preview.aspectPending
        ? (preview.recording || preview.objectRecording ? "Saved · applies after recording" : "Applying…")
        : resolution;
      return `<div class="ratio-control">
        <label for="ratio-${id}">Aspect ratio</label>
        <select id="ratio-${id}" data-aspect-id="${id}" title="Auto uses stream metadata. Original keeps the decoded pixels." ${ratioSaving.has(preview.sourceId) ? "disabled" : ""}>
          ${options.map(([value, label]) => `<option value="${value}" ${value === preview.aspectRatio ? "selected" : ""}>${label}</option>`).join("")}
        </select>
        <span role="status" title="Decoded size ${escapeAttribute(geometry.decoded.join(" × "))}">${escapeHtml(status)}</span>
      </div>`;
    }

    $("previewGrid").addEventListener("change", async event => {
      const select = event.target.closest("[data-aspect-id]");
      if (!select) return;
      const sourceId = decodeURIComponent(select.dataset.aspectId);
      const choice = select.value;
      ratioSaving.add(sourceId);
      select.blur();
      select.disabled = true;
      try {
        const result = await jsonFetch("/api/stream/aspect-ratio", {source_id: sourceId, aspect_ratio: choice});
        const preview = state.previews.get(sourceId);
        if (preview) {
          preview.aspectRatio = result.aspect_ratio;
          preview.aspectPending = preview.geometry?.applied !== result.aspect_ratio;
        }
      } catch (error) {
        window.alert(error.message);
      } finally {
        ratioSaving.delete(sourceId);
        renderPreviews();
        await pollWorkers();
      }
    });

    function renderPreviews() {
      // The worker poll must not tear down a dropdown while it is open.
      if (document.activeElement?.matches("[data-aspect-id]")) return;
      const grid = $("previewGrid");
      if (!state.previews.size) {
        grid.innerHTML = `<div class="status">No active previews.</div>`;
        return;
      }

      grid.innerHTML = Array.from(state.previews.values()).map((preview) => `
        <div class="preview-item">
          <div class="preview-head">
            <div class="preview-title">${escapeHtml(preview.label)}</div>
            <div class="preview-actions">
              <button class="secondary" data-preview-id="${encodeURIComponent(preview.sourceId)}" data-preview-enabled="${preview.previewEnabled ? "0" : "1"}">
                ${preview.previewEnabled ? "Hide Preview" : "Show Preview"}
              </button>
              ${preview.previewEnabled ? `<button class="secondary" data-zone-id="${encodeURIComponent(preview.sourceId)}">Excluded areas</button>` : ""}
              ${preview.previewEnabled ? `<button class="secondary" data-instant-zone-id="${encodeURIComponent(preview.sourceId)}">Person priority areas (${preview.instantHumanAreas.length})</button>` : ""}
              <button class="secondary" data-motion-level="${encodeURIComponent(preview.sourceId)}">Motion sensitivity: ${preview.sensitivity ?? 5}/10</button>
              <button class="secondary" data-motion-interval-id="${encodeURIComponent(preview.sourceId)}">Motion clips: ${preview.motionRecordInterval === "off" ? "off" : preview.motionRecordInterval ? `${escapeHtml(String(preview.motionRecordInterval))}s` : 'unlimited'}</button>
              ${preview.useMainStream == null ? "" : `<button class="secondary" data-main-toggle="${encodeURIComponent(preview.sourceId)}" aria-pressed="${preview.useMainStream}" title="Prefer the main stream for object detection and saved images. Motion stays on the substream.">Main stream for detection: ${preview.useMainStream ? 'On' : 'Off'}</button>`}
              <button class="danger" data-stop-id="${encodeURIComponent(preview.sourceId)}">Stop</button>
            </div>
          </div>
          ${ratioControl(preview)}
          <div class="preview-statuses">
            <span class="preview-badge recording-indicator ${preview.recording ? "active" : ""}" role="status">${preview.recording ? "Motion: recording" : (preview.status && preview.status.toLowerCase().includes("paused") ? escapeHtml(preview.status) : "Motion: idle")}</span>
            ${preview.directMainStream ? '<span class="preview-badge">Main stream (direct)</span>' : ''}
            <span class="preview-badge" data-motion-cooldown-id="${encodeURIComponent(preview.sourceId)}" hidden></span>
            <span class="preview-badge recording-indicator ${preview.objectRecording ? "active" : ""}" role="status">${preview.objectRecording ? "Object: recording" : (preview.objectStatus === "ready" ? "Object: idle" : `Object detection: ${escapeHtml(preview.objectStatus)}`)}</span>
            <span class="preview-badge detection-indicator ${preview.detectedObjects.length ? "active" : ""}" role="status">${preview.detectedObjects.length ? `Detected: ${escapeHtml(preview.detectedObjects.join(", "))}` : (preview.objectProcessing ? "Objects: checking" : "Objects: none recent")}</span>
          </div>
          ${preview.previewEnabled
            ? `<img src="/preview/${encodeURIComponent(preview.sourceId)}" alt="">`
            : `<div class="preview-placeholder">Preview disabled<br>Detection is still running.</div>`}
        </div>
      `).join("");
      updateMotionCooldowns();
    }

    function renderMediaTabs() {
      $("mediaTabs").innerHTML = state.mediaFolders.map((folder) => `
        <button class="media-tab ${folder.key === state.activeMediaFolder ? "active" : ""}" data-media-folder="${escapeAttribute(folder.key)}">
          ${escapeHtml(folder.label)}
        </button>
      `).join("");
    }

    function motionGateSummary(comparisons) {
      const checks = Array.isArray(comparisons) ? comparisons : [];
      if (!checks.length) return '';
      const errors = checks.filter(c => c.error).length;
      const detected = checks.map(c => c.moving_gate
        ? c.moving_gate.filter(d => d.qualified)
        : (c.full_frame_detections || [])).filter(items => items.length);
      const labels = [...new Set(detected.flat().map(d => d.label))];
      const result = detected.length ? `${detected.length} with detections (${labels.join(', ')})` : 'no detections';
      return `${checks.length} recent ${checks.length === 1 ? 'check' : 'checks'} · ${result}${errors ? ` · ${errors} ${errors === 1 ? 'error' : 'errors'}` : ''}`;
    }

    const MOTION_CLIPS_PER_PAGE = 10;

    function renderMedia() {
      const list = $("clipList");
      renderMediaTabs();
      const motion = state.activeMediaFolder === "clips";
      const start = state.motionClipPage * MOTION_CLIPS_PER_PAGE;
      const items = motion ? state.mediaItems.slice(start, start + MOTION_CLIPS_PER_PAGE) : state.mediaItems;
      $("mediaMore").hidden = motion || !state.mediaHasMore;
      $("motionClipPagination").hidden = !motion || (state.mediaItems.length <= MOTION_CLIPS_PER_PAGE && !state.mediaHasMore);
      $("previousMotionClips").disabled = start === 0;
      $("nextMotionClips").disabled = start + MOTION_CLIPS_PER_PAGE >= state.mediaItems.length && !state.mediaHasMore;
      $("motionClipPage").textContent = `Page ${state.motionClipPage + 1}`;

      list.innerHTML = items.map((item) => `
        <div class="clip-item">
          <div class="clip-title">${escapeHtml(item.name)}${item.detection_title ? ` — ${escapeHtml(item.detection_title)}` : ''}</div>
          <div class="clip-meta">${escapeHtml(formatDateTime(item.modified))} · ${escapeHtml(formatBytes(item.size))}${state.activeMediaFolder === "clips" ? (item.archive_id ? " · Cloud archive" : " · On Pi") : ""}</div>
          ${item.delivery_status ? `<div class="clip-meta">WhatsApp queue: ${escapeHtml(item.delivery_status)}${item.delivery_status === 'accepted' ? ' (provider accepted; delivery not confirmed)' : ''}</div>` : ''}
          ${(item.alert_reasons || []).length ? `<div class="clip-meta">Alert eligible: ${escapeHtml(item.alert_reasons.join('; '))}</div>` : ''}
          ${(item.alert_decisions || []).length ? `<div class="clip-meta">Detection checks: ${escapeHtml(item.alert_decisions.join('; '))}</div>` : ''}
          ${(item.motion_associations || []).length ? `<div class="clip-meta">Motion association (test only): ${escapeHtml([...new Set(item.motion_associations.map(a => `${a.label}: ${a.status}`))].join('; '))}</div>` : ''}
          ${(item.crop_comparisons || []).length ? `<div class="clip-meta">Object checks: ${escapeHtml(motionGateSummary(item.crop_comparisons))}</div>` : ''}
          ${mediaPreviewHtml(item)}
          ${item.archive_id ? `<div class="clip-meta">Cloud archive</div>` : ''}
          <div class="clip-actions">
            ${item.url.startsWith('/media/analyzed_frames/') ? `<button data-replay-frame="${escapeAttribute(item.name)}">Save to replay manifest</button>` : ''}
            ${item.input_url ? `<a href="${escapeAttribute(item.input_url)}" target="_blank" rel="noreferrer" title="Actual model input rendered as an 8-bit PNG">YOLO input</a>` : ''}
            ${item.frame_result?.detector_view?.mode === 'motion_zoom' ? `<a href="/api/detector/view/${encodeURIComponent(item.name)}" target="_blank" rel="noreferrer" title="Model input before contrast enhancement">Zoom layout</a>` : ''}
            <a href="${escapeAttribute(item.url)}" download>Download</a>
            <a href="${escapeAttribute(displayUrl(item))}" target="_blank" rel="noreferrer">Open</a>
          </div>
          ${(item.evidence || []).length ? `<details class="evidence-details"><summary>Detection images (${item.evidence.length})</summary><div class="clip-actions">${item.evidence.map((frame, index) => `<a href="${escapeAttribute(frame.url)}" target="_blank" rel="noreferrer">Detection image ${index + 1}</a>`).join('')}</div></details>` : ''}
        </div>
      `).join("") || '<div class="status">No saved media found.</div>';
      list.scrollTop = 0;
      if (state.archiveUnavailable) {
        list.insertAdjacentHTML("afterbegin", '<div class="status">Cloud archive is temporarily unavailable; showing local media.</div>');
      }
    }

    function displayUrl(item) {
      return item.frame_result?.display_size && item.url.startsWith("/media/analyzed_frames/")
        ? "/api/detector/display/" + encodeURIComponent(item.name) : item.url;
    }

    function mediaPreviewHtml(item) {
      if (item.type === "image") {
        const isAnalyzed = item.url.startsWith("/media/analyzed_frames/");
        const result = item.frame_result;
        const counts = new Map();
        for (const detection of result?.detections || []) {
          counts.set(detection.label, (counts.get(detection.label) || 0) + 1);
        }
        const labels = [...counts].map(([label, count]) => count > 1 ? `${label} ×${count}` : label);
        const summary = !result ? "Result unavailable" : result.failed ? "Inference failed"
          : labels.join(", ") || "No objects detected";
        return `<a class="frame-thumbnail" href="${escapeAttribute(displayUrl(item))}" target="_blank" rel="noreferrer"><img src="${escapeAttribute(displayUrl(item))}" loading="lazy" alt="">
          ${isAnalyzed ? `<span class="frame-result">${escapeHtml(summary)}</span>` : ""}</a>`;
      }
      return `<a class="video-placeholder" href="${escapeAttribute(item.url)}" target="_blank" rel="noreferrer">Open Video</a>`;
    }

    function compactStreamLabel(label) {
      return String(label || "").replace(/\s+\([^)]*\{[^)]*\}\)\s*$/, "");
    }

    function formatBytes(size) {
      const value = Number(size || 0);
      if (value < 1024) return `${value} B`;
      if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
      if (value < 1024 * 1024 * 1024) return `${(value / 1024 / 1024).toFixed(1)} MB`;
      return `${(value / 1024 / 1024 / 1024).toFixed(1)} GB`;
    }

    function formatDateTime(value) {
      const date = new Date(value);
      if (Number.isNaN(date.getTime())) return value || "";
      return date.toLocaleString();
    }

    function escapeHtml(value) {
      return String(value).replace(/[&<>"']/g, (char) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
      }[char]));
    }

    function escapeAttribute(value) {
      return escapeHtml(value);
    }

    async function jsonFetch(url, payload, signal) {
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || response.statusText);
      return data;
    }

    async function loadDefaults() {
      const response = await fetch("/api/defaults");
      const defaults = await response.json();
      const saved = readSavedState();
      state.defaults = defaults;
      applySettings(defaults.settings);
      applySettings(saved.settings);
      if (Array.isArray(saved.streams)) state.streams = saved.streams;
      state.sensitivities = saved.sensitivities || {};
      state.algorithms = saved.algorithms || {};
      state.encryption = saved.encryption || {};
      state.mainStreams = saved.mainStreams || {};
      renderStreams();
      renderPreviews();
      await pollWorkers();
    }

    let activeScan;
    async function scanStreams() {
      const controller = new AbortController();
      activeScan = controller;
      const timer = setTimeout(() => controller.abort(), 30000);
      $("scanButton").disabled = true;
      $("scanStatus").textContent = "Checking DVR video channels…";
      $("connectionMessage").textContent = "Checking video channels (up to 30 seconds)…";
      setStatus("Scanning");
      try {
        const requested = settings();
        const data = await jsonFetch("/api/scan", { settings: requested }, controller.signal);
        if (activeScan !== controller) return;
        if (JSON.stringify(requested) !== JSON.stringify(settings())) throw new Error("Settings changed. Connect again.");
        if (!data.streams.length) throw new Error("No video channels found. Check your DVR settings.");
        state.streams = data.streams;
        $("scanStatus").textContent = data.messages.join("\n") || `Found ${data.streams.length} stream(s).`;
        renderStreams();
        saveState();
        $("connectionMessage").textContent = data.messages.join(" ");
        $("connectionDialog").close();
        setStatus("Ready");
      } catch (error) {
        if (activeScan !== controller) return;
        const message = controller.signal.aborted ? "Connection timed out. Check the DVR address and port." : error.message;
        $("connectionMessage").textContent = message;
        $("scanStatus").textContent = message;
        setStatus("Error");
      } finally {
        clearTimeout(timer);
        if (activeScan === controller) {
          activeScan = null;
          $("scanButton").disabled = false;
        }
      }
    }

    $("connectionDialog").addEventListener("close", () => {
      if (!activeScan) return;
      activeScan.abort();
      activeScan = null;
      $("scanButton").disabled = false;
      setStatus("Ready");
    });

    function addManualChannel() {
      const channel = $("manualChannel").value.trim();
      if (!channel) {
        $("scanStatus").textContent = "Enter a manual channel first.";
        $("connectionMessage").textContent = "Enter a manual channel first.";
        return;
      }
      const label = `Manual Channel (${channel})`;
      state.streams.push({
        label,
        stream_id: `manual:${channel}`,
        rtsp_url: null,
        rtsp_path_template: $("rtspTemplate").value.trim(),
        channel,
        source: "manual"
      });
      $("manualChannel").value = "";
      $("scanStatus").textContent = "Manual channel added. Start it from the stream list.";
      $("connectionDialog").close();
      renderStreams();
      saveState();
    }

    async function startStream(index) {
      const stream = state.streams[index];
      const sensitivity = Number($(`sensitivity-${index}`).value || 5);
      const encrypted = $(`encrypted-${index}`).checked;
      const verificationCode = $(`verification-${index}`).value;
      if (encrypted && !verificationCode) { $("scanStatus").textContent = "Enter the Hikvision verification code for this camera."; setStatus("Error"); return; }
      state.encryption[stream.stream_id] = encrypted;
      state.sensitivities[stream.stream_id] = sensitivity;
      saveState();
      try {
        state.algorithms[stream.stream_id] = $(`algorithm-${index}`).value;
        saveState();
        const data = await jsonFetch("/api/stream/start", {
          settings: settings(),
          stream,
          sensitivity,
          motion_algorithm: state.algorithms[stream.stream_id],
          hikvision_encrypted: encrypted,
          use_main_stream: encrypted && Boolean($(`main-${index}`)?.checked),
          hikvision_verification_code: encrypted ? verificationCode : null
        });
        $(`verification-${index}`).value = "";
        addPreview(data.worker.source_id, data.worker.label);
        setStatus("Running");
      } catch (error) {
        $("scanStatus").textContent = error.message;
        setStatus("Error");
      }
    }

    let zoneCamera = null;
    let zoneAreas = [];
    let zoneStart = null;
    let zoneCurrent = null;
    let zoneMode = 'exclusions';
    let zoneSelected = -1;
    let zoneAction = null;
    let zoneHistory = [];
    let savedPriorityAreas = "";

    function zoneSnapshot() { return zoneAreas.map((area) => [...area]); }
    function zoneRemember() { zoneHistory.push(zoneSnapshot()); if (zoneHistory.length > 30) zoneHistory.shift(); }
    const zoneClamp = (value, low, high) => Math.max(low, Math.min(high, value));
    function zonePolygon(area) {
      if (area.length !== 4) return [...area];
      const [x,y,w,h] = area, right = Math.min(1, x+w), bottom = Math.min(1, y+h);
      return [x,y,right,y,right,bottom,x,bottom];
    }
    function zoneVertices(area) {
      const points = [];
      for (let i=0; i<area.length; i+=2) points.push([area[i], area[i+1]]);
      return points;
    }
    function zoneContains(area, [x,y]) {
      const points = zoneVertices(area);
      let inside = false;
      points.forEach(([ax,ay], i) => {
        const [bx,by] = points[(i+1) % points.length];
        if ((ay>y) !== (by>y) && x < ax+(y-ay)*(bx-ax)/(by-ay)) inside = !inside;
      });
      return inside;
    }
    function zoneHandles(area) {
      if (zoneMode === 'instant') {
        const points = zoneVertices(area);
        const corners = points.map(([x,y], i) => [i,x,y,'vertex']);
        const midpoints = points.map(([x,y], i) => {
          const [nextX,nextY] = points[(i+1) % points.length];
          return [i+1,(x+nextX)/2,(y+nextY)/2,'insert'];
        });
        return points.length < 12 ? corners.concat(midpoints) : corners;
      }
      const [x,y,w,h] = area;
      return [['nw',x,y],['n',x+w/2,y],['ne',x+w,y],['e',x+w,y+h/2],
              ['se',x+w,y+h],['s',x+w/2,y+h],['sw',x,y+h],['w',x,y+h/2]];
    }
    function zoneHit(point) {
      const canvas = $('zoneCanvas'), rect = canvas.getBoundingClientRect();
      if (zoneSelected >= 0 && zoneAreas[zoneSelected]) {
        for (const [name,x,y,type = 'resize'] of zoneHandles(zoneAreas[zoneSelected])) {
          if (Math.abs(point[0]-x)*rect.width <= 10 && Math.abs(point[1]-y)*rect.height <= 10)
            return {type, index:zoneSelected, handle:name};
        }
      }
      for (let i=zoneAreas.length-1; i>=0; i--) {
        if (zoneMode === 'instant') {
          if (zoneContains(zoneAreas[i], point)) return {type:'move', index:i};
          continue;
        }
        const [x,y,w,h] = zoneAreas[i];
        if (point[0]>=x && point[0]<=x+w && point[1]>=y && point[1]<=y+h) return {type:'move', index:i};
      }
      return {type:'draw'};
    }

    function applyZoneAction(point) {
      if (!zoneAction || zoneAction.type === 'draw') return;
      const a = zoneAction;
      if (zoneMode === 'instant') {
        const polygon = [...a.original];
        if (a.type === 'move') {
          const points = zoneVertices(polygon);
          const xs = points.map(([x]) => x), ys = points.map(([,y]) => y);
          const dx = zoneClamp(point[0]-a.start[0], -Math.min(...xs), 1-Math.max(...xs));
          const dy = zoneClamp(point[1]-a.start[1], -Math.min(...ys), 1-Math.max(...ys));
          zoneAreas[a.index] = points.flatMap(([x,y]) => [zoneClamp(x+dx,0,1), zoneClamp(y+dy,0,1)]);
        } else {
          polygon.splice(2*a.handle, a.type === 'insert' ? 0 : 2, ...point);
          zoneAreas[a.index] = polygon;
        }
        return;
      }
      const [x,y,w,h] = a.original;
      if (a.type === 'move') {
        const nx = zoneClamp(x + point[0] - a.start[0], 0, 1-w);
        const ny = zoneClamp(y + point[1] - a.start[1], 0, 1-h);
        zoneAreas[a.index] = [nx, ny, Math.min(w,1-nx), Math.min(h,1-ny)];
      } else {
        let left=x, top=y, right=x+w, bottom=y+h;
        if (a.handle.includes('w')) left=zoneClamp(point[0], 0, right-.005);
        if (a.handle.includes('e')) right=zoneClamp(point[0], left+.005, 1);
        if (a.handle.includes('n')) top=zoneClamp(point[1], 0, bottom-.005);
        if (a.handle.includes('s')) bottom=zoneClamp(point[1], top+.005, 1);
        zoneAreas[a.index] = [left, top, Math.min(right-left,1-left), Math.min(bottom-top,1-top)];
      }
    }

    function zonePoint(event) {
      const bounds = $("zoneCanvas").getBoundingClientRect();
      return [Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)),
              Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height))];
    }

    function drawZones() {
      const canvas = $("zoneCanvas"), ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const draw = (area, draft = false) => {
        ctx.fillStyle = draft ? "rgba(255, 190, 30, .35)" : "rgba(225, 48, 48, .35)";
        ctx.strokeStyle = draft ? "#ffbd1a" : "#ff4747";
        ctx.lineWidth = 4;
        if (zoneMode === 'instant') {
          ctx.beginPath();
          zoneVertices(zonePolygon(area)).forEach(([x,y], i) => {
            if (i === 0) ctx.moveTo(x*canvas.width, y*canvas.height);
            else ctx.lineTo(x*canvas.width, y*canvas.height);
          });
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
          return;
        }
        const [x,y,w,h] = area;
        ctx.fillRect(x*canvas.width, y*canvas.height, w*canvas.width, h*canvas.height);
        ctx.strokeRect(x*canvas.width, y*canvas.height, w*canvas.width, h*canvas.height);
      };
      zoneAreas.forEach((area) => draw(area));
      if (zoneSelected >= 0 && zoneAreas[zoneSelected]) {
        ctx.fillStyle = '#fff'; ctx.strokeStyle = '#b42318'; ctx.lineWidth = 3;
        for (const [,x,y,type] of zoneHandles(zoneAreas[zoneSelected])) {
          const px=x*canvas.width, py=y*canvas.height;
          if (type === 'insert') {
            ctx.beginPath(); ctx.arc(px, py, 6, 0, 2*Math.PI); ctx.fill(); ctx.stroke();
          } else {
            ctx.fillRect(px-8,py-8,16,16); ctx.strokeRect(px-8,py-8,16,16);
          }
        }
      }
      if (zoneStart && zoneCurrent) draw(zoneRectangle(zoneStart, zoneCurrent), true);
      if (zoneMode === 'instant' && !zoneAction && JSON.stringify(zoneAreas) === savedPriorityAreas) {
        $("zoneStatus").textContent = zoneAreas.length === 1 ? '1 person priority area saved.' : `${zoneAreas.length} person priority areas saved.`;
        $("zoneCancel").textContent = 'Close';
        return;
      }
      $("zoneCancel").textContent = 'Cancel';
      $("zoneStatus").textContent = `${zoneAreas.length} area(s) selected. Save to apply.`;
    }

    function zoneRectangle(a, b) {
      const x = Math.min(a[0],b[0]), y = Math.min(a[1],b[1]);
      return [x, y, Math.min(1-x, Math.abs(a[0]-b[0])), Math.min(1-y, Math.abs(a[1]-b[1]))];
    }

    function openZoneEditor(sourceId, mode = 'exclusions') {
      const preview = state.previews.get(sourceId);
      if (!preview || !preview.previewEnabled) return;
      zoneCamera = sourceId;
      zoneMode = mode;
      zoneAreas = mode === 'instant' ? (preview.instantHumanAreas || []).map(zonePolygon) : (preview.excludedAreas || []).map((area) => [...area]);
      zoneSelected = zoneAreas.length - 1;
      savedPriorityAreas = mode === 'instant' ? JSON.stringify(zoneAreas) : "";
      zoneAction = null; zoneHistory = [];
      zoneStart = zoneCurrent = null;
      $("zoneTitle").textContent = `${mode === 'instant' ? 'Person priority areas' : 'Excluded areas'} — ${preview.label}`;
      $("zoneHelp").textContent = mode === 'instant' ? 'Drag to draw up to four areas. Drag inside to move it, a square handle to reposition a corner, or a round handle to add a corner. From 23:00 to 05:00 South Africa time, the whole view is a person priority area.' : 'Draw on an empty part of the image to add an area. Drag inside an area to move it, or drag a white handle to resize. Motion inside shaded areas is ignored.';
      $("zoneImage").src = `/preview/${encodeURIComponent(sourceId)}`;
      $("zoneDialog").showModal();
      drawZones();
    }

    function closeZoneEditor() {
      $("zoneDialog").close();
      $("zoneImage").removeAttribute("src");
      zoneCamera = null;
      zoneAction = null;
    }

    $("zoneCanvas").addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || !$("zoneImage").naturalWidth) return;
      event.preventDefault();
      const point = zonePoint(event), hit = zoneHit(point);
      zoneRemember();
      zoneAction = {...hit, start:point, original:hit.index === undefined ? null : [...zoneAreas[hit.index]]};
      if (hit.type === 'draw') { zoneStart = zoneCurrent = point; zoneSelected = -1; }
      else { zoneSelected = hit.index; zoneStart = zoneCurrent = null; }
      event.currentTarget.setPointerCapture(event.pointerId);
      drawZones();
    });
    $("zoneCanvas").addEventListener("pointermove", (event) => {
      if (!zoneAction) return;
      if (zoneAction.type === 'draw') zoneCurrent = zonePoint(event);
      else applyZoneAction(zonePoint(event));
      drawZones();
    });
    $("zoneCanvas").addEventListener("pointerup", (event) => {
      if (!zoneAction) return;
      if (zoneAction.type === 'draw') {
        const area = zoneRectangle(zoneStart, zonePoint(event));
        if (area[2] >= .005 && area[3] >= .005) {
          if (zoneAreas.length < (zoneMode === 'instant' ? 4 : 20)) zoneAreas.push(zoneMode === 'instant' ? zonePolygon(area) : area);
          else $("zoneStatus").textContent = 'Remove an area before adding another.';
          zoneSelected = zoneAreas.length - 1;
        } else zoneHistory.pop();
      } else {
        applyZoneAction(zonePoint(event));
      }
      zoneStart = zoneCurrent = null; zoneAction = null;
      drawZones();
    });
    $("zoneCanvas").addEventListener("pointercancel", () => { if (zoneAction && zoneHistory.length) zoneAreas = zoneHistory.pop(); zoneStart = zoneCurrent = zoneAction = null; zoneSelected = -1; drawZones(); });
    $("zoneUndo").addEventListener("click", () => { if (zoneHistory.length) { zoneAreas = zoneHistory.pop(); zoneSelected = zoneAreas.length - 1; drawZones(); } });
    $("zoneRemove").addEventListener("click", () => { if (zoneSelected >= 0) { zoneRemember(); zoneAreas.splice(zoneSelected,1); zoneSelected = zoneAreas.length - 1; drawZones(); } });
    $("zoneClear").addEventListener("click", () => { if (zoneAreas.length) { zoneRemember(); zoneAreas = []; zoneSelected = -1; drawZones(); } });
    $("zoneCancel").addEventListener("click", closeZoneEditor);
    $("zoneDialog").addEventListener("cancel", (event) => { event.preventDefault(); closeZoneEditor(); });
    $("zoneSave").addEventListener("click", async () => {
      if (!zoneCamera) return;
      const camera = zoneCamera, mode = zoneMode, areas = zoneSnapshot();
      $("zoneSave").disabled = true;
      try {
        const data = mode === 'instant'
          ? await jsonFetch("/api/stream/instant-human-area", {source_id:camera, instant_human_areas:areas})
          : await jsonFetch("/api/stream/exclusions", {source_id:camera, excluded_areas:areas});
        const preview = state.previews.get(camera);
        if (preview) { if (mode === 'instant') preview.instantHumanAreas = data.instant_human_areas; else preview.excludedAreas = data.excluded_areas; }
        if (mode === 'instant') {
          renderPreviews();
          if (zoneCamera === camera && zoneMode === mode) {
            const saved = data.instant_human_areas.map(zonePolygon);
            savedPriorityAreas = JSON.stringify(saved);
            if (!zoneAction && JSON.stringify(zoneAreas) === JSON.stringify(areas)) {
              zoneAreas = saved;
              zoneHistory = [];
            }
            drawZones();
          }
        } else if (zoneCamera === camera && zoneMode === mode) closeZoneEditor();
      } catch (error) {
        $("zoneStatus").textContent = error.message;
      } finally {
        $("zoneSave").disabled = false;
      }
    });

    $('levelCancel').onclick = () => $('levelDialog').close();
    $('levelSave').onclick = async () => {
      const dialog = $('levelDialog');
      const id = dialog.dataset.camera;
      $('levelSave').disabled = true;
      try {
        const data = await jsonFetch('/api/stream/sensitivity', {source_id:id, sensitivity:Number($('levelValue').value)});
        state.sensitivities[id] = data.sensitivity;
        for (const input of document.querySelectorAll('[data-sensitivity-id]')) {
          if (input.dataset.sensitivityId === id) input.value = data.sensitivity;
        }
        dialog.close();
        saveState();
        await pollWorkers();
      } catch (error) { $('levelStatus').textContent = error.message; }
      finally { $('levelSave').disabled = false; }
    };

    let intervalCamera = null;
    function openMotionInterval(sourceId) {
      const preview = state.previews.get(sourceId);
      if (!preview) return;
      intervalCamera = sourceId;
      $('motionIntervalTitle').textContent = `Motion clip interval — ${preview.label}`;
      $('motionOff').checked = preview.motionRecordInterval === 'off';
      $('motionIntervalInput').disabled = $('motionOff').checked;
      $('motionIntervalInput').value = $('motionOff').checked ? 120 : preview.motionRecordInterval ?? 120;
      $('motionIntervalStatus').textContent = '';
      $('motionIntervalDialog').showModal();
    }
    $('motionOff').addEventListener('change', () => {
      $('motionIntervalInput').disabled = $('motionOff').checked;
    });
    $('motionIntervalCancel').addEventListener('click', () => $('motionIntervalDialog').close());
    $('motionIntervalSave').addEventListener('click', async () => {
      const rawValue = $('motionIntervalInput').value.trim();
      const value = $('motionOff').checked ? 'off' : Number(rawValue);
      if (value !== 'off' && (!rawValue || !Number.isInteger(value) || (value !== 0 && (value < 20 || value > 3600)))) {
        $('motionIntervalStatus').textContent = 'Enter 0, or a whole number from 20 to 3600.';
        return;
      }
      $('motionIntervalSave').disabled = true;
      try {
        const data = await jsonFetch('/api/stream/recording-interval', {source_id:intervalCamera, interval_seconds:value});
        const preview = state.previews.get(intervalCamera);
        if (preview) preview.motionRecordInterval = data.interval_seconds;
        $('motionIntervalDialog').close();
        renderPreviews();
        await pollWorkers();
      } catch (error) { $('motionIntervalStatus').textContent = error.message; }
      finally { $('motionIntervalSave').disabled = false; }
    });

    async function toggleMainStream(button) {
      const sourceId = decodeURIComponent(button.dataset.mainToggle);
      const enabled = button.getAttribute('aria-pressed') !== 'true';
      button.disabled = true;
      try {
        const data = await jsonFetch('/api/stream/main-stream', {source_id: sourceId, use_main_stream: enabled});
        const preview = state.previews.get(sourceId);
        if (preview) preview.useMainStream = data.use_main_stream;
        state.mainStreams[sourceId] = data.use_main_stream;
        for (const input of document.querySelectorAll('[data-main-id]')) {
          if (input.dataset.mainId === sourceId) input.checked = data.use_main_stream;
        }
        renderPreviews();
        saveState();
      } catch (error) {
        button.disabled = false;
        window.alert(error.message);
      }
    }

    async function stopSource(sourceId) {
      await jsonFetch("/api/stream/stop", { source_id: sourceId });
      removePreview(sourceId);
      setStatus("Stopping");
    }

    async function setPreviewEnabled(sourceId, enabled) {
      const preview = state.previews.get(sourceId);
      if (preview) {
        preview.previewEnabled = enabled;
        renderPreviews();
      }

      try {
        const data = await jsonFetch("/api/preview/set", { source_id: sourceId, enabled });
        const updatedPreview = state.previews.get(sourceId);
        if (updatedPreview) {
          updatedPreview.previewEnabled = data.preview_enabled;
          renderPreviews();
        }
      } catch (error) {
        $("scanStatus").textContent = error.message;
        setStatus("Error");
      }
    }

    function renderDetectorQueue(queue, workers) {
      const status = $("sharedDetectorStatus");
      const meter = $("sharedDetectorFill");
      const counts = $("sharedDetectorCounts");
      const frames = $("sharedDetectorFrames");
      meter.hidden = !queue;
      if (!queue) {
        status.textContent = "Detector status unavailable.";
        counts.textContent = "";
        frames.replaceChildren();
        return;
      }
      const labels = new Map(workers.map(worker => [worker.source_id, worker.label]));
      const name = camera => labels.get(camera) || camera || "Clip test";
      status.textContent = queue.processing_camera
        ? `Analyzing ${name(queue.processing_camera)} · ${queue.processing_seconds.toFixed(1)}s`
        : (queue.status === "ready" ? "Detector idle" : `Detector: ${queue.status}`);
      meter.max = queue.capacity;
      meter.value = queue.waiting.length;
      counts.textContent = `Waiting in queue · ${queue.waiting.length} / ${queue.capacity}   |   Queue drops since startup · ${queue.dropped}`;
      const entries = [];
      if (queue.processing_frame_id && queue.processing_input_ready) {
        entries.push([queue.processing_frame_id, name(queue.processing_camera), "Analyzing · YOLO input"]);
      }
      for (const frame of queue.waiting) {
        entries.push([frame.frame_id, name(frame.camera), `Queued · camera frame · ${frame.seconds.toFixed(1)}s`, true]);
      }
      const last = queue.last_processed;
      if (last) {
        const result = last.failed ? "Analysis failed" : (last.labels.join(", ") || "No objects detected");
        entries.push([last.input_ready ? last.frame_id : null, name(last.camera), `Last processed${last.input_ready ? " · YOLO input" : ""} · ${result}`]);
      }
      if (!entries.length) {
        frames.textContent = queue.processing_camera ? "Preparing detector input…" : "Waiting for the first detector input.";
        return;
      }
      const previous = new Map(Array.from(frames.children, el => [el.dataset.frameId, el]));
      const rows = entries.map(([id, camera, detail, queued]) => {
        // A queued original and its eventual tensor share a frame ID, but never an image.
        const kind = queued ? "frame" : "input";
        const key = `${kind}/${id}`;
        const row = previous.get(key) || document.createElement("li");
        if (!row.dataset.frameId) {
          if (id) {
            row.dataset.frameId = key;
            const image = document.createElement("img");
            image.alt = queued ? `Queued original for ${camera}` : `YOLO input for ${camera}`;
            image.loading = "lazy";
            image.onerror = () => image.replaceWith(queued ? "Frame left the queue" : "Detector input unavailable");
            image.src = `/api/detector/${kind}/${encodeURIComponent(id)}`;
            row.append(image);
          }
          row.append(document.createElement("div"));
        }
        row.lastElementChild.textContent = `${camera} · ${detail}${id ? "" : " · Detector input unavailable"}`;
        return row;
      });
      if (frames.children.length !== rows.length || rows.some((row, i) => frames.children[i] !== row)) {
        frames.replaceChildren(...rows);
      }
    }

    let detectorVisible = false;
    let detectorWorkers = [];
    let detectorBusy = false;
    async function pollDetectorInput() {
      if (!detectorVisible || document.hidden || detectorBusy) return;
      detectorBusy = true;
      try {
        const response = await fetch("/api/detector/queue", {cache: "no-store"});
        if (!response.ok) throw new Error("Detector unavailable");
        const queue = await response.json();
        if (detectorVisible) renderDetectorQueue(queue, detectorWorkers);
      } catch {
        if (detectorVisible) renderDetectorQueue(null, []);
      } finally {
        detectorBusy = false;
      }
    }

    async function pollWorkers() {
      try {
        const response = await fetch("/api/workers");
        const data = await response.json();
        detectorWorkers = data.workers;
        if (!("IntersectionObserver" in window)) renderDetectorQueue(data.detector_queue, data.workers);
        const activeIds = new Set(data.workers.map((worker) => worker.source_id));
        const cameraSelect = $("clipTestCamera");
        const selectedCamera = cameraSelect.value;
        const cameraOptions = data.workers.map(worker => [worker.source_id, worker.label]);
        if (JSON.stringify(cameraOptions) !== cameraSelect.dataset.options) {
          cameraSelect.replaceChildren(new Option("None (default settings)", ""));
          for (const [id, label] of cameraOptions) cameraSelect.add(new Option(label, id));
          cameraSelect.value = activeIds.has(selectedCamera) ? selectedCamera : "";
          cameraSelect.dataset.options = JSON.stringify(cameraOptions);
        }
        for (const worker of data.workers) {
          addPreview(worker.source_id, worker.label, worker.preview_enabled, worker.excluded_areas || [], worker.recording, worker.status, worker.object_recording, worker.object_detection_status, worker.sensitivity, worker.object_processing, worker.detected_objects || [], worker.motion_record_interval_seconds, worker.instant_human_areas || [], worker.motion_cooldown_remaining_seconds, worker.use_main_stream, worker.direct_main_stream);
          const preview = state.previews.get(worker.source_id);
          preview.geometry = worker.geometry;
          preview.aspectPending = worker.aspect_pending;
          if (!ratioSaving.has(worker.source_id)) preview.aspectRatio = worker.aspect_ratio;
        }
        for (const sourceId of Array.from(state.previews.keys())) {
          if (!activeIds.has(sourceId)) state.previews.delete(sourceId);
        }
        if (state.previews.size) {
          setStatus(`${state.previews.size} running`);
        } else if ($("connectionStatus").textContent !== "Scanning") {
          setStatus("Ready");
        }
        renderPreviews();
      } catch (_error) {
        setStatus("Disconnected");
      }
    }

    function renderClipTest(job) {
      if (!job) return;
      const progress = job.duration ? `${Math.round(job.position)} / ${Math.round(job.duration)} seconds` : `${Math.round(job.position)} seconds`;
      $('clipTestStatus').textContent = `Test ${job.status} · started at ${job.stage || 'motion'} · ${job.camera || 'Default test settings'} · ${progress} · ${job.motion_checks} motion checks · ${job.object_checks} object checks${job.error ? ` · ${job.error}` : ''}`;
      $('clipTestStart').disabled = ['uploading', 'running'].includes(job.status);
      const detailsWereOpen = Boolean($('clipTestResults').querySelector('.clip-test-checks')?.open);
      const files = (job.files || []).map(file => `<a href="${escapeAttribute(file.url)}" target="_blank" rel="noreferrer">${escapeHtml(file.kind)}: ${escapeHtml(file.name)}</a>`).join('');
      const checks = job.events || [];
      const labels = [...new Set(checks.flatMap(event => event.objects || []))];
      const matches = checks.flatMap(event => event.scenarios || []);
      const summary = job.object_checks ? `Objects: ${labels.length ? labels.join(', ') : 'none identified'} · Scenario matches: ${matches.length}` : 'No object checks yet';
      const events = checks.map(event => `<div class="clip-meta">${event.captured_at ? escapeHtml(formatDateTime(event.captured_at)) : 'Time unavailable'}: ${escapeHtml((event.objects || []).join(', ') || 'no objects')}${(event.scenarios || []).length ? ` · Rule: ${escapeHtml(event.scenarios.map(x => x.reason).join('; '))}` : ''}${(event.decisions || []).length ? ` · ${escapeHtml([...new Set(event.decisions)].join('; '))}` : ''}</div>`).join('');
      $('clipTestResults').innerHTML = `<div class="clip-meta">${escapeHtml(summary)}</div>${files ? `<div class="clip-actions">${files}</div>` : ''}${events ? `<details class="evidence-details clip-test-checks" ${detailsWereOpen ? 'open' : ''}><summary>Object check details (${checks.length})</summary>${events}</details>` : ''}`;
    }
    async function pollClipTest() {
      try {
        const response = await fetch('/api/clip-test');
        if (response.ok) renderClipTest((await response.json()).job);
      } catch (_error) { /* Keep the last status visible. */ }
    }
    let vlmTestRunning = false;
    function canRunVlmTest(file) {
      return Boolean(file && file.size > 0 && file.size <= 25 * 1024 * 1024 && !/\.(jpe?g|png)$/i.test(file.name));
    }
    function updateClipTestStage() {
      const url = $('clipTestUrl').value.trim();
      const filename = url ? url.split(/[?#]/, 1)[0] : $('clipTestFile').files[0]?.name || '';
      const isImage = /\.(jpe?g|png)$/i.test(filename);
      const motion = $('clipTestStage').querySelector('option[value="motion"]');
      motion.disabled = isImage;
      if (isImage && $('clipTestStage').value === 'motion') $('clipTestStage').value = 'object';
      const canRunVlm = canRunVlmTest($('clipTestFile').files[0]);
      $('clipTestWithVlm').disabled = !canRunVlm;
      if (!canRunVlm) $('clipTestWithVlm').checked = false;
      $('vlmTestSubmit').disabled = !canRunVlm || vlmTestRunning;
    }
    $('clipTestFile').addEventListener('change', () => {
      if ($('clipTestFile').files.length) $('clipTestUrl').value = '';
      updateClipTestStage();
    });
    $('clipTestUrl').addEventListener('input', () => {
      if ($('clipTestUrl').value.trim()) $('clipTestFile').value = '';
      updateClipTestStage();
    });
    $('clipTestStart').addEventListener('click', async () => {
      const file = $('clipTestFile').files[0], recorded = $('clipTestTime').value;
      const url = $('clipTestUrl').value.trim();
      if ((!file && !url) || !recorded) { $('clipTestStatus').textContent = 'Enter a recording time and choose a file or URL.'; return; }
      const isImage = Boolean(file && /\.(jpe?g|png)$/i.test(file.name));
      if (file && file.size > (isImage ? 25 : 250) * 1024 * 1024) { $('clipTestStatus').textContent = isImage ? 'The image must be 25 MB or smaller.' : 'The video must be 250 MB or smaller.'; return; }
      if ($('clipTestWithVlm').checked) {
        if (vlmTestRunning) {
          $('vlmTestStatus').textContent = 'A VLM analysis is already running.';
          return;
        }
        runVlmClipTest(file, recorded);
      } else if (!vlmTestRunning) {
        $('vlmTestResult').replaceChildren();
        $('vlmTestStatus').textContent = '';
      }
      $('clipTestStart').disabled = true;
      $('clipTestStatus').textContent = url ? 'Downloading linked media…' : 'Uploading clip…';
      try {
        const query = new URLSearchParams({recorded_at:recorded, stage:$('clipTestStage').value});
        if (url) query.set('source', 'url');
        else query.set('filename', file.name);
        if ($('clipTestCamera').value) query.set('camera', $('clipTestCamera').value);
        const response = await fetch(`/api/clip-test?${query}`, {method:'POST', headers:{'Content-Type':url ? 'text/plain' : 'application/octet-stream'}, body:url || file});
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Clip upload failed.');
        renderClipTest(data.job);
      } catch (error) { $('clipTestStatus').textContent = error.message; $('clipTestStart').disabled = false; }
    });

    $('vlmTestSubmit').addEventListener('click', () => {
      runVlmClipTest($('clipTestFile').files[0], $('clipTestTime').value);
    });

    async function runVlmClipTest(file, recorded) {
      if (vlmTestRunning || !canRunVlmTest(file)) return;
      const status = $('vlmTestStatus'), result = $('vlmTestResult');
      result.replaceChildren();
      const query = new URLSearchParams();
      if (recorded) query.set('recorded_at', recorded);
      vlmTestRunning = true;
      updateClipTestStage();
      status.textContent = 'Uploading the clip and waiting for the VLM…';
      try {
        const response = await fetch(`/api/gemma-clip-test?${query}`, {
          method: 'POST', headers: {'Content-Type': 'application/octet-stream'}, body: file,
        });
        const verdict = await response.json();
        if (!response.ok) throw new Error(verdict.error || 'The VLM could not analyze this clip.');
        const text = (tag, value) => {
          const node = document.createElement(tag);
          node.textContent = value;
          return node;
        };
        result.append(
          text('h3', verdict.suspicious ? 'VLM verdict: Suspicious' : 'VLM verdict: Not suspicious'),
          text('p', verdict.scenario), text('p', verdict.reasoning), text('p', `Model: ${verdict.model}`),
        );
        const prompt = document.createElement('details');
        prompt.append(text('summary', 'Prompt sent to the VLM'), text('p', verdict.prompt));
        result.append(prompt);
        const gallery = document.createElement('div');
        gallery.className = 'assessment-frames';
        for (const frame of verdict.frames) {
          const figure = document.createElement('figure');
          const image = document.createElement('img');
          const label = `Sample at ${frame.seconds.toFixed(2)} s`;
          image.src = `data:image/jpeg;base64,${frame.jpeg}`;
          image.alt = label;
          figure.append(image, text('figcaption', label));
          gallery.append(figure);
        }
        result.append(gallery);
        status.textContent = 'VLM assessment complete.';
      } catch (error) {
        status.textContent = error.message;
      } finally {
        vlmTestRunning = false;
        updateClipTestStage();
      }
    }

    async function pollHealth() {
      try {
        const response = await fetch('/api/health');
        if (!response.ok) throw new Error('unavailable');
        const health = await response.json();
        const warnings = [];
        if (health.selected_not_running) warnings.push(`${health.selected_not_running} selected camera(s) stopped`);
        for (const camera of health.cameras || []) {
          if (camera.frame_age_seconds > 30) warnings.push(`${camera.label}: no recent frames`);
          if (['error', 'disabled', 'stalled', 'degraded'].includes(camera.object_detection_status)) warnings.push(`${camera.label}: object detection ${camera.object_detection_status}`);
          if ((camera.status || '').toLowerCase().includes('paused')) warnings.push(`${camera.label}: ${camera.status}`);
        }
        if (health.disk_free_bytes < 2147483648) warnings.push('Low disk space');
        if (health.alerts && health.alerts.unknown) warnings.push(`${health.alerts.unknown} WhatsApp alert(s) have an unknown outcome`);
        if (!health.archive_enabled) warnings.push('Cloud archive is disabled');
        if (health.archive && health.archive.failed) warnings.push(`${health.archive.failed} archive upload(s) need retry`);
        $('healthStatus').textContent = warnings.length ? warnings.join(' · ') : 'System health: no warnings';
      } catch (_error) { $('healthStatus').textContent = 'System health unavailable'; }
    }

    async function loadLogs() {
      const pane = $("appLogs");
      const shouldStickToBottom = $("autoScrollLogs").checked ||
        pane.scrollTop + pane.clientHeight >= pane.scrollHeight - 24;
      try {
        const response = await fetch("/api/logs");
        const data = await response.json();
        pane.textContent = data.text || "No log entries yet.";
        if (shouldStickToBottom) pane.scrollTop = pane.scrollHeight;
      } catch (_error) {
        pane.textContent = "Could not load logs.";
      }
    }

    let mediaRequest = 0;

    async function loadMedia(folderKey = state.activeMediaFolder, page = 0, motionPage = 0) {
      const request = ++mediaRequest;
      $("refreshClipsButton").disabled = true;
      $('loadMoreMedia').disabled = true;
      $("previousMotionClips").disabled = true;
      $("nextMotionClips").disabled = true;
      try {
        const response = await fetch(`/api/media?folder=${encodeURIComponent(folderKey)}&page=${page}`);
        const data = await response.json();
        if (request !== mediaRequest) return;
        if (!response.ok) throw new Error(data.error || response.statusText);
        if (page > 0 && data.archive_unavailable) throw new Error("Cloud archive unavailable");
        state.activeMediaFolder = folderKey;
        state.mediaFolders = data.folders || state.mediaFolders;
        state.mediaPage = page;
        const incoming = data.items || [];
        if (page === 0) state.mediaItems = incoming;
        else {
          const seen = new Set(state.mediaItems.map(item => item.archive_id || item.url));
          state.mediaItems.push(...incoming.filter(item => !seen.has(item.archive_id || item.url)));
        }
        state.mediaHasMore = Boolean(data.has_more);
        state.archiveUnavailable = Boolean(data.archive_unavailable);
        if (motionPage * MOTION_CLIPS_PER_PAGE < state.mediaItems.length || page === 0) {
          state.motionClipPage = motionPage;
        }
        renderMedia();
      } catch (_error) {
        if (request !== mediaRequest) return;
        renderMedia();
        $("clipList").insertAdjacentHTML("afterbegin", '<div class="status" role="status">Could not load saved media. Please try again.</div>');
      } finally {
        if (request === mediaRequest) {
          $("refreshClipsButton").disabled = false;
          $('loadMoreMedia').disabled = false;
        }
      }
    }

    let selectedReplayFrame = null;
    const frameReplayDialog = $("frameReplayDialog");
    const frameReplaySave = $("frameReplaySave");
    const frameReplayClose = $("frameReplayClose");
    const frameReplayNotice = $("frameReplayNotice");
    frameReplayClose.addEventListener("click", () => frameReplayDialog.close());
    frameReplayDialog.addEventListener("cancel", (event) => {
      if (frameReplaySave.disabled) event.preventDefault();
    });
    $("frameReplayForm").addEventListener("submit", async (event) => {
      event.preventDefault();
      if (frameReplaySave.disabled) return;
      frameReplaySave.disabled = frameReplayClose.disabled = true;
      $("frameReplayStatus").textContent = "Saving to the shared replay suite…";
      try {
        const result = await jsonFetch("/api/analyzed-frame/replay", {
          filename: selectedReplayFrame, recorded_at: $("frameReplayTime").value,
        }, AbortSignal.timeout(25000));
        frameReplayNotice.hidden = false;
        frameReplayNotice.textContent = result.status === "already_saved"
          ? "This frame is already in the shared replay suite."
          : "Saved to the shared replay suite.";
        frameReplayDialog.close();
      } catch (error) {
        $("frameReplayStatus").textContent = error.name === "TimeoutError"
          ? "The save timed out. Try saving this frame again."
          : error.message;
      } finally {
        frameReplaySave.disabled = frameReplayClose.disabled = false;
      }
    });
    $("clipList").addEventListener("click", async (event) => {
      const frame = event.target.closest("[data-replay-frame]");
      if (frame) {
        selectedReplayFrame = frame.dataset.replayFrame;
        frameReplayNotice.hidden = true;
        frameReplayNotice.textContent = "";
        $("frameReplayForm").reset();
        $("frameReplayName").textContent = selectedReplayFrame;
        $("frameReplayStatus").textContent = "";
        $("frameReplaySave").disabled = false;
        const epoch = Number(selectedReplayFrame.split("_")[1]) / 1e6;
        if (Number.isFinite(epoch)) {
          $("frameReplayTime").value = new Date(epoch + 2 * 3600000).toISOString().slice(0, 19);
        }
        $("frameReplayDialog").showModal();
        return;
      }
    });
    $('loadMoreMedia').addEventListener('click', () => { if (state.mediaHasMore) loadMedia(state.activeMediaFolder, state.mediaPage + 1); });
    $("previousMotionClips").addEventListener("click", () => {
      state.motionClipPage -= 1;
      renderMedia();
    });
    $("nextMotionClips").addEventListener("click", () => {
      const nextPage = state.motionClipPage + 1;
      if (nextPage * MOTION_CLIPS_PER_PAGE < state.mediaItems.length) {
        state.motionClipPage = nextPage;
        renderMedia();
      } else if (state.mediaHasMore) {
        loadMedia("clips", state.mediaPage + 1, nextPage);
      }
    });
    $("connectionOpen").addEventListener("click", () => { $("connectionMessage").textContent = ""; $("connectionDialog").showModal(); });
    $("connectionClose").addEventListener("click", () => $("connectionDialog").close());
    $("scanButton").addEventListener("click", scanStreams);
    $("manualButton").addEventListener("click", addManualChannel);
    $("refreshLogsButton").addEventListener("click", loadLogs);
    $("refreshClipsButton").addEventListener("click", () => loadMedia());
    document.addEventListener("input", (event) => {
      if (event.target.matches("input")) {
        const streamId = event.target.dataset.sensitivityId;
        if (streamId) state.sensitivities[streamId] = Number(event.target.value || 5);
        saveState();
      }
    });
    document.addEventListener("change", (event) => {
      if (event.target.dataset.algorithmId) state.algorithms[event.target.dataset.algorithmId] = event.target.value;
      if (event.target.dataset.mainId) state.mainStreams[event.target.dataset.mainId] = event.target.checked;
      if (event.target.dataset.encryptionId) {
        state.encryption[event.target.dataset.encryptionId] = event.target.checked;
        const row = event.target.closest('.stream-item');
        const code = row.querySelector('input[type=password]');
        code.hidden = !event.target.checked;
        const mainOption = row.querySelector('[data-main-option]');
        if (mainOption) mainOption.hidden = !event.target.checked;
        if (!event.target.checked) code.value = '';
      }
      if (event.target.matches("input, select")) saveState();
    });
    document.addEventListener("click", (event) => {
      const startIndex = event.target.dataset.startIndex;
      const stopId = event.target.dataset.stopId;
      const previewId = event.target.dataset.previewId;
      const previewEnabled = event.target.dataset.previewEnabled;
      const mediaFolder = event.target.dataset.mediaFolder;
      const zoneId = event.target.dataset.zoneId;
      const instantZoneId = event.target.dataset.instantZoneId;
      if (event.target.dataset.motionLevel !== undefined) {
        const dialog = $('levelDialog');
        const id = decodeURIComponent(event.target.dataset.motionLevel);
        const preview = state.previews.get(id);
        if (!preview || $('levelSave').disabled) return;
        dialog.dataset.camera = id;
        $('levelTitle').textContent = 'Motion sensitivity — ' + preview.label;
        $('levelValue').value = preview.sensitivity;
        $('levelStatus').textContent = '';
        dialog.showModal();
      }
      const intervalId = event.target.dataset.motionIntervalId;
      if (event.target.dataset.mainToggle !== undefined) toggleMainStream(event.target);
      if (startIndex !== undefined) startStream(Number(startIndex));
      if (stopId !== undefined) stopSource(decodeURIComponent(stopId));
      if (previewId !== undefined) setPreviewEnabled(decodeURIComponent(previewId), previewEnabled === "1");
      if (mediaFolder !== undefined) loadMedia(mediaFolder);
      if (zoneId !== undefined) openZoneEditor(decodeURIComponent(zoneId));
      if (instantZoneId !== undefined) openZoneEditor(decodeURIComponent(instantZoneId), 'instant');
      if (intervalId !== undefined) openMotionInterval(decodeURIComponent(intervalId));
    });

    loadDefaults();
    loadLogs();
    loadMedia();
    pollHealth();
    updateClipTestStage();
    pollClipTest();
    setInterval(pollClipTest, 3000);
    setInterval(pollHealth, 10000);
    setInterval(pollWorkers, 3000);
    setInterval(updateMotionCooldowns, 1000);
    if ("IntersectionObserver" in window) new IntersectionObserver(([entry]) => {
      detectorVisible = entry.isIntersecting;
      if (detectorVisible) pollDetectorInput();
    }).observe($("sharedDetectorFrames").parentElement);
    setInterval(pollDetectorInput, 400);
    setInterval(loadLogs, 3000);
  </script>
</body>
</html>
"""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Serve the security camera browser console.")
    parser.add_argument("--host", default="0.0.0.0", help="Host/IP to bind. Default: 0.0.0.0")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind. Default: 8080")
    return parser.parse_args(argv)


def stop_all_workers():
    for worker in list(APP_STATE.workers.values()):
        worker.stop_event.set()
        with worker.condition:
            worker.condition.notify_all()


def main(argv=None):
    global ARCHIVE_MANAGER
    configure_logging()
    load_dotenv()
    args = parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), SecurityCameraWebHandler)

    def stop(_signum, _frame):
        logging.info("Stop requested.")
        stop_all_workers()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    import object_alerts
    if ARCHIVE_ENABLED:
        from archive_manager import ArchiveManager
        new_only = ARCHIVE_MODE == 'new_only'
        queue = 'archive-new.db' if new_only else 'archive.db'
        ARCHIVE_MANAGER = ArchiveManager(Path.home() / '.local/state/securitycamera' / queue,
            {'motion': OUTPUT_DIR, 'object': OBJECT_OUTPUT_DIR,
             'image': OBJECT_OUTPUT_DIR / 'detection_frames'},
            capture_from=os.environ['MEDIA_ARCHIVE_FROM_UTC'] if new_only else None,
            alert_status=object_alerts.get_outbox().status,
            alerts_enabled=os.getenv('WHATSAPP_OBJECT_ALERTS_ENABLED', '').lower() in ('1', 'true', 'yes', 'on'))
        ARCHIVE_MANAGER.recover_interrupted()
        ARCHIVE_MANAGER.start()
    if os.getenv('WHATSAPP_OBJECT_ALERTS_ENABLED', '').lower() in ('1', 'true', 'yes', 'on'):
        object_alerts.start_alert_worker(on_accepted=ARCHIVE_MANAGER.outbox.release if ARCHIVE_MANAGER else None)
    SUPERVISOR_STOP.clear()
    supervisor = threading.Thread(target=supervise_cameras, daemon=True)
    supervisor.start()
    logging.info("Security camera web console listening on http://%s:%s", args.host, args.port)
    try:
        server.serve_forever()
    finally:
        SUPERVISOR_STOP.set()
        supervisor.join(timeout=2)
        workers = list(APP_STATE.workers.values())
        stop_all_workers()
        CLIP_REPLAY.stop()
        for worker in workers:
            worker.thread.join(timeout=30)
        server.server_close()
        if ARCHIVE_MANAGER:
            ARCHIVE_MANAGER.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
