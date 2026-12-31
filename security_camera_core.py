import logging
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from itertools import count
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

from motion_difference import FrameDifferenceMotion
from detector_geometry import capture_sar, load_profiles, preview_pixels, project_regions, StreamGeometry
from motion_preroll import AsyncPreRollWriter, ClipFinalizer, MotionPreRoll, recording_slots
from motion_shadow import MotionShadowComparison
from motion_clip_metadata import start_metadata, update_metadata, finish_metadata
from runtime_warnings import configure_runtime_warnings

configure_runtime_warnings()

matplotlib_cache_dir = Path(tempfile.gettempdir()) / "security_camera_matplotlib"
matplotlib_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache_dir))

import cv2
from app_config import load_dotenv


load_dotenv()


def int_env(name, default, min_value=None, max_value=None):
    value = os.getenv(name, "").strip()
    if not value:
        return default

    try:
        parsed = int(value)
    except ValueError:
        logging.warning("Invalid %s value %r; using %s", name, value, default)
        return default

    if min_value is not None:
        parsed = max(min_value, parsed)
    if max_value is not None:
        parsed = min(max_value, parsed)
    return parsed


def float_env(name, default, min_value=None, max_value=None):
    value = os.getenv(name, "").strip()
    if not value:
        return default

    try:
        parsed = float(value)
    except ValueError:
        logging.warning("Invalid %s value %r; using %s", name, value, default)
        return default

    if min_value is not None:
        parsed = max(min_value, parsed)
    if max_value is not None:
        parsed = min(max_value, parsed)
    return parsed


def bool_env(name, default=False):
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default

    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False

    logging.warning("Invalid %s value %r; using %s", name, value, default)
    return default


MIN_MOTION_AREA = 1000
MAX_MOTION_AREA_RATIO = 0.60
MAX_MOTION_BOX_ASPECT_RATIO = 8.0
CLIP_SECONDS = 20
OUTPUT_DIR = Path.home() / "SecurityCamera" / "clips"
OBJECT_OUTPUT_DIR = Path.home() / "SecurityCamera" / "object_clips"
DEFAULT_RTSP_PORT = "554"
DEFAULT_RTSP_PATH_TEMPLATE = "/Streaming/Channels/{channel}"
STREAM_OPEN_TIMEOUT_MS = int_env("RTSP_OPEN_TIMEOUT_MS", 5000, min_value=500)
STREAM_READ_TIMEOUT_MS = int_env("RTSP_READ_TIMEOUT_MS", 5000, min_value=500)
STREAM_RECONNECT_DELAY_SECONDS = float_env("RTSP_RECONNECT_DELAY_SECONDS", 2, min_value=0.1)
READ_FAILURES_BEFORE_RECONNECT = int_env("RTSP_READ_FAILURES_BEFORE_RECONNECT", 10, min_value=1)
DEFAULT_RECORDING_FPS = int_env("RECORDING_FPS", 20, min_value=1, max_value=60)
DETECTION_INTERVAL_SECONDS = float_env("DETECTION_INTERVAL_SECONDS", 0.5, min_value=0.0)
MOTION_WARMUP_SECONDS = float_env("MOTION_WARMUP_SECONDS", 5.0, min_value=0.0)
MOTION_PREROLL_SECONDS = float_env("MOTION_PREROLL_SECONDS", 3.0, min_value=0.0, max_value=10.0)
MOTION_QUIET_SECONDS = float_env("MOTION_QUIET_SECONDS", 5.0, min_value=0.5)
DEFAULT_MOTION_RECORD_INTERVAL_SECONDS = 120
MOTION_SHADOW_ENABLED = bool_env("MOTION_SHADOW_ENABLED", False)
MOTION_ALGORITHM = os.getenv("MOTION_ALGORITHM", "background").strip().lower()
MOTION_MAX_CLIPS = int_env("MOTION_MAX_CLIPS", 500, min_value=1)
MOTION_MIN_FREE_MB = int_env("MOTION_MIN_FREE_MB", 2048, min_value=100)
RECORDING_READ_RETRY_SLEEP_SECONDS = float_env("RECORDING_READ_RETRY_SLEEP_SECONDS", 0.05, min_value=0.0)
PREVIEW_EVERY_N_FRAMES = 3
JPEG_PREVIEW_QUALITY = 70
_TRIGGER_COUNTER = count(1)


@dataclass(frozen=True)
class MotionSensitivityConfig:
    level: int
    min_motion_area: int


class ManagedVideoWriter:
    def __init__(self, writer, path, size):
        self.writer = writer
        self.path = Path(path)
        self.size = size

    def write(self, frame):
        height, width = frame.shape[:2]
        target_width, target_height = self.size
        if (width, height) != self.size:
            frame = cv2.resize(frame, (target_width, target_height))
        self.writer.write(frame)

    def release(self):
        self.writer.release()


def noop_frame_callback(_frame_bytes):
    return None


def noop_status_callback(_message):
    return None


def noop_analysis_callback(_clip_name, _message, _progress):
    return None


def new_trigger_id():
    return f"ID{next(_TRIGGER_COUNTER):03d}"


def log_trigger_step(trigger_id, step, message, *args):
    if args:
        message = message % args

    if trigger_id:
        logging.info("%s %s %s", trigger_id, step, message)
    else:
        logging.info("%s %s", step, message)


def configure_difference(detector, level):
    detector.pixel_threshold = 20 if level == 1 else 15
    detector.min_area = 1000 // level


def motion_sensitivity_config(level=None):
    level = int(level or 5)
    level = max(1, min(level, 10))
    threshold_multiplier = 5 / level
    return MotionSensitivityConfig(
        level=level,
        min_motion_area=max(1, int(MIN_MOTION_AREA * threshold_multiplier)),
    )


def can_open_rtsp_channel(settings, channel):
    cap = cv2.VideoCapture()

    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, STREAM_OPEN_TIMEOUT_MS)
    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, STREAM_READ_TIMEOUT_MS)

    try:
        if not cap.open(build_rtsp_url(settings, channel=channel), cv2.CAP_FFMPEG):
            return False

        ret, _frame = cap.read()
        return ret
    finally:
        cap.release()


def build_rtsp_url(settings, channel=None):
    username = quote(settings["username"], safe="")
    password = quote(settings["password"], safe="")
    ip_address = settings["ip_address"]
    port = settings["port"]
    camera, stream = channel_parts(channel)
    template = settings["rtsp_path_template"]
    template_values = {
        "username": username,
        "password": password,
        "ip": ip_address,
        "ip_address": ip_address,
        "port": port,
        "channel": channel or "",
        "camera": camera,
        "stream": stream,
    }

    try:
        rendered_template = template.format(**template_values)
    except KeyError as exc:
        raise ValueError(f"Unknown RTSP template field: {exc}") from exc

    if rendered_template.startswith("rtsp://"):
        return rendered_template

    if not rendered_template.startswith("/"):
        rendered_template = f"/{rendered_template}"

    return f"rtsp://{username}:{password}@{ip_address}:{port}{rendered_template}"


def channel_parts(channel):
    channel_text = str(channel or "").strip()
    if channel_text.isdigit() and len(channel_text) >= 3:
        return channel_text[:-2], channel_text[-1]

    return channel_text, channel_text


def open_rtsp_capture(rtsp_url):
    cap = cv2.VideoCapture()

    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, STREAM_OPEN_TIMEOUT_MS)
    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, STREAM_READ_TIMEOUT_MS)

    if cap.open(rtsp_url, cv2.CAP_FFMPEG):
        return cap

    cap.release()
    return None


def open_video_file_capture(video_path, description="video clip"):
    video_path = Path(video_path).expanduser()
    try:
        video_path = video_path.resolve()
    except OSError:
        pass

    if not video_path.is_file():
        raise RuntimeError(f"Could not open {description}: file does not exist: {video_path}")

    file_size = video_path.stat().st_size
    if file_size <= 0:
        raise RuntimeError(f"Could not open {description}: file is empty: {video_path}")

    logging.info("Opening %s with OpenCV: path=%s size=%s bytes", description, video_path, file_size)
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        backend_name = "unknown"
        try:
            backend_name = cap.getBackendName()
        except cv2.error:
            pass
        logging.info("Opened %s with OpenCV backend: %s", description, backend_name)
        return cap, video_path

    cap.release()
    raise RuntimeError(f"Could not open {description} with OpenCV: {video_path}")


def wait_before_reconnect(stop_requested):
    end_time = time.monotonic() + STREAM_RECONNECT_DELAY_SECONDS
    while not stop_requested() and time.monotonic() < end_time:
        time.sleep(0.1)


def normalized_recording_fps(capture_fps):
    if not capture_fps or capture_fps <= 0 or capture_fps > 60:
        return DEFAULT_RECORDING_FPS
    return capture_fps


def create_video_writer(clip_path, fps, size):
    clip_path = Path(clip_path)
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if clip_path.exists():
            clip_path.unlink()
        fallback_path = clip_path.with_suffix(".avi")
        if fallback_path != clip_path and fallback_path.exists():
            fallback_path.unlink()
    except OSError as exc:
        logging.warning("Could not remove existing video file before writing %s: %s", clip_path, exc)

    normalized_size = normalize_writer_size(size)
    if normalized_size != size:
        logging.info("Adjusted video writer size from %s to %s", size, normalized_size)

    candidates = (
        (clip_path, ("mp4v", "avc1", "H264")),
        (clip_path.with_suffix(".avi"), ("MJPG", "XVID")),
    )
    api_preferences = (cv2.CAP_FFMPEG, None)

    for candidate_path, codecs in candidates:
        for codec in codecs:
            for api_preference in api_preferences:
                fourcc = cv2.VideoWriter_fourcc(*codec)
                if api_preference is None:
                    writer = cv2.VideoWriter(str(candidate_path), fourcc, fps, normalized_size)
                    backend_name = "default"
                else:
                    writer = cv2.VideoWriter(str(candidate_path), api_preference, fourcc, fps, normalized_size)
                    backend_name = "ffmpeg"

                if writer.isOpened():
                    if candidate_path != clip_path:
                        logging.warning("MP4 writer unavailable; using fallback video file: %s", candidate_path)
                    logging.info("Using video codec: %s backend=%s path=%s", codec, backend_name, candidate_path)
                    return ManagedVideoWriter(writer, candidate_path, normalized_size)

                writer.release()

    raise RuntimeError(f"Could not create video writer for {clip_path}")


def normalize_writer_size(size):
    width, height = size
    width = max(2, int(width) - (int(width) % 2))
    height = max(2, int(height) - (int(height) % 2))
    return width, height


def write_recording_frames_until(
    writer,
    frame,
    fps,
    clip_end_time,
    next_clip_frame_time,
    now=None,
    jpeg=None,
):
    now = time.monotonic() if now is None else now
    count, next_clip_frame_time = recording_slots(next_clip_frame_time, min(now, clip_end_time), fps)
    for _ in range(count):
        if jpeg is not None:
            writer.write(frame, jpeg=jpeg)
        else:
            writer.write(frame)
    return next_clip_frame_time


def emit_recording_progress(analysis_callback, clip_path, clip_start_time, now, last_recording_progress_second):
    if clip_path is None or not clip_start_time:
        return last_recording_progress_second

    elapsed_seconds = max(0, int(now - clip_start_time))
    if elapsed_seconds == last_recording_progress_second:
        return last_recording_progress_second

    displayed_seconds = elapsed_seconds
    progress = min(99, int((min(CLIP_SECONDS, now - clip_start_time) / CLIP_SECONDS) * 100))
    analysis_callback(
        Path(clip_path).name,
        f"Recording clip: {displayed_seconds}s",
        progress,
    )
    return elapsed_seconds


def finish_motion_writer(writer, *args, **kwargs):
    writer.release()
    finalize_recorded_clip(*args, **kwargs)


def finalize_recorded_clip(clip_path, trigger_id=None, reason=None,
                           status_callback=noop_status_callback, analysis_callback=noop_analysis_callback):
    if clip_path is None:
        return
    path = Path(clip_path)
    log_trigger_step(trigger_id, "MOTION_CLIP_SAVED", "clip=%s%s", path, f" reason={reason}" if reason else "")
    finish_metadata(path)
    status_callback(f"Motion clip saved: {path.name}")
    analysis_callback(path.name, "Motion clip saved locally", 100)


def emit_preview_frame(frame, frame_callback):
    if frame_callback is None:
        return
    should_emit = getattr(frame_callback, "should_emit", None)
    if should_emit is not None and not should_emit():
        return

    if frame.shape[1] > 960:
        frame = cv2.resize(frame, (960, round(frame.shape[0]*960/frame.shape[1])), interpolation=cv2.INTER_AREA)
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_PREVIEW_QUALITY]
    encoded, buffer = cv2.imencode(".jpg", frame, encode_params)
    if encoded:
        frame_callback(buffer.tobytes())


def display_motion(frame, source_shape, detector, config, exclusions, size=None):
    """Bound background model memory and keep area thresholds in decoded pixel units."""
    small = preview_pixels(frame, size or frame.shape[1::-1])
    area_scale = small.shape[0] * small.shape[1] / (source_shape[0] * source_shape[1])
    adjusted = MotionSensitivityConfig(config.level, max(1, round(config.min_motion_area * area_scale)))
    boxes = detect_motion(small, detector, adjusted, exclusions)
    return [tuple(round(n) for n in box) for box in project_regions(boxes, small.shape, frame.shape)]


def detect_motion(frame, motion_detector, sensitivity_config=None, exclusions=None):
    sensitivity_config = sensitivity_config or motion_sensitivity_config()
    frame_height, frame_width = frame.shape[:2]
    frame_area = frame_width * frame_height
    motion_mask = motion_detector.apply(frame)
    motion_mask = cv2.threshold(motion_mask, 244, 255, cv2.THRESH_BINARY)[1]
    motion_mask = cv2.dilate(motion_mask, None, iterations=2)
    for x, y, w, h in exclusions or ():
        x1, y1 = int(x * frame_width), int(y * frame_height)
        x2, y2 = int((x+w) * frame_width + .999999), int((y+h) * frame_height + .999999)
        motion_mask[y1:y2, x1:x2] = 0

    contours, _ = cv2.findContours(
        motion_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    motion_boxes = []
    for contour in contours:
        if cv2.contourArea(contour) < sensitivity_config.min_motion_area:
            continue

        motion_boxes.append(cv2.boundingRect(contour))

    return [
        motion_box
        for motion_box in motion_boxes
        if not is_motion_artifact(motion_box, frame_area)
    ]


def is_motion_artifact(motion_box, frame_area):
    _x, _y, width, height = motion_box
    if width <= 0 or height <= 0:
        return True

    box_area = width * height
    if frame_area > 0 and box_area / frame_area > MAX_MOTION_AREA_RATIO:
        return True

    aspect_ratio = max(width / height, height / width)
    return aspect_ratio > MAX_MOTION_BOX_ASPECT_RATIO


def draw_motion_boxes(frame, motion_boxes):
    for x, y, width, height in motion_boxes:
        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 255), 2)


def draw_detection_status(frame, motion_detected):
    text = f"Motion: {'YES' if motion_detected else 'NO'}"
    cv2.putText(frame, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(frame, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def safe_file_stem(name):
    stem = str(name or "").strip()
    stem = re.sub(r"\s*\([^)]*(?:/|rtsp://)[^)]*\)\s*", " ", stem)
    stem = re.sub(r"\s+-\s+(?:/|rtsp://).*$", "", stem)
    stem = re.sub(r"(?:/|rtsp://).*$", "", stem)
    stem = "".join(
        character if character.isalnum() else "_"
        for character in stem
    ).strip("_")
    stem = re.sub(r"_+", "_", stem)
    return stem or "camera"


def run_detection(
    rtsp_url,
    window_title,
    stop_requested,
    frame_callback=noop_frame_callback,
    motion_sensitivity=None,
    status_callback=noop_status_callback,
    analysis_callback=noop_analysis_callback,
    excluded_areas=None,
    motion_algorithm=None,
    exclusions_provider=None,
    object_detector=None,
    object_status_callback=None,
    object_source_id=None,
    object_result_callback=None,
    heartbeat_callback=None,
    replay=None,
    replay_progress_callback=None,
    replay_check_callback=None,
    motion_record_interval_seconds=DEFAULT_MOTION_RECORD_INTERVAL_SECONDS,
    motion_record_interval_provider=None,
    capture_factory=None,
    instant_human_areas_provider=None,
    object_main_stream_provider=None,
    motion_recording_started=None,
    motion_sensitivity_provider=None,
    aspect_ratio_provider=None,
    geometry_callback=None,
    overlay_callback=None,
):
    sensitivity_config = motion_sensitivity_config(motion_sensitivity)
    exclusions = FrameDifferenceMotion.validate_exclusions(excluded_areas or [])
    algorithm = motion_algorithm or MOTION_ALGORITHM
    if algorithm not in ('background', 'difference'):
        raise ValueError('unknown motion algorithm')
    difference = FrameDifferenceMotion(exclusions=excluded_areas) if algorithm == 'difference' else None
    if difference is not None:
        configure_difference(difference, sensitivity_config.level)
    motion_detector = cv2.createBackgroundSubtractorMOG2(
        history=500,
        varThreshold=50,
        detectShadows=True,
    )

    motion_output_dir = Path(replay['motion_dir']) if replay else OUTPUT_DIR
    object_output_dir = Path(replay['object_dir']) if replay else OBJECT_OUTPUT_DIR
    motion_output_dir.mkdir(parents=True, exist_ok=True)
    profiles = load_profiles() if not replay else {}
    replay_frame_number = 0
    replay_started = None
    replay_fps = None
    replay_duration = None
    replay_last_frame = None
    replay_last_progress = -1

    cap = None
    fps = 20
    writer = None
    motion_finalizer = ClipFinalizer()
    active_clip_path = None
    active_trigger_id = None
    clip_start_time = 0.0
    last_motion_record_start = None
    motion_clip_fixed_duration = False
    clip_detection_start = 0.0
    clip_end_time = 0.0
    next_clip_frame_time = 0.0
    next_detection_time = 0.0
    last_recording_progress_second = -1
    last_overlay_motion_boxes = []
    last_overlay_motion_detected = False
    frame_count = 0
    consecutive_read_failures = 0
    motion_ready_at = float("inf")
    # An inference result may arrive up to eight seconds after capture.
    preroll = MotionPreRoll(seconds=max(MOTION_PREROLL_SECONDS, MOTION_WARMUP_SECONDS + 9),
                            max_bytes=16 * 1024 * 1024) if object_detector is not None else MotionPreRoll(seconds=MOTION_PREROLL_SECONDS)
    # Both clip writers consume native frames. ManagedVideoWriter resizes on
    # its background thread, after the pre-roll and live queues.
    display_size = None
    def clip_writer(path, fps, size):
        return create_video_writer(path, fps, display_size or size)

    object_recorder = None
    pending_alerts = []
    if object_detector is not None:
        from object_detection import ObjectClipRecorder
        object_recorder = ObjectClipRecorder(object_detector, object_source_id or window_title, object_output_dir,
            clip_writer, object_status_callback or (lambda _recording: None), preroll,
            MOTION_MIN_FREE_MB * 1024 * 1024, alert_camera=window_title, send_alerts=not bool(replay),
            lead_seconds=MOTION_PREROLL_SECONDS,
            vehicle_database=None if replay else object_output_dir.parent / "vehicle_memory.sqlite3")
    shadow = MotionShadowComparison(window_title) if MOTION_SHADOW_ENABLED else None
    storage_warning_at = 0.0
    next_recording_space_check = 0.0
    logging.info(
        "Motion sensitivity for %s: level=%s min_motion_area=%s detection_interval_seconds=%s",
        window_title,
        sensitivity_config.level,
        sensitivity_config.min_motion_area,
        DETECTION_INTERVAL_SECONDS,
    )

    try:
        while not stop_requested():
            if cap is None:
                if replay:
                    cap, _ = open_video_file_capture(replay['path'], 'test clip')
                    replay_fps = float(cap.get(cv2.CAP_PROP_FPS))
                    if not 0 < replay_fps <= 240:
                        raise ValueError('Test clip has an invalid frame rate')
                    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    replay_duration = count / replay_fps if count > 0 else None
                    replay_started = time.monotonic()
                else:
                    cap = (capture_factory or open_rtsp_capture)(rtsp_url)
                if cap is None:
                    logging.warning("Could not open RTSP stream %s. Retrying...", window_title)
                    wait_before_reconnect(stop_requested)
                    continue

                active_ratio = aspect_ratio_provider() if aspect_ratio_provider else None
                direct = StreamGeometry(profiles, rtsp_url, object_source_id or window_title, 'direct')
                paired = StreamGeometry(profiles, rtsp_url, object_source_id or window_title, 'paired')
                # A new stream needs a fresh background, including after reconnect.
                motion_detector = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)
                preroll.clear()
                if object_recorder is not None:
                    object_recorder.detector.remove(object_recorder.camera)
                if difference is not None:
                    difference.reset()
                if shadow is not None:
                    shadow.reset()
                motion_ready_at = time.monotonic() + MOTION_WARMUP_SECONDS
                next_detection_time = 0.0
                reported_fps = cap.get(cv2.CAP_PROP_FPS)
                fps = normalized_recording_fps(reported_fps)
                consecutive_read_failures = 0
                logging.info(
                    "Connected RTSP stream %s reported_fps=%s recording_fps=%s open_timeout_ms=%s read_timeout_ms=%s read_failures_before_reconnect=%s",
                    window_title,
                    reported_fps,
                    fps,
                    STREAM_OPEN_TIMEOUT_MS,
                    STREAM_READ_TIMEOUT_MS,
                    READ_FAILURES_BEFORE_RECONNECT,
                )

            if replay:
                target = replay_started + replay_frame_number / replay_fps
                while not stop_requested() and time.monotonic() < target:
                    time.sleep(min(.05, max(0, target-time.monotonic())))
                if stop_requested():
                    break
            ret, frame = cap.read()

            if not ret and replay:
                if replay_last_frame is not None and object_recorder is not None:
                    instant_drain = (dict(instant_areas=instant_human_areas_provider(), submit_instant=False)
                                     if instant_human_areas_provider else {})
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline and object_detector.has_pending(object_recorder.camera):
                        checks = object_recorder.observe(replay_last_frame, time.monotonic(), False, **instant_drain)
                        if checks and replay_check_callback:
                            replay_check_callback(checks)
                        time.sleep(.05)
                    checks = object_recorder.observe(replay_last_frame, time.monotonic(), False, **instant_drain)
                    if checks and replay_check_callback:
                        replay_check_callback(checks)
                    if object_detector.has_pending(object_recorder.camera):
                        raise RuntimeError('Object detection did not finish the last sample')
                break
            if not ret:
                consecutive_read_failures += 1
                if object_recorder is not None and consecutive_read_failures == READ_FAILURES_BEFORE_RECONNECT:
                    object_recorder.stop()
                if writer is not None:
                    now = time.monotonic()
                    # No new image was received. Do not encode the stale frame.
                    next_clip_frame_time = max(next_clip_frame_time, now)
                    last_recording_progress_second = emit_recording_progress(
                        analysis_callback,
                        active_clip_path,
                        clip_start_time,
                        now,
                        last_recording_progress_second,
                    )
                    if now < clip_end_time:
                        if consecutive_read_failures == READ_FAILURES_BEFORE_RECONNECT:
                            logging.warning(
                                "RTSP read failures during active recording for %s; keeping clip open and retrying until the recording window ends.",
                                window_title,
                            )
                        if RECORDING_READ_RETRY_SLEEP_SECONDS:
                            time.sleep(RECORDING_READ_RETRY_SLEEP_SECONDS)
                        continue

                    writer.release()
                    if active_clip_path is not None:
                        finalize_recorded_clip(
                            active_clip_path,
                            trigger_id=active_trigger_id,
                            reason="read_failures_after_recording_window",
                            status_callback=status_callback,
                            analysis_callback=analysis_callback,
                        )
                    writer = None
                    active_clip_path = None
                    active_trigger_id = None
                    clip_start_time = 0.0
                    clip_end_time = 0.0
                    next_clip_frame_time = 0.0
                    last_recording_progress_second = -1
                    cap.release()
                    cap = None
                    wait_before_reconnect(stop_requested)
                    continue

                if consecutive_read_failures < READ_FAILURES_BEFORE_RECONNECT:
                    continue

                logging.warning(
                    "Lost RTSP stream %s after %s consecutive read failures. Reconnecting...",
                    window_title,
                    consecutive_read_failures,
                )
                cap.release()
                cap = None
                wait_before_reconnect(stop_requested)
                continue

            frame_time = datetime.now(timezone.utc).isoformat()
            consecutive_read_failures = 0
            display_size = frame.shape[1::-1]
            if not replay:
                requested = aspect_ratio_provider() if aspect_ratio_provider else None
                # Never mix dimensions in an open recording or its pre-roll.
                if (requested != active_ratio and writer is None
                        and (object_recorder is None or object_recorder.writer is None)):
                    active_ratio = requested
                    preroll.clear()
                    if object_recorder is not None:
                        object_recorder.detector.remove(object_recorder.camera)
                    if difference is not None:
                        difference.reset()
                    if shadow is not None:
                        shadow.reset()
                    motion_detector = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)
                    motion_ready_at = time.monotonic() + MOTION_WARMUP_SECONDS
                    last_overlay_motion_boxes = []
                    last_overlay_motion_detected = False
                    next_detection_time = 0.
                previous_key = direct.last_key
                display_size = direct.resolve(frame, capture_sar(cap), active_ratio)
                if geometry_callback and previous_key != direct.last_key:
                    geometry_callback(active_ratio, direct.view, frame.shape, (*display_size[::-1], frame.shape[2]))
            replay_capture_at = None
            if replay:
                from datetime import timedelta
                position = replay_frame_number / replay_fps
                replay_capture_at = (replay['recorded_at'] + timedelta(seconds=position)).isoformat()
                replay_frame_number += 1
                replay_last_frame = frame
                if replay_progress_callback and int(position) != replay_last_progress:
                    replay_last_progress = int(position)
                    replay_progress_callback(position, replay_duration)

            loop_now = time.monotonic()
            record_interval = (motion_record_interval_provider() if motion_record_interval_provider
                               else motion_record_interval_seconds)
            if heartbeat_callback:
                heartbeat_callback(loop_now)
            jpeg = getattr(cap, 'last_jpeg', None)
            if not isinstance(jpeg, bytes):
                jpeg = None
            preroll.add(loop_now, frame, jpeg=jpeg)
            # Keep the background model and live motion display current during recording.
            detection_due = DETECTION_INTERVAL_SECONDS <= 0 or loop_now >= next_detection_time
            motion_boxes = []
            motion_detected = False

            if detection_due:
                next_detection_time = loop_now + DETECTION_INTERVAL_SECONDS
                if motion_sensitivity_provider is not None:
                    level = motion_sensitivity_provider()
                    if level != sensitivity_config.level:
                        sensitivity_config = motion_sensitivity_config(level)
                        if difference is not None:
                            configure_difference(difference, sensitivity_config.level)
                if exclusions_provider is not None:
                    # The web app validates and atomically publishes each camera's areas.
                    exclusions = exclusions_provider()
                    if difference is not None:
                        difference.exclusions = exclusions
                if display_size == frame.shape[1::-1]:
                    raw_boxes = detect_motion(frame, motion_detector, sensitivity_config, exclusions) if exclusions else detect_motion(frame, motion_detector, sensitivity_config)
                else:
                    raw_boxes = display_motion(frame, frame.shape, motion_detector, sensitivity_config, exclusions, display_size)
                motion_boxes = raw_boxes
                if difference is not None:
                    try:
                        primed = (difference.previous_time is not None and 0 < loop_now - difference.previous_time <= difference.max_gap_seconds)
                        candidate_boxes = difference.observe(frame, loop_now)
                        if primed:
                            motion_boxes = candidate_boxes
                    except Exception:
                        logging.exception('Frame difference failed for %s; falling back to background detection', window_title)
                        difference = None
                motion_detected = bool(motion_boxes) and loop_now >= motion_ready_at
                if replay and replay_check_callback and motion_detected:
                    replay_check_callback([{'motion_regions': [list(box) for box in motion_boxes], 'captured_at': replay_capture_at}])
                if writer is not None and record_interval == "off":
                    clip_end_time = min(clip_end_time, loop_now)
                elif writer is not None and motion_detected and not motion_clip_fixed_duration:
                    clip_end_time = max(clip_end_time, loop_now + MOTION_QUIET_SECONDS)
                if shadow is not None:
                    shadow.observe(frame, loop_now, bool(raw_boxes), eligible=loop_now >= motion_ready_at)

                last_overlay_motion_boxes = list(motion_boxes)
                last_overlay_motion_detected = motion_detected

            preview_due = (frame_callback is not None and (frame_count + 1) % PREVIEW_EVERY_N_FRAMES == 0
                           and getattr(frame_callback, 'should_emit', lambda: True)())
            if preview_due:
                annotated_frame = preview_pixels(frame, display_size)
                if annotated_frame is frame:
                    annotated_frame = frame.copy()
                overlay = project_regions(last_overlay_motion_boxes, frame.shape, annotated_frame.shape)
                draw_motion_boxes(annotated_frame, [tuple(round(v) for v in box) for box in overlay])
                draw_detection_status(annotated_frame, last_overlay_motion_detected)

            # Never delete user footage to make room. Stop creating new clips at the
            # configured cap or reserve, while leaving preview and detection running.
            # Only the motion recording is rate-limited; the motion signal below
            # still reaches the independent object detector on every check.
            recording_blocked = record_interval == "off" or (
                record_interval > 0 and last_motion_record_start is not None
                and loop_now - last_motion_record_start < record_interval)
            if writer is None and motion_detected and not recording_blocked:
                clip_count = sum(1 for path in motion_output_dir.glob("motion_*")
                                 if path.is_file() and path.suffix.lower() in ('.mp4', '.mov', '.avi', '.mkv', '.m4v'))
                enough_space = shutil.disk_usage(motion_output_dir).free >= MOTION_MIN_FREE_MB * 1024 * 1024
                if clip_count >= MOTION_MAX_CLIPS or not enough_space:
                    if loop_now >= storage_warning_at:
                        status_callback("Motion recording paused: clip limit or disk reserve reached")
                        logging.warning("Motion recording paused: count=%s limit=%s enough_space=%s", clip_count, MOTION_MAX_CLIPS, enough_space)
                        storage_warning_at = loop_now + 60
                    recording_blocked = True

            if writer is None and motion_detected and not recording_blocked:
                active_trigger_id = new_trigger_id()
                log_trigger_step(active_trigger_id, "MOTION_DETECTED", "camera=%s motion_boxes=%s",
                                 window_title, len(motion_boxes))
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                safe_window_title = safe_file_stem(window_title)
                clip_path = motion_output_dir / f"motion_{safe_window_title}_{timestamp}.mp4"
                motion_finalizer.wait()
                raw_writer = create_video_writer(clip_path, fps, display_size)
                writer = AsyncPreRollWriter(raw_writer, preroll, loop_now, fps, lead_seconds=MOTION_PREROLL_SECONDS)
                clip_path = writer.path
                active_clip_path = clip_path
                start_metadata(clip_path, replay_capture_at or frame_time, camera=window_title)
                clip_detection_start = loop_now
                clip_start_time = time.monotonic()
                last_motion_record_start = clip_start_time
                if motion_recording_started is not None:
                    motion_recording_started(clip_start_time)
                motion_clip_fixed_duration = record_interval > 0
                clip_end_time = clip_start_time + CLIP_SECONDS
                next_recording_space_check = clip_start_time + 5.0
                next_clip_frame_time = clip_start_time
                last_recording_progress_second = -1
                log_trigger_step(
                    active_trigger_id,
                    "MOTION_CLIP_RECORDING_STARTED",
                    "camera=%s clip=%s minimum_seconds=%s",
                    window_title,
                    clip_path,
                    CLIP_SECONDS,
                )
                status_callback(f"Recording clip: {clip_path.name}")
                last_recording_progress_second = emit_recording_progress(
                    analysis_callback,
                    active_clip_path,
                    clip_start_time,
                    clip_start_time,
                    last_recording_progress_second,
                )

            if object_recorder is not None:
                try:
                    instant_options = (dict(instant_areas=instant_human_areas_provider())
                                       if instant_human_areas_provider else {})
                    if exclusions and not replay:
                        instant_options["excluded_areas"] = exclusions
                    object_main_stream = object_main_stream_provider() if object_main_stream_provider else None
                    if direct.view:
                        instant_options['detector_view'] = direct.view
                    if object_main_stream is not None:
                        if motion_detected:
                            sample, main_available = object_main_stream.sample_for_motion(time.monotonic())
                            if sample is not None:
                                sampled_at, captured_at, main_frame, main_sar = sample
                                paired.resolve(main_frame, main_sar, active_ratio)
                                main_options = dict(instant_options)
                                main_options.pop('detector_view', None)
                                if paired.view:
                                    main_options['detector_view'] = paired.view
                                main_boxes = project_regions(motion_boxes, frame.shape, main_frame.shape)
                                object_recorder.detector.submit(
                                    object_recorder.camera, main_frame, sampled_at, main_boxes,
                                    captured_at=captured_at, **main_options)
                            elif not main_available:
                                # Preserve live detection while the main stream starts or reconnects.
                                object_recorder.detector.submit(
                                    object_recorder.camera, frame, loop_now, motion_boxes, captured_at=frame_time, **instant_options)
                        instant_options["submit_instant"] = False
                    if overlay_callback is not None:
                        instant_options["overlay_callback"] = overlay_callback
                    checks = object_recorder.observe(frame, loop_now, bool(writer is not None or motion_detected), motion_boxes if motion_detected and object_main_stream is None else None, captured_at=replay_capture_at or frame_time, jpeg=jpeg, **instant_options)
                    if replay and checks and replay_check_callback:
                        replay_check_callback(checks)
                    if object_result_callback:
                        for _sampled_at, labels, _evidence, _events, _decisions, _source, _associations, _crop_result in checks:
                            if labels:
                                object_result_callback(labels)
                    pending_alerts = [(t, event) for t, event in pending_alerts if loop_now-t <= 15]
                    for sampled_at, labels, evidence, events, decisions, source, associations, crop_result in checks:
                        if active_clip_path is not None and sampled_at >= clip_detection_start:
                            diagnostic = [{**item, 'source': source, 'seconds_after_trigger': round(sampled_at-clip_detection_start, 1)} for item in associations]
                            comparison = None if crop_result is None else {**crop_result, 'full_frame_labels': labels, 'seconds_after_trigger': round(sampled_at-clip_detection_start, 1)}
                            update_metadata(active_clip_path, labels, evidence, events, decisions, diagnostic, comparison)
                        else:
                            pending_alerts.extend((sampled_at, event) for event in events)
                    if active_clip_path is not None and pending_alerts:
                        update_metadata(active_clip_path, [], alerts=[event for _t, event in pending_alerts],
                                        decisions=['alert carried into next motion clip'])
                        pending_alerts = []
                except Exception:
                    if replay:
                        raise
                    logging.exception('Object clip processing failed for %s', window_title)
                    try:
                        object_recorder.stop()
                    except Exception:
                        logging.exception('Could not close object clip for %s', window_title)
                    if object_status_callback:
                        object_status_callback('error')
                    object_recorder = None

            if writer is not None:
                if loop_now >= next_recording_space_check:
                    next_recording_space_check = loop_now + 5.0
                    if shutil.disk_usage(motion_output_dir).free < MOTION_MIN_FREE_MB * 1024 * 1024:
                        logging.warning("Stopping motion recording for %s: disk reserve reached", window_title)
                        status_callback("Motion recording paused: disk reserve reached")
                        clip_end_time = min(clip_end_time, loop_now)

                now = time.monotonic()
                next_clip_frame_time = write_recording_frames_until(
                    writer,
                    frame,
                    fps,
                    clip_end_time,
                    next_clip_frame_time,
                    now=now,
                    jpeg=jpeg,
                )
                last_recording_progress_second = emit_recording_progress(
                    analysis_callback,
                    active_clip_path,
                    clip_start_time,
                    now,
                    last_recording_progress_second,
                )

                if now >= clip_end_time:
                    if active_clip_path is None:
                        writer.release()
                    else:
                        motion_finalizer.run(
                            finish_motion_writer, writer, active_clip_path,
                            background=jpeg is not None,
                            trigger_id=active_trigger_id,
                            status_callback=status_callback,
                            analysis_callback=analysis_callback,
                        )
                    writer = None
                    active_clip_path = None
                    active_trigger_id = None
                    clip_start_time = 0.0
                    clip_end_time = 0.0
                    next_clip_frame_time = 0.0
                    last_recording_progress_second = -1

            frame_count += 1
            if preview_due:
                emit_preview_frame(annotated_frame, frame_callback)
    finally:
        if object_recorder is not None:
            try:
                object_recorder.stop()
            except Exception:
                logging.exception('Could not close object clip for %s', window_title)
        motion_finalizer.wait()
        if writer is not None:
            writer.release()
            if active_clip_path is not None:
                finalize_recorded_clip(
                    active_clip_path,
                    trigger_id=active_trigger_id,
                    reason="stream_stopped",
                    status_callback=status_callback,
                    analysis_callback=analysis_callback,
                )

        if cap is not None:
            cap.release()
