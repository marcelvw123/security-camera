"""Bounded, shared object inference for the motion-only camera application."""
import logging
import math
import threading
import time
import os
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

from arm_detector import Arm960, VEHICLES
from detector_geometry import archive_record, preview_pixels, project_regions, resize_display
from motion_view import MotionView
from gate_view import GateView
from motion_preroll import ClipFinalizer
from moving_object_gate import MovingObjectGate
from vehicle_memory import VehicleMemory, SURVEY_SECONDS


def live_model_path(root):
    from replay_object_checks import DEFAULT_MODEL, REPLAY_MODELS, model_available

    override = os.getenv('OBJECT_MODEL_PATH', '').strip()
    if override:
        return root / override
    nano = root / 'models' / REPLAY_MODELS[DEFAULT_MODEL][1]
    if model_available(nano):
        return nano
    logging.warning('YOLO26n NCNN export missing or incomplete, using YOLO11n')
    return root / 'models' / 'yolo11n.pt'


class SharedObjectDetector:
    """Keep the first waiting frame per camera until analysis starts."""
    QUEUE_CAPACITY = 8

    def __init__(self, model_path, interval=1.0, *, archive_frames=True):
        self.model_path = Path(model_path)
        self.archive_frames = archive_frames
        self.interval = interval
        self.condition = threading.Condition()
        self.pending = OrderedDict()
        self.input_previews = OrderedDict()
        self.results = {}
        self.last_submitted = {}
        self.dropped = 0
        self.generations = {}
        self.processing_camera = None
        self.processing_started = None
        self.processing_sample = None
        self.last_processed = None
        self.status = 'starting'
        self.thread = threading.Thread(target=self._run, daemon=True, name='object-inference')
        self.thread.start()

    def submit(self, camera, frame, timestamp, motion_boxes=None, captured_at=None, instant_areas=None, *, excluded_areas=(), detector_view=None, source_frame=None):
        if not motion_boxes:
            return
        return self._enqueue(camera, frame, timestamp, motion_boxes,
                             captured_at or datetime.now(timezone.utc).isoformat(), 'motion', instant_areas, excluded_areas, detector_view, source_frame)

    def submit_survey(self, camera, frame, timestamp, captured_at, excluded_areas, detector_view):
        with self.condition:
            if self.pending or self.processing_camera is not None or camera in self.results:
                return False
            return self._enqueue(camera, frame, timestamp, None, captured_at, 'survey',
                                 None, excluded_areas, detector_view)

    def submit_scene(self, camera, frame, timestamp, captured_at, *, instant_areas=None):
        """Test-only full-frame inference through the same shared model worker."""
        return self._enqueue(camera, frame, timestamp, None, captured_at, 'scene', instant_areas)

    def _enqueue(self, camera, frame, timestamp, motion_boxes, captured_at, mode, instant_areas, excluded_areas=(), detector_view=None, source_frame=None):
        with self.condition:
            if mode == 'motion' and camera in self.pending and self.pending[camera][5] == 'survey':
                self.pending.pop(camera)
            if self.status == 'error' or timestamp - self.last_submitted.get(camera, -float('inf')) < self.interval:
                return False
            if camera in self.pending or len(self.pending) >= self.QUEUE_CAPACITY:
                self.dropped += 1
                return False
            if mode != 'survey':
                self.last_submitted[camera] = timestamp
            self.pending[camera] = (frame.copy(), timestamp, self.generations.get(camera, 0),
                                    list(motion_boxes or []), captured_at, mode, instant_areas,
                                    uuid.uuid4().hex, time.monotonic(), tuple(excluded_areas), source_frame if self.archive_frames else None, detector_view)
            self.condition.notify()
            return True

    def take(self, camera):
        with self.condition:
            return self.results.pop(camera, None)

    def queue_snapshot(self):
        with self.condition:
            now = time.monotonic()
            return {
                'status': self.health(),
                'processing_camera': self.processing_camera,
                'processing_seconds': (round(now - self.processing_started, 1)
                                       if self.processing_started is not None else None),
                'processing_frame_id': self.processing_sample[0] if self.processing_sample else None,
                'processing_input_ready': bool(self.processing_sample and self.processing_sample[0] in self.input_previews),
                'waiting': [{'camera': camera, 'frame_id': sample[7], 'seconds': round(now - sample[8], 1)}
                            for camera, sample in self.pending.items()],
                'last_processed': ({'frame_id': self.last_processed[0], 'camera': self.last_processed[1],
                                    'labels': self.last_processed[3], 'failed': self.last_processed[4],
                                    'input_ready': self.last_processed[0] in self.input_previews}
                                   if self.last_processed else None),
                'capacity': self.QUEUE_CAPACITY,
                'dropped': self.dropped,
            }

    def recent_input_ids(self):
        with self.condition:
            return set(self.input_previews)

    def input_preview(self, frame_id):
        with self.condition:
            return self.input_previews.get(frame_id)

    def _capture_processing_input(self, image):
        # Arm calls synchronously after preprocessing and before inference.
        with self.condition:
            if self.processing_sample is not None:
                self._remember_input(self.processing_sample[0], image)

    def _remember_input(self, frame_id, image):
        # Eight 960x960 BGR frames occupy about 21 MiB. Never write these to SD.
        with self.condition:
            self.input_previews[frame_id] = image
            while len(self.input_previews) > 8:
                self.input_previews.popitem(last=False)

    def preview_frame(self, frame_id):
        """Resize for the queue UI outside the detector lock."""
        with self.condition:
            if self.processing_sample and self.processing_sample[0] == frame_id:
                _, frame, view = self.processing_sample
            elif self.last_processed and self.last_processed[0] == frame_id:
                frame, view = self.last_processed[2], self.last_processed[5]
            else:
                sample = next((s for s in self.pending.values() if s[7] == frame_id), None)
                if sample is None:
                    return None
                frame, view = sample[0], sample[-1]
        return preview_pixels(frame, view['display_size']) if view and 'display_size' in view else frame

    def remove(self, camera):
        with self.condition:
            self.pending.pop(camera, None)
            self.results.pop(camera, None)
            self.last_submitted.pop(camera, None)
            if self.last_processed and self.last_processed[1] == camera:
                self.last_processed = None
            self.generations[camera] = self.generations.get(camera, 0) + 1

    def is_processing(self, camera):
        with self.condition:
            processing = self.processing_camera == camera
        return processing

    def has_pending(self, camera):
        with self.condition:
            return camera in self.pending or self.processing_camera == camera or camera in self.results

    def health(self):
        with self.condition:
            stalled = self.processing_started is not None and time.monotonic() - self.processing_started > 60
            return 'error' if not self.thread.is_alive() else ('stalled' if stalled else self.status)

    def _run(self):
        try:
            model = load_live_model(self.model_path)
            from analyzed_frames import AnalyzedFrames
            archive = (AnalyzedFrames(Path.home() / 'SecurityCamera' / 'analyzed_frames')
                       if self.archive_frames else None)
            if isinstance(model, Arm960):
                model.preview_enabled = model._can_preview
                model.on_input = self._capture_processing_input
            self.status = 'ready'
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: bool(self.pending))
                    camera, sample = self.pending.popitem(last=False)
                    frame, timestamp, generation, regions, captured_at, mode, instant_areas, frame_id, _, excluded_areas, source_frame, detector_view = sample
                    self.processing_camera = camera
                    self.processing_started = time.monotonic()
                    self.processing_sample = (frame_id, frame, detector_view)
                try:
                    predictor = model
                    size = (detector_view or {}).get('display_size', frame.shape[1::-1])
                    if detector_view and mode == 'motion' and isinstance(model, Arm960):
                        predictor = MotionView(model, regions, detector_view)
                    # Zoom constructs both tiles directly from decoded pixels. Other
                    # paths preserve full-resolution contrast preprocessing.
                    if size != frame.shape[1::-1] and not (isinstance(predictor, MotionView) and predictor.window(frame)):
                        source_frame = frame
                        frame = resize_display(frame, size)
                        regions = project_regions(regions, source_frame.shape, frame.shape)
                        predictor = model
                    detections, crop_result = process_detector_sample(
                        predictor, frame, mode, regions, captured_at, instant_areas, excluded_areas)
                except Exception:
                    logging.exception('Motion-gated detection failed for %s', camera)
                    detections, crop_result = [], {'motion_regions': regions,
                                                  'error': 'motion-gated inference failed'}
                if archive is not None and mode != 'survey':
                    record = {
                        'captured_at': captured_at,
                        'source_id': camera,
                        'motion_regions': regions,
                        'excluded_areas': excluded_areas,
                        'priority_areas': instant_areas or [],
                        'detector_view': predictor.metadata if isinstance(predictor, MotionView) else {'mode': 'native'},
                        'failed': bool(crop_result.get('error')),
                        'detections': crop_result.get('full_frame_detections', []),
                    }
                    if size != frame.shape[1::-1]:
                        record['display_size'] = size
                    archive.submit(camera, frame_id, source_frame if source_frame is not None else frame,
                                   archive_record(record, frame, source_frame))
                preview = source_frame if source_frame is not None else frame
                if detections and size != frame.shape[1::-1]:
                    # Evidence and notification images use display coordinates.
                    sx = size[0] / frame.shape[1]
                    detections = [(label, [l*sx, t, r*sx, b], confidence)
                                  for label, (l, t, r, b), confidence in detections]
                    frame = resize_display(frame, size)
                with self.condition:
                    self.processing_camera = None
                    self.processing_started = None
                    self.processing_sample = None
                    if generation == self.generations.get(camera, 0):
                        labels = {label for label, _, _ in detections}
                        labels.update(item['label'] for item in crop_result.get('full_frame_detections', []))
                        self.last_processed = (frame_id, camera, preview, sorted(labels), bool(crop_result.get('error')), detector_view)
                        self.results[camera] = (timestamp, frame.shape[1], detections,
                                                frame, crop_result)
        except Exception:
            logging.exception('Object detection stopped')
            with self.condition:
                self.status = 'error'
                self.processing_camera = None
                self.processing_started = None
                self.processing_sample = None
                self.pending.clear()


def load_live_model(path):
    arm = path.parent / 'yolo26n_arm_960'
    if path.name == 'yolo26n_ncnn_model' and arm.is_dir() and not os.getenv('OBJECT_MODEL_PATH', '').strip():
        try:
            model = Arm960(arm)
            logging.info('Live object detector loaded Arm 960 model=%s', arm.name)
            return model
        except Exception:
            logging.exception('Arm 960 startup failed, falling back to NCNN')
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    from replay_object_checks import NCNN_PROFILES, model_available
    if not model_available(path):
        raise FileNotFoundError('Object model file or NCNN export not found')
    model = YOLO(str(path), task='detect')
    model.live_ncnn_profile = NCNN_PROFILES.get(path.name)
    logging.info("Live object detector loaded model=%s", path.name)
    return model


def predict_full_frame(model, frame):
    if isinstance(model, (Arm960, MotionView, GateView)):
        return model.predict(frame)
    profile = getattr(model, 'live_ncnn_profile', None)
    if isinstance(profile, str):
        from replay_object_checks import predict_replay
        return predict_replay(model, frame, profile)
    scene = model.predict(frame, classes=[0, 2, 3, 5, 7], conf=.35,
                          imgsz=960, device='cpu', verbose=False)[0]
    return [{'label': model.names[int(cls)], 'box': [float(v) for v in box], 'confidence': float(conf)}
            for box, conf, cls in zip(scene.boxes.xyxy, scene.boxes.conf, scene.boxes.cls)]


def priority_areas_for_sample(configured_areas, captured_at):
    from notification_scenarios import is_overnight, local_capture_time
    if is_overnight(local_capture_time(captured_at)):
        return [[0, 0, 1, 1]], True
    return configured_areas or [], False


def process_detector_sample(model, frame, mode, regions, captured_at, instant_areas, excluded_areas=()):
    if mode == 'survey':
        detections, details = process_motion_frame(model, frame, [], excluded_areas)
        details.update(survey=True, captured_at=captured_at)
        return detections, details
    if mode == 'scene':
        detections, crop_result = process_scene_frame(model, frame, captured_at)
    elif regions:
        detections, crop_result = process_motion_frame(model, frame, regions, excluded_areas)
    else:
        return [], {}
    areas, overnight = priority_areas_for_sample(instant_areas, captured_at)
    if areas:
        from motion_crop import people_in_area
        full = crop_result['full_frame_detections']
        if overnight:
            people_by_area = [[person for person in full if person['label'] == 'person']]
        else:
            people_by_area = [people_in_area(full, frame.shape, area) for area in areas]
        crop_result.update(instant_areas=areas, instant_people_by_area=people_by_area)
    crop_result['captured_at'] = captured_at
    return detections, crop_result


def process_scene_frame(model, frame, captured_at):
    """Start a replay at full-frame object detection."""
    full = predict_full_frame(model, frame)
    details = {'full_frame_detections': full, 'combined': full, 'full_frame_ran': True,
               'motion_skipped': True, 'captured_at': captured_at}
    return [(item['label'], item['box'], item['confidence']) for item in full], details


def detection_center_excluded(box, frame_shape, excluded_areas):
    height, width = frame_shape[:2]
    left, top, right, bottom = box
    center_x = (left + right) / (2 * width)
    center_y = (top + bottom) / (2 * height)
    return any(x <= center_x < x + w and y <= center_y < y + h
               for x, y, w, h in excluded_areas)


def process_motion_frame(model, frame, regions, excluded_areas=()):
    """Scan the full frame once after camera motion triggers submission."""
    full = predict_full_frame(model, frame)
    if excluded_areas:
        full = [item for item in full
                if not detection_center_excluded(item['box'], frame.shape, excluded_areas)]
    details = {'motion_regions': regions, 'motion_frame_size': frame.shape[1::-1],
               'full_frame_detections': full,
               'combined': full, 'full_frame_ran': True}
    return [(item['label'], item['box'], item['confidence']) for item in full], details


def instant_human_event(areas, occupied, people, captured_at):
    from notification_scenarios import count_people
    return {'scenario':'instant_human', 'label':'person', 'person_count':count_people(people),
            'reason':'Person in restricted priority area', 'captured_at':captured_at,
            'instant_human_areas':areas, 'triggered_priority_areas':occupied}


class PriorityAreaGate:
    """Confirm a person across two samples and rearm each area after it clears."""
    def __init__(self):
        self.previous = {}
        self.occupied = {}
        self.overnight = None
        self.confirmed = []

    def configure(self, areas):
        configured = {tuple(area) for area in areas}
        self.previous = {key: sample for key, sample in self.previous.items() if key in configured}
        self.occupied = {key: seen for key, seen in self.occupied.items() if key in configured}

    def update(self, configured_areas, timestamp, details):
        self.confirmed = []
        captured_at = details.get('captured_at')
        areas, overnight = priority_areas_for_sample(configured_areas, captured_at)
        if details.get('instant_areas', []) != areas:
            return []
        if overnight != self.overnight:
            self.previous.clear()
            self.occupied.clear()
            self.overnight = overnight
        self.configure(areas)
        if not areas:
            return []

        triggered, confirmed = [], []
        for area, people in zip(areas, details['instant_people_by_area']):
            key = tuple(area)
            previous_time, previous_people = self.previous.get(key, (float('-inf'), []))
            if timestamp <= previous_time:
                continue
            self.previous[key] = timestamp, people
            if key in self.occupied:
                if people:
                    self.occupied[key] = timestamp
                elif timestamp - self.occupied[key] >= 2:
                    del self.occupied[key]
                continue
            if timestamp - previous_time > 8:
                continue
            matches = [
                person for person in people
                if any(self.nearby(person['box'], other['box']) for other in previous_people)
            ]
            if matches:
                self.occupied[key] = timestamp
                triggered.append(area)
                confirmed.extend(matches)
        if triggered:
            self.confirmed = confirmed
            event = instant_human_event(areas, triggered, confirmed, captured_at)
            if overnight:
                event['reason'] = 'Person confirmed in the full scene overnight'
            return [event]
        return []

    @staticmethod
    def nearby(box, previous):
        x1, _, x2, y2 = box
        old_x1, _, old_x2, old_y2 = previous
        return math.hypot((x1+x2-old_x1-old_x2)/2, y2-old_y2) <= max(x2-x1, old_x2-old_x1)


class ObjectClipRecorder:
    """Create one separate short clip for a confirmed event using capture frames."""
    def __init__(self, detector, camera, output_dir, writer_factory, status_callback, preroll,
                 min_free_bytes, fps=10, seconds=20, alert_camera=None, send_alerts=True, lead_seconds=3, vehicle_database=None):
        self.detector, self.camera = detector, camera
        self.alert_camera = alert_camera or camera
        self.send_alerts = send_alerts
        self.output_dir, self.writer_factory = Path(output_dir), writer_factory
        self.status_callback, self.min_free_bytes = status_callback, min_free_bytes
        self.fps, self.seconds = fps, seconds
        self.preroll = preroll
        self.lead_seconds = lead_seconds
        self.finalizer = ClipFinalizer()
        self.last_motion_event = {}
        self.priority_area_gate = PriorityAreaGate()
        self.alert_window = None
        self.vehicle_gate = MovingObjectGate()
        self.memory = VehicleMemory(vehicle_database, camera) if vehicle_database else None
        self.next_survey = 0
        self.writer = None
        self.end_time = self.next_frame = 0
        self.next_disk_check = 0

    def observe(self, frame, now, motion_active, motion_boxes=None, captured_at=None, instant_areas=None, submit_instant=True, *, excluded_areas=(), detector_view=None, source_frame=None, jpeg=None, overlay_callback=None):
        import shutil
        from datetime import datetime
        from motion_preroll import AsyncPreRollWriter, recording_slots
        areas = instant_areas or []
        exclusion_options = {'excluded_areas': excluded_areas} if excluded_areas else {}
        if source_frame is not None:
            exclusion_options['source_frame'] = source_frame
        if detector_view:
            exclusion_options['detector_view'] = detector_view
        if motion_boxes:
            self.detector.submit(self.camera, frame, now, motion_boxes, captured_at=captured_at,
                                 instant_areas=instant_areas if submit_instant else None, **exclusion_options)
        result = self.detector.take(self.camera)
        if self.memory and not motion_boxes and result is None and now >= self.next_survey:
            queued = self.detector.submit_survey(self.camera, frame, now, captured_at,
                                                  excluded_areas, detector_view)
            self.next_survey = now + (SURVEY_SECONDS if queued else 2)
        found = []
        checked = []
        alert_samples = ()
        if result is not None and result[0] <= now:
            timestamp, _width, detections = result[:3]
            captured = result[3] if len(result) > 3 else None
            crop_result = result[4] if len(result) > 4 else None
            decisions = []
            details = crop_result or {}
            survey = details.get('survey', False)
            events = [] if survey else self.priority_area_gate.update(areas, timestamp, details)
            if not survey and self.send_alerts:
                from object_alerts import alerts_enabled
                if alerts_enabled():
                    try:
                        from alert_evidence import EvidenceWindow
                        if self.alert_window is None:
                            self.alert_window = EvidenceWindow()
                        alert_samples = self.alert_window.observe(timestamp, captured, details,
                                                                  self.priority_area_gate.confirmed)
                    except Exception:
                        logging.warning('Optional alert context unavailable', exc_info=True)
                        self.alert_window = None
            boxes = [{'label': d[0], 'box': d[1], 'confidence': d[2]} for d in detections]
            # Raw detections and the TV overlay stay intact. Match in the original
            # inference geometry, before the display rescale used for evidence.
            raw = details.get('full_frame_detections', boxes)
            if self.memory and details.get('full_frame_ran') and not details.get('error'):
                # A successful empty scan is useful. A failed scan never counts as a miss.
                self.next_survey = now + SURVEY_SECONDS
                width, height = details['motion_frame_size']
                stamp = datetime.fromisoformat(details['captured_at'].replace('Z', '+00:00'))
                # Use the recorder view as the key even when inference alternates
                # between a high-resolution main frame and its paired substream.
                size = (detector_view or {}).get('display_size', frame.shape[1::-1])
                view = [list(size), [list(area) for area in excluded_areas]]
                changes = self.memory.observe(raw, width, height, stamp.timestamp(), view, frame=captured)
                moving = set(changes)
                for i, state in changes.items():
                    decisions.append(f"{raw[i]['label']} {state}")
            elif self.memory:
                moving = set()
            else:
                # Replay cannot read or change the live camera's history.
                width, height = details.get('motion_frame_size', (captured if captured is not None else frame).shape[1::-1])
                tracks = self.vehicle_gate.observe(raw, details.get('motion_regions', ()),
                                                   timestamp, width, height)
                moving = {t['index'] for t in tracks if t['label'] in VEHICLES and t['qualified']}
            if survey or any(item['label'] in VEHICLES for item in raw):
                eligible = {i for i, item in enumerate(raw) if i in moving or
                            (not survey and item['label'] not in VEHICLES)}
                boxes = [box for i, box in enumerate(boxes) if i in eligible]
                crop_result = {**details, 'moving_gate': [
                    {**item, 'qualified': i in eligible} for i, item in enumerate(raw)]}
            labels = [box['label'] for box in boxes]
            full = boxes if details.get('full_frame_ran') else []
            for item in full:
                label = item.get('label')
                category = 'vehicle' if label in VEHICLES else label
                if category not in ('person', 'vehicle'):
                    continue
                quiet = 25 if category == 'vehicle' else 20
                previous = self.last_motion_event.get(category)
                if previous is not None and timestamp - previous < quiet:
                    continue
                self.last_motion_event[category] = timestamp
                found.append(category)
            if full and not events:
                decisions.append('no confirmed restricted priority area alert')
            if crop_result and not boxes:
                decisions.append('no objects detected')
            # A delayed result can start a clip below after motion has already ended.
            save_frame = events or (labels and (motion_active or self.writer or found))
            sample_time = (crop_result or {}).get('captured_at')
            evidence = self.save_evidence(captured, boxes, sample_time) if save_frame else None
            for event in events:
                logging.info('Alert event camera=%s source=full_frame object=%s reason=%s',
                             self.camera, event['label'], event['reason'])
            if not survey or labels:
                checked.append((timestamp, labels, evidence, events, decisions, 'full', [], crop_result))
        has_alert = any(check[3] for check in checked)
        exact_trigger = None
        if has_alert and captured is not None and self.send_alerts:
            # ManagedVideoWriter scales the trigger directly to the clip size.
            exact_trigger = (timestamp, captured)
        if has_alert and not found:
            found.append('person')
        if exact_trigger is not None and self.writer is not None:
            self.close()
        if found and self.writer is None:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                if shutil.disk_usage(self.output_dir).free >= self.min_free_bytes:
                    name = ''.join(c if c.isalnum() or c in '_-' else '_' for c in self.camera)
                    path = self.output_dir / f"object_{name}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.mp4"
                    height, width = frame.shape[:2]
                    self.finalizer.wait()
                    raw = self.writer_factory(path, self.fps, (width, height))
                    # Keep the lead-in relative to the detection, including time
                    # spent waiting for inference. Avoid encoding the whole history.
                    lead = self.lead_seconds + (now - timestamp)
                    self.writer = AsyncPreRollWriter(raw, self.preroll, now, self.fps,
                                                     lead_seconds=lead, exact_trigger=exact_trigger)
                    from motion_clip_metadata import start_metadata
                    start_metadata(self.writer.path, sample_time, camera=self.alert_camera)
                    self.end_time, self.next_frame = now + self.seconds, now
                    self.next_disk_check = now + 5
                    self.status_callback(True)
                    logging.info('Object clip started: camera=%s objects=%s file=%s', self.camera, found, path.name)
                else:
                    logging.warning('Object clip skipped: disk reserve reached')
        if self.writer:
            from motion_clip_metadata import update_metadata
            for _timestamp, labels, evidence, events, decisions, _source, _associations, _crop_result in checked:
                if labels or events:
                    update_metadata(self.writer.path, labels, evidence, alerts=events, decisions=decisions)
            if exact_trigger is not None:
                from object_alerts import alerts_enabled, queue_preview
                if alerts_enabled():
                    from cloud_upload import save_alert_frame
                    save_alert_frame(self.writer.path, captured)
                    queue_preview(self.writer.path, self.alert_camera, self.preroll, exact_trigger[0], alert_samples)
        if self.writer:
            if now >= self.next_disk_check:
                self.next_disk_check = now + 5
                if shutil.disk_usage(self.output_dir).free < self.min_free_bytes:
                    logging.warning('Object clip stopped: disk reserve reached')
                    self.end_time = min(now, self.end_time)
            count, self.next_frame = recording_slots(self.next_frame, min(now, self.end_time), self.fps)
            for _ in range(count):
                self.writer.write(frame, jpeg=jpeg)
            if now >= self.end_time:
                self.close(background=jpeg is not None)
        if checked and overlay_callback is not None:
            try:
                overlay_callback(timestamp, detections, captured.shape if captured is not None else None)
            except Exception:
                logging.exception("Preview overlay failed for %s", self.camera)
        return checked

    def save_evidence(self, frame, detections, captured_at=None):
        """Store the actual full frame used by inference, annotated in source pixels."""
        import cv2
        import shutil
        import tempfile
        from datetime import datetime
        if frame is None:
            logging.warning('Detection frame unavailable for %s', self.camera)
            return None
        try:
            folder = self.output_dir / 'detection_frames'
            folder.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(folder).free < self.min_free_bytes:
                logging.warning('Detection frame not saved: disk reserve reached')
                return None
            annotated = frame.copy()
            height, width = annotated.shape[:2]
            for detection in detections:
                box = detection.get('box')
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue
                x1, y1, x2, y2 = [int(round(float(value))) for value in box]
                x1, x2 = max(0, min(width-1, x1)), max(0, min(width-1, x2))
                y1, y2 = max(0, min(height-1, y1)), max(0, min(height-1, y2))
                cv2.rectangle(annotated, (x1,y1), (x2,y2), (0,220,0), 2)
                cv2.putText(annotated, str(detection.get('label', 'object')), (x1,max(15,y1-5)),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (0,220,0), 2)
            ok, encoded = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok:
                raise OSError('JPEG encoding failed')
            safe_camera = ''.join(c if c.isalnum() or c in '_-' else '_' for c in self.camera)
            name = f"detection_{safe_camera}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid.uuid4().hex[:8]}.jpg"
            path = folder / name
            temporary = None
            try:
                with tempfile.NamedTemporaryFile('wb', dir=folder, prefix='.detection_', delete=False) as out:
                    temporary = out.name
                    out.write(encoded.tobytes())
                    out.flush()
                if captured_at:
                    # Publish the JPEG only after its capture time is available to the scanner.
                    from motion_clip_metadata import start_metadata
                    start_metadata(path, captured_at, recording=False, camera=self.alert_camera,
                                   labels=[d['label'] for d in detections if d.get('label')])
                os.replace(temporary, path)
            finally:
                if temporary and os.path.exists(temporary):
                    os.unlink(temporary)
            return name
        except (OSError, ValueError, TypeError, cv2.error):
            logging.exception('Could not save detection frame for %s', self.camera)
            return None

    def close(self, *, background=False):
        if self.writer:
            writer, self.writer = self.writer, None
            self.finalizer.run(self._finish, writer, background=background)

    def _finish(self, writer):
        saved = False
        try:
            writer.release()
            saved = True
            logging.info('Object clip saved: %s', writer.path)
        finally:
            from motion_clip_metadata import finish_metadata, load_metadata
            offset = getattr(writer, 'trigger_offset_seconds', None)
            finish_metadata(writer.path, trigger_offset_seconds=offset,
                            trigger_frame_index=round(offset * self.fps) if isinstance(offset, (float, int)) else None)
            self.status_callback(False)
        from object_alerts import alerts_enabled
        if saved and self.send_alerts and alerts_enabled():
            metadata = load_metadata(writer.path)
            if metadata and metadata.get('alert_objects'):
                from object_alerts import queue_object_alert
                queue_object_alert(writer.path, self.alert_camera, metadata['alert_objects'])

    def stop(self):
        try:
            self.finalizer.wait()
            self.close()
        finally:
            self.detector.remove(self.camera)
