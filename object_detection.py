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

VEHICLES = {'car', 'motorcycle', 'bus', 'truck'}


class ObjectGate:
    """Confirm people across samples."""
    def __init__(self, quiet_seconds=8):
        self.previous = []
        self.previous_time = None
        self.active = False
        self.last_seen = None
        self.quiet_seconds = quiet_seconds

    def update(self, detections, timestamp, width):
        matches = []
        if self.previous_time is not None and 0 < timestamp - self.previous_time <= 8:
            used = set()
            for label, box, confidence in detections:
                category = label
                if category != 'person':
                    continue
                x1, y1, x2, y2 = box
                cx, cy = (x1+x2)/2, (y1+y2)/2
                choices = []
                for i, (old_label, old_box, _) in enumerate(self.previous):
                    old_category = old_label
                    if i in used or old_category != category:
                        continue
                    ox1, oy1, ox2, oy2 = old_box
                    distance = math.hypot(cx-(ox1+ox2)/2, cy-(oy1+oy2)/2)
                    if distance <= max(width*.10, x2-x1, ox2-ox1):
                        choices.append((distance, i))
                if choices:
                    distance, i = min(choices)
                    used.add(i)
                    matches.append(category)
        self.previous, self.previous_time = detections, timestamp
        if matches:
            self.last_seen = timestamp
            if not self.active:
                self.active = True
                return sorted(set(matches))
        elif self.active and self.last_seen is not None and timestamp - self.last_seen >= self.quiet_seconds:
            self.active = False
        return []


class VehicleDetectionGate:
    """Start immediately on a detection, and rearm after a quiet sampled period."""
    def __init__(self, quiet_seconds=8):
        self.active = False
        self.last_seen = None
        self.last_sample = None
        self.quiet_seconds = quiet_seconds

    def update(self, timestamp, labels):
        detected = any(label in VEHICLES for label in labels)
        if self.last_sample is not None and timestamp < self.last_sample and not detected:
            return False
        self.last_sample = max(timestamp, self.last_sample or timestamp)
        if detected:
            self.last_seen = max(timestamp, self.last_seen or timestamp)
            if not self.active:
                self.active = True
                return True
        elif self.active and self.last_seen is not None and timestamp - self.last_seen >= self.quiet_seconds:
            self.active = False
        return False


class SharedObjectDetector:
    """Keep the first waiting frame per camera until analysis starts."""
    QUEUE_CAPACITY = 8

    def __init__(self, model_path, interval=1.0, *, archive_frames=True):
        self.model_path = Path(model_path)
        self.archive_frames = archive_frames
        self.weak_model_path = os.getenv('WEAK_MOTION_MODEL', '').strip()
        self.interval = interval
        self.condition = threading.Condition()
        self.pending = OrderedDict()
        self.results = {}
        self.last_submitted = {}
        self.dropped = 0
        self.generations = {}
        self.processing_camera = None
        self.processing_started = None
        self.processing_sample = None
        self.last_processed = None
        self.status = 'starting'
        # Inference runs locally in the shared detector.
        self.remote_shadow = None
        self.thread = threading.Thread(target=self._run, daemon=True, name='object-inference')
        self.thread.start()

    def submit(self, camera, frame, timestamp, motion_boxes=None, motion_pair=None, captured_at=None, instant_areas=None, *, excluded_areas=()):
        if not motion_boxes:
            return
        return self._enqueue(camera, frame, timestamp, motion_boxes,
                             captured_at or datetime.now(timezone.utc).isoformat(), 'motion', instant_areas, excluded_areas)

    def submit_scene(self, camera, frame, timestamp, captured_at, *, instant_areas=None):
        """Test-only full-frame inference through the same shared model worker."""
        return self._enqueue(camera, frame, timestamp, None, captured_at, 'scene', instant_areas)

    def _enqueue(self, camera, frame, timestamp, motion_boxes, captured_at, mode, instant_areas, excluded_areas=()):
        with self.condition:
            if self.status == 'error' or timestamp - self.last_submitted.get(camera, -float('inf')) < self.interval:
                return False
            if camera in self.pending or len(self.pending) >= self.QUEUE_CAPACITY:
                self.dropped += 1
                return False
            self.last_submitted[camera] = timestamp
            self.pending[camera] = (frame.copy(), timestamp, self.generations.get(camera, 0),
                                    list(motion_boxes or []), captured_at, mode, instant_areas,
                                    uuid.uuid4().hex, time.monotonic(), tuple(excluded_areas))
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
                'waiting': [{'camera': camera, 'frame_id': sample[7], 'seconds': round(now - sample[8], 1)}
                            for camera, sample in self.pending.items()],
                'last_processed': ({'frame_id': self.last_processed[0], 'camera': self.last_processed[1],
                                    'labels': self.last_processed[3], 'failed': self.last_processed[4]}
                                   if self.last_processed else None),
                'capacity': self.QUEUE_CAPACITY,
                'dropped': self.dropped,
            }

    def preview_frame(self, frame_id):
        """Return the sampled frame in source pixels."""
        with self.condition:
            if self.processing_sample and self.processing_sample[0] == frame_id:
                return self.processing_sample[1]
            if self.last_processed and self.last_processed[0] == frame_id:
                return self.last_processed[2]
            return next((sample[0] for sample in self.pending.values() if sample[7] == frame_id), None)

    def remove(self, camera):
        if self.remote_shadow:
            self.remote_shadow.remove(camera)
        with self.condition:
            self.pending.pop(camera, None)
            self.results.pop(camera, None)
            self.last_submitted.pop(camera, None)
            if self.last_processed and self.last_processed[1] == camera:
                self.last_processed = None
            self.generations[camera] = self.generations.get(camera, 0) + 1

    def take_remote(self, camera):
        return self.remote_shadow.take(camera) if self.remote_shadow else None

    def vehicle_crop_revision(self, camera):
        verifier = self.remote_shadow
        return verifier.crop_revision(camera) if isinstance(verifier, LocalVehicleVerifier) else None

    def is_processing(self, camera):
        with self.condition:
            processing = self.processing_camera == camera
        return processing or bool(self.remote_shadow and self.remote_shadow.is_processing(camera))

    def has_pending(self, camera):
        with self.condition:
            return camera in self.pending or self.processing_camera == camera or camera in self.results

    def health(self):
        with self.condition:
            stalled = self.processing_started is not None and time.monotonic() - self.processing_started > 60
            return 'error' if not self.thread.is_alive() else ('stalled' if stalled else self.status)

    def _run(self):
        try:
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(2)
            is_yolo26s_ncnn = self.model_path.name == 'yolo26s_ncnn_model' and self.model_path.is_dir()
            if not (self.model_path.is_file() or is_yolo26s_ncnn):
                raise FileNotFoundError('Object model file or NCNN export not found')
            from analyzed_frames import AnalyzedFrames
            archive = (AnalyzedFrames(Path.home() / 'SecurityCamera' / 'analyzed_frames')
                       if self.archive_frames else None)
            model = YOLO(str(self.model_path), task='detect')
            model.live_yolo26s_trial = is_yolo26s_ncnn
            logging.info("Live object detector loaded model=%s", self.model_path.name)
            self.status = 'ready'
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: bool(self.pending))
                    camera, sample = self.pending.popitem(last=False)
                    frame, timestamp, generation, regions, captured_at, mode, instant_areas, frame_id, _, excluded_areas = sample
                    self.processing_camera = camera
                    self.processing_started = time.monotonic()
                    self.processing_sample = (frame_id, frame)
                try:
                    detections, crop_result = process_detector_sample(
                        model, frame, mode, regions, captured_at, instant_areas, excluded_areas)
                except Exception:
                    logging.exception('Motion-gated detection failed for %s', camera)
                    detections, crop_result = [], {'motion_regions': regions,
                                                  'error': 'motion-gated inference failed'}
                if archive is not None:
                    archive.submit(camera, frame_id, frame, {
                        'captured_at': captured_at,
                        'failed': bool(crop_result.get('error')),
                        'detections': crop_result.get('full_frame_detections', []),
                    })
                with self.condition:
                    self.processing_camera = None
                    self.processing_started = None
                    self.processing_sample = None
                    if generation == self.generations.get(camera, 0):
                        labels = {label for label, _, _ in detections}
                        labels.update(item['label'] for item in crop_result.get('full_frame_detections', []))
                        self.last_processed = (frame_id, camera, frame, sorted(labels), bool(crop_result.get('error')))
                        self.results[camera] = (timestamp, frame.shape[1], detections,
                                                frame if detections or mode == 'scene' else None, crop_result)
        except Exception:
            logging.exception('Object detection stopped')
            with self.condition:
                self.status = 'error'
                self.processing_camera = None
                self.processing_started = None
                self.processing_sample = None
                self.pending.clear()


def predict_full_frame(model, frame):
    if getattr(model, 'live_yolo26s_trial', False) is True:
        from replay_object_checks import predict_yolo26s_replay
        return predict_yolo26s_replay(model, frame)
    scene = model.predict(frame, classes=[0, 2, 3, 5, 7], conf=.35,
                          imgsz=960, device='cpu', verbose=False)[0]
    return [{'label': model.names[int(cls)], 'box': [float(v) for v in box], 'confidence': float(conf)}
            for box, conf, cls in zip(scene.boxes.xyxy, scene.boxes.conf, scene.boxes.cls)]


def priority_areas_for_sample(configured_areas, captured_at):
    from notification_scenarios import local_capture_time
    local_time = local_capture_time(captured_at)
    if local_time is not None and (local_time.hour >= 21 or local_time.hour < 5):
        return [[0, 0, 1, 1]], True
    return configured_areas or [], False


def process_detector_sample(model, frame, mode, regions, captured_at, instant_areas, excluded_areas=()):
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
    details = {'motion_regions': regions, 'full_frame_detections': full,
               'combined': full, 'full_frame_ran': True}
    return [(item['label'], item['box'], item['confidence']) for item in full], details


class RemoteVehicleShadow:
    """Send only the latest sampled frame per camera through a local SSH tunnel."""
    def __init__(self, token_file):
        self.token_file = Path(token_file)
        self.condition = threading.Condition()
        self.pending = OrderedDict()
        self.last_submitted = {}
        self.last_error = 0
        self.results = {}
        self.generations = {}
        self.processing_camera = None
        threading.Thread(target=self._run, daemon=True, name='remote-vehicle-shadow').start()

    @staticmethod
    def verifier_camera(camera):
        if camera in ('manual:701', 'manual:801'):
            return camera
        if camera.startswith('probe:/Streaming/Channels/{channel}:'):
            channel = camera.rsplit(':', 1)[-1]
            if channel in ('701', '801'):
                return 'manual:' + channel
        return None

    def submit(self, camera, frame, timestamp):
        if self.verifier_camera(camera) is None:
            return
        with self.condition:
            if timestamp - self.last_submitted.get(camera, -float('inf')) < 1:
                return
            self.last_submitted[camera] = timestamp
            self.pending[camera] = (frame.copy(), timestamp, self.generations.get(camera, 0))
            self.condition.notify()

    def remove(self, camera):
        with self.condition:
            self.pending.pop(camera, None)
            self.last_submitted.pop(camera, None)
            self.results.pop(camera, None)
            self.generations[camera] = self.generations.get(camera, 0) + 1

    def take(self, camera):
        with self.condition:
            return self.results.pop(camera, None)

    def is_processing(self, camera):
        with self.condition:
            return self.processing_camera == camera

    def _run(self):
        import cv2
        import json
        from urllib.parse import urlencode
        from urllib.request import Request, urlopen
        while True:
            with self.condition:
                self.condition.wait_for(lambda: bool(self.pending))
                camera, (frame, timestamp, generation) = self.pending.popitem(last=False)
                self.processing_camera = camera
            try:
                ok, image = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if not ok:
                    raise ValueError('JPEG encoding failed')
                token = self.token_file.read_text().strip()
                verifier_camera = self.verifier_camera(camera)
                url = 'http://127.0.0.1:18766/verify?' + urlencode({'camera': verifier_camera})
                req = Request(url, data=image.tobytes(), headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'image/jpeg'})
                with urlopen(req, timeout=5) as response:
                    data = json.load(response)
                if data.get('camera') != verifier_camera or not isinstance(data.get('detections'), list):
                    raise ValueError('invalid verifier response')
                with self.condition:
                    if generation == self.generations.get(camera, 0):
                        self.results[camera] = (timestamp, data['detections'], frame if data['detections'] else None)
                if data.get('detections'):
                    logging.info('REMOTE_VEHICLE_SHADOW camera=%s detections=%s', camera, data['detections'])
            except Exception as exc:
                now = time.monotonic()
                if now - self.last_error >= 60:
                    logging.warning('Remote vehicle verifier unavailable: %s', type(exc).__name__)
                    self.last_error = now
            finally:
                with self.condition:
                    self.processing_camera = None


class LocalVehicleVerifier(RemoteVehicleShadow):
    """Analyze one latest road frame at a time on the Pi, without a network service."""
    CROPS = {'manual:701': (.46875, .13889, .390625, .33333),
             'manual:801': (0, .0868, .4375, .3125)}

    @classmethod
    def default_crop(cls, camera):
        canonical = RemoteVehicleShadow.verifier_camera(camera)
        return list(cls.CROPS.get(canonical, (0, 0, 1, 1)))

    @staticmethod
    def verifier_camera(camera):
        return camera if camera else None

    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.condition = threading.Condition()
        self.pending, self.last_submitted, self.results, self.generations = OrderedDict(), {}, {}, {}
        self.processing_camera = None
        self.crops = {}
        self.last_error = 0
        self.status = 'starting'
        threading.Thread(target=self._run, daemon=True, name='local-vehicle-verifier').start()

    def set_crop(self, camera, crop):
        from motion_difference import FrameDifferenceMotion
        FrameDifferenceMotion.validate_exclusions([crop])
        with self.condition:
            self.crops[camera] = list(crop)
            self.pending.pop(camera, None)
            self.results.pop(camera, None)
            self.last_submitted.pop(camera, None)
            self.generations[camera] = self.generations.get(camera, 0) + 1

    def crop_revision(self, camera):
        with self.condition:
            return self.generations.get(camera, 0)

    def current_crop(self, camera):
        with self.condition:
            return list(self.crops.get(camera, self.default_crop(camera)))

    def _run(self):
        try:
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(2)
            if not self.model_path.is_file():
                raise FileNotFoundError('Local vehicle model not found')
            model = YOLO(str(self.model_path))
            self.status = 'ready'
            logging.info('Local vehicle verifier ready')
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: bool(self.pending))
                    camera, (frame, timestamp, generation) = self.pending.popitem(last=False)
                    self.processing_camera = camera
                    x, y, w, h = self.crops.get(camera, self.default_crop(camera))
                height, width = frame.shape[:2]
                x1, y1 = int(x*width), int(y*height)
                x2, y2 = max(x1+1, min(width, math.ceil((x+w)*width))), max(y1+1, min(height, math.ceil((y+h)*height)))
                prediction = model.predict(frame[y1:y2, x1:x2], classes=[2, 3, 5, 7], conf=.1,
                                           imgsz=416, device='cpu', verbose=False)[0]
                detections = [{'label': model.names[int(cls)], 'confidence': round(float(conf), 3),
                               'box': [round(float(box[0])+x1, 1), round(float(box[1])+y1, 1),
                                       round(float(box[2])+x1, 1), round(float(box[3])+y1, 1)]}
                              for box, conf, cls in zip(prediction.boxes.xyxy, prediction.boxes.conf, prediction.boxes.cls)]
                with self.condition:
                    self.processing_camera = None
                    if generation == self.generations.get(camera, 0):
                        self.results[camera] = (timestamp, detections, frame if detections else None)
                if detections:
                    logging.info('LOCAL_VEHICLE camera=%s detections=%s', camera, detections)
        except Exception:
            self.status = 'error'
            with self.condition:
                self.processing_camera = None
            logging.exception('Local vehicle verifier stopped')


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

    def configure(self, areas):
        configured = {tuple(area) for area in areas}
        self.previous = {key: sample for key, sample in self.previous.items() if key in configured}
        self.occupied = {key: seen for key, seen in self.occupied.items() if key in configured}

    def update(self, configured_areas, timestamp, details):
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
                 min_free_bytes, fps=10, seconds=20, alert_camera=None, send_alerts=True):
        self.detector, self.camera = detector, camera
        self.alert_camera = alert_camera or camera
        self.send_alerts = send_alerts
        self.output_dir, self.writer_factory = Path(output_dir), writer_factory
        self.status_callback, self.min_free_bytes = status_callback, min_free_bytes
        self.fps, self.seconds = fps, seconds
        self.preroll = preroll
        self.gate = ObjectGate()
        from alert_policy import AlertPolicy
        self.alert_policy = AlertPolicy()
        from weak_motion_vehicle import WeakMotionVehicle
        self.weak_motion_vehicle = WeakMotionVehicle()
        self.last_idle_submit = None
        self.last_motion_event = {}
        self.priority_area_gate = PriorityAreaGate()
        self.vehicle_gate = VehicleDetectionGate()
        self.road_crop_revision = detector.vehicle_crop_revision(camera)
        self.writer = None
        self.end_time = self.next_frame = 0
        self.next_disk_check = 0

    def observe(self, frame, now, motion_active, motion_boxes=None, motion_pair=None, captured_at=None, instant_areas=None, submit_instant=True, *, excluded_areas=()):
        import shutil
        from datetime import datetime
        from motion_preroll import AsyncPreRollWriter
        areas = instant_areas or []
        exclusion_options = {'excluded_areas': excluded_areas} if excluded_areas else {}
        if motion_boxes and instant_areas and submit_instant:
            self.detector.submit(self.camera, frame, now, motion_boxes, motion_pair,
                                 captured_at=captured_at, instant_areas=instant_areas, **exclusion_options)
        elif motion_boxes:
            if captured_at is None:
                self.detector.submit(self.camera, frame, now, motion_boxes, motion_pair, **exclusion_options)
            else:
                self.detector.submit(self.camera, frame, now, motion_boxes, motion_pair,
                                     captured_at=captured_at, **exclusion_options)
        result = self.detector.take(self.camera)
        found = []
        checked = []
        if result is not None and 0 <= now - result[0] <= 8:
            timestamp, _width, detections = result[:3]
            captured = result[3] if len(result) > 3 else None
            crop_result = result[4] if len(result) > 4 else None
            labels = [d[0] for d in detections]
            boxes = [{'label': d[0], 'box': d[1], 'confidence': d[2]} for d in detections]
            decisions = []
            events = self.priority_area_gate.update(areas, timestamp, crop_result or {})
            full = (crop_result or {}).get('full_frame_detections', boxes) if (crop_result or {}).get('full_frame_ran') else []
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
            evidence = self.save_evidence(captured, boxes) if events or (labels and (motion_active or self.writer)) else None
            for event in events:
                logging.info('Alert event camera=%s source=full_frame object=%s reason=%s',
                             self.camera, event['label'], event['reason'])
            checked.append((timestamp, labels, evidence, events, decisions, 'full', [], crop_result))
        has_alert = any(check[3] for check in checked)
        exact_trigger = None
        if has_alert and captured is not None and self.send_alerts:
            import cv2
            trigger_frame = captured if captured.shape == frame.shape else cv2.resize(
                captured, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_AREA)
            exact_trigger = (timestamp, trigger_frame)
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
                    raw = self.writer_factory(path, self.fps, (width, height))
                    self.writer = AsyncPreRollWriter(raw, self.preroll, now, self.fps, exact_trigger=exact_trigger)
                    from motion_clip_metadata import start_metadata
                    start_metadata(self.writer.path)
                    if exact_trigger is not None:
                        from object_alerts import alerts_enabled
                        if alerts_enabled():
                            from cloud_upload import save_alert_frame
                            save_alert_frame(self.writer.path, captured)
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
        if self.writer:
            if now >= self.next_disk_check:
                self.next_disk_check = now + 5
                if shutil.disk_usage(self.output_dir).free < self.min_free_bytes:
                    logging.warning('Object clip stopped: disk reserve reached')
                    self.end_time = min(now, self.end_time)
            while self.next_frame <= min(now, self.end_time):
                self.writer.write(frame)
                self.next_frame += 1/self.fps
            if now >= self.end_time:
                self.close()
        return checked

    def save_evidence(self, frame, detections):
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
                os.replace(temporary, path)
            finally:
                if temporary and os.path.exists(temporary):
                    os.unlink(temporary)
            return name
        except (OSError, ValueError, TypeError, cv2.error):
            logging.exception('Could not save detection frame for %s', self.camera)
            return None

    def close(self):
        if self.writer:
            writer, self.writer = self.writer, None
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
            self.close()
        finally:
            self.detector.remove(self.camera)

    def reset(self):
        self.stop()
        self.gate = ObjectGate()
        self.vehicle_gate = VehicleDetectionGate()
