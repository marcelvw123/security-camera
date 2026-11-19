"""Optional, non-alerting live person-detection telemetry for camera evaluation."""
import logging
import threading
from itertools import count

from shadow_inference import ShadowInferenceWorker


class ShadowMonitor:
    """One bounded detector shared by registered camera streams in this process."""

    def __init__(self, model_loader, class_ids_for, confidence, image_size,
                 interval_seconds, max_age_seconds, max_cameras=4, candidate_observer=None, candidate_frame_sink=None,
                 rule_observer=None, vehicle_confidence=None):
        self._model_loader = model_loader
        self._class_ids_for = class_ids_for
        self._confidence = confidence
        self._vehicle_confidence = confidence if vehicle_confidence is None else vehicle_confidence
        if not 0 <= self._vehicle_confidence <= 1:
            raise ValueError('invalid vehicle confidence')
        self._image_size = image_size
        self.interval_seconds = interval_seconds
        self._candidate_observer = candidate_observer
        self._candidate_frame_sink = candidate_frame_sink
        self._rule_observer = rule_observer
        self._counter = count(1)
        self._labels = {}
        self._callbacks = {}
        self._lock = threading.Lock()
        self._worker = ShadowInferenceWorker(self._make_infer, self._on_result,
                                             max_cameras=max_cameras, max_frame_age=max_age_seconds)

    def _make_infer(self):
        model = self._model_loader()
        classes = {'person', 'car', 'truck', 'bus', 'motorcycle'} if self._rule_observer else {'person'}
        class_ids = self._class_ids_for(model, classes)
        if not class_ids:
            raise ValueError('Shadow model has no person class')

        def infer(frame):
            minimum = min(self._confidence, self._vehicle_confidence) if self._rule_observer else self._confidence
            result = model(frame, classes=class_ids, conf=minimum,
                           imgsz=self._image_size, verbose=False)[0]
            boxes = []
            for box in result.boxes:
                confidence = float(box.conf[0])
                item = {'confidence': round(confidence, 3),
                        'xyxy': [round(float(value), 1) for value in box.xyxy[0]]}
                if self._rule_observer:
                    item['class_name'] = model.names[int(box.cls[0])]
                    cutoff = self._confidence if item['class_name'] == 'person' else self._vehicle_confidence
                    if confidence < cutoff:
                        continue
                boxes.append(item)
            return boxes
        return infer

    def register(self, label, on_detection=None):
        camera_id = f'shadow-{next(self._counter)}'
        with self._lock:
            self._labels[camera_id] = label
            if on_detection is not None:
                self._callbacks[camera_id] = on_detection
        if not self._worker.register(camera_id):
            with self._lock:
                self._labels.pop(camera_id, None)
                self._callbacks.pop(camera_id, None)
            logging.warning('Shadow camera registration failed for %s', label)
            return None
        logging.info('Shadow camera registered: camera=%s id=%s; diagnostics only', label, camera_id)
        return camera_id

    def submit(self, camera_id, frame, captured_at=None):
        return self._worker.submit(camera_id, frame, captured_at=captured_at)

    def failed(self):
        return self._worker.metrics()['failed']

    def unregister(self, camera_id):
        metrics = self._worker.metrics()
        self._worker.unregister(camera_id)
        with self._lock:
            label = self._labels.pop(camera_id, camera_id)
            self._callbacks.pop(camera_id, None)
        if self._candidate_observer:
            self._candidate_observer.unregister(label, 'pi', camera_key=camera_id)
        if self._rule_observer:
            self._rule_observer.unregister(camera_id)
        logging.info('Shadow camera stopped: camera=%s metrics=%s', label, metrics.get('cameras', {}).get(camera_id))

    def _on_result(self, result):
        with self._lock:
            label = self._labels.get(result.camera_id)
            callback = self._callbacks.get(result.camera_id)
        if label is None:
            return
        if result.error:
            logging.warning('Shadow inference failed: camera=%s error=%s', label, result.error)
            return
        person_boxes = [box for box in result.detections if box.get('class_name', 'person') == 'person']
        logging.info('SHADOW_PERSON_DETECTION camera=%s captured_monotonic=%.3f age_seconds=%.3f persons=%s vehicles=%s boxes=%s',
                     label, result.captured_at, result.completed_at-result.captured_at,
                     len(person_boxes), len(result.detections) - len(person_boxes), result.detections)
        if self._candidate_observer:
            candidate = self._candidate_observer.observe(label, 'pi', result.captured_at, person_boxes, camera_key=result.camera_id)
            if candidate and self._candidate_frame_sink:
                self._candidate_frame_sink(candidate, result.frame, person_boxes)
        if self._rule_observer:
            self._rule_observer.observe(label, result.camera_id, result.captured_at, result.detections, result.frame)
        if callback:
            callback(result.frame, result.captured_at, person_boxes)

    def close(self, timeout=2.0):
        return self._worker.close(timeout=timeout)
