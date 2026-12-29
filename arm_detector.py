"""Arm YOLO26n detection shared by the Pi and replay runner."""

import inspect
import logging

VEHICLES = {'car', 'motorcycle', 'bus', 'truck'}


class Arm960:
    def __init__(self, path, *, runtime=None):
        import cv2
        import numpy as np
        from arm_yolo26n import DetectorConfig, Yolo26Detector

        self.contrast = cv2.createCLAHE(clipLimit=3, tileGridSize=(8, 8))
        options = {'runtime': runtime} if runtime is not None else {}
        self.detector = Yolo26Detector(model=path, config=DetectorConfig(confidence=.35, multi_label=False), **options)
        self.preview_enabled = False
        self.on_input = None
        self.last_input = None
        try:
            self._can_preview = (hasattr(self.detector, '_input_tensor') and
                                 'on_frame_consumed' in inspect.signature(self.detector.detect).parameters)
        except (TypeError, ValueError):
            self._can_preview = False
        self.predict(np.zeros((960, 960, 3), dtype=np.uint8))

    def _capture_input(self):
        # The runtime reuses its normalized RGB buffer. Copy before execute().
        import cv2
        try:
            tensor = self.detector._input_tensor
            if tensor.shape != (1, 3, 960, 960):
                raise ValueError('Unexpected Arm input shape')
            self.last_input = cv2.merge([cv2.convertScaleAbs(channel, alpha=255)
                                         for channel in tensor[0, ::-1]])
            if self.on_input is not None:
                self.on_input(self.last_input)
        except Exception:
            self._can_preview = False
            logging.exception('Disabling Arm input preview, continuing inference')

    def predict(self, frame):
        import cv2
        from replay_object_checks import merge_vehicle_predictions

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self.contrast.apply(lab[:, :, 0])
        self.last_input = None
        options = {}
        if self.preview_enabled and self._can_preview:
            options['on_frame_consumed'] = self._capture_input
        result = self.detector.detect(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), pixel_format='BGR', **options)
        return merge_vehicle_predictions([
            {'label': d.class_name, 'box': list(map(float, d.box)), 'confidence': float(d.confidence)}
            for d in result.detections if d.class_name in VEHICLES or d.class_name == 'person'
        ])
