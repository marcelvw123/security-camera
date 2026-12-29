"""Evaluate human-labeled objects on exact replay images and selected clip frames."""
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import subprocess


MODEL_ROOT = Path(__file__).resolve().parent / 'models'
DEFAULT_MODEL = 'yolo26n-ncnn'
ARM_MODEL = 'yolo26n-arm-960'
ARM_ENV = MODEL_ROOT.parent / '.venv-arm960'
ARM_LIBRARY = ARM_ENV / 'lib/libarm-yolo26n.dylib'
ARM_PYTHON = ARM_ENV / 'bin/python'
# Label, weights, inference size, confidence cutoff, and optional CLAHE clip limit.
REPLAY_MODELS = {
    DEFAULT_MODEL: ('YOLO26n NCNN', 'yolo26n_ncnn_model', 960, .35, 3),
    ARM_MODEL: ('YOLO26n Arm 960', 'yolo26n_arm_960', 960, .35, 3),
    'yolo26s-ncnn': ('YOLO26s NCNN', 'yolo26s_ncnn_model', 960, .15, 3),
    'yolo26s': ('YOLO26s PyTorch', 'yolo26s.pt', 960, .15, 3),
    'yolo26n': ('YOLO26n', 'yolo26n.pt', 640, .30, 0),
    'yolo26m': ('YOLO26m', 'yolo26m.pt', 640, .25, 0),
    'yolo26l': ('YOLO26l', 'yolo26l.pt', 1280, .25, 3),
    'yolo26x': ('YOLO26x', 'yolo26x.pt', 960, .15, 3),
    'yolo11n': ('YOLO11n', 'yolo11n.pt', 960, .35, 0),
    'yolo11s': ('YOLO11s', 'yolo11s.pt', 960, .15, 3),
    'yolo11m': ('YOLO11m', 'yolo11m.pt', 960, .15, 0),
    'yolov8n': ('YOLOv8n', 'yolov8n.pt', 960, .15, 3),
    'yolov8s': ('YOLOv8s', 'yolov8s.pt', 640, .15, 0),
    'yolov10s': ('YOLOv10s', 'yolov10s.pt', 640, .15, 0),
    'yolo12s': ('YOLO12s', 'yolo12s.pt', 640, .15, 0),
    'rtdetr-l': ('RT-DETR-L', 'rtdetr-l.pt', 640, .50, 0),
    'rtdetr-x': ('RT-DETR-X', 'rtdetr-x.pt', 640, .55, 3),
}


NCNN_PROFILES = {profile[1]: key for key, profile in REPLAY_MODELS.items() if key.endswith('-ncnn')}


def model_available(path):
    if path.name in NCNN_PROFILES:
        return all((path / name).is_file() for name in ('metadata.yaml', 'model.ncnn.param', 'model.ncnn.bin'))
    return path.is_file()


def arm_model_path():
    root = ARM_ENV if sys.platform == 'darwin' else MODEL_ROOT
    return root / REPLAY_MODELS[ARM_MODEL][1]


def arm_available():
    path = arm_model_path()
    try:
        manifest = json.loads((path / 'manifest.json').read_text())
        if manifest['model']['input_shape'] != [1, 3, 960, 960]:
            return False
        if (path / 'model.bin').stat().st_size != manifest['artifact']['bytes']:
            return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if sys.platform == 'darwin':
        return ARM_PYTHON.is_file() and ARM_LIBRARY.is_file() and any(
            (ARM_ENV / 'lib').glob('python*/site-packages/arm_yolo26n/__init__.py'))
    return sys.platform == 'linux' and find_spec('arm_yolo26n') is not None


def available_replay_models():
    return {key: profile for key, profile in REPLAY_MODELS.items()
            if (arm_available() if key == ARM_MODEL else model_available(MODEL_ROOT / profile[1]))}


def default_replay_model(models):
    if DEFAULT_MODEL in models:
        return DEFAULT_MODEL
    if 'yolo26s-ncnn' in models:
        return 'yolo26s-ncnn'
    return 'yolo11n' if 'yolo11n' in models else next(iter(models), None)


def load_replay_model(key):
    if key == ARM_MODEL:
        # Replay must fail explicitly if Arm cannot load. A fallback would mislabel results.
        from arm_detector import Arm960
        return Arm960(arm_model_path(), runtime=ARM_LIBRARY if sys.platform == 'darwin' else None)
    from ultralytics import RTDETR, YOLO

    path = str(MODEL_ROOT / REPLAY_MODELS[key][1])
    return RTDETR(path) if key.startswith('rtdetr-') else YOLO(path, task='detect')


def intersection_over_union(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0


def replay_class(label):
    return 'vehicle' if label in {'car', 'truck'} else label


def merge_vehicle_predictions(predictions):
    retained = []
    for prediction in sorted(predictions, key=lambda item: -item['confidence']):
        if replay_class(prediction['label']) == 'vehicle' and any(
            replay_class(item['label']) == 'vehicle'
            and intersection_over_union(item['box'], prediction['box']) >= .7
            for item in retained
        ):
            continue
        retained.append(prediction)
    return retained


def predict_replay(model, frame, key=DEFAULT_MODEL):
    import cv2

    if key == ARM_MODEL:
        return model.predict(frame)
    _, _, size, confidence, contrast = REPLAY_MODELS[key]
    if contrast:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=contrast, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    result = model.predict(frame, classes=[0, 2, 3, 5, 7], conf=confidence,
                           imgsz=size, rect=False, device='cpu', verbose=False)[0]
    return merge_vehicle_predictions([
        {'label': model.names[int(cls)], 'box': [float(value) for value in box],
         'confidence': float(confidence)}
        for box, confidence, cls in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls)
    ])


def predict_yolo26s_replay(model, frame):
    return predict_replay(model, frame, 'yolo26s-ncnn')


def compare_objects(labels, predictions):
    """Match boxes one to one at 0.30 IoU."""
    candidates = [
        sorted((i for i, detected in enumerate(predictions)
                if replay_class(label['class']) == replay_class(detected['label'])
                and intersection_over_union(label['box'], detected['box']) >= .30),
               key=lambda i: intersection_over_union(label['box'], predictions[i]['box']), reverse=True)
        for label in labels
    ]
    matched = {}

    def assign(label_index, visited):
        for hit in candidates[label_index]:
            if hit in visited:
                continue
            visited.add(hit)
            if hit not in matched or assign(matched[hit], visited):
                matched[hit] = label_index
                return True
        return False

    for i in range(len(labels)):
        assign(i, set())
    return {'expected': len(labels), 'detected': len(predictions), 'matched': len(matched),
            'missed': len(labels) - len(matched), 'extra': len(predictions) - len(matched)}


def replay_labeled_frame(path, label, model, predict):
    import cv2
    import numpy as np
    offset = label.get('offset_ms')
    if offset is None:
        frame = cv2.imread(str(path))
    else:
        command = ['ffmpeg', '-v', 'error', '-ss', f'{offset / 1000:.3f}', '-i', str(path),
                   '-map', '0:v:0', '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', 'pipe:1']
        png = subprocess.run(command, check=True, capture_output=True, timeout=30).stdout
        frame = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR) if png else None
    if frame is None or frame.shape[:2] != (label['height'], label['width']):
        raise ValueError('Fixture does not match the labeled frame dimensions')
    predictions = predict(model, frame)
    return {'offset_ms': offset, 'predictions': predictions,
            **compare_objects(label['objects'], predictions)}
