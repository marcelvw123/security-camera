"""Evaluate human-labeled objects on exact replay images and selected clip frames."""
import subprocess


def intersection_over_union(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0


def compare_objects(labels, predictions):
    """Match boxes one to one by class at 0.5 IoU."""
    candidates = [
        sorted((i for i, detected in enumerate(predictions)
                if label['class'] == detected['label']
                and intersection_over_union(label['box'], detected['box']) >= .5),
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
    return {'offset_ms': offset, **compare_objects(label['objects'], predictions)}
