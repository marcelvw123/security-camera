"""One-pass scene and motion zoom for wide display formats."""
from arm_detector import VEHICLES
from replay_object_checks import intersection_over_union
from motion_crop import merge_scene_detections, select_motion_crop


def motion_window(regions, width, height, scene_height):
    # Choose the largest local motion, skipping camera-wide lighting changes.
    crop = select_motion_crop(regions, width, height, padding=.25, min_side=1, max_area=.4)
    if not crop:
        return None
    left, top, right, bottom = crop
    space = 960 - scene_height - 20
    # At most 3x magnification. Keep the window stable across small shifts.
    fraction = max(1/3, (right-left)/width, (bottom-top)/height*scene_height/space)
    if fraction > .8:
        return None
    w, h = round(width*fraction), round(height*fraction*space/scene_height)
    def origin(a, b, size, limit):
        grid = max(1, size//6)
        center = round((a+b)/(2*grid))*grid
        return min(limit-size, max(0, min(a, max(b-size, center-size//2))))
    return origin(left, right, w, width), origin(top, bottom, h, height), w, h


def predict_motion_view(model, frame, regions, display_ratio=None):
    """Pass the display ratio only for sources known to have non-square pixels."""
    height, width = frame.shape[:2]
    ratio = display_ratio if display_ratio is not None else width/height
    if not 1.5 <= ratio <= 2.5:
        return model.predict(frame)
    scene_height = round(960/ratio)
    window = motion_window(regions, width, height, scene_height)
    if window is None and display_ratio is None:
        return model.predict(frame)
    return _predict(model, frame, scene_height, window)


def build_canvas(frame, scene_height, window):
    """Build the same image for inference and on-demand archive inspection."""
    import cv2
    import numpy as np

    scene = cv2.resize(frame, (960, scene_height), interpolation=cv2.INTER_AREA)
    start = scene_height + 20
    if window:
        x, y, w, h = window
        canvas = np.full((960, 960, 3), 114, np.uint8)
        canvas[:scene_height] = scene
        cv2.resize(frame[y:y+h, x:x+w], (960, 960-start), dst=canvas[start:])
    else:
        canvas = scene
    return canvas


def _predict(model, frame, scene_height, window):
    height, width = frame.shape[:2]
    canvas = build_canvas(frame, scene_height, window)
    start = scene_height + 20
    if window:
        x, y, w, h = window
    full, zoom = [], []
    for item in model.predict(canvas):
        l, t, r, b = item['box']
        if 0 <= l < r <= 960 and 0 <= t < b <= scene_height:
            box = [l*width/960, t*height/scene_height, r*width/960, b*height/scene_height]
            full.append(dict(item, box=box))
        elif (window and (item['label'] == 'person' or item['label'] in VEHICLES)
              and 1 < l < r < 959
              and start+1 < t < b < 959):
            box = [x+l*w/960, y+(t-start)*h/(960-start),
                   x+r*w/960, y+(b-start)*h/(960-start)]
            zoom.append(dict(item, box=box))
    if not zoom:
        return full
    people = [d for d in full if d['label'] == 'person']
    closeups = [d for d in zoom if d['label'] == 'person']
    others = [d for d in full if d['label'] != 'person']
    # Match each vehicle across views once. Nearby cars in the same view
    # have already passed the model's own duplicate suppression.
    unmatched = {i: d for i, d in enumerate(others) if d['label'] in VEHICLES}
    for vehicle in sorted((d for d in zoom if d['label'] in VEHICLES),
                          key=lambda d: d['confidence'], reverse=True):
        overlap, index = max(((intersection_over_union(vehicle['box'], d['box']), i)
                              for i, d in unmatched.items()), default=(0, None))
        if overlap >= .4:
            original = unmatched.pop(index)
            if vehicle['confidence'] > original['confidence']:
                others[index] = vehicle
        else:
            others.append(vehicle)
    if closeups:
        people = merge_scene_detections(people, closeups, overlap_threshold=.4)
    return others + people


class MirroredModel:
    """Mirror only the model input, then unmirror predictions."""
    def __init__(self, model):
        self.model = model

    def predict(self, frame):
        import cv2
        width = frame.shape[1]
        result = []
        for item in self.model.predict(cv2.flip(frame, 1)):
            left, top, right, bottom = item['box']
            result.append(dict(item, box=[width-right, top, width-left, bottom]))
        return result


class MotionView:
    """A sample-local adapter. A shared model never holds per-camera settings."""
    def __init__(self, model, regions, view):
        self.model = model
        self.regions = regions
        self.view = view
        self.metadata = {'mode': 'native'}

    def window(self, frame):
        ratio = self.view['display_ratio']
        if 1.5 <= ratio <= 2.5:
            return motion_window(self.regions, frame.shape[1], frame.shape[0], round(960 / ratio))
        return None

    def predict(self, frame):
        ratio = self.view['display_ratio']
        window = self.window(frame)
        scene_height = round(960/ratio)
        if window is None:
            return self.model.predict(frame)
        self.metadata = dict(self.view, mode='motion_zoom', window_xywh=window,
                             scene_height=scene_height, canvas_size=960)
        if self.view.get('display_size', frame.shape[1::-1]) != frame.shape[1::-1]:
            self.metadata['window_space'] = 'decoded'
        predictor = MirroredModel(self.model) if self.view['mirror'] else self.model
        return _predict(predictor, frame, scene_height, window)
