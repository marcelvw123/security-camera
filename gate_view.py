"""Single-pass inference profile for Camera 3's 960 x 1080 DVR view."""


class GateView:
    def __init__(self, model):
        self.model = model

    def predict(self, frame):
        if frame.shape[:2] != (1080, 960):
            return self.model.predict(frame)

        import cv2
        import numpy as np

        # Mirroring improved recognition on the gate replay. Restore source
        # coordinates before exclusions, tracking, overlays and zone tests.
        source = cv2.flip(frame, 1)
        canvas = np.full((960, 960, 3), 114, dtype=np.uint8)
        cv2.resize(source, (960, 540), dst=canvas[:540], interpolation=cv2.INTER_AREA)
        cv2.resize(source[370:637, 300:620], (960, 400), dst=canvas[560:])
        return restore_boxes(self.model.predict(canvas))


def restore_boxes(predictions):
    from motion_crop import merge_scene_detections

    scene, closeups = [], []
    for item in predictions:
        left, top, right, bottom = item['box']
        if bottom <= 540:
            box = [960-right, 2*top, 960-left, 2*bottom]
            scene.append(dict(item, box=box))
        elif (item['label'] == 'person' and 561 < top and bottom < 959
              and 1 < left and right < 959):
            # Ignore partial people at the crop edges and all seam crossings.
            box = [660-right/3, 370+(top-560)*267/400,
                   660-left/3, 370+(bottom-560)*267/400]
            closeups.append(dict(item, box=box))
    if not closeups:
        return scene
    vehicles = [d for d in scene if d['label'] != 'person']
    people = [d for d in scene if d['label'] == 'person']
    return vehicles + merge_scene_detections(people, closeups, overlap_threshold=.4)
