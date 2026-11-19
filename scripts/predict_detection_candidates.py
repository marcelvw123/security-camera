"""Run candidate person detectors on a reviewed offline frame set.

The dataset directory must contain reviewed_boxes.json (with a frames list) and
review_frames/<frame filename>. Results are intended for score_detection_candidates.py.
This tool never opens a live stream or sends alerts.
"""
import argparse
import hashlib
import json
from pathlib import Path


def parse_crop(value):
    try:
        crop = tuple(int(part) for part in value.split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Crop must be x1,y1,x2,y2 integers') from exc
    if len(crop) != 4 or min(crop) < 0 or crop[2] <= crop[0] or crop[3] <= crop[1]:
        raise argparse.ArgumentTypeError('Crop must be x1,y1,x2,y2 with positive area')
    return crop


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset_dir', type=Path)
    parser.add_argument('--model', type=Path, required=True, action='append', help='Local model file; repeat for multiple models')
    parser.add_argument('--imgsz', type=int, required=True, action='append', help='Inference size; repeat for multiple sizes')
    parser.add_argument('--crop', type=parse_crop, help='Optional additional candidate crop x1,y1,x2,y2 in source pixels')
    parser.add_argument('--confidence-floor', type=float, default=0.15, help='Minimum predicted confidence to preserve')
    parser.add_argument('--output', type=Path, help='Output JSON (default dataset_dir/candidate_predictions.json)')
    parser.add_argument('--device', default='cpu', help='Ultralytics inference device (default: cpu)')
    args = parser.parse_args()
    if not 0 <= args.confidence_floor <= 0.25:
        parser.error('--confidence-floor must be between 0 and 0.25 to support the standard scoring thresholds')
    if any(size <= 0 for size in args.imgsz) or len(set(args.imgsz)) != len(args.imgsz):
        parser.error('--imgsz values must be positive and distinct')
    if any(not model.is_file() for model in args.model):
        parser.error('Every --model must be an existing local file')
    if len({model.name for model in args.model}) != len(args.model):
        parser.error('Model filenames must be distinct')
    import cv2
    import ultralytics
    from ultralytics import YOLO

    root = args.dataset_dir.resolve()
    frames_root = (root / 'review_frames').resolve()
    with (root / 'reviewed_boxes.json').open() as f:
        frames = json.load(f)['frames']
    if not frames:
        raise ValueError('No input frames')
    filenames = [frame['file'] for frame in frames]
    if len(set(filenames)) != len(filenames):
        raise ValueError('Duplicate frame filenames')
    images = []
    for name in filenames:
        path = (frames_root / name).resolve()
        if not path.is_relative_to(frames_root):
            raise ValueError(f'Frame path outside review_frames: {name}')
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Could not read frame: {name}')
        if args.crop and (args.crop[2] > image.shape[1] or args.crop[3] > image.shape[0]):
            raise ValueError(f'Crop exceeds frame dimensions: {name}')
        images.append((name, path))

    candidates = []
    metadata = {'device': args.device, 'confidence_floor': args.confidence_floor,
                'ultralytics_version': ultralytics.__version__, 'opencv_version': cv2.__version__,
                'models': {str(m): file_sha256(m) for m in args.model}, 'imgsz': args.imgsz,
                'crop': args.crop, 'dataset_frames': len(images)}
    for model_path in args.model:
        model = YOLO(str(model_path))
        names = model.names.items() if hasattr(model.names, 'items') else enumerate(model.names)
        person_ids = [int(index) for index, name in names if str(name).strip().lower() == 'person']
        if not person_ids:
            raise ValueError(f'Model {model_path.name} has no person class')
        for size in args.imgsz:
            for crop in ([None, args.crop] if args.crop else [None]):
                crop_name = f'x{crop[0]}-{crop[2]}_y{crop[1]}-{crop[3]}' if crop else 'full'
                for name, path in images:
                    image = cv2.imread(str(path))
                    if image is None:
                        raise ValueError(f'Could not read frame: {name}')
                    x, y = (crop[0], crop[1]) if crop else (0, 0)
                    source = image[y:crop[3], x:crop[2]] if crop else image
                    result = model(source, conf=args.confidence_floor, imgsz=size, classes=person_ids,
                                   device=args.device, verbose=False)[0]
                    boxes = []
                    for box in result.boxes:
                        x1, y1, x2, y2 = map(float, box.xyxy[0])
                        boxes.append({'xyxy': [round(x1+x, 2), round(y1+y, 2), round(x2+x, 2), round(y2+y, 2)],
                                      'confidence': round(float(box.conf[0]), 6)})
                    candidates.append({'model': model_path.name, 'imgsz': size, 'crop': crop_name,
                                       'frame': name, 'boxes': boxes})
                print(f'{model_path.name} imgsz={size} crop={crop_name}: {len(images)} frames', flush=True)
    target = args.output or root / 'candidate_predictions.json'
    target.write_text(json.dumps(candidates, indent=2) + '\n')
    target.with_suffix('.metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Saved predictions to {target}')


if __name__ == '__main__':
    main()
