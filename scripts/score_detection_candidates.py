"""Compare person detections against reviewed bounding boxes in an offline dataset."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def intersection_over_union(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0


def score_frame(truth, predictions, threshold, iou_threshold):
    remaining = set(range(len(truth)))
    true_positives = false_positives = 0
    for prediction in sorted(predictions, key=lambda box: -box['confidence']):
        if prediction['confidence'] < threshold:
            continue
        candidates = sorted(
            ((intersection_over_union(prediction['xyxy'], truth[i]), i) for i in remaining),
            reverse=True,
        )
        if candidates and candidates[0][0] >= iou_threshold:
            remaining.remove(candidates[0][1])
            true_positives += 1
        else:
            false_positives += 1
    return true_positives, false_positives, len(remaining)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset_dir', type=Path, help='Directory containing reviewed_boxes.json and candidate_predictions.json')
    parser.add_argument('--iou', type=float, default=0.5, help='Minimum box overlap for a match')
    args = parser.parse_args()
    if not 0 < args.iou <= 1:
        parser.error('--iou must be in (0, 1]')
    dataset = args.dataset_dir
    with (dataset / 'reviewed_boxes.json').open() as f:
        reviewed = [frame for frame in json.load(f)['frames'] if frame['status'] == 'visually_reviewed_approximate']
    labels = {frame['file']: frame for frame in reviewed}
    if not labels:
        raise ValueError('No reviewed frames to score')
    if len(labels) != len(reviewed):
        raise ValueError('Duplicate reviewed frame filenames')
    with (dataset / 'candidate_predictions.json').open() as f:
        predictions = json.load(f)
    groups = defaultdict(list)
    for frame in predictions:
        if frame['frame'] in labels:
            groups[(frame['model'], frame['imgsz'], frame['crop'])].append(frame)
    if not groups:
        raise ValueError('No candidate predictions for reviewed frames')
    results = []
    for (model, size, crop), frames in groups.items():
        if len({frame['frame'] for frame in frames}) != len(frames):
            raise ValueError(f'Duplicate frame predictions for {(model, size, crop)}')
        missing = set(labels) - {frame['frame'] for frame in frames}
        if missing:
            raise ValueError(f'Missing {len(missing)} reviewed frames for {(model, size, crop)}')
        for threshold in (0.25, 0.4, 0.55):
            tp = fp = fn = both = two = 0
            for frame in frames:
                truth = [box['xyxy'] for box in labels[frame['frame']]['boxes']]
                matched, false, missed = score_frame(truth, frame['boxes'], threshold, args.iou)
                tp += matched
                fp += false
                fn += missed
                if len(truth) >= 2:
                    two += 1
                    both += matched >= 2
            results.append({'model': model, 'imgsz': size, 'crop': crop, 'confidence': threshold,
                            'frames': len(frames), 'true_positive_boxes': tp, 'false_positive_boxes': fp,
                            'missed_people': fn, 'two_person_frames': two, 'both_people_matched_frames': both})
    output = {'qualification': 'Exploratory results; inspect label provenance and use independent sessions for validation',
              'iou_threshold': args.iou, 'results': results}
    (dataset / 'candidate_scores.json').write_text(json.dumps(output, indent=2) + '\n')
    for result in results:
        print(json.dumps(result))


if __name__ == '__main__':
    main()
