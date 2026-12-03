"""Compare CPU thread counts for the live full-frame detector on saved camera images."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from object_detection import predict_full_frame


def same_detections(expected, actual):
    if len(expected) != len(actual):
        return False
    remaining = actual.copy()
    for detection in expected:
        for index, other in enumerate(remaining):
            if (detection['label'] == other['label']
                    and abs(detection['confidence'] - other['confidence']) <= .001
                    and np.allclose(detection['box'], other['box'], atol=1, rtol=0)):
                remaining.pop(index)
                break
        else:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='+', type=Path)
    parser.add_argument('--model', default='models/yolo11n.pt', type=Path)
    parser.add_argument('--passes', type=int, default=10)
    parser.add_argument('--threads', nargs='+', type=int, default=[1, 2, 3])
    args = parser.parse_args()
    if args.passes < 1 or min(args.threads) < 1 or not args.model.is_file():
        parser.error('Supply an existing model and positive pass and thread counts')
    frames = [cv2.imread(str(path)) for path in args.images]
    if any(frame is None for frame in frames):
        parser.error('Could not read a supplied image')
    torch.set_num_threads(2)  # Match SharedObjectDetector before predictor initialization.
    model = YOLO(str(args.model))
    reference = [predict_full_frame(model, frame) for frame in frames]
    print(f'Live predictor default: {torch.get_num_threads()} CPU threads', flush=True)
    for threads in args.threads:
        torch.set_num_threads(threads)
        for frame in frames:
            predict_full_frame(model, frame)
        durations = []
        matches = True
        for _ in range(args.passes):
            for frame, expected in zip(frames, reference):
                start = perf_counter()
                actual = predict_full_frame(model, frame)
                durations.append((perf_counter() - start) * 1000)
                matches &= same_detections(expected, actual)
        print(f'{threads} threads: median {median(durations):.1f} ms, '
              f'p95 {np.percentile(durations, 95):.1f} ms, '
              f'detections match baseline: {matches}', flush=True)


if __name__ == '__main__':
    main()
