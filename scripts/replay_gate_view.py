"""Offline Camera 3 check. No network, recordings or notifications."""
import argparse
import json
import time

import cv2
import numpy as np

from gate_view import GateView
from motion_difference import FrameDifferenceMotion
from object_detection import PriorityAreaGate, process_detector_sample
from replay_object_checks import ARM_MODEL, load_replay_model

EXCLUSIONS = [[.003375358692519863, .003513009111867384, .99662464130748, .33256486259011236]]
CAPTURE = '2026-12-28T21:56:42+02:00'  # Hold the daytime policy constant.


def confirmations(samples, areas, interval, motion_only):
    results = []
    for start in range(interval):
        gate = PriorityAreaGate()
        due = start
        events = []
        for n, (motion, details) in enumerate(samples):
            if n < due or (motion_only and not motion):
                continue
            due = n + interval
            if gate.update(areas, n / 10, details):
                events.append(n)
        results.append(events)
    return results


def replay(path, model, top):
    video = cv2.VideoCapture(path)
    if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS) - 10) > .01:
        raise ValueError('Expected a readable 10 fps Camera 3 clip')
    areas = [[.4342861836701166, top/1080, .1366847379663, 1-top/1080]]
    motion = FrameDifferenceMotion(pixel_threshold=15, min_area=1000//7, exclusions=EXCLUSIONS)
    samples, durations = [], []
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if frame.shape[:2] != (1080, 960):
                raise ValueError('Expected 960 x 1080 DVR frames')
            regions = motion.observe(frame, len(samples)/10)
            # Score every frame once, then simulate different submission schedules.
            start = time.perf_counter()
            _, details = process_detector_sample(model, frame, 'motion', regions or [(0, 0, 960, 1080)],
                                                 CAPTURE, areas, EXCLUSIONS)
            durations.append(1000*(time.perf_counter()-start))
            samples.append((bool(regions), details))
    finally:
        video.release()
    if not samples:
        raise ValueError('No frames decoded')
    return dict(frames=len(samples), median_ms=float(np.median(durations)),
                in_zone=[i for i, (_, d) in enumerate(samples) if d['instant_people_by_area'][0]],
                confirmations={f'{mode}_{period/10}s': confirmations(samples, areas, period, mode == 'motion')
                               for mode in ('regular', 'motion') for period in (5, 10)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clips', nargs='+')
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--top', type=float, default=495)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    detector = load_replay_model(ARM_MODEL)
    if not args.native:
        detector = GateView(detector)
    for clip in args.clips:
        print(json.dumps({clip: replay(clip, detector, args.top)}), flush=True)
