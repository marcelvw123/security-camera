"""Compare diagnostic box-count rules offline; results are not security alerts.

The input JSON must contain frames with clip_seconds and boxes (xyxy, confidence).
It records candidate timestamps only; the caller must compare them against
independent event labels. It never opens a stream or sends network requests.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnostic_scenarios import distinct_boxes


def replay(frames, *, mode='consecutive', confidence=.25, confirmations=2,
           window_seconds=8, cooldown_seconds=60):
    if mode not in ('consecutive', 'window') or confirmations < 1:
        raise ValueError('Invalid mode or confirmations')
    if not 0 <= confidence <= 1 or window_seconds <= 0 or cooldown_seconds < 0:
        raise ValueError('Invalid confidence or timing settings')
    previous = None
    streak = 0
    positives = deque()
    last_event = None
    events = []
    for frame in frames:
        timestamp = float(frame['clip_seconds'])
        if timestamp < 0 or previous is not None and timestamp <= previous:
            raise ValueError('Frames must have strictly increasing nonnegative times')
        boxes = [b for b in frame['boxes'] if float(b['confidence']) >= confidence]
        positive = len(distinct_boxes(boxes)) >= 2
        gap = None if previous is None else timestamp - previous
        previous = timestamp
        while positives and timestamp - positives[0] > window_seconds:
            positives.popleft()
        if mode == 'consecutive':
            streak = (streak + 1 if gap is not None and gap <= window_seconds else 1) if positive else 0
            evidence = streak
        else:
            if positive:
                positives.append(timestamp)
            evidence = len(positives)
        if positive and evidence >= confirmations and (last_event is None or timestamp-last_event >= cooldown_seconds):
            events.append({'clip_seconds': timestamp, 'positive_samples': evidence})
            last_event = timestamp
            streak = 0
            positives.clear()
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--window-seconds', type=float, default=8)
    parser.add_argument('--cooldown-seconds', type=float, default=60)
    parser.add_argument('--confirmations', type=int, default=2)
    args = parser.parse_args()
    with args.predictions.open() as f:
        predictions = json.load(f)
    frames = predictions['frames']
    for mode in ('consecutive', 'window'):
        events = replay(frames, mode=mode, confidence=args.confidence,
                        confirmations=args.confirmations, window_seconds=args.window_seconds,
                        cooldown_seconds=args.cooldown_seconds)
        print(json.dumps({'rule': mode, 'frames': len(frames), 'events': events,
                          'diagnostic_only': True}))


if __name__ == '__main__':
    main()
