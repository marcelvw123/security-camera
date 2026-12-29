"""Compare one proposed detector view against live results without alert delivery."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import time

import cv2

from arm_detector import Arm960
from motion_view import MotionView
from object_detection import PriorityAreaGate, process_detector_sample, priority_areas_for_sample
from motion_crop import people_in_area

ROOT = Path(__file__).resolve().parents[1]


def available_mib():
    info = Path('/proc/meminfo').read_text()
    return int(info.split('MemAvailable:')[1].split()[0]) / 1024


def confirm(gate, areas, captured, shape, detections):
    effective, overnight = priority_areas_for_sample(areas, captured)
    people = ([[d for d in detections if d['label'] == 'person']] if overnight else
              [people_in_area(detections, shape, a) for a in effective])
    details = dict(captured_at=captured, instant_areas=effective, instant_people_by_area=people)
    return bool(gate.update(areas, datetime.fromisoformat(captured).timestamp(), details))


def compare(frame, record, model, view, gates):
    regions = record['motion_regions']
    areas = record['priority_areas']
    captured = record['captured_at']
    candidate = MotionView(model, regions, view)
    started = time.monotonic()
    _, details = process_detector_sample(candidate, frame, 'motion', regions, captured, areas,
                                         record['excluded_areas'])
    result = dict(captured_at=captured, ms=round(1000*(time.monotonic()-started), 1),
                  view=candidate.metadata)
    for key, gate, detections in zip(('live', 'candidate'), gates,
                                      (record['detections'], details['full_frame_detections'])):
        result[key] = dict(people=[d for d in detections if d['label'] == 'person'],
                           confirmed=confirm(gate, areas, captured, frame.shape, detections))
    return result


def run(args):
    width, height = map(int, args.size.split('x'))
    w, h = map(int, args.display.split(':'))
    if min(width, height, w, h) <= 0 or not 1.5 <= w/h <= 2.5 or not 0 < args.hours <= 24:
        raise ValueError('Invalid size, ratio or duration')
    view = dict(display_ratio=w/h, mirror=args.mirror, source=args.display)
    camera = re.sub(r'[^A-Za-z0-9_-]', '_', args.camera)[:64]
    directory = Path.home() / 'SecurityCamera/analyzed_frames'
    state = Path.home() / '.local/state/securitycamera'
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.umask(0o077)
    cv2.setNumThreads(1)
    start = time.time_ns()
    end = time.monotonic() + args.hours*3600
    report = state / f'shadow-{camera}-{start}.jsonl'
    cursor = f'frame_{start:020d}_'
    gates = (PriorityAreaGate(), PriorityAreaGate())
    model = None
    print(report, flush=True)
    with report.open('x', buffering=1) as log:
        def write(**data):
            log.write(json.dumps(data, allow_nan=False) + '\n')
        write(event='start', camera=args.camera, hours=args.hours, size=args.size, view=view)
        while time.monotonic() < end:
            if available_mib() < (360 if model is None else 128):
                if model is not None:
                    write(event='stopped_low_memory')
                    return
                time.sleep(5)
                continue
            paths = sorted(p for p in directory.glob(f'frame_*_{camera}_*.png') if p.name > cursor)
            if not paths:
                time.sleep(1)
                continue
            if len(paths) > 6:
                write(event='backlog', skipped=len(paths)-6)
                gates = (PriorityAreaGate(), PriorityAreaGate())
                paths = paths[-6:]
            if model is None:
                model = Arm960(ROOT / 'models/yolo26n_arm_960')
            for path in paths:
                if time.monotonic() >= end:
                    break
                cursor = path.name
                try:
                    record = json.loads(path.with_suffix('.json').read_text())
                    frame = cv2.imread(str(path))
                    if (record.get('source_id') != args.camera or record.get('failed') or not record.get('motion_regions') or frame is None
                            or frame.shape[:2] != (height, width)):
                        raise ValueError('Unusable sample')
                    write(frame=cursor, **compare(frame, record, model, view, gates))
                except (ValueError, OSError, KeyError, TypeError, cv2.error) as exc:
                    write(event='skipped', frame=cursor, reason=type(exc).__name__)
                    gates = (PriorityAreaGate(), PriorityAreaGate())
        write(event='complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', required=True)
    parser.add_argument('--size', required=True)
    parser.add_argument('--display', required=True)
    parser.add_argument('--mirror', action='store_true')
    parser.add_argument('--hours', type=float, default=24)
    run(parser.parse_args())
