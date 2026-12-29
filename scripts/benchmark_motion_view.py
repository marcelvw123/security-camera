"""Compare single-pass Arm profiles on the reviewed frames of a shared suite."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time

import cv2
import numpy as np

from app_config import load_dotenv
from motion_difference import FrameDifferenceMotion
from motion_view import MirroredModel, motion_window, predict_motion_view
from replay_object_checks import ARM_MODEL, compare_objects, load_replay_model, replay_labeled_frame
from replay_scenarios_client import load_scenarios
from scripts.replay_alerts import download_fixture, replay_storage


def motion_regions(path, offset, frame, settings):
    if offset is None or offset < 100:
        return []
    command = ['ffmpeg', '-v', 'error', '-ss', f'{(offset-100)/1000:.3f}', '-i', str(path),
               '-map', '0:v:0', '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', 'pipe:1']
    data = subprocess.run(command, capture_output=True, check=True, timeout=30).stdout
    previous = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if previous is None or previous.shape != frame.shape:
        raise ValueError('Unusable preceding frame')
    level = settings.get('sensitivity', 5)
    motion = FrameDifferenceMotion(pixel_threshold=20 if level == 1 else 15,
                                   min_area=1000//level, exclusions=settings.get('exclusions', []))
    motion.observe(previous, 0)
    return motion.observe(frame, .1)


def benchmark(model, frame, regions, labels, ratio):
    mirror = MirroredModel(model)
    height, width = frame.shape[:2]
    aspect = ratio or width/height
    window = motion_window(regions, width, height, round(960/aspect)) if 1.5 <= aspect <= 2.5 else None
    variants = {
        'selective': lambda: predict_motion_view(model, frame, regions, ratio) if window else model.predict(frame),
        'selective_mirror': lambda: predict_motion_view(mirror, frame, regions, ratio) if window else model.predict(frame),
        'native': lambda: model.predict(frame),
        'aspect': lambda: predict_motion_view(model, frame, [], ratio),
        'dynamic': lambda: predict_motion_view(model, frame, regions, ratio),
        'mirrored_dynamic': lambda: predict_motion_view(mirror, frame, regions, ratio),
    }
    scores = {}
    for name, predict in variants.items():
        start = time.perf_counter()
        predictions = predict()
        elapsed = 1000*(time.perf_counter()-start)
        scores[name] = dict(ms=round(elapsed, 2), **compare_objects(labels, predictions),
                            people=compare_objects([l for l in labels if l['class'] == 'person'],
                                                   [p for p in predictions if p['label'] == 'person']))
    return scores


def run(cases, model, wide_cases, fetch):
    for case in cases:
        fixture = case.get('image') or case['clip']
        labels = ([case.get('training_annotation')] if 'image' in case else case.get('training_frames', []))
        labels = [l for l in labels if l and l.get('sha256') == fixture['sha256']]
        if case.get('replay_excluded_reason') or not labels:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fixture'
            fetch(fixture, path)
            for label in labels:
                frames = []
                replay_labeled_frame(path, label, model, lambda _, f: frames.append(f) or [])
                frame = frames[0]
                offset = label.get('offset_ms')
                regions = motion_regions(path, offset, frame, case.get('replay_settings') or {})
                h, w = frame.shape[:2]
                ratio = 16/9 if case['id'] in wide_cases else None
                aspect = ratio or w/h
                window = motion_window(regions, w, h, round(960/aspect)) if 1.5 <= aspect <= 2.5 else None
                yield dict(case=case['id'], offset_ms=offset, display_ratio=ratio, window=window,
                           scores=benchmark(model, frame, regions, label['objects'], ratio))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wide', action='append', default=[], help='Case ID to display as 16:9')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    load_dotenv()
    cv2.setNumThreads(1)
    cases = load_scenarios()['cases']
    url, sas = replay_storage(cases)
    rows = list(run(cases, load_replay_model(ARM_MODEL), args.wide,
                    lambda f, p: download_fixture(url, sas, f, p)))
    args.output.write_text(json.dumps(rows, indent=2))
