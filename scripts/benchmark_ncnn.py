"""Compare isolated CPU detectors on identical labeled camera frames."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def score(boxes, detections):
    from replay_object_checks import intersection_over_union

    remaining = [b['xyxy'] for b in boxes if b['label'] == 'person']
    hits = extras = 0
    for det in sorted(detections, key=lambda d: -d['confidence']):
        if det['label'] != 'person':
            continue
        overlaps = [intersection_over_union(box, det['box']) for box in remaining]
        if max(overlaps, default=0) >= .5:
            remaining.pop(overlaps.index(max(overlaps)))
            hits += 1
        else:
            extras += 1
    return hits, extras, len(remaining)


def measure(args):
    import cv2
    import torch
    import yaml
    from ultralytics import YOLO
    from object_detection import predict_full_frame

    path = args.model
    if path.is_dir():
        meta = yaml.safe_load((path / 'metadata.yaml').read_text())
        if meta['imgsz'] != [960, 960] or not meta['args']['half']:
            raise ValueError('Expected a 960px FP16 NCNN export')
    elif not path.is_file():
        raise FileNotFoundError(path)
    torch.set_num_threads(2)
    model = YOLO(str(path), task='detect')
    data = json.loads(args.labels.read_text())
    frames = data['frames']
    digest = hashlib.sha256()
    durations, inference = [], []
    cpu = 0
    tp = fp = fn = reviewed = 0
    for i, row in enumerate(frames):
        frame = cv2.imread(str(args.frames / row['file']))
        if frame is None or list(frame.shape[1::-1]) != data['frame_size']:
            raise ValueError(row['file'])
        digest.update(frame)
        if i == 0:
            for _ in range(3):
                predict_full_frame(model, frame)
        start_cpu = time.process_time()
        start = time.perf_counter()
        predictions = predict_full_frame(model, frame)
        durations.append(time.perf_counter() - start)
        cpu += time.process_time() - start_cpu
        inference.append(model.predictor.results[0].speed['inference'])
        if row['status'] == 'uncertain':
            continue
        reviewed += 1
        hits, extras, missed = score(row['boxes'], predictions)
        tp += hits
        fp += extras
        fn += missed
    elapsed = sum(durations)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(model=path.name, frames=len(frames), sha256=digest.hexdigest(),
                fps=len(frames) / elapsed, median_predict_ms=1000 * statistics.median(durations),
                median_inference_ms=statistics.median(inference),
                p95_inference_ms=sorted(inference)[math.ceil(.95 * len(inference)) - 1],
                cpu_percent=100 * cpu / elapsed,
                peak_rss_mib=peak / (1048576 if sys.platform == 'darwin' else 1024),
                scored_frames=reviewed, person_tp=tp, person_fp=fp, person_fn=fn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', type=Path)
    parser.add_argument('labels', type=Path)
    parser.add_argument('--model', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.model:
        print(json.dumps(measure(args)))
        return
    results = []
    for name in ('yolo11n.pt', 'yolo26n_ncnn_model'):
        output = subprocess.check_output([sys.executable, __file__, args.frames, args.labels,
                                          '--model', ROOT / 'models' / name], text=True)
        results.append(json.loads(output.splitlines()[-1]))
    if results[0]['sha256'] != results[1]['sha256']:
        raise RuntimeError('Decoded frames changed between runs')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
