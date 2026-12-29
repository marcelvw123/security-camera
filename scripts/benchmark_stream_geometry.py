"""Offline CPU comparison with real camera pixels. No alerts, uploads or permanent media."""
import argparse
from fractions import Fraction
from pathlib import Path
import tempfile
import time

import cv2

from detector_geometry import StreamGeometry
from motion_preroll import MotionPreRoll
from security_camera_core import detect_motion, display_motion, emit_preview_frame, motion_sensitivity_config


def benchmark(samples, normalized, count, directory):
    src = samples[0]
    h, w = src.shape[:2]
    key = f'test:554/cam/direct/{w}x{h}'
    profiles = {key: {'display': '16:9'}} if normalized else {}
    geometry = StreamGeometry(profiles, 'rtsp://test', 'cam', 'direct')
    frame = geometry.normalize(src, Fraction(1))
    size = frame.shape[1], frame.shape[0]
    motion = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)
    config = motion_sensitivity_config(5)
    buffer = MotionPreRoll()
    path = str(Path(directory) / 'sample.mp4')
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 20, size)
    if not writer.isOpened():
        raise RuntimeError('MP4 encoder unavailable')
    cpu = time.process_time()
    wall = time.monotonic()
    try:
        for i in range(count):
            source = samples[i % len(samples)]
            frame = geometry.normalize(source, Fraction(1))
            if i % 10 == 0:
                if normalized:
                    display_motion(frame, source.shape, motion, config, [])
                else:
                    detect_motion(frame, motion, config)
            buffer.add(i / 20, frame)
            if i % 3 == 0:
                emit_preview_frame(frame, lambda _: None)
            writer.write(frame)
    finally:
        writer.release()
    elapsed = time.monotonic() - wall
    per_frame = 1000 * (time.process_time() - cpu) / count
    cap = cv2.VideoCapture(path)
    try:
        ok, decoded = cap.read()
        if not ok or decoded.shape != frame.shape:
            raise RuntimeError('Unexpected recorded geometry')
    finally:
        cap.release()
    print(size, 'CPU ms/frame', round(per_frame, 2), 'wall ms/frame', round(1000*elapsed/count, 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--count', type=int, default=40)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    frames = []
    for path in sorted(args.folder.glob('frame_*.png'), reverse=True)[:50]:
        image = cv2.imread(str(path))
        if image is not None and image.shape[:2] == (1080, 960):
            frames.append(image)
        if len(frames) == 4:
            break
    if not frames or args.count < 1:
        parser.error('Need archived 960x1080 samples and a positive count')
    with tempfile.TemporaryDirectory() as directory:
        for corrected in (False, True):
            benchmark(frames, corrected, args.count, directory)
