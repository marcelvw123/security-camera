# Camera 101 CPU detector comparison

See [the live Pi benchmark](PI_BENCHMARK_20261227.md) for the current Nano and Small profiles. The historical benchmark below compares the previous YOLO11n default with a Nano export using the same plain prediction settings.

## Local run on 20 December 2026

ARM64 Mac, Ultralytics 8.4.61, Torch 2.8.0, NCNN and PNNX 20261020.
These figures cannot establish performance or memory headroom on a
Raspberry Pi 5 with 2 GB RAM.

| Detector | FPS | Median predict ms | Inference median / p95 ms | CPU | Peak RSS MiB | Person TP / FP / FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n PyTorch | 17.58 | 55.81 | 53.04 / 60.98 | 295% | 457 | 8 / 9 / 8 | 47.1% | 50% |
| YOLO26n NCNN FP16 | 32.76 | 30.29 | 27.19 / 27.97 | 416% | 441 | 8 / 5 / 8 | 61.5% | 50% |

The input was 30 JPEG frames sampled every four seconds from
`camera_101_validation_20261118T140721Z.mp4`. The capture protocol could
not be verified from the recording metadata. Both runs produced decoded
frame SHA-256 `d3a5780ccf7066b4bdede494244b480f4942b667869659ff46b2767861f222a5`.
Four uncertain frames contributed only to timing. The 26 scored frames
had 16 approximate AI-reviewed person boxes influenced by prior predictions.
Matching uses confidence order and one-to-one IoU ≥ 0.50. A poorly localized
person can count as both a miss and a false positive. This small sample
does not measure vehicle accuracy or alert reliability.

Each process warms up three times and streams one image at a time through
predict_full_frame at imgsz 960 and confidence 0.35 with the live class filter.
Ultralytics chooses input padding and runtime threads per backend.
FP16 describes exported weights. Hardware arithmetic precision is unverified.
This compares two complete detector choices, so differences cannot be
attributed to NCNN alone. FPS includes preprocessing and postprocessing.
Inference timings come from Ultralytics. CPU is process CPU time divided by
prediction wall time (100% per core). RSS is the process lifetime peak.
Network, decoding, motion gating and queue delays are outside the timing.

## Repeating on a 2 GB Pi 5

Export once on the workstation with ncnn and pnnx installed, from the
camera project directory. Skip this step if the export already exists.

```sh
.venv/bin/python -c 'from ultralytics import YOLO; YOLO("models/yolo26n.pt").export(format="ncnn", half=True, imgsz=960, device="cpu")'
```

Use the Pi camera environment with ncnn installed. Copy the complete
`models/yolo26n_ncnn_model` directory and ensure `models/yolo11n.pt` is
present. Keep the validation images and label file private. With the same
relative paths as the workstation, run from the camera project directory.

```sh
YOLO_AUTOINSTALL=false .venv/bin/python scripts/benchmark_ncnn.py \
  ../dataset_work/validation_frames ../dataset_work/validation_reviewed_boxes.json
```

For a fresh RTSP test, record the stream once. Extract the same frames for
both models into one directory. Supply a JSON file with frame_size [width,
height] and a frames array. Each row has file, status and boxes. Mark unclear
frames uncertain. Use an empty boxes array for verified negatives and
label each person with label "person" and xyxy pixel coordinates. Check
available memory first and record background load and thermal throttling
alongside the results.
