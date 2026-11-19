# Offline person-detector comparison

Use separately recorded, reviewed sessions to compare detector candidates. Do not
train or tune on the final test session. Labels should be checked by a person
before they are treated as ground truth; uncertain frames are excluded.

A dataset directory has this structure:

```
reviewed_boxes.json
review_frames/
  frame_001.jpg
  ...
```

The label JSON has a `frames` array. Each frame has `file`, `status`, and
`boxes`; each person box has `xyxy: [left, top, right, bottom]` in source-image
pixels. The scorer currently includes only the status
`visually_reviewed_approximate` and excludes all other statuses. Use an empty
`boxes` list for reviewed images with no visible people. Store metadata and label
provenance with the dataset; do not put private camera images into the repository.

Run in the app's Python environment, with local model weights:

```sh
python scripts/predict_detection_candidates.py /path/to/dataset \
  --model models/yolo11n.pt --imgsz 640 --imgsz 960 \
  --crop 400,500,840,1080
python scripts/score_detection_candidates.py /path/to/dataset
```

The crop is an optional candidate in addition to the full frame and uses pixel
coordinates in the source. Cropping can miss people outside that area; select it
on training/development footage and evaluate it on an independent session.
The prediction step writes `candidate_predictions.json` and a metadata file
containing model hashes, runtime versions and settings. The scoring step writes
`candidate_scores.json` for confidence thresholds 0.25, 0.4 and 0.55.
Predictions are matched one-to-one to labeled boxes at IoU 0.5 by default.
Counts are frame-level indicators, not event recall, false alerts per day,
notification latency, or proof of deployment performance. To measure real
performance, test the full pipeline and hardware over independent recordings.

To compare temporal rules on an offline sequence containing per-frame
`clip_seconds` and `boxes`, run:

```sh
python scripts/replay_diagnostic_rules.py /path/to/predictions.json
```

This compares consecutive positive samples with two positives within an
eight-second window. Both count boxes only; they do not establish person
identity, and persistent false boxes can trigger either rule. The window rule
is an offline experiment and is not enabled in the live diagnostic path. The
eight-second value was explored on two same-camera recordings and must be
evaluated on independently reviewed sessions before drawing conclusions.
