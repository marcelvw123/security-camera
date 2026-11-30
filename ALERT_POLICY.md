# Motion-first object detection

On a running camera with its preview enabled, choose **Priority area** to draw up to four rectangles. A person whose detection box overlaps that area can trigger `instant_human` on the first qualifying inference sample at any time of day. Each area runs independently of motion exclusions and the overnight tracking requirement. Each area rearms after a clear sample at least two seconds after the last person detection. Clear all areas to disable the rule. WhatsApp delivery follows the existing alert clip upload workflow.

## Replay expected alerts before deployment

Run from the camera repository with its Python environment and YOLO weights installed. Set `REPLAY_BLOB_CONTAINER_URL` to the archive HTTPS container URL and `REPLAY_BLOB_SAS` to a short-lived, read-only SAS for that container. Set `REPLAY_BLOB_FIXTURES_SAS` to a read-only SAS for the private `camera-replay-fixtures` container on the same storage account. The overnight car clip is stored there, as are image fixtures.

```bash
.venv/bin/python -m scripts.replay_alerts --output /tmp/camera-alert-results.json
```

The default manifest is `tests/fixtures/replay_manifest.json`. Each case compares the expected scenario names with the alerts produced by the app's replay path. Repeat a scenario name to expect multiple alerts. Use `expected_alert_alternatives` for other exact alert lists that should also pass. The runner returns a nonzero exit code for unexpected alerts, missed alerts, replay errors, or inconclusive cases. WhatsApp delivery is disabled. The default suite uses recording times read from the video overlays and fixed replay settings. It includes two overnight false-alarm clips, a Channel 302 daytime clip that should trigger a two-person alert, and an overnight car clip that accepts either a one-person or two-person alert. The clean frame is linked for diagnosis.

For an incident that alerted live, set `live_trigger_offset_seconds` only after locating the original trigger frame in the input video. A clip with an unknown trigger position, a trigger during warm-up, or a trigger outside the video is inconclusive. Camera overlays can disagree with the Pi clock, so an offset inferred from the two timestamps cannot establish coverage by itself. Even with coverage, the clip replay still depends on the saved frames, settings, and inference timing. Image cases test the scenario stage.

New live alert clips write the retained inference frame in chronological order after buffered lead-in. The clip metadata records its actual offset in seconds. The buffer is bounded, so alerts during startup or after a buffer reset may still lack enough lead-in. Cases marked with a replay exclusion reason are skipped and can remain training candidates.

The app samples the existing per-camera motion detector. No motion region means no object inference. For an eligible region it runs YOLO11n on a padded crop, maps object boxes to the original frame, and checks whether a person or vehicle overlaps the motion region. It confirms motion either from coherent adjacent-frame optical flow or repeated, spatially matched observations; vehicle tracks additionally require position change on the repeated-observation path. Only a qualifying crop causes full-frame inference on the same sampled frame. Crop and full-frame detections are combined as scene context.

Only qualifying moving crop objects can start an object clip. Once the gate passes, the final notification rules evaluate the full scene: two or more people at any time, or one person from 21:00 inclusive until 05:00 exclusive in Africa/Johannesburg. Vehicle-only detections and a single person during the day do not notify. The person count is from one sampled frame, with overlapping duplicate boxes suppressed; model errors can still overcount or miss people. The capture time is retained with the sampled frame. A 20-second per-camera, per-scenario cooldown groups repeated detections. Motion and object clips remain independently recorded. Qualifying WhatsApp alerts are queued when the short object clip closes, rather than waiting for a potentially much longer motion clip; the existing WhatsApp setting still applies. Motion-clip metadata includes checks and scene labels; a label alone does not imply an alert was sent. The app no longer starts its separate vehicle-verifier worker or uses the weak full-frame model in this path.

To reduce false person alerts, crop-only person boxes shorter than 6% of the frame height need a matching person in the full-frame pass. A two-person notification requires two distinct people in the same frame after YOLO11s verification. The verifier checks up to four padded candidate crops from the combined detections. If those checks do not confirm a pair and the first model saw a person, YOLO11s checks the full frame. A pair from that check must include at least one box that matches a first-model person detection. Verified boxes are deduplicated so one person cannot count twice. When its weights at `models/yolo11s.pt` are missing or verification fails, group notifications are suppressed and the detector reports degraded status. An overnight single-person alert requires two motion-backed observations on the same supported person track and at least 15% of a box height of travel, with a minimum of three pixels. A follow-up can qualify using coherent optical flow inside the box when it has moved far enough from a motion-overlapping observation within the last four seconds. Motion elsewhere in the scene cannot satisfy this requirement.

These checks add inference time and can miss real people, especially distant, partially obscured or briefly visible people. A full-frame false positive can still be verified incorrectly. A small development replay rejected the bird/pole false alert and a coat false positive while confirming two saved two-person examples. It also detected the second person later in one example, and one labelled two-person frame was missed. The sample is too small to establish reliability across cameras, night scenes or live Pi scheduling.

Motion and object inference is asynchronous. All cameras share one first-in, first-out queue with space for eight waiting frames. When the queue is full, new samples are dropped. The web console shows the active inference and waiting frames in order. Cropping the largest region, occlusion, camera shake, flow threshold, detector confidence and tracked-box jitter can produce misses or false positives. If a crop is not recognized, full-frame detection does not run, even if the frame contains an object. In offline tests the known partly obscured camera 801 passage was missed by this strict gate. The saved camera 701 bus clips produced no qualifying moving objects, and two camera 701 passing vehicles qualified; these few examples are not a representative accuracy study. Validate live performance, temperature and alerts before relying on the system.


## Auto sensitivity

Each running camera has an **Auto sensitivity** toggle. The current level
remains visible on the camera card. Auto mode starts at the camera's manually
configured level and moves within two points of it, on the 1–10 scale.
It lowers one point after a five-minute window with frequent motion, and
raises one point after an hour of low motion and at most one recording.
Time without enough camera samples does not count as quiet.

The toggle is saved with the running camera selection. After a service
restart, the auto mode starts learning again from the manual level. Turning
it off restores that level immediately. Priority area settings are unaffected.
