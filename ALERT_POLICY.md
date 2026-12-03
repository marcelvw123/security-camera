# Motion-first object detection

On a running camera with its preview enabled, choose **Priority area** to draw up to four rectangles. A person whose detection box overlaps that area can trigger `instant_human` on the first qualifying inference sample at any time of day. Each area runs independently of motion exclusions and the overnight tracking requirement. Each area rearms after a clear sample at least two seconds after the last person detection. Clear all areas to disable the rule. WhatsApp delivery follows the existing alert clip upload workflow.

## Replay reviewed object labels

Run `python -m scripts.replay_alerts --output /tmp/camera-replay-results.json` or select **Run suite** in Camera Archive Admin. The runner loads cases from the shared API and reads their pinned media from the private `camera-replay-fixtures` container. Set `REPLAY_BLOB_CONTAINER_URL` to that container's HTTPS URL and `REPLAY_BLOB_FIXTURES_SAS` to its read-only SAS.

Label a still image or play a clip and choose **Label this frame**. Save the objects in the frame or mark it as reviewed with no target objects. The runner compares labels with the detector's boxes at 0.5 intersection over union. It reports matched, missed, and extra objects. Unreviewed cases are skipped.

Camera motion triggers one full-frame YOLO11n scan. A detected person or vehicle can start an object clip even when motion occurred elsewhere in the frame. For example, a parked car may appear in an object clip when a tree moves.

A person overlapping a Priority Area can trigger an alert on the first scan at any hour. Outside Priority Areas, a single person qualifies from 21:00 inclusive until 05:00 exclusive in Africa/Johannesburg. Two distinct people qualify at any time. The detector suppresses overlapping duplicate boxes when counting people. Vehicle-only detections can start a recording. WhatsApp delivery requires a person alert and follows the existing upload workflow.

Ordinary person scenarios have a 20-second cooldown per camera and scenario. Priority Areas rearm after a clear sample at least two seconds after their last person detection. The shared detector keeps one locked waiting frame per camera and may drop samples under load.

## Shared replay scenarios

Apply the API migration `sql/017_create_replay_scenarios.sql` before deploying the replay endpoints. Set the same strong `REPLAY_SCENARIOS_TOKEN` in the API, Mac dashboard and admin server environments. Set `REPLAY_SCENARIOS_API_URL` on the Mac dashboard and admin server to the HTTPS API base URL. The Pi uses its existing device credentials. Replay media is stored in the private `camera-replay-fixtures` container.

Seed SQL from an existing manifest with `python -m scripts.import_replay_scenarios tests/fixtures/replay_manifest.json`. The importer keeps existing cloud case IDs and uploads any local fixtures. The runner reads the shared suite by default. Use `--manifest` for an explicit local replay.

In the Pi app, choose **Saved Media → Analyzed frames → Save to replay manifest**, confirm the recording time, and label objects in the admin Replay suite. Use **Refresh cases** in the dashboard to see new cases added from another device.
