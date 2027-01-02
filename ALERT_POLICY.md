# Motion-first object detection

On a running camera with its preview enabled, choose **Person priority areas** to draw up to four polygons. Drag inside a polygon to move it, drag a square handle to move a corner, or drag a round handle to add a corner. Draw them inside the property and leave public roads and sidewalks outside.

Person alerts require two successive detections of a nearby person inside the same area within eight seconds. The bottom-center of the detection box determines where the person is standing. From 23:00 inclusive to 05:00 exclusive South Africa time, the full camera view is the person priority area, even on cameras with no daytime areas configured. Detection and motion exclusions still apply.

## Replay reviewed object labels

Run `python -m scripts.replay_alerts --output /tmp/camera-replay-results.json` or select **Run suite** in Camera Archive Admin. The runner loads cases from the shared API and reads their pinned media from the private `camera-replay-fixtures` container. Set `REPLAY_BLOB_CONTAINER_URL` to that container's HTTPS URL and `REPLAY_BLOB_FIXTURES_SAS` to its read-only SAS.

Label a still image or play a clip and choose **Label this frame**. Save the objects in the frame or mark it as reviewed with no target objects. The runner compares labels with the detector's boxes at 0.5 intersection over union. It reports matched, missed, and extra objects. Unreviewed cases are skipped.

## Local vehicle memory

Each live camera stores normalized vehicle positions, a 192-bit brightness pattern per unobstructed position and its last 100 changes in `~/SecurityCamera/vehicle_memory.sqlite3`. This database contains no images or plate numbers. A fresh scene, a change of recorder dimensions or exclusion zones, or a gap over 15 minutes establishes a silent baseline. Normal motion scans update the scene. After a minute without a successful scan, an idle detector can check the view again. The survey does not trigger person alerts or count as a person confirmation.

The recorder suppresses repeated observations immediately and marks a position stationary after five minutes. A new position can qualify for recording on its first observation. A matched vehicle that moves beyond the position tolerance releases its previous spot immediately. A missed detection still counts as occupied if the view at the saved position matches its last confirmed brightness pattern. The reference only updates on unobstructed detections. Three clear misses spanning at least 12 seconds retire a missing position. A person overlapping it interrupts that count. A position with neither a detection nor a visual match for 15 minutes expires even if obscured. A departure is a local observation of absence, without a fabricated clip or a WhatsApp alert.

Matching uses positions, not vehicle identity. An unseen swap in the same place may go undetected. Large jumps may appear as a new arrival followed by a departure. Replays use separate short-term motion tracking and never update the live scene. Independent motion recording, raw analysis and person priority rules continue.

When WhatsApp alerts are enabled, a confirmed person triggers a three-second H.264 preview while the full recording continues. The preview includes up to two seconds of buffered footage and holds the confirmed frame for the remaining time. The API applies the existing assessment and recipient rules. Camera Archive keeps the full recording.

When the API advertises image alerts, the Pi uses the confirmation JPEG or a collage with up to two earlier detector observations from the same camera. The main panel is the confirmation, with context in time order below. Earlier views require a nearby person detection and meaningful positional change. The match is spatial and does not establish identity. Unsampled pre-roll is never used as a collage panel. Composition runs alongside video preparation. The upload never waits for another frame or for a pending collage render. Only the trigger JPEG survives restart.

The outbox uses the recording path for both submissions. A failed preview encode, a known upload failure before completion, or a negative or unavailable assessment that did not notify allows the completed clip to go through normal assessment. A missing completion response leaves the outcome unknown and prevents an automatic duplicate send.
 Each area rearms after a clear sample at least two seconds after its last person detection. The shared detector keeps one locked waiting frame per camera and may drop samples under load.

## Shared replay scenarios

Apply the API migration `sql/017_create_replay_scenarios.sql` before deploying the replay endpoints. Set the same strong `REPLAY_SCENARIOS_TOKEN` in the API, Mac dashboard and admin server environments. Set `REPLAY_SCENARIOS_API_URL` on the Mac dashboard and admin server to the HTTPS API base URL. The Pi uses its existing device credentials. Replay media is stored in the private `camera-replay-fixtures` container.

Seed SQL from an existing manifest with `python -m scripts.import_replay_scenarios tests/fixtures/replay_manifest.json`. The importer keeps existing cloud case IDs and uploads any local fixtures. The runner reads the shared suite by default. Use `--manifest` for an explicit local replay.

In the Pi app, choose **Saved Media → Analyzed frames → Save to replay manifest**, confirm the recording time, and label objects in the admin Replay suite. Use **Refresh cases** in the dashboard to see new cases added from another device.

## Recording continuity

Object clips use the configured motion lead-in (three seconds by default) before the triggering detection, plus available frames captured during inference and a 20-second live window. A delayed alert keeps its exact trigger image and the offset is calculated from frames actually written. Normal frame-rate conversion can repeat a sample briefly. Missing intervals are skipped instead of filling long gaps with a single image, so playback may be shorter than wall-clock time.

The encrypted camera bridge shares JPEGs with pre-roll and busy writers. Each recording queue is bounded. If an encoder cannot keep up, the app logs skipped output frames when the clip closes. Those skips are separate from the inference queue drop count.

## Per-camera display geometry

Live capture resolves each camera stream independently. The display ratio is decoded width divided by height times the sample aspect ratio (SAR). OpenCV provides SAR for direct streams. The encrypted FFmpeg bridge can carry it in JPEG headers. Missing, square or implausible metadata leaves unconfigured frames unchanged. A resolution by itself cannot identify the intended proportions.

- Choose **Aspect ratio** on each camera preview. Auto uses the stream metadata when available. Original keeps decoded pixels. The fixed options are 16:9, 4:3, 16:10 and 5:4. The resolution beside the dropdown is the effective frame size before preview downscaling. Check a known reference in the scene when commissioning a camera.
- The Pi saves the choice in `~/.local/state/securitycamera/aspect_ratios.json` by recorder host, port and camera ID. It survives Stop and restart, and applies to the selected feed and its paired main stream. Current recordings finish before the switch. A change resets pre-roll and starts motion warmup for this camera.
- Older installations keep using DETECTOR_VIEW_PROFILES for cameras without a saved selection. Any saved choice, including Auto, takes priority. There is no recorder-wide setting.
- Corrected frames keep the decoded height and an even display width. Preview, motion, new recordings, snapshots and object detection share the corrected geometry. The preview and background model resize directly from decoded pixels. Queued video and pre-roll stay at decoded dimensions until the clip writer applies the display size. Each live writer has a 24 MiB queue budget (at least one frame). The encrypted bridge uses one H.264 decoder thread and one JPEG encoder thread per feed. Exclusions and priority areas use relative coordinates. Replay files bypass live overrides.
- Supported display ratios range from 1 to 2.5. Arm motion zoom requires a wide layout (1.5 to 2.5). Ordinary full-frame inference uses the same corrected frame. Live orientation is unchanged.
- The scene and motion zoom share one inference. Both accept people, cars, motorcycles, buses and trucks. Vehicle boxes map back to the source before matching across views. A matching pair keeps the higher confidence result. Exclusions apply in source coordinates.
- Saved Media → Analyzed frames keeps the source PNG. New corrected samples open in display proportions. Download retains the decoded source pixels. Archived regions and detections use source coordinates. New zoom windows marked `window_space: decoded` use decoded coordinates. Older windows use display coordinates. Zoom layout reconstructs the combined input before contrast enhancement using the stored window and mirror setting. Save to replay manifest still exports the source PNG. A still alone cannot recreate motion history.


**YOLO input** shows a PNG rendered from the normalized RGB tensor immediately before Arm inference. The image includes contrast adjustment, resizing and padding, with no annotations. The newest eight inputs across cameras stay in memory (about 21 MiB total) on compatible Arm runtimes. Refresh Analyzed frames if an input expires. Older source images, recordings and replay exports remain unchanged.

## Time-limited comparison

Run `python -m scripts.shadow_motion_view --camera manual:301 --size 960x1080 --display 16:9 --hours 24` in the Pi environment as a low-priority independent job. It only reads new archived samples for the selected local source ID. It stores paired detections and simulated priority events in a private local JSONL report under the user's state directory. It never submits live frames, updates zones, uploads media or sends alerts. Missing samples reset confirmation. Frame selection, exclusions and alert areas come from the original inference record. The report compares predictions, not ground truth. Review candidate-only and original-only events against footage before selecting a live profile.
