# Raspberry Pi Install

These steps install the headless version on a Raspberry Pi. They assume the app will live at:

```bash
/home/marcelvw/securitycamera
```

Use Raspberry Pi OS 64-bit if possible. Ethernet is strongly recommended for the Pi and DVR/NVR.

## 1. Copy This Version To The Pi

From your Mac:

```bash
./scripts/package_pi.sh
scp /private/tmp/securitycamera-pi.tar.gz marcelvw@raspberrypi.local:/home/marcelvw/
```

If `raspberrypi.local` does not resolve, use the Pi IP address:

```bash
scp /private/tmp/securitycamera-pi.tar.gz marcelvw@192.168.1.123:/home/marcelvw/
```

On the Pi:

```bash
mkdir -p /home/marcelvw/securitycamera
tar -xzf /home/marcelvw/securitycamera-pi.tar.gz -C /home/marcelvw/securitycamera
cd /home/marcelvw/securitycamera
```

## 2. Install The App

Run the installer:

```bash
cd /home/marcelvw/securitycamera
./scripts/install_pi.sh
```

The installer:

- installs OS packages
- creates `.venv`
- installs `requirements-headless.txt`
- installs the systemd service and timers
- enables the 22:00 start timer and 05:00 stop timer

## Manual Install Alternative

If you do not want to use `scripts/install_pi.sh`, run these manually.

### Install System Packages

On the Pi:

```bash
sudo apt update
sudo apt install -y \
  python3-venv \
  python3-pip \
  ffmpeg \
  libgl1 \
  libglib2.0-0 \
  python3-opencv \
  python3-numpy \
  python3-pil \
  python3-yaml \
  python3-requests \
  python3-scipy \
  python3-matplotlib \
  python3-pandas \
  python3-seaborn \
  python3-psutil \
  python3-tqdm \
  python3-torch \
  python3-torchvision
```

### Create Python Environment

```bash
cd /home/marcelvw/securitycamera
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir --no-deps -r requirements-headless.txt
pip install --no-cache-dir --no-deps polars ultralytics-thop
```

If you previously hit a no-space error, clean partial downloads before retrying:

```bash
rm -rf /home/marcelvw/securitycamera/.venv
rm -rf ~/.cache/pip
sudo apt clean
df -h
```

## 3. First Interactive Setup

Run once from a terminal:

```bash
cd /home/marcelvw/securitycamera
. .venv/bin/activate
python headless.py
```

The app will prompt for:

- DVR/NVR IP
- username
- password
- streams to monitor
- sensitivity per stream

It will save this into:

```bash
/home/marcelvw/securitycamera/headless_config.json
```

The file is written with owner-only permissions. Confirm:

```bash
ls -l headless_config.json
```

Expected permissions:

```text
-rw-------
```

Stop the test run with `Ctrl+C`.

## 4. Install systemd Timers

The included timers start the app at 22:00 and stop it at 05:00.

```bash
cd /home/marcelvw/securitycamera
sudo cp deploy/systemd/security-camera-headless.service /etc/systemd/system/
sudo cp deploy/systemd/security-camera-start.timer /etc/systemd/system/
sudo cp deploy/systemd/security-camera-stop.service /etc/systemd/system/
sudo cp deploy/systemd/security-camera-stop.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now security-camera-start.timer
sudo systemctl enable --now security-camera-stop.timer
```

For a manual test start:

```bash
sudo systemctl start security-camera-headless.service
```

View logs:

```bash
journalctl -u security-camera-headless.service -f
```

Stop manually:

```bash
sudo systemctl stop security-camera-headless.service
```

Check timer schedule:

```bash
systemctl list-timers "security-camera-*"
```

## 5. Where Files Are Saved

Clips:

```bash
~/SecurityCamera/clips
```

Debug frames:

```bash
~/SecurityCamera/debug_frames
```

Scenario frames:

```bash
~/SecurityCamera/scenario_frames
```

Headless config:

```bash
/home/marcelvw/securitycamera/headless_config.json
```

Headless log file:

```bash
/home/marcelvw/securitycamera/security_camera_headless.log
```

## 6. RTSP Stability Settings

If streams drop, add these to `/home/marcelvw/securitycamera/.env`:

```env
RTSP_OPEN_TIMEOUT_MS=5000
RTSP_READ_TIMEOUT_MS=8000
RTSP_READ_FAILURES_BEFORE_RECONNECT=20
RTSP_RECONNECT_DELAY_SECONDS=2
RECORDING_FPS=20
DETECT_DURING_RECORDING=false
```

To test an LLVIP YOLOv5 pedestrian model, copy the `.pt` file into the project, for example:

```bash
cd /home/marcelvw/securitycamera
mkdir -p /home/marcelvw/securitycamera/models
cp /path/to/llvip_yolov5_infrared.pt /home/marcelvw/securitycamera/models/llvip_yolov5_infrared.pt
mkdir -p /home/marcelvw/securitycamera/vendor
git clone --depth 1 https://github.com/bupt-ai-cz/LLVIP.git /home/marcelvw/securitycamera/vendor/LLVIP
python3 scripts/patch_llvip_yolov5.py
```

Then add:

```env
YOLO_MODEL_FILENAME=models/llvip_yolov5_infrared.pt
YOLO_IMAGE_SIZE=1280
YOLO_CONFIDENCE=0.55
YOLO_CLASS_ALIASES=pedestrian=person,human=person,people=person,pedestrians=person
```

Then restart:

```bash
sudo systemctl restart security-camera-headless.service
```

## Optional shadow detection

Shadow detection is a diagnostic mode for evaluating people detections independently of motion and recording triggers. Set `SHADOW_DETECTION_ENABLED=true` in `.env` before restarting the application to opt in. Leave it disabled in normal operation until resource use and results have been assessed on the device. It does not trigger scenarios, uploads, or notifications, and it is not a security warning system.

The process uses one background model shared across registered cameras, with at most one waiting frame per camera; older queued frames can be replaced or expire. `SHADOW_PERSON_DETECTION` log entries include the camera, detected boxes, confidences, and time since the frame was read by the application. That age excludes any buffering before the frame reaches the application. Per-camera queue counters are logged when a stream stops. An initialization failure is logged and the process must be restarted to retry it.

The shadow model uses `SHADOW_DETECTION_MODEL_FILENAME` if set, otherwise `YOLO_MODEL_FILENAME`, independently of any model selected for an individual stream. Verify that the selected file exists on the Pi; some installations store `yolo11n.pt` in the application root rather than `models/`. It adds a separate model to memory even if the existing object detector is active. Tune the `SHADOW_DETECTION_*` settings in `.env.example` only after measuring detection quality and resource use; no tested configuration is guaranteed to handle four cameras on a 2 GB Pi.

Shadow samples are submitted by the existing stream loop. That loop can pause while it finalizes and analyzes a clip, so shadow detection is not continuous and must not be used as a coverage or warning guarantee.

Offline box evaluation and candidate generation are described in `scripts/DETECTION_EVALUATION.md`. Keep camera footage and private labels out of version control.

## Optional Mac verifier diagnostics

The Mac verifier is experimental and does not send or suppress alerts. On the Mac, use a trusted local YOLOv5 checkpoint with the bundled legacy YOLOv5 code. Start `mac_verifier.py` bound to `127.0.0.1` and set `MAC_VERIFIER_TOKEN` in the process environment. Use an authenticated encrypted tunnel from the Pi to the Mac, or a separately configured HTTPS reverse proxy. A bearer token on plain LAN HTTP does not protect either the token or camera images. The Mac verifier has no TLS implementation of its own; do not expose its HTTP port directly to the network.

The Pi client is opt-in via `MAC_VERIFIER_ENABLED`, `MAC_VERIFIER_URL`, and `MAC_VERIFIER_TOKEN`. Configure these in the Pi's private `.env`, never in version control. Set the URL to the Pi-side loopback endpoint of a secured tunnel, or to HTTPS. JPEG encoding and requests run in a background worker with a bounded latest-frame slot per camera, timeouts, and stale-result rejection. The Pi does not wait for a verifier response before continuing its existing processing. See `MAC_VERIFIER_DETECTION` log entries for diagnostic results and age after the application read a frame; this is not camera capture-to-result latency. Network failures are logged without image payloads or token values.

To test two-stage routing, enable both `SHADOW_DETECTION_ENABLED` and `MAC_VERIFIER_ENABLED`, then set `MAC_VERIFIER_TWO_STAGE_ENABLED=true`. The verifier receives each shadow sample with at least two distinct person boxes and, at most once per `MAC_VERIFIER_PERIODIC_ONE_PERSON_SECONDS` per camera, a sample with exactly one box. Zero-box samples are not checked. Both workers retain bounded queues and reject stale frames; dropped, failed, or unverified samples are not proof of an empty scene. The direct periodic Mac sampler is disabled in this mode, including when a required worker is unavailable. These are diagnostic observations only: verification does not authorize or send alerts. The one-person interval is independent per registered camera; the policy and capacity have not been validated for production.

Set `DIAGNOSTIC_CANDIDATE_SAVE_FRAMES=true` together with `DIAGNOSTIC_CANDIDATES_ENABLED=true` to save the exact frame associated with each diagnostic candidate locally under `~/SecurityCamera/debug_frames`. Open **Debug Frames** in the web console. Each image has boxes drawn on it; its filename includes the event ID, camera, source and UTC observation time. Storage uses a bounded in-memory queue and stops saving after 500 candidate images; it does not delete existing images or upload them. A full queue, storage limit, write error or abrupt shutdown can prevent an image from being saved. Logs identify successful saves and failures. Candidate detections can be wrong and do not establish a real alert.

For an explicitly configured WhatsApp rule test, `RULE_WHATSAPP_ENABLED=true` and `RULE_ALERT_API_BASE_URL` enable a bounded sender for saved rule candidates. Device credentials come from `DEVICE_ID` and `DEVICE_TOKEN`. The sender converts the candidate image to a two-second video visibly labeled as a still image and submits it with the rule name through the existing clip endpoint and WhatsApp video template. It rate-limits each camera and rule to one queued attempt every five minutes and does not automatically retry an ambiguous completion. Events older than two minutes are rejected before send. The local event list reports processing states: `provider_accepted` means the API reported acceptance for at least one recipient, not that the recipient received the message. API-level throttling may suppress some recipients or events. The queue is in memory and can lose events on crash, shutdown, overload or failure; the event and local image are not proof of a delivered notification. This path can produce false positives and requires monitored testing.

Set `VEHICLE_ENTRY_ENABLED=true` to use the overnight new-moving-vehicle rule without drawing a line. The tracker establishes a 20-second startup baseline per camera and ignores vehicles detected during that baseline, including if they later move. A newly observed vehicle must move before it creates a rule event. Tracks remain for 90 seconds after a missing detection to reduce repeated events from flicker. This is approximate tracking, not vehicle identity recognition: rapid movement, occlusion, detector misses or camera motion can cause missed events or false alerts. A vehicle arriving during the startup baseline can be ignored, and an already-parked vehicle missed for more than 90 seconds can later be treated as new. Test each camera before relying on notifications. `RULE_WHATSAPP_DISABLED_RULES=vehicle_overnight` keeps overnight vehicle WhatsApp messages muted while testing.

The sampler shares the existing capture loop and can pause while it finalizes a recording. No accuracy, continuous coverage, warning delivery, or four-camera performance guarantee has been established. If the Mac service or tunnel fails, the current Pi path continues unchanged.

For diagnostic testing only, `INDEPENDENT_DIAGNOSTIC_CAPTURE=true` opens a second RTSP connection per active camera and submits frames independently of the recording loop. This increases camera, network, CPU, and memory load. It has not been capacity-tested for four cameras, and native reads can remain blocked beyond shutdown timeouts. Frame age is measured after a frame is read and does not reveal upstream buffering. `DIAGNOSTIC_CANDIDATES_ENABLED=true` logs unverified two-person candidates based on repeated box counts; false positives and missed people are known. These records are never alerts. `DIAGNOSTIC_CANDIDATE_UPLOAD_ENABLED=true` additionally queues them for best-effort delivery to the API's `/diagnostic-events` endpoint using existing device credentials. This requires the API's diagnostic event SQL migration and endpoint to be deployed first. The sender is in-memory: queue overflow, retries exhausted, restart or shutdown can lose observations. Keep these options disabled for production alerts.

The `DIAGNOSTIC_CANDIDATE_CONFIRMATIONS`, `DIAGNOSTIC_CANDIDATE_MAX_GAP_SECONDS`, `DIAGNOSTIC_CANDIDATE_COOLDOWN_SECONDS`, and `DIAGNOSTIC_CANDIDATE_MAX_AGE_SECONDS` settings can be changed for diagnostic comparisons only. A single positive sample may create false candidates, while repeated samples can miss people. Cooldown starts when a candidate is created, even if delivery fails, and may suppress later candidates. The rule does not track identities or verify that boxes contain people; its logs do not constitute a warning service.

When diagnostic candidate upload is enabled, `DIAGNOSTIC_CANDIDATE_DURABLE_OUTBOX=true` opts into a SQLite metadata outbox at `DIAGNOSTIC_OUTBOX_PATH`. Events enter a bounded memory queue first so inference does not wait for disk I/O; a crash before the SQLite commit can lose them. The logs distinguish acceptance into memory, successful persistence, and API acknowledgment. Committed pending events are retried with the same ID after restart; permanently failed events remain on disk and count toward capacity. No image frames or credentials are stored in the outbox. It is diagnostic infrastructure, not a guarantee that a warning was delivered.

For a temporary tunnel, start the Mac service on `127.0.0.1:18765`, then from the Mac run an authenticated SSH connection to the Pi with `-N -R 127.0.0.1:18766:127.0.0.1:18765`. Set the Pi's diagnostic URL to `http://127.0.0.1:18766` and use the same privately configured token on both ends. Keep the tunnel running while testing. Stopping either process ends verification; the Pi's normal processing remains independent. This is a diagnostic example, not an automatically managed production connection.
