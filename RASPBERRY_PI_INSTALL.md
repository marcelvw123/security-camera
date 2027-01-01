# Raspberry Pi camera application

Use 64-bit Raspberry Pi OS on a Pi 5 with 2 GB RAM. Install the app and its Python dependencies in `~/securitycamera/.venv`. Keep the model files and `.env` on the device; never copy `.env`, RTSP addresses containing credentials, or camera passwords into diagnostic exports or support messages. The web console listens on port 8080. Keep it on a trusted network: the console itself does not provide user authentication.

Configure the device's API URL, device ID and device token in `.env`. Set `OBJECT_DETECTION_ENABLED=true` and supply the models required by the configured detector. Set `WHATSAPP_OBJECT_ALERTS_ENABLED=true` only when recipients and the API are configured. Draw a person priority area on each camera that should send daytime person alerts. Overnight (23:00 to 05:00 South Africa time), the full camera view is the person priority area. Motion gates live full-frame inference. Camera exclusions suppress motion and detections whose box centers fall inside an excluded area. Detection is probabilistic; measure results separately for every camera and lighting condition.

## First installation on Pi 5

Use 64-bit Raspberry Pi OS Trixie with Python 3.13. From the Mac workspace run `bash pi-first-install/deploy.sh username@pi-address` with the new Pi's SSH login. Use a fresh account or a new Pi without an existing ~/securitycamera directory. To resume after an interrupted dependency install, run `cd ~/securitycamera && bash setup.sh` on the Pi. The first install enables detection and leaves alerts and archiving off.

The bundle includes the Arm v0.2.0 Linux wheel, the 960 export and the NCNN fallback. Setup checks SHA-256 hashes and tests a combined detector input before starting the service. Leave OBJECT_MODEL_PATH unset for Arm selection. Check the log for `Live object detector loaded Arm 960`. In Shared detector, queued images show original frames. YOLO input shows the full view above the motion crop when local motion fits. Auto uses wide decoded frames directly when pixel aspect information is absent. Native mode, narrow views and scene-wide motion can show a full frame alone.

To rebuild from the application directory, put Arm's release wheel `arm_yolo26n-0.2.0-py3-none-manylinux_2_41_aarch64.whl` in models/, the 960 model.bin and manifest.json in models/yolo26n_arm_960/ and the complete NCNN export in models/yolo26n_ncnn_model/. The 960 export from scripts/install_arm_replay_mac.sh is under .venv-arm960/yolo26n_arm_960/. Package the current working files with the following command. Code-only and OTA archives omit these assets.

```sh
PACKAGE_PATH=../pi-first-install/camera.tar.gz bash scripts/package_pi.sh --first-install
```

## NCNN fallback

The fallback uses YOLO26n NCNN at 960 pixels with CLAHE contrast enhancement and a 35% confidence threshold. Install the runtime with `.venv/bin/python -m pip install ncnn==1.0.20261020`. Copy the complete export to `models/yolo26n_ncnn_model`. The weights stay outside Git. To generate the export on a workstation with the project dependencies and `models/yolo26n.pt`, run

```sh
.venv/bin/python -m pip install ncnn==1.0.20261020 pnnx==20261020
.venv/bin/python -c 'from ultralytics import YOLO; YOLO("models/yolo26n.pt").export(format="ncnn", half=True, imgsz=960, device="cpu")'
```

Restart the web service after copying the export. When running the fallback, check the log for `Live object detector loaded model=yolo26n_ncnn_model`. If the export files are absent and no override is set, the web app falls back to `models/yolo11n.pt`. An explicit `OBJECT_MODEL_PATH` takes precedence. Set it to `models/yolo11n.pt` to roll back. The replay runner lists YOLO26n NCNN separately from the PyTorch model.

For the YOLO26s trial, install the NCNN package in the camera virtual environment, place the 960-pixel NCNN export under `models/yolo26s_ncnn_model`, and set `OBJECT_MODEL_PATH=models/yolo26s_ncnn_model`.

For an encrypted Hikvision H.264 substream, select **Use main stream for object detection and images** during setup or toggle **Main stream for detection** on its live preview. New cameras default to off. The Pi saves each choice with the selected camera and applies changes without restarting recording. Motion monitoring and video clips stay on the substream. With object detection enabled, the Pi samples the paired main stream (for example, 101 for 102) at 2 FPS and falls back to substream images when fresh samples are unavailable.

On the first restore after upgrading, previously selected cameras import their old `OBJECT_MAIN_STREAM_CHANNELS` preference. Once restored, you can remove that line from `.env`.

On each running camera, select **Motion sensitivity**, choose a level from 1 to 10, and save. Higher levels pick up smaller movements but may trigger more recordings. Start at 5 and try 7 for distant pedestrians. Changes apply on the next motion check and survive service restarts. They leave YOLO confidence, priority areas and recording intervals unchanged.

Select up to four cameras in the console and set sensitivity and exclusion areas individually. Selected cameras are stored privately under `~/.local/state/securitycamera/cameras.json` and restored after a process restart. The file contains camera credentials and must remain private to the Pi user. Stop a camera in the console if it should not restart. The web service template is `deploy/systemd/security-camera-web-user.service`; install it under `~/.config/systemd/user/`, enable lingering using `loginctl enable-linger`, and enable the service only after stopping any existing instance. Never run both the old headless detector and the web app for the same cameras.

For remote support, enable Raspberry Pi Connect and link it to the owner's Raspberry Pi account with `rpi-connect signin`. Keep lingering enabled so remote shell works after reboot. Follow the official Raspberry Pi Connect documentation for account linking and troubleshooting.

## Retiring the old overnight schedule

The web service runs continuously. On existing installations, check `systemctl list-timers --all 'security-camera-*'` and `systemctl is-active security-camera-headless.service`. If the headless detector still provides coverage, schedule a handover before stopping it. Once the web setup is ready, disable any installed legacy timers with `sudo systemctl disable --now security-camera-start.timer security-camera-stop.timer`. Stop the headless service if active, then start the web service and verify that the expected cameras have fresh frames at `http://localhost:8080/api/health`. Updating the repository alone does not disable installed timers.

## HDMI TV mode

Open **TV mode** in the console or visit `http://127.0.0.1:8080/tv` on the Pi. The grid uses enabled previews at up to about three updates per second. It shows recent detector boxes, which can lag moving subjects. A single person detection anywhere in the eligible image enlarges that camera for eight seconds after the last sighting. Other cameras stay visible. This display rule does not send alerts or change priority areas. When several cameras see people, the first stays enlarged until its focus expires. Red dots indicate recording. The page has no configuration controls, but kiosk mode is not access control.

For automatic HDMI display, use Raspberry Pi OS Desktop with labwc and Chromium. Lite alone cannot run this graphical session. After deploying the updated app and starting the web service, run as the desktop user without sudo.

```sh
cd ~/securitycamera
python3 tv_kiosk.py --install
```

The installer adds one line to the user's labwc autostart. Log out and back in once. For unattended boot, configure desktop auto-login only on a physically secured Pi. Disable desktop screen blanking if the display goes dark. To test immediately from a terminal on the Pi desktop, run `python3 tv_kiosk.py`. Use Ctrl+C in that terminal to stop the test.

With one TV attached, verify Chromium opens full-screen, unplug the cable and check camera health from another device, then reconnect. Either HDMI port works. The watcher checks connector status every two seconds and closes only its dedicated browser when both disconnect. Some TVs keep the HDMI signal connected in standby. The watcher does not switch TV inputs or power on a TV. Check detector queue and memory under normal load before leaving it running. To disable automatic display, run `python3 tv_kiosk.py --remove` and log out and back in.

## Motion recording interval

Each running camera has a **Motion clips** setting. Select **Turn off motion-only clips** to finalize the current motion recording and prevent new ones. Object clips, alerts, detection and pre-roll remain independent. If object detection is disabled, turning off motion clips leaves this Pi without new recordings for that camera. The default remains 120 seconds between motion-only clip starts. In limited mode each clip records 20 seconds plus up to three seconds of pre-trigger frames, even if motion continues; another motion clip can start when the interval has passed. Set a whole number from 20 to 3600 seconds, or set 0 to restore continuous recording until motion has been quiet for the configured quiet period. Preferences remain saved if a camera is stopped and started again.

This setting changes motion recordings only. Motion checks and object/scenario detection continue during the interval, and an independently triggered object clip can overlap with or start between motion clips. The shared pre-trigger buffer remains available for object clips. A missed object may not have a motion clip during the interval.

## Archive and review

Install and verify the API archive endpoints and the `011_create_media_archive.sql` migration before setting `MEDIA_ARCHIVE_ENABLED=true`. A single background worker archives completed motion clips, object clips, and detection images. It streams files and asks the API to check the Azure blob's stored size and MD5 before deleting an unchanged local file. Its SQLite queue survives a restart and retries failures; local files stay in place if upload or verification fails. Detection metadata is stored in SQL with the media record. An interrupted recording is marked as such on the next startup.

An object clip with an alert is retained locally until the alert receives an affirmative API result. If the send fails or is interrupted, the outcome may be unknown and the clip is retained for investigation rather than blindly resending a possible duplicate. A provider's acceptance does not prove delivery to a phone. The console shows archive and alert warnings, cloud media and review buttons. Download the diagnostics bundle from the console for support; it omits connection settings and links and redacts common credentials. Review exports before sharing, because detection data and camera labels can still be sensitive.

The archive requires a network connection and Azure/API capacity. Existing files remain on the Pi while uploads are pending. At the motion clip limit, motion recording pauses but object detection continues. Low free disk space can prevent both motion and object recordings and consequently prevent clip-based alerts. Monitor health warnings and disk space; the archive is not a substitute for backups or a retention policy.

Use independent footage when evaluating misses: motion-triggered clips alone cannot show events for which motion never triggered. Save representative footage from each new camera in day, night, rain, glare and low-quality stream conditions. Manually label people and vehicles and review both false alarms and missed events before adjusting sensitivity or training a model.

## Test an image or clip

In **Test an image or clip**, enter the original recording date and time in South Africa time, choose a starting step and select a video up to 250 MB or a JPG/PNG image up to 25 MB. Choose a running camera under **Camera settings** to use its settings, including Person priority areas. Choose **None** for default sensitivity 5, frame difference, and no saved areas. Motion starts the same live motion, object, and scenario stages. A single image cannot provide motion: choose object or scenario instead. Both use the shared full-frame detector. A video can confirm a restricted area alert across samples. A single image shows detections for inspection. Enter the recording time manually.

Videos run at recording speed and share the live object detector, including its person verifier, so live processing can slow during a test. When starting at motion, the first five seconds are used to warm up motion detection. Results show the checks, detected objects, matched rules and evidence images. At most 100 annotated images are saved per full-frame test, with a two-second spacing except for scenario matches. Tests never send WhatsApp notifications. Test files remain on the Pi in `~/SecurityCamera/clip_tests`, outside the live archive. The latest result remains accessible after an app restart; a test interrupted by a restart is marked incomplete.

### Hikvision encrypted H.264 streams

Install Node.js 20 or newer and FFmpeg on the Pi. For a camera whose Hikvision video-stream encryption is enabled, add or discover its RTSP channel and choose **Hikvision encrypted (H.264)**. Enter the DVR verification code and start the camera. Standard RTSP cameras leave this unchecked. If automatic discovery cannot read encrypted video, add the known channel manually. This integration currently supports H.264 only; H.265 encrypted streams have not been implemented.

The verification code is saved alongside camera credentials in the Pi's mode-0600 camera registry to allow automatic restart. It is not stored in browser localStorage or written to diagnostic logs. The camera setup page is served by the existing local HTTP interface, so enter it only over a trusted network. The decoder uses MIT-licensed components in `hikvision/LICENSE` from homebridge-hikvision-dvr. Performance and compatibility should be verified on each DVR and camera.
