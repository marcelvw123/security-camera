# Camera Archive admin application

This application browses registered homes and their Azure-hosted media from your Mac. Archive access is read-only. The admin app can add cases to the local replay manifest. By default, it listens on `127.0.0.1` and localhost access requires no login.

## Start

1. Install FFmpeg (with the `libx264` encoder) and make sure `ffmpeg` is on your PATH. From this directory, run `npm ci` the first time.
2. Run `npm start` and open http://127.0.0.1:3001 on your Mac. Press Ctrl+C in the terminal to stop it.

By default the app reads the Azure SQL and storage settings from the adjacent `securitycamera.api/.env`. To use separate credentials, copy `.env.example` to `.env` in this directory and provide the overrides. A dedicated SQL principal with `SELECT` on `dbo.Devices`, `dbo.MediaArchive`, and `dbo.VideoClips` and a read-only blob credential are preferable. The app does not query device token hashes or modify media. Keep credentials private.

Only verified archived media and uploaded legacy alert clips are shown. Alert clips are in their own filter, because some are copies of archive recordings. Archive timestamps indicate upload time rather than necessarily the time recorded. Camera names are shown when available; older archives only contain the name in the filename. Videos are converted to temporary browser-compatible MP4 files for playback and seeking. The app removes each temporary file when its playback response ends. The app logs device ID and source during playback.

## Access from your phone

Set `ADMIN_LAN_HOST` to the Mac's private Wi-Fi IPv4 address and `ADMIN_LAN_PASSWORD` to a unique password of at least 16 characters in the admin `.env`. Restart the app and open `http://<Mac-IP>:3001/` from the same subnet. The browser prompts for username `admin` and the configured password. Update the address and restart if the Mac gets a new IP.

LAN access uses HTTP. Use it on trusted Wi-Fi and avoid forwarding the port on your router.

## Replay suite

Set `REPLAY_SCENARIOS_API_URL` and `REPLAY_SCENARIOS_TOKEN` in the admin server environment. The built-in suite uses the Python environment at `../.venv/bin/python`. Set `ADMIN_REPLAY_ROOT` and `ADMIN_REPLAY_PYTHON` for a separate checkout or interpreter.

Open **Replay suite** to view fixtures and run object checks. Use **Label frame** on an image, or **Play clip → Label this frame** to label selected timestamps. In the archive viewer, **Add to replay suite** copies the selected fixture to the private Azure training container and saves its case via the API. The replay process needs read access to `camera-replay-fixtures` through the replay settings in the camera checkout.

The Replay Runner lists the supported model files found under the camera project’s `models/` directory. Install `ncnn` in the replay Python environment to run the YOLO26s NCNN export. Use **Run case** for a single fixture or **Run suite** for the full set. Results keep extra detections visible and fail a case when a labeled object is missed at 30% box overlap.
