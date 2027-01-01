# Camera Archive admin application

This application browses registered homes and their Azure-hosted media from your Mac. Archive access is read-only. The admin app can add cases to the shared replay suite. By default, it listens on `127.0.0.1` and localhost access requires no login.

## Start

1. Install FFmpeg (with the `libx264` encoder) and make sure `ffmpeg` is on your PATH. The admin service also checks the standard Homebrew locations. Set `ADMIN_FFMPEG_PATH` if FFmpeg is installed elsewhere. From this directory, run `npm ci` the first time.
2. Run `npm start` and open http://127.0.0.1:3001 on your Mac. Press Ctrl+C in the terminal to stop it.

By default the app reads the Azure SQL and storage settings from the sibling API checkout at `../../securitycamera.api/.env`. To use separate credentials, copy `.env.example` to `.env` in this directory and provide the overrides. A dedicated SQL principal with `SELECT` on `dbo.Devices`, `dbo.MediaArchive`, and `dbo.VideoClips` and a read-only blob credential are preferable. The app does not query device token hashes or modify media. Keep credentials private.

Only verified archived media and uploaded legacy alert clips are shown. Alert clips are in their own filter, because some are copies of archive recordings. Media is ordered newest incident first in SAST. The UTC CapturedAt column holds the Pi capture time. Older alerts fall back to SourceCreatedAt. Older archives fall back to stored timestamp metadata, then the SAST recording filename, then archive time. Archive timestamps more than one minute ahead of upload are treated as unreliable. The detail view also shows the archive time. Camera names are shown when available; older archives only contain the name in the filename. Videos are converted to temporary browser-compatible MP4 files for playback and seeking. The app removes each temporary file when its playback response ends. The app logs device ID and source during playback.

## Registered devices

Open **Devices** from the admin navigation. The page lists registered devices
and lets you register a new device, edit its name and location, or deactivate
and reactivate it. Deactivation blocks device API access and preserves the
device's recordings and history.

Device changes are available from the Mac and from the authenticated LAN
console. The admin app gives you the generated device
token once when registering. Copy it to the camera's `DEVICE_TOKEN` setting.
Reactivation enables the device's existing token.

The SQL connection needs `SELECT` access to `dbo.Devices`. For device changes,
configure `ADMIN_MSSQL_CONNECTION_STRING` with an account that also has
`INSERT` on `dbo.Devices` and `UPDATE` on its `Name`, `StreetName`,
`GeoPoint`, `IsActive` and `UpdatedAt` columns. The device geography and
street-name columns come from API migrations 012 and 013.


## Notification recipients

Open **Recipients** to manage names and WhatsApp phone numbers with country
codes. Assign recipients under **Devices**. Assignments apply to the registered
device and cover all its cameras. Deactivate a recipient
to stop notifications and retain their device assignments for reactivation.
Both editors are available through the authenticated LAN console.

Apply API migration 021 to add recipient names. The admin SQL account needs
read access to the devices and read and write access to the recipient tables
`dbo.Users` and `dbo.DeviceUsers`.

## Access from your phone or iPad

Set `ADMIN_LAN_HOST` to the Mac's private Wi-Fi IPv4 address and `ADMIN_LAN_PASSWORD` to a unique password of at least 16 characters in the admin `.env`. Restart the app and open `http://<Mac-IP>:3001/` from the same subnet. The browser prompts for username `admin` and the configured password. Update the address and restart if the Mac gets a new IP.

LAN access uses HTTP. Use it on trusted Wi-Fi and avoid forwarding the port on your router.

## Review clips for replay

Open a recording and expand **Add to replay suite**. Pick the date and time shown at the start of the footage and choose the expected alert. The recording timezone defaults to South Africa. Optionally add notes or record a visibility window in seconds. Every saved replay case is automatically marked as a training candidate. The runner compares model predictions against reviewed object labels. The window is saved as a review annotation.

**Save to replay manifest** pins the original Blob by ETag and SHA-256, copies the clip into the private `camera-replay-fixtures/training-clips/` folder, and links the first recorded archive evidence image when available. The app checks the training copy's SHA-256 before saving the case and reuses matching training copies on repeat saves. The Azure credential needs read access to the archive and read/write access to the private replay container.

The app writes cases through the shared replay API. Set `REPLAY_SCENARIOS_API_URL` and `REPLAY_SCENARIOS_TOKEN` in the admin environment. The runner uses the pinned training copy directly.

When the archive records the live trigger position, the case includes the
capture time and the offset within the original video. Training still requires
clean frames and human-reviewed bounding boxes.

### WhatsApp timing

Select **Alert videos** for a seven-day summary across the selected home's filenames. Select a clip to see each recipient message separately, without phone numbers. The summary averages accepted messages starting at the confirmed detection frame. The delivery average uses only confirmed provider receipts. A missing receipt can mean an older alert or a pending callback. The assessment is part of processing. Additional Pi stages are available for updated senders. The database account needs SELECT on WhatsAppMessages and ClipAssessments for timing to appear.
