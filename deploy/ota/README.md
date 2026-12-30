# Raspberry Pi Connect releases

Use **Actions → Package Raspberry Pi Connect → Run workflow** on main for a test build. A push to main that changes the packaging code also builds a test artifact. For monthly releases, push a version tag such as `v1.5.0` on the tested commit. Tags must match `vMAJOR.MINOR.PATCH` with an optional suffix such as `-rc.1`.

Download the artifact from the successful workflow run, unzip it and verify the archive against the SHA-256 in the run summary. In the extracted folder run `shasum -a 256 -c *.sha256`. Upload only the `.tar.zst` file using **Deploy** in Raspberry Pi Connect. Builds never contact a camera, create tags or publish GitHub Releases. Archive copies you need beyond GitHub's artifact retention period.

## Pilot on one idle Pi first

- Use a clean, provisioned Pi running the stock user unit in `~/.config/systemd/user/security-camera-web-user.service`, with the app in `~/securitycamera`, health on localhost port 8080, and one camera service user. Enable [Connect remote updates](https://www.raspberrypi.com/documentation/services/connect.html) first. The package uses the transitional OTA format and is unsigned. Devices requiring trusted signing keys will need a signed build.
- Confirm the existing virtual environment, Node, FFmpeg and models support the release. These are code-only updates. They overwrite matching runtime files, including local edits, and leave obsolete files in place. Avoid mixing Git pulls and OTA on a device. No credentials, recordings, models or device configuration belong in the package.
- Connect runs the installer as root. It drops privileges to the service account before extracting the app. It aborts on a failed preflight or active recording/processing. Retry later if busy. A recording can begin between the check and shutdown. Expect a short monitoring gap.
- The installer saves replaced files in a new `.ota-backup-*` folder under the app and tries to restore them on activation or camera health failure. This cannot guarantee recovery from power loss or service manager failure. Keep a separate recovery path. Remove old backups after verifying the update.
- Confirm the expected commit in `~/securitycamera/OTA_VERSION`, the live feeds, detection and recording before updating other Pis. If an update fails, check the Connect deployment and service journal before retrying.

For a local build on Linux, use Python 3.11+, GNU tar, zstd, sha256sum and the pinned otamaker in the workflow. Run `deploy/ota/build.sh build-$(git rev-parse --short HEAD)` from a clean checkout. The runtime files come from HEAD. Output goes to `dist/ota/`.
