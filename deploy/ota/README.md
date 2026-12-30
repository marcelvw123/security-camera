# Camera releases

Push a stable version tag such as `v1.5.0` on a tested commit. GitHub Actions builds the Connect archive, verifies its transfer, signs the file with the workflow identity and publishes it on a public GitHub Release. Only stable tag pushes publish. Main packaging changes, prerelease tags like `v1.5.0-rc.1` and manual runs test the build. Protect the release tags and workflow against unauthorised changes.

## Personal Connect and automatic delivery

Personal Connect has no deployment API. Use its remote shell once to run `bash deploy/ota/enroll.sh` from a trusted checkout as the camera user on 64-bit Raspberry Pi OS. Both shell scripts must be present. Requires curl, Python 3, flock, GNU tar, zstd and an active user systemd manager with lingering. The script downloads a pinned ARM64 Cosign binary and installs a user timer. No GitHub login or Connect OTA permissions are needed.

The timer checks GitHub once daily between 11:00 and 11:30 Pi time, catching up missed runs after boot. To try now run `systemctl --user start security-camera-update.service`. Inspect `journalctl --user -u security-camera-update.service`. Disable future checks with `systemctl --user disable --now security-camera-update.timer`. The updater verifies the workflow, repository and exact tag before extracting code. Installed stable releases are never automatically downgraded. A busy Pi retries on the next scheduled check.

## Pilot on one Pi first

Use an existing provisioned installation in `~/securitycamera` with one active user unit named `security-camera-web-user.service` or `security-camera-web.service` and health on localhost port 8080. The signed file also remains usable manually with Connect OTA on devices that accept unsigned internal manifests. The external Sigstore bundle is verified by the automatic updater.
- Confirm the existing virtual environment, Node, FFmpeg and models support the release. These are code-only updates. They overwrite matching runtime files, including local edits, and leave obsolete files in place. Avoid mixing Git pulls and OTA on a device. No credentials, recordings, models or device configuration belong in the package.
- The automatic updater runs as the camera user. It aborts on a failed preflight or active recording/processing. Retry later if busy. A recording can begin between the check and shutdown. Expect a short monitoring gap.
- The installer saves replaced files in a new `.ota-backup-*` folder under the app and tries to restore them on activation or camera health failure. This cannot guarantee recovery from power loss or service manager failure. Keep a separate recovery path. Remove old backups after verifying the update.
- Confirm the expected commit in `~/securitycamera/OTA_VERSION`, the live feeds, detection and recording before updating other Pis. If an update fails, check the Connect deployment and service journal before retrying.

For a local build on Linux, use Python 3.11+, GNU tar, zstd, sha256sum and the pinned otamaker in the workflow. Run `deploy/ota/build.sh build-$(git rev-parse --short HEAD)` from a clean checkout. The runtime files come from HEAD. Output goes to `dist/ota/`.
