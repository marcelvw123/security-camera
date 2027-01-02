#!/usr/bin/env bash
# From a verified checkout/archive, run as the existing camera service user.
set -euo pipefail
cd "$(dirname "$0")/.."
revision=${1:?release commit}
device=${2:?device ID}
recipient=${3:?DeviceUsers assignment UUID}
cameras=${4:?comma-separated camera IDs or literal wildcard}
[[ $revision =~ ^[0-9a-f]{40}$ && $recipient =~ ^[A-Fa-f0-9-]{36}$ && $device =~ ^[a-zA-Z0-9_-]+$ ]]
[[ $cameras == '*' || $cameras =~ ^[a-zA-Z0-9_.,:-]+$ ]]
app=$HOME/securitycamera
grep -Fxq "DEVICE_ID=$device" "$app/.env" || { echo 'Unexpected device, stopping'; exit 1; }
grep -q '^DEVICE_TOKEN=.' "$app/.env"
venv=$HOME/.venvs/iris-live
if [[ ! -x $venv/bin/python ]]; then python3 -m venv "$venv"; fi
"$venv/bin/python" -m pip install --only-binary=:all: -q -r live/requirements.txt
"$venv/bin/python" -c 'import aiortc, aiohttp, av'
"$venv/bin/python" -m py_compile live/iris_live.py
source deploy/ota/runtime_files.sh
work=$(mktemp -d)
printf 'build-%.12s\n%s\n' "$revision" "$revision" > "$work/OTA_VERSION"
tar -cf "$work/app.tar" "${runtime_files[@]}" -C "$work" OTA_VERSION
cp deploy/ota/install.py "$work/"
if ! grep -Fxq "$revision" "$app/OTA_VERSION"; then
  (cd "$work" && python3 install.py)
fi
install -d "$app/live" "$HOME/.config/systemd/user"
install -m 644 live/iris_live.py live/requirements.txt "$app/live/"
install -m 644 deploy/systemd/iris-live.service "$HOME/.config/systemd/user/"
umask 077
printf 'IRIS_LIVE_RECIPIENT=%s\nIRIS_LIVE_CAMERA=%s\n' "$recipient" "$cameras" > "$work/live.env"
install -m 600 "$work/live.env" "$HOME/.config/iris-live.env"
systemctl --user daemon-reload
systemctl --user enable iris-live.service
systemctl --user restart iris-live.service
sleep 4
systemctl --user is-active iris-live.service
cat "$app/OTA_VERSION"
