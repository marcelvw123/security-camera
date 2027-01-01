#!/usr/bin/env bash
# Provision a new Pi 5 running 64-bit Raspberry Pi OS Trixie.
set -euo pipefail
cd "$HOME/securitycamera"
[[ $(uname -m) == aarch64 && $(id -u) != 0 ]] || { echo "Run as the Pi user on arm64"; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info[:2] != (3,13))' || { echo 'Arm runtime requires Python 3.13'; exit 1; }
[[ ! -e .env || -e .setup-pending ]] || { echo "Device already configured"; exit 1; }
touch .setup-pending
if ! command -v ffmpeg >/dev/null || ! command -v curl >/dev/null || ! python3 -c 'import ensurepip'; then
  sudo apt update
  sudo apt install -y python3-venv ffmpeg curl
fi
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.10.0+cpu torchvision==0.25.0+cpu opencv-python==4.13.0.92 ultralytics==8.4.61 \
  ncnn==1.0.20261020 nodejs-wheel==24.19.0
.venv/bin/node --check hikvision/bridge.js
umask 077
if [[ ! -e .env ]]; then
  printf '%s\n' OBJECT_DETECTION_ENABLED=true WHATSAPP_OBJECT_ALERTS_ENABLED=false MEDIA_ARCHIVE_ENABLED=false > .env
fi
bash scripts/install_arm_pi.sh
unit=security-camera-web-user.service
dest="$HOME/.config/systemd/user"
mkdir -p "$dest/$unit.d"
cp "deploy/systemd/$unit" "$dest/"
printf '[Service]\nEnvironment=PATH=%s/securitycamera/.venv/bin:/usr/local/bin:/usr/bin:/bin\n' "$HOME" > "$dest/$unit.d/venv.conf"
systemctl --user daemon-reload
loginctl --no-ask-password enable-linger "$(id -un)" || sudo loginctl enable-linger "$(id -un)"
systemctl --user enable --now "$unit"
for i in {1..60}; do
  if curl -fs http://127.0.0.1:8080/api/health >/dev/null && systemctl --user is-active --quiet "$unit" &&
     curl -fs http://127.0.0.1:8080/api/detector/queue | .venv/bin/python -c 'import json,sys; sys.exit((json.load(sys.stdin) or {}).get("status")!="ready")'; then
    unlink .setup-pending
    echo "Camera console ready at http://$(hostname -I | awk '{print $1}'):8080"
    exit 0
  fi
  sleep 1
done
journalctl --user -u "$unit" -n 25 --no-pager
exit 1
