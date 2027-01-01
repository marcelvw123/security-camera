#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-$HOME/securitycamera}"
APP_USER="${APP_USER:-$(id -un)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ "$(id -u)" -eq 0 ]; then
  echo "Run this script as ${APP_USER}, not with sudo."
  exit 1
fi

if [ "$(id -un)" != "${APP_USER}" ]; then
  echo "Warning: running as $(id -un), but APP_USER is ${APP_USER}."
  echo "Set APP_USER=$(id -un) if this is intentional."
fi

cd "${APP_DIR}"

echo "Installing system packages..."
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

echo "Creating Python virtual environment..."
if [ ! -d ".venv" ]; then
  "${PYTHON_BIN}" -m venv --system-site-packages .venv
fi

echo "Installing Python dependencies..."
. .venv/bin/activate
pip install --no-cache-dir --upgrade pip
python - <<'PY'
import cv2
import torch
import torchvision

print("OpenCV:", cv2.__version__)
print("Torch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
PY
pip install --no-cache-dir --no-deps -r requirements-headless.txt
pip install --no-cache-dir --no-deps polars ultralytics-thop

if [[ -d models/yolo26n_arm_960 ]]; then
  bash scripts/install_arm_pi.sh
fi

echo "Installing web service for $(id -un)..."
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$unit_dir"
python - "$unit_dir" <<'PYTHON'
from pathlib import Path
import sys

unit = "security-camera-web-user.service"
template = (Path("deploy/systemd") / unit).read_text()
app_dir = Path.cwd()
if app_dir != Path.home() / "securitycamera":
    template = template.replace("%h/securitycamera", str(app_dir).replace("%", "%%"))
(Path(sys.argv[1]) / unit).write_text(template)
PYTHON
systemctl --user daemon-reload

echo "Complete the model, dependency and .env setup in RASPBERRY_PI_INSTALL.md."
echo "Before starting, stop any previous camera instance and disable legacy timers."
echo "  loginctl enable-linger $(id -un)"
echo "  systemctl --user enable --now security-camera-web-user.service"
echo "  journalctl --user -u security-camera-web-user.service -f"
