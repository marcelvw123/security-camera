#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
wheel=arm_yolo26n-0.2.0-py3-none-manylinux_2_41_aarch64.whl
dir=models/yolo26n_arm_960
mkdir -p models
if [[ ! -f models/$wheel ]]; then
  curl -fsSL --retry 3 "https://github.com/arm/Optimized-Runtimes/releases/download/yolo26-raspberry-pi-5-v0.2.0/$wheel" -o "models/$wheel.tmp"
  mv "models/$wheel.tmp" "models/$wheel"
fi
sha256sum -c <<SUMS
4a834f9d9149f5f71426be859da889bc24ccc8c4852cd4d9e2d0af08e5bf6382  models/$wheel
77d785474152d4c17599fb9e2008c3700b75a224dde66e39da9ebf61c9b52cf5  $dir/manifest.json
0cca1545d6c554c88ec3101a29675b30710ac0a6c60b8fda84d8cccae2a59813  $dir/model.bin
SUMS
.venv/bin/python -m pip install --only-binary=:all: "models/$wheel"
.venv/bin/python - <<'PY'
from pathlib import Path
import numpy as np
from app_config import load_dotenv
from object_detection import Arm960, load_live_model, live_model_path, MotionView
load_dotenv()
model = load_live_model(live_model_path(Path.cwd()))
if not isinstance(model, Arm960) or not model._can_preview:
    raise SystemExit('Arm 960 preview unavailable. Check model files and OBJECT_MODEL_PATH.')
images = []
model.preview_enabled = True
model.on_input = images.append
view = MotionView(model, [(60, 60, 50, 50)], dict(display_ratio=16/9, mirror=False))
view.predict(np.zeros((360, 640, 3), np.uint8))
if view.metadata['mode'] != 'motion_zoom' or not images or images[0].shape != (960,960,3):
    raise SystemExit('Missing 960x960 motion zoom preview')
print('Arm 960 motion zoom and input preview verified')
PY
