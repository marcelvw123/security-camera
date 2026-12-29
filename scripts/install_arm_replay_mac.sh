#!/bin/bash
# Local Apple silicon build of Arm's Pi runtime for replay only.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -sm) == 'Darwin arm64' ]] || { echo "Requires Apple silicon macOS" >&2; exit 1; }
root=$PWD
envdir=$root/.venv-arm960
checkpoint=$root/models/yolo26n.pt
echo "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef  $checkpoint" | shasum -a 256 -c -
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3.12 -m venv "$envdir"
python=$envdir/bin/python
"$python" -m pip install numpy==2.2.4 opencv-python-headless==4.10.0.84
cd "$work"
tag=yolo26-raspberry-pi-5-v0.2.0
curl -fsSL "https://codeload.github.com/arm/Optimized-Runtimes/tar.gz/refs/tags/$tag" | tar -xz
cd "Optimized-Runtimes-$tag/yolo26-raspberry-pi-5"
# Replace Linux/GNU toolchain checks and ELF-only link flags for Apple Clang.
sed -i '' -e '/^if(NOT CMAKE_SYSTEM_NAME/,/^endif()/d' \
    -e '/^if(NOT CMAKE_C_COMPILER_ID/,/^endif()/d' \
    -e '/^target_link_options(arm_yolo26n PRIVATE/,/--cref/d' \
    -e 's/-mno-fix-cortex-a53-843419//;s/-Werror//g' src/runtime/CMakeLists.txt
cmake -S src/runtime -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build --target arm_yolo26n -j 6
cp -R src/runtime/api/python/arm_yolo26n "$envdir/lib/python3.12/site-packages/"
cp -L build/libarm-yolo26n.dylib "$envdir/lib/"
PYTHONPATH=src "$python" -m converter.export_yolo26n --checkpoint "$checkpoint" --resolution 960 --output-dir "$envdir/yolo26n_arm_960"
cd "$root"
"$python" -c 'import replay_object_checks as r; r.load_replay_model(r.ARM_MODEL)'
