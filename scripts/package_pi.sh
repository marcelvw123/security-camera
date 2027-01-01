#!/usr/bin/env bash
set -euo pipefail
PACKAGE_PATH="${PACKAGE_PATH:-/private/tmp/securitycamera-pi.tar.gz}"
case "$PACKAGE_PATH" in /*) ;; *) PACKAGE_PATH="$PWD/$PACKAGE_PATH" ;; esac
cd "$(dirname "$0")/.."
source deploy/ota/runtime_files.sh
if [[ ${1:-} == --first-install ]]; then
  python3 scripts/package_first_pi.py "$PACKAGE_PATH" "${runtime_files[@]}"
  echo "Created first-install package $PACKAGE_PATH"
  exit 0
fi
# Package committed code only. Models and device settings are provisioned separately.
if git cat-file -e HEAD:scripts/install_arm_pi.sh 2>/dev/null; then
  runtime_files+=(scripts/install_arm_pi.sh)
fi
git archive --format=tar.gz --output="$PACKAGE_PATH" HEAD -- "${runtime_files[@]}" \
  headless.py requirements-headless.txt scripts/install_pi.sh deploy/systemd \
  deploy/ota/enroll.sh deploy/ota/update.sh RASPBERRY_PI_INSTALL.md .env.example
echo "Created $PACKAGE_PATH"
