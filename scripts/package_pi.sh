#!/usr/bin/env bash
set -euo pipefail
PACKAGE_PATH="${PACKAGE_PATH:-/private/tmp/securitycamera-pi.tar.gz}"
case "$PACKAGE_PATH" in /*) ;; *) PACKAGE_PATH="$PWD/$PACKAGE_PATH" ;; esac
cd "$(dirname "$0")/.."
source deploy/ota/runtime_files.sh
# Package committed code only. Models and device settings are provisioned separately.
git archive --format=tar.gz --output="$PACKAGE_PATH" HEAD -- "${runtime_files[@]}" \
  headless.py requirements-headless.txt scripts/install_pi.sh deploy/systemd \
  deploy/ota/enroll.sh deploy/ota/update.sh RASPBERRY_PI_INSTALL.md .env.example
echo "Created $PACKAGE_PATH"
