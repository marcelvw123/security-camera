#!/usr/bin/env bash
# Install alongside update.sh as the unprivileged Pi camera account.
set -euo pipefail
[[ $(id -u) != 0 && $(uname -m) == aarch64 ]]
bin="$HOME/.local/lib/securitycamera-ota"
units="$HOME/.config/systemd/user"
mkdir -p "$bin" "$units"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL --retry 3 https://github.com/sigstore/cosign/releases/download/v3.1.7/cosign-linux-arm64 -o "$tmp/cosign"
echo "c84ae4e7cf6e53144927a255cc74f160d737d916332d2e78eec681ec33b90977  $tmp/cosign" | sha256sum -c -
install -m755 "$tmp/cosign" "$bin/cosign"
install -m755 "$(dirname "$0")/update.sh" "$bin/update.sh"
cat > "$units/security-camera-update.service" <<'UNIT'
[Unit]
Description=Install a verified camera release when idle
[Service]
Type=oneshot
ExecStart=%h/.local/lib/securitycamera-ota/update.sh
TimeoutStartSec=15min
UNIT
cat > "$units/security-camera-update.timer" <<'UNIT'
[Unit]
Description=Check for signed camera releases once a day
[Timer]
OnCalendar=*-*-* 11:00:00
RandomizedDelaySec=30min
Persistent=true
[Install]
WantedBy=timers.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now security-camera-update.timer
