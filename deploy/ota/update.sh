#!/usr/bin/env bash
# Run as the camera user. Only a stable tag signed by this workflow is installable.
set -euo pipefail
umask 077
repo=marcelvw123/security-camera
base="https://github.com/$repo"
app="$HOME/securitycamera"
bin="$HOME/.local/lib/securitycamera-ota"
exec 9>"$bin/update.lock"
flock -n 9 || exit 1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
fetch() {
  curl -fsSL --proto '=https' --max-time 120 --retry 2 "$1" -o "$2"
}
fetch "https://api.github.com/repos/$repo/releases/latest" latest.json
tag=$(python3 -c 'import json; print(json.load(open("latest.json"))["tag_name"])')
[[ $tag =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || exit 1
if [[ -e "$app/OTA_VERSION" ]]; then
  read -r current commit < "$app/OTA_VERSION"
  if [[ "$current" == v* && $(printf '%s\n' "$current" "$tag" | sort -V | tail -1) == "$current" ]]; then
    echo "Already on $current or newer"
    exit 0
  fi
fi
fetch "$base/releases/download/$tag/securitycamera-$tag.tar.zst" package.tar.zst
fetch "$base/releases/download/$tag/package.sigstore.json" bundle.json
"$bin/cosign" verify-blob --bundle bundle.json --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity "$base/.github/workflows/pi-connect.yml@refs/tags/$tag" package.tar.zst
tar --zstd -xf package.tar.zst app.tar install.py
[[ "$(tar -xOf app.tar OTA_VERSION | cut -d' ' -f1)" == "$tag" ]]
python3 -I install.py
echo "Installed $tag"
