#!/usr/bin/env bash
set -euo pipefail
export COPYFILE_DISABLE=1
cd "$(dirname "$0")/../.."
version=${1:?provide vX.Y.Z or build-<commit>}
[[ $version =~ ^(v[0-9]+\.[0-9]+\.[0-9]+(-[a-zA-Z0-9.-]+)?|build-[0-9a-f]{7,40})$ ]] || {
  echo "Invalid release version" >&2; exit 1;
}
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p dist/ota
outfile="$PWD/dist/ota/securitycamera-$version.tar.zst"

# Only committed runtime files, even if the checkout contains private device data.
git archive --format=tar HEAD -- ':(top,glob)*.py' assessment-view.js \
  hikvision/LICENSE ':(top,glob)hikvision/*.js' > "$stage/app.tar"
printf '%s %s\n' "$version" "$(git rev-parse HEAD)" > "$stage/OTA_VERSION"
if [[ -n ${SOURCE_DATE_EPOCH:-} ]]; then
  touch -d "@$SOURCE_DATE_EPOCH" "$stage/OTA_VERSION"
fi
tar -rf "$stage/app.tar" -C "$stage" OTA_VERSION
mkdir "$stage/check"
tar -xf "$stage/app.tar" -C "$stage/check"
test -s "$stage/check/webapp.py"
test -s "$stage/check/hikvision/bridge.js"
python3 -m compileall -q "$stage/check" deploy/ota/install.py
install -m 755 deploy/ota/install.py "$stage/install.py"
cat > "$stage/release.yaml" <<YAML
artefact:
  name: securitycamera
  version: $version
  device_type: rpi
  payloads:
    - name: app.tar
      type: tmpfile
    - name: install.py
      type: script
YAML
otamaker -t -w -C "$stage" "$stage/release.yaml" "$outfile"
zstd -t "$outfile"
mkdir "$stage/verify"
zstd -dc "$outfile" | tar -xf - -C "$stage/verify"
for member in app.tar install.py; do
  cmp "$stage/$member" "$stage/verify/$member"
done
test -s "$stage/verify/_manifest_.yaml"
test -s "$stage/verify/_contents_.yaml"
(cd dist/ota && sha256sum "$(basename "$outfile")" > "$(basename "$outfile").sha256")
PYTHONPATH=deploy/ota python3 - "$stage" <<'PY'
import sys, tarfile
from pathlib import Path
from install import stage_files
root = Path(sys.argv[1])
with tarfile.open(root / "verify/app.tar") as archive:
    stage_files(archive, root / "dry-run")
PY
