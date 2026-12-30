#!/usr/bin/python3
"""Connect runs this script as root in its temporary payload directory."""
import json
import os
from pathlib import Path
import pwd
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from urllib.request import urlopen

UNIT = "security-camera-web-user.service"


UNITS = (UNIT, "security-camera-web.service")


def service(action):
    subprocess.run(["systemctl", "--user", action, UNIT], check=True)


def health():
    with urlopen("http://127.0.0.1:8080/api/health", timeout=20) as response:
        data = json.load(response)
    if data["selected_not_running"]:
        raise RuntimeError("Selected cameras missing")
    for camera in data["cameras"]:
        if (camera["frame_age_seconds"] > 15 or camera["status"].startswith("error")
                or camera["object_detection_status"] == "error"):
            raise RuntimeError("Camera or detector unhealthy")
    return data["cameras"]


def wait_ready(expected):
    # A new worker's frame timestamp starts at creation. Allow time for it to age.
    time.sleep(16)
    for _ in range(30):
        try:
            if {c["source_id"] for c in health()} == expected:
                return
        except (OSError, ValueError, RuntimeError):
            pass
        time.sleep(2)
    raise RuntimeError("Camera health check timed out")


def stage_files(archive, stage):
    for item in archive:
        if item.isdir() and item.name == "hikvision":
            continue
        if not item.isfile() or not re.fullmatch(
                r"[a-zA-Z0-9_]+\.py|assessment-view\.js|hikvision/(LICENSE|[a-zA-Z0-9_-]+\.js)|OTA_VERSION",
                item.name):
            raise ValueError("Unexpected application payload")
        path = stage / item.name
        path.parent.mkdir(exist_ok=True)
        with archive.extractfile(item) as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if path.suffix == ".py":
            compile(path.read_bytes(), item.name, "exec")
    for required in ("webapp.py", "OTA_VERSION", "hikvision/bridge.js", "assessment-view.js"):
        if not (stage / required).is_file():
            raise ValueError("Incomplete application payload")


def activate(app, stage, backup):
    files = [path.relative_to(stage) for path in stage.rglob("*") if path.is_file()]
    if (app / "hikvision").is_symlink():
        raise RuntimeError("Unexpected symlink in application")
    for name in files:
        dst = app / name
        if dst.is_symlink() or (dst.exists() and not dst.is_file()):
            raise RuntimeError("Unexpected application path")
        if dst.exists():
            (backup / name).parent.mkdir(exist_ok=True)
            shutil.copy2(dst, backup / name)
    service("is-active")
    cameras = health()
    if any(c["recording"] or c["object_recording"] or c["object_processing"] for c in cameras):
        raise RuntimeError("Recording or processing in progress. Retry when idle.")
    expected = {c["source_id"] for c in cameras}
    service("stop")
    try:
        for name in files:
            (app / name).parent.mkdir(exist_ok=True)
            os.replace(stage / name, app / name)
        service("start")
        wait_ready(expected)
    except Exception:
        print("Update failed. Restoring previous files.", flush=True)
        service("stop")
        for name in files:
            if (backup / name).exists():
                shutil.copy2(backup / name, app / name)
            else:
                (app / name).unlink(missing_ok=True)
        service("start")
        wait_ready(expected)
        raise


def install(payload, app):
    global UNIT
    active = []
    for name in UNITS:
        if subprocess.run(["systemctl", "--user", "is-active", "--quiet", name]).returncode == 0:
            active.append(name)
    if len(active) != 1:
        raise RuntimeError("Expected exactly one active camera service")
    UNIT = active[0]
    working = subprocess.check_output(["systemctl", "--user", "show", UNIT,
                                       "-p", "WorkingDirectory", "--value"], text=True).strip()
    if not working or Path(working).resolve() != app.resolve():
        raise RuntimeError("Unexpected camera service directory")
    os.chdir(app)
    with tempfile.TemporaryDirectory(dir=app) as tmp:
        root = Path(tmp)
        stage = root / "stage"
        with tarfile.open(fileobj=payload, mode="r:") as archive:
            stage_files(archive, stage)
        backup = Path(tempfile.mkdtemp(prefix=".ota-backup-", dir=app))
        print(f"Previous files saved in {backup}", flush=True)
        activate(app, stage, backup)


def main():
    with open("app.tar", "rb") as payload:
        if os.getuid() == 0:
            users = [u for u in pwd.getpwall() if u.pw_uid >= 1000 and
                     any((Path(u.pw_dir) / ".config/systemd/user" / unit).is_file()
                         for unit in UNITS)]
            if len(users) != 1:
                raise RuntimeError("Expected one user with the installed camera service")
            user, = users
            os.initgroups(user.pw_name, user.pw_gid)
            os.setgid(user.pw_gid)
            os.setuid(user.pw_uid)
            os.environ.update(HOME=user.pw_dir, USER=user.pw_name,
                              XDG_RUNTIME_DIR=f"/run/user/{user.pw_uid}",
                              DBUS_SESSION_BUS_ADDRESS=f"unix:path=/run/user/{user.pw_uid}/bus")
        install(payload, Path.home() / "securitycamera")


if __name__ == "__main__":
    main()
