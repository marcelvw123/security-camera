"""Run from the Pi desktop session. HDMI changes never control the camera service."""
import fcntl
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

URL = "http://127.0.0.1:8080/tv"


def connected(root=Path("/sys/class/drm")):
    for status in root.glob("card*-HDMI-A-*/status"):
        try:
            if status.read_text().strip() == "connected":
                return True
        except OSError:
            continue
    return False


def ready():
    try:
        with urlopen(URL, timeout=2) as response:
            return response.status == 200
    except (OSError, URLError):
        return False


def stop(browser):
    if browser and browser.poll() is None:
        browser.terminate()
        try:
            browser.wait(timeout=5)
        except subprocess.TimeoutExpired:
            browser.kill()
            browser.wait()


def watch(binary, profile):
    profile.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (profile / "watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        browser = None
        try:
            while True:
                if not connected():
                    stop(browser)
                    browser = None
                elif (browser is None or browser.poll() is not None) and ready():
                    browser = subprocess.Popen([
                        binary, "--user-data-dir=" + str(profile), "--kiosk",
                        "--no-first-run", "--no-default-browser-check", "--disable-session-crashed-bubble",
                        "--disable-extensions", "--disable-background-networking", URL])
                    time.sleep(3)
                time.sleep(2)
        finally:
            stop(browser)


def autostart(path, enable):
    marker = "# security-camera-tv"
    existing = path.read_text() if path.exists() else ""
    lines = [line for line in existing.splitlines() if not line.endswith(marker)]
    if enable:
        app = shlex.quote(str(Path(__file__).resolve()))
        lines.append(f"/usr/bin/python3 {app} & {marker}")
    if enable or existing:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(line + "\n" for line in lines))


if __name__ == "__main__":
    config = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config"))
    startup = config / "labwc" / "autostart"
    if sys.argv[1:] == ["--remove"]:
        autostart(startup, False)
        print("TV autostart removed. Log out to end the current session.")
        sys.exit(0)
    chromium = shutil.which("chromium") or shutil.which("chromium-browser")
    if not chromium:
        sys.exit("Install Chromium on Raspberry Pi OS Desktop first.")
    if sys.argv[1:] == ["--install"]:
        if not shutil.which("labwc"):
            sys.exit("Automatic startup requires the labwc desktop.")
        autostart(startup, True)
        print("TV mode enabled for the next labwc desktop login.")
    elif not sys.argv[1:]:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        watch(chromium, config / "security-camera-tv")
    else:
        sys.exit("Usage: python3 tv_kiosk.py [--install | --remove]")
