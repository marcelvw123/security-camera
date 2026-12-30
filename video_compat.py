import os
import shutil
from typing import Optional


def ffmpeg_executable() -> Optional[str]:
    configured_path = os.getenv("FFMPEG_PATH", "").strip()
    if configured_path:
        return configured_path

    return shutil.which("ffmpeg")
