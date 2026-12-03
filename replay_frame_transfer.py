"""Save a detector PNG to the shared cloud replay suite."""
from datetime import datetime
import os
from pathlib import Path
import re
from urllib.error import HTTPError
from zoneinfo import ZoneInfo

from cloud_upload import CloudUploadConfig
from replay_scenarios_client import upload_fixture

FRAME_NAME = re.compile(r'frame_(\d{20})_[A-Za-z0-9_-]+_([0-9a-f]{32})\.png')


def transfer_frame(path: Path, recorded_at: str):
    filename = FRAME_NAME.fullmatch(path.name)
    if not filename:
        raise ValueError('Choose a valid frame.')
    recorded = datetime.fromisoformat(recorded_at)
    if recorded.tzinfo is None:
        recorded = recorded.replace(tzinfo=ZoneInfo('Africa/Johannesburg'))
    config = CloudUploadConfig.from_environment()
    if config is None:
        raise ValueError('Configure this camera’s cloud API connection before saving replay frames.')
    fields = {'id': f'analyzed-{filename[2]}', 'filename': path.name, 'recorded_at': recorded.isoformat()}
    try:
        with path.open('rb') as frame:
            return upload_fixture(fields, frame, os.fstat(frame.fileno()).st_size,
                                  device=config, timeout=20)['status']
    except HTTPError as error:
        if error.code == 409:
            return 'already_saved'
        raise
