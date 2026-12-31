"""Per-clip summary of completed sampled object checks, stored beside recordings."""
from datetime import datetime, timezone
import json
import logging
import os
import tempfile
from pathlib import Path


def metadata_path(clip_path):
    return Path(str(clip_path) + '.detections.json')


def load_metadata(clip_path):
    try:
        data = json.loads(metadata_path(clip_path).read_text())
        if data.get('version') != 1 or not isinstance(data.get('objects'), list):
            return None
        return data
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def write_metadata(clip_path, data):
    path = metadata_path(clip_path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix='.motion_metadata_', delete=False) as out:
            temporary = out.name
            json.dump(data, out)
            out.flush()
        os.replace(temporary, path)
    except OSError:
        logging.exception('Could not save motion clip detection summary')
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def capture_utc(data):
    # Prefer the first alert frame to the start of its containing recording.
    events = data.get('alert_events') or []
    for value in ((events[0].get('captured_at') if events else None), data.get('captured_at')):
        try:
            stamp = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace('Z', '+00:00'))
            if stamp.tzinfo is not None:
                return stamp.astimezone(timezone.utc).isoformat()
        except (AttributeError, TypeError, ValueError, OverflowError):
            continue
    return None


def start_metadata(clip_path, captured_at=None, *, recording=True, camera=None, labels=()):
    data = {'version': 1, 'recording': recording, 'samples': 0, 'objects': []}
    if camera:
        data['camera'] = camera
    if labels:
        data['objects'] = sorted(set(labels))
    stamp = capture_utc({'captured_at': captured_at})
    if stamp:
        data['captured_at'] = stamp
    write_metadata(clip_path, data)


def update_metadata(clip_path, labels, evidence=None, alerts=None, decisions=None, associations=None, crop_comparison=None):
    data = load_metadata(clip_path)
    if data is None or not data.get('recording'):
        return
    data['samples'] += 1
    data['objects'] = sorted(set(data['objects']) | {str(label) for label in labels if label})
    if alerts:
        data.setdefault('alert_events', []).extend(alerts)
        data['alert_objects'] = sorted(set(data.get('alert_objects', [])) | {event['label'] for event in alerts})
    if decisions:
        data.setdefault('alert_decisions', []).extend(decisions)
        data['alert_decisions'] = data['alert_decisions'][-100:]
    if associations:
        data.setdefault('motion_associations', []).extend(associations)
        data['motion_associations'] = data['motion_associations'][-100:]
    if crop_comparison is not None:
        data.setdefault('crop_comparisons', []).append(crop_comparison)
        data['crop_comparisons'] = data['crop_comparisons'][-100:]
    if labels:
        if evidence:
            name = Path(evidence).name
            data.setdefault('evidence', []).append(name)
        else:
            data['evidence_unavailable'] = True
    write_metadata(clip_path, data)


def finish_metadata(clip_path, *, trigger_offset_seconds=None, trigger_frame_index=None):
    data = load_metadata(clip_path)
    if data is not None:
        data['recording'] = False
        if isinstance(trigger_offset_seconds, (float, int)) and data.get('alert_events'):
            data['alert_events'][0]['live_trigger_offset_seconds'] = trigger_offset_seconds
            if trigger_frame_index is not None:
                data['alert_events'][0]['detection_frame_index'] = trigger_frame_index
        write_metadata(clip_path, data)


def title_for_metadata(data):
    if data is None:
        return 'Object detection not recorded'
    objects = data.get('objects', [])
    if objects:
        return 'Object detected: ' + ', '.join(str(x) for x in objects) + (' (some images unavailable)' if data.get('evidence_unavailable') else '')
    if data.get('recording'):
        return 'Recording; object detection in progress'
    if data.get('samples', 0):
        return 'No objects detected in sampled frames'
    return 'Object detection not checked'
