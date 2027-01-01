"""Reviewable import suggestions derived from filenames and capture metadata."""
from dataclasses import dataclass
from pathlib import Path
import re

from .metadata import scan
from .panorama_time import capture_local_time
from .project import Role
from .sky_sessions import capture_session

NAMED_ROLES = {
    'dark-flat': Role.DARK_FLAT, 'dark flat': Role.DARK_FLAT, 'darkflat': Role.DARK_FLAT,
    'bias': Role.BIAS, 'dark': Role.DARK, 'flat': Role.FLAT, 'foreground': Role.GROUND,
    'focus': Role.FOCUS, 'hdr': Role.HDR, 'sky': Role.SKY, 'panel': Role.PANEL,
}


@dataclass(frozen=True)
class Suggestion:
    frame: str
    role: Role | None
    group: str
    reason: str
    session: str = ''


def capture_time(metadata):
    return capture_local_time(metadata.get('capture_time'), metadata.get('timezone'))


def suggest(project, selected, job):
    possibilities, streams = {}, {}
    selected_ids = {frame.id for frame in selected}
    for frame in selected:
        job.check()
        path = frame.inspect(project.root)
        meta = scan(path, gps=False) | frame.metadata
        name = Path(meta.get('source_name', path.name)).stem.casefold()
        role = None
        reason = []
        for token, candidate in NAMED_ROLES.items():
            if re.match(r'^' + re.escape(token) + r'(?=[_\-\s\d]|$)', name):
                role = candidate
                reason.append('filename prefix')
                break
        filter_id = str(meta.get('filter', '')).lower()
        if re.search(r'(?:^|[\s_-])(?:ha|h-alpha|656(?:\.3)?)(?:$|[\s_-])', filter_id):
            role = Role.HA
            reason = ['declared narrowband filter']
        capture = capture_time(meta)
        if capture is not None and meta.get('camera_model') and role not in {Role.DARK, Role.FLAT, Role.BIAS, Role.DARK_FLAT}:
            key = tuple(meta.get(name) for name in ('camera_model', 'lens', 'focal_length', 'aperture', 'filter',
                                                    'focus_distance', 'exposure')) + (frame.tracked, capture.tzinfo is not None)
            streams.setdefault(key, []).append((capture, frame.id))
        session = capture_session(frame, meta)
        suggested_session = ''
        if not frame.session and session.origin == 'recorded night' and role not in {Role.DARK, Role.FLAT, Role.BIAS, Role.DARK_FLAT}:
            suggested_session = session.name
            reason.append('recorded capture night')
        possibilities[frame.id] = {'role': role, 'group': '', 'reason': reason, 'session': suggested_session}
    group = 0
    for stream in streams.values():
        stream.sort()
        batches, active = [], []
        for capture, id_ in stream:
            if active and abs((capture-active[-1][0]).total_seconds()) > 25*60:
                batches.append(active)
                active = []
            active.append((capture, id_))
        batches.append(active)
        for batch in batches:
            if len(batch) < 2:
                continue
            group += 1
            for capture, id_ in batch:
                possibilities[id_]['group'] = f'Capture {group}'
                possibilities[id_]['reason'].append('matching optics and exposure within 25 minutes' +
                                                   (' on the recorded local clock' if capture.tzinfo is None else ''))
    return [Suggestion(id_, values['role'], values['group'], ' and '.join(values['reason']), values['session'])
            for id_, values in possibilities.items() if id_ in selected_ids and (values['role'] or values['group'] or values['session'])]
