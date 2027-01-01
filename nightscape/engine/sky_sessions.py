"""Capture-session compatibility and exposure-adjusted stellar measurements."""
from dataclasses import dataclass
from datetime import timedelta

import numpy as np

from .core import ProcessingError
from .geometry import nearest_matches
from .numerics import robust_sigma
from .panorama_time import capture_local_time
from .project import Role


@dataclass(frozen=True)
class CaptureSession:
    name: str
    origin: str


def capture_session(frame, metadata):
    if frame.session.strip():
        return CaptureSession(' '.join(frame.session.split()), 'assigned')
    clock = metadata.get('capture_time')
    time = capture_local_time(clock, metadata.get('timezone')) if isinstance(clock, str) and len(clock.strip()) > 10 else None
    if time is not None:
        try:
            night = (time-timedelta(hours=12)).date()
        except OverflowError:
            return CaptureSession('Unassigned', 'unknown')
        return CaptureSession(night.isoformat(), 'recorded night')
    return CaptureSession('Unassigned', 'unknown')


def separate_sessions(first, second):
    return first.origin == second.origin and first.origin != 'unknown' and first.name.casefold() != second.name.casefold()


def response_identity(metadata, key):
    name = ' '.join(str(metadata.get(key) or '').split())
    if name.casefold() in {'unknown', 'unspecified', 'n/a', '?'}:
        return ''
    if key == 'filter' and name.casefold() in {'none', 'no filter', 'unfiltered'}:
        return 'Unfiltered'
    return name


def check_sky_response(frames, images, allow_mixed):
    choices = {}
    missing = []
    for frame in frames:
        image = images[frame.id]
        camera = response_identity(image.metadata, 'camera_model')
        band = response_identity(image.metadata, 'filter')
        choices[frame.id] = {'camera': camera or None, 'filter': band or None, 'domain': image.domain}
        unknown = [key for key in ('camera', 'filter') if not choices[frame.id][key]]
        if unknown:
            missing.append({'source': frame.id, 'fields': unknown})
    differences = {}
    for field, label in (('camera', 'camera models'), ('filter', 'filter identities'), ('domain', 'input domains')):
        named = [values[field] for values in choices.values() if values[field]]
        unique = {name.casefold(): name for name in named}
        if len(unique) > 1:
            differences[label] = list(unique.values())
    if differences and not allow_mixed:
        detail = '. '.join(f'{label.capitalize()} ({", ".join(names)})' for label, names in differences.items())
        raise ProcessingError(f'Sky response differs across enabled captures. {detail}. Choose a compatible set or enable reviewed response mixing.')
    return {'sources': choices, 'unknown_metadata': missing, 'differences': differences,
            'reviewed_mixing': bool(differences and allow_mixed)}


def known_positive(metadata, field):
    try:
        value = float(metadata.get(field) or 0.)
    except (ValueError, TypeError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def throughput_conditions(source, reference, frame, anchor):
    if (frame.role == Role.FINISHED or anchor.role == Role.FINISHED or
            source.domain != 'linear' or reference.domain != 'linear'):
        return 'capture-level linear exposures are required'
    for key, description in (('camera_model', 'camera'), ('lens', 'lens'), ('filter', 'filter')):
        actual = response_identity(source.metadata, key)
        expected = response_identity(reference.metadata, key)
        if not actual or not expected or actual.casefold() != expected.casefold():
            return f'{description} identity is unknown or differs'
    for name, fields in (('aperture', ('aperture',)), ('ISO or gain', ('iso', 'gain')), ('focal length', ('focal_length',))):
        values = [(known_positive(source.metadata, field), known_positive(reference.metadata, field)) for field in fields]
        pairs = [(a, b) for a, b in values if a is not None and b is not None]
        if not pairs or any(abs(a/b-1.) > .015 for a, b in pairs):
            return f'{name} is unknown or differs'
    if not (known_positive(source.metadata, 'exposure') and known_positive(reference.metadata, 'exposure')):
        return 'exposure duration is unavailable'
    return None


def known_response_conflict(source, reference):
    if source.domain != reference.domain:
        return True
    for key in ('camera_model', 'filter'):
        left = response_identity(source.metadata, key)
        right = response_identity(reference.metadata, key)
        if left and right and left.casefold() != right.casefold():
            return True
    return False


def stellar_throughput(source_fluxes, reference_fluxes, source, reference, frame, anchor):
    i, j, _ = nearest_matches(source_fluxes[0], reference_fluxes[0], 1.75)
    matched = len(i)
    summary = {'matched_apertures': matched, 'accepted_apertures': 0, 'relative_stellar_flux': None,
               'relative_throughput': None, 'normalization_gain': None, 'confidence': 'review'}
    if matched < 8:
        summary['reason'] = 'fewer than eight matched isolated stellar apertures'
        return summary
    ratios = np.log(source_fluxes[1][i] / reference_fluxes[1][j])
    center = np.median(ratios)
    scatter = float(robust_sigma(ratios, center))
    accepted = np.abs(ratios-center) <= max(.065, 3.2*scatter)
    summary.update(accepted_apertures=int(accepted.sum()), log_flux_scatter=scatter)
    if accepted.sum() < 8 or scatter > .20:
        summary['reason'] = 'matched stellar flux ratios disagree'
        return summary
    ratio = float(np.exp(np.median(ratios[accepted])))
    summary.update(relative_stellar_flux=ratio, confidence='measured')
    if known_response_conflict(source, reference):
        summary['reason'] = 'the capture and reference have different known responses'
    elif .25 <= 1./ratio <= 4.:
        summary['normalization_gain'] = 1./ratio
    else:
        summary['reason'] = 'measured gain is outside the 0.25–4 working range'
    limitation = throughput_conditions(source, reference, frame, anchor)
    if limitation is not None:
        summary['throughput_unavailable'] = limitation
    else:
        exposure_ratio = known_positive(source.metadata, 'exposure') / known_positive(reference.metadata, 'exposure')
        summary['exposure_ratio'] = exposure_ratio
        summary['relative_throughput'] = ratio / exposure_ratio
    return summary
