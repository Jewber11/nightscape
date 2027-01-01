"""Matched linear-image calibration with explicitly exclusive bias paths."""
import numpy as np

from .core import Image, ProcessingError
from .project import Role


def compatible(light, master, *, exposure=False, flat=False):
    for key in ('camera_model', 'iso', 'gain', 'sensor_temperature'):
        if key in light and key in master and light[key] != master[key]:
            return False
    if flat:
        for key in ('camera_model', 'aperture', 'lens', 'focus_distance', 'filter', 'focal_length'):
            if key in light or key in master:
                if light.get(key) != master.get(key):
                    return False
    if exposure:
        a, b = light.get('exposure'), master.get('exposure')
        if type(a) not in (int, float) or type(b) not in (int, float) or abs(a-b) > max(1.e-6, .002 * a):
            return False
    return True


def calibrate(image, frame, sources, recipe_metadata):
    if not sources:
        return image
    data = image.metadata | frame.metadata
    by_role = {}
    for master, candidate in sources:
        if candidate.group and candidate.group != frame.group:
            continue
        by_role.setdefault(candidate.role, []).append((master, candidate))
    if not by_role:
        return image
    if image.metadata.get('raw_developed'):
        raise ProcessingError('This RAW layout does not support pre-demosaic calibration. Use supported Bayer DNG masters or matched developed linear lights and masters.')
    if image.domain != 'linear':
        raise ProcessingError('Calibration requires linear data. Use unstretched FITS or linear TIFF.')

    def combine(role, metadata, exposure=False, flat=False):
        items = by_role.get(role, [])
        if not items:
            return None, None, []
        accepted = []
        for master, record in items:
            if ((master.shape == image.shape) and master.domain == 'linear' and
                    not master.metadata.get('raw_developed') and compatible(metadata, master.metadata | record.metadata,
                                                                           exposure=exposure, flat=flat)):
                accepted.append((master, record))
        if not accepted:
            raise ProcessingError(f'{role.value} data do not match dimensions or metadata for the selected light. Review grouping and exposure.')
        pixels, validity = [], []
        for master, _ in accepted:
            pixels.append(np.where(master.valid[..., None], master.rgb, np.nan))
            validity.append(master.valid)
        if len(pixels) == 1:
            result = pixels[0]
        else:
            result = np.median(pixels, axis=0)
        return result, np.logical_and.reduce(validity), [record for _, record in accepted]

    rgb, validity = image.rgb.copy(), image.valid.copy()
    dark, good, records = combine(Role.DARK, data, exposure=True)
    bias, bias_valid, bias_records = combine(Role.BIAS, data)
    used = []
    if dark is not None:
        contains_bias = {record.metadata.get('dark_contains_bias', True) for record in records}
        if len(contains_bias) != 1:
            raise ProcessingError('Dark masters mix bias-containing and bias-subtracted data.')
        if not next(iter(contains_bias)):
            if bias is None:
                raise ProcessingError('A bias-subtracted dark requires a compatible bias master for the light.')
            rgb -= bias
            validity &= bias_valid
            used.extend(record.id for record in bias_records)
        rgb -= dark
        validity &= good
        used.extend(record.id for record in records)
    elif bias is not None:
        rgb -= bias
        validity &= bias_valid
        used.extend(record.id for record in bias_records)
    flat, flat_valid, records = combine(Role.FLAT, data, flat=True)
    if flat is not None:
        kinds = {record.metadata.get('flat_calibrated', False) for record in records}
        if len(kinds) != 1:
            raise ProcessingError('Flat masters mix calibrated and uncalibrated data.')
        if not next(iter(kinds)):
            exposures = {record.metadata.get('exposure') for record in records}
            if Role.DARK_FLAT in by_role and len(exposures) > 1:
                raise ProcessingError('Dark-flat correction requires a common flat exposure in each group.')
            flat_exposure = (data | records[0].metadata).get('exposure')
            dark_flat, dark_flat_valid, dark_flat_records = combine(Role.DARK_FLAT, data | {'exposure': flat_exposure}, exposure=True)
            if dark_flat is not None:
                flat -= dark_flat
                flat_valid &= dark_flat_valid
                used.extend(record.id for record in dark_flat_records)
            elif bias is not None:
                flat -= bias
                flat_valid &= bias_valid
                used.extend(record.id for record in bias_records)
            else:
                raise ProcessingError('Mark a pre-calibrated flat or supply a matching bias or dark flat.')
        verified = flat_valid & np.all(np.isfinite(flat) & (flat > 0), axis=2)
        if not verified.any():
            raise ProcessingError('The flat has no finite positive response after calibration.')
        normalization = np.median(flat[verified], axis=0)
        factor = flat / normalization
        verified &= (factor > .02).all(axis=2)
        rgb = np.divide(rgb, factor, out=np.zeros_like(rgb), where=verified[..., None])
        validity &= verified
        used.extend(record.id for record in records)
    return Image(rgb, validity, image.coordinates, image.sources,
                 image.metadata | recipe_metadata | {'calibration_sources': list(dict.fromkeys(used))},
                 image.domain, white_balance=image.white_balance)
