"""Portable radial lens calibrations measured against known stellar directions."""
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

from .core import Job, ProcessingError
from .geometry import Lens, fit_rotation
from .numerics import robust_sigma


PROJECTIONS = ('Rectilinear', 'Equidistant')


@dataclass(frozen=True)
class LensProfile:
    name: str
    camera_model: str
    lens_model: str
    focal_length_mm: float | None
    aspect: float
    focal_ratio: float
    projection: str
    k1: float
    k2: float
    measurement: dict

    def state(self):
        return {'version': 1, **asdict(self)}

    def for_frame(self, shape, metadata):
        aspect = max(shape)/min(shape)
        if abs(aspect/self.aspect - 1.) > .008:
            raise ProcessingError(f'Lens profile {self.name} needs the measured sensor aspect ratio. Use an uncropped source or a matching profile.')
        unknown = []
        for label, saved, actual in (
                ('camera', self.camera_model, metadata.get('camera_model')),
                ('lens', self.lens_model, metadata.get('lens'))):
            if saved and actual and ' '.join(saved.casefold().split()) != ' '.join(str(actual).casefold().split()):
                raise ProcessingError(f'Lens profile {self.name} expects {label} {saved}, but the capture identifies {actual}.')
            if not saved or not actual:
                unknown.append(label)
        try:
            focal_mm = float(metadata.get('focal_length') or 0.)
        except (TypeError, ValueError):
            focal_mm = 0.
        if self.focal_length_mm and np.isfinite(focal_mm) and focal_mm > 0:
            if abs(focal_mm/self.focal_length_mm - 1.) > .025:
                raise ProcessingError(f'Lens profile {self.name} expects {self.focal_length_mm:g} mm focal length. Check the capture metadata.')
        else:
            unknown.append('focal length')
        lens = Lens(shape, self.focal_ratio * max(shape), self.k1, self.k2, self.projection)
        if not usable_field(lens):
            raise ProcessingError(f'Lens profile {self.name} folds or exceeds the supported projection on this frame.')
        return lens, unknown


def lens_profile(data):
    try:
        values = {key: data[key] for key in LensProfile.__dataclass_fields__}
        if data['version'] != 1 or values['projection'] not in PROJECTIONS:
            raise ValueError('Choose a version 1 rectilinear or equidistant lens profile.')
        for key in ('name', 'camera_model', 'lens_model'):
            if not isinstance(values[key], str) or len(values[key]) > 160:
                raise ValueError('Invalid profile name, camera or lens identity.')
        if not values['name'].strip():
            raise ValueError('A lens profile needs a name.')
        for key, low, high in (('aspect', 1., 4.), ('focal_ratio', .06, 10.), ('k1', -.25, .25), ('k2', -.2, .2)):
            value = values[key]
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f'Invalid lens profile value for {key}.')
        focal = values['focal_length_mm']
        if focal is not None and (type(focal) not in (int, float) or not .1 <= focal <= 3000.):
            raise ValueError('Supply a finite optical focal length in millimeters.')
        measurement = values['measurement']
        if (not isinstance(measurement, dict) or len(json.dumps(measurement, allow_nan=False)) > 64_000 or
                type(measurement.get('validation_rms_px')) not in (int, float) or measurement['validation_rms_px'] < 0):
            raise ValueError('Missing or malformed lens profile validation measurements.')
        profile = LensProfile(**values)
        shape = (int(round(4000/profile.aspect)), 4000)
        if not usable_field(Lens(shape, 4000*profile.focal_ratio, profile.k1, profile.k2, profile.projection)):
            raise ValueError('The radial model cannot safely invert the measured field.')
        return profile
    except (KeyError, TypeError, ValueError) as exc:
        raise ProcessingError(f'Invalid lens profile. {exc}') from exc


def read_lens_profile(path):
    with Path(path).open('rb') as stream:
        payload = stream.read(128_001)
    if len(payload) > 128_000:
        raise ProcessingError('The lens profile exceeds 128 KB.')
    try:
        return lens_profile(json.loads(payload.decode('utf-8')))
    except (ValueError, UnicodeError) as exc:
        raise ProcessingError('Could not read the lens profile as UTF-8 JSON.') from exc


def read_lens_matches(path):
    with Path(path).open('rb') as stream:
        payload = stream.read(768_001)
    if len(payload) > 768_000:
        raise ProcessingError('The star correspondence CSV exceeds 768 KB.')
    fields = ('x', 'y', 'ra_deg', 'dec_deg')
    try:
        reader = csv.DictReader(StringIO(payload.decode('utf-8-sig')))
        if not reader.fieldnames or not set(fields).issubset(reader.fieldnames):
            raise ValueError
        matches = np.asarray([[float(row[name]) for name in fields] for row in reader], dtype=float)
    except (ValueError, UnicodeError, TypeError, csv.Error) as exc:
        raise ProcessingError('Use a UTF-8 star correspondence CSV with numeric x, y, ra_deg and dec_deg columns.') from exc
    return matches.reshape(-1, 4), sha256(payload).hexdigest()


def focal_for_field(width, degrees, projection):
    angle = np.deg2rad(degrees/2)
    return (width-1) / (2*(angle if projection == 'Equidistant' else np.tan(angle)))


def horizontal_field(lens):
    radius = lens.center[0] / lens.scale
    return float(np.rad2deg(2*(radius if lens.projection == 'Equidistant' else np.arctan(radius))))


def usable_field(lens):
    """Check invertibility past the farthest decoded corner."""
    corner = float(np.linalg.norm(lens.center) / lens.scale)
    limit = 2.95 if lens.projection == 'Equidistant' else 12.
    roots = np.roots([5*lens.k2, 3*lens.k1, .88])
    positive = [np.sqrt(float(root.real)) for root in roots if abs(root.imag) < 1.e-9 and root.real > 0]
    stop = min([limit, *positive])
    observed = stop * (1 + lens.k1*stop**2 + lens.k2*stop**4)
    if not np.isfinite(observed) or observed <= corner*1.015:
        return False
    y, x = np.mgrid[0:lens.shape[0]-1:5j, 0:lens.shape[1]-1:5j]
    decoded = np.stack((x, y), axis=-1)
    round_trip = lens.distort(lens.undistort(decoded))
    return bool(np.max(np.abs(round_trip-decoded)) <= max(.001, max(lens.shape)*2.e-6))


def camera_step(axis):
    x, y, z = axis
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    size = float(np.linalg.norm(axis))
    return np.eye(3) + np.sinc(size/np.pi)*cross + .5*np.sinc(size/(2*np.pi))**2 * (cross @ cross)


def refine_lens(shape, seed, projection, observed, directions, radial_order, job):
    parameters = np.zeros(1+radial_order)
    pose = fit_rotation(Lens(shape, seed, projection=projection).rays(observed), directions)

    def predict(values, orientation):
        radial = np.pad(values[1:], (0, 3-len(values)))
        lens = Lens(shape, seed*np.exp(values[0]), *radial, projection)
        return lens.pixels(directions @ orientation), lens

    damping = .003
    for _ in range(40):
        job.check()
        predicted, _ = predict(parameters, pose)
        if not np.isfinite(predicted).all():
            return None
        vector = predicted - observed
        distance = np.linalg.norm(vector, axis=1)
        cutoff = max(.35, float(np.median(distance) + 3*robust_sigma(distance)))
        weights = np.sqrt(np.minimum(1., cutoff / np.maximum(distance, 1.e-7)))
        columns = []
        for index in range(len(parameters)):
            perturbed = parameters.copy()
            perturbed[index] += 1.e-6
            columns.append(((predict(perturbed, pose)[0]-predicted)*1.e6).ravel())
        for axis in np.eye(3)*1.e-6:
            columns.append(((predict(parameters, pose @ camera_step(axis))[0]-predicted)*1.e6).ravel())
        derivative = np.column_stack(columns)
        if not np.isfinite(derivative).all():
            return None
        design = derivative * np.repeat(weights, 2)[:, None]
        target = (vector * weights[:, None]).ravel()
        normal = design.T @ design
        lhs = normal + damping*np.diag(np.maximum(normal.diagonal(), 1.))
        trial = np.linalg.solve(lhs, -design.T@target)
        if np.linalg.norm(trial) < 1.e-8:
            break
        proposal = parameters + trial[:-3]
        orientation = pose @ camera_step(trial[-3:])
        if abs(proposal[0]) > .43 or np.any(np.abs(proposal[1:]) > .32):
            damping *= 5
            continue
        generated, _ = predict(proposal, orientation)
        if np.sum(((generated-observed)*weights[:, None])**2) < target @ target:
            parameters, pose = proposal, orientation
            damping = max(damping*.4, 1.e-8)
        else:
            damping *= 5
    _, lens = predict(parameters, pose)
    if not usable_field(lens) or abs(lens.k1) > .25 or abs(lens.k2) > .2:
        return None
    return lens, pose


def calibrate_lens(shape, matches, *, field, projection, name, metadata, digest, job=None):
    from .photometry import vectors

    job = job or Job()
    if (projection not in PROJECTIONS or not 8 <= field <= (200 if projection == 'Equidistant' else 160) or
            min(shape) < 64):
        raise ProcessingError('Choose a measured horizontal field of 8–160° for rectilinear or 8–200° for equidistant, and a full-size calibration frame.')
    if matches.ndim != 2 or matches.shape[1] != 4 or not 36 <= len(matches) <= 5000 or not np.isfinite(matches).all():
        raise ProcessingError('Lens calibration needs 36–5,000 finite measured star correspondences.')
    points, radec = matches[:, :2], matches[:, 2:]
    if (np.any(points < 0) or np.any(points > np.asarray(shape[::-1])-1) or np.any(np.abs(radec[:, 1]) > 90) or
            np.any((radec[:, 0] < 0) | (radec[:, 0] >= 360)) or len(np.unique(points, axis=0)) != len(points) or
            len(np.unique(radec, axis=0)) != len(points)):
        raise ProcessingError('Measured star positions must be unique and inside the decoded frame, with valid unique sky coordinates.')
    seed = focal_for_field(shape[1], field, projection)
    center = Lens(shape, seed).center
    field_xy = (points-center) / np.maximum(center, 1.)
    radius = np.linalg.norm(field_xy, axis=1)
    quadrants = (field_xy[:, 0] > 0) + 2*(field_xy[:, 1] > 0)
    if np.any(np.bincount(quadrants, minlength=4) < 5) or np.count_nonzero(radius > .93) < 12 or radius.min() > .43:
        raise ProcessingError('Measure stars across all four quadrants, including the center and at least 12 near the outer field.')
    # Hold out outer as well as inner matches, distributed across the frame.
    held = np.zeros(len(points), bool)
    for section in range(4):
        for outer in (False, True):
            group = np.flatnonzero((quadrants == section) & ((radius > .93) == outer))
            held[group[np.argsort(radius[group])][1::4]] = True
    if held.sum() < 8 or np.count_nonzero(held & (radius > .93)) < 4:
        raise ProcessingError('Lens calibration needs more matched stars in the outer field for independent validation.')
    directions = vectors(radec)
    trials = []
    ceiling = float(max(.45, min(1.2, max(shape)*.00025)))
    for sign in (1., -1.):
        observed = center + (points-center)*[sign, 1.]
        baseline = None
        for order in range(3):
            job.report('Fitting focal scale and radial distortion', (.5 if sign < 0 else 0.) + order/6)
            result = refine_lens(shape, seed, projection, observed[~held], directions[~held], order, job)
            if result is None:
                continue
            lens, pose = result
            error = np.linalg.norm(lens.pixels(directions @ pose)-observed, axis=1)
            other = error[held]
            if not np.isfinite(other).all():
                continue
            if order == 0:
                baseline = error
            included = held & (error < max(1.4*ceiling, np.median(other)+3.5*robust_sigma(other)))
            corner = included & (radius > .93)
            if included.sum() < max(8, held.sum()*.80) or corner.sum() < 4:
                continue
            rms = float(np.sqrt(np.mean(error[included]**2)))
            corner_rms = float(np.sqrt(np.mean(error[corner]**2)))
            if rms > ceiling or corner_rms > ceiling*1.4:
                continue
            trials.append((lens, {'validation_rms_px': rms, 'corner_rms_px': corner_rms,
                                 'corner_validation_stars': int(corner.sum()), 'validation_stars': int(included.sum()),
                                 'held_out_stars': int(held.sum()), 'measured_stars': len(points), 'mirror_x': sign < 0,
                                 'train_stars': int((~held).sum()),
                                 'uncorrected_validation_rms_px': float(np.sqrt(np.mean(baseline[included]**2)))
                                 if baseline is not None else None,
                                 'radial_order': order}))
    if not trials:
        raise ProcessingError('No lens model passed independent center and corner checks. Review the correspondences, framing and approximate field.')
    best = min(report['validation_rms_px'] for _, report in trials)
    lens, report = min((item for item in trials if item[1]['validation_rms_px'] <= best*1.12 + .025),
                       key=lambda item: (item[1]['radial_order'], item[1]['validation_rms_px']))
    report.update(input_sha256=digest, measurement_size_px=list(shape[::-1]), seed_horizontal_field_deg=field)
    try:
        focal_mm = float(metadata.get('focal_length') or 0.) or None
    except (TypeError, ValueError) as exc:
        raise ProcessingError('Set a numeric optical focal length in the calibration frame metadata.') from exc
    return lens_profile({'version': 1, 'name': name, 'camera_model': str(metadata.get('camera_model') or ''),
                         'lens_model': str(metadata.get('lens') or ''), 'focal_length_mm': focal_mm,
                         'aspect': max(shape)/min(shape), 'focal_ratio': float(lens.scale/max(shape)),
                         'projection': projection, 'k1': float(lens.k1), 'k2': float(lens.k2), 'measurement': report})
