"""Local TAN/SIP solutions and approximate, response-aware broadband calibration."""
import csv
import ctypes as C
from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from .color import bind
from .core import Job, ProcessingError
from .external import find_tool, invoke, version_line
from .fits import WCS_KEY, check, handle
from .geometry import detect_stars, nearest_matches
from .numerics import robust_sigma


def read_cards(path):
    with handle(path) as (lib, pointer, status):
        count, free = C.c_int(), C.c_int()
        lib.ffghsp(pointer, C.byref(count), C.byref(free), C.byref(status))
        check(lib, status)
        cards = []
        for index in range(1, min(count.value, 15_000) + 1):
            raw = C.create_string_buffer(81)
            lib.ffgrec(pointer, index, raw, C.byref(status))
            check(lib, status)
            card = raw.value.decode('ascii', errors='replace')
            if WCS_KEY.fullmatch(card[:8].strip()) or card[:8].strip() in {'IMAGEW', 'IMAGEH'}:
                cards.append(card)
    return cards


def card_values(cards):
    result = {}
    for card in cards:
        key = card[:8].strip()
        raw = card[10:].split(' /', 1)[0].strip()
        if raw.startswith("'"):
            result[key] = raw.strip("'").strip()
        else:
            try:
                result[key] = float(raw.replace('D', 'E'))
            except ValueError:
                continue
    return result


@dataclass(frozen=True)
class Solution:
    cards: tuple[str, ...]
    center: np.ndarray
    origin: np.ndarray
    matrix: np.ndarray
    a: tuple
    b: tuple

    @classmethod
    def parse(cls, cards, shape=None):
        values = card_values(cards)
        if (values.get('CTYPE1'), values.get('CTYPE2')) not in {('RA---TAN', 'DEC--TAN'), ('RA---TAN-SIP', 'DEC--TAN-SIP')}:
            raise ProcessingError('Color calibration supports celestial TAN or TAN-SIP WCS with RA then declination.')
        if values.get('RADESYS', 'ICRS') not in ('ICRS', 'FK5'):
            raise ProcessingError('Use an ICRS or J2000 FK5 catalog and solution.')
        if values.get('RADESYS') == 'FK5' and abs(values.get('EQUINOX', 2000) - 2000) > .0001:
            raise ProcessingError('FK5 solutions require J2000 equinox.')
        if any(str(values.get(key, 'deg')).lower() not in ('deg', 'degree', 'degrees') for key in ('CUNIT1', 'CUNIT2')):
            raise ProcessingError('Expected angular WCS units in degrees.')
        if shape and any(values.get(key, size) != size for key, size in zip(('IMAGEH', 'IMAGEW'), shape)):
            raise ProcessingError('The solution was calculated for a different image size.')
        try:
            center = np.array([values['CRVAL1'], values['CRVAL2']])
            origin = np.array([values['CRPIX1'], values['CRPIX2']]) - 1
        except KeyError as exc:
            raise ProcessingError('The WCS has no complete reference position.') from exc
        if 'CD1_1' in values or 'CD2_2' in values:
            matrix = np.array([[values.get(f'CD{i}_{j}', 0.) for j in (1, 2)] for i in (1, 2)])
        else:
            if 'CROTA2' in values and values['CROTA2'] and 'PC1_1' not in values:
                raise ProcessingError('Convert legacy CROTA WCS to CD or PC matrix form.')
            matrix = np.array([[values.get(f'PC{i}_{j}', float(i == j)) for j in (1, 2)] for i in (1, 2)])
            matrix *= np.array([values.get('CDELT1', 0.), values.get('CDELT2', 0.)])[:, None]
        if not np.isfinite(matrix).all() or not np.isfinite(center).all() or not np.isfinite(origin).all() or abs(np.linalg.det(matrix)) < 1.e-14:
            raise ProcessingError('The celestial WCS transformation is singular or invalid.')
        terms = []
        for prefix in ('A', 'B'):
            polynomial = []
            for name, value in values.items():
                match = re.fullmatch(prefix + r'_(\d+)_(\d+)', name)
                if match:
                    i, j = map(int, match.groups())
                    if not 2 <= i+j <= 9 or not np.isfinite(value):
                        raise ProcessingError('Unsupported SIP polynomial coefficient.')
                    polynomial.append((i, j, value))
            terms.append(tuple(polynomial))
        return cls(tuple(cards), center, origin, matrix, *terms)

    def sip(self, points):
        x, y = points.T
        output = points.copy()
        for channel, polynomial in enumerate((self.a, self.b)):
            for i, j, coefficient in polynomial:
                output[:, channel] += coefficient * x**i * y**j
        return output

    def pixel_to_world(self, points):
        points = np.asarray(points, 'f8').reshape(-1, 2)
        plane = np.deg2rad(self.sip(points - self.origin) @ self.matrix.T)
        x, y = plane.T
        ra, dec = np.deg2rad(self.center)
        denominator = np.cos(dec) - y*np.sin(dec)
        right_ascension = ra + np.arctan2(x, denominator)
        declination = np.arctan2(np.sin(dec) + y*np.cos(dec), np.hypot(denominator, x))
        return np.c_[np.rad2deg(right_ascension) % 360, np.rad2deg(declination)]

    def world_to_pixel(self, points):
        points = np.asarray(points, 'f8').reshape(-1, 2)
        ra0, dec0 = np.deg2rad(self.center)
        ra, dec = np.deg2rad(points).T
        delta = ra - ra0
        denominator = np.sin(dec)*np.sin(dec0) + np.cos(dec)*np.cos(dec0)*np.cos(delta)
        good = denominator > .1
        tangent = np.c_[np.cos(dec)*np.sin(delta),
                        np.sin(dec)*np.cos(dec0)-np.cos(dec)*np.sin(dec0)*np.cos(delta)]
        tangent = np.divide(tangent, denominator[:, None], out=np.full_like(tangent, np.nan), where=good[:, None])
        target = np.rad2deg(tangent) @ np.linalg.inv(self.matrix).T
        estimate = target.copy()
        if self.a or self.b:
            for _ in range(22):
                with np.errstate(over='ignore', invalid='ignore'):
                    distortion = self.sip(estimate) - estimate
                    estimate = target - distortion
            residual = np.linalg.norm(self.sip(estimate) - target, axis=1)
            estimate[~np.isfinite(residual) | (residual > .08)] = np.nan
        return estimate + self.origin


def write_xyls(path, stars):
    keep = ~stars.saturated
    columns = [stars.points[keep, 0] + 1, stars.points[keep, 1] + 1, stars.flux[keep]]
    with handle(path, write=True) as (lib, pointer, status):
        p, i, ll = C.c_void_p, C.c_int, C.c_longlong
        strings, state = C.POINTER(C.c_char_p), C.POINTER(i)
        create_table = bind(lib, 'ffcrtb', i, p, i, ll, i, strings, strings, strings, C.c_char_p, state)
        write_column = bind(lib, 'ffpcl', i, p, i, i, ll, ll, ll, p, state)
        lib.ffcrimll(pointer, 8, 0, None, C.byref(status))
        names = (C.c_char_p * 3)(b'X', b'Y', b'FLUX')
        formats = (C.c_char_p * 3)(b'1D', b'1D', b'1D')
        units = (C.c_char_p * 3)(b'pixel', b'pixel', b'')
        create_table(pointer, 2, len(columns[0]), 3, names, formats, units, b'SOURCES', C.byref(status))
        for index, values in enumerate(columns, 1):
            array = np.ascontiguousarray(values, dtype='f8')
            write_column(pointer, 82, index, 1, 1, len(array), array.ctypes.data, C.byref(status))
        check(lib, status)


class Astrometry:
    def __init__(self, executable=None):
        self.path = executable or find_tool('solve-field')

    def probe(self, job=None):
        if not self.path:
            raise ProcessingError('Install the local Astrometry.net solve-field executable and matching indexes.')
        help_text = invoke([self.path, '--help'], job, timeout=10, checked=False).output
        if not all(flag in help_text for flag in ('--width', '--height', '--wcs', '--solved', '--no-plots', '--scale-units')):
            raise ProcessingError('Installed solve-field does not advertise the required local solver options.')
        version = invoke([self.path, '--version'], job, timeout=10, checked=False).output
        return version_line(version) or version_line(help_text) or 'Version unavailable'

    def solve(self, image, widths=(1., 170.), config=None, job=None):
        job = job or Job()
        if image.domain != 'linear':
            raise ProcessingError('Plate solving expects the unstretched sky master.')
        if len(widths) != 2 or not 0 < widths[0] < widths[1] < 180:
            raise ProcessingError('Supply horizontal field bounds between 0 and 180 degrees.')
        version = self.probe(job)
        stars = detect_stars(image, limit=350)
        if (~stars.saturated).sum() < 12:
            raise ProcessingError('Plate solving requires more than eleven measurable, unsaturated stars.')
        with tempfile.TemporaryDirectory(prefix='nightscape-solve-') as folder:
            work = Path(folder)
            source, wcs, solved = work / 'stars.xyls', work / 'found.wcs', work / 'found.solved'
            write_xyls(source, stars)
            args = [self.path, '--overwrite', '--no-plots', '--dir', work, '--wcs', wcs, '--solved', solved,
                    '--width', str(image.width), '--height', str(image.height), '--x-column', 'X', '--y-column', 'Y',
                    '--sort-column', 'FLUX', '--scale-units', 'degwidth', '--scale-low', str(widths[0]),
                    '--scale-high', str(widths[1]), '--cpulimit', '180']
            if config:
                config = Path(config).resolve()
                if not config.is_file():
                    raise ProcessingError('Select a readable local Astrometry.net index configuration.')
                args += ['--config', config]
            job.report('Solving sky with Astrometry.net', .3)
            invoke([*args, source], job, cwd=work, timeout=210)
            if not solved.is_file() or solved.read_bytes()[:1] != b'\x01' or not wcs.is_file():
                raise ProcessingError('Astrometry.net did not solve this field. Check index scale, field limits and star quality.')
            cards = read_cards(wcs)
        return Solution.parse(cards, image.shape), {'backend': 'Astrometry.net', 'version': version,
                                                     'position_degrees': card_values(cards).get('CRVAL1'),
                                                     'candidate_stars': int((~stars.saturated).sum()),
                                                     'field_bounds_degrees': list(widths)}


@dataclass
class Catalog:
    name: str
    response: str
    coordinates: np.ndarray
    relative_flux: np.ndarray
    proper_motion: np.ndarray
    epoch: np.ndarray
    sha256: str

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.stat().st_size > 128 * 1024**2:
            raise ProcessingError('Select a regional catalog smaller than 128 MiB.')
        manifest_path = path.with_suffix('.json')
        if manifest_path.stat().st_size > 1024**2:
            raise ProcessingError('Catalog manifest exceeds 1 MiB.')
        digest = sha256(path.read_bytes()).hexdigest()
        manifest = json.loads(manifest_path.read_text())
        if digest != manifest.get('sha256') or not all(manifest.get(key) for key in ('name', 'response', 'license', 'provenance')):
            raise ProcessingError('Catalog manifest requires matching SHA-256, name, response, license and provenance.')
        data = []
        try:
            with path.open(newline='', encoding='utf-8') as stream:
                reader = csv.DictReader(stream)
                for row in reader:
                    data.append([float(row[k]) for k in ('ra_deg', 'dec_deg', 'red', 'green', 'blue')] +
                                [float(row.get(key) or default) for key, default in (('pmra_masyr', 0), ('pmdec_masyr', 0), ('epoch', 2000))])
        except (ValueError, KeyError) as exc:
            raise ProcessingError(f'Invalid calibrated catalog table: {exc}') from exc
        values = np.array(data, 'f8').reshape(-1, 8)
        if len(values) < 8 or not np.isfinite(values).all() or (values[:, 2:5] <= 0).any() or (np.abs(values[:, 1]) > 90).any():
            raise ProcessingError('Catalog requires valid celestial positions and positive predicted RGB fluxes.')
        return cls(manifest['name'], manifest['response'], values[:, :2], values[:, 2:5], values[:, 5:7], values[:, 7], digest)

    def at_epoch(self, year):
        points = self.coordinates.copy()
        years = year - self.epoch
        points[:, 0] = (points[:, 0] + years*self.proper_motion[:, 0] /
                        np.maximum(np.cos(np.deg2rad(points[:, 1])), .001) / 3_600_000) % 360
        points[:, 1] += years * self.proper_motion[:, 1] / 3_600_000
        return points


@dataclass(frozen=True)
class Calibration:
    catalog: str
    response: str
    digest: str
    gains: list[float]
    matched: int
    accepted: int
    scatter_log_ratio: list[float]
    field_residual_log_ratio: list[list[float] | None]
    match_rms_px: float
    epoch: float
    confidence: str

    def receipt(self):
        return asdict(self)


def aperture(image, stars, index):
    x, y = stars.points[index]
    radius = np.clip(stars.size[index] * 2.9, 2.8, 5.5)
    outer = int(np.ceil(radius + 5))
    xi, yi = int(round(x)), int(round(y))
    if xi-outer < 0 or yi-outer < 0 or xi+outer >= image.width or yi+outer >= image.height:
        return None
    region = np.s_[yi-outer:yi+outer+1, xi-outer:xi+outer+1]
    yy, xx = np.ogrid[yi-outer:yi+outer+1, xi-outer:xi+outer+1]
    distance = np.hypot(yy-y, xx-x)
    inside, annulus = distance <= radius, (distance >= radius + 2) & (distance < radius + 5)
    valid = image.valid[region]
    pixels = image.rgb[region]
    if not valid[inside | annulus].all() or (pixels[inside] >= .985).any():
        return None
    background = np.median(pixels[annulus], axis=0)
    flux = np.sum(pixels[inside] - background, axis=0, dtype='f8')
    noise = robust_sigma(pixels[annulus], background) * np.sqrt(inside.sum())
    return flux if np.all(flux > max(10*noise, .003)) else None


def calibrate_photometry(image, solution, catalog, response, capture_year=None):
    if image.domain != 'linear':
        raise ProcessingError('Photometric color calibration needs unstretched scene-linear data.')
    if response != catalog.response:
        raise ProcessingError('Catalog predictions use a different sensor/filter or working RGB response.')
    if capture_year is None:
        timestamp = image.metadata.get('capture_time')
        if timestamp:
            try:
                date = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                capture_year = date.year + (date.timetuple().tm_yday - 1) / 365.25
            except ValueError:
                pass
        if capture_year is None and np.any(catalog.proper_motion):
            raise ProcessingError('Provide a capture epoch when the catalog supplies proper motion.')
        capture_year = capture_year or float(np.median(catalog.epoch))
    stars = detect_stars(image, limit=700)
    expected = solution.world_to_pixel(catalog.at_epoch(capture_year))
    eligible = np.flatnonzero(np.isfinite(expected).all(axis=1) & (expected[:, 0] >= 0) & (expected[:, 1] >= 0) &
                             (expected[:, 0] < image.width) & (expected[:, 1] < image.height))
    left, right, distance = nearest_matches(stars.points, expected[eligible], 2.)
    distances = np.linalg.norm(stars.points[:, None] - stars.points[None], axis=2)
    np.fill_diagonal(distances, np.inf)
    measured, predicted, xy, offsets = [], [], [], []
    for starnumber, candidate, residual in zip(left, eligible[right], distance):
        if stars.saturated[starnumber] or stars.elongation[starnumber] > 1.55 or distances[starnumber].min() < 8:
            continue
        signal = aperture(image, stars, starnumber)
        if signal is not None:
            measured.append(signal)
            predicted.append(catalog.relative_flux[candidate])
            xy.append(stars.points[starnumber])
            offsets.append(residual)
    if len(measured) < 8:
        raise ProcessingError(f'Only {len(measured)} clean catalog matches remain. At least eight are required.')
    measured, predicted, xy = map(np.asarray, (measured, predicted, xy))
    norm = lambda samples: np.log(samples[:, [0, 2]] / samples[:, 1, None])
    catalog_color = norm(predicted)
    if np.max(np.ptp(catalog_color, axis=0)) < .17:
        raise ProcessingError('Matched catalog stars cover too little color range for a reliable fit.')
    residuals = catalog_color - norm(measured)
    keep = np.ones(len(measured), bool)
    for _ in range(4):
        center = np.median(residuals[keep], axis=0)
        sigma = 1.4826 * np.median(np.abs(residuals[keep] - center), axis=0)
        keep = (np.abs(residuals - center) <= np.maximum(.035, 3.4*sigma)).all(axis=1)
        if keep.sum() < 8:
            raise ProcessingError('Outlier rejection left too few usable photometric matches.')
    center = np.median(residuals[keep], axis=0)
    deviation = (residuals[keep] - center)
    scatter = 1.4826 * np.median(np.abs(deviation), axis=0)
    quadrants = (xy[keep, 0] >= image.width/2) + 2*(xy[keep, 1] >= image.height/2)
    fields = [np.median(deviation[quadrants == index], axis=0).tolist() if (quadrants == index).sum() >= 2 else None
              for index in range(4)]
    field_disagreement = max((max(abs(x) for x in field) for field in fields if field), default=0)
    confidence = 'review' if keep.sum() < 12 or scatter.max() > .09 or field_disagreement > .10 else 'supported'
    return Calibration(catalog.name, response, catalog.sha256, [float(np.exp(center[0])), 1., float(np.exp(center[1]))],
                       len(left), int(keep.sum()), scatter.tolist(), fields,
                       float(np.sqrt(np.mean(np.asarray(offsets)[keep]**2))), float(capture_year), confidence)


def vectors(radec):
    ra, dec = np.deg2rad(radec).T
    return np.c_[np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)]


def angles(directions):
    x, y, z = np.moveaxis(directions, -1, 0)
    return np.stack((np.rad2deg(np.arctan2(y, x)) % 360, np.rad2deg(np.arctan2(z, np.hypot(x, y)))), axis=-1)


def sky_basis(center):
    ra, dec = np.deg2rad(center)
    east = np.array([-np.sin(ra), np.cos(ra), 0.])
    north = np.array([-np.sin(dec)*np.cos(ra), -np.sin(dec)*np.sin(ra), np.cos(dec)])
    forward = np.array([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])
    return east, north, forward


def solution_cards(center, origin, matrix):
    values = [('WCSAXES', 2), ('CTYPE1', 'RA---TAN'), ('CTYPE2', 'DEC--TAN'), ('RADESYS', 'ICRS'),
              ('CUNIT1', 'deg'), ('CUNIT2', 'deg'), ('CRVAL1', center[0]), ('CRVAL2', center[1]),
              ('CRPIX1', origin[0]+1), ('CRPIX2', origin[1]+1)]
    values.extend((f'CD{i+1}_{j+1}', matrix[i, j]) for i in range(2) for j in range(2))
    return tuple(f"{key:8}= '{value}'" if isinstance(value, str) else f'{key:8}= {value:.14g}' for key, value in values)


def solve_local_catalog(image, catalog, pointing, horizontal_fov, epoch=None, job=None):
    """Constrained local geometric solve for a measured rectilinear focal length."""
    from dataclasses import replace

    from .geometry import Lens, Stars, fit_rotation, sky_fit

    job = job or Job()
    if image.domain != 'linear':
        raise ProcessingError('Local catalog solving requires an unstretched linear sky.')
    if (len(pointing) != 2 or not np.isfinite(pointing).all() or not -90 < pointing[1] < 90 or not 3 < horizontal_fov < 143):
        raise ProcessingError('Set an approximate RA/Dec and a measured rectilinear field between 3° and 143°.')
    if epoch is None:
        if np.any(catalog.proper_motion):
            raise ProcessingError('Supply a capture epoch when the chosen catalog uses proper motion.')
        epoch = float(np.median(catalog.epoch))
    detected = detect_stars(image, limit=150)
    if (~detected.saturated).sum() < 12:
        raise ProcessingError('Local solving needs at least 12 eligible measured stars.')
    field = Lens(image.shape, (image.width - 1)/2 / np.tan(np.deg2rad(horizontal_fov/2)))
    east, north, front = sky_basis(pointing)
    basis = np.column_stack((-east, -north, front))
    world = vectors(catalog.at_epoch(epoch))
    context = world @ basis
    catalog_pixels = field.pixels(context)
    margin = max(image.shape) * .27
    eligible = np.isfinite(catalog_pixels).all(axis=1) & (catalog_pixels[:, 0] >= -margin) & (catalog_pixels[:, 1] >= -margin)
    eligible &= (catalog_pixels[:, 0] <= image.width+margin) & (catalog_pixels[:, 1] <= image.height+margin)
    selected = np.flatnonzero(eligible)
    if selected.size < 12:
        raise ProcessingError('Catalog has too few stars around the supplied field center, or the field estimate is incorrect.')
    flux = np.sum(catalog.relative_flux[selected], axis=1)
    if len(selected) > 230:
        brightest = np.argsort(flux)[-230:][::-1]
        selected, flux = selected[brightest], flux[brightest]
    targets = Stars(catalog_pixels[selected], flux, np.ones(len(selected)), np.ones(len(selected)),
                    np.zeros(len(selected), bool), 0., 0.)
    trials = []
    for sign in (1., -1.):
        job.report('Matching measured and local catalog stars', .3 if sign > 0 else .65)
        points = (detected.points - field.center) * [sign, 1.] + field.center
        probe = replace(detected, points=points)
        try:
            fit = sky_fit(probe, targets, 'camera', 'catalog', field, field, rotation=True)
        except ProcessingError:
            job.check()
            continue
        source = points[~detected.saturated]
        left, right, residual = nearest_matches(fit.mapping.map(source), targets.points, max(1.4, min(3., fit.rms*2)))
        if len(left) < 12:
            continue
        local = fit_rotation(field.rays(source[left]), context[selected[right]])
        camera_to_sky = basis @ local @ np.diag([sign, 1., 1.])
        center = angles(camera_to_sky[:, 2])
        next_east, next_north, _ = sky_basis(center)
        matrix = np.vstack((next_east, next_north)) @ camera_to_sky[:, :2] * (180/np.pi/field.scale)
        solution = Solution.parse(solution_cards(center, field.center, matrix), image.shape)
        predicted = solution.world_to_pixel(catalog.at_epoch(epoch)[selected[right]])
        original = (source[left] - field.center) * [sign, 1.] + field.center
        values = np.linalg.norm(predicted - original, axis=1)
        rms = float(np.sqrt(np.mean(values**2)))
        field_spread = float(np.min(np.ptp(original, axis=0) / np.asarray(image.shape[::-1])))
        if rms > .85 or field_spread < .22:
            continue
        report = {'backend': 'Constrained local rectilinear catalog geometry', 'catalog': catalog.name,
                  'catalog_sha256': catalog.sha256, 'matches': len(left), 'rms_px': rms,
                  'position_degrees': center.tolist(), 'field_spread': field_spread,
                  'input_fov_degrees': horizontal_fov, 'epoch': epoch, 'mirror_axis': bool(sign < 0)}
        trials.append((solution, report))
    if not trials:
        raise ProcessingError('The local catalog did not give a well-conditioned fit. Review the pointing, achievable focal scale, crop and lens projection.')
    return max(trials, key=lambda entry: (entry[1]['matches'], -entry[1]['rms_px']))
