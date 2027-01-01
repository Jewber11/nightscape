"""Hugin-backed panorama geometry with separate sky and terrain solutions."""
from dataclasses import dataclass, replace
from itertools import combinations
import json
from pathlib import Path
import re
import shlex
import shutil
import tempfile

import numpy as np

from .core import Cancelled, Coordinates, Image, Job, ProcessingError, Space, luminance
from .edit import crop_rectangle
from .external import find_tool, invoke, version_line
from .geometry import Lens, detect_stars, fit_rotation, nearest_matches, sky_fit
from .io import export_image, load_image
from .lens_profiles import horizontal_field, lens_profile
from .numerics import blur_valid, box, grid, sample
from .panorama_balance import balance_overlap, canvas_axis, correct
from .panorama_time import axial_rotation, capture_timestamp, earth_orientation
from .photometry import Solution, read_cards, vectors
from .pipeline import disk_array, fit_record, frame_lens, process
from .project import Mode, Project, atomic_json

PROJECTIONS = {'Rectilinear': 0, 'Cylindrical': 1, 'Equirectangular': 2}
REQUIRED = {
    'pto_gen': ('--output', '--fov'), 'cpfind': ('--allpairs',),
    'cpclean': ('--output',), 'autooptimiser': ('-n', '-p'),
    'pano_modify': ('--projection', '--canvas', '--fov', '--straighten'), 'nona': ('--ignore-exposure', 'FLOAT'),
}
POINTS = re.compile(r'^[cC]\s+')
IMAGE_NAME = re.compile(r'\bn"[^"]*"\s*$')
PANORAMA_MASK = re.compile(r'\sS[-\d,]+')
POSE_KEYS = ('y', 'p', 'r')
POSITION_KEYS = ('TrX', 'TrY', 'TrZ')
POSE_FIELD = re.compile(r'(?<!\S)(' + '|'.join(POSE_KEYS + POSITION_KEYS) + r')'
                        r'(=\d+|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?=\s|$)')
FOV_FIELD = re.compile(r'(?<!\S)v(?:=\d+|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?=\s|$)')
# PanoTools uses forward, left and up. Lens uses right, down and forward.
CAMERA_TO_PTO = np.array(((0., 0., 1.), (-1., 0., 0.), (0., -1., 0.)))


@dataclass(frozen=True)
class Panel:
    name: str
    sky: Image
    ground: Image
    alpha: np.ndarray
    focal: float
    time: str | None
    projection: str = 'Rectilinear'
    wcs: Solution | None = None
    decoded_lens: Lens | None = None
    profile_field: float | None = None

    def to_world(self, points):
        if self.decoded_lens is not None:
            points = self.decoded_lens.distort(points)
        return self.wcs.pixel_to_world(points)

    def from_world(self, directions):
        points = self.wcs.world_to_pixel(directions)
        return self.decoded_lens.undistort(points) if self.decoded_lens is not None else points


@dataclass
class Mosaic:
    image: Image
    sky: Image
    ground: Image
    alpha: np.ndarray
    sky_coverage: np.ndarray
    ground_coverage: np.ndarray
    directory: Path
    report: dict


def crop_mosaic(mosaic, rectangle):
    left, top, right, bottom = rectangle
    if rectangle == (0, 0, mosaic.image.width, mosaic.image.height):
        return mosaic
    region = np.s_[top:bottom, left:right]

    def crop_image(image):
        history = (*image.coordinates.history, f'panorama crop [{left}, {top}, {right}, {bottom}]')
        return replace(image, rgb=image.rgb[region], valid=image.valid[region],
                       variance=image.variance[region] if image.variance is not None else None,
                       coordinates=replace(image.coordinates, history=history))

    report = mosaic.report | {'crop_pixels': list(rectangle)}
    image = crop_image(mosaic.image)
    report['uncovered_pixels'] = int((~image.valid).sum())
    return replace(mosaic, image=image, sky=crop_image(mosaic.sky), ground=crop_image(mosaic.ground),
                   alpha=mosaic.alpha[region], sky_coverage=mosaic.sky_coverage[region],
                   ground_coverage=mosaic.ground_coverage[region], report=report)


def read_pto(path):
    if path.stat().st_size > 24_000_000:
        raise ProcessingError('Hugin project is larger than the supported PTO limit.')
    return path.read_text(encoding='utf-8').splitlines()


def write_pto(path, lines):
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def project_line(lines):
    try:
        return next(line for line in lines if line.startswith('p '))
    except StopIteration as exc:
        raise ProcessingError('Hugin PTO is missing its panorama canvas.') from exc


def control_points(lines):
    points = []
    for line in lines:
        if not POINTS.match(line):
            continue
        fields = {}
        tokens = re.findall(r'(?:^|\s)([nNxXyYt])([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)', line)
        for key, value in tokens:
            fields[key] = float(value)
        if all(field in fields for field in ('n', 'N', 'x', 'X', 'y', 'Y')) and fields.get('t', 0) == 0:
            points.append((int(fields['n']), int(fields['N']), fields['x'], fields['y'], fields['X'], fields['Y']))
    return points


def point_line(point):
    i, j, x1, y1, x2, y2 = point
    return f'c n{i} N{j} x{x1:.7f} y{y1:.7f} X{x2:.7f} Y{y2:.7f} t0'


def connected(points, count, branch):
    seen = {0}
    for _ in range(count):
        previous = len(seen)
        for first, second, *_ in points:
            if not 0 <= first < count or not 0 <= second < count:
                raise ProcessingError('Hugin control points refer to unknown panels.')
            if first in seen or second in seen:
                seen.update((first, second))
        if len(seen) == previous:
            break
    if len(seen) < count:
        raise ProcessingError(f'{branch.capitalize()} panels are disconnected. Add corresponding control points in Hugin and resume from the saved PTOs.')


def image_names(lines):
    names = []
    for line in lines:
        if line.startswith('i '):
            tokens = shlex.split(line)
            name = next((token[1:] for token in tokens[1:] if token.startswith('n') and not token[1:].startswith('=')), '')
            names.append(name)
    return names


def replace_names(lines, names):
    count = 0
    output = []
    for line in lines:
        if line.startswith('i '):
            if count >= len(names) or not IMAGE_NAME.search(line):
                raise ProcessingError('Unexpected Hugin image list layout.')
            line = IMAGE_NAME.sub(lambda _: f'n"{names[count]}"', line)
            count += 1
        output.append(line)
    if count != len(names):
        raise ProcessingError('Hugin project is missing panel images.')
    return output


def pto_matrix(yaw, pitch, roll):
    yaw, pitch, roll = np.deg2rad((yaw, pitch, roll))
    return axial_rotation(2, -yaw) @ axial_rotation(1, -pitch) @ axial_rotation(0, roll)


def pto_angles(matrix):
    level = np.hypot(matrix[0, 0], matrix[1, 0])
    pitch = np.arctan2(matrix[2, 0], level)
    if level < 1.e-10:
        # At the pole yaw and roll are coupled. Use the equivalent zero-roll pose.
        return np.rad2deg((np.arctan2(matrix[0, 1], matrix[1, 1]), pitch, 0.))
    return np.rad2deg((np.arctan2(-matrix[1, 0], matrix[0, 0]), pitch,
                       np.arctan2(matrix[2, 1], matrix[2, 2])))


def pto_poses(lines):
    fields = []
    for line in lines:
        if line.startswith('i '):
            location = IMAGE_NAME.search(line)
            if location is None:
                raise ProcessingError('The Hugin image line has no usable filename.')
            fields.append(dict(POSE_FIELD.findall(line[:location.start()])))
    if not fields:
        raise ProcessingError('The Hugin PTO has no image poses.')
    for lookup, variables in enumerate(fields):
        values = []
        for key in POSE_KEYS + POSITION_KEYS:
            value = variables.get(key, '0')
            visited = {lookup}
            while value.startswith('='):
                target = int(value[1:])
                if target >= len(fields) or target in visited:
                    raise ProcessingError('The Hugin PTO contains an invalid image pose link.')
                visited.add(target)
                value = fields[target].get(key, '0')
            values.append(float(value))
        if not np.isfinite(values).all():
            raise ProcessingError('The Hugin PTO contains a nonfinite image pose.')
        yield pto_matrix(*values[:3]), np.array(values[3:])


def reconcile_sky_pose(sky_lines, ground_lines, camera_rotation):
    """Apply one rotation to all sky images on the chosen terrestrial canvas."""
    sky = list(pto_poses(sky_lines))
    ground, ground_position = next(pto_poses(ground_lines))
    turn = ground @ CAMERA_TO_PTO @ camera_rotation @ CAMERA_TO_PTO.T @ sky[0][0].T
    if np.allclose(turn, np.eye(3), rtol=0, atol=1.e-11) and not np.any(ground_position):
        return sky_lines
    if np.any(ground_position) or any(np.any(position) for _, position in sky):
        raise ProcessingError('Use a rotation-only sky PTO and a terrestrial anchor without translation to reconcile sky and ground.')
    solved = iter(sky)
    output = []
    for line in sky_lines:
        if line.startswith('i '):
            index = IMAGE_NAME.search(line).start()
            prefix = POSE_FIELD.sub(lambda match: '' if match[1] in POSE_KEYS else match[0], line[:index]).rstrip()
            orientation, _ = next(solved)
            angles = pto_angles(turn @ orientation)
            pose = ' '.join(f'{key}{angle:.12g}' for key, angle in zip(POSE_KEYS, angles))
            line = f'{prefix} {pose} {line[index:]}'
        output.append(line)
    return output


def reference_sky_rotation(panel, requested_time):
    """Infer the stationary camera's Earth-fixed orientation from its photographed WCS."""
    if not requested_time:
        anchor = capture_timestamp(panel.time, panel.sky.metadata.get('timezone'))
        return np.eye(3), {
            'method': 'anchor image', 'reference_time': anchor.isoformat() if anchor else panel.time,
            'anchor_clock': 'UTC offset available' if anchor else 'clock or UTC offset unavailable',
            'confidence': 'image anchor',
        }
    chosen = capture_timestamp(requested_time)
    if chosen is None:
        raise ProcessingError('Enter a sky reference time with a UTC offset, for example 2026-08-12T04:25:00Z.')
    anchor = capture_timestamp(panel.time, panel.sky.metadata.get('timezone'))
    if anchor is None:
        raise ProcessingError('Add a capture time with a UTC offset to the reference sky frame before setting a different sky reference time.')
    details = {'reference_time': chosen.isoformat(), 'anchor_time': anchor.isoformat(),
               'seconds_from_anchor': (chosen-anchor).total_seconds()}
    if chosen == anchor:
        return np.eye(3), details | {'method': 'anchor image', 'confidence': 'image anchor'}
    if panel.wcs is None:
        raise ProcessingError('Attach a calibrated WCS to the reference panel before setting a different sky reference time.')

    lens = Lens(panel.sky.shape, panel.focal, projection=panel.projection)
    # Spread constraints across the lens to reject WCS solved for another focal
    # length, crop, mirrored sensor array or incompatible projection.
    points = lens.center + np.stack(np.meshgrid(np.linspace(-.41, .41, 9)*panel.sky.width,
                                               np.linspace(-.41, .41, 7)*panel.sky.height), axis=-1).reshape(-1, 2)
    world = vectors(panel.to_world(points))
    if not np.isfinite(world).all():
        raise ProcessingError('The reference panel WCS has undefined directions inside the image.')
    camera_to_world = fit_rotation(lens.rays(points), world)
    error = np.linalg.norm(lens.pixels(world @ camera_to_world)-points, axis=1)
    rms = float(np.sqrt(np.mean(error*error)))
    if not np.isfinite(rms) or rms > max(1., panel.sky.width*.0008):
        raise ProcessingError(f'The reference WCS and panel lens disagree ({rms:.2f} px RMS). Confirm the field of view and pixel orientation.')
    anchor_pose, target_pose = earth_orientation(anchor), earth_orientation(chosen)
    turn = camera_to_world.T @ anchor_pose.T @ target_pose @ camera_to_world
    return turn, details | {
        'method': 'WCS and mean sidereal rotation', 'wcs_lens_rms_px': rms,
        'confidence': 'approximate celestial geometry', 'clock_uncertainty': 'camera timestamp accuracy unspecified',
    }


def only_terrain_points(lines, panels):
    def is_valid(index, x, y):
        panel = panels[index].ground
        xx, yy = int(round(x)), int(round(y))
        return 4 <= xx < panel.width-4 and 4 <= yy < panel.height-4 and panel.valid[yy-3:yy+4, xx-3:xx+4].all()
    points = [item for item in control_points(lines) if
              is_valid(item[0], item[2], item[3]) and is_valid(item[1], item[4], item[5])]
    return [line for line in lines if not POINTS.match(line)] + [point_line(point) for point in points]


def wcs_overlap(first, second, lens_a, lens_b):
    """Build sky-only control pairs from two checked WCS footprints."""
    margins = np.maximum(3., np.array(first.sky.shape[::-1])*.06)
    end = np.array(first.sky.shape[::-1]) - 1. - margins
    points = np.stack(np.meshgrid(np.linspace(margins[0], end[0], 16),
                                 np.linspace(margins[1], end[1], 12)), axis=-1).reshape(-1, 2)
    targets = second.from_world(first.to_world(points))
    valid_a, inside_a = sample(first.sky.valid, points, nearest=True)
    valid_b, inside_b = sample(second.sky.valid, targets, nearest=True)
    reverse = first.from_world(second.to_world(targets))
    valid = valid_a & inside_a & valid_b & inside_b & (np.linalg.norm(reverse-points, axis=1) < .15)
    points, targets = points[valid], targets[valid]
    if len(points) < 5 or np.min(np.ptp(points, axis=0)) < min(first.sky.shape)*.09:
        raise ProcessingError('The WCS footprints have insufficient shared sky coverage.')
    rays = lens_b.rays(targets)
    rotation = fit_rotation(rays, lens_a.rays(points))
    errors = np.linalg.norm(lens_a.pixels(rays @ rotation.T)-points, axis=1)
    rms = float(np.sqrt(np.mean(errors**2)))
    if not np.isfinite(rms) or rms > max(.95, first.sky.width*.0007):
        raise ProcessingError(f'WCS predictions disagree with the panorama lens geometry ({rms:.2f} px RMS).')
    return points, targets, rms


def stellar_control_pairs(panels, job):
    points, report = [], {}
    catalogs = [detect_stars(panel.sky, limit=260) for panel in panels]
    lenses = [Lens(panel.sky.shape, panel.focal, projection=panel.projection) for panel in panels]
    for i, j in combinations(range(len(panels)), 2):
        job.check()
        first, second = panels[i], panels[j]
        a = catalogs[i].points[~catalogs[i].saturated]
        b = catalogs[j].points[~catalogs[j].saturated]
        key = f'{first.name} / {second.name}'
        try:
            fit = sky_fit(catalogs[j], catalogs[i], str(j), str(i), lenses[j], lenses[i], rotation=True)
            if fit.rms > max(.8, first.sky.width*.00065):
                raise ProcessingError(f'Overlap stars show {fit.rms:.2f} px RMS residual.')
            source, target, _ = nearest_matches(fit.mapping.map(b), a, max(.85, fit.rms*2.5))
            if len(source) < 5:
                raise ProcessingError('Fewer than five consistent shared stars.')
            points.extend((i, j, *a[v], *b[u]) for u, v in zip(source, target))
            report[key] = fit_record(fit) | {'method': 'matched photographed stars'}
            continue
        except Cancelled:
            raise
        except ProcessingError as exc:
            report[key] = {'review': str(exc)}
        if first.wcs is None or second.wcs is None:
            continue
        try:
            measured, projected, rms = wcs_overlap(first, second, lenses[i], lenses[j])
            # When measured stars are present, reject a WCS fallback that evidently
            # describes another framing or a differently oriented pixel grid.
            prediction = first.from_world(second.to_world(b))
            expected, inside = sample(first.sky.valid, prediction, nearest=True)
            eligible = expected & inside
            source, target, _ = nearest_matches(prediction[eligible], a, 1.8)
            if np.count_nonzero(eligible) >= 9 and len(a) >= 9 and len(source) < 3:
                raise ProcessingError('Photographed stars do not corroborate the WCS predictions in the overlap.')
            points.extend((i, j, *u, *v) for u, v in zip(measured, projected))
            report[key].update(
                method='calibrated celestial WCS', wcs_pairs=len(measured), lens_rms_px=rms,
                star_confirmations=len(source),
            )
        except ProcessingError as exc:
            report[key]['wcs_review'] = str(exc)
    return points, report


def apply_panel_fields(lines, fields):
    indexes = [index for index, line in enumerate(lines) if line.startswith('i ')]
    if len(indexes) != len(fields):
        raise ProcessingError('Hugin did not generate one image record for each measured panel field.')
    updated = list(lines)
    for index, field in zip(indexes, fields):
        updated[index], count = FOV_FIELD.subn(f'v{field:.10g}', lines[index], count=1)
        if not count:
            raise ProcessingError('A Hugin image record is missing its lens field.')
    return updated


class Hugin:
    def __init__(self, job=None):
        self.job = job or Job()
        self.executables, self.versions = {}, {}
        for name, required in REQUIRED.items():
            path = find_tool(name)
            if not path:
                raise ProcessingError(f'Hugin tool {name} is missing. Install the Hugin command-line tools.')
            info = invoke([path, '--help'], self.job, timeout=12, checked=False).output
            if not all(flag in info for flag in required):
                info += invoke([path, '-h'], self.job, timeout=12, checked=False).output
            if not all(flag in info for flag in required):
                raise ProcessingError(f'The installed Hugin tool {name} lacks required options {required}.')
            self.executables[name] = path
            self.versions[name] = version_line(info) or 'version unavailable'

    def run(self, name, arguments, directory, timeout=900):
        return invoke([self.executables[name], *arguments], self.job, cwd=directory, timeout=timeout,
                      environment={'XDG_CONFIG_HOME': str(directory / '.hugin-config')}).output

    def generate(self, panels, branch, directory, fov):
        paths = [f'{branch}-{index:03}.tif' for index in range(len(panels))]
        target = f'{branch}-input.pto'
        source_projection = '3' if panels[0].projection == 'Equidistant' else '0'
        first_field = panels[0].profile_field or fov
        self.run('pto_gen', ['-p', source_projection, '-f', f'{first_field:.9g}', '-o', target, *paths], directory)
        lines = read_pto(directory / target)
        if panels[0].profile_field is not None:
            lines = apply_panel_fields(lines, [panel.profile_field for panel in panels])
        # Develop TIFFs in linear sRGB and retain the same declared linear response in Hugin.
        lines = [re.sub(r'\sRt\d+', '', line).replace(' n"', ' Rt1 n"') if line.startswith('i ') else line
                 for line in lines]
        write_pto(directory / target, lines)
        return target

    def solve_ground(self, panels, input_path, directory):
        self.run('cpfind', ['--allpairs', '-o', 'ground-candidates.pto', input_path], directory)
        filtered = only_terrain_points(read_pto(directory / 'ground-candidates.pto'), panels)
        write_pto(directory / 'ground-review.pto', filtered)
        connected(control_points(filtered), len(panels), 'foreground')
        self.run('cpclean', ['--output=ground-review.pto.tmp', 'ground-review.pto'], directory)
        clean = read_pto(directory / 'ground-review.pto.tmp')
        connected(control_points(clean), len(panels), 'foreground')
        write_pto(directory / 'ground-review.pto', clean)
        self.run('autooptimiser', ['-p', '-o', 'ground-optimized.pto', 'ground-review.pto'], directory)
        return 'ground-optimized.pto'

    def solve_sky(self, panels, input_path, directory, report):
        star_points, diagnostics = stellar_control_pairs(panels, self.job)
        report.update(diagnostics)
        lines = [line for line in read_pto(directory / input_path) if not POINTS.match(line)]
        write_pto(directory / 'sky-review.pto', lines + [point_line(point) for point in star_points])
        connected(star_points, len(panels), 'sky')
        self.run('autooptimiser', ['-p', '-o', 'sky-optimized.pto', 'sky-review.pto'], directory)
        return 'sky-optimized.pto'

    def canvas(self, input_name, directory, projection, width=0, *, level=False):
        args = [f'--projection={PROJECTIONS[projection]}', '--fov=AUTO', '--canvas=AUTO',
                '--output=ground.pto', input_name]
        if level:
            args.insert(0, '--straighten')
        self.run('pano_modify', args, directory)
        lines = read_pto(directory / 'ground.pto')
        if width:
            canvas = project_line(lines)
            old_w, old_h = (float(re.search(rf'\s{axis}(\d+)', canvas)[1]) for axis in ('w', 'h'))
            height = max(1, round(width*old_h/old_w))
            self.run('pano_modify', [f'--canvas={width}x{height}', '--output=ground-fixed.pto', 'ground.pto'], directory)
            lines = read_pto(directory / 'ground-fixed.pto')
        # Full shared canvas. Cropping the two branches independently would offset them.
        lines = [re.sub(r'\sn"[^"]*"', ' n"TIFF_m c:NONE"', PANORAMA_MASK.sub('', line))
                 if line.startswith('p ') else line for line in lines]
        write_pto(directory / 'ground.pto', lines)
        return lines

    def remap(self, pto, prefix, directory, count, shape, decoded=None):
        output = []
        with tempfile.TemporaryDirectory(dir=directory, prefix='nona-active-') as workspace:
            stem = Path(workspace) / prefix
            self.run('nona', ['-m', 'TIFF_m', '-p', 'FLOAT', '-z', 'NONE', '--ignore-exposure', '-o', stem, pto], directory)
            for index in range(count):
                self.job.check()
                file = stem.with_name(f'{prefix}{index:04}.tif')
                if not file.is_file() or file.is_symlink():
                    raise ProcessingError(f'Hugin did not produce the expected {prefix} panel {index+1}.')
                data = load_image(file, self.job, transfer='linear')
                if data.shape != shape or data.metadata.get('bits') != 32:
                    raise ProcessingError('Hugin did not preserve a full shared float canvas. Inspect the saved PTO output settings.')
                if decoded is not None:
                    rgb, valid = data.rgb, data.valid
                    needed = rgb.nbytes + valid.nbytes
                    if shutil.disk_usage(decoded).free < needed + 64*1024**2:
                        raise ProcessingError('Insufficient scratch space for remapped panorama coverage and color tiles.')
                    data.rgb = disk_array(decoded / f'{prefix}{index}-rgb.npy', rgb)
                    data.valid = disk_array(decoded / f'{prefix}{index}-valid.npy', valid)
                output.append(data)
        return output


# Use a separate full-range probe so Hugin builds that clamp or gamma-convert cannot silently change the data.
def validate_renderer(backend, directory, *, check_pose=False):
    yy, xx = np.mgrid[0:64, 0:64]
    rgb = np.stack([np.full((64, 64), -.15), (xx+yy)/77, np.full((64, 64), 1.27)], axis=-1).astype('f4')
    filename = 'probe-000.tif'
    validity = np.ones((64, 64), bool)
    validity[25:39, 25:39] = False
    export_image(Image(rgb, validity), directory / filename, 32, job=backend.job)
    test = [f'p f0 w64 h64 v50 E0 R0 n"TIFF_m c:NONE"', 'm g1 i0 f0 m2 p0.00784314',
            f'i w64 h64 f0 v50 Ra0 Rb0 Rc0 Rd0 Re0 Eev0 Er1 Eb1 r0 p0 y0 a0 b0 c0 d0 e0 g0 t0 Rt1 n"{filename}"']
    write_pto(directory / 'range-probe.pto', test)
    remapped, = backend.remap('range-probe.pto', 'range-probe-', directory, 1, (64, 64))
    visible = validity & (xx >= 8) & (xx < 56) & (yy >= 8) & (yy < 56)
    visible[21:43, 21:43] = False
    if (not remapped.valid[visible].all() or remapped.valid[29:35, 29:35].any() or
            np.max(np.abs(remapped.rgb[visible] - rgb[visible])) > .015):
        raise ProcessingError('Installed nona altered range, response or coverage on the linear float round trip. Review the saved PTO files in Hugin.')
    if not check_pose:
        return

    shape = (96, 128)
    yy, xx = np.indices(shape)
    targets = np.array(((63., 47.), (82., 45.), (59., 67.)))
    peaks = np.stack([np.exp(-((xx-x)**2 + (yy-y)**2)/(2*2.**2)) for x, y in targets], axis=-1)
    export_image(Image(peaks), directory / 'pose-probe.tif', 32, job=backend.job)
    write_pto(directory / 'pose-probe.pto', [
        'p f0 w128 h96 v65 E0 R0 n"TIFF_m c:NONE"', 'm g1 i0 f0 m2 p0.00784314',
        'i w128 h96 f0 v65 Ra0 Rb0 Rc0 Rd0 Re0 Eev0 Er1 Eb1 r-7 p5 y9 a0 b0 c0 d0 e0 g0 t0 Rt1 n"pose-probe.tif"',
    ])
    observed, = backend.remap('pose-probe.pto', 'pose-probe-', directory, 1, shape)
    lens = Lens(shape, shape[1]/(2*np.tan(np.deg2rad(65/2))))
    pose = CAMERA_TO_PTO.T @ pto_matrix(9., 5., -7.) @ CAMERA_TO_PTO
    expected = lens.pixels(lens.rays(targets) @ pose.T)
    for channel, position in enumerate(expected):
        signal = np.where(observed.valid, np.maximum(observed.rgb[..., channel]-.15, 0.), 0.)
        total = signal.sum()
        if total <= 0 or np.linalg.norm([np.sum(xx*signal)/total-position[0],
                                        np.sum(yy*signal)/total-position[1]]) > 1.25:
            raise ProcessingError('Installed nona disagrees with the checked panorama yaw, pitch or roll mapping.')



def rectify_panel(sky, ground, alpha, lens, job):
    """Remove measured radial distortion once before handing pixels to Hugin."""
    if not lens.k1 and not lens.k2:
        return sky, ground, alpha
    height, width = sky.shape
    skylight = np.zeros_like(sky.rgb)
    landscape = np.zeros_like(ground.rgb)
    sky_valid = np.zeros(sky.shape, bool)
    terrain_valid = np.zeros(ground.shape, bool)
    output_alpha = np.zeros(alpha.shape, 'f4')
    for top in range(0, height, 64):
        job.check()
        region = np.s_[top:top+64]
        points = lens.distort(grid(0, top, width, min(64, height-top)))
        skylight[region], sky_valid[region] = sample(sky.rgb, points, sky.valid)
        landscape[region], terrain_valid[region] = sample(ground.rgb, points, ground.valid)
        output_alpha[region], found = sample(alpha, points)
        output_alpha[region] = np.where(found, output_alpha[region], 0.)
    sky_metadata = {key: value for key, value in sky.metadata.items() if key != 'wcs'}
    return (replace(sky, rgb=skylight, valid=sky_valid, metadata=sky_metadata),
            replace(ground, rgb=landscape, valid=terrain_valid), output_alpha)


def panel_prep(project, groups, job, fov, solutions=None):
    panels = []
    for index, group in enumerate(groups):
        job.report(f'Stacking panorama panel {group}', index / len(groups))
        frames = [frame for frame in project.frames if frame.group == group]
        if not frames:
            raise ProcessingError(f'Panel {group} has no source frames.')
        ids = {frame.id for frame in frames}
        recipe = replace(project.recipe, mode=Mode.SKY, pinned={},
                         sky_reference=project.recipe.sky_reference if project.recipe.sky_reference in ids else '',
                         ground_reference=project.recipe.ground_reference if project.recipe.ground_reference in ids else '')
        subproject = Project(frames, recipe, [stroke for stroke in project.strokes if stroke.anchor in ids], root=project.root)
        masters = process(subproject, job)
        if not masters.sky or not masters.ground:
            raise ProcessingError(f'Panel {group} needs both a sky master and a foreground master.')
        sky, ground = masters.sky.image, masters.ground.image
        if sky.domain != 'linear' or ground.domain != 'linear':
            raise ProcessingError('Mosaics require linear floating TIFF/FITS or camera RAW panels.')
        height, width = sky.shape
        alpha = np.empty(sky.shape, 'f4')
        for top in range(0, height, 64):
            coords = grid(0, top, width, min(64, height-top))
            mapped = masters.sky_to_ground.map(coords)
            values, covered = sample(masters.selection.alpha, mapped)
            alpha[top:top+64] = np.where(covered, values, 1)
        if sky.shape != ground.shape or not masters.sky_to_ground.is_identity:
            rgb, valid = np.zeros_like(sky.rgb), np.zeros(sky.shape, bool)
            for top in range(0, height, 64):
                coords = grid(0, top, width, min(64, height-top))
                rgb[top:top+64], valid[top:top+64] = sample(ground.rgb, masters.sky_to_ground.map(coords), ground.valid)
            ground = replace(ground, rgb=rgb, valid=valid)
        profile_field = None
        if recipe.lens_profile:
            lens = frame_lens(sky, recipe)
            ground_frame = subproject.lookup(ground.coordinates.anchor)
            if ground_frame:
                lens_profile(recipe.lens_profile).for_frame(sky.shape, ground_frame.metadata)
            profile_field = horizontal_field(lens)
        else:
            projection = recipe.lens_projection
            radian = np.deg2rad(fov/2)
            focal = (width-1)/2 / (radian if projection == 'Equidistant' else np.tan(radian))
            lens = Lens(sky.shape, focal, recipe.lens_k1, recipe.lens_k2, projection)
        cards = (solutions or {}).get(group) or sky.metadata.get('wcs')
        if (not cards and project.recipe.sky_solution and
                project.recipe.sky_solution.get('signature') == masters.report['signatures'].get('sky')):
            cards = project.recipe.sky_solution.get('cards')
        try:
            wcs = Solution.parse(cards, sky.shape) if cards else None
        except ProcessingError as exc:
            raise ProcessingError(f'Panel {group} has invalid decoded-sky WCS. {exc}') from exc
        sky, ground, alpha = rectify_panel(sky, ground, alpha, lens, job)
        panels.append(Panel(group, sky, ground, alpha, lens.scale, sky.metadata.get('capture_time'), lens.projection,
                            wcs, lens if lens.k1 or lens.k2 else None, profile_field))
    return panels


def blend_panels(images, space, job, normalize=True, directory=None, *, match_sky_gradients=True):
    if not images or any(image.shape != images[0].shape for image in images):
        raise ProcessingError('Panorama remaps must share an output shape.')
    height, width = images[0].shape
    if normalize:
        gains, planes, measurements = balance_overlap(images, space, job, match_sky_gradients=match_sky_gradients)
    else:
        gains, planes, measurements = np.ones((len(images), 3), 'f4'), np.zeros((len(images), 3, 3), 'f4'), []
    x_axis, y_axis = canvas_axis(np.arange(width), width), canvas_axis(np.arange(height), height)
    if directory is not None:
        output = np.lib.format.open_memmap(directory / f'{space.value}-blend-rgb.npy', 'w+', dtype='f4', shape=(height, width, 3))
        covered = np.lib.format.open_memmap(directory / f'{space.value}-blend-coverage.npy', 'w+', dtype='u2', shape=(height, width))
    else:
        output, covered = np.empty((height, width, 3), 'f4'), np.empty((height, width), 'u2')
    halo = 24
    for top in range(0, height, 80):
        job.report(f'Blending {space.value}', top/height)
        for left in range(0, width, 280):
            job.check()
            bottom, right = min(height, top+80), min(width, left+280)
            outer_top, outer_left = max(0, top-halo), max(0, left-halo)
            context = np.s_[outer_top:min(height, bottom+halo), outer_left:min(width, right+halo)]
            inner = np.s_[top-outer_top:bottom-outer_top, left-outer_left:right-outer_left]
            target = np.s_[top:bottom, left:right]
            x, y = x_axis[left:right], y_axis[top:bottom, None]
            blend, weights, sharpness = [], [], np.zeros((bottom-top, right-left), 'f4')
            coverage = np.zeros(sharpness.shape, 'u2')
            for index, image in enumerate(images):
                valid = image.valid[context]
                region = valid.astype('f4')
                neighborhood = .45*box(region, 6) + .55*box(region, 24)
                weight = np.where(valid[inner], (.01+neighborhood[inner])**6 * (1-index*.015), 0)
                values = np.where(valid[..., None], image.rgb[context], 0)
                coverage += valid[inner]
                weights.append(weight)
                blend.append(correct(values[inner], gains[index], planes[index], x, y))
                if space == Space.SKY:
                    gray = luminance(values)
                    contrast = gray - blur_valid(gray, valid, 4)
                    bright = box((valid & (contrast > .027)).astype('f4'), 2)[inner]
                    np.maximum(sharpness, bright, out=sharpness)
            weights = np.stack(weights)
            total = np.sum(weights, axis=0)
            tile = np.zeros((*coverage.shape, 3), 'f4')
            for index, contribution in enumerate(blend):
                tile += contribution * weights[index][..., None]
            tile /= np.maximum(total[..., None], 1.e-8)
            if space == Space.SKY:
                winner = np.argmax(weights, axis=0)
                protect = (sharpness > 0) & (coverage > 1)
                for index, contribution in enumerate(blend):
                    selected = protect & (winner == index)
                    tile[selected] = contribution[selected]
            output[target], covered[target] = tile, coverage
    sources = tuple(dict.fromkeys(id_ for image in images for id_ in image.sources))
    return Image(output, covered > 0, Coordinates(space, 'panorama'), sources), covered, {
        'overlap': measurements, 'gains': gains.tolist(), 'gradient_planes': planes.tolist(),
        'uncovered': int((covered == 0).sum())}


def panorama_seam_review(sky_panels, ground_panels, masks, composite, alpha, report, job):
    """Measure disagreement at common canvas coordinates in a bounded review proxy."""
    stride = max(1, (max(composite.shape) + 1535)//1536)
    region = np.s_[::stride, ::stride]
    missing = ~composite.valid[region]
    selection = alpha[region]
    x = canvas_axis(np.arange(0, composite.width, stride), composite.width)
    y = canvas_axis(np.arange(0, composite.height, stride), composite.height)[:, None]

    def measure(panels, balance, eligible, *, masks=False):
        shape = selection.shape
        channels = 1 if masks else 3
        lower, upper = (np.full((*shape, channels), value, 'f4') for value in (np.inf, -np.inf))
        count = np.zeros(shape, 'u2')
        gains = np.asarray(balance.get('gains', np.ones((len(panels), channels))), 'f4')
        planes = np.asarray(balance.get('gradient_planes', np.zeros((len(panels), 3, channels))), 'f4')
        for panel, gain, plane in zip(panels, gains, planes):
            job.check()
            valid = panel.valid[region] & eligible
            data = correct(panel.rgb[region][..., :channels], gain, plane, x, y)
            np.minimum(lower, data, out=lower, where=valid[..., None])
            np.maximum(upper, data, out=upper, where=valid[..., None])
            count += valid
        overlaps = count >= 2
        lower[~overlaps], upper[~overlaps] = 0., 0.
        error = upper - lower
        if not masks:
            error /= np.maximum(.025, np.maximum(np.abs(lower), np.abs(upper)))
        return np.clip(np.max(error, axis=-1), 0, 1), overlaps

    sky_error, sky_overlap = measure(sky_panels, report['sky'], selection > .1)
    ground_error, ground_overlap = measure(ground_panels, report['ground'], selection < .9)
    horizon_error, horizon_overlap = measure(masks, {}, np.ones_like(missing), masks=True)
    review = {'pixel_stride': stride, 'coverage_gaps': int(missing.sum())}
    for name, error, overlap in [('sky', sky_error, sky_overlap), ('ground', ground_error, ground_overlap),
                                ('horizon', horizon_error, horizon_overlap)]:
        counts = int(overlap.sum())
        review[name] = {'overlap_samples': counts,
                        'p95_disagreement': float(np.quantile(error[overlap], .95)) if counts else None,
                        'samples_over_25_percent': int(np.count_nonzero(error[overlap] > .25))}
    visual = np.stack((missing, horizon_error, np.maximum(sky_error, ground_error)), axis=-1)
    return Image(visual, coordinates=composite.coordinates), review


def assemble(project, directory, *, projection='Cylindrical', fov=70., width=0, order=None, reference=None,
             reference_time=None, level=False, crop=None, resume=False, panel_wcs=None, match_sky_gradients=True, job=None):
    job = job or Job()
    if projection not in PROJECTIONS or not project.recipe.lens_profile and not 8 <= fov < 170:
        raise ProcessingError('Choose a supported output projection and measured panel field of view between 8° and 170°.')
    if not 0 <= width <= 60000:
        raise ProcessingError('Panorama output width must be zero for automatic or between 1 and 60,000 pixels.')
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    backend = Hugin(job)
    if not resume and any(directory.iterdir()):
        raise ProcessingError('Choose an empty panorama work directory or explicitly resume from existing reviewed PTOs.')
    groups = list(order or dict.fromkeys(frame.group for frame in project.frames if frame.included and frame.group))
    if len(groups) < 2 or len(groups) > 24 or len(groups) != len(set(groups)):
        raise ProcessingError('Assign distinct group names to at least two and at most 24 enabled panorama panels.')
    if reference:
        if reference not in groups:
            raise ProcessingError('The panorama reference must be one of the enabled groups.')
        groups.remove(reference)
        groups.insert(0, reference)
    project_sources = [*project.frames]
    for item in project_sources:
        path = item.source(project.root).resolve()
        if path.is_relative_to(directory):
            raise ProcessingError('The panorama work directory must be separate from source originals.')
    state = project.state()
    frame_settings = {
        frame['id']: {key: value for key, value in frame.items() if key not in {'id', 'path', 'identity'}}
        for frame in state['frames']
    }
    panel_wcs = panel_wcs or {}
    if unknown := panel_wcs.keys() - set(groups):
        raise ProcessingError('WCS files refer to inactive panorama panels: ' + ', '.join(sorted(unknown)))
    solutions = {}
    for group, path in panel_wcs.items():
        try:
            cards = read_cards(Path(path))
            Solution.parse(cards)
        except (OSError, ProcessingError) as exc:
            raise ProcessingError(f'Could not read a celestial WCS for panel {group}. {exc}') from exc
        solutions[group] = cards
    panels = panel_prep(project, groups, job, fov, solutions)
    turn, timing = reference_sky_rotation(panels[0], reference_time)
    report = {'projection': projection, 'automatic_level': level, 'reference_panel': groups[0],
              'reference_time': timing['reference_time'],
              'sky_reference': timing,
              'panels': [{'name': panel.name, 'capture_time': panel.time, 'has_wcs': panel.wcs is not None,
                          'horizontal_field_deg': panel.profile_field or fov} for panel in panels],
              'tool_versions': backend.versions,
              'warnings': ['Review skyline offset and terrain parallax against the anchor exposure.']}
    if any(panel.decoded_lens is not None for panel in panels):
        report['warnings'].append('Native radial rectification preceded Hugin remapping. Both interpolations are recorded.')
    if timing.get('anchor_clock') == 'clock or UTC offset unavailable':
        report['warnings'].append('The reference sky clock or UTC offset is unavailable. Used the photographed orientation.')
    if timing['method'] == 'WCS and mean sidereal rotation':
        report['warnings'].append('Time mapping assumes a fixed viewpoint and uses UTC as approximate UT1. '
                                  'Atmospheric refraction, nutation and moving objects are outside this model.')
    if not resume:
        for index, panel in enumerate(panels):
            job.check()
            if shutil.disk_usage(directory).free < (panel.sky.rgb.nbytes * 10 + 64 * 1024**2):
                raise ProcessingError('Insufficient panorama scratch space for floating-point products.')
            for branch in ('sky', 'ground'):
                export_image(getattr(panel, branch), directory / f'{branch}-{index:03}.tif', 32, job=job)
            alpha = Image(np.repeat(panel.alpha[..., None], 3, axis=2))
            export_image(alpha, directory / f'alpha-{index:03}.tif', 32, job=job)
        sky_input = backend.generate(panels, 'sky', directory, fov)
        ground_input = backend.generate(panels, 'ground', directory, fov)
        atomic_json(directory / 'panorama-inputs.json', {
            'groups': groups, 'fov': None if project.recipe.lens_profile else fov,
            'panel_wcs': solutions, 'sources': {frame.id: frame.identity['sha256'] for frame in project.frames},
            'frame_settings': frame_settings, 'recipe': state['recipe'], 'strokes': state['strokes']})
        report['stellar_registration'] = {}
        failures = {}
        solved = {}
        for branch, solve in [('ground', lambda: backend.solve_ground(panels, ground_input, directory)),
                              ('sky', lambda: backend.solve_sky(panels, sky_input, directory, report['stellar_registration']))]:
            try:
                solved[branch] = solve()
            except Cancelled:
                raise
            except ProcessingError as exc:
                failures[branch] = str(exc)
        if failures:
            atomic_json(directory / 'panorama-review.json', report | {'failures': failures})
            raise ProcessingError(' '.join(failures.values()) + f' Review the saved files in {directory}.')
        sky_path, ground_path = solved['sky'], solved['ground']
    else:
        try:
            stamp = json.loads((directory / 'panorama-inputs.json').read_text())
        except (OSError, ValueError) as exc:
            raise ProcessingError('Cannot resume without the panorama workspace input record.') from exc
        saved_recipe = stamp.get('recipe')
        if isinstance(saved_recipe, dict):
            saved_recipe = {'lens_profile': {}, 'allow_mixed_sky_response': False,
                            'ground_session_only': True, **saved_recipe}
        saved_frames = stamp.get('frame_settings')
        if (stamp.get('groups') != groups or stamp.get('fov') != (None if project.recipe.lens_profile else fov)
                or stamp.get('panel_wcs', {}) != solutions or
                stamp.get('sources') != {frame.id: frame.identity['sha256'] for frame in project.frames} or
                saved_frames is not None and saved_frames != frame_settings or
                saved_recipe != state['recipe'] or stamp.get('strokes') != state['strokes']):
            raise ProcessingError('Panorama source groups, field of view, WCS or processing recipe changed. Prepare a new workspace.')
        for branch in ('sky', 'ground'):
            review, optimized = directory / f'{branch}-review.pto', directory / f'{branch}-optimized.pto'
            use_review = review.is_file() and (not optimized.is_file() or review.stat().st_mtime_ns > optimized.stat().st_mtime_ns)
            path = review if use_review else optimized
            if not path.is_file() or path.is_symlink():
                raise ProcessingError(f'Save reviewed {branch} control points into {review.name}.')
            lines = read_pto(path)
            if image_names(lines) != [f'{branch}-{i:03}.tif' for i in range(len(panels))]:
                raise ProcessingError('The reviewed PTO must use the original relative panel filenames and order.')
            connected(control_points(lines), len(panels), branch)
            if use_review:
                backend.run('autooptimiser', ['-p', '-o', optimized.name, review.name], directory)
        sky_path, ground_path = 'sky-optimized.pto', 'ground-optimized.pto'
        report['warnings'].append('Used user-reviewed Hugin geometry from the panorama work directory.')
    ground_lines = backend.canvas(ground_path, directory, projection, width, level=level)
    canvas = project_line(ground_lines)
    try:
        target_shape = int(re.search(r'\sh(\d+)', canvas)[1]), int(re.search(r'\sw(\d+)', canvas)[1])
    except (TypeError, ValueError) as exc:
        raise ProcessingError('Hugin did not report valid output canvas dimensions.') from exc
    from .core import check_size
    check_size(target_shape[1], target_shape[0])
    crop_window = crop_rectangle(target_shape, crop)
    pixels = target_shape[0]*target_shape[1]
    if pixels * 98 > project.recipe.memory_mib * 1024**2:
        raise ProcessingError('The shared panorama canvas exceeds the renderer budget. Set a smaller width or increase the memory ceiling.')
    estimated = pixels * (len(panels)*51 + 86)
    if shutil.disk_usage(directory).free < estimated + 128*1024**2:
        raise ProcessingError('The panorama workspace lacks space for floating remaps and coverage tiles.')
    optimized_sky = read_pto(directory / sky_path)
    sky_lines = reconcile_sky_pose(optimized_sky, ground_lines, turn)
    pose_changed = sky_lines is not optimized_sky
    sky_lines = [canvas if line.startswith('p ') else line for line in sky_lines]
    write_pto(directory / 'sky.pto', sky_lines)
    alpha_lines = replace_names(ground_lines, [f'alpha-{i:03}.tif' for i in range(len(panels))])
    write_pto(directory / 'alpha.pto', alpha_lines)
    with tempfile.TemporaryDirectory(dir=directory, prefix='range-check-') as temp:
        validate_renderer(backend, Path(temp), check_pose=pose_changed)
    with tempfile.TemporaryDirectory(dir=directory, prefix='mosaic-tiles-') as scratch:
        decoded = Path(scratch)
        sky_images = backend.remap('sky.pto', 'remap-sky-', directory, len(panels), target_shape, decoded)
        ground_images = backend.remap('ground.pto', 'remap-ground-', directory, len(panels), target_shape, decoded)
        masks = backend.remap('alpha.pto', 'remap-alpha-', directory, len(panels), target_shape, decoded)
        for index, panel in enumerate(panels):
            sky_images[index].sources, ground_images[index].sources = panel.sky.sources, panel.ground.sources
        sky, sky_coverage, report['sky'] = blend_panels(sky_images, Space.SKY, job, directory=decoded,
                                                       match_sky_gradients=match_sky_gradients)
        report['sky']['match_gradients'] = match_sky_gradients
        ground, ground_coverage, report['ground'] = blend_panels(ground_images, Space.GROUND, job, directory=decoded)
        selection, _, _ = blend_panels(masks, Space.PANORAMA, job, normalize=False, directory=decoded)
        alpha = np.where(selection.valid, np.clip(selection.rgb[..., 0], 0, 1), 1)
        rgb, valid = np.zeros_like(sky.rgb), np.zeros(target_shape, dtype=bool)
        for y in range(0, target_shape[0], 80):
            job.check()
            region = np.s_[y:y+80]
            sw, fw = sky.valid[region] * alpha[region], ground.valid[region] * (1-alpha[region])
            total = sw + fw
            rgb[region] = (sky.rgb[region]*sw[..., None] +
                           ground.rgb[region]*fw[..., None]) / np.maximum(total[..., None], 1.e-8)
            valid[region] = total > 1.e-7
        composite = Image(rgb, valid, Coordinates(Space.PANORAMA, groups[0], ('Hugin remap', 'overlap blend')),
                          tuple(dict.fromkeys(sky.sources + ground.sources)))
        review_image, report['seam_review'] = panorama_seam_review(
            sky_images, ground_images, masks, composite, alpha, report, job)
        review_name = 'panorama-seam-review.png'
        export_image(review_image, directory / review_name, job=job)
        report['seam_review']['image'] = review_name
        report['seam_review']['channels'] = {'red': 'coverage gaps', 'green': 'skyline mask disagreement',
                                             'blue': 'normalized sky or foreground RGB disagreement'}
    report['canvas_uncovered_pixels'] = report['uncovered_pixels'] = int((~composite.valid).sum())
    report['canvas_dimensions'] = [composite.width, composite.height]
    report['pto'] = ['ground.pto', 'sky.pto', 'alpha.pto']
    result = crop_mosaic(Mosaic(composite, sky, ground, alpha, sky_coverage, ground_coverage, directory, report),
                         crop_window)
    atomic_json(directory / 'panorama-report.json', result.report)
    return result


def open_in_hugin(path):
    import subprocess
    executable = find_tool('hugin')
    if not executable:
        raise ProcessingError('Install the Hugin graphical application to review a PTO.')
    path = Path(path).resolve()
    if not path.is_file() or path.suffix.lower() != '.pto':
        raise ProcessingError('Select an existing Hugin PTO file.')
    subprocess.Popen([executable, str(path)], start_new_session=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
