"""A float Bayer path for standard, supported 16-bit DNG mosaics.

LibRaw remains the decoder for camera containers and DNG layouts outside this subset.
"""
import ctypes as C
from dataclasses import dataclass, replace
from pathlib import Path
import struct

import numpy as np

from .color import bind
from .core import Coordinates, Image, ProcessingError, Space, check_size
from .metadata import scan
from .project import Role


class UnsupportedSensor(ProcessingError):
    pass


FORMATS = {1: ('B', 1), 3: ('H', 2), 4: ('I', 4), 5: ('II', 8), 9: ('i', 4), 10: ('ii', 8)}
NEEDED = {254, 256, 257, 258, 262, 274, 277, 284, 330, 33421, 33422, 50706, 50710, 50711, 50712,
          50713, 50714, 50715, 50716, 50717, 50721, 50722, 50723, 50724, 50727, 50728, 50729,
          50778, 50779, 50829, 51008, 51009, 51022}


def directory_tags(path):
    size = path.stat().st_size
    with path.open('rb') as source:
        def read(offset, length):
            if not 0 <= offset <= size - length:
                raise UnsupportedSensor('DNG directory points outside the source file.')
            source.seek(offset)
            return source.read(length)
        header = read(0, 8)
        prefix = '<' if header[:2] == b'II' else '>' if header[:2] == b'MM' else None
        if prefix is None or struct.unpack_from(prefix+'H', header, 2)[0] != 42:
            raise UnsupportedSensor('The Bayer path supports classic TIFF-based DNG layouts.')
        pending = [struct.unpack_from(prefix+'I', header, 4)[0]]
        visited, common = set(), None
        while pending and len(visited) < 32:
            location = pending.pop(0)
            if not location or location in visited:
                continue
            visited.add(location)
            count, = struct.unpack(prefix+'H', read(location, 2))
            if count > 2048:
                raise UnsupportedSensor('Too many DNG directory tags.')
            block = read(location+2, count*12+4)
            tags = {}
            for index in range(count):
                offset = index*12
                tag, kind, length = struct.unpack_from(prefix+'HHI', block, offset)
                if tag not in NEEDED or not length or kind not in FORMATS:
                    continue
                code, stride = FORMATS[kind]
                total = length*stride
                if total > 131072:
                    raise UnsupportedSensor('A required DNG calibration tag is too large.')
                value = block[offset+8:offset+8+total] if total <= 4 else read(struct.unpack_from(prefix+'I', block, offset+8)[0], total)
                numeric = struct.unpack(prefix+code*length, value)
                if kind in (5, 10):
                    if 0 in numeric[1::2]:
                        raise UnsupportedSensor('DNG calibration has an invalid rational denominator.')
                    numeric = tuple(x/y for x, y in zip(numeric[::2], numeric[1::2]))
                tags[tag] = numeric
            if common is None:
                common = tags
                if not common.get(50706):
                    raise UnsupportedSensor('No DNG version tag.')
            if tags.get(262) == (32803,) and not (tags.get(254, (0,))[0] & 1):
                return location, common | tags
            pending.extend(tags.get(330, ()))
            next_ifd, = struct.unpack_from(prefix+'I', block, count*12)
            if next_ifd:
                pending.append(next_ifd)
    raise UnsupportedSensor('DNG contains no supported Bayer sensor IFD.')


@dataclass
class Sensor:
    levels: np.ndarray
    valid: np.ndarray
    pattern: np.ndarray
    matrix: np.ndarray
    orientation: int
    white_level: tuple
    active: tuple
    metadata: dict

    @property
    def shape(self):
        return self.levels.shape

    def signature(self):
        return (self.shape, self.active, self.pattern.tobytes(), self.white_level, self.metadata.get('camera_model'))


DAYLIGHT = {17: 2856., 18: 4874., 19: 6774., 20: 5503., 21: 6504., 22: 7504., 23: 5003.,
            1: 5500., 3: 3200., 4: 6000., 9: 5500., 10: 6500., 11: 7500.}


def matrix_data(tags, color, calibration):
    matrix = np.asarray(tags.get(color, ()), dtype='f8')
    individual = np.asarray(tags.get(calibration, np.eye(3).ravel()), dtype='f8')
    if matrix.size != 9 or individual.size != 9:
        raise UnsupportedSensor('DNG color and camera calibration tags must contain 3×3 matrices.')
    return individual.reshape(3, 3) @ matrix.reshape(3, 3)


def temperature(white):
    xy = white[:2]/white.sum()
    denominator = xy[1] - .1858
    if abs(denominator) < 1.e-4:
        return 6500.
    n = (xy[0] - .3320) / denominator
    return float(np.clip(-449*n**3 + 3525*n*n - 6823.3*n + 5520.33, 2300., 9500.))


def camera_matrix(tags):
    """Use the measured camera response and adapt its observed neutral to D65."""
    first = matrix_data(tags, 50721, 50723)
    analog = np.asarray(tags.get(50727, (1, 1, 1)), 'f8')
    neutral = np.asarray(tags.get(50728, (1, 1, 1)), 'f8')
    white_xy = np.asarray(tags.get(50729, ()), 'f8')
    if neutral.shape != (3,) or analog.shape != (3,) or (neutral <= 0).any() or (analog <= 0).any():
        raise UnsupportedSensor('Invalid DNG camera neutral or analog balance.')
    if white_xy.size:
        if white_xy.shape != (2,) or np.any(white_xy <= 0) or white_xy.sum() >= 1:
            raise UnsupportedSensor('Invalid DNG chromaticity for as-shot white.')
        white = np.array([white_xy[0]/white_xy[1], 1., (1-white_xy.sum())/white_xy[1]])
    else:
        white = None
    xyz_to_cam = analog[:, None] * first
    response = 'single matrix'
    if 50722 in tags:
        first_temp = DAYLIGHT.get(tags.get(50778, (0,))[0])
        second_temp = DAYLIGHT.get(tags.get(50779, (0,))[0])
        if not first_temp or not second_temp or abs(first_temp-second_temp) < 100:
            raise UnsupportedSensor('The dual DNG matrices need two supported calibration illuminants.')
        second = matrix_data(tags, 50722, 50724)
        guess = temperature(white) if white is not None else (first_temp+second_temp)/2
        for _ in range(7):
            weight = np.clip((1/guess - 1/first_temp)/(1/second_temp - 1/first_temp), 0., 1.)
            xyz_to_cam = analog[:, None] * ((1-weight)*first + weight*second)
            if white is not None:
                break
            if np.linalg.cond(xyz_to_cam) > 1.e3:
                raise UnsupportedSensor('DNG camera matrix is ill-conditioned.')
            implied_white = np.linalg.solve(xyz_to_cam, neutral)
            if np.any(implied_white <= 0):
                raise UnsupportedSensor('DNG neutral does not map to a positive XYZ white.')
            guess = (guess + temperature(implied_white)) / 2
        response = 'dual matrix with approximate reciprocal illuminant interpolation'
    if np.linalg.cond(xyz_to_cam) > 1.e3:
        raise UnsupportedSensor('DNG camera matrix is ill-conditioned.')
    transform = np.linalg.inv(xyz_to_cam)
    if white is None:
        white = transform @ neutral
    if white[1] <= 0 or (white <= 0).any():
        raise UnsupportedSensor('DNG AsShotNeutral does not map to a positive XYZ white point.')
    white /= white[1]
    bradford = np.array([[.8951, .2664, -.1614], [-.7502, 1.7135, .0367], [.0389, -.0685, 1.0296]])
    destination = np.array([.95047, 1., 1.08883])
    src = bradford @ white
    if (src <= 0).any():
        raise UnsupportedSensor('DNG AsShotNeutral is outside the supported adaptation domain.')
    dst = bradford @ destination
    adapt = np.linalg.inv(bradford) @ np.diag(dst/src) @ bradford
    xyz_to_rgb = np.array([[3.2404542, -1.5371385, -.4985314], [-.969266, 1.8760108, .041556],
                          [.0556434, -.2040259, 1.0572252]])
    return (xyz_to_rgb @ adapt @ transform).astype('f4'), response

def read_sensor(path, job):
    from .io import tiff_field, tiff_file

    path = Path(path)
    if path.suffix.lower() != '.dng':
        raise UnsupportedSensor('Pre-demosaic masters currently require supported 16-bit Bayer DNG inputs.')
    location, tags = directory_tags(path)
    width, height = tags.get(256, (0,))[0], tags.get(257, (0,))[0]
    check_size(width, height)
    if (tags.get(258) != (16,) or tags.get(277, (1,)) != (1,) or tags.get(284, (1,)) != (1,) or
            tags.get(33421) != (2, 2) or tags.get(50711, (1,)) != (1,) or tags.get(50710, (0, 1, 2)) != (0, 1, 2)):
        raise UnsupportedSensor('Pre-demosaic calibration supports regular 2×2 RGB Bayer DNG with one 16-bit sensor sample.')
    if any(tag in tags for tag in (50712, 50715, 50716, 51008, 51009, 51022)):
        raise UnsupportedSensor('This DNG needs a linearization table, varying black level, or camera opcodes.')
    cfa = tags.get(33422)
    if not cfa or sorted(cfa) != [0, 1, 1, 2]:
        raise UnsupportedSensor('DNG does not declare a supported RGB Bayer pattern.')
    active = tuple(tags.get(50829, (0, 0, height, width)))
    if len(active) != 4 or not 0 <= active[0] < active[2] <= height or not 0 <= active[1] < active[3] <= width:
        raise UnsupportedSensor('DNG active crop is outside the sensor.')
    top, left, bottom, right = active
    shape = bottom-top, right-left
    if min(shape) < 8:
        raise UnsupportedSensor('The active Bayer area is too small.')
    repeat = tags.get(50713, (1, 1))
    black, white = tags.get(50714, (0,)), tags.get(50717, (65535,))
    if repeat not in ((1, 1), (2, 2)) or len(black) != repeat[0]*repeat[1] or len(white) != 1 or white[0] <= max(black):
        raise UnsupportedSensor('DNG white or black-level layout is unsupported.')
    matrix, response = camera_matrix(tags)
    levels = np.empty(shape, 'f4')
    with tiff_file(path, b'r') as (lib, handle):
        set_directory = bind(lib, 'TIFFSetSubDirectory', C.c_int, C.c_void_p, C.c_uint64)
        if not set_directory(handle, location):
            raise UnsupportedSensor('libtiff could not open the selected DNG sensor directory.')
        if lib.TIFFIsTiled(handle):
            tw, th = [tiff_field(lib, handle, tag, C.c_uint32) for tag in (322, 323)]
            check_size(tw, th)
            byte_count = 2 * tw * th
            if byte_count != lib.TIFFTileSize64(handle) or byte_count > 64*1024**2:
                raise UnsupportedSensor('Bayer DNG tile layout is outside the supported allocation.')
            tile = np.empty((th, tw), dtype='u2')
            for y in range(top//th*th, bottom, th):
                job.check()
                for x in range(left//tw*tw, right, tw):
                    if lib.TIFFReadTile(handle, tile.ctypes.data, x, y, 0, 0) != byte_count:
                        raise UnsupportedSensor('libtiff could not decode a Bayer sensor tile in this DNG.')
                    ya, yb, xa, xb = max(top, y), min(bottom, y+th), max(left, x), min(right, x+tw)
                    levels[ya-top:yb-top, xa-left:xb-left] = tile[ya-y:yb-y, xa-x:xb-x]
        else:
            if lib.TIFFScanlineSize64(handle) != 2*width:
                raise UnsupportedSensor('Unsupported DNG sensor strip layout.')
            row = np.empty(width, 'u2')
            for y in range(bottom):
                if y % 64 == 0:
                    job.check()
                if lib.TIFFReadScanline(handle, row.ctypes.data, y, 0) != 1:
                    raise UnsupportedSensor('libtiff could not decode a Bayer sensor strip in this DNG.')
                if y >= top:
                    levels[y-top] = row[left:right]
    for y, x in np.ndindex((2, 2)):
        baseline = black[(y % repeat[0]) * repeat[1] + x % repeat[1]]
        levels[y::2, x::2] -= baseline
        levels[y::2, x::2] /= (white[0] - baseline)
    metadata = scan(path)
    metadata.update({'raw_sensor': True, 'raw_bayer': list(cfa), 'white_level': white[0],
                     'camera_response': 'DNG ' + response + ' with Bradford adaptation', 'active_area': list(active)})
    return Sensor(levels, np.ones(shape, bool), np.asarray(cfa).reshape(2, 2), matrix, tags.get(274, (1,))[0], tuple(white), active, metadata)


def same_site_repair(data, defects):
    if not defects.any():
        return data
    output = data.copy()
    height, width = data.shape
    for y, x in zip(*np.where(defects)):
        samples = [data[yy, xx] for yy, xx in ((y-2, x), (y+2, x), (y, x-2), (y, x+2))
                   if 0 <= yy < height and 0 <= xx < width and not defects[yy, xx]]
        if samples:
            output[y, x] = np.median(samples)
    return output


def master(lights, records, role, exposure=False, flat=False):
    from .calibration import compatible

    matches = [(sensor, frame) for sensor, frame in records if frame.role == role]
    if not matches:
        return None, ()
    accepted = [(sensor, frame) for sensor, frame in matches if sensor.signature() == lights.signature() and
                compatible(lights.metadata, sensor.metadata | frame.metadata, exposure=exposure, flat=flat)]
    if not accepted:
        raise ProcessingError(f'{role.value} master does not match the light sensor, CFA or capture settings.')
    values = [sensor.levels for sensor, _ in accepted]
    combined = values[0].copy() if len(values) == 1 else np.median(np.stack(values), axis=0).astype('f4')
    return combined, tuple(frame for _, frame in accepted)


def calibrate_sensor(light, frame, records):
    compatible_group = [(sensor, record) for sensor, record in records if not record.group or record.group == frame.group]
    if not compatible_group:
        return light
    light = replace(light, metadata=light.metadata | frame.metadata)
    bias, bias_records = master(light, compatible_group, Role.BIAS)
    dark, dark_records = master(light, compatible_group, Role.DARK, exposure=True)
    flat, flat_records = master(light, compatible_group, Role.FLAT, flat=True)
    calibrated, valid = light.levels.copy(), light.valid.copy()
    provenance = []
    if dark is not None:
        paths = {record.metadata.get('dark_contains_bias', True) for record in dark_records}
        if len(paths) != 1:
            raise ProcessingError('Sensor darks mix bias-containing and bias-subtracted paths.')
        if not next(iter(paths)):
            if bias is None:
                raise ProcessingError('A bias-subtracted sensor dark requires a matching light bias.')
            calibrated -= bias
            provenance.extend(bias_records)
        calibrated -= dark
        provenance.extend(dark_records)
        current = dark - bias if bias is not None and next(iter(paths)) else dark
        median = np.median(current[::4, ::4])
        mad = np.median(np.abs(current[::4, ::4]-median))
        defects = current > median + max(.045, mad*17)
        if defects.sum() < calibrated.size*.008:
            calibrated = same_site_repair(calibrated, defects)
    elif bias is not None:
        calibrated -= bias
        provenance.extend(bias_records)
    if flat is not None:
        paths = {record.metadata.get('flat_calibrated', False) for record in flat_records}
        if len(paths) != 1:
            raise ProcessingError('Sensor flats mix calibrated and uncalibrated paths.')
        if not next(iter(paths)):
            exposures = {record.metadata.get('exposure', sensor.metadata.get('exposure'))
                         for sensor, record in compatible_group if record in flat_records}
            has_dark_flat = any(record.role == Role.DARK_FLAT for _, record in compatible_group)
            correction, flat_inputs = bias, bias_records
            if has_dark_flat:
                if len(exposures) != 1:
                    raise ProcessingError('Group sensor flats and dark flats by the matching flat exposure.')
                reference = replace(light, metadata=light.metadata | {'exposure': next(iter(exposures))})
                correction, flat_inputs = master(reference, compatible_group, Role.DARK_FLAT, exposure=True)
            if correction is None:
                raise ProcessingError('Supply a matching bias or dark flat before normalizing the raw flat.')
            flat -= correction
            provenance.extend(flat_inputs)
        for y, x in np.ndindex((2, 2)):
            plane = flat[y::2, x::2]
            normalization = np.median(plane)
            if normalization <= 0 or not np.isfinite(normalization):
                raise ProcessingError('Calibrated DNG flat has an invalid CFA channel normalization.')
            ratio = plane / normalization
            valid[y::2, x::2] &= ratio > .02
            calibrated[y::2, x::2] = np.divide(calibrated[y::2, x::2], ratio, out=np.zeros_like(plane), where=ratio > .02)
        provenance.extend(flat_records)
    return replace(light, levels=calibrated, valid=valid,
                   metadata=light.metadata | {'calibration_sources': list(dict.fromkeys(record.id for record in provenance))})


def develop_sensor(sensor, job):
    from .io import orient

    height, width = sensor.shape
    output = np.empty((height, width, 3), 'f4')
    valid_out = np.ones(sensor.shape, bool)
    rgb_tile = 160
    yy, xx = np.ogrid[-1:height+1, -1:width+1]
    # Reflecting gives each edge a real same-color Bayer neighbor.
    yy, xx = np.where(yy < 0, 1, np.where(yy >= height, height-2, yy)), np.where(xx < 0, 1, np.where(xx >= width, width-2, xx))
    for top in range(0, height, rgb_tile):
        job.check()
        bottom = min(height, top+rgb_tile)
        tile_y = yy[top:bottom+2]
        plane = sensor.levels[tile_y, xx]
        covered = sensor.valid[tile_y, xx]
        cfa = sensor.pattern[tile_y % 2, xx % 2]
        tile = np.zeros((bottom-top, width, 3), 'f4')
        for color in range(3):
            weight = np.zeros(tile.shape[:2], 'f4')
            for dy, dx, strength in ((0, 0, 1.), (0, 1, 2.), (0, 2, 1.), (1, 0, 2.), (1, 1, 4.),
                                     (1, 2, 2.), (2, 0, 1.), (2, 1, 2.), (2, 2, 1.)):
                region = np.s_[dy:dy+bottom-top, dx:dx+width]
                good = (cfa[region] == color) & covered[region]
                tile[..., color] += np.where(good, plane[region], 0) * strength
                weight += good * strength
            valid_out[top:bottom] &= weight > 0
            tile[..., color] /= np.maximum(weight, 1.)
            measured = (cfa[1:-1, 1:-1] == color) & covered[1:-1, 1:-1]
            tile[..., color] = np.where(measured, plane[1:-1, 1:-1], tile[..., color])
        output[top:bottom] = tile @ sensor.matrix.T
    return Image(orient(output, sensor.orientation), orient(valid_out, sensor.orientation),
                 Coordinates(Space.DECODED, history=('DNG active area', 'sensor calibration', 'float Bayer demosaic')),
                 metadata=sensor.metadata, white_balance='DNG as shot')
