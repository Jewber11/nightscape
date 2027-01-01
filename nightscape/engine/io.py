"""Photographic input, explicit transfer functions, and transactional exports."""
from contextlib import ExitStack, contextmanager
import ctypes as C
from ctypes.util import find_library
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image as Pillow, ImageOps, ExifTags, TiffImagePlugin

from .color import INTENTS, apply_transform, bind, convert, is_linear_profile, profile_bytes, profile_description, rgb_transform
from .core import Image, Job, ProcessingError, check_size, publish_file, srgb_decode, srgb_encode

RAW = {'.cr2', '.cr3', '.nef', '.arw', '.raf', '.dng', '.orf', '.rw2', '.pef', '.srw', '.nrw', '.raw'}
TIFF = {'.tif', '.tiff'}
FITS = {'.fit', '.fits', '.fts'}
RENDERED = {'.jpg', '.jpeg', '.png'}
SUPPORTED = RAW | TIFF | FITS | RENDERED


@lru_cache
def native(name, fallback):
    try:
        return C.CDLL(find_library(name) or fallback)
    except OSError as exc:
        raise ProcessingError(f'The {name} runtime library is required for this format.') from exc


class RawBitmap(C.Structure):
    _fields_ = [('type', C.c_int), ('height', C.c_ushort), ('width', C.c_ushort),
                ('colors', C.c_ushort), ('bits', C.c_ushort), ('size', C.c_uint), ('data', C.c_ubyte)]


class RawExposure(C.Structure):
    _fields_ = [(name, C.c_float) for name in ('iso', 'exposure', 'aperture', 'focal_length')]


@lru_cache
def raw_api():
    lib = native('raw', 'libraw.so.23')
    p, i = C.c_void_p, C.c_int
    bind(lib, 'libraw_init', p, C.c_uint)
    bind(lib, 'libraw_close', None, p)
    bind(lib, 'libraw_version', C.c_char_p)
    bind(lib, 'libraw_cameraCount', i)
    bind(lib, 'libraw_strerror', C.c_char_p, i)
    bind(lib, 'libraw_open_file', i, p, C.c_char_p)
    for name in ('unpack', 'dcraw_process', 'get_raw_width', 'get_raw_height'):
        bind(lib, f'libraw_{name}', i, p)
    bind(lib, 'libraw_get_cam_mul', C.c_float, p, i)
    bind(lib, 'libraw_get_imgother', C.POINTER(RawExposure), p)
    for name in ('no_auto_bright', 'output_color', 'output_bps', 'highlight'):
        bind(lib, f'libraw_set_{name}', None, p, i)
    for name in ('gamma', 'user_mul'):
        bind(lib, f'libraw_set_{name}', None, p, i, C.c_float)
    bind(lib, 'libraw_set_adjust_maximum_thr', None, p, C.c_float)
    bind(lib, 'libraw_dcraw_make_mem_image', C.POINTER(RawBitmap), p, C.POINTER(i))
    bind(lib, 'libraw_dcraw_clear_mem', None, C.POINTER(RawBitmap))
    return lib


def read_raw(path, job):
    lib = raw_api()
    instance = lib.libraw_init(0)
    if not instance:
        raise ProcessingError('LibRaw could not allocate a decoder.')

    def check(code):
        if code:
            message = lib.libraw_strerror(code).decode(errors='replace')
            raise ProcessingError(f'LibRaw could not develop {path.name}: {message}.')

    try:
        check(lib.libraw_open_file(instance, os.fsencode(path)))
        check_size(lib.libraw_get_raw_width(instance), lib.libraw_get_raw_height(instance))
        lib.libraw_set_no_auto_bright(instance, 1)
        lib.libraw_set_adjust_maximum_thr(instance, 0.)
        lib.libraw_set_output_bps(instance, 16)
        lib.libraw_set_output_color(instance, 1)
        lib.libraw_set_highlight(instance, 1)
        for index in range(2):
            lib.libraw_set_gamma(instance, index, 1.)
        gains = [lib.libraw_get_cam_mul(instance, index) for index in range(4)]
        as_shot = all(np.isfinite(gain) and gain > 0 for gain in gains[:3])
        if as_shot:
            for index, gain in enumerate(gains):
                lib.libraw_set_user_mul(instance, index, gain if gain > 0 else gains[1])
        check(lib.libraw_unpack(instance))
        job.check()
        check(lib.libraw_dcraw_process(instance))
        status = C.c_int()
        pointer = lib.libraw_dcraw_make_mem_image(instance, C.byref(status))
        check(status.value)
        if not pointer:
            raise ProcessingError('LibRaw returned an empty image.')
        try:
            bitmap = pointer.contents
            check_size(bitmap.width, bitmap.height)
            if bitmap.bits != 16 or bitmap.colors not in (1, 3):
                raise ProcessingError('LibRaw returned an unsupported bitmap layout.')
            count = bitmap.width * bitmap.height * bitmap.colors
            if bitmap.size != 2 * count:
                raise ProcessingError('LibRaw returned an inconsistent bitmap size.')
            array_type = C.c_uint16 * count
            pixels = np.ctypeslib.as_array(array_type.from_address(C.addressof(bitmap) + RawBitmap.data.offset))
            rgb = pixels.reshape(bitmap.height, bitmap.width, bitmap.colors).astype(np.float32) / 65535
            if bitmap.colors == 1:
                rgb = rgb.repeat(3, axis=2)
        finally:
            lib.libraw_dcraw_clear_mem(pointer)
        exposure = lib.libraw_get_imgother(instance)
        metadata = {'decoder': lib.libraw_version().decode(), 'raw_developed': True}
        if exposure:
            for key, _ in RawExposure._fields_:
                value = getattr(exposure.contents, key)
                if np.isfinite(value) and value > 0:
                    metadata[key] = value
        return Image(rgb, metadata=metadata, white_balance='as shot' if as_shot else 'LibRaw daylight')
    finally:
        lib.libraw_close(instance)


@lru_cache
def tiff_api():
    lib = native('tiff', 'libtiff.so.6')
    p, u, s, i = C.c_void_p, C.c_uint32, C.c_uint16, C.c_int
    bind(lib, 'TIFFOpen', p, C.c_char_p, C.c_char_p)
    bind(lib, 'TIFFClose', None, p)
    for name in ('TIFFGetField', 'TIFFGetFieldDefaulted', 'TIFFSetField'):
        bind(lib, name, i, p, u)  # remaining arguments are variadic
    bind(lib, 'TIFFScanlineSize64', C.c_uint64, p)
    bind(lib, 'TIFFTileSize64', C.c_uint64, p)
    bind(lib, 'TIFFIsTiled', i, p)
    bind(lib, 'TIFFReadTile', C.c_ssize_t, p, p, u, u, u, s)
    for name in ('TIFFReadScanline', 'TIFFWriteScanline'):
        bind(lib, name, i, p, p, u, s)
    bind(lib, 'TIFFWriteDirectory', i, p)
    return lib


@contextmanager
def tiff_file(path, mode):
    lib = tiff_api()
    image = lib.TIFFOpen(os.fsencode(path), mode)
    if not image:
        raise ProcessingError(f'Could not open TIFF {path.name}.')
    try:
        yield lib, image
    finally:
        lib.TIFFClose(image)


def tiff_field(lib, handle, tag, field=C.c_uint16):
    value = field()
    lib.TIFFGetFieldDefaulted(handle, tag, C.byref(value))
    return value.value


def orient(array, orientation):
    if orientation in (5, 6, 7, 8):
        array = array.swapaxes(0, 1)
    if orientation in (3, 4, 7, 8):
        array = array[::-1]
    if orientation in (2, 3, 6, 7):
        array = array[:, ::-1]
    return array


def read_tiff(path, job, transfer):
    with tiff_file(path, b'r') as (lib, handle):
        width, height = [tiff_field(lib, handle, tag, C.c_uint32) for tag in (256, 257)]
        check_size(width, height)
        bits, channels, photometric, planar, orientation, sample = [
            tiff_field(lib, handle, tag) for tag in (258, 277, 262, 284, 274, 339)]
        dtype = {(8, 1): 'u1', (16, 1): 'u2', (32, 3): 'f4'}.get((bits, sample))
        base = 3 if photometric == 2 else 1
        if dtype is None or photometric not in (0, 1, 2) or channels not in (base, base + 1) or planar not in (1, 2):
            raise ProcessingError('Use an 8/16-bit integer or 32-bit float grayscale/RGB TIFF with optional alpha.')
        count, values = C.c_uint16(), C.POINTER(C.c_uint16)()
        alpha_kind = None
        if lib.TIFFGetField(handle, 338, C.byref(count), C.byref(values)) and count.value:
            alpha_kind = values[0]
        exists = alpha_kind in (1, 2) and channels == base + 1
        size, data = C.c_uint32(), C.c_void_p()
        description = C.c_char_p()
        saved_domain = None
        if lib.TIFFGetField(handle, 270, C.byref(description)):
            content = description.value or b''
            if content.startswith(b'Nightscape/1 ') and len(content) <= 8192:
                try:
                    saved_domain = json.loads(content[len(b'Nightscape/1 '):]).get('domain')
                except (AttributeError, ValueError):
                    pass
        icc = None
        if lib.TIFFGetField(handle, 34675, C.byref(size), C.byref(data)) and 0 < size.value <= 16_000_000:
            icc = C.string_at(data.value, size.value)
        divisor = 1 if sample == 3 else (1 << bits) - 1
        output = np.empty((height, width, channels), dtype=np.float32)
        planes = channels if planar == 2 else 1
        interleaved = channels // planes
        if lib.TIFFIsTiled(handle):
            tw, th = [tiff_field(lib, handle, tag, C.c_uint32) for tag in (322, 323)]
            check_size(tw, th)
            byte_count = tw * th * interleaved * (bits // 8)
            if byte_count != lib.TIFFTileSize64(handle) or byte_count > 256 * 1024**2:
                raise ProcessingError('TIFF tile layout exceeds the supported allocation.')
            tile = np.empty((th, tw, interleaved), dtype=dtype)
            for top in range(0, height, th):
                job.check()
                for left in range(0, width, tw):
                    rows, cols = min(th, height - top), min(tw, width - left)
                    for plane in range(planes):
                        if lib.TIFFReadTile(handle, tile.ctypes.data, left, top, 0, plane) != byte_count:
                            raise ProcessingError('A TIFF tile could not be decoded.')
                        output[top:top+rows, left:left+cols, plane:plane+interleaved] = tile[:rows, :cols]
        else:
            row = np.empty((width, interleaved), dtype=dtype)
            if row.nbytes != lib.TIFFScanlineSize64(handle):
                raise ProcessingError('Unsupported TIFF scanline layout.')
            for plane in range(planes):
                for y in range(height):
                    if y % 128 == 0:
                        job.check()
                    if lib.TIFFReadScanline(handle, row.ctypes.data, y, plane) != 1:
                        raise ProcessingError(f'TIFF scanline {y} could not be decoded.')
                    output[y, :, plane:plane+interleaved] = row
    output /= divisor
    output = orient(output, orientation)
    rgb = output[..., :base]
    alpha = output[..., base] if exists else None
    if alpha_kind == 1 and alpha is not None:
        rgb = np.divide(rgb, alpha[..., None], out=np.zeros_like(rgb), where=alpha[..., None] > 0)
    if photometric == 0:
        rgb = 1 - rgb
    if base == 1:
        rgb = rgb.repeat(3, axis=2)
    if transfer == 'srgb' or (transfer == 'auto' and (icc is None or base == 1) and sample != 3):
        rgb = srgb_decode(rgb)
    elif transfer == 'auto' and icc is not None and base == 3:
        if icc != profile_bytes('linear'):
            rgb = convert(rgb, icc, 'linear')
    metadata = read_exif(path)
    metadata.update({'orientation_original': orientation, 'bits': bits, 'embedded_icc': bool(icc),
                     'input_transfer': transfer if transfer != 'auto' else
                     'ICC' if icc and base == 3 else 'linear' if sample == 3 else 'assumed sRGB'})
    domain = 'linear' if sample == 3 or transfer == 'linear' or (icc and base == 3 and is_linear_profile(icc)) else 'linear-rendered'
    if saved_domain in ('stretched', 'linear-rendered'):
        domain = saved_domain
    metadata['input_domain'] = domain
    return Image(rgb, None if alpha is None else alpha > 0, metadata=metadata, domain=domain)


def read_exif(path, opened=None):
    if opened is None:
        try:
            with Pillow.open(path) as source:
                return read_exif(path, source)
        except (OSError, ValueError, Pillow.DecompressionBombError):
            return {}
    try:
        exif = opened.getexif()
        tags = exif.get_ifd(ExifTags.IFD.Exif) | dict(exif)
    except (OSError, TypeError, ValueError, AttributeError):
        return {}
    names = {271: 'camera_make', 272: 'camera_model', 274: 'orientation', 33434: 'exposure',
             33437: 'aperture', 34855: 'iso', 36867: 'capture_time', 36881: 'timezone',
             37382: 'focus_distance', 37386: 'focal_length', 42036: 'lens'}
    metadata = {}
    for tag, name in names.items():
        value = tags.get(tag)
        if isinstance(value, (str, int)):
            metadata[name] = value
        elif isinstance(value, (float, TiffImagePlugin.IFDRational)):
            if np.isfinite(float(value)):
                metadata[name] = float(value)
    if metadata.get('capture_time'):
        metadata.setdefault('timezone', 'unknown')
    return metadata


def read_rendered(path, transfer):
    with Pillow.open(path) as source:
        check_size(*source.size)
        metadata = read_exif(path, source)
        icc = source.info.get('icc_profile')
        image = ImageOps.exif_transpose(source)
        if image.mode.startswith('I;16'):
            values = np.asarray(image, dtype=np.float32) / 65535
            rgb = values[..., None].repeat(3, axis=2)
            alpha = None
        else:
            if image.mode == 'CMYK':
                raise ProcessingError('Convert CMYK inputs to profiled RGB before importing.')
            rgba = np.asarray(image.convert('RGBA'), dtype=np.float32) / 255
            rgb, alpha = rgba[..., :3], rgba[..., 3] > 0
        if icc and transfer == 'auto' and image.mode in ('RGB', 'RGBA', 'P'):
            rgb = convert(rgb, icc, 'linear')
        elif transfer != 'linear':
            rgb = srgb_decode(rgb)
        if path.suffix.lower() in {'.jpg', '.jpeg'}:
            metadata['warning'] = 'JPEG is already tone-mapped and has reduced processing latitude.'
        return Image(rgb, alpha, metadata=metadata, domain='linear-rendered')


def load_image(path, job=None, transfer='auto'):
    path = Path(path)
    job = job or Job()
    suffix = path.suffix.lower()
    job.check()
    try:
        if suffix in TIFF:
            image = read_tiff(path, job, transfer)
        elif suffix in FITS:
            from .fits import read_fits
            image = read_fits(path, job)
        elif suffix in RAW:
            if suffix == '.dng':
                from .sensor import UnsupportedSensor, develop_sensor, read_sensor
                try:
                    image = develop_sensor(read_sensor(path, job), job)
                except UnsupportedSensor as exc:
                    image = read_raw(path, job)
                    image.metadata['sensor_fallback'] = str(exc)
            else:
                image = read_raw(path, job)
            image.metadata.update(read_exif(path))
        elif suffix in RENDERED:
            image = read_rendered(path, transfer)
        else:
            raise ProcessingError(f'Unsupported image extension {suffix or "(none)"}.')
    except (OSError, ValueError, Pillow.DecompressionBombError) as exc:
        raise ProcessingError(f'Could not read {path.name}: {exc}') from exc
    if suffix in RAW | TIFF | RENDERED:
        from .metadata import scan
        image.metadata.update(scan(path))
    job.check()
    return image


def output_values(image, bits):
    valid = image.valid
    rgb = image.rgb
    if bits == 32:
        return np.where(valid[..., None], rgb, 0)
    clamped = np.clip(np.where(valid[..., None], rgb, 0), 0, 1)
    maximum = (1 << bits) - 1
    return np.rint(srgb_encode(clamped) * maximum).astype(np.uint16 if bits == 16 else np.uint8)


def write_tiff(path, image, bits, job, output_icc=None, intent='relative'):
    height, width = image.shape
    alpha = not image.valid.all()
    channels = 4 if alpha else 3
    mode = b'w8' if width * height * channels * (bits // 8) > 1_500_000_000 else b'w'
    clipped = 0
    with ExitStack() as resources:
        lib, handle = resources.enter_context(tiff_file(path, mode))
        custom = resources.enter_context(rgb_transform('linear', output_icc, intent)) if output_icc is not None else None
        fields = {256: width, 257: height, 258: bits, 259: 8, 262: 2, 274: 1, 277: channels,
                  278: min(64, height), 284: 1, 339: 3 if bits == 32 else 1}
        for tag, value in fields.items():
            if not lib.TIFFSetField(handle, tag, value):
                raise ProcessingError(f'TIFF could not set field {tag}.')
        if alpha and not lib.TIFFSetField(handle, 338, 1, (C.c_uint16 * 1)(2)):
            raise ProcessingError('Could not tag TIFF coverage alpha.')
        description = 'Nightscape/1 ' + json.dumps({'domain': image.domain})
        if not lib.TIFFSetField(handle, 270, C.c_char_p(description.encode())):
            raise ProcessingError('Could not write the TIFF image domain.')
        icc = output_icc if custom is not None else profile_bytes('linear' if bits == 32 else 'srgb')
        if not lib.TIFFSetField(handle, 34675, len(icc), C.c_char_p(icc)):
            raise ProcessingError('Could not embed the TIFF output profile.')
        dtype = np.float32 if bits == 32 else np.uint16
        row = np.empty((width, channels), dtype=dtype)
        for y in range(height):
            if y % 32 == 0:
                job.check()
            valid = image.valid[y]
            values = np.where(valid[:, None], image.rgb[y], 0)
            if custom is not None:
                encoded = np.where(valid[:, None], apply_transform(custom, values), 0.)
                if not np.isfinite(encoded).all():
                    raise ProcessingError('The output ICC transform returned nonfinite color values.')
                clipped += np.count_nonzero((encoded < 0) | (encoded > 1))
                row[:, :3] = np.rint(np.clip(encoded, 0, 1) * 65535)
            elif bits == 32:
                row[:, :3] = values
            else:
                row[:, :3] = np.rint(srgb_encode(np.clip(values, 0, 1)) * 65535)
            if alpha:
                row[:, 3] = valid.astype(dtype) * (1 if bits == 32 else 65535)
            if lib.TIFFWriteScanline(handle, row.ctypes.data, y, 0) != 1:
                raise ProcessingError(f'TIFF export failed at scanline {y}. Check free disk space.')
        if not lib.TIFFWriteDirectory(handle):
            raise ProcessingError('TIFF export could not finish writing the image directory.')
    return int(clipped)


def export_image(image, destination, bits=16, originals=(), job=None, *, output_icc=None, intent='relative',
                 sharpen=0., overwrite=True, private=False):
    destination = Path(destination)
    job = job or Job()
    for original in originals:
        source = Path(original)
        if source.resolve() == destination.resolve() or (destination.exists() and source.exists() and
                                                          destination.samefile(source)):
            raise ProcessingError('Choose an export location separate from all source originals.')
    suffix = destination.suffix.lower()
    if suffix not in TIFF | FITS | RENDERED:
        raise ProcessingError('Use a TIFF, FITS, PNG or JPEG export filename.')
    if suffix in FITS and image.domain != 'linear':
        raise ProcessingError('Linear FITS export requires an unstretched scene-linear product.')
    if suffix in TIFF and bits not in (16, 32):
        raise ProcessingError('TIFF export supports 16-bit sRGB or 32-bit linear RGB.')
    if suffix in TIFF and bits == 32 and image.domain == 'stretched':
        raise ProcessingError('Linear float TIFF requires an unstretched product. Use 16-bit TIFF for the edited appearance.')
    if output_icc is not None and (suffix not in TIFF or bits != 16 or image.metadata.get('scalar')):
        raise ProcessingError('Custom RGB ICC profiles require a 16-bit photographic TIFF export.')
    if intent not in INTENTS or (intent != 'relative' and output_icc is None):
        raise ProcessingError('Choose a supported rendering intent for a custom RGB ICC profile.')
    if not 0 <= sharpen <= 1:
        raise ProcessingError('Output sharpening must be between zero and one.')
    if sharpen and (suffix not in RENDERED and (suffix not in TIFF or bits != 16) or image.metadata.get('scalar')):
        raise ProcessingError('Output sharpening requires a rendered photographic export.')
    if sharpen:
        from .edit import output_sharpen
        image = output_sharpen(image, sharpen, job)
    custom_info = None
    if output_icc is not None:
        custom_info = {'sha256': sha256(output_icc).hexdigest(), 'intent': intent}
        if not private:
            custom_info['description'] = profile_description(output_icc)
    scratch = None
    clipped = 0
    try:
        scratch = tempfile.TemporaryDirectory(prefix='.nightscape-', dir=destination.parent)
        temp = Path(scratch.name) / ('image' + suffix)
        if suffix in TIFF:
            clipped = write_tiff(temp, image, bits, job, output_icc, intent)
            with tiff_file(temp, b'r') as (lib, handle):
                actual = tuple(tiff_field(lib, handle, tag, C.c_uint32) for tag in (257, 256))
                length, profile = C.c_uint32(), C.c_void_p()
                if (tiff_field(lib, handle, 258) != bits or
                        not lib.TIFFGetField(handle, 34675, C.byref(length), C.byref(profile)) or length.value == 0):
                    raise ProcessingError('The TIFF output profile or precision did not survive validation.')
                if output_icc is not None and (length.value != len(output_icc) or C.string_at(profile, length.value) != output_icc):
                    raise ProcessingError('The TIFF does not contain the selected output ICC profile.')
                scanline = lib.TIFFScanlineSize64(handle)
                if not 0 < scanline <= 16*1024**2:
                    raise ProcessingError('The output TIFF scanline size is invalid.')
                row = C.create_string_buffer(scanline)
                strip_height = tiff_field(lib, handle, 278, C.c_uint32)
                if strip_height < 1:
                    raise ProcessingError('The output TIFF strip layout is invalid.')
                tail = ((actual[0]-1)//strip_height)*strip_height
                indexes = range(actual[0]) if tail == 0 else (0, *range(tail, actual[0]))
                for index in indexes:
                    if lib.TIFFReadScanline(handle, row, index, 0) != 1:
                        raise ProcessingError('The new TIFF could not be decoded for validation.')
        elif suffix in FITS:
            from .fits import fits_shape, write_fits
            write_fits(temp, image, job, include_wcs=not private)
            actual = fits_shape(temp)
        else:
            if suffix == '.png' and image.metadata.get('scalar'):
                values = np.where(image.valid, image.rgb[..., 0], 0)
                output = Pillow.fromarray(np.rint(np.clip(values, 0, 1) * 65535).astype('u2'))
                output.save(temp)
            else:
                output = Pillow.fromarray(output_values(image, 8))
                output.save(temp, icc_profile=profile_bytes('srgb'), quality=94)
            with Pillow.open(temp) as check:
                actual = (check.height, check.width)
                check.verify()
        if actual != image.shape:
            raise ProcessingError('Export validation found unexpected image dimensions.')
        with temp.open('rb') as stream:
            os.fsync(stream.fileno())
        job.check()
        publish_file(temp, destination, overwrite=overwrite)
    except OSError as exc:
        if not overwrite and isinstance(exc, FileExistsError):
            raise
        raise ProcessingError(f'Could not write {destination.name}: {exc}') from exc
    finally:
        if scratch is not None:
            scratch.cleanup()
    if output_icc is None and (suffix in RENDERED or suffix in TIFF and bits == 16):
        for top in range(0, image.height, 64):
            pixels, coverage = image.rgb[top:top+64], image.valid[top:top+64]
            clipped += np.count_nonzero(((pixels < 0) | (pixels > 1)) & coverage[..., None])
    receipt = {'width': image.width, 'height': image.height,
               'uncovered_pixels': int(image.valid.size - image.valid.sum()),
               'clipped_components': int(clipped)}
    if private:
        receipt['private'] = True
    else:
        receipt.update(path=str(destination), sources=list(image.sources))
    if custom_info is not None:
        receipt['output_icc'] = custom_info
    if sharpen:
        receipt['output_sharpening'] = sharpen
    if not private:
        for field in ('star_reduction', 'ha_measurement', 'red_nebula'):
            if field in image.metadata:
                receipt[field] = image.metadata[field]
    return receipt


def peek_shape(path):
    """Read header dimensions before allocating a decoded processing buffer."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in TIFF:
        with tiff_file(path, b'r') as (library, handle):
            width, height = (tiff_field(library, handle, tag, C.c_uint32) for tag in (256, 257))
    elif suffix in FITS:
        from .fits import fits_shape
        return fits_shape(path)
    elif suffix in RAW:
        library = raw_api()
        instance = library.libraw_init(0)
        if not instance:
            raise ProcessingError('LibRaw could not allocate a header reader.')
        try:
            result = library.libraw_open_file(instance, os.fsencode(path))
            if result:
                message = library.libraw_strerror(result).decode(errors='replace')
                raise ProcessingError(f'LibRaw could not identify {path.name}: {message}.')
            height, width = library.libraw_get_raw_height(instance), library.libraw_get_raw_width(instance)
        finally:
            library.libraw_close(instance)
    elif suffix in RENDERED:
        with Pillow.open(path) as source:
            width, height = source.size
    else:
        raise ProcessingError(f'Unsupported image format: {path.name}.')
    check_size(width, height)
    return height, width
