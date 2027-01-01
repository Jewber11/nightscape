"""CFITSIO-backed floating FITS with a conservative WCS header allowlist."""
from contextlib import contextmanager
import ctypes as C
from functools import lru_cache
import os
import re

import numpy as np

from .color import bind
from .core import Image, ProcessingError, check_size
from .io import native

WCS_KEY = re.compile(r'^(?:WCSAXES|(?:CTYPE|CRVAL|CRPIX|CUNIT|CDELT|CROTA)[12]|(?:CD|PC)[12]_[12]|'
                     r'(?:A|B|AP|BP)_(?:ORDER|[0-9]+_[0-9]+)|(?:PV|PS)[12]_[0-9]+|'
                     r'RADESYS|EQUINOX|LONPOLE|LATPOLE)$')
FLOAT = 42


@lru_cache
def api():
    lib = native('cfitsio', 'libcfitsio.so.10')
    p, i, ll, s = C.c_void_p, C.c_int, C.c_longlong, C.c_char_p
    status = C.POINTER(i)
    bind(lib, 'ffdkopn', i, C.POINTER(p), s, i, status)
    bind(lib, 'ffdkinit', i, C.POINTER(p), s, status)
    bind(lib, 'ffclos', i, p, status)
    bind(lib, 'ffgerr', None, i, p)
    bind(lib, 'ffgidm', i, p, status, status)
    bind(lib, 'ffgiszll', i, p, i, C.POINTER(ll), status)
    bind(lib, 'ffghsp', i, p, status, status, status)
    bind(lib, 'ffgrec', i, p, i, p, status)
    bind(lib, 'ffgpv', i, p, i, ll, ll, p, p, status, status)
    bind(lib, 'ffcrimll', i, p, i, i, C.POINTER(ll), status)
    bind(lib, 'ffppr', i, p, i, ll, ll, p, status)
    bind(lib, 'ffprec', i, p, s, status)
    return lib


def check(lib, status):
    if status.value:
        buffer = C.create_string_buffer(81)
        lib.ffgerr(status.value, buffer)
        raise ProcessingError('CFITSIO: ' + buffer.value.decode(errors='replace'))


@contextmanager
def handle(path, write=False):
    lib, pointer, status = api(), C.c_void_p(), C.c_int()
    if write:
        path.unlink(missing_ok=True)
        lib.ffdkinit(C.byref(pointer), os.fsencode(path), C.byref(status))
    else:
        lib.ffdkopn(C.byref(pointer), os.fsencode(path), 0, C.byref(status))
    check(lib, status)
    try:
        yield lib, pointer, status
    finally:
        closing = C.c_int()
        lib.ffclos(pointer, C.byref(closing))
        if not status.value:
            check(lib, closing)


def dimensions(lib, pointer, status):
    count, lengths = C.c_int(), (C.c_longlong * 3)()
    lib.ffgidm(pointer, C.byref(count), C.byref(status))
    lib.ffgiszll(pointer, 3, lengths, C.byref(status))
    check(lib, status)
    if count.value not in (2, 3) or (count.value == 3 and lengths[2] not in (1, 3)):
        raise ProcessingError('FITS must contain a two-dimensional image or a one/three-channel cube in the primary HDU.')
    width, height = lengths[:2]
    check_size(width, height)
    return height, width, 1 if count.value == 2 else lengths[2]


def fits_shape(path):
    with handle(path) as (lib, pointer, status):
        return dimensions(lib, pointer, status)[:2]


def read_fits(path, job):
    with handle(path) as (lib, pointer, status):
        height, width, channels = dimensions(lib, pointer, status)
        pixels = np.empty((channels, height, width), dtype=np.float32)
        null, any_null = C.c_float(float('nan')), C.c_int()
        for offset in range(0, pixels.size, 1_000_000):
            job.check()
            lib.ffgpv(pointer, FLOAT, offset + 1, min(1_000_000, pixels.size - offset), C.byref(null),
                      pixels.ctypes.data + offset * 4, C.byref(any_null), C.byref(status))
            check(lib, status)
        count, free = C.c_int(), C.c_int()
        lib.ffghsp(pointer, C.byref(count), C.byref(free), C.byref(status))
        check(lib, status)
        cards = []
        for index in range(1, min(count.value, 50_000) + 1):
            card = C.create_string_buffer(81)
            lib.ffgrec(pointer, index, card, C.byref(status))
            check(lib, status)
            line = card.value.decode('ascii', errors='replace')
            if WCS_KEY.fullmatch(line[:8].strip()) or line[:8].strip() in {'EXPTIME', 'FILTER', 'DATE-OBS', 'INSTRUME'}:
                cards.append(line)
    metadata = {'fits_cards': cards, 'wcs': [card for card in cards if WCS_KEY.fullmatch(card[:8].strip())]}
    keys = {'EXPTIME': 'exposure', 'FILTER': 'filter', 'DATE-OBS': 'capture_time', 'INSTRUME': 'camera_model'}
    for card in cards:
        key = keys.get(card[:8].strip())
        if key:
            raw = card[10:].split(' /', 1)[0].strip().strip("'").strip()
            if key == 'exposure':
                try:
                    metadata[key] = float(raw)
                except ValueError:
                    continue
            else:
                metadata[key] = raw
    rgb = pixels.transpose(1, 2, 0)
    return Image(rgb if channels == 3 else rgb.repeat(3, axis=2), metadata=metadata,
                 color_space='FITS RGB response assumed compatible with project working RGB')


def write_fits(path, image, job, *, include_wcs=True):
    with handle(path, write=True) as (lib, pointer, status):
        lengths = (C.c_longlong * 3)(image.width, image.height, 3)
        lib.ffcrimll(pointer, -32, 3, lengths, C.byref(status))
        for card in image.metadata.get('wcs', []) if include_wcs else ():
            if WCS_KEY.fullmatch(card[:8].strip()):
                lib.ffprec(pointer, card.encode('ascii', errors='replace')[:80], C.byref(status))
        for channel in range(3):
            for y in range(0, image.height, 64):
                job.check()
                valid = image.valid[y:y+64]
                values = np.ascontiguousarray(np.where(valid, image.rgb[y:y+64, :, channel], np.nan))
                first = (channel * image.height + y) * image.width + 1
                lib.ffppr(pointer, FLOAT, first, values.size, values.ctypes.data, C.byref(status))
                check(lib, status)
