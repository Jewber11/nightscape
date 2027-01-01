"""Optional GExiv2 metadata access using its public GLib ABI."""
import ctypes as C
from ctypes.util import find_library
from fractions import Fraction
from functools import lru_cache
import math
import os
import re

from .color import bind


@lru_cache
def api():
    name = find_library('gexiv2')
    if not name:
        return None
    try:
        exiv = C.CDLL(name)
        glib = C.CDLL(find_library('glib-2.0') or 'libglib-2.0.so.0')
        gobject = C.CDLL(find_library('gobject-2.0') or 'libgobject-2.0.so.0')
        p, s, i = C.c_void_p, C.c_char_p, C.c_int
        bind(exiv, 'gexiv2_metadata_new', p)
        bind(exiv, 'gexiv2_metadata_open_path', i, p, s, p)
        bind(exiv, 'gexiv2_metadata_try_get_tag_string', p, p, s, p)
        bind(exiv, 'gexiv2_metadata_has_tag', i, p, s)
        for tag in ('latitude', 'longitude'):
            bind(exiv, f'gexiv2_metadata_try_get_gps_{tag}', i, p, C.POINTER(C.c_double), p)
        bind(glib, 'g_free', None, p)
        bind(gobject, 'g_object_unref', None, p)
    except (OSError, AttributeError):
        return None
    return exiv, glib, gobject


TAGS = {
    'camera_make': ('Exif.Image.Make',),
    'camera_model': ('Exif.Image.Model', 'Exif.Image.UniqueCameraModel'),
    'lens': ('Exif.Photo.LensModel', 'Exif.CanonCs.LensType'),
    'exposure': ('Exif.Photo.ExposureTime', 'Exif.Image.ExposureTime'),
    'aperture': ('Exif.Photo.FNumber', 'Exif.Image.FNumber'),
    'iso': ('Exif.Photo.PhotographicSensitivity', 'Exif.Photo.ISOSpeedRatings', 'Exif.Image.ISOSpeedRatings'),
    'focal_length': ('Exif.Photo.FocalLength',),
    'focus_distance': ('Exif.Photo.SubjectDistance',),
    'orientation': ('Exif.Image.Orientation',),
    'capture_time': ('Exif.Photo.DateTimeOriginal', 'Exif.Image.DateTimeOriginal'),
    'timezone': ('Exif.Photo.OffsetTimeOriginal',),
    'filter': ('Xmp.exifEX.Filter',),
}
NUMERIC = {'exposure', 'aperture', 'iso', 'focal_length', 'focus_distance', 'orientation'}


def scan(path, *, gps=True):
    libraries = api()
    if libraries is None:
        return {}
    exiv, glib, gobject = libraries
    handle = exiv.gexiv2_metadata_new()
    if not handle:
        return {}
    data = {}
    try:
        if not exiv.gexiv2_metadata_open_path(handle, os.fsencode(path), None):
            return {}
        for key, candidates in TAGS.items():
            for name in candidates:
                tag = name.encode()
                if not exiv.gexiv2_metadata_has_tag(handle, tag):
                    continue
                text = exiv.gexiv2_metadata_try_get_tag_string(handle, tag, None)
                if not text:
                    continue
                try:
                    value = C.string_at(text).decode('utf-8', errors='replace').strip()
                finally:
                    glib.g_free(text)
                if value and key in NUMERIC:
                    try:
                        value = float(Fraction(value.split()[0]))
                    except (ValueError, ZeroDivisionError, IndexError):
                        continue
                    if value <= 0 or not math.isfinite(value):
                        continue
                    if key == 'orientation':
                        value = int(value)
                if value:
                    data[key] = value
                    break
        if gps:
            latitude, longitude = C.c_double(), C.c_double()
            if (exiv.gexiv2_metadata_try_get_gps_latitude(handle, C.byref(latitude), None) and
                    exiv.gexiv2_metadata_try_get_gps_longitude(handle, C.byref(longitude), None) and
                    -90 <= latitude.value <= 90 and -180 <= longitude.value <= 180):
                data['gps'] = {'latitude': latitude.value, 'longitude': longitude.value}
    finally:
        gobject.g_object_unref(handle)
    if 'capture_time' in data:
        time = data['capture_time']
        match = re.fullmatch(r'(\d{4}):(\d{2}):(\d{2}) (\d{2}:\d{2}:\d{2})', time)
        if match:
            y, month, day, clock = match.groups()
            offset = data.get('timezone', '')
            data['capture_time'] = f'{y}-{month}-{day}T{clock}' + (offset if re.fullmatch(r'[+-]\d\d:\d\d', offset) else '')
        data.setdefault('timezone', 'unknown')
    return data
