"""Float RGB color transforms through the published LittleCMS C API."""
from contextlib import ExitStack, contextmanager
import ctypes as C
from ctypes.util import find_library
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .core import ProcessingError


INTENTS = {'perceptual': 0, 'relative': 1, 'saturation': 2, 'absolute': 3}
RGB16 = (4 << 16) | (3 << 3) | 2
RGB_FLOAT = (1 << 22) | (4 << 16) | (3 << 3) | 4
FLOAT_FLAGS = 0x0140  # No optimization, no single-pixel cache.
SOFT_PROOF = 0x4000
GAMUT_CHECK = 0x1000
RGB_SIGNATURE = int.from_bytes(b'RGB ', 'big')
GAMUT_ALARM = (0xE673, 0x196B, 0xEC55)


@dataclass(frozen=True)
class PrintProof:
    profile: bytes
    intent: str = 'relative'
    paper: bool = False
    gamut: bool = False


class xyY(C.Structure):
    _fields_ = [('x', C.c_double), ('y', C.c_double), ('Y', C.c_double)]


class Primaries(C.Structure):
    _fields_ = [(name, xyY) for name in ('red', 'green', 'blue')]


def bind(library, name, result, *arguments):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = arguments
    return function


@lru_cache
def lcms():
    try:
        lib = C.CDLL(find_library('lcms2') or 'liblcms2.so.2')
    except OSError as exc:
        raise ProcessingError('LittleCMS runtime is required for ICC conversion.') from exc
    p, u = C.c_void_p, C.c_uint32
    bind(lib, 'cmsCreate_sRGBProfile', p)
    bind(lib, 'cmsBuildGamma', p, p, C.c_double)
    bind(lib, 'cmsFreeToneCurve', None, p)
    bind(lib, 'cmsCreateRGBProfile', p, C.POINTER(xyY), C.POINTER(Primaries), C.POINTER(p))
    bind(lib, 'cmsOpenProfileFromMem', p, p, u)
    bind(lib, 'cmsCloseProfile', C.c_int, p)
    bind(lib, 'cmsSaveProfileToMem', C.c_int, p, p, C.POINTER(u))
    bind(lib, 'cmsCreateTransform', p, p, u, p, u, u, u)
    bind(lib, 'cmsCreateProofingTransformTHR', p, p, p, u, p, u, p, u, u, u)
    bind(lib, 'cmsCreateContext', p, p, p)
    bind(lib, 'cmsDeleteContext', None, p)
    bind(lib, 'cmsSetAlarmCodesTHR', None, p, C.POINTER(C.c_uint16))
    bind(lib, 'cmsDoTransform', None, p, p, p, u)
    bind(lib, 'cmsDeleteTransform', None, p)
    bind(lib, 'cmsReadTag', p, p, u)
    bind(lib, 'cmsIsToneCurveLinear', C.c_int, p)
    bind(lib, 'cmsGetColorSpace', u, p)
    bind(lib, 'cmsGetProfileInfoASCII', u, p, u, C.c_char_p, C.c_char_p, p, u)
    return lib


@contextmanager
def profile(spec):
    lib = lcms()
    if spec == 'srgb':
        handle = lib.cmsCreate_sRGBProfile()
    elif spec == 'linear':
        curve = lib.cmsBuildGamma(None, 1.)
        if not curve:
            raise ProcessingError('LittleCMS could not allocate a linear tone curve.')
        white = xyY(.3127, .3290, 1.)
        primaries = Primaries(xyY(.640, .330, 1.), xyY(.300, .600, 1.), xyY(.150, .060, 1.))
        try:
            handle = lib.cmsCreateRGBProfile(C.byref(white), C.byref(primaries),
                                             (C.c_void_p * 3)(curve, curve, curve))
        finally:
            lib.cmsFreeToneCurve(curve)
    else:
        buffer = C.create_string_buffer(spec)
        handle = lib.cmsOpenProfileFromMem(buffer, len(spec))
    if not handle:
        raise ProcessingError('Could not open the ICC profile.')
    try:
        yield handle
    finally:
        lib.cmsCloseProfile(handle)


@lru_cache(maxsize=2)
def profile_bytes(spec):
    lib = lcms()
    with profile(spec) as handle:
        size = C.c_uint32()
        if not lib.cmsSaveProfileToMem(handle, None, C.byref(size)):
            raise ProcessingError('Could not size the ICC profile.')
        buffer = C.create_string_buffer(size.value)
        if not lib.cmsSaveProfileToMem(handle, buffer, C.byref(size)):
            raise ProcessingError('Could not serialize the ICC profile.')
        return buffer.raw[:size.value]


def read_profile(path):
    with Path(path).open('rb') as stream:
        data = stream.read(16_000_001)
    if len(data) > 16_000_000:
        raise ProcessingError('The ICC profile exceeds the 16 MB limit.')
    return data


def profile_description(data):
    lib = lcms()
    with profile(data) as opened:
        size = lib.cmsGetProfileInfoASCII(opened, 0, b'en', b'US', None, 0)
        if not 0 < size <= 4096:
            return 'Custom ICC'
        label = C.create_string_buffer(size)
        lib.cmsGetProfileInfoASCII(opened, 0, b'en', b'US', label, size)
        return label.value.decode('ascii', errors='replace').strip() or 'Custom ICC'


def apply_transform(transform, rgb, dtype='f4'):
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    if rgb.shape[-1] != 3:
        raise ProcessingError('ICC conversion requires three RGB channels.')
    output = np.empty(rgb.shape, dtype=dtype)
    lcms().cmsDoTransform(transform, rgb.ctypes.data, output.ctypes.data, rgb.size // 3)
    return output


@contextmanager
def rgb_transform(source, destination, intent='relative'):
    lib = lcms()
    if intent not in INTENTS:
        raise ProcessingError('Choose a supported ICC rendering intent.')
    with profile(source) as input_profile, profile(destination) as output_profile:
        if lib.cmsGetColorSpace(output_profile) != RGB_SIGNATURE or lib.cmsGetColorSpace(input_profile) != RGB_SIGNATURE:
            raise ProcessingError('ICC conversion requires RGB input and output profiles.')
        transform = lib.cmsCreateTransform(input_profile, RGB_FLOAT, output_profile, RGB_FLOAT, INTENTS[intent], FLOAT_FLAGS)
        if not transform:
            raise ProcessingError('ICC conversion requires compatible RGB input and output profiles.')
        try:
            yield transform
        finally:
            lib.cmsDeleteTransform(transform)


def convert(rgb, source, destination):
    with rgb_transform(source, destination) as transform:
        return apply_transform(transform, rgb)


def proof_preview(rgb, settings, monitor=None):
    """Simulate the ICC proof and derive a separate gamut mask."""
    lib = lcms()
    if settings.intent not in INTENTS:
        raise ProcessingError('Choose a supported print rendering intent.')
    intent = INTENTS[settings.intent]
    viewing = INTENTS['absolute' if settings.paper else 'relative']
    with ExitStack() as resources:
        source = resources.enter_context(profile('linear'))
        display = resources.enter_context(profile(monitor or 'srgb'))
        printer = resources.enter_context(profile(settings.profile))
        context = lib.cmsCreateContext(None, None)
        if not context:
            raise ProcessingError('LittleCMS could not allocate a print proof context.')
        resources.callback(lib.cmsDeleteContext, context)
        if lib.cmsGetColorSpace(display) != RGB_SIGNATURE:
            raise ProcessingError('Select an RGB monitor profile for soft proofing.')
        transform = lib.cmsCreateProofingTransformTHR(
            context, source, RGB_FLOAT, display, RGB_FLOAT, printer, intent, viewing, SOFT_PROOF | FLOAT_FLAGS)
        if not transform:
            raise ProcessingError('The profile cannot simulate print color. Choose an ICC output profile with a proofing transform.')
        resources.callback(lib.cmsDeleteTransform, transform)
        encoded = apply_transform(transform, rgb)
        if not settings.gamut:
            return encoded, None

        # Scope the alarm to this proof. The independent 16-bit transform
        # keeps false-color warnings out of the simulated color values.
        lib.cmsSetAlarmCodesTHR(context, (C.c_uint16 * 16)(*GAMUT_ALARM))
        alarm = lib.cmsCreateProofingTransformTHR(
            context, source, RGB_FLOAT, display, RGB16, printer, INTENTS['relative'],
            INTENTS['relative'], SOFT_PROOF | GAMUT_CHECK | FLOAT_FLAGS)
        if not alarm:
            raise ProcessingError('This output profile cannot compute a print gamut warning.')
        resources.callback(lib.cmsDeleteTransform, alarm)
        rgb = np.ascontiguousarray(rgb, dtype='f4')
        mask = np.empty(rgb.shape[:-1], bool)
        samples = rgb.reshape(-1, 3)
        flagged = mask.reshape(-1)
        for start in range(0, len(samples), 131072):
            region = slice(start, start+131072)
            flagged[region] = np.all(apply_transform(alarm, samples[region], dtype='u2') == GAMUT_ALARM, axis=-1)
        return encoded, mask



def is_linear_profile(data):
    lib = lcms()
    with profile(data) as opened:
        curves = [lib.cmsReadTag(opened, int.from_bytes(tag, 'big')) for tag in (b'rTRC', b'gTRC', b'bTRC')]
        return all(curve and lib.cmsIsToneCurveLinear(curve) for curve in curves)
