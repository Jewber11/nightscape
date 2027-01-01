"""Image contracts shared by the native desktop and command line."""
from dataclasses import dataclass, field
from enum import StrEnum
import os
from pathlib import Path
from threading import Event
from typing import Callable

import numpy as np


class ProcessingError(RuntimeError):
    """An actionable processing failure suitable for either frontend."""


class Cancelled(ProcessingError):
    pass


class Space(StrEnum):
    SENSOR = 'sensor'
    DECODED = 'decoded'
    FRAME_SKY = 'frame-sky'
    FRAME_GROUND = 'frame-ground'
    SKY = 'sky-reference'
    GROUND = 'ground-reference'
    COMPOSITE = 'composition'
    PANORAMA = 'panorama'


@dataclass(frozen=True)
class Coordinates:
    space: Space = Space.DECODED
    anchor: str = ''
    history: tuple[str, ...] = ()


@dataclass
class Image:
    rgb: np.ndarray
    valid: np.ndarray | None = None
    coordinates: Coordinates = field(default_factory=Coordinates)
    sources: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)
    domain: str = 'linear'
    variance: np.ndarray | None = None
    color_space: str = 'sRGB primaries, D65'
    white_balance: str = 'as developed'

    def __post_init__(self):
        self.rgb = np.ascontiguousarray(self.rgb, dtype=np.float32)
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ProcessingError('Expected a three-channel RGB image.')
        check_size(self.width, self.height)
        finite = np.isfinite(self.rgb).all(axis=2)
        if self.valid is None:
            self.valid = finite
        else:
            if np.shape(self.valid) != self.shape:
                raise ProcessingError('Coverage dimensions do not match the image.')
            self.valid = np.asarray(self.valid, dtype=bool)
            if not finite.all():
                self.valid = self.valid & finite

    @property
    def shape(self):
        return self.rgb.shape[:2]

    @property
    def height(self):
        return self.rgb.shape[0]

    @property
    def width(self):
        return self.rgb.shape[1]


@dataclass
class Job:
    cancel: Event = field(default_factory=Event)
    progress: Callable[[str, float], None] = lambda message, fraction: None

    def check(self):
        if self.cancel.is_set():
            raise Cancelled('Processing canceled.')

    def report(self, message, fraction):
        self.check()
        self.progress(message, fraction)


def check_size(width, height):
    if not 0 < width <= 160_000 or not 0 < height <= 160_000 or width * height > 160_000_000:
        raise ProcessingError(f'Image dimensions {width} × {height} exceed the decoded image limit.')


def publish_file(temporary, destination, *, overwrite=True):
    """Publish a complete sibling file and sync its directory."""
    if overwrite:
        os.replace(temporary, destination)
    else:
        os.link(temporary, destination)
    directory = os.open(Path(destination).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def luminance(rgb):
    return rgb[..., 0] * .2126 + rgb[..., 1] * .7152 + rgb[..., 2] * .0722


def srgb_encode(values):
    return np.where(values <= .0031308, 12.92 * values,
                    1.055 * np.maximum(values, 0) ** (1 / 2.4) - .055)


def srgb_decode(values):
    return np.where(values <= .04045, values / 12.92,
                    (np.maximum(values + .055, 0) / 1.055) ** 2.4)
