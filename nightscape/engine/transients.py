"""Inspect positive residuals in a registered sky source."""
from dataclasses import dataclass

import numpy as np

from .core import luminance
from .geometry import Mapping
from .numerics import grid, sample


@dataclass(frozen=True)
class TrailReview:
    mapping: Mapping
    gain: float
    noise: float


def review_positive_residuals(source, sky_selection, stack, review, job):
    """Highlight bright differences against the registered multi-frame result."""
    output = np.zeros(source.shape, 'f4')
    minimum = max(.0075, 6.*review.noise*review.gain)
    for top in range(0, source.height, 80):
        job.check()
        rows = slice(top, min(source.height, top+80))
        native = grid(0, top, source.width, rows.stop-top)
        mapped = review.mapping.map(native)
        expected, covered = sample(stack.image.rgb, mapped, stack.image.valid)
        count, inside = sample(stack.coverage, mapped, nearest=True)
        background = luminance(expected)
        excess = luminance(source.rgb[rows])*review.gain - background
        threshold = minimum + .32*np.maximum(background, 0.)
        valid = source.valid[rows] & sky_selection[rows] & covered & inside & (count >= 2)
        output[rows] = np.where(valid, np.clip(excess/threshold - 1., 0., 1.), 0.)
    return output
