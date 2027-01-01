"""Match replacement terrain to photographed terrain in the sky reference."""
from dataclasses import dataclass, replace

import numpy as np

from .core import luminance
from .numerics import box, sample


@dataclass(frozen=True)
class HorizonMatch:
    radius: int
    samples: int
    stops: tuple[float, float, float]
    scatter_stops: float


def fit_horizon_match(ground, reference, selection, reference_sky, mapping):
    """Fit a conservative RGB gain from corresponding, fully terrestrial pixels."""
    if ground.domain != 'linear' or reference.domain != 'linear':
        return None
    radius = int(np.clip(min(ground.shape)*.055, 12, 220))
    step = max(2, max(ground.shape)//520)
    y, x = np.mgrid[0:ground.height:step, 0:ground.width:step]
    points = np.stack((x, y), axis=-1).astype('f4')
    # The samples have to be inside ground, but close to observed sky.
    close = np.zeros(x.shape, dtype=bool)
    nearby = close.copy()
    for dx, dy in ((0, -radius), (0, radius), (-radius, 0), (radius, 0)):
        values, good = sample(selection.alpha, points + (.5*dx, .5*dy))
        close |= good & (values > .86)
        values, good = sample(selection.alpha, points + (2*dx, 2*dy))
        nearby |= good & (values > .86)
    candidates = nearby & ~close & ground.valid[::step, ::step] & (selection.alpha[::step, ::step] < .12)
    if np.count_nonzero(candidates) < 20:
        return None
    projected = mapping.map(points[candidates], inverse=True)
    observed, valid = sample(reference.rgb, projected, reference.valid)
    sky, on_mask = sample(reference_sky, projected)
    current = ground.rgb[::step, ::step][candidates]
    good = (valid & on_mask & (sky < .05) & np.all((observed > .004) & (current > .004) &
                                                  (observed < .95) & (current < .95), axis=1))
    if np.count_nonzero(good) < 20:
        return None
    measured = np.log2(observed[good] / current[good])
    exposure = np.log2(luminance(observed[good]) / luminance(current[good]))
    center = np.median(measured, axis=0)
    within = np.max(np.abs(measured - center), axis=1) < .45
    count = int(np.count_nonzero(within))
    if count < 20 or count < len(measured)*.65:
        return None
    scatter = float(np.median(np.max(np.abs(measured[within] - center), axis=1)))
    if scatter > .17:
        return None
    common = float(np.median(exposure[within]))
    stops = np.clip(common, -.8, .8) + np.clip(np.median(measured[within], axis=0) - common, -.35, .35)
    return HorizonMatch(radius, count, tuple(map(float, stops)), scatter)


def apply_horizon_match(ground, selection, model, strength):
    if not strength or model is None or max(abs(value) for value in model.stops) < .001:
        return ground
    radius = max(1, round(2*model.radius / ground.metadata.get('preview_scale', 1)))
    influence = np.minimum(1, 2*box(selection.alpha, radius)) * (1. - selection.alpha)
    rgb = ground.rgb.copy()
    stops = np.asarray(model.stops, 'f4') * strength
    for top in range(0, ground.height, 96):
        rows = slice(top, top+96)
        rgb[rows] *= np.exp2(influence[rows, :, None] * stops)
    return replace(ground, rgb=rgb)
