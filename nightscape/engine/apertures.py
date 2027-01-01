"""Shared local-background stellar flux measurements."""
import numpy as np

from .core import luminance
from .numerics import robust_sigma


def sample_profile(values, image, common, point, radius):
    """Measure an annulus-subtracted aperture and the effective core width in pixels."""
    x, y = point
    ix, iy = int(round(x)), int(round(y))
    outer = radius + 4
    if ix-outer < 0 or iy-outer < 0 or ix+outer >= image.width or iy+outer >= image.height:
        return None
    region = np.s_[iy-outer:iy+outer+1, ix-outer:ix+outer+1]
    yy, xx = np.ogrid[iy-outer:iy+outer+1, ix-outer:ix+outer+1]
    distance = (xx-x)**2 + (yy-y)**2
    aperture = distance <= radius**2
    annulus = (distance >= (radius+1)**2) & (distance < outer**2)
    if not common[region][aperture | annulus].all() or (image.rgb[region][aperture] >= .985).any():
        return None
    pixels = luminance(image.rgb[region]) if values is None else values[region]
    background = float(np.median(pixels[annulus]))
    noise = max(1.e-7, float(robust_sigma(pixels[annulus], background)))
    signal = pixels[aperture] - background
    flux = float(signal.sum(dtype='f8'))
    if flux <= max(.003, 12 * noise * np.sqrt(len(signal))):
        return None
    peak = float(signal.max())
    core = signal > max(8 * noise, .12 * peak)
    if core.sum() < 6:
        return flux, None
    radii = distance[aperture][core]
    log_signal = np.log(signal[core] / peak)
    center = radii - radii.mean()
    slope = float(np.dot(center, log_signal) / max(1.e-9, np.dot(center, center)))
    fitted = log_signal.mean() + center*slope
    if slope >= 0 or np.median(np.abs(fitted - log_signal)) > .16:
        return flux, None
    width = float(np.sqrt(-.5/slope))
    return flux, width if .35 <= width <= radius*.55 else None


def projected_fluxes(image, visible, stars, mapping, job, *, broadband=False):
    positions = mapping.map(stars.points)
    dx = mapping.map(stars.points + [1., 0.]) - positions
    dy = mapping.map(stars.points + [0., 1.]) - positions
    area = np.abs(dx[:, 0]*dy[:, 1] - dx[:, 1]*dy[:, 0])
    flux = np.zeros(len(positions), 'f8')
    values = None if broadband else image.rgb[..., 0]
    for index, point in enumerate(stars.points):
        job.check()
        if stars.saturated[index] or stars.elongation[index] > 1.8 or not np.isfinite(area[index]):
            continue
        radius = int(np.clip(np.ceil(4*stars.size[index]), 4, 8))
        if (np.linalg.norm(stars.points-point, axis=1) < radius+4).sum() > 1:
            continue
        measured = sample_profile(values, image, visible, point, radius)
        if measured:
            flux[index] = measured[0]*area[index]
    keep = flux > 0
    return positions[keep], flux[keep]
