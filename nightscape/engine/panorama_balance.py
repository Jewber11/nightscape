"""Estimate photometric corrections from common pixels in projected panels."""
from itertools import combinations

import numpy as np

from .core import Space, luminance


def canvas_axis(pixels, length):
    return np.asarray(pixels, 'f4') * (2. / max(1, length - 1)) - 1.


def correct(values, gain, plane, x, y):
    """A plane stores its RGB offset followed by x and y slopes in canvas coordinates."""
    result = values * gain
    if np.any(plane):
        offset, horizontal, vertical = plane
        result += offset + x[..., None] * horizontal + y[..., None] * vertical
    return result


def fit_gradient(a, b, x, y, baseline):
    """Return a relative exposure and additive plane only for a supported spatial fit."""
    span = np.array([np.ptp(x), np.ptp(y)])
    if np.min(span) < .24:
        return None
    tiles = (np.column_stack((x-x.min(), y-y.min())) / span * 5.99).astype(int)
    training = tiles.sum(axis=1) % 2 == 0
    check = ~training
    if min(training.sum(), check.sum()) < 120:
        return None
    field = np.column_stack((np.ones(len(x)), x, y))
    observed = a[training]
    background = np.median(observed, axis=0)
    responses, inputs = observed / background, b[training] / background
    basis = field[training]
    designs = [np.column_stack((channel, basis)) for channel in inputs.T]
    parameters = np.empty((4, 3))
    weight = np.ones(training.sum())
    for _ in range(4):
        root_weight = np.sqrt(weight)
        errors = np.empty_like(responses)
        for channel, design in enumerate(designs):
            parameters[:, channel], _, _, singular = np.linalg.lstsq(
                design * root_weight[:, None], responses[:, channel] * root_weight, rcond=None)
            if singular[-1] < .006 * singular[0]:
                return None
            errors[:, channel] = responses[:, channel] - design @ parameters[:, channel]
        distance = np.max(np.abs(errors), axis=1)
        threshold = max(.012, 2.6 * np.median(distance))
        weight = np.minimum(1., threshold / np.maximum(distance, 1.e-9))
    gain = parameters[0]
    plane = parameters[1:] * background
    if np.any((gain < np.exp(-.45)) | (gain > np.exp(.45))):
        return None
    # The measured slope must be material within the overlap and bounded outside it.
    if (np.max(np.abs(plane[1:]) * span[:, None] / background) < .025 or
            np.max(np.sum(np.abs(plane), axis=0) / background) > .45):
        return None
    reference = a[check]
    previous = np.abs(reference - b[check] * baseline)
    corrected = np.abs(reference - (b[check] * gain + field[check] @ plane))
    before = float(np.median(np.max(previous / background, axis=1)))
    after = float(np.median(np.max(corrected / background, axis=1)))
    if before < .018 or after > before * .58 or after > .08:
        return None
    return gain, plane, before, after


def solve_graph(size, links, prior_weight):
    """Anchor the first panel of each measured component exactly."""
    shape = links[0][3].shape
    groups = list(range(size))
    rows = np.zeros((len(links), size))
    values = np.zeros((len(links), int(np.prod(shape))))
    for row, (i, j, weight, delta) in enumerate(links):
        left, right = groups[i], groups[j]
        if left != right:
            anchor = min(left, right)
            groups = [anchor if group in (left, right) else group for group in groups]
        rows[row, j], rows[row, i] = weight, -weight
        values[row] = delta.ravel() * weight
    adjusted = np.flatnonzero(np.arange(size) != groups)
    design = np.vstack((np.eye(len(adjusted))*prior_weight, rows[:, adjusted]))
    values = np.vstack((np.zeros((len(adjusted), values.shape[1])), values))
    result = np.zeros((size, *shape))
    result[adjusted] = np.linalg.lstsq(design, values, rcond=None)[0].reshape(len(adjusted), *shape)
    return result


def balance_overlap(images, space, job, *, match_sky_gradients):
    gains = np.ones((len(images), 3), 'f4')
    planes = np.zeros((len(images), 3, 3), 'f4')
    measurements, gain_links, surface_links = [], [], []
    height, width = images[0].shape
    stride = max(3, max(height, width)//600)
    region = np.s_[::stride, ::stride]
    fit_sky = space == Space.SKY and match_sky_gradients
    for i, j in combinations(range(len(images)), 2):
        job.check()
        a, b = images[i], images[j]
        common = a.valid[region] & b.valid[region]
        if common.sum() < 150:
            continue
        a, b = a.rgb[region][common], b.rgb[region][common]
        light = np.maximum(luminance(a), luminance(b))
        low, high = np.quantile(light, [.12, .66 if space == Space.SKY else .91])
        keep = (light >= low) & (light <= high) & (np.min(np.minimum(a, b), axis=1) > .0025)
        if keep.sum() < 100:
            continue
        a, b = a[keep], b[keep]
        delta = np.log(a / b)
        offset = np.median(delta, axis=0)
        scatter = np.median(np.abs(delta - offset), axis=0)
        max_scatter = float(np.max(scatter))
        if max_scatter > .28:
            continue
        weight = np.sqrt(len(delta))
        measurement = {'panels': [i, j], 'samples': len(delta), 'scatter': scatter.tolist(), 'model': 'gain'}
        fitted = None
        if fit_sky and len(delta) >= 360:
            sample = slice(None, None, max(1, (len(delta)+5999)//6000))
            y, x = np.nonzero(common)
            fitted = fit_gradient(a[sample], b[sample], canvas_axis(x[keep][sample]*stride, width),
                                  canvas_axis(y[keep][sample]*stride, height), np.exp(offset))
        if fitted is not None:
            gain, plane, before, after = fitted
            offset = np.log(gain)
            weight *= np.clip(.04 / max(after, .006), 1., 6.)
            surface_links.append((i, j, weight, plane))
            measurement.update(model='gain and sky gradient', validation_error_before=before,
                               validation_error_after=after)
        elif fit_sky and max_scatter < .020:
            surface_links.append((i, j, weight, np.zeros((3, 3))))
        gain_links.append((i, j, weight, offset))
        measurements.append(measurement)
    has_gradient = any(np.any(plane) for _, _, _, plane in surface_links)
    if has_gradient:
        # Noisy gain-only links still connect the graph but should not overrule validated fits.
        for index, link in enumerate(measurements):
            if 'validation_error_after' not in link:
                i, j, weight, offset = gain_links[index]
                gain_links[index] = i, j, weight * .045 / max(max(link['scatter']), .045), offset
    if gain_links:
        gains[:] = np.exp(np.clip(solve_graph(len(images), gain_links, 1.), -.45, .45))
    if has_gradient:
        scaled = [(i, j, weight, plane*gains[i]) for i, j, weight, plane in surface_links]
        planes[:] = solve_graph(len(images), scaled, 2.5)
        # Chained extrapolation across many panels can be less certain than individual links.
        for index, image in enumerate(images):
            if not np.any(planes[index]):
                continue
            samples = image.rgb[region][image.valid[region]]
            if len(samples):
                floor = np.maximum(np.median(samples, axis=0)*gains[index], .0025)
                peak = np.sum(np.abs(planes[index]), axis=0)
                planes[index] *= min(1., float(np.min(.45*floor / np.maximum(peak, 1.e-9))))
    return gains, planes, measurements
