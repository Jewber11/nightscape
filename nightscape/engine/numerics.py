"""Small CPU primitives with defined pixel centers and validity conventions."""
import numpy as np


def box(values, radius):
    """Edge-replicating separable box mean with a bounded scan workspace."""
    if radius <= 0:
        return values.copy()
    window = 2 * radius + 1
    result = values
    for axis in (0, 1):
        source = np.swapaxes(result, 0, axis)
        target = np.empty(result.shape, dtype=np.float32)
        destination = np.swapaxes(target, 0, axis)
        lane_bytes = (source.shape[0] + window) * 8 * (source.shape[2] if source.ndim == 3 else 1)
        lanes = max(1, (8 * 1024**2) // lane_bytes)
        leading = [(radius, radius)] + [(0, 0)] * (source.ndim - 1)
        for start in range(0, source.shape[1], lanes):
            columns = slice(start, start + lanes)
            padded = np.pad(source[:, columns], leading, mode='edge')
            cumulative = np.empty((padded.shape[0]+1, *padded.shape[1:]), dtype=np.float64)
            cumulative[0] = 0.
            np.cumsum(padded, axis=0, dtype=np.float64, out=cumulative[1:])
            destination[:, columns] = (cumulative[window:] - cumulative[:-window]) / window
        result = target
    return result


def blur_valid(values, valid, radius):
    weight = box(valid.astype('f4'), radius)
    if values.ndim == 3:
        valid, weight = valid[..., None], weight[..., None]
    return np.divide(box(np.where(valid, values, 0), radius), weight,
                     out=np.zeros_like(values, dtype='f4'), where=weight > 1.e-6)


def grid(left, top, width, height):
    y, x = np.ogrid[top:top+height, left:left+width]
    return np.stack(np.broadcast_arrays(x, y), axis=-1).astype(np.float64)


def tiled_regions(shape, halo, job=None):
    """Yield output, expanded context and interior slices in scan order."""
    height, width = shape
    for top in range(0, height, 144):
        for left in range(0, width, 320):
            if job is not None:
                job.check()
            bottom, right = min(height, top+144), min(width, left+320)
            y, x = max(0, top-halo), max(0, left-halo)
            yield (np.s_[top:bottom, left:right],
                   np.s_[y:min(height, bottom+halo), x:min(width, right+halo)],
                   np.s_[top-y:bottom-y, left-x:right-x])


def sample(values, points, valid=None, *, nearest=False):
    """Integer coordinates address pixel centers. All contributing taps must be valid."""
    height, width = values.shape[:2]
    x, y = points[..., 0], points[..., 1]
    finite = np.isfinite(x) & np.isfinite(y)
    if nearest:
        x = np.where(finite, np.floor(x + .5), -1)
        y = np.where(finite, np.floor(y + .5), -1)
    inside = finite & (x >= -1.e-7) & (x <= width - 1 + 1.e-7) & (y >= -1.e-7) & (y <= height - 1 + 1.e-7)
    x = np.clip(np.where(finite, x, 0), 0, width - 1)
    y = np.clip(np.where(finite, y, 0), 0, height - 1)
    x0, y0 = x.astype(np.intp), y.astype(np.intp)
    if nearest:
        accepted = inside if valid is None else inside & valid[y0, x0]
        return values[y0, x0], accepted
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = (x - x0).astype('f4'), (y - y0).astype('f4')
    taps = ((y0, x0, (1 - dx) * (1 - dy)), (y0, x1, dx * (1 - dy)),
            (y1, x0, (1 - dx) * dy), (y1, x1, dx * dy))
    accepted = inside.copy()
    result = np.zeros(points.shape[:-1] + values.shape[2:], dtype='f4')
    for yy, xx, weight in taps:
        if valid is not None:
            accepted &= valid[yy, xx] | (weight <= 1.e-7)
        if values.ndim == 3:
            weight = weight[..., None]
        tap = values[yy, xx]
        result += np.where(weight > 1.e-7, tap, 0) * weight
    return result, accepted


def downsample(array, bound=1200):
    step = max(1, int(np.ceil(max(array.shape[:2]) / bound)))
    return array[::step, ::step], step


def robust_sigma(values, center=None):
    if center is None:
        center = np.median(values)
    return 1.4826 * np.median(np.abs(values - center))
