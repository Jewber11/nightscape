"""Independent, inverse-mapped integration with explicit coverage and weights."""
from contextlib import nullcontext
from dataclasses import dataclass
import warnings

import numpy as np

from .cache import Checkpoint, FIELDS, drop_mapped_pages
from .core import Image, ProcessingError, luminance
from .numerics import grid, sample


@dataclass
class Contribution:
    image: Image
    mapping: object
    region: np.ndarray
    gain: float = 1.
    weight: float = 1.
    protect: bool = False
    retain: np.ndarray | None = None

    def read(self, points):
        source = self.mapping.map(points, inverse=True)
        values, good = sample(self.image.rgb, source, self.region)
        values *= self.gain
        return values, good

    def release_pages(self):
        drop_mapped_pages(self.image.rgb, self.region, self.retain)

    def tile(self, points, region):
        if self.mapping.is_identity and self.image.shape == self.region.shape:
            source = self.image.rgb[region]
            if source.shape[:2] == points.shape[:2]:
                return (source if self.gain == 1 else source * self.gain), self.region[region]
        return self.read(points)

    def retained_tile(self, points, region):
        if self.mapping.is_identity and self.image.shape == self.region.shape:
            keep = self.retain[region] & self.region[region]
            if not keep.any():
                return None
            values, _ = self.tile(points, region)
            return values, keep
        native = self.mapping.map(points, inverse=True)
        retained, inside = sample(self.retain, native, nearest=True)
        if not np.any(retained & inside):
            return None
        values, good = sample(self.image.rgb, native, self.region)
        return values*self.gain, good & retained & inside


@dataclass
class Integration:
    image: Image
    coverage: np.ndarray
    effective: np.ndarray
    weight: np.ndarray
    rejected: np.ndarray
    rejection_by_frame: dict


def tile_shape(shape, frame_count, memory_mib):
    height, width = shape
    # RGB values, robust residuals, weights and simultaneous sampling workspaces.
    budget = memory_mib * 1024**2 // 3
    pixels = budget // max(160, (frame_count + 1) * 52)
    if pixels < 1024:
        raise ProcessingError('The memory ceiling is too low for this integration. Increase the budget or reduce frames.')
    cols = min(width, max(64, int(np.sqrt(pixels * 3))))
    rows = min(height, max(1, min(96, pixels // cols)))
    return rows, cols


def integrate(contributions, shape, coordinates, method, budget, job, name, cache_root=None, signature=None):
    if not contributions:
        raise ProcessingError(f'No usable sources for {name}.')
    count = len(contributions)
    large = shape[0] * shape[1] * count >= 40_000_000
    ids = tuple(source.mapping.source for source in contributions)
    with (Checkpoint(cache_root, signature, shape, ids) if large and cache_root and signature else nullcontext()) as resume:
        return _integrate(contributions, shape, coordinates, method, budget, job, name, resume)


def _integrate(contributions, shape, coordinates, method, budget, job, name, checkpoint):
    weight_per_frame = np.asarray([source.weight for source in contributions], 'f8')[:, None, None]
    protected = np.asarray([source.protect for source in contributions], bool)[:, None, None]
    source_ids = tuple(source.mapping.source for source in contributions)
    retained = [source for source in contributions if source.retain is not None]
    height, width = shape
    if checkpoint:
        arrays, start, rejected_by_frame = checkpoint.arrays()
        if start:
            job.report(f'Resuming {name} at row {start}', start / height)
    else:
        arrays = {key: np.zeros(shape + ((channels,) if channels else ()), dtype=dtype)
                  for key, (dtype, channels) in FIELDS.items()}
        start, rejected_by_frame = 0, np.zeros(len(contributions), 'i8')
    rgb, variance, coverage, rejected, weight, effective = (arrays[key] for key in FIELDS)
    use_stream = method == 'Mean' or (method == 'Robust mean' and len(contributions) < 5)
    rows, cols = tile_shape(shape, 3 if use_stream else len(contributions), budget)
    for top in range(start, height, rows):
        job.report(f'Integrating {name}', top / height)
        for left in range(0, width, cols):
            job.check()
            h, w = min(rows, height-top), min(cols, width-left)
            points = grid(left, top, w, h)
            region = np.s_[top:top+h, left:left+w]
            owners = transient_owners(retained, points, region, job) if retained else None
            if use_stream:
                average, var, count, weights, eff = stream_tile(contributions, points, region, job)
                rgb[region], variance[region], coverage[region], weight[region], effective[region] = average, var, count, weights, eff
                if owners is not None:
                    write_owners(arrays, region, owners)
                continue
            values = np.empty((len(contributions), h, w, 3), dtype='f4')
            good = np.empty((len(contributions), h, w), dtype=bool)
            for index, source in enumerate(contributions):
                job.check()
                values[index], good[index] = source.tile(points, region)
            accepted = good.copy()
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
                if method == 'Robust mean' and len(contributions) >= 5:
                    intensity = np.where(good, luminance(values), np.nan)
                    central = np.nanmedian(intensity, axis=0)
                    residual = np.abs(intensity - central)
                    sigma = np.nanmedian(residual, axis=0) * 1.4826
                    peak = np.maximum(central, 0)
                    floor = np.maximum(.0015, peak * .17)
                    accepted &= (good.sum(axis=0) < 5) | protected | (residual <= 4.25 * np.maximum(sigma, floor))
                weighted = np.where(accepted, weight_per_frame, 0.)
                total = weighted.sum(axis=0)
                total_sq = (weighted**2).sum(axis=0)
                normalizer = np.maximum(total, 1.e-18)
                clean = np.where(accepted[..., None], values, 0)
                mean = np.einsum('nhwc,nhw->hwc', clean, weighted) / normalizer[..., None]
                output = np.nanmedian(np.where(accepted[..., None], values, np.nan), axis=0) if method == 'Median' else mean
            residual = np.where(accepted[..., None], values - mean, 0)
            squared = np.einsum('nhwc,nhw->hwc', residual**2, weighted)
            correction = total - total_sq / normalizer
            rgb[region] = np.where(total[..., None] > 0, output, 0)
            variance[region] = np.divide(squared, correction[..., None], out=np.zeros_like(squared),
                                         where=correction[..., None] > 1.e-12)
            effective[region] = np.divide(total**2, total_sq, out=np.zeros_like(total), where=total_sq > 0)
            coverage[region] = accepted.sum(axis=0)
            weight[region] = total
            reject = good & ~accepted
            if owners is not None:
                reject[:, owners[1] > 0] = False
                write_owners(arrays, region, owners)
            rejected[region] = reject.sum(axis=0)
            rejected_by_frame += reject.sum(axis=(1, 2))
        if (top-start) % (rows*4) == 0:
            for contribution in contributions:
                contribution.release_pages()
            if checkpoint:
                checkpoint.save(arrays, min(height, top+rows), rejected_by_frame)
    if checkpoint and start != height:
        checkpoint.save(arrays, height, rejected_by_frame)
    if not coverage.any():
        raise ProcessingError(f'{name.capitalize()} has no valid coverage. Review masks and reference selection.')
    image = Image(rgb, coverage > 0, coordinates, source_ids, variance=variance,
                  metadata={'variance': 'Approximate weighted sample variance after interpolation',
                            'effective_samples': '(sum w)^2 / sum(w^2), nominal independent samples'})
    return Integration(image, coverage, effective, weight, rejected,
                       dict(zip(source_ids, [int(value) for value in rejected_by_frame])))


def transient_owners(sources, points, region, job):
    """Choose one observed sample wherever a registered keep mark covers it."""
    shape = points.shape[:2]
    best = np.full(shape, -np.inf, 'f4')
    values = np.zeros((*shape, 3), 'f4')
    weights = np.zeros(shape, 'f8')
    for source in sources:
        job.check()
        marked = source.retained_tile(points, region)
        if marked is None:
            continue
        pixels, valid = marked
        strength = luminance(pixels)
        take = valid & (strength > best)
        values[take], best[take], weights[take] = pixels[take], strength[take], source.weight
    return (values, weights) if weights.any() else None


def write_owners(arrays, region, owners):
    values, weights = owners
    owned = weights > 0
    arrays['rgb'][region][owned] = values[owned]
    arrays['variance'][region][owned] = 0
    arrays['coverage'][region][owned] = 1
    arrays['effective'][region][owned] = 1
    arrays['weight'][region][owned] = weights[owned]


def stream_tile(contributions, points, region, job):
    shape = points.shape[:2]
    average = np.zeros((*shape, 3), 'f8')
    scatter = np.zeros_like(average)
    total = np.zeros(shape, 'f8')
    total_squared = np.zeros_like(total)
    count = np.zeros(shape, 'u2')
    for source in contributions:
        job.check()
        values, good = source.tile(points, region)
        weights = good * source.weight
        total += weights
        total_squared += weights**2
        count += good
        residual = np.where(good[..., None], values-average, 0)
        adjustment = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
        average += adjustment[..., None] * residual
        scatter += weights[..., None] * residual * np.where(good[..., None], values-average, 0)
    divisor = total - np.divide(total_squared, total, out=np.zeros_like(total), where=total > 0)
    variance = np.divide(scatter, divisor[..., None], out=np.zeros_like(scatter), where=divisor[..., None] > 1.e-12)
    effective = np.divide(total**2, total_squared, out=np.zeros_like(total), where=total_squared > 0)
    return average, variance, count, total, effective
