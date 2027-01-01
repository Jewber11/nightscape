"""Tagged inverse mappings, star correspondence, and independent ground registration."""
from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations

import numpy as np

from .core import ProcessingError, Space, luminance
from .numerics import blur_valid, box, downsample, robust_sigma


@dataclass(frozen=True)
class Lens:
    shape: tuple[int, int]
    focal: float = 0.
    k1: float = 0.
    k2: float = 0.
    projection: str = 'Rectilinear'

    @property
    def center(self):
        return np.array([(self.shape[1] - 1) / 2, (self.shape[0] - 1) / 2])

    @property
    def scale(self):
        return self.focal or max(self.shape) / 2

    def distort(self, xy):
        p = (xy - self.center) / self.scale
        r2 = np.sum(p*p, axis=-1, keepdims=True)
        multiplier = 1 + self.k1 * r2 + self.k2 * r2*r2
        return self.center + self.scale * p * multiplier

    def undistort(self, xy):
        direction = (xy - self.center) / self.scale
        if self.k1 == self.k2 == 0:
            return xy
        observed = np.linalg.norm(direction, axis=-1, keepdims=True)
        radius = observed.copy()
        for _ in range(12):
            r2 = radius * radius
            derivative = 1 + 3*self.k1*r2 + 5*self.k2*r2*r2
            radius -= (radius * (1 + self.k1*r2 + self.k2*r2*r2) - observed) / np.maximum(derivative, .01)
        return self.center + self.scale * direction * np.divide(radius, observed, out=np.ones_like(radius), where=observed > 0)

    def rays(self, xy):
        p = (self.undistort(xy) - self.center) / self.scale
        if self.projection == 'Equidistant':
            r = np.linalg.norm(p, axis=-1, keepdims=True)
            return np.concatenate((p * np.sinc(r / np.pi), np.cos(r)), axis=-1)
        rays = np.concatenate((p, np.ones(p.shape[:-1] + (1,))), axis=-1)
        return rays / np.linalg.norm(rays, axis=-1, keepdims=True)

    def pixels(self, ray):
        if self.projection == 'Equidistant':
            r = np.linalg.norm(ray[..., :2], axis=-1, keepdims=True)
            theta = np.arctan2(r, ray[..., 2:])
            xy = ray[..., :2] * np.divide(theta, r, out=np.ones_like(r), where=r > 0)
        else:
            z = ray[..., 2:]
            xy = np.divide(ray[..., :2], z, out=np.full_like(ray[..., :2], np.nan), where=z > 1.e-8)
        return self.distort(self.center + self.scale * xy)


@dataclass(frozen=True)
class Mapping:
    """Forward maps from source to reference, inverse maps when rendering a tile."""
    source: str
    target: str
    space: Space
    matrix: np.ndarray = field(default_factory=lambda: np.eye(3))
    source_lens: Lens | None = None
    target_lens: Lens | None = None
    rotation: bool = False

    @cached_property
    def is_identity(self):
        return (not self.rotation and self.source_lens is None and self.target_lens is None and
                np.array_equal(self.matrix, np.eye(3)))

    @cached_property
    def inverse_matrix(self):
        return self.matrix.T if self.rotation else np.linalg.inv(self.matrix)

    def map(self, xy, inverse=False):
        source, target = self.source_lens, self.target_lens
        matrix = self.matrix
        if inverse:
            source, target = target, source
            matrix = self.inverse_matrix
        if self.rotation:
            return target.pixels(source.rays(xy) @ matrix.T)
        if source:
            xy = source.undistort(xy)
        transformed = xy @ matrix[:2, :2].T + matrix[:2, 2]
        if target:
            transformed = target.distort(transformed)
        return transformed


@dataclass
class Stars:
    points: np.ndarray
    flux: np.ndarray
    size: np.ndarray
    elongation: np.ndarray
    saturated: np.ndarray
    noise: float
    background: float


@dataclass
class Fit:
    mapping: Mapping
    matched: int = 0
    rms: float = 0.
    corner_rms: float | None = None
    corner_count: int = 0
    field_diagnostics: dict = field(default_factory=dict)


def detect_stars(image, sky=None, limit=160):
    gray = luminance(image.rgb)
    mask = image.valid.copy()
    if sky is not None:
        mask &= sky
    if min(gray.shape) < 9 or not mask.any():
        return Stars(np.empty((0, 2)), np.empty(0), np.empty(0), np.empty(0), np.empty(0, bool), 0., 0.)
    background = blur_valid(gray, mask, 6)
    residual = np.where(mask, gray - background, 0)
    noise_sample, step = downsample(residual, 650)
    values = noise_sample[mask[::step, ::step]]
    if not values.size:
        values = residual[mask]
    noise = max(float(robust_sigma(values)), 1.e-7)
    peak = np.ones(gray.shape, bool)
    best = np.maximum(residual, 1.8 * box(residual, 1))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                peak &= best >= np.roll(best, (dy, dx), (0, 1))
    peak &= mask & (best > 5 * noise)
    peak[:4] = peak[-4:] = False
    peak[:, :4] = peak[:, -4:] = False
    ys, xs = np.where(peak)
    order = np.argsort(best[ys, xs])[::-1][:limit*5]
    detected = []
    offsets = np.arange(-3, 4, dtype=np.float64)
    occupied = np.zeros(gray.shape, bool)
    for pos in order:
        y, x = ys[pos], xs[pos]
        region = np.s_[y-3:y+4, x-3:x+4]
        if occupied[y, x] or not mask[region].all():
            continue
        signal = np.maximum(residual[region] - 1.3 * noise, 0)
        flux = signal.sum(dtype=np.float64)
        if flux <= 0 or np.count_nonzero(signal > 2 * noise) < 3:
            continue
        dx = (signal * offsets[None, :]).sum() / flux
        dy = (signal * offsets[:, None]).sum() / flux
        xx = offsets[None, :] - dx
        yy = offsets[:, None] - dy
        covariance = np.array([[(signal * xx**2).sum(), (signal * xx * yy).sum()],
                               [(signal * xx * yy).sum(), (signal * yy**2).sum()]]) / flux
        minor, major = np.linalg.eigvalsh(covariance)
        elongation = np.sqrt(major / max(minor, .06))
        if major > 5.5 or elongation > 3.5 or abs(dx) > 1.7 or abs(dy) > 1.7:
            continue
        saturated = bool(np.max(image.rgb[region]) >= .995 and
                         np.count_nonzero(np.max(image.rgb[region], axis=2) >= .995) > 1)
        occupied[y-3:y+4, x-3:x+4] = True
        detected.append((x + dx, y + dy, flux, float(np.sqrt(major)), elongation, saturated))
        if len(detected) == limit:
            break
    data = np.asarray(detected, dtype=float).reshape(-1, 6)
    return Stars(data[:, :2], data[:, 2], data[:, 3], data[:, 4], data[:, 5].astype(bool), noise,
                 float(np.median(gray[::step, ::step][mask[::step, ::step]])) if mask[::step, ::step].any() else 0.)


def similarity(source, target):
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, s, vt = np.linalg.svd((target - b).T @ (source - a))
    correction = np.diag([1., np.sign(np.linalg.det(u @ vt))])
    denominator = np.sum((source - a)**2)
    if denominator < 1.e-10:
        raise ProcessingError('Registration points are degenerate.')
    linear = (u @ correction @ vt) * (np.sum(s * correction.diagonal()) / denominator)
    matrix = np.eye(3)
    matrix[:2, :2], matrix[:2, 2] = linear, b - linear @ a
    return matrix


def triangles(points):
    points = points[:65]
    distance = np.linalg.norm(points[:, None] - points[None], axis=-1)
    indices = set()
    for index, row in enumerate(distance):
        neighbors = np.argsort(row)[1:8]
        for left, right in combinations(neighbors, 2):
            indices.add(tuple(sorted((index, int(left), int(right)))))
    if not indices:
        return np.empty((0, 3)), np.empty((0, 3), int)
    ids = np.array(sorted(indices))
    opposite = distance[ids[:, [1, 2, 0]], ids[:, [2, 0, 1]]]
    order = np.argsort(opposite, axis=1)
    sides = np.take_along_axis(opposite, order, axis=1)
    keep = (sides[:, 0] > 4) & (sides[:, 0] / sides[:, 2] > .15) & ((sides[:, 0] + sides[:, 1]) / sides[:, 2] > 1.03)
    order = np.take_along_axis(ids, order, axis=1)[keep]
    return sides[keep, :2] / sides[keep, 2:], order


def nearest_matches(source, target, tolerance):
    if not len(source) or not len(target):
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    squared = np.sum((source[:, None] - target[None])**2, axis=-1)
    squared = np.where(np.isfinite(squared), squared, np.inf)
    candidates = np.argmin(squared, axis=1)
    reverse = np.argmin(squared, axis=0)
    residual = squared[np.arange(len(source)), candidates]
    keep = (residual <= tolerance**2) & (reverse[candidates] == np.arange(len(source)))
    return np.flatnonzero(keep), candidates[keep], np.sqrt(residual[keep])


def fit_rotation(source, target):
    u, _, vt = np.linalg.svd(target.T @ source)
    return u @ np.diag([1., 1., np.sign(np.linalg.det(u @ vt))]) @ vt


def field_regions(points, shape):
    scale = np.maximum((np.asarray(shape[::-1])-1)/2, 1.)
    radius = np.linalg.norm((points-scale) / scale, axis=1)
    return {'center': radius < .52, 'middle': (radius >= .52) & (radius < .93), 'outer': radius >= .93}


def stellar_optics(image, stars, sky=None):
    """Describe stellar profiles and RGB centroid offsets on the decoded field."""
    if not len(stars.points):
        return {}
    report = {}
    regions = field_regions(stars.points, image.shape)
    for name, region in regions.items():
        selected = np.flatnonzero(region & ~stars.saturated)
        if not len(selected):
            report[name] = {'usable_stars': 0}
            continue
        shifts = []
        for index in selected[:36]:
            x, y = stars.points[index]
            ix, iy = int(round(x)), int(round(y))
            radius = float(np.clip(stars.size[index]*2.8, 2.7, 5.5))
            edge = int(np.ceil(radius+3.))
            if not edge <= ix < image.width-edge or not edge <= iy < image.height-edge:
                continue
            nearest = np.linalg.norm(stars.points - stars.points[index], axis=1)
            if (nearest < edge+1).sum() > 1:
                continue
            tile = np.s_[iy-edge:iy+edge+1, ix-edge:ix+edge+1]
            yy, xx = np.ogrid[iy-edge:iy+edge+1, ix-edge:ix+edge+1]
            distance = np.hypot(xx-x, yy-y)
            inside = distance <= radius
            annulus = (distance >= radius+1) & (distance < radius+3)
            support = inside | annulus
            if not image.valid[tile][support].all() or sky is not None and not sky[tile][support].all():
                continue
            pixels = image.rgb[tile]
            background = np.median(pixels[annulus], axis=0)
            floor = max(.0001, float(robust_sigma(pixels[annulus], background)))
            signal = np.maximum(pixels[inside] - background - 1.3*floor, 0.)
            flux = signal.sum(axis=0)
            if np.min(flux) < max(.012, 12*floor*np.sqrt(len(signal))) or np.max(pixels[inside]) >= .985:
                continue
            offsets = np.column_stack((np.broadcast_to(xx-x, distance.shape)[inside],
                                       np.broadcast_to(yy-y, distance.shape)[inside]))
            centroids = (signal.T @ offsets) / flux[:, None]
            shifts.append(np.linalg.norm(centroids[[0, 2]] - centroids[1], axis=1))
        report[name] = {'usable_stars': len(selected), 'median_width_px': float(np.median(stars.size[selected])),
                        'median_axis_ratio': float(np.median(stars.elongation[selected])),
                        'chromatic_stars': len(shifts)}
        if shifts:
            rg, bg = np.median(shifts, axis=0)
            report[name].update(red_green_centroid_px=float(rg), blue_green_centroid_px=float(bg))
    return report


def fit_stats(mapping, source, target, shape, flux_ratio=None):
    offset = mapping.map(source) - target
    residual = np.linalg.norm(offset, axis=1)
    edge = np.linalg.norm((target - (np.array(shape[::-1]) - 1) / 2) / np.array(shape[::-1]), axis=1) >= .46
    diagnostics = {}
    if mapping.space == Space.SKY:
        for name, chosen in field_regions(target, shape).items():
            detail = {'matches': int(chosen.sum())}
            if chosen.any():
                detail.update(rms_px=float(np.sqrt(np.mean(residual[chosen]**2))),
                              median_offset_px=np.median(offset[chosen], axis=0).tolist())
                if flux_ratio is not None:
                    detail['relative_matched_stellar_flux'] = float(np.median(flux_ratio[chosen]))
            diagnostics[name] = detail
    return Fit(mapping, len(residual), float(np.sqrt(np.mean(residual**2))),
               float(np.sqrt(np.mean(residual[edge]**2))) if edge.any() else None, int(edge.sum()), diagnostics)


def sky_fit(source, target, source_id, target_id, source_lens, target_lens, rotation=False):
    source_flux, target_flux = source.flux[~source.saturated], target.flux[~target.saturated]
    source = source.points[~source.saturated]
    target = target.points[~target.saturated]
    if min(len(source), len(target)) < 4:
        raise ProcessingError('Too few usable stars. Review the sky mask, exposure, or reference frame.')
    # Angular side ratios remain invariant for a calibrated wide-angle lens under rotation.
    a, b = source_lens.undistort(source), target_lens.undistort(target)
    if rotation:
        a, b = source_lens.rays(source), target_lens.rays(target)
        aa, bb = a * source_lens.scale, b * target_lens.scale
    else:
        aa, bb = a, b
    da, ai = triangles(aa)
    db, bi = triangles(bb)
    if not len(ai) or not len(bi):
        raise ProcessingError('The detected stars do not form stable registration triangles.')
    best, score = None, (-1, -np.inf)
    tolerance = max(2., max(target_lens.shape) * .001)
    pairs = []
    for index, descriptor in enumerate(da):
        distances = np.sum((db - descriptor)**2, axis=1)
        choices = np.argsort(distances)[:4]
        pairs.extend((float(distances[j]), index, int(j)) for j in choices if distances[j] < .00045)
    for _, i, j in sorted(pairs)[:1900]:
        if rotation:
            matrix = fit_rotation(a[ai[i]], b[bi[j]])
        else:
            matrix = similarity(a[ai[i]], b[bi[j]])
            if not .65 < np.linalg.norm(matrix[:2, 0]) < 1.55:
                continue
        mapping = Mapping(source_id, target_id, Space.SKY, matrix, source_lens, target_lens, rotation)
        left, right, residual = nearest_matches(mapping.map(source), target, tolerance)
        candidate_score = (len(left), -float(np.median(residual))) if len(left) else (0, -np.inf)
        if candidate_score > score:
            best, score = (left, right), candidate_score
        if score[0] >= min(len(source), len(target)) * .85 and score[1] > -.35:
            break
    minimum = max(4, int(min(len(source), len(target)) * .11))
    if not best or score[0] < minimum:
        raise ProcessingError(f'Star registration found only {max(score[0], 0)} consistent matches. Review masks and lens settings.')
    left, right = best
    for _ in range(3):
        matrix = fit_rotation(a[left], b[right]) if rotation else similarity(a[left], b[right])
        mapping = Mapping(source_id, target_id, Space.SKY, matrix, source_lens, target_lens, rotation)
        left, right, residual = nearest_matches(mapping.map(source), target, tolerance)
        if len(left) < minimum:
            raise ProcessingError('Star alignment became unstable during refinement.')
        keep = residual <= max(.85, min(tolerance, np.median(residual) + 3 * robust_sigma(residual)))
        if keep.sum() >= minimum:
            left, right = left[keep], right[keep]
    flux_ratio = source_flux[left] / np.maximum(target_flux[right], 1.e-12)
    flux_ratio /= max(float(np.median(flux_ratio)), 1.e-12)
    return fit_stats(mapping, source[left], target[right], target_lens.shape, flux_ratio)


def patch_features(image, ground, limit=120):
    gray, step = downsample(luminance(image.rgb), 950)
    mask = (ground & image.valid)[::step, ::step]
    if min(gray.shape) < 21:
        return np.empty((0, 2)), np.empty((0, 81), np.float32)
    gy, gx = np.gradient(gray)
    xx, yy, xy = box(gx*gx, 2), box(gy*gy, 2), box(gx*gy, 2)
    response = (xx * yy - xy*xy) / (xx + yy + 1.e-8)
    allowed = (box(mask.astype('f4'), 5) > .99) & (response > 0)
    allowed[:8] = allowed[-8:] = False
    allowed[:, :8] = allowed[:, -8:] = False
    y, x = np.where(allowed)
    order = np.argsort(response[y, x])[-limit*25:][::-1]
    features, descriptors = [], []
    for index in order:
        yy, xx = y[index], x[index]
        if not allowed[yy, xx]:
            continue
        patch = gray[yy-4:yy+5, xx-4:xx+5].ravel().copy()
        patch -= patch.mean()
        norm = np.linalg.norm(patch)
        if norm < 1.e-5:
            continue
        features.append((xx * step, yy * step))
        descriptors.append(patch / norm)
        allowed[yy-8:yy+9, xx-8:xx+9] = False
        if len(features) >= limit:
            break
    return np.asarray(features).reshape(-1, 2), np.asarray(descriptors, dtype='f4').reshape(-1, 81)


def manual_ground_fit(record, source, target, source_id, target_id):
    if record.get('target') != target_id:
        raise ProcessingError('The terrain control points reference a different ground anchor.')
    source_points, target_points = np.split(np.asarray(record['points'], 'f8'), 2, axis=1)
    for points, shape in ((source_points, source.shape), (target_points, target.shape)):
        if (points < 0).any() or (points > np.asarray(shape[::-1])-1).any():
            raise ProcessingError('A terrain control point lies outside its source image.')
        if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            raise ProcessingError('Terrain control points need two-dimensional spread.')
    mapping = Mapping(source_id, target_id, Space.GROUND, similarity(source_points, target_points))
    fit = fit_stats(mapping, source_points, target_points, target.shape)
    if fit.rms > max(2., max(target.shape) / 500):
        raise ProcessingError(f'Manual terrain RMS {fit.rms:.2f} px suggests mismatches or parallax.')
    return fit


def ground_fit(source, target, source_ground, target_ground, source_id, target_id):
    a, ad = patch_features(source, source_ground)
    b, bd = patch_features(target, target_ground)
    if min(len(a), len(b)) < 4:
        raise ProcessingError('Foreground alignment needs more textured overlap. Try Tripod for fixed captures.')
    corr = ad @ bd.T
    best = np.argmax(corr, axis=1)
    reverse = np.argmax(corr, axis=0)
    second = np.partition(corr, -2, axis=1)[:, -2]
    confidence = corr[np.arange(len(a)), best]
    keep = (reverse[best] == np.arange(len(a))) & (confidence > .74) & (confidence - second > .015)
    a, b = a[keep], b[best[keep]]
    if len(a) < 4:
        raise ProcessingError('Foreground overlap could not be aligned reliably. Review framing or use fixed-tripod geometry.')
    best_inliers = np.zeros(len(a), bool)
    tolerance = max(2.5, max(target.shape) / 480)
    for i, j in combinations(range(len(a)), 2):
        if np.linalg.norm(a[i] - a[j]) < 8:
            continue
        matrix = similarity(a[[i, j]], b[[i, j]])
        if not .6 < np.linalg.norm(matrix[:2, 0]) < 1.7:
            continue
        mapping = Mapping(source_id, target_id, Space.GROUND, matrix)
        inliers = np.linalg.norm(mapping.map(a) - b, axis=1) < tolerance
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    if best_inliers.sum() < max(4, int(len(a) * .42)):
        raise ProcessingError('Foreground alignment found inconsistent geometry. Check for parallax or a changed viewpoint.')
    a, b = a[best_inliers], b[best_inliers]
    return fit_stats(Mapping(source_id, target_id, Space.GROUND, similarity(a, b)), a, b, target.shape)
