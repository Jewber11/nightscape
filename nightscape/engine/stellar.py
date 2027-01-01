"""Selection and conservative footprint reduction for measured stars."""
from dataclasses import replace

import numpy as np

from .core import Image, luminance
from .geometry import detect_stars
from .numerics import blur_valid, robust_sigma, sample, tiled_regions


STAR_LIMIT = 800
PICK_DISTANCE = 3.


def closest_star(points, target, distance=PICK_DISTANCE):
    if not len(points):
        return None
    offsets = points - target
    squared = np.sum(offsets*offsets, axis=1)
    index = int(np.argmin(squared))
    return index if squared[index] <= distance*distance else None


def stars_near(image, point):
    """Detect candidates around a reference-grid click."""
    x, y = map(int, np.rint(point))
    if not (0 <= x < image.width and 0 <= y < image.height):
        return None, None
    left, top = max(0, x-18), max(0, y-18)
    region = np.s_[top:min(image.height, y+19), left:min(image.width, x+19)]
    data = image.rgb[region]
    if min(data.shape[:2]) < 9:
        return None, None
    catalog = detect_stars(Image(data, image.valid[region]), limit=48)
    catalog = replace(catalog, points=catalog.points + (left, top))
    return catalog, closest_star(catalog.points, point)


def stellar_selection(image, overrides=(), limit=STAR_LIMIT):
    """Match reference marks to detections and retain manually included faint stars."""
    catalog = detect_stars(image, limit=limit)
    decisions = np.zeros(len(catalog.points), np.int8)
    for record in overrides:
        index = closest_star(catalog.points, record['point'])
        if index is None and record['include']:
            nearby, chosen = stars_near(image, record['point'])
            if chosen is not None:
                index = len(catalog.points)
                arrays = {}
                for field in ('points', 'flux', 'size', 'elongation', 'saturated'):
                    arrays[field] = np.concatenate((getattr(catalog, field), getattr(nearby, field)[chosen:chosen+1]))
                catalog = replace(catalog, **arrays)
                decisions = np.append(decisions, np.int8(0))
        if index is not None:
            decisions[index] = 1 if record['include'] else -1
    return catalog, decisions


def stellar_protection(shape, sources):
    """Combine hard cores and tapered wings for one or more sets of stellar profiles."""
    protection = np.zeros(shape, 'f4')
    for points, sizes, width in sources:
        for (x, y), estimate in zip(points, sizes):
            size = max(.6, width, float(estimate))
            radius = int(np.ceil(4*size))
            left, right = max(0, int(x)-radius), min(shape[1], int(x)+radius+1)
            top, bottom = max(0, int(y)-radius), min(shape[0], int(y)+radius+1)
            yy, xx = np.ogrid[top:bottom, left:right]
            t = np.clip((4-np.hypot(xx-x, yy-y)/size) / 2.4, 0, 1)
            tile = protection[top:bottom, left:right]
            np.maximum(tile, t*t*(3-2*t), out=tile)
    return protection


def background_plane(pixels, basis, annulus):
    samples = pixels[annulus]
    design = basis[annulus]
    fit = np.linalg.lstsq(design, samples, rcond=None)[0]
    errors = luminance(samples - design @ fit)
    center = np.median(errors)
    noise = max(float(robust_sigma(errors, center)), 1.e-6)
    inliers = np.abs(errors-center) <= 3*noise
    if inliers.sum() < max(16, len(samples)*.65):
        return None, noise
    estimate = np.linalg.lstsq(design[inliers], samples[inliers], rcond=None)[0]
    return basis @ estimate, noise


def reduce_stars(image, amount, threshold, overrides, selection, job):
    """Contract a tapered measured signal in each reliable, isolated aperture."""
    if not amount:
        return image.rgb, None
    catalog, decisions = stellar_selection(image, overrides)
    choices = (((catalog.flux >= threshold) | (decisions > 0)) & (decisions >= 0) &
               ~catalog.saturated & (catalog.size >= .9) & (catalog.elongation <= 1.65))
    output, reduced = None, 0
    for index in np.flatnonzero(choices):
        job.check()
        point, width = catalog.points[index], catalog.size[index]
        x, y = map(int, np.rint(point))
        if selection is not None and selection[y, x] <= .01:
            continue
        support = max(3., width*3.45)
        radius = int(np.ceil(support+2.5))
        if x < radius or y < radius or x+radius >= image.width or y+radius >= image.height:
            continue
        separation = np.linalg.norm(catalog.points-point, axis=1)
        separation[index] = np.inf
        if np.any(separation < radius+1.8*catalog.size):
            continue
        region = np.s_[y-radius:y+radius+1, x-radius:x+radius+1]
        pixels, valid = image.rgb[region], image.valid[region]
        yy, xx = np.mgrid[y-radius:y+radius+1, x-radius:x+radius+1]
        relative = np.stack((xx-point[0], yy-point[1]), axis=-1)
        distance = np.linalg.norm(relative, axis=-1)
        inner = distance <= support
        annulus = (distance > support+.7) & (distance <= radius)
        if not valid[inner | annulus].all() or np.any(pixels[inner] >= .985):
            continue
        basis = np.dstack((np.ones(distance.shape), relative/radius))
        background, noise = background_plane(pixels, basis, annulus)
        if background is None:
            continue
        residual = pixels - background
        gray = luminance(residual)
        peak = float(np.max(gray[inner]))
        if peak < max(.004, 10*noise):
            continue
        taper = np.clip((support-distance)/max(1., width*.7), 0., 1.)
        weight = taper*np.clip((gray-2*noise)/(4*noise), 0., 1.)
        signal = np.asarray(np.maximum(residual, 0.)*weight[..., None], 'f4')
        factor = max(1.-.32*amount, .76/width)
        center = point - (x-radius, y-radius)
        compact, covered = sample(signal, center + relative/factor)
        compact = np.where(covered[..., None] & inner[..., None], compact, 0.)
        original_energy = np.sum(signal, axis=(0, 1), dtype='f8')
        new_energy = np.sum(compact, axis=(0, 1), dtype='f8')
        normalize = np.divide(original_energy, new_energy, out=np.ones(3), where=new_energy > 1.e-9)
        delta = compact*normalize.astype('f4') - signal
        delta[..., new_energy <= 1.e-9] = 0.
        # One shared headroom factor preserves per-channel flux and avoids
        # clipped cores. Limit a manual region mask to fully permitted pixels.
        if selection is not None and np.any((selection[region] < .02) & np.any(delta != 0, axis=-1)):
            continue
        headroom = np.divide(.985-pixels, delta, out=np.ones_like(delta), where=delta > 1.e-7)
        opacity = float(min(1., np.min(headroom)))
        if selection is not None:
            opacity *= float(selection[y, x])
        if opacity <= .001 or not np.any(np.abs(delta) > 1.e-7):
            continue
        if output is None:
            output = image.rgb.copy()
        output[region] += opacity*delta
        reduced += 1
    return (image.rgb if output is None else output), {
        'candidates': int(choices.sum()), 'reduced': reduced, 'excluded_by_user': int((decisions < 0).sum()),
    }


def mix_glow(rgb, valid, core_mask, signal, region, values, job):
    radius = max(1, round(values['glow_radius']))
    softness, amount = values['glow_softness'], values['glow']
    redistribution = values['glow_redistribution']
    conserving = redistribution == 1.
    protected = values['star_protection']
    output = np.empty_like(rgb)
    emitted = np.zeros(3)
    measured = np.zeros(3)
    for tile, outer, inner in tiled_regions(valid.shape, 2*radius, job):
        guard = 1 - protected*core_mask[outer]
        measured_source = signal[outer] if region is None else signal[outer]*region[outer][..., None]
        if not np.any(measured_source):
            output[tile] = 0. if conserving else rgb[tile]
            continue
        removal = measured_source*guard[..., None]*redistribution
        glow_source = measured_source*(1-redistribution) + removal
        covered = valid[outer]
        small = blur_valid(glow_source, covered, max(1, radius//2))[inner]
        wide = blur_valid(blur_valid(glow_source, covered, radius), covered, radius)[inner]
        halo = ((1-softness)*small + softness*wide)*guard[inner][..., None]
        if region is not None:
            halo *= region[tile][..., None]
        halo = np.where(valid[tile][..., None], halo/(1+np.maximum(rgb[tile], 0)), 0)
        if conserving:
            emitted += halo.sum(axis=(0, 1), dtype='f8')
            measured += removal[inner].sum(axis=(0, 1), dtype='f8')
            output[tile] = halo
        else:
            output[tile] = rgb[tile] + amount*(halo - removal[inner])
    if conserving:
        channels = emitted > 1.e-9
        gain = np.divide(measured, emitted, out=np.zeros(3), where=channels).astype('f4')
        for tile, _, _ in tiled_regions(valid.shape, 0, job):
            guard = 1 - protected*core_mask[tile]
            measured_source = signal[tile] if region is None else signal[tile]*region[tile][..., None]
            removal = measured_source*guard[..., None]
            output[tile] = rgb[tile] + amount*(output[tile]*gain - removal*channels)
    return output
