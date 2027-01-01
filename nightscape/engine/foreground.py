"""Foreground focus fusion and radiometric exposure-bracket merging."""
from dataclasses import dataclass

import numpy as np

from .core import Image, ProcessingError, luminance
from .masks import draw_stroke
from .numerics import blur_valid, box, grid, robust_sigma


@dataclass
class Fusion:
    image: Image
    source_map: np.ndarray
    motion: np.ndarray
    sources: tuple[str, ...]
    coverage: np.ndarray


def align_sources(contributions, shape, job):
    height, width = shape
    rgb = np.zeros((len(contributions), height, width, 3), np.float32)
    valid = np.zeros((len(contributions), height, width), bool)
    for index, contributor in enumerate(contributions):
        job.report('Mapping foreground sources', index / len(contributions))
        for top in range(0, height, 64):
            job.check()
            points = grid(0, top, width, min(64, height-top))
            rgb[index, top:top+64], valid[index, top:top+64] = contributor.read(points)
    return rgb, valid


def neighborhood_score(rgb, valid):
    gray = luminance(rgb)
    residual = gray - blur_valid(gray, valid, 1)
    smooth = blur_valid(gray, valid, 2)
    detail = smooth - blur_valid(smooth, valid, 5)
    noise = max(float(robust_sigma(residual[::4, ::4][valid[::4, ::4]]))
                if valid[::4, ::4].any() else 0, .0004)
    measured = blur_valid(residual**2, valid, 2)
    sharpness = np.sqrt(np.maximum(measured - noise**2, 0)) + .5 * blur_valid(np.abs(detail), valid, 4)
    return np.where(valid, sharpness / np.sqrt(noise), 0)


def controls(shape, strokes, anchor, ids, reference, aliases=None):
    override = np.full(shape, -1, np.int16)
    lookup = aliases or {id_: index for index, id_ in enumerate(ids)}
    for stroke in strokes:
        if stroke.anchor != anchor:
            continue
        if stroke.label == 'motion':
            override[draw_stroke(shape, stroke)] = reference
        elif stroke.label == 'focus' and stroke.source in lookup:
            override[draw_stroke(shape, stroke)] = lookup[stroke.source]
        elif stroke.label == 'erase':
            override[draw_stroke(shape, stroke)] = -1
    return override


def focus_fuse(images, coordinates, strokes, groups, reference, job):
    ids = tuple(image.sources[0] for image in images)
    valid = np.array([image.valid for image in images])
    rgb = np.array([np.where(image.valid[..., None], image.rgb, 0) for image in images])
    scores, smooth = [], []
    for index, image in enumerate(images):
        job.report('Measuring focus confidence', index / len(images))
        scores.append(neighborhood_score(rgb[index], image.valid))
        smooth.append(blur_valid(luminance(rgb[index]), image.valid, 5))
    scores, smooth = np.asarray(scores), np.asarray(smooth)
    score_max = np.max(scores, axis=0)
    raw_winner = np.argmax(np.where(valid, scores, -1), axis=0)
    disagreement = np.max(np.where(valid, np.abs(smooth - smooth[reference]), 0), axis=0)
    motion = valid[reference] & (box((disagreement > (.037 + np.maximum(smooth[reference], 0) * .27)).astype('f4'), 2) > .16)
    aliases = {source: index for index, image in enumerate(images) for source in image.sources}
    override = controls(images[0].shape, strokes, coordinates.anchor, ids, reference, aliases)
    safe = np.maximum(0, override)
    override_valid = np.take_along_axis(valid, safe[None], axis=0)[0]
    hard = np.where((override >= 0) & override_valid, override, np.where(motion, reference, -1))
    rgb_out = np.zeros_like(rgb[0])
    fine_sum = np.zeros(images[0].shape, 'f4')
    coarse_sum = fine_sum.copy()
    fine_out, coarse_out = rgb_out.copy(), rgb_out.copy()
    for index in range(len(images)):
        job.check()
        winner = (raw_winner == index) & valid[index]
        ratio = scores[index] / np.maximum(score_max, 1.e-8)
        fine = np.where(valid[index], box(winner.astype('f4'), 2) * (.2 + .8 * ratio**5), 0)
        coarse = np.where(valid[index], box(winner.astype('f4'), 6), 0)
        base = blur_valid(rgb[index], valid[index], 3)
        fine_out += fine[..., None] * (rgb[index] - base)
        coarse_out += coarse[..., None] * base
        fine_sum += fine
        coarse_sum += coarse
    rgb_out = fine_out / np.maximum(fine_sum[..., None], 1.e-8) + coarse_out / np.maximum(coarse_sum[..., None], 1.e-8)
    chosen = np.where(hard >= 0, hard, raw_winner).astype('i2')
    forced = np.take_along_axis(rgb, chosen[None, ..., None], axis=0)[0]
    any_valid = valid.any(axis=0)
    rgb_out = np.where(((hard >= 0) | (fine_sum <= 1.e-8) | (coarse_sum <= 1.e-8))[..., None], forced, rgb_out)
    image = Image(rgb_out, any_valid, coordinates, tuple(source for image in images for source in image.sources),
                  {'focus_groups': list(groups), 'focus_sources': list(ids), 'motion_pixels': int(motion.sum())})
    return Fusion(image, np.where(any_valid, chosen, -1), motion, ids, valid.sum(axis=0).astype('u2'))


def hdr_merge(rgb, valid, exposure, coordinates, ids, strokes, reference, exposure_fusion=False):
    exposure = np.asarray(exposure, dtype='f4')
    if not np.isfinite(exposure).all() or np.any(exposure <= 0) or len(np.unique(exposure)) < 2:
        raise ProcessingError('Exposure brackets require at least two distinct positive exposure times.')
    relative = exposure / exposure[reference]
    radiance = rgb / relative[:, None, None, None]
    brightest = np.max(rgb, axis=3)
    darkness = np.maximum(luminance(rgb), 0.)
    usable = valid & (brightest < .985)
    weight = np.where(usable, np.minimum(darkness * 13, 1) * np.clip((.985 - brightest) * 4, 0, 1), 0)
    if exposure_fusion:
        weight *= np.exp(-((darkness - .37) / .32)**2)
    reference_gray = luminance(radiance[reference])
    max_disagreement = np.max(np.where(usable, np.abs(luminance(radiance) - reference_gray), 0), axis=0)
    motion = usable[reference] & (box((max_disagreement > (.018 + np.maximum(reference_gray, 0) * .17)).astype('f4'), 2) > .16)
    total = weight.sum(axis=0)
    source_map = np.argmax(weight, axis=0)
    override = controls(valid.shape[1:], strokes, coordinates.anchor, ids, reference)
    eligible = usable.any(axis=0)
    raw = rgb if exposure_fusion else radiance
    merged = np.sum(np.where(usable[..., None], raw, 0) * weight[..., None], axis=0) / np.maximum(total[..., None], 1.e-10)
    fallback = np.argmax(np.where(usable, -relative[:, None, None], -np.inf), axis=0)
    chosen = np.where(total > 0, source_map, fallback)
    chosen = np.where(motion, reference, chosen)
    safe = np.maximum(0, override)
    allowed = np.take_along_axis(usable, safe[None], axis=0)[0]
    forced = (override >= 0) & allowed
    chosen = np.where(forced, override, chosen)
    held = np.take_along_axis(raw, chosen[None, ..., None], axis=0)[0]
    merged = np.where((motion | forced | (total <= 0))[..., None], held, merged)
    if exposure_fusion:
        # Well-exposedness-weighted display rendering with explicit nonlinear tone mapping.
        merged = np.maximum(merged, 0) / (.55 + np.maximum(merged, 0))
    image = Image(merged, eligible, coordinates, ids, {'exposures': exposure.tolist(),
                  'motion_pixels': int(motion.sum()), 'clipped_uncovered': int((valid.any(axis=0) & ~eligible).sum())},
                  domain='stretched' if exposure_fusion else 'linear')
    return Fusion(image, np.where(eligible, chosen, -1).astype('i2'), motion, ids, usable.sum(axis=0).astype('u2'))
