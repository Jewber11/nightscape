"""Editable source segmentation and separate composition alpha."""
from dataclasses import dataclass

import numpy as np
from PIL import Image as Pillow, ImageDraw

from .core import Image, ProcessingError, luminance
from .geometry import detect_stars
from .numerics import blur_valid, box, grid, sample, tiled_regions


TRAIL_LABELS = {'trail-keep': 1, 'trail-reject': -1}
TRAIL_STROKES = (*TRAIL_LABELS, 'trail-erase')


@dataclass
class Selection:
    sky: np.ndarray
    alpha: np.ndarray
    uncertain: np.ndarray
    confidence: str
    matte_pixels: int = 0


def draw_stroke(shape, stroke):
    height, width = shape
    stencil = Pillow.new('1', (width, height))
    draw = ImageDraw.Draw(stencil)
    points = [tuple(point) for point in stroke.points]
    if stroke.shape == 'polygon' and len(points) >= 3:
        draw.polygon(points, fill=1)
    else:
        r = stroke.radius
        if len(points) > 1:
            draw.line(points, fill=1, width=max(1, int(2 * r + 1)), joint='curve')
        for x, y in points:
            draw.ellipse((x-r, y-r, x+r, y+r), fill=1)
    return np.asarray(stencil, dtype=bool)


def corrections(shape, strokes, anchor, kinds, erase='erase'):
    labels = np.zeros(shape, np.int8)
    for stroke in strokes:
        if stroke.anchor == anchor and stroke.label in (*kinds, erase):
            marks = draw_stroke(shape, stroke)
            labels[marks] = kinds.get(stroke.label, 0)
    return labels


def trail_marks(shape, strokes, anchor):
    if not any(stroke.anchor == anchor and stroke.label in TRAIL_STROKES for stroke in strokes):
        return None
    return corrections(shape, strokes, anchor, TRAIL_LABELS, erase='trail-erase')



def detail_refinement(proxy, valid, horizon, stars, step):
    """Refine the skyline in a trimap while allowing gaps and detached branches."""
    h, w = valid.shape
    scaled = horizon / step
    yy = np.arange(h)[:, None]
    distance = yy - scaled[None, :]
    width = min(24., max(6., h*.10))
    trimap = (np.abs(distance) < width) & valid
    if not trimap.any():
        return distance < 0
    gray = np.log1p(24*np.maximum(luminance(proxy), 0))
    clean = np.maximum(proxy, 0)
    rg = np.log((clean[..., 0]+.008)/(clean[..., 1]+.008))
    bg = np.log((clean[..., 2]+.008)/(clean[..., 1]+.008))
    texture = box(np.abs(gray-box(gray, 1)), 2)
    features = np.stack((gray, rg*.65, bg*.65, texture*2.), axis=2)
    xx = np.arange(w)
    offsets = np.linspace(width*.63, width*1.54, 13)
    above = np.clip(np.rint(scaled[None, :] - offsets[:, None]).astype(int), 0, h-1)
    below = np.clip(np.rint(scaled[None, :] + offsets[:, None]).astype(int), 0, h-1)
    examples = np.r_[features[above, xx], features[below, xx]]
    means = [np.median(features[locations, xx], axis=0) for locations in (above, below)]
    means = [box(mean[None], min(7, w//4))[0] for mean in means]
    deviations = np.median(np.abs(examples - np.median(examples, axis=0)), axis=(0, 1))
    deviations = np.maximum(deviations * 1.4826, [.075, .07, .075, .045])
    evidence = np.stack([(features - mean[None]) / deviations for mean in means])
    distances = np.minimum(np.abs(evidence), 3.1).sum(axis=3)
    separation = np.clip(np.linalg.norm((means[0]-means[1])/deviations, axis=1) / 3.3, 0, 1.)
    unary = np.clip((distances[1] - distances[0])*.65, -3.2, 3.2) * separation[None, :]
    prior = -distance / (width*.58)
    stars_guard = np.zeros((h, w), bool)
    for x, y in stars.points[~stars.saturated]:
        x, y = round(x), round(y)
        if 0 <= y < h and 0 <= x < w and abs(distance[y, x]) < width:
            if texture[y, x] < .22:
                stars_guard[y, x] = True
    conditions = [(axis, direction) for axis in (0, 1) for direction in (-1, 1)]
    neighbors = []
    for axis, direction in conditions:
        variation = np.abs(gray - np.roll(gray, direction, axis=axis))
        weight = .35 + .65*np.exp(-variation*8)
        boundary = [slice(None), slice(None)]
        boundary[axis] = 0 if direction > 0 else -1
        weight[tuple(boundary)] = 0
        neighbors.append((axis, direction, weight))
    fixed = distance < 0
    classification = np.where(fixed, 1., -1.)
    for _ in range(8):
        agreement = np.zeros((h, w), 'f4')
        for axis, direction, weight in neighbors:
            agreement += weight*np.roll(classification, direction, axis=axis)
        classified = np.tanh((unary + prior + .42*agreement + stars_guard*1.2)*1.05)
        classification = np.where(trimap, classified, np.where(fixed, 1., -1.))
    return classification >= 0

def automatic_sky(image, job=None):
    """Estimate a skyline using image edges, sky texture and detected-star evidence."""
    h, w = image.shape
    step = max(1, int(np.ceil(max(h, w) / 440)))
    proxy = image.rgb[::step, ::step].copy()
    valid = image.valid[::step, ::step]
    scaled = blur_valid(luminance(proxy), valid, 1)
    sh, sw = scaled.shape
    if min(sh, sw) < 12 or not valid.any():
        return np.ones(image.shape, bool), 'Review · insufficient scene detail'
    smooth = box(scaled, 2)
    texture = box(np.abs(scaled - smooth), 3)
    stars = detect_stars(Image(proxy, valid), limit=90)
    star_count = np.zeros(sh, dtype=np.float32)
    if len(stars.points):
        yy = np.clip(np.rint(stars.points[:, 1]).astype(int), 0, sh-1)
        np.add.at(star_count, yy, 1)
    grad = np.abs(np.gradient(smooth, axis=0))
    scale = max(float(np.quantile(grad[valid], .85)), 1.e-6)
    max_row = sh - 7
    min_row = max(7, int(sh * .12))
    values = .48 * np.minimum(grad / scale, 7)
    above, below = np.roll(smooth, 3, axis=0), np.roll(smooth, -3, axis=0)
    difference = above - below
    values += .36 * np.minimum(np.abs(difference) / (5 * scale), 5)
    values += .35 * np.minimum(np.maximum(difference, 0) / (5 * scale), 8)
    chroma = [box(np.log((np.maximum(proxy[..., channel], 0) + .006) /
                         (np.maximum(proxy[..., 1], 0) + .006)), 2) for channel in (0, 2)]
    chroma_edge = sum(np.abs(np.roll(component, 3, axis=0) - np.roll(component, -3, axis=0)) for component in chroma)
    values += .67 * np.minimum(chroma_edge * 3., 2.5)
    above = np.cumsum(star_count)
    if star_count.sum() >= 6:
        values -= (2.2 * (1 - above / max(above[-1], 1)))[:, None]
    median_top = np.median(texture[:max(3, sh//3)])
    values += .32 * np.tanh((np.roll(texture, -4, axis=0) - np.roll(texture, 4, axis=0)) /
                            max(float(median_top), 1.e-6))
    values -= .48 * np.arange(sh)[:, None] / sh
    values[~valid] -= 3
    values[:min_row] = values[max_row+1:] = -1.e6
    moves = np.arange(-5, 6)
    rows = np.arange(sh)
    candidates = np.clip(rows[:, None] + moves, 0, sh - 1)
    cost = np.abs(moves) * .27
    scores = values[:, 0]
    previous = np.empty((sh, sw), dtype=np.int32)
    for x in range(1, sw):
        options = scores[candidates] - cost
        pick = np.argmax(options, axis=1)
        previous[:, x] = candidates[rows, pick]
        scores = values[:, x] + options[rows, pick]
    horizon = np.empty(sw)
    row = int(np.argmax(scores))
    for x in range(sw - 1, -1, -1):
        horizon[x] = row * step
        if x:
            row = previous[row, x]
    evidence = np.median(grad[np.clip(np.rint(horizon / step).astype(int), 0, sh-1), np.arange(sw)])
    scene_range = float(np.quantile(scaled[valid], .9) - np.quantile(scaled[valid], .1))
    if evidence < max(scale * .42, scene_range * .009):
        return np.ones(image.shape, bool), 'Review · no consistent skyline found'
    boundary = np.interp(np.arange(w), np.arange(sw) * step, horizon)
    sky = np.arange(h)[:, None] < boundary
    refined = detail_refinement(proxy, valid, horizon, stars, step)
    rows = np.minimum(np.rint(np.arange(h)/step).astype(int), sh-1)
    cols = np.minimum(np.rint(np.arange(w)/step).astype(int), sw-1)
    refined_rows = refined[rows[:, None], cols]
    sky = np.where(np.abs(np.arange(h)[:, None]-boundary) < 25*step, refined_rows, sky)
    if step > 1:
        sky = refine_decoded_sky(image, sky, step, job)
    return sky, 'Review · automatic skyline estimate'


def local_opacity(colors, valid, sky, radius, inset, minimum_contrast):
    """Fit the observed RGB to the nearby foreground–sky color segment."""
    neighborhood = box(sky.astype('f4'), inset)
    samples = [valid & (neighborhood > .999), valid & (neighborhood < .001)]
    means, weights = [], []
    for core in samples:
        weight = box(core.astype('f4'), radius)
        pixels = box(np.where(core[..., None], colors, 0.), radius)
        means.append(pixels / np.maximum(weight[..., None], 1.e-6))
        weights.append(weight)
    direction = means[0] - means[1]
    observed = colors - means[1]
    energy = np.sum(direction*direction, axis=-1)
    fraction = np.sum(observed*direction, axis=-1) / np.maximum(energy, 1.e-12)
    departure = observed - fraction[..., None]*direction
    coherent = np.sum(departure*departure, axis=-1) <= .12*energy
    reliable = (valid & coherent & (weights[0] > .025) & (weights[1] > .025) &
                (energy > minimum_contrast**2) & (fraction >= -.24) & (fraction <= 1.24))
    return fraction, reliable


def refine_decoded_sky(image, sky, step, job=None):
    """Recover narrow terrain and sky openings lost during the proxy skyline pass."""
    radius, inset = max(8, 4*step), max(1, step//2)
    refined = sky.copy()
    for output, context, inner in tiled_regions(image.shape, radius+inset, job):
        hard = sky[context]
        if not hard.any() or hard.all():
            continue
        colors = np.log1p(32*np.maximum(image.rgb[context], 0))
        fraction, reliable = local_opacity(colors, image.valid[context], hard, radius, inset, .07)
        # Require decisive local color support before overriding the coarse prior.
        refined[output] = np.where((reliable & (fraction > .67))[inner], True,
                                   np.where((reliable & (fraction < .33))[inner], False, hard[inner]))
    return refined


def guide_seeds(image, base, labels, job=None):
    """Propagate seed evidence through nearby pixels with similar linear luminance."""
    rows = np.flatnonzero(np.any(labels, axis=1))
    if not len(rows):
        return base
    cols = np.flatnonzero(np.any(labels, axis=0))
    reach = 14
    height, width = base.shape
    roi = np.s_[max(0, rows[0]-reach):min(height, rows[-1]+reach+1),
                max(0, cols[0]-reach):min(width, cols[-1]+reach+1)]
    out = base.copy()
    colors, covered, seeds, target = image.rgb[roi], image.valid[roi], labels[roi], out[roi]
    for output, context, inner in tiled_regions(target.shape, reach, job):
        source, valid = seeds[context], covered[context]
        marked = (source != 0) & valid
        if not marked.any():
            continue
        gray = np.log1p(np.maximum(luminance(colors[context]), 0) * 24)
        evidence = np.where(marked, source, 0).astype('f4')
        influence = marked.astype('f4')
        neighbors = []
        for axis in (0, 1):
            for direction in (-1, 1):
                weight = np.where(valid, np.exp(-8*np.abs(gray - np.roll(gray, direction, axis))), 0.)
                boundary = [slice(None), slice(None)]
                boundary[axis] = 0 if direction > 0 else -1
                weight[tuple(boundary)] = 0
                neighbors.append((axis, direction, weight))
        for _ in range(reach):
            neighbor_evidence = np.zeros_like(evidence)
            neighbor_weight = np.zeros_like(influence)
            for axis, direction, weight in neighbors:
                contribution = weight * np.roll(influence, direction, axis)
                neighbor_evidence += contribution * np.roll(evidence, direction, axis)
                neighbor_weight += contribution
            evidence = np.where(marked, source, neighbor_evidence / np.maximum(neighbor_weight, 1.e-8))
            influence = np.where(marked, 1., np.minimum(neighbor_weight * .31, 1.))
        target[output] = np.where(influence[inner] > .095, evidence[inner] > 0, target[output])
    return out


def make_selection(image, anchor, strokes, recipe, *, initial=None, precomputed=None, with_alpha=True, imported=None,
                   job=None):
    if imported is not None:
        base, confidence = imported >= .5, 'Imported sky mask · editable in decoded coordinates'
    elif initial is not None:
        base, confidence = initial
    elif recipe.automatic_mask:
        base, confidence = precomputed if precomputed is not None else automatic_sky(image, job)
    else:
        base, confidence = np.ones(image.shape, bool), 'Manual selection'
    labels = corrections(image.shape, strokes, anchor, {'sky': 1, 'ground': -1})
    if recipe.invert_mask:
        base = ~base
    if labels.any():
        base = guide_seeds(image, base, labels, job)
        base = np.where(labels != 0, labels > 0, base)
    base = base & image.valid
    matte = recipe.matte_edges and imported is None and image.domain == 'linear' and not recipe.edge_shift
    result = selection_alpha(image, base, confidence, recipe.feather, recipe.edge_shift, with_alpha=with_alpha,
                             matte=matte, seed_labels=labels, job=job)
    if imported is not None and with_alpha and not recipe.edge_shift and not recipe.feather:
        alpha = 1-imported if recipe.invert_mask else imported
        result.alpha = np.where(labels != 0, result.alpha, np.where(image.valid, alpha, 0))
    return result


def selection_alpha(image, hard, confidence, feather, edge_shift, *, with_alpha=True, matte=False,
                    seed_labels=None, job=None):
    boundary_radius = max(1, int(abs(edge_shift)) + 1)
    if edge_shift:
        neighborhood = box(hard.astype('f4'), boundary_radius)
        proportion = min(.49, abs(edge_shift) / (2 * boundary_radius + 1))
        hard = (neighborhood >= .5 - np.sign(edge_shift) * proportion) & image.valid
    if not with_alpha:
        return Selection(hard, np.empty((0, 0), 'f4'), np.empty((0, 0), bool), confidence)
    radius = max(1, int(round(feather)))
    matte_radius = max(4, 2*radius)
    inset = min(2, radius)
    halo = max(2*radius, matte_radius+inset if matte else 0)
    alpha, uncertain = hard.astype('f4'), np.zeros(hard.shape, bool)
    matte_pixels = 0
    for output, context, inner in tiled_regions(image.shape, halo, job):
        sky = hard[context]
        if not sky.any() or sky.all():
            continue
        nearby = box(sky.astype('f4'), max(1, int(feather)))
        uncertain[output] = ((nearby > .02) & (nearby < .98))[inner]
        if feather <= 0:
            continue
        colors, valid = image.rgb[context], image.valid[context]
        gray = luminance(colors)
        window_mean = blur_valid(gray, valid, radius)
        mean_mask = blur_valid(sky.astype('f4'), valid, radius)
        window_var = blur_valid(gray*gray, valid, radius) - window_mean**2
        covariance = blur_valid(gray*sky, valid, radius) - window_mean*mean_mask
        slope = covariance / (np.maximum(window_var, 0) + .000055)
        intercept = mean_mask - slope*window_mean
        guided = np.clip(box(slope, radius)*gray + box(intercept, radius), 0, 1)
        guided = np.where(mean_mask <= 1.e-6, 0, np.where(mean_mask >= 1 - 1.e-6, 1, guided))
        if matte:
            opacity, reliable = local_opacity(colors, valid, sky, matte_radius, inset, .006)
            measured = reliable & (mean_mask > 1.e-6) & (mean_mask < 1 - 1.e-6)
            if seed_labels is not None:
                measured &= seed_labels[context] == 0
            matte_pixels += int(measured[inner].sum())
            guided = np.where(measured, np.clip(opacity, 0, 1), guided)
        alpha[output] = np.where(valid, guided, 0.)[inner]
    return Selection(hard, alpha, uncertain, confidence, matte_pixels)


def propagate(mask, shape, mapping, job):
    """Propagate ground-reference segmentation to a decoded source. No sky warp is used."""
    if mapping.is_identity and shape == mask.shape:
        return mask, np.ones(shape, dtype=bool)
    h, w = shape
    output, coverage = np.empty(shape, bool), np.empty(shape, bool)
    for y in range(0, h, 64):
        job.check()
        points = mapping.map(grid(0, y, w, min(64, h-y)))
        output[y:y+64], coverage[y:y+64] = sample(mask, points, nearest=True)
    return output, coverage


def read_mask(path, expected_shape):
    """Read a straight, normalized grayscale PNG selection without display conversion."""
    try:
        with Pillow.open(path) as image:
            if image.format != 'PNG' or (image.height, image.width) != expected_shape:
                raise ProcessingError('Choose a PNG sky mask matching the oriented source dimensions.')
            if image.mode in ('I;16', 'I;16B', 'I;16L'):
                return np.asarray(image, 'f4') / 65535
            if image.mode in ('1', 'L'):
                return np.asarray(image.convert('L'), 'f4') / 255
            if image.mode == 'LA':
                pixels = np.asarray(image, 'f4') / 255
                return pixels[..., 0] * pixels[..., 1]
            raise ProcessingError('PNG sky masks must be grayscale or grayscale with alpha.')
    except (OSError, Pillow.DecompressionBombError) as exc:
        raise ProcessingError(f'Could not load the sky mask: {exc}') from exc


def project_mask(root, record, shape):
    if not record:
        return None
    from .project import fingerprint, validate_asset_name

    name = record.get('file', '')
    validate_asset_name(name)
    if root is None or not name.startswith('sky-mask-'):
        raise ProcessingError('Cannot locate the saved anchored PNG sky mask.')
    path = root / 'assets' / name
    if path.is_symlink() or fingerprint(path)['sha256'] != record.get('sha256'):
        raise ProcessingError('The anchored PNG mask has changed or moved.')
    return read_mask(path, shape)
