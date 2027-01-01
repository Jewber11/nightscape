"""Conservative red-excess estimate for broadband RGB sky masters."""
import numpy as np

from .core import ProcessingError, luminance
from .geometry import detect_stars
from .numerics import blur_valid, box, robust_sigma, tiled_regions
from .stellar import stellar_protection


NEUTRAL = np.array([.55, .45])


def continuum_fit(colors, *, reviewed):
    """Fit a bounded continuum with fallbacks for weak or correlated channel variation."""
    channel_mean = np.median(colors[:, 1:], axis=0)
    radius = np.ptp(np.quantile(colors[:, 1:], [.08, .92], axis=0), axis=0)
    scale = max(.004, .075 * float(np.mean(np.abs(channel_mean))))
    for model, basis in (('RGB', np.eye(2)), ('shared green-blue', NEUTRAL[:, None])):
        independent = basis.shape[1] == 2
        minimum = 6 if independent else 4
        variation = np.min(radius) if independent else np.max(radius)
        if len(colors) < minimum or variation < scale:
            continue
        inputs = (colors[:, 1:] - channel_mean) @ basis
        spread = np.maximum(np.max(np.abs(inputs), axis=0), scale)
        design = np.column_stack((inputs / spread, np.ones(len(inputs))))
        if np.linalg.cond(design) > 32:
            continue
        observed = colors[:, 0]
        chosen = np.ones(len(observed), bool)
        for _ in range(5):
            fit = np.linalg.lstsq(design[chosen], observed[chosen], rcond=None)[0]
            error = observed - design @ fit
            center = np.median(error[chosen])
            noise = max(.0004, float(robust_sigma(error[chosen], center)))
            keep = (error >= center-3.3*noise) & (error <= center+(3.3 if reviewed else 2.1)*noise)
            if keep.sum() < max(design.shape[1]+2, len(keep)*.45) or np.linalg.cond(design[keep]) > 32:
                break
            if np.array_equal(keep, chosen):
                break
            chosen = keep
        fit = np.linalg.lstsq(design[chosen], observed[chosen], rcond=None)[0]
        coefficients = basis @ (fit[:-1] / spread)
        if np.min(coefficients) >= -.025 and np.max(coefficients) <= 2.5 and .1 <= coefficients.sum() <= 3.2:
            coefficients = np.maximum(coefficients, 0.)
            intercept = np.median(observed[chosen] - colors[chosen, 1:] @ coefficients)
            return coefficients, float(intercept), model, int(chosen.sum())
    offset = float(np.median(colors[:, 0] - colors[:, 1:] @ NEUTRAL))
    return NEUTRAL, offset, 'offset only', len(colors)


def sample_continuum(image, protection, points):
    colors = []
    for x, y in points:
        x, y = int(round(x)), int(round(y))
        if not 5 <= x < image.width-5 or not 5 <= y < image.height-5:
            continue
        region = np.s_[y-5:y+6, x-5:x+6]
        pixels = image.rgb[region]
        valid = image.valid[region]
        use = valid & (protection[region] < .2) & (np.max(pixels, axis=-1) < .94)
        if valid.all() and use.sum() >= 78:
            colors.append(np.median(pixels[use], axis=0))
    return np.asarray(colors).reshape(-1, 3)


def estimate_red_nebula(image, values, points, job):
    if image.domain == 'stretched':
        raise ProcessingError('Red nebula enhancement needs broadband RGB before the display stretch.')
    job.check()
    stars = detect_stars(image, limit=500)
    sizes = stars.size
    point_like = stars.saturated.copy()
    if len(sizes):
        point_like |= sizes <= max(1.35, float(np.median(sizes))*1.23)
    protection = stellar_protection(image.shape, [(stars.points[point_like], sizes[point_like], 0.)])
    job.check()
    radius = int(round(values['red_scale']))
    stride = max(1, int(np.ceil(max(image.shape)/350)))
    region = np.s_[::stride, ::stride]
    sky = image.valid[region] & (protection[region] < .2)
    # Exclude skyline-adjacent, clipped and extremely bright pixels from continuum fits.
    margin = max(2, min(radius, 7))
    for dy, dx in ((-margin, 0), (margin, 0), (0, -margin), (0, margin)):
        ys = np.clip(np.arange(0, image.height, stride)+dy, 0, image.height-1)
        xs = np.clip(np.arange(0, image.width, stride)+dx, 0, image.width-1)
        sky &= image.valid[np.ix_(ys, xs)]
    pixels = image.rgb[region][sky]
    if len(pixels):
        light = luminance(pixels)
        low, high = np.quantile(light, [.08, .90])
        pixels = pixels[(light >= low) & (light <= high) & (np.max(pixels, axis=1) < .94)]
    manual = sample_continuum(image, protection, points)
    reviewed = len(manual) >= 4
    if reviewed:
        pixels = manual
    result = np.zeros(image.shape, 'f4')
    report = {'samples': len(pixels), 'review_points': len(points), 'accepted_review_points': len(manual),
              'input_domain': image.domain}
    if len(pixels) < (4 if reviewed else 64):
        return result, report | {'model': 'insufficient sky coverage', 'active_pixels': 0}

    gains, offset, model, inliers = continuum_fit(pixels, reviewed=reviewed)
    red, green, blue = np.moveaxis(image.rgb, 2, 0)
    residual = red - np.float32(gains[0])*green - np.float32(gains[1])*blue - np.float32(offset)
    context = image.valid & (protection < .25) & (red < .985)
    # Measure noise on a bounded set of native tiles so the estimate retains pixel-scale noise.
    noise_samples = []
    for y in np.unique(np.linspace(0, max(0, image.height-72), 6).astype(int)):
        for x in np.unique(np.linspace(0, max(0, image.width-72), 6).astype(int)):
            job.check()
            tile = np.s_[y:y+72, x:x+72]
            usable = context[tile]
            error = residual[tile] - blur_valid(residual[tile], usable, 2)
            inner = np.s_[2:-2, 2:-2]
            noise_samples.append(error[inner][usable[inner]])
    noise_pixels = np.concatenate(noise_samples)
    noise = float(robust_sigma(noise_pixels)) if len(noise_pixels) else 0.
    threshold = values['red_threshold'] + values['red_noise'] * noise
    for target, outer, inner in tiled_regions(image.shape, max(2, radius), job):
        observed = residual[outer]
        good = context[outer]
        fine = blur_valid(observed, good, max(1, radius//2))[inner]
        diffuse = blur_valid(observed, good, radius)[inner]
        filtered = .65*fine + .35*diffuse
        support = box(image.valid[outer].astype('f4'), max(2, radius))[inner]
        edge = np.clip((support-.94)/.055, 0., 1.)
        native = np.clip((residual[target]-.30*threshold) / max(.0005, .60*threshold), 0., 1.)
        keep = image.valid[target] & (red[target] < .985)
        protected = 1 - protection[target] * values['star_protection']
        result[target] = np.where(keep, np.maximum(filtered-threshold, 0.) * edge * native * protected, 0.)
    report.update(model=model, reviewed=reviewed, coefficients=gains.tolist(), intercept=offset,
                  continuum_inliers=inliers, noise_sigma=noise, cutoff=threshold,
                  active_pixels=int(np.count_nonzero(result)))
    return result, report
