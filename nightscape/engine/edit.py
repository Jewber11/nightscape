"""Domain-aware, reversible photographic and astronomical rendering."""
from dataclasses import dataclass, replace

import numpy as np

from .core import Coordinates, Image, ProcessingError, luminance
from .geometry import detect_stars
from .ha import measure_ha
from .numerics import blur_valid, box, grid, robust_sigma, sample
from .red_nebula import estimate_red_nebula
from .stellar import mix_glow, reduce_stars, stellar_selection


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x*x*(3 - 2*x)


def curve(values, nodes):
    """Shape-preserving cubic interpolation with tangential extrapolation."""
    x, y = np.asarray(nodes, 'f8').T
    step = np.diff(x)
    slope = np.diff(y) / step
    tangent = np.empty(len(x))
    tangent[0], tangent[-1] = slope[0], slope[-1]
    for index in range(1, len(x) - 1):
        a, b = slope[index-1:index+1]
        if a * b > 0:
            w1, w2 = 2 * step[index] + step[index-1], step[index] + 2 * step[index-1]
            tangent[index] = (w1 + w2) / (w1/a + w2/b)
        else:
            tangent[index] = 0
    interval = np.clip(np.searchsorted(x, values) - 1, 0, len(x) - 2)
    t = np.clip((values - x[interval]) / step[interval], 0, 1)
    out = ((2*t**3 - 3*t*t + 1) * y[interval] + (t**3 - 2*t*t + t) * tangent[interval] * step[interval] +
           (-2*t**3 + 3*t*t) * y[interval+1] + (t**3 - t*t) * tangent[interval+1] * step[interval])
    out += np.minimum(values - x[0], 0) * tangent[0] + np.maximum(values - x[-1], 0) * tangent[-1]
    return out.astype('f4')


def gradient_model(image, points):
    if image.domain != 'linear':
        raise ProcessingError('Gradient measurements require an unstretched linear sky master.')
    xy, samples = [], []
    for x, y in points:
        x, y = int(round(x)), int(round(y))
        if not 0 <= x < image.width or not 0 <= y < image.height:
            continue
        region = np.s_[max(0, y-5):y+6, max(0, x-5):x+6]
        valid = image.valid[region]
        if valid.mean() < .85:
            continue
        pixels = image.rgb[region][valid]
        value = luminance(pixels)
        cut = float(np.quantile(value, .72))
        samples.append(np.median(pixels[value <= cut], axis=0))
        xy.append((2*x/max(1, image.width-1)-1, 2*y/max(1, image.height-1)-1))
    if len(samples) < 4:
        raise ProcessingError('Place at least four separated gradient samples on valid, unobstructed sky.')
    matrix = np.c_[np.ones(len(xy)), xy]
    if np.linalg.cond(matrix) > 35:
        raise ProcessingError('Gradient samples need two-dimensional coverage across the sky.')
    samples = np.asarray(samples)
    chosen = np.ones(len(xy), bool)
    for _ in range(3):
        fit = np.linalg.lstsq(matrix[chosen], samples[chosen], rcond=None)[0]
        residual = np.linalg.norm(matrix @ fit - samples, axis=1)
        keep = residual < np.median(residual) + max(.0001, 3 * robust_sigma(residual))
        if keep.sum() >= 4 and np.linalg.cond(matrix[keep]) < 35:
            chosen = keep
    y, x = np.ogrid[-1:1:complex(image.height), -1:1:complex(image.width)]
    return (x[..., None] * fit[1] + y[..., None] * fit[2]).astype('f4')


def star_signal(image, threshold=0., overrides=()):
    if overrides:
        stars, decisions = stellar_selection(image, overrides, limit=500)
    else:
        stars = detect_stars(image, limit=500)
        decisions = np.zeros(len(stars.points), np.int8)
    mask = np.zeros(image.shape, dtype=np.float32)
    for (x, y), size, flux, decision in zip(stars.points, stars.size, stars.flux, decisions):
        if decision < 0 or decision == 0 and flux < threshold:
            continue
        radius = min(10, max(2, int(np.ceil(size * 3))))
        left, right = max(0, int(x)-radius), min(image.width, int(x)+radius+1)
        top, bottom = max(0, int(y)-radius), min(image.height, int(y)+radius+1)
        yy, xx = np.ogrid[top:bottom, left:right]
        influence = np.exp(-((xx-x)**2 + (yy-y)**2) / (2 * max(.55, size)**2))
        target = mask[top:bottom, left:right]
        np.maximum(target, influence, out=target)
    mask *= image.valid
    baseline = blur_valid(image.rgb, image.valid, 6)
    measured = np.maximum(image.rgb - baseline, 0) * mask[..., None]
    return mask, np.where(image.valid[..., None], measured, 0)


def ha_signal_view(image, ha, values, job, *, measurement=None):
    if ha is None:
        raise ProcessingError('Assign a narrowband Ha source and stack it before inspecting its signal.')
    measured = measurement or measure_ha(image, ha, job)
    residual = measured.signal(values['ha_continuum'])
    positive = np.maximum(residual, 0.)
    negative = np.maximum(-residual, 0.)
    output = np.stack([positive*3, positive*.7, negative*3], axis=2)
    diagnostics = measured.report | {'continuum_multiplier': values['ha_continuum']}
    return replace(image, rgb=output, valid=measured.valid, metadata=diagnostics, domain='stretched')


def working_sky_rgb(image, recipe):
    rgb = image.rgb
    if image.domain != 'linear' and (recipe.gradient_samples or recipe.color_gains != [1., 1., 1.]):
        raise ProcessingError('Measured color and gradient correction require an unstretched linear sky.')
    if recipe.gradient_samples:
        rgb = rgb - gradient_model(image, recipe.gradient_samples)
    if recipe.color_gains != [1., 1., 1.]:
        rgb = rgb * np.asarray(recipe.color_gains, dtype='f4')
    return rgb


def red_nebula_mask(image, values, points, selection, job):
    strength, report = estimate_red_nebula(image, values, points, job)
    if selection is not None:
        strength *= selection
    active = int(np.count_nonzero(strength))
    fraction = active / max(1, int(image.valid.sum()))
    # Widespread disagreement with the model is usually a color balance or sky-color problem.
    guard = 1. if report.get('reviewed') else float(np.clip((.58-fraction)/.33, 0., 1.))**2
    if guard < 1.:
        strength *= guard
    report.update(candidate_sky_fraction=fraction, automatic_strength=guard, active_pixels=active if guard else 0)
    return strength, report


def red_nebula_view(image, recipe, job):
    photo = replace(image, rgb=working_sky_rgb(image, recipe))
    points = recipe.red_samples.get(image.coordinates.anchor, ())
    selection = local_mask(image, recipe.local_masks.get('Sky', []))
    proxy, report = red_nebula_mask(photo, recipe.values('Sky'), points, selection, job)
    output = np.repeat((proxy*4)[..., None], 3, axis=2)
    return replace(image, rgb=output, metadata={'scalar': 'red-emission', 'red_nebula': report}, domain='stretched')


def astronomical(image, values, recipe, stars_values, ha, job, *, measurement=None):
    if image.domain != 'linear' and values['ha_amount']:
        raise ProcessingError('Measured Ha requires an unstretched linear sky.')
    rgb, sources = working_sky_rgb(image, recipe), image.sources
    mask, signal, metadata = None, None, {}
    if stars_values['glow']:
        job.check()
        mask, signal = star_signal(replace(image, rgb=rgb))
    selection = None
    if values['red_emission'] or values['ha_amount']:
        selection = local_mask(image, recipe.local_masks.get('Sky', []))
    if values['red_emission']:
        points = recipe.red_samples.get(image.coordinates.anchor, ())
        red_strength, metadata['red_nebula'] = red_nebula_mask(replace(image, rgb=rgb), values, points, selection, job)
    if values['ha_amount']:
        if ha is None:
            raise ProcessingError('Assign a genuine narrowband exposure the Narrowband Ha role and supply its filter identity.')
        measured = measurement or measure_ha(image, ha, job)
        residual = np.maximum(measured.signal(values['ha_continuum']), 0.)
        addition = residual * (1 - measured.protection * values['star_protection']) * values['ha_amount']
        if selection is not None:
            addition *= selection
        addition /= 1 + np.abs(addition) + np.maximum(luminance(rgb), 0)*values['ha_headroom']
        mix = np.array([1., values['ha_luminance'], values['ha_luminance']], 'f4')
        rgb = rgb + addition[..., None] * mix * np.asarray(recipe.color_gains, dtype='f4')
        metadata['ha_measurement'] = measured.report | {'continuum_multiplier': values['ha_continuum']}
        sources = tuple(dict.fromkeys(sources + ha.sources))
    if values['red_emission']:
        amount = red_strength * values['red_emission']
        amount /= 1 + np.maximum(rgb[..., 0], 0) + amount
        rgb = rgb.copy()
        rgb[..., 0] += amount
    overrides = recipe.star_overrides.get(image.coordinates.anchor, ())
    region = local_mask(image, recipe.local_masks.get('Stars', [])) if stars_values['star_reduction'] or stars_values['glow'] else None
    if stars_values['star_reduction']:
        rgb, reduction = reduce_stars(replace(image, rgb=rgb), stars_values['star_reduction'],
                                     stars_values['reduction_threshold'], overrides, region, job)
        metadata['star_reduction'] = reduction
        if reduction['reduced']:
            mask = signal = None
    if stars_values['glow']:
        job.check()
        working = replace(image, rgb=rgb)
        if mask is None:
            mask, signal = star_signal(working)
        _, eligible = star_signal(working, stars_values['glow_threshold'], overrides)
        rgb = mix_glow(rgb, image.valid, mask, eligible, region, stars_values, job)
    return replace(image, rgb=rgb, sources=sources, metadata=image.metadata | metadata), mask, signal


def hsl_components(rgb):
    # Use a positive working fork for hue finding; carry the original luminance separately.
    positive = np.maximum(rgb, 0)
    maximum, minimum = np.max(positive, axis=2), np.min(positive, axis=2)
    chroma = maximum - minimum
    divisor = np.maximum(chroma, 1.e-8)
    red, green, blue = np.moveaxis(positive, -1, 0)
    hue = np.where(maximum == red, (green-blue)/divisor,
                   np.where(maximum == green, (blue-red)/divisor+2, (red-green)/divisor+4))/6
    return hue % 1, np.divide(chroma, np.maximum(maximum, 1.e-6)), luminance(rgb)


def rotate_chroma(rgb, degrees, saturation=1., value=0.):
    gray = luminance(rgb)
    # Rotate a chroma vector around the achromatic axis, restoring linear luminance.
    phase = np.deg2rad(degrees)
    channel_mean = np.mean(rgb, axis=2)
    chroma = rgb - channel_mean[..., None]
    perpendicular = (np.roll(chroma, 1, axis=2) - np.roll(chroma, -1, axis=2)) / np.sqrt(3)
    rotated = ((chroma * np.cos(phase)[..., None] + perpendicular * np.sin(phase)[..., None]) *
               np.asarray(saturation)[..., None])
    return rotated + (gray * np.exp2(value) - luminance(rotated))[..., None]


def hsl_mixer(rgb, bands, global_hue):
    if global_hue or bands and np.any(bands):
        hue, _, _ = hsl_components(rgb)
        controls = np.asarray(bands if bands else np.zeros((6, 3)), 'f4')
        position = hue * 6
        left = np.floor(position).astype(np.intp) % 6
        right = (left + 1) % 6
        weight = (position - np.floor(position))[..., None]
        amount = controls[left] * (1-weight) + controls[right] * weight
        return rotate_chroma(rgb, amount[..., 0]*60 + global_hue, np.maximum(0, 1+amount[..., 1]), amount[..., 2])
    return rgb


def local_mask(image, settings):
    output = None
    for mask in settings:
        if mask.get('anchor') != image.coordinates.anchor or mask.get('space', image.coordinates.space) != image.coordinates.space:
            raise ProcessingError('An edit mask belongs to a different reference canvas. Restore that reference or reset the mask.')
        kind, params = mask['kind'], mask['values']
        if kind == 'Brush':
            from .masks import draw_stroke
            from .project import Stroke
            scale = image.metadata.get('preview_scale', 1)
            points = [[(x+.5)/scale-.5, (y+.5)/scale-.5] for x, y in mask['points']]
            radius = params[0]/scale
            hard = draw_stroke(image.shape, Stroke(image.coordinates.anchor, points, radius, 'local adjustment'))
            values = box(hard.astype('f4'), min(20, round(radius*.28)))
        elif kind in ('Linear', 'Radial'):
            y, x = np.ogrid[0:1:complex(image.height), 0:1:complex(image.width)]
            a, b, c, d = params
            if kind == 'Linear':
                denominator = (c-a)**2 + (d-b)**2
                if denominator < 1.e-9:
                    raise ProcessingError('Linear mask endpoints must be different.')
                values = smoothstep(((x-a)*(c-a) + (y-b)*(d-b))/denominator)
            else:
                if min(c, d) <= 0:
                    raise ProcessingError('Radial mask radii must be positive.')
                values = 1 - smoothstep(np.sqrt(((x-a)/c)**2 + ((y-b)/d)**2))
        elif kind == 'Luminance':
            low, high, fade = params
            if not low < high or fade <= 0:
                raise ProcessingError('Luminance masks require increasing bounds and positive feathering.')
            gray = luminance(image.rgb)
            values = smoothstep((gray-low+fade)/fade) * smoothstep((high-gray+fade)/fade)
        else:
            target, width, strength = np.asarray(params, 'f4')
            if not 0 < width <= 180 or not 0 <= strength <= 1:
                raise ProcessingError('Color masks require a hue width up to 180 degrees and a 0–1 saturation threshold.')
            hue, saturation, _ = hsl_components(image.rgb)
            distance = np.abs((hue*360 - target + 180) % 360 - 180)
            values = 1 - smoothstep(distance / width)
            values *= smoothstep((saturation-strength)/.15)
        if mask.get('invert'):
            values = 1 - values
        operator = mask['combine']
        if output is None:
            output = 1 - values if operator == 'Subtract' else values
        elif operator == 'Replace':
            output = values
        elif operator == 'Add':
            output = np.maximum(output, values)
        elif operator == 'Intersect':
            output *= values
        else:
            output *= 1 - values
    return None if output is None else np.where(image.valid, output, 0).astype('f4')


def chromatic_scale(rgb, valid, amounts):
    if amounts == (0, 0):
        return rgb
    output = rgb.copy()
    height, width = valid.shape
    center = np.array([(width-1)/2, (height-1)/2])
    for channel, amount in zip((0, 2), amounts):
        if not amount:
            continue
        for top in range(0, height, 96):
            points = (grid(0, top, width, min(96, height-top))-center) * (1+amount) + center
            values, good = sample(rgb[..., channel], points, valid)
            output[top:top+96, :, channel] = np.where(good, values, rgb[top:top+96, :, channel])
    return output



def edit_light(rgb, domain, values):
    multipliers = np.exp2(np.asarray([values['temperature'] + values['tint']*.24,
                                      -values['tint']*.5, -values['temperature'] + values['tint']*.24]) + values['exposure'])
    if not np.allclose(multipliers, 1., rtol=0, atol=0):
        rgb = rgb * multipliers.astype('f4')
    return rgb, domain


def edit_levels(rgb, domain, values, channel_levels):
    if values['black'] != 0 or values['white'] != 1 or values['midpoint'] != 1:
        if values['white'] <= values['black']:
            raise ProcessingError('Levels require a white point above the black point.')
        rgb = (rgb - values['black']) / (values['white'] - values['black'])
        if values['midpoint'] != 1:
            rgb = np.sign(rgb) * np.abs(rgb)**(1 / values['midpoint'])
            domain = 'stretched'
    if channel_levels:
        black, midpoint, white = np.asarray(channel_levels, 'f4').T
        if np.any(white <= black):
            raise ProcessingError('Each channel white point must be above its black point.')
        rgb = (rgb - black) / (white - black)
        if np.any(midpoint != 1):
            rgb = np.sign(rgb) * np.abs(rgb)**(1/midpoint)
            domain = 'stretched'
    return rgb, domain


def edit_tone(rgb, domain, values, curves):
    if values['contrast']:
        rgb = (rgb - .18) * np.exp2(values['contrast']) + .18
    if values['shadows'] or values['highlights']:
        gray = luminance(rgb)
        amount = values['shadows'] * (1 - smoothstep(gray/.55)) + values['highlights'] * smoothstep((gray-.3)/.65)
        rgb = rgb * np.exp2(amount[..., None])
        domain = 'stretched'
    if values['curve']:
        midpoint = .5 + .22 * values['curve']
        rgb = curve(rgb, [(0, 0), (.5, midpoint), (1, 1)])
        domain = 'stretched'
    if curves:
        rgb = rgb.copy()
        if 'Luminance' in curves:
            gray = luminance(rgb)
            rgb += (curve(gray, curves['Luminance']) - gray)[..., None]
        for index, channel in enumerate(('Red', 'Green', 'Blue')):
            if channel in curves:
                rgb[..., index] = curve(rgb[..., index], curves[channel])
        domain = 'stretched'
    return rgb, domain


def edit_color(rgb, domain, values, mixer, bands):
    if mixer:
        rgb = rgb @ np.asarray(mixer, 'f4').T
    rgb = hsl_mixer(rgb, bands, values['hue'])
    if values['shadow_grade'] or values['highlight_grade']:
        gray = luminance(rgb)
        tone = (1-smoothstep(gray/.48)) * values['shadow_grade'] + smoothstep((gray-.22)/.75) * values['highlight_grade']
        gray_before = gray
        rgb = rgb * np.exp2(tone[..., None] * np.asarray([.55, .02, -.55], 'f4'))
        rgb += (gray_before-luminance(rgb))[..., None]
    if values['saturation'] or values['vibrance']:
        gray = luminance(rgb)
        spread = np.max(rgb, axis=2) - np.min(rgb, axis=2)
        factor = 1 + values['saturation'] + values['vibrance'] / (1 + spread*5)
        rgb = gray[..., None] + (rgb - gray[..., None]) * np.maximum(factor, 0)[..., None]
    return rgb, domain


def edit_detail(rgb, domain, values, image):
    scale = image.metadata.get('preview_scale', 1)
    if values['texture']:
        fine = blur_valid(rgb, image.valid, max(1, round(1/scale)))
        medium = blur_valid(rgb, image.valid, max(1, round(4/scale)))
        rgb = rgb + values['texture'] * (fine - medium)
    if values['clarity'] or values['sharpen'] or values['denoise']:
        if values['clarity']:
            rgb = rgb + values['clarity'] * (rgb - blur_valid(rgb, image.valid, max(1, round(12/scale))))
        if values['denoise'] or values['sharpen']:
            smooth = blur_valid(rgb, image.valid, 1)
            rgb = rgb + (values['sharpen'] - values['denoise']) * (rgb - smooth)
    if values['chroma_denoise']:
        chroma = rgb - luminance(rgb)[..., None]
        rgb = rgb + values['chroma_denoise'] * (blur_valid(chroma, image.valid, max(1, round(2/scale))) - chroma)
    if values['dehaze']:
        gray = luminance(rgb)
        veil = blur_valid(np.maximum(gray, 0), image.valid, max(1, round(25/scale)))
        correction = values['dehaze'] * .24 * np.minimum(veil, .38)
        rgb = rgb - correction[..., None]
    rgb = chromatic_scale(rgb, image.valid, (values['ca_red'], values['ca_blue']))
    if values['vignette']:
        y, x = np.ogrid[-1:1:complex(image.height), -1:1:complex(image.width)]
        rgb = rgb * np.exp2(values['vignette'] * .5 * (x*x + y*y))[..., None]
    return rgb, domain


def edit_stretch(rgb, domain, values):
    midpoint = values['mtf']
    if midpoint != .5:
        # Preserve the signed and highlight tails with endpoint tangents.
        denominator = (2*midpoint - 1) * np.clip(rgb, 0, 1) - midpoint
        curve_rgb = (midpoint - 1) * np.clip(rgb, 0, 1) / denominator
        rgb = (curve_rgb + np.minimum(rgb, 0)*(1-midpoint)/midpoint +
               np.maximum(rgb-1, 0)*midpoint/(1-midpoint))
        domain = 'stretched'
    if values['stretch']:
        stretch = values['stretch']
        rgb = np.arcsinh(stretch * rgb) / np.arcsinh(stretch)
        domain = 'stretched'
    return rgb, domain


@dataclass(frozen=True)
class EditOperation:
    id: str
    label: str
    description: str
    halo_px: int
    # All edit blocks accept working RGB in every creative domain. Individual
    # nonlinear settings mark the result as stretched for downstream consumers.
    input_domains: tuple[str, ...] = ('linear', 'linear-rendered', 'stretched')


EDIT_OPERATIONS = (
    EditOperation('light', 'Exposure and white balance', 'Scale working RGB and set relative channel gains.', 0),
    EditOperation('levels', 'Levels', 'Map black, midpoint and white points for RGB and individual channels.', 0),
    EditOperation('tone', 'Contrast and curves', 'Apply contrast, tonal-range adjustments and point curves.', 0),
    EditOperation('color', 'Color', 'Mix RGB channels, adjust color bands, grade and change saturation.', 0),
    EditOperation('detail', 'Detail and lens finishing', 'Adjust texture, local contrast, denoise and lens effects.', 25),
    EditOperation('stretch', 'Astronomical stretch', 'Apply the midtones transfer and asinh stretch at the end of the scope.', 0),
)
EDIT_ORDER = tuple(operation.id for operation in EDIT_OPERATIONS)
EDIT_BY_ID = {operation.id: operation for operation in EDIT_OPERATIONS}


def validated_edit_order(order):
    if order is None:
        return EDIT_ORDER
    if not isinstance(order, (list, tuple)) or len(order) != len(EDIT_ORDER) or set(order) != set(EDIT_ORDER):
        raise ValueError('An edit order must include each supported operation exactly once.')
    if order[-1] != 'stretch':
        raise ValueError('Astronomical stretch must follow the other edit operations.')
    return tuple(order)


def tonal(image, values, curves=None, selection=None, *, mixer=None, bands=None, channel_levels=None, order=None, job=None):
    rgb, domain = image.rgb, image.domain
    arguments = {
        'light': (edit_light, values), 'levels': (edit_levels, values, channel_levels),
        'tone': (edit_tone, values, curves or {}), 'color': (edit_color, values, mixer, bands),
        'detail': (edit_detail, values, image), 'stretch': (edit_stretch, values),
    }
    try:
        ordered = validated_edit_order(order)
    except (TypeError, ValueError) as exc:
        raise ProcessingError(str(exc)) from exc
    for node in ordered:
        if job is not None:
            job.check()
        operation = EDIT_BY_ID[node]
        if domain not in operation.input_domains:
            raise ProcessingError(f'{operation.label} cannot process this RGB domain.')
        apply, *parameters = arguments[node]
        rgb, domain = apply(rgb, domain, *parameters)
    if rgb is not image.rgb:
        shadow, highlight = values['protect_shadows'], values['protect_highlights']
        if shadow or highlight:
            reference = luminance(image.rgb)
            protection = (1 - shadow * (1 - smoothstep(reference/.18))) * (1 - highlight * smoothstep((reference-.55)/.45))
            selection = protection if selection is None else selection * protection
        if selection is not None:
            rgb = image.rgb + selection[..., None] * (rgb - image.rgb)
    return replace(image, rgb=rgb, domain=domain)


def crop_rectangle(shape, crop):
    crop = crop or (0., 0., 1., 1.)
    if len(crop) != 4 or not (0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1):
        raise ProcessingError('Crop requires normalized left, top, right and bottom bounds in increasing order.')
    left, top, right, bottom = map(round, np.asarray(crop) * (*shape[::-1], *shape[::-1]))
    if left >= right or top >= bottom:
        raise ProcessingError('The image crop is empty.')
    return left, top, right, bottom


def geometry_bounds(image, recipe):
    left, top, right, bottom = crop_rectangle(image.shape, recipe.crop)
    width, height = right - left, bottom - top
    new_width = recipe.resize_width or width
    new_height = max(1, round(height * new_width / width))
    from .core import check_size
    check_size(new_width, new_height)
    return left, top, width, height, new_width, new_height


def output_shape(image, recipe):
    _, _, _, _, width, height = geometry_bounds(image, recipe)
    return int(height), int(width)


def output_mapping(image, recipe):
    """Affine mapping from final output pixel centers to the native reference."""
    left, top, width, height, new_width, new_height = geometry_bounds(image, recipe)
    angle = np.deg2rad(recipe.rotation)
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    center = (np.array(image.shape[::-1]) - 1.)/2.
    spacing = np.array((width/new_width, height/new_height))
    offset = np.array((left, top)) + .5*(spacing-1.)
    matrix = np.eye(3)
    matrix[:2, :2] = rotation*spacing
    matrix[:2, 2] = rotation @ (offset-center) + center
    return matrix, (new_height, new_width)


def output_geometry(image, recipe, job):
    if not (recipe.crop or recipe.rotation or recipe.resize_width):
        return image
    mapping, (new_height, new_width) = output_mapping(image, recipe)
    output, valid = np.zeros((new_height, new_width, 3), 'f4'), np.zeros((new_height, new_width), bool)
    for y in range(0, new_height, 64):
        job.check()
        target = grid(0, y, new_width, min(64, new_height-y))
        xy = target @ mapping[:2, :2].T + mapping[:2, 2]
        output[y:y+64], valid[y:y+64] = sample(image.rgb, xy, image.valid)
    metadata = {key: value for key, value in image.metadata.items() if key != 'wcs'}
    return Image(output, valid, Coordinates(image.coordinates.space, image.coordinates.anchor,
                 (*image.coordinates.history, 'output geometry')), image.sources, metadata, image.domain)


def output_sharpen(image, amount, job):
    """Sharpen rendered pixels at a one-pixel radius after the final resize."""
    if not 0 <= amount <= 1:
        raise ProcessingError('Output sharpening must be between zero and one.')
    if not amount:
        return image
    sharpened = image.rgb.copy()
    for top in range(0, image.height, 96):
        job.check()
        bottom = min(image.height, top+96)
        start = max(0, top-1)
        ends = slice(start, min(image.height, bottom+1))
        inner = slice(top-start, bottom-start)
        valid = image.valid[ends]
        gray = luminance(image.rgb[ends])
        base = blur_valid(gray, valid, 1)
        signal = gray[inner]
        detail = signal - base[inner]
        noise_floor = .0015 + .004*np.sqrt(np.maximum(signal, 0))
        strength = smoothstep((np.abs(detail) - noise_floor)/(2.5*noise_floor))
        budget = .28*np.maximum(signal, 0)
        delta = np.clip(amount*strength*detail, -budget, budget)
        values = image.rgb[top:bottom]
        high = np.max(values, axis=2)
        positive_limit = np.divide(signal * np.maximum(0, 1-high), high,
                                   out=np.zeros_like(signal), where=high > .0001)
        delta = np.minimum(delta, positive_limit)
        scale = 1 + np.divide(delta, signal, out=np.zeros_like(signal), where=valid[inner] & (signal > .0001))
        sharpened[top:bottom] = values * scale[..., None]
    return replace(image, rgb=sharpened, domain='stretched')
