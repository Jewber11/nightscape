"""Measured H-alpha continuum subtraction on the broadband reference grid."""
from dataclasses import dataclass
import re

import numpy as np

from .apertures import sample_profile
from .core import ProcessingError
from .geometry import detect_stars, nearest_matches
from .numerics import robust_sigma, tiled_regions
from .stellar import stellar_protection


HA_LINE = re.compile(r'(?<![a-z0-9])(?:h[\s_-]*(?:a(?:lpha)?|α)|656(?:[.,]2[0-9]*|[.,]3[0-9]*)?\s*nm)(?![a-z0-9])',
                     re.IGNORECASE)
MIXED_BAND = re.compile(r'\b(?:o[\s_-]*iii|s[\s_-]*ii|h[\s_-]*beta|du[ao]l?[\s_-]*band|broadband|multiband)\b',
                        re.IGNORECASE)


def filter_identity(value):
    return bool(HA_LINE.search(value) and not MIXED_BAND.search(value))


@dataclass(frozen=True)
class HaMeasurement:
    residual: np.ndarray
    continuum: np.ndarray
    protection: np.ndarray
    valid: np.ndarray
    report: dict

    def signal(self, continuum_amount):
        if continuum_amount == 1.:
            return self.residual
        delta = (continuum_amount - 1.) * self.report['continuum_scale']
        return self.residual - self.continuum * delta


def narrowband_gain(source, anchor):
    left, right, _ = nearest_matches(source[0], anchor[0], 1.5)
    if len(left) < 6:
        raise ProcessingError('The narrowband exposures need at least six shared stars for relative exposure normalization.')
    ratios = np.log(anchor[1][right] / source[1][left])
    if robust_sigma(ratios) > .22:
        raise ProcessingError('Relative narrowband star fluxes disagree. Check filter, clipping and source preparation.')
    return float(np.exp(np.median(ratios))), len(left)


def blur_psf(values, valid, sigma, job):
    """Apply a normalized Gaussian with bounded tiles and track incomplete support."""
    radius = int(np.ceil(4*sigma))
    offsets = np.arange(-radius, radius+1)
    kernel = np.exp(-.5*(offsets/sigma)**2)
    kernel = (kernel / kernel.sum()).astype('f4')
    output, supported = np.empty(values.shape, 'f4'), np.empty(values.shape, bool)
    for target, outer, inner in tiled_regions(values.shape, radius, job):
        cover = valid[outer].astype('f4')
        tile = np.stack((np.where(valid[outer], values[outer], 0.), cover), axis=2)
        for axis in (0, 1):
            position = np.arange(tile.shape[axis])
            filtered = np.zeros_like(tile)
            for offset, amount in zip(offsets, kernel):
                samples = np.clip(position + offset, 0, tile.shape[axis]-1)
                filtered += np.take(tile, samples, axis=axis) * amount
            tile = filtered
        weight = tile[inner][..., 1]
        output[target] = tile[inner][..., 0] / np.maximum(weight, 1.e-8)
        supported[target] = weight >= .99
    return output, supported


def measure_ha(broadband, narrowband, job):
    if broadband.shape != narrowband.shape or broadband.domain != 'linear' or narrowband.domain != 'linear':
        raise ProcessingError('Ha continuum fitting needs registered, unstretched linear images on the same grid.')
    common = broadband.valid & narrowband.valid
    left, right = detect_stars(broadband, common, limit=250), detect_stars(narrowband, common, limit=250)
    a, b, _ = nearest_matches(left.points, right.points, 1.35)
    continuum = (broadband.rgb[..., 0] + broadband.rgb[..., 1]) * .5
    line = narrowband.rgb[..., 0]
    measured = []
    for i, j in zip(a, b):
        job.check()
        if left.saturated[i] or right.saturated[j] or max(left.elongation[i], right.elongation[j]) > 1.8:
            continue
        radius = int(np.clip(np.ceil(4*max(left.size[i], right.size[j])), 4, 8))
        if ((np.linalg.norm(left.points-left.points[i], axis=1) < radius+4).sum() > 1 or
                (np.linalg.norm(right.points-right.points[j], axis=1) < radius+4).sum() > 1):
            continue
        broad = sample_profile(continuum, broadband, common, left.points[i], radius)
        narrow = sample_profile(line, narrowband, common, right.points[j], radius)
        if broad and narrow:
            measured.append((np.log(narrow[0] / broad[0]), broad[1] or np.nan, narrow[1] or np.nan))
    if len(measured) < 6:
        raise ProcessingError('Narrowband Ha needs at least six isolated, matched, unsaturated continuum stars.')
    ratios, broad_width, line_width = np.asarray(measured).T
    center = np.median(ratios)
    chosen = np.abs(ratios-center) < max(.065, 3.2*robust_sigma(ratios, center))
    if chosen.sum() < 6 or robust_sigma(ratios[chosen]) > .22:
        raise ProcessingError('Continuum star flux ratios disagree. Review Ha registration, filter identity and source exposure.')
    scale = float(np.exp(np.median(ratios[chosen])))
    widths = chosen & np.isfinite(broad_width) & np.isfinite(line_width)
    report = {'matched_stars': len(a), 'measured_apertures': len(ratios), 'continuum_stars': int(chosen.sum()),
              'continuum_scale': scale, 'continuum_log_scatter': float(robust_sigma(ratios[chosen])),
              'matched_psf_stars': int(widths.sum()), 'psf_confidence': 'review',
              'added_psf_sigma_px': 0., 'broadened': None}
    widest = 0.
    expected_line = float(np.median(right.size[b]))
    if widths.sum() >= 6:
        broad, ha = broad_width[widths], line_width[widths]
        variance = ha**2 - broad**2
        difference = float(np.median(variance))
        expected_line = float(np.median(ha))
        widest = float(max(np.median(broad), expected_line))
        report.update(broadband_width_px=float(np.median(broad)), ha_width_px=float(np.median(ha)),
                      psf_variance_scatter_px2=float(robust_sigma(variance)))
        if robust_sigma(variance) <= max(.3, .65*abs(difference)):
            report['psf_confidence'] = 'matched'
            if abs(difference) > .20:
                sigma = float(np.sqrt(abs(difference)))
                if difference > 0:
                    continuum, support = blur_psf(continuum, common, sigma, job)
                    broadened = 'broadband continuum'
                else:
                    line, support = blur_psf(line, common, sigma, job)
                    broadened = 'narrowband'
                common &= support
                report.update(added_psf_sigma_px=sigma, broadened=broadened)
    # A peak in the narrowband image alone can be the diffuse emission we want to retain.
    line_stars = right.saturated.copy()
    line_stars[b] = True
    for index in np.flatnonzero(~line_stars):
        job.check()
        radius = int(np.clip(np.ceil(4*right.size[index]), 4, 8))
        sample = sample_profile(narrowband.rgb[..., 0], narrowband, common, right.points[index], radius)
        if sample and sample[1] is not None and sample[1] <= max(1.55*expected_line, expected_line+.55):
            line_stars[index] = True
    protection = stellar_protection(broadband.shape, [(left.points, left.size, widest),
                                                      (right.points[line_stars], right.size[line_stars], widest)])
    stride = max(1, max(broadband.shape)//800)
    sample = np.s_[::stride, ::stride]
    blank = common[sample] & (protection[sample] < .18)
    if blank.sum() < 100:
        raise ProcessingError('The registered Ha and RGB masters have too little shared star-free sky.')
    residual = line - continuum*scale
    background = float(np.median(residual[sample][blank]))
    continuum_zero = float(np.median(continuum[sample][blank]))
    residual -= background
    residual[~common] = 0
    centered = np.where(common, continuum - continuum_zero, 0.)
    report.update(background_offset=background, continuum_zero=continuum_zero,
                  signed_percentiles=np.quantile(residual[sample][blank], [.05, .5, .95]).tolist(),
                  method='paired local-background aperture flux in working RGB')
    return HaMeasurement(residual, centered, protection, common, report)
