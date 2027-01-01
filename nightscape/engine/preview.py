"""Resolution-aware editor previews over cached integration masters."""
from dataclasses import replace
from math import ceil

import numpy as np

from .core import Image
from .edit import output_shape
from .geometry import Mapping
from .masks import Selection
from .pipeline import render
from .project import Mode


def averaged(values, factor, valid=None):
    height, width = values.shape[:2]
    h, w = ceil(height/factor), ceil(width/factor)
    result = np.zeros((h, w, *values.shape[2:]), 'f4')
    weights = np.zeros((h, w), 'f4')
    for y in range(factor):
        for x in range(factor):
            patch = values[y::factor, x::factor]
            ph, pw = patch.shape[:2]
            if not ph or not pw:
                continue
            use = 1. if valid is None else valid[y::factor, x::factor]
            result[:ph, :pw] += patch if valid is None else np.where(use[..., None], patch, 0)
            weights[:ph, :pw] += use
    divisor = weights if values.ndim == 2 else weights[..., None]
    return result / np.maximum(divisor, 1), weights > 0


def reduced_branch(branch, factor):
    if branch is None:
        return None
    image = branch.image
    data, valid = averaged(image.rgb, factor, image.valid)
    metadata = {k: v for k, v in image.metadata.items() if k != 'wcs'}
    metadata['preview_scale'] = factor
    proxy = Image(data, valid, image.coordinates, image.sources, metadata, image.domain, color_space=image.color_space,
                  white_balance=image.white_balance)
    return replace(branch, image=proxy, coverage=branch.coverage[::factor, ::factor],
                   weight=branch.weight[::factor, ::factor], effective=branch.effective[::factor, ::factor],
                   rejected=branch.rejected[::factor, ::factor])


class PreviewPyramid:
    def __init__(self, masters):
        self.masters = masters
        self.levels = {}

    def level(self, factor):
        if factor == 1:
            return self.masters
        if factor not in self.levels:
            masters = self.masters
            selection = masters.selection
            if selection is not None:
                alpha = averaged(selection.alpha, factor)[0]
                selection = Selection(averaged(selection.sky, factor)[0] >= .5, alpha,
                                      averaged(selection.uncertain, factor)[0] > .2, selection.confidence)
            mapping = masters.sky_to_ground
            if mapping is not None:
                to_original = np.array([[factor, 0, (factor-1)*.5], [0, factor, (factor-1)*.5], [0, 0, 1.]])
                adjusted = np.linalg.inv(to_original) @ mapping.matrix @ to_original
                mapping = Mapping(mapping.source, mapping.target, mapping.space, adjusted)
            if len(self.levels) >= 2:
                self.levels.pop(next(iter(self.levels)))
            self.levels[factor] = replace(masters, sky=reduced_branch(masters.sky, factor),
                                          ground=reduced_branch(masters.ground, factor),
                                          selection=selection, sky_to_ground=mapping)
        return self.levels[factor]

    def native(self, recipe, product):
        masters = self.masters
        if product in ('sky', 'stars'):
            source = masters.sky
        elif product == 'foreground':
            source = masters.ground
        else:
            source = masters.sky if recipe.mode == Mode.SKY else masters.ground
            source = source or masters.sky or masters.ground
        if source is None:
            return None
        return output_shape(source.image, recipe)

    def render(self, recipe, product, job, max_edge=1150, full=False):
        ordinary = product in ('composite', 'sky', 'foreground')
        native = self.native(recipe, product) if ordinary else None
        if full or not ordinary or native is None or self.needs_native(recipe):
            image = render(self.masters, recipe, product, job)
            return image, image.shape
        candidates = [branch.image for branch in (self.masters.sky, self.masters.ground) if branch is not None]
        factor = max(1, ceil(max(max(image.shape) for image in candidates) / max_edge))
        if factor == 1:
            image = render(self.masters, recipe, product, job)
            return image, image.shape
        reduced_recipe = replace(recipe, resize_width=max(1, round(recipe.resize_width/factor)) if recipe.resize_width else 0)
        proxy = render(self.level(factor), reduced_recipe, product, job)
        return proxy, native

    @staticmethod
    def needs_native(recipe):
        sky, stars = recipe.values('Sky'), recipe.values('Stars')
        return bool(recipe.gradient_samples or recipe.external_sky or sky['ha_amount'] or sky['red_emission'] or
                    stars['glow'] or recipe.adjustments.get('Stars') or recipe.curves.get('Stars') or
                    recipe.mixers.get('Stars') or recipe.color_bands.get('Stars') or recipe.channel_levels.get('Stars'))
