"""Measure cached editor rendering and Qt conversion for a single 24 MP branch."""
import argparse
import json
import platform
from statistics import median
from time import perf_counter

import numpy as np

from nightscape.desktop.view import display_image
from nightscape.engine.core import Coordinates, Image, Job, Space
from nightscape.engine.integration import Integration
from nightscape.engine.pipeline import Masters
from nightscape.engine.preview import PreviewPyramid
from nightscape.engine.project import Mode, Recipe


def benchmark(width=6000, height=4000):
    shape = (height, width)
    rgb = np.empty((*shape, 3), 'f4')
    rgb[...] = np.array([.18, .16, .14], 'f4')
    rgb[..., 1] += np.linspace(0., .12, width, dtype='f4')
    valid = np.ones(shape, bool)
    maps = np.ones(shape, 'u2')
    branch = Integration(Image(rgb, valid, Coordinates(Space.GROUND, 'fixture')), maps, maps, maps, maps, {})
    pyramid = PreviewPyramid(Masters(None, branch, None))
    recipe = Recipe(mode=Mode.GROUND_ONLY)
    cold = perf_counter()
    proxy, native = pyramid.render(recipe, 'composite', Job())
    display_image(proxy)
    cold_time = perf_counter() - cold
    values = []
    for i in range(12):
        recipe.adjustments['Global'] = {'exposure': .05*i, 'contrast': .15, 'saturation': .10}
        start = perf_counter()
        proxy, native = pyramid.render(recipe, 'composite', Job())
        display_image(proxy)
        values.append((perf_counter()-start)*1000)
    return {'system': platform.platform(), 'native_width': native[1], 'native_height': native[0],
            'proxy_width': proxy.width, 'proxy_height': proxy.height, 'runs': len(values), 'cold_ms': cold_time*1000,
            'median_cached_ms': median(values), 'max_cached_ms': max(values),
            'operations': 'global exposure, contrast and saturation plus RGBA viewport conversion'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=int, default=6000)
    parser.add_argument('--height', type=int, default=4000)
    options = parser.parse_args()
    print(json.dumps(benchmark(options.width, options.height), indent=2))
