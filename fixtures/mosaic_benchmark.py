"""Exercise native halo-aware blending using disk-backed, pre-aligned panorama panels."""
import argparse
import json
from pathlib import Path
import platform
import resource
import tempfile
from time import perf_counter

import numpy as np

from nightscape.engine.core import Image, Job, Space
from nightscape.engine.mosaic import blend_panels


def run(directory, height, width):
    with tempfile.TemporaryDirectory(dir=directory, prefix='blend-fixture-') as scratch:
        root = Path(scratch)
        panels = []
        gains = (1., .84, 1.13)
        for index, gain in enumerate(gains):
            left, right = int(width*(.27*index)), min(width, int(width*(.49+.28*index)))
            shape = height, width
            coverage = np.lib.format.open_memmap(root / f'valid-{index}.npy', 'w+', dtype='bool', shape=shape)
            coverage[:, left:right] = True
            pixels = np.lib.format.open_memmap(root / f'pixels-{index}.npy', 'w+', dtype='f4', shape=(*shape, 3))
            xx = np.linspace(.07, .37, width, dtype='f4')
            for y in range(0, height, 96):
                yy = np.arange(y, min(height, y+96), dtype='f4') / height
                pixels[y:y+96] = (xx[None, :, None] + yy[:, None, None]*.19)*gain*np.array([1., .92, .88], 'f4')
            image = Image(pixels, coverage, sources=(f'panel-{index}',))
            image.rgb, image.valid = pixels, coverage
            panels.append(image)
        start = perf_counter()
        result, coverage, report = blend_panels(panels, Space.SKY, Job(), directory=root)
        elapsed = perf_counter() - start
        baseline = (np.linspace(.07, .37, width, dtype='f4')[None, :] + np.arange(height, dtype='f4')[:, None]/height*.19)
        uncovered = int((~result.valid).sum())
        error = float(np.max(np.abs(result.rgb[..., 0]-baseline)))
        used = sum(path.stat().st_size for path in root.glob('*.npy'))
        return {'system': platform.platform(), 'width': width, 'height': height, 'panels': len(panels),
                'seconds': elapsed, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                'disk_buffer_bytes': used, 'uncovered': uncovered, 'peak_overlap': int(coverage.max()),
                'max_error_red': error, 'note': 'native renderer inputs are pre-aligned; Hugin and star/terrain geometry are outside this measurement',
                'overlap': report['overlap']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--width', type=int, default=7600)
    parser.add_argument('--height', type=int, default=3800)
    options = parser.parse_args()
    options.directory.mkdir(parents=True, exist_ok=True)
    print(json.dumps(run(options.directory, options.height, options.width), indent=2))
