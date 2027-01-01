"""Measure the fixed-terrain whole-project resource path with repeatable input."""
import argparse
import json
import os
from pathlib import Path
import platform
import resource
from time import monotonic

import numpy as np

from nightscape.engine.core import Image, Job, ProcessingError
from nightscape.engine.io import export_image
from nightscape.engine.pipeline import process
from nightscape.engine.project import Frame, Mode, Project, Recipe, Role, fingerprint


def run(directory, width, height, count, memory_mib):
    folder = Path(directory).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / 'Resource input.tif'
    if not source.exists():
        x = np.linspace(0, 1, width, dtype='f4')
        y = np.linspace(0, 1, height, dtype='f4')
        rgb = np.empty((height, width, 3), 'f4')
        for channel in range(3):
            rgb[..., channel] = (.04 + x[None, :] * .3 + y[:, None] * .28) * (1 + channel*.08)
        export_image(Image(rgb), source, 32)
        del rgb
    identity = fingerprint(source)
    frames = [Frame(f'frame-{index:03}', str(source), identity.copy(), Role.GROUND)
              for index in range(count)]
    settings = Recipe(mode=Mode.GROUND_ONLY, method='Mean', automatic_mask=False, feather=0.,
                      memory_mib=memory_mib, ground_reference=frames[0].id)
    project = Project(frames=frames, recipe=settings)
    project.save(folder / 'Resource benchmark.nightscape')
    started = monotonic()
    job = Job()
    last = None
    def show(message, fraction):
        nonlocal last
        if message != last and (not message.startswith('Decoding') or last is None):
            print(message, flush=True)
        last = message
    job.progress = show
    result = {'machine': platform.platform(), 'cpu_logical': os.cpu_count(), 'width': width, 'height': height,
              'frames': count, 'configured_memory_mib': memory_mib, 'input': 'same ramp TIFF referenced repeatedly',
              'mode': 'fixed terrain, mean'}
    try:
        masters = process(project, job)
        branch = masters.ground
        expected = np.asarray([.33, .3564, .3828], 'f4')
        center = branch.image.rgb[height//2, width//2]
        result.update({'status': 'completed', 'scratch_bytes': masters.report['scratch_bytes'],
                       'effective_samples_center': float(branch.effective[height//2, width//2]),
                       'max_center_error': float(np.max(np.abs(center - expected)))})
    except ProcessingError as error:
        result.update({'status': 'preflight or processing failure', 'detail': str(error)})
    result.update({'seconds': round(monotonic()-started, 3), 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    print(json.dumps(result, indent=2))
    (folder/'benchmark.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--width', type=int, default=6000)
    parser.add_argument('--height', type=int, default=4000)
    parser.add_argument('--frames', type=int, default=64)
    parser.add_argument('--memory-mib', type=int, default=4096)
    arguments = parser.parse_args()
    run(arguments.directory, arguments.width, arguments.height, arguments.frames, arguments.memory_mib)
