"""Measure distinct, moving, noisy sky exposures through the saved-project path."""
import argparse
import json
import os
from pathlib import Path
import platform
import resource
from time import monotonic

import numpy as np

from nightscape.engine.core import Image, Job, ProcessingError, check_size
from nightscape.engine.io import export_image, peek_shape
from nightscape.engine.pipeline import process
from nightscape.engine.project import Mode, Project, Role, atomic_json, load_project


NOISE = .0012
BACKGROUND = np.array([.032, .041, .056], 'f4')
REVISION = 1


def star_field(width, height, count):
    rng = np.random.default_rng(18177)
    points = []
    # Reserve a star-free central patch for the noise check.
    while len(points) < 155:
        point = rng.uniform((.055*width, .055*height), (.945*width, .945*height))
        if (abs(point[0]/width-.5) < .13 and abs(point[1]/height-.5) < .13 or
                points and np.min(np.linalg.norm(np.asarray(points)-point, axis=1)) < 9.):
            continue
        points.append(point)
    points = np.asarray(points)
    strengths = rng.uniform(.07, .36, (len(points), 1))*rng.uniform(.85, 1.16, (len(points), 3))
    center = (np.asarray((width, height))-1)*.5
    matrices = []
    for index in range(count):
        t = index / max(1, count-1)
        angle = .016*t
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        translation = center - turn@center + [width*.013*t, -.007*height*t]
        matrices.append(np.column_stack((turn, translation)))
    return points, strengths, np.asarray(matrices)


def prepare(folder, width, height, count, memory_mib):
    check_size(width, height)
    if min(width, height) < 185 or not 2 <= count <= 250:
        raise ValueError('Use a frame at least 185 pixels on each side and 2–250 exposures.')
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder/'fixture.json'
    expected = {'version': REVISION, 'width': width, 'height': height, 'frames': count}
    if stamp.exists():
        if json.loads(stamp.read_text()) != expected:
            raise ProcessingError('Choose a new directory for a differently configured benchmark.')
    else:
        if any(folder.iterdir()):
            raise ProcessingError('Choose an empty directory for the distinct-sky benchmark.')
        atomic_json(stamp, expected, overwrite=False)
    points, strengths, matrices = star_field(width, height, count)
    project_path = folder/'Distinct sky.nightscape'
    if project_path.is_dir():
        project = load_project(project_path, recover=False)
        if len(project.frames) != count:
            raise ProcessingError('The saved benchmark project has a different input count.')
    else:
        project = Project()
        image = Image(np.zeros((height, width, 3), 'f4'))
        for index, matrix in enumerate(matrices):
            path = folder/f'Sky {index+1:03d}.fits'
            if path.exists():
                if peek_shape(path) != (height, width):
                    raise ProcessingError(f'{path.name} has unexpected benchmark dimensions.')
            else:
                rng = np.random.default_rng(77003 + index)
                for top in range(0, height, 96):
                    stripe = image.rgb[top:top+96]
                    rng.standard_normal(stripe.shape, dtype=np.float32, out=stripe)
                    stripe *= NOISE
                    stripe += BACKGROUND
                positions = points @ matrix[:, :2].T + matrix[:, 2]
                for (x, y), strength in zip(positions, strengths):
                    px, py = round(x), round(y)
                    xx, yy = np.meshgrid(np.arange(px-5, px+6), np.arange(py-5, py+6))
                    patch = np.exp(-((xx-x)**2+(yy-y)**2)/(2*1.08**2)).astype('f4')
                    image.rgb[py-5:py+6, px-5:px+6] += patch[..., None]*strength
                export_image(image, path, 32, overwrite=False)
            frame, = project.add([path])
            frame.role, frame.tracked = Role.SKY, True
            frame.metadata.update(exposure=15., camera_model='Synthetic sensor', filter='Unfiltered')
            if (index+1) % 8 == 0 or index+1 == count:
                print(f'Prepared {index+1}/{count} distinct exposures', flush=True)
        project.recipe.mode = Mode.SKY_ONLY
        project.recipe.method = 'Mean'
        project.recipe.automatic_mask = False
        project.recipe.feather = 0.
        project.recipe.sky_reference = project.frames[0].id
    project.recipe.memory_mib = memory_mib
    project.save(project_path)
    return project, matrices


def noise_check(masters, matrices, width, height):
    radius = min(90, height//16, width//16)
    y, x = np.mgrid[height//2-radius:height//2+radius, width//2-radius:width//2+radius]
    points = np.stack((x, y), axis=-1)
    correlation = np.zeros(x.shape)
    for transform in matrices:
        native = (points-transform[:, 2]) @ transform[:, :2]
        fx, fy = np.moveaxis(native % 1., -1, 0)
        correlation += ((1-fx)**2+fx**2) * ((1-fy)**2+fy**2)
    sky = masters.sky
    noise = np.std(sky.image.rgb[y, x], axis=(0, 1), dtype='f8')
    expected = float(NOISE*np.sqrt(correlation.mean())/len(matrices))
    ratio = float(noise.mean()/expected)
    return {'measured_sigma_rgb': noise.tolist(), 'expected_sigma_after_bilinear': expected,
            'measured_to_expected_ratio': ratio, 'min_patch_coverage': int(sky.coverage[y, x].min())}


def run(folder, width, height, count, memory_mib, prepare_only=False):
    project, matrices = prepare(folder, width, height, count, memory_mib)
    if prepare_only:
        return None
    started = monotonic()
    cache = project.root/'cache'
    baseline = sum(path.stat().st_size for path in cache.rglob('*.npy'))
    peak_scratch = baseline
    last_stage, last_sample = '', -1.
    job = Job()

    def show(message, fraction):
        nonlocal last_stage, last_sample, peak_scratch
        stage = 'Decoding distinct exposures' if message.startswith('Decoding ') else message
        interval = fraction - last_sample
        if stage != last_stage or interval >= .1:
            last_stage, last_sample = stage, fraction
            peak_scratch = max(peak_scratch, sum(path.stat().st_size for path in cache.rglob('*.npy')))
            print(f'{monotonic()-started:7.1f} s   {stage}   {fraction:.0%}', flush=True)

    job.progress = show
    identity_count = len({frame.identity['sha256'] for frame in project.frames})
    result = {'machine': platform.platform(), 'cpu_logical': os.cpu_count(), 'width': width, 'height': height,
              'frames': count, 'distinct_sources': identity_count, 'configured_memory_mib': memory_mib,
              'installed_memory_bytes': os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE'),
              'input': 'independent-noise linear float FITS with translated and rotated stars',
              'mode': 'sky only, registered mean', 'source_bytes': sum(frame.identity['size'] for frame in project.frames),
              'initial_cache_bytes': baseline}
    completed = False
    try:
        masters = process(project, job)
        fits = [fit for label, fit in masters.report['registration'].items() if label.startswith('sky:')]
        result.update({'used_sources': len(masters.sky.image.sources),
                       'decoded_unique_inputs': masters.report['decoded_unique_inputs'],
                       'new_decoded_bytes': masters.report['scratch_bytes'],
                       'max_stellar_rms_px': max((fit['rms_px'] for fit in fits), default=None),
                       'max_corner_rms_px': max((fit['corner_rms_px'] for fit in fits if fit['corner_rms_px'] is not None),
                                                default=None),
                       'warnings': masters.report['warnings']})
        result.update(noise_check(masters, matrices, width, height))
        completed = (identity_count == result['used_sources'] == result['min_patch_coverage'] == count and
                     len(fits) == count-1 and result['max_stellar_rms_px'] < .5 and
                     result['max_corner_rms_px'] is not None and result['max_corner_rms_px'] < .5 and
                     .91 <= result['measured_to_expected_ratio'] <= 1.09)
        result['status'] = 'completed' if completed else 'finished with failed checks'
    except ProcessingError as error:
        result.update({'status': 'processing failure', 'detail': str(error)})
    peak_scratch = max(peak_scratch, sum(path.stat().st_size for path in cache.rglob('*.npy')))
    result.update(seconds=round(monotonic()-started, 3), sampled_peak_cache_bytes=peak_scratch,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    atomic_json(folder/'benchmark.json', result)
    print(json.dumps(result, indent=2))
    return completed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--width', type=int, default=6000)
    parser.add_argument('--height', type=int, default=4000)
    parser.add_argument('--frames', type=int, default=64)
    parser.add_argument('--memory-mib', type=int, default=4096)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    raise SystemExit(0 if run(args.directory, args.width, args.height, args.frames, args.memory_mib, args.prepare_only)
                     or args.prepare_only else 1)
