"""Deterministic synthetic landscape sequences and a Bayer DNG decoder fixture."""
import argparse
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image as Pillow

from nightscape.engine.core import Image
from nightscape.engine.io import export_image
from nightscape.engine.numerics import box, grid, sample
from nightscape.engine.project import Mode, Project, Role, Stroke


def landscape(width=900, height=560):
    rng = np.random.default_rng(261810)
    x = np.arange(width) / width
    y = np.arange(height)[:, None] / height
    pixels = grid(0, 0, width, height)
    near = (.685 + .024 * np.sin(x*7) - .074*np.exp(-((x-.34)/.17)**2) - .048*np.exp(-((x-.72)/.16)**2) +
            .008 * np.sin(x*51) + .006 * np.sin(x*99) + .003 * np.sin(x*251))
    far = .705 - .15 * np.exp(-((x-.15)/.2)**2) - .136 * np.exp(-((x-.82)/.2)**2) + .016*np.sin(x*54) + .005*np.sin(x*194)
    skyline = (np.minimum(near, far) * height).astype(int)
    sky = np.arange(height)[:, None] < skyline
    depths = y - np.minimum(near, far)
    haze = np.exp(-np.abs(depths + .015) * 7) * np.exp(-((x-.67)/.59)**2)
    angle = .72
    diag = x * np.cos(angle) + (y-.04) * np.sin(angle) - .63
    dust = np.zeros((height, width), np.float32)
    for scale, amount in ((10, .42), (20, .27), (38, .18), (80, .09), (165, .04)):
        layer = rng.random((scale, int(scale * width/height)), dtype='f4')
        resized = Pillow.fromarray(layer).resize((width, height), Pillow.Resampling.BICUBIC)
        dust += np.asarray(resized) * amount
    band = np.exp(-(diag / .096)**2) * np.clip(dust, .04, 1) * (.65 + .35 * np.sin(y*12+x*4))
    rift = np.exp(-((diag+.016+.018*np.sin(y*14))/.021)**2) * dust
    band *= 1 - .73 * rift
    base = np.array([.0048, .0077, .018], 'f4') + haze[..., None] * [.043, .021, .014]
    base += band[..., None] * [.065, .066, .112]
    base += (dust[..., None] - .45) * np.array([.005, .005, .012], 'f4')
    stars = []
    for _ in range(900):
        px, py = rng.uniform(3, width-4), rng.uniform(3, .74*height)
        if rng.random() > (.3 + .7*np.exp(-((px/width*.75 + py/height*.66 - .65)/.30)**2)):
            continue
        flux = (rng.power(.25)*.84 + .025) * rng.uniform(.58, 1.)
        sigma = rng.uniform(.55, 1.35) * max(.75, width/900)
        blue = rng.uniform(.72, 1.5)
        stars.append((px, py, flux, sigma, blue))
    far_detail = np.clip(.016 + .032*dust + .017*np.sin((x + y*.24)*47) * dust + .015*np.cos((x-y*.48)*37), .009, None)
    far_rgb = far_detail[..., None] * [1.08, 1.15, 1.5]
    valleys = np.sin(63*x + 28*y) * .5 + np.sin(97*x - 118*y) * .28 + np.sin(70*y + 41*x)*.24
    ridges = np.clip(.55 + .34*valleys, .1, 1.)
    main = (.013 + .031*dust + ridges**2 * .055) * (1 - .44*np.clip((y-.7)*3, 0, 1))
    main_rgb = main[..., None] * [1.25, 1.1, 1.12]
    foreground = np.where((y >= near)[..., None], main_rgb, far_rgb).astype('f4')
    # A small starlit lake varies horizontally while retaining the same terrestrial coordinates.
    lake = (y > .83 + .04*np.sin(x*8)) & (y < .92 + .028*np.sin(x*8)) & (x > .37) & (x < .82)
    reflection = (.026 + .018 * np.sin(y*1130) * dust + .025 * np.exp(-((x-.55)/.12)**2))
    foreground[lake] = (reflection[..., None] * [1.05, 1.14, 1.48])[lake]
    return base.astype('f4'), foreground, sky, np.asarray(stars), pixels


def render_stars(base, stars, shape, matrix):
    target = base.copy()
    points = stars[:, :2] @ matrix[:2, :2].T + matrix[:2, 2]
    for (x, y), (_, _, amplitude, sigma, blue) in zip(points, stars):
        r = max(2, math.ceil(4*sigma))
        x0, x1 = max(0, math.floor(x)-r), min(shape[1], math.ceil(x)+r+1)
        y0, y1 = max(0, math.floor(y)-r), min(shape[0], math.ceil(y)+r+1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        signal = amplitude * np.exp(-((x-xx)**2 + (y-yy)**2) / (2*sigma*sigma))
        target[y0:y1, x0:x1] += signal[..., None] * [1.13-.13*blue, .92, blue]
    return target


def dng(path):
    width, height = 256, 192
    y, x = np.mgrid[:height, :width]
    values = (600 + (x/width*.5 + y/height*.3)*10500 + 1000*(np.sin(x/6)*np.cos(y/7))).clip(512, 15800)
    values = values.astype('<u2').tobytes()
    tags = {}
    def tag(key, kind, value, count=None):
        content = value if isinstance(value, bytes) else struct.pack('<' + {3:'H', 4:'I', 5:'I', 10:'i'}[kind] * len(value), *value)
        sizes = {1:1, 2:1, 3:2, 4:4, 5:8, 10:8}
        tags[key] = [kind, count or len(content)//sizes[kind], content]
    for key, value in {256:width, 257:height, 273:0, 278:height, 279:len(values)}.items():
        tag(key, 4, [value])
    for key, value in {258:16, 259:1, 262:32803, 274:1, 277:1, 284:1, 50717:16383}.items():
        tag(key, 3, [value])
    tag(271, 2, b'Nightscape\0'); tag(272, 2, b'Synthetic Bayer fixture\0')
    tag(33421, 3, [2, 2]); tag(33422, 1, bytes([0, 1, 1, 2]))
    tag(50706, 1, b'\x01\x04\x00\x00'); tag(50707, 1, b'\x01\x01\x00\x00')
    tag(50708, 2, b'Nightscape Synthetic Bayer\0'); tag(50710, 1, bytes([0, 1, 2])); tag(50711, 3, [1])
    tag(50713, 3, [1, 1]); tag(50714, 5, [512, 1]); tag(50778, 3, [21])
    tag(50721, 10, [6638,10000,-1800,10000,-800,10000,-4200,10000,12300,10000,900,10000,-500,10000,1500,10000,5900,10000])
    tag(50728, 5, [1, 2, 1, 1, 2, 3]); tag(33434, 5, [15, 1]); tag(34855, 3, [1600]); tag(33437, 5, [28, 10])
    offset = 8 + 2 + 12 * len(tags) + 4
    extras = bytearray()
    entries = []
    for key, (kind, count, content) in sorted(tags.items()):
        if len(content) > 4:
            encoded = struct.pack('<I', offset + len(extras))
            extras.extend(content)
            if len(extras) % 2:
                extras.append(0)
        else:
            encoded = content.ljust(4, b'\x00')
        entries.append(struct.pack('<HHI', key, kind, count) + encoded)
    index = sorted(tags).index(273)
    entries[index] = entries[index][:8] + struct.pack('<I', offset + len(extras))
    path.write_bytes(b'II*\x00\x08\x00\x00\x00' + struct.pack('<H', len(entries)) + b''.join(entries) + b'\x00'*4 + extras + values)


def generate(directory, width=900, height=560, count=6):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    base, ground, sky, stars, points = landscape(width, height)
    rng = np.random.default_rng(8913)
    project = Project()
    matrices = []
    for index in range(count):
        angle = np.deg2rad(index * .62)
        matrix = np.eye(3)
        matrix[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        center = np.array([width*.52, height*.36])
        matrix[:2, 2] = center - matrix[:2, :2] @ center + [index * 2.1, index * -.78]
        matrices.append(matrix)
        inverse = np.linalg.inv(matrix)
        background, _ = sample(base, points @ inverse[:2, :2].T + inverse[:2, 2])
        celestial = render_stars(background, stars, sky.shape, matrix)
        rgb = np.where(sky[..., None], celestial, ground).astype('f4')
        rgb += rng.normal(0, .0048, rgb.shape).astype('f4')
        if index == 3 and min(width, height) > 60:
            rgb[height//4-1:height//4+1, width//5:4*width//5] += .31
        path = directory / f'Night sky {index+1:02}.tif'
        export_image(Image(rgb), path, 32)
        frame, = project.add([path])
        frame.metadata.update({'exposure': 15., 'iso': 1600., 'aperture': 2.8,
                               'focal_length': 24., 'capture_time': f'2024-08-12T02:{index:02}:00-04:00'})
    project.recipe.sky_reference = project.recipe.ground_reference = project.frames[0].id
    project.recipe.adjustments = {'Global': {'exposure': .28}, 'Sky': {'curve': .16}, 'Foreground': {'exposure': .19}}
    project.save(directory / 'Nightscape Example.nightscape', portable=True)
    np.savez(directory / 'truth.npz', mask=sky, terrain=ground, transforms=np.asarray(matrices), stars=stars)
    dng(directory / 'Synthetic Bayer.dng')
    return project


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--width', type=int, default=900)
    parser.add_argument('--height', type=int, default=560)
    parser.add_argument('--frames', type=int, default=6)
    args = parser.parse_args()
    print(generate(args.directory, args.width, args.height, args.frames).root)
